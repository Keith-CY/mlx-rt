//! Speculative decoding in the batcher: whatever is proposed, a request's tokens are those it
//! gets without proposals.
//!
//! The models are those of `batcher.rs`: the next token is the sum of the sequence's tokens
//! modulo the vocabulary, read from the cache by attention (every key and value of the sequence
//! has to be where it belongs, and nothing else) or from a state per sequence (which has to be
//! the state after the last token that was accepted). The proposers here know the answer and
//! give it whole, wrong from the first token, or cut and wrong at random places.
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mlx_rt::serve::{
    Ask, Attend, Batch, BatchHandle, BatchModel, BatchStats, Batcher, BatcherOptions, CacheView, DiskTier, Draft,
    DraftOptions, HookRow, LayerCache, LogitsHook, PromptLookup, Proposer, Request, Sampling, Speculation,
};
use mlx_rt::{concatenate, Array, ChunkSize, Cx, Dtype, Quantization, Result, Worker};

const VOCABULARY: i32 = 61;

/// Where the model reads the sum of its sequence's tokens from.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// Attention over a head of this many features: 32 goes through the paged kernel, 16 through
    /// gathered blocks
    Attention(i32),
    /// A state per sequence, kept inside a span or not
    State { inside: bool },
    /// A state per sequence, set back to the last accepted token after the step
    /// ([`BatchModel::settle_state`])
    Settled,
}

struct Toy {
    kind: Kind,
    /// Scores of the other tokens far lower, so that a draw at temperature 1 is the next token too
    peaked: bool,
    /// The most tokens a step without a prompt read beyond one per sequence
    extra: Arc<AtomicUsize>,
    /// Another model: after a sum that is a multiple of four, the token after the right one
    skewed: bool,
    /// A step that takes this long and this much more for each of its rows, as a large model's
    /// does (reading the weights, then each row's products), whatever the machine
    delay: Option<(Duration, Duration)>,
}

impl Toy {
    fn dim(&self) -> i32 {
        match self.kind {
            Kind::Attention(dim) => dim,
            Kind::State { .. } | Kind::Settled => 32,
        }
    }

    /// One row of scores per row of `sums`, the token `sum mod vocabulary` the highest.
    fn scores(&self, sums: &Array) -> Result<Array> {
        let mut next = sums.reshape(&[-1, 1])?;
        if self.skewed {
            let four = Array::scalar(4.0f32)?;
            let rest = next.sub(&next.div(&four)?.floor()?.mul(&four)?)?;
            next = next.add(&rest.eq(&Array::scalar(0.0f32)?)?.astype(Dtype::Float32)?)?;
        }
        let next = next.sub(&next.div(&Array::scalar(VOCABULARY as f32)?)?.floor()?.mul_scalar(VOCABULARY as f32)?)?;
        let ids = Array::arange(0.0, VOCABULARY as f64, 1.0, Dtype::Float32)?.reshape(&[1, VOCABULARY])?;
        ids.eq(&next)?.astype(Dtype::Float32)?.mul_scalar(if self.peaked { 30.0 } else { 1.0 })
    }
}

impl BatchModel for Toy {
    fn layers(&self) -> Vec<LayerCache> {
        let attention =
            LayerCache::Attention { kv_heads: 1, head_dim: self.dim(), dtype: Dtype::Float32, window: None };
        match self.kind {
            Kind::Attention(_) => vec![attention],
            Kind::State { .. } | Kind::Settled => {
                vec![attention, LayerCache::State { shapes: vec![vec![1]], dtype: Dtype::Float32 }]
            }
        }
    }

    fn fingerprint(&self) -> [u8; 16] {
        [self.dim() as u8; 16]
    }

    fn keeps_state_inside(&self) -> bool {
        matches!(self.kind, Kind::State { inside: true })
    }

    fn settles_state(&self) -> bool {
        self.kind == Kind::Settled
    }

    fn settle_state(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>, stay: &Array) -> Result<()> {
        // the state each span started from and the running sums of the step's tokens
        let [state, sums]: [Array; 2] = cache.aside(1).unwrap().to_vec().try_into().unwrap();
        let starts: Vec<i32> = batch.spans().iter().map(|span| span.start as i32).collect();
        let starts = Array::from_i32(&starts, &[starts.len() as i32])?;
        let read = sums.take(&starts.add(stay)?, 0)?.sub(&sums.take(&starts, 0)?)?;
        cache.set_state(1, vec![state.add(&read.reshape(&[-1, 1])?)?])
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        if let Some((step, row)) = self.delay {
            std::thread::sleep(step + row * batch.len() as u32);
        }
        if !batch.has_prompt() {
            self.extra.fetch_max(batch.len() - batch.spans().len(), Ordering::SeqCst);
        }
        let (count, dim) = (batch.len() as i32, self.dim());
        let ids = batch.tokens()?.astype(Dtype::Float32)?;
        // the token in the first feature, the rest zeros
        let mask: Vec<f32> = (0..dim).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let values = ids.reshape(&[count, 1, 1])?.mul(&Array::from_f32(&mask, &[1, 1, dim])?)?;
        let queries = Array::zeros(&[count, 1, dim], Dtype::Float32)?;
        let mean = cache.attend(0, &queries, &values, &values, &Attend::new(1.0))?;
        if matches!(self.kind, Kind::Attention(_)) {
            // the sum of the tokens so far: the mean times the number of positions
            let positions = batch.positions()?.astype(Dtype::Float32)?.add_scalar(1.0)?;
            let sum = mean.reshape(&[count, dim])?.range(1, 0..1)?.reshape(&[count])?.mul(&positions)?.round(0)?;
            return self.scores(&sum.take(batch.sample_rows()?, 0)?);
        }
        // the state: the sum of the tokens read so far
        let [state]: [Array; 1] = cache.state(1)?.try_into().unwrap();
        let (mut ends, mut rows) = (Vec::new(), Vec::new());
        for (i, span) in batch.spans().iter().enumerate() {
            let row = state.range(0, i as i32..i as i32 + 1)?;
            let start = span.start as i32;
            let after = |n: usize| -> Result<Array> {
                row.add(&ids.range(0, start..start + n as i32)?.sum(None, false)?.reshape(&[1, 1])?)
            };
            for &n in &span.keep {
                cache.keep_state(1, i, n, vec![after(n)?])?;
            }
            ends.push(after(span.len)?);
            match (span.sample, span.every) {
                (true, true) => {
                    for n in 1..=span.len {
                        rows.push(after(n)?);
                    }
                }
                (true, false) => rows.push(after(span.len)?),
                _ => {}
            }
        }
        cache.set_state(1, vec![concatenate(&ends.iter().collect::<Vec<_>>(), 0)?])?;
        if self.kind == Kind::Settled && batch.spans().iter().any(|span| span.every) {
            let zero = Array::zeros(&[1], Dtype::Float32)?;
            let sums = concatenate(&[&zero, &ids.cumsum(0, false, true)?], 0)?;
            cache.put_aside(1, vec![state, sums]);
        }
        match rows.is_empty() {
            true => Array::zeros(&[0, VOCABULARY], Dtype::Float32),
            false => self.scores(&concatenate(&rows.iter().collect::<Vec<_>>(), 0)?),
        }
    }
}

/// What the models give: the running sums of the tokens, modulo the vocabulary.
fn expected(prompt: &[u32], count: usize) -> Vec<u32> {
    let mut sum: u64 = prompt.iter().map(|&t| t as u64).sum();
    let mut out = Vec::new();
    for _ in 0..count {
        let next = (sum % VOCABULARY as u64) as u32;
        out.push(next);
        sum += next as u64;
    }
    out
}

fn prompt(length: usize, seed: u32) -> Vec<u32> {
    (0..length as u32).map(|i| (i * 7 + seed * 13) % VOCABULARY as u32).collect()
}

/// What a proposer that knows the answer does with it.
#[derive(Clone, Copy, Debug)]
enum Pattern {
    /// Gives it: every proposed token is accepted
    All,
    /// Gives it with the first token wrong: none is accepted
    Wrong,
    /// Cuts it at a random length, zero included, and one time in three makes one token wrong
    Mixed(u64),
}

type Answers = Arc<Mutex<HashMap<Vec<u32>, Vec<u32>>>>;

/// Proposes from the answers it was told, by prompt.
struct Oracle {
    answers: Answers,
    pattern: Pattern,
    ended: Arc<Mutex<Vec<u64>>>,
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl Proposer for Oracle {
    fn propose(&mut self, _cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>> {
        let answers = self.answers.lock().unwrap();
        Ok(asks
            .iter()
            .map(|ask| {
                let (prompt, generated) = ask.tokens.split_at(ask.prompt);
                let Some(answer) = answers.get(prompt) else { return Vec::new() };
                let mut next: Vec<u32> = answer.iter().skip(generated.len()).take(ask.most).copied().collect();
                match self.pattern {
                    Pattern::All => {}
                    Pattern::Wrong => {
                        if let Some(first) = next.first_mut() {
                            *first = (*first + 1) % VOCABULARY as u32;
                        }
                    }
                    Pattern::Mixed(seed) => {
                        let r = mix(seed ^ mix(ask.request ^ ((generated.len() as u64) << 20)));
                        next.truncate(r as usize % (next.len() + 1));
                        if (r >> 8) % 3 == 0 && !next.is_empty() {
                            let at = (r >> 16) as usize % next.len();
                            next[at] = (next[at] + 1 + (r >> 40) as u32 % 7) % VOCABULARY as u32;
                        }
                    }
                }
                next
            })
            .collect())
    }

    fn ended(&mut self, _cx: &mut Cx<'_>, requests: &[u64]) {
        self.ended.lock().unwrap().extend(requests);
    }
}

struct Rig {
    handle: BatchHandle,
    answers: Answers,
    ended: Arc<Mutex<Vec<u64>>>,
    extra: Arc<AtomicUsize>,
    // after the handle: the worker's drop waits for the batcher, which waits for the handles
    _worker: Worker,
}

fn small() -> BatcherOptions {
    BatcherOptions { block_size: 8, step: ChunkSize::Fixed(24), blocks: 16, ..BatcherOptions::default() }
}

/// A batcher of a [`Toy`] with an [`Oracle`]; up to 24 proposed tokens for a sequence in a step
/// and `step_tokens` over all.
fn rig_with(kind: Kind, peaked: bool, pattern: Option<Pattern>, step_tokens: usize, options: BatcherOptions) -> Rig {
    rig_adapting(kind, peaked, pattern, step_tokens, options, false, None)
}

/// [`rig_with`], with [`Speculation::adaptive`] or not, and the model's steps taking `delay`
/// ([`Toy::delay`]).
fn rig_adapting(
    kind: Kind,
    peaked: bool,
    pattern: Option<Pattern>,
    step_tokens: usize,
    options: BatcherOptions,
    adaptive: bool,
    delay: Option<(Duration, Duration)>,
) -> Rig {
    let worker = Worker::spawn("speculative").unwrap();
    let extra = Arc::new(AtomicUsize::new(0));
    let counted = extra.clone();
    let model = worker.own(move || Ok(Toy { kind, peaked, extra: counted, skewed: false, delay })).unwrap();
    let answers: Answers = Arc::new(Mutex::new(HashMap::new()));
    let ended = Arc::new(Mutex::new(Vec::new()));
    let speculation = pattern.map(|pattern| Speculation {
        proposer: Box::new(Oracle { answers: answers.clone(), pattern, ended: ended.clone() }),
        max_tokens: 24,
        step_tokens,
        adaptive,
    });
    let handle = Batcher::spawn(&worker, model, BatcherOptions { speculation, ..options }).unwrap();
    Rig { handle, answers, ended, extra, _worker: worker }
}

fn rig(kind: Kind, pattern: Pattern) -> Rig {
    rig_with(kind, true, Some(pattern), 64, small())
}

impl Rig {
    /// Tells the oracle the answer to `tokens`, and returns it.
    fn knows(&self, tokens: &[u32], count: usize) -> Vec<u32> {
        let answer = expected(tokens, count);
        self.answers.lock().unwrap().insert(tokens.to_vec(), answer.clone());
        answer
    }

    /// One request, with up to `speculate` proposed tokens a step: its tokens.
    fn run(&self, tokens: &[u32], count: usize, speculate: u32) -> Vec<u32> {
        let mut request = Request::new(tokens.to_vec(), count as u32);
        request.speculate = speculate;
        self.handle.submit(request).unwrap().map(|t| t.unwrap()).collect()
    }

    /// The batcher's counters once the step that sent the last token has ended.
    fn settled(&self) -> BatchStats {
        let start = Instant::now();
        loop {
            let stats = self.handle.stats();
            if (stats.running == 0 && stats.steps > 0) || start.elapsed() > Duration::from_secs(10) {
                return stats;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

const KINDS: [Kind; 5] = [
    Kind::Attention(32),
    Kind::Attention(16),
    Kind::State { inside: true },
    Kind::State { inside: false },
    Kind::Settled,
];

#[test]
fn proposals_change_no_token() {
    // up to 1, 3, 7 and 20 proposed tokens a step: inside a block of 8, to its end, across three
    for kind in KINDS {
        let patterns = [Pattern::All, Pattern::Wrong].into_iter().chain((0..12).map(Pattern::Mixed));
        for pattern in patterns {
            let rig = rig(kind, pattern);
            for (i, speculate) in [1u32, 3, 7, 20].into_iter().enumerate() {
                let tokens = prompt(5 + 9 * i, 3 + i as u32);
                let count = 41 + 3 * i;
                let answer = rig.knows(&tokens, count);
                assert_eq!(rig.run(&tokens, count, speculate), answer, "{kind:?} {pattern:?} {speculate}");
            }
            let stats = rig.settled();
            assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{kind:?} {pattern:?}: {stats:?}");
            // a model with state that does not keep it inside a span reads no proposed token
            if kind == (Kind::State { inside: false }) {
                assert_eq!((stats.verified, stats.proposed), (0, 0), "{kind:?} {pattern:?}: {stats:?}");
                continue;
            }
            match pattern {
                Pattern::All => {
                    assert!(stats.proposed > 100 && stats.accepted == stats.proposed, "{kind:?}: {stats:?}");
                    // 176 tokens: one a step for the first of each request, then 2, 4, 8 and 21 a step
                    assert!(stats.steps < 90, "{kind:?}: {stats:?}");
                }
                Pattern::Wrong => assert!(stats.proposed > 100 && stats.accepted == 0, "{kind:?}: {stats:?}"),
                Pattern::Mixed(_) => {
                    assert!(stats.accepted > 0 && stats.accepted < stats.proposed, "{kind:?} {pattern:?}: {stats:?}")
                }
            }
        }
    }
}

#[test]
fn lengths_and_stops_end_inside_accepted_tokens() {
    for kind in KINDS {
        let rig = rig(kind, Pattern::All);
        let tokens = prompt(13, 2);
        // every length from one token on, with more proposed than are left
        for count in 1..=12 {
            let answer = rig.knows(&tokens, count);
            assert_eq!(rig.run(&tokens, count, 8), answer, "{kind:?} {count}");
        }
        // a stop sequence of two tokens that ends inside a run of accepted tokens
        let answer = rig.knows(&tokens, 40);
        for end in [2, 5, 9, 17] {
            let mut request = Request::new(tokens.clone(), 40);
            request.speculate = 6;
            request.stop = vec![answer[end - 1..=end].to_vec()];
            let got: Vec<u32> = rig.handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
            assert_eq!(got, answer[..=end], "{kind:?} stop at {end}");
        }
        let stats = rig.settled();
        assert_eq!((stats.running, stats.held), (0, 0), "{kind:?}: {stats:?}");
    }
}

#[test]
fn other_requests_in_the_batcher_get_their_tokens() {
    for kind in [Kind::Attention(32), Kind::State { inside: true }, Kind::Settled] {
        for seed in 0..3 {
            let rig = Arc::new(rig(kind, Pattern::Mixed(100 + seed)));
            let mut threads = Vec::new();
            for i in 0..12usize {
                let rig = rig.clone();
                threads.push(std::thread::spawn(move || {
                    // arrivals spread over the steps of the others; two in three with proposals
                    std::thread::sleep(Duration::from_millis(3 * i as u64));
                    let tokens = prompt(1 + i * 9, i as u32 + 20 * seed as u32);
                    let count = 9 + (i * 5) % 31;
                    let answer = rig.knows(&tokens, count);
                    let speculate = [0, 4, 11][i % 3];
                    assert_eq!(rig.run(&tokens, count, speculate), answer, "{kind:?} request {i}");
                }));
            }
            for thread in threads {
                thread.join().unwrap();
            }
            let stats = rig.settled();
            assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{kind:?}: {stats:?}");
            assert!(stats.accepted > 0 && stats.accepted < stats.proposed, "{kind:?}: {stats:?}");
        }
    }
}

#[test]
fn a_step_reads_no_more_proposed_tokens_than_its_bound() {
    // four requests that each ask for 6 tokens a step, in a batcher that reads 8 in a step
    let rig = Arc::new(rig_with(Kind::Attention(32), true, Some(Pattern::All), 8, small()));
    let threads: Vec<_> = (0..4)
        .map(|i| {
            let rig = rig.clone();
            std::thread::spawn(move || {
                let tokens = prompt(6 + i, i as u32);
                let answer = rig.knows(&tokens, 60);
                assert_eq!(rig.run(&tokens, 60, 6), answer, "request {i}");
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
    let stats = rig.settled();
    let extra = rig.extra.load(Ordering::SeqCst);
    assert!((1..=8).contains(&extra), "{extra} proposed tokens in a step");
    assert_eq!(stats.accepted, stats.proposed, "{stats:?}");
}

/// A step smaller than what is proposed: the prompt of another request is still read, at half
/// the step at least, while the first request's proposals are accepted one after the other.
#[test]
fn proposed_tokens_leave_half_a_step_to_prompts() {
    let options = BatcherOptions { step: ChunkSize::Fixed(8), ..small() };
    let rig = Arc::new(rig_with(Kind::Attention(32), true, Some(Pattern::All), 64, options));
    let long = prompt(5, 1);
    let answer = rig.knows(&long, 900);
    let mut request = Request::new(long.clone(), 900);
    request.speculate = 20;
    let mut generation = rig.handle.submit(request).unwrap();
    let mut got: Vec<u32> = generation.by_ref().take(30).map(|t| t.unwrap()).collect();
    // a prompt of 60 tokens beside it: 3 tokens of it a step (half of the 7 the step has left),
    // 20 steps or so, in which the first request gets 4 tokens each
    let other = prompt(60, 2);
    let expected_other = rig.knows(&other, 3);
    let second = {
        let (rig, other) = (rig.clone(), other.clone());
        std::thread::spawn(move || rig.run(&other, 3, 0))
    };
    let mut before = None;
    for token in generation.by_ref() {
        got.push(token.unwrap());
        if before.is_none() && second.is_finished() {
            before = Some(got.len());
        }
    }
    assert_eq!(second.join().unwrap(), expected_other);
    assert_eq!(got, answer);
    let before = before.expect("the second request ended only after the first");
    assert!(before < 600, "the second request ended when the first had {before} of its 900 tokens");
    let stats = rig.settled();
    assert_eq!(stats.accepted, stats.proposed, "{stats:?}");
    // and with nothing else to read, a step has more proposed tokens than the step's size
    assert!(rig.extra.load(Ordering::SeqCst) >= 16, "{} proposed tokens in a step", rig.extra.load(Ordering::SeqCst));
}

#[test]
fn proposed_tokens_preempt_nobody() {
    // 8 blocks of 8 and no more: two requests of 20 and 10 tokens that end at 31 and 21
    // positions hold 7 blocks; 20 proposed tokens would take more
    let options = BatcherOptions { blocks: 8, max_blocks: 8, ..small() };
    let rig = Arc::new(rig_with(Kind::Attention(32), true, Some(Pattern::Wrong), 64, options));
    let threads: Vec<_> = [(20usize, 20u32), (10, 0)]
        .into_iter()
        .map(|(length, speculate)| {
            let rig = rig.clone();
            std::thread::spawn(move || {
                let tokens = prompt(length, length as u32);
                let answer = rig.knows(&tokens, 12);
                assert_eq!(rig.run(&tokens, 12, speculate), answer, "prompt of {length}");
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
    let stats = rig.settled();
    assert_eq!(stats.preempted, 0, "{stats:?}");
    assert!(stats.proposed > 0, "{stats:?}");
}

#[test]
fn a_cancelled_request_lets_go_of_everything() {
    for kind in [Kind::Attention(32), Kind::State { inside: true }, Kind::Settled] {
        let rig = rig(kind, Pattern::Mixed(7));
        let tokens = prompt(40, 1);
        let answer = rig.knows(&tokens, 1000);
        let mut request = Request::new(tokens.clone(), 1000);
        request.speculate = 5;
        let mut generation = rig.handle.submit(request).unwrap();
        let id = generation.id();
        let got: Vec<u32> = generation.by_ref().take(23).map(|t| t.unwrap()).collect();
        assert_eq!(got, answer[..23], "{kind:?}");
        drop(generation);
        let start = Instant::now();
        while rig.handle.stats().held > 0 && start.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(2));
        }
        let stats = rig.handle.stats();
        assert_eq!((stats.running, stats.held), (0, 0), "{kind:?}: {stats:?}");
        // the proposer is told at the next step, and the next request is not disturbed
        let other = prompt(11, 9);
        let answer = rig.knows(&other, 30);
        assert_eq!(rig.run(&other, 30, 5), answer, "{kind:?}");
        assert!(rig.ended.lock().unwrap().contains(&id), "{kind:?}");
    }
}

/// With the keys and values packed: a position's packed form is its own, so the positions of
/// tokens that were not accepted are written over like any other. The model's values are a token
/// and zeros, which 16 levels hold exactly.
#[test]
fn packed_blocks_take_proposed_tokens() {
    let q = |bits| Some(Quantization::Affine { group_size: 32, bits });
    for (kv, key) in [(q(8), None), (q(4), None), (q(4), q(8))] {
        let options = BatcherOptions { kv_quantization: kv, key_quantization: key, ..small() };
        let rig = rig_with(Kind::Attention(32), true, Some(Pattern::Mixed(3)), 64, options);
        for (i, speculate) in [2u32, 9, 20].into_iter().enumerate() {
            let tokens = prompt(7 + 10 * i, i as u32);
            let answer = rig.knows(&tokens, 50);
            assert_eq!(rig.run(&tokens, 50, speculate), answer, "{kv:?} {key:?} {speculate}");
        }
        let stats = rig.settled();
        assert!(stats.accepted > 0 && stats.accepted < stats.proposed, "{stats:?}");
    }
}

/// The blocks a request leaves, and the snapshots of its state, are those of the tokens it got:
/// a later request that continues it finds them, in memory and in the files of a disk tier, and
/// gets its own tokens from them.
#[test]
fn prefixes_and_snapshots_are_of_accepted_tokens() {
    for kind in [Kind::Attention(32), Kind::State { inside: true }, Kind::Settled] {
        for pattern in [Pattern::All, Pattern::Wrong, Pattern::Mixed(1), Pattern::Mixed(2)] {
            let dir =
                std::env::temp_dir().join(format!("mlx-rt-speculative-{}-{kind:?}-{pattern:?}", std::process::id()));
            let dir = std::path::PathBuf::from(dir.to_string_lossy().replace([' ', '{', '}', ':', '(', ')'], ""));
            let _ = std::fs::remove_dir_all(&dir);
            let first = prompt(20, 3);
            let (answer, next) = {
                let disk = DiskTier::open(&dir, 1 << 24).unwrap();
                let options = BatcherOptions { step: ChunkSize::Fixed(64), disk: Some(disk), ..small() };
                let rig = rig_with(kind, true, Some(pattern), 64, options);
                // a prompt of 20 tokens and 29 out: decoding reads positions 20 to 47, through
                // the ends of the blocks at 24, 32, 40 and 48
                let answer = rig.knows(&first, 29);
                assert_eq!(rig.run(&first, 29, 5), answer, "{kind:?} {pattern:?}");
                // the next turn, the prompt and the answer and more, resumes at the end of the
                // answer's last full block
                let next = [&first[..], &answer[..], &prompt(6, 7)[..]].concat();
                let expected = rig.knows(&next, 9);
                let mut request = Request::new(next.clone(), 9);
                request.speculate = 5;
                let mut generation = rig.handle.submit(request).unwrap();
                let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
                assert_eq!(got, expected, "{kind:?} {pattern:?}");
                assert_eq!(generation.cached(), Some(48), "{kind:?} {pattern:?}");
                (answer, next)
            };
            // a later batcher, without proposals, with the files the first one left
            let disk = DiskTier::open(&dir, 1 << 24).unwrap();
            assert!(disk.len() >= 6, "{kind:?} {pattern:?}: {} files", disk.len());
            let options = BatcherOptions { step: ChunkSize::Fixed(64), disk: Some(disk), ..small() };
            let rig = rig_with(kind, true, None, 64, options);
            let longer = [&next[..], &prompt(30, 8)[..]].concat();
            let mut generation = rig.handle.submit(Request::new(longer.clone(), 7)).unwrap();
            let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
            assert_eq!(got, expected(&longer, 7), "{kind:?} {pattern:?}");
            let cached = generation.cached().unwrap();
            assert!(cached >= 48 && cached % 8 == 0, "{kind:?} {pattern:?}: {cached} cached");
            // and one that shares the first turn's answer only as far as its 20th token
            let shared = [&first[..], &answer[..20], &prompt(9, 5)[..]].concat();
            let mut generation = rig.handle.submit(Request::new(shared.clone(), 7)).unwrap();
            let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
            assert_eq!(got, expected(&shared, 7), "{kind:?} {pattern:?}");
            drop(generation);
            drop(rig);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// Two requests with the same prompt, one with proposals and one without, share the prompt's
/// blocks while both run: the tokens proposed for one are never in a block the other reads.
#[test]
fn a_shared_prefix_is_not_written_by_proposals() {
    let rig = Arc::new(rig(Kind::Attention(32), Pattern::Wrong));
    let tokens = prompt(40, 6);
    let answer = rig.knows(&tokens, 30);
    assert_eq!(rig.run(&tokens, 30, 0), answer);
    let threads: Vec<_> = [9u32, 0, 20]
        .into_iter()
        .map(|speculate| {
            let (rig, tokens, answer) = (rig.clone(), tokens.clone(), answer.clone());
            std::thread::spawn(move || {
                let mut request = Request::new(tokens, 30);
                request.speculate = speculate;
                let mut generation = rig.handle.submit(request).unwrap();
                let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
                assert_eq!(got, answer, "{speculate}");
                // the first run's blocks, up to the last token of the prompt
                assert_eq!(generation.cached(), Some(32), "{speculate}");
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
}

/// A draw depends on the seed and the token's index: a token drawn behind proposed tokens is the
/// token drawn without them, so sampled output is checked like greedy output.
#[test]
fn drawn_tokens_are_those_drawn_without_proposals() {
    let samplings = [
        Sampling::temperature(1.0, 42),
        Sampling { top_k: Some(20), ..Sampling::temperature(0.8, 7) },
        Sampling { top_p: Some(0.9), min_p: Some(0.02), ..Sampling::temperature(1.3, 8) },
        Sampling { repetition_penalty: Some(1.3), presence_penalty: Some(0.2), ..Sampling::temperature(1.0, 9) },
        Sampling { repetition_penalty: Some(1.5), ..Sampling::greedy() },
    ];
    for kind in [Kind::Attention(32), Kind::State { inside: true }, Kind::Settled] {
        // without proposals, in a batcher of its own
        let plain = rig_with(kind, false, None, 64, small());
        let tokens = prompt(30, 4);
        let drawn: Vec<Vec<u32>> = samplings
            .iter()
            .map(|sampling| {
                let mut request = Request::new(tokens.clone(), 40);
                request.sampling = sampling.clone();
                plain.handle.submit(request).unwrap().map(|t| t.unwrap()).collect()
            })
            .collect();
        assert_ne!(drawn[0], expected(&tokens, 40), "{kind:?}: a draw that is the greedy answer");
        assert_ne!(drawn[0], drawn[1], "{kind:?}");
        for pattern in [Pattern::All, Pattern::Mixed(5), Pattern::Wrong] {
            for (sampling, answer) in samplings.iter().zip(&drawn) {
                let rig = rig_with(kind, false, Some(pattern), 64, small());
                rig.answers.lock().unwrap().insert(tokens.clone(), answer.clone());
                let mut request = Request::new(tokens.clone(), 40);
                request.sampling = sampling.clone();
                request.speculate = 6;
                let got: Vec<u32> = rig.handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
                assert_eq!(&got, answer, "{kind:?} {pattern:?} {sampling:?}");
                let stats = rig.settled();
                // a span whose state the model settles ends at the end of a block at the latest
                let least = if kind == Kind::Settled { 20 } else { 30 };
                match pattern {
                    Pattern::All => assert!(stats.proposed > least && stats.accepted == stats.proposed, "{stats:?}"),
                    Pattern::Wrong => assert_eq!(stats.accepted, 0, "{stats:?}"),
                    Pattern::Mixed(_) => {}
                }
            }
        }
    }
}

/// Adaptive speculation: proposals that are always accepted go on being asked for, and more of
/// them; proposals that never are stop being asked for, but for a probe now and then. The
/// model's steps take 10 ms and 1 more for each row, spent while the step is built, so that
/// what pays is the same on every machine: a step with 3 proposed tokens takes 14 ms against
/// 11 for a plain one, and the plain step after it 11 more, for building it is not hidden
/// behind the step before.
#[test]
fn adaptive_speculation_asks_where_proposals_pay() {
    let delay = Some((Duration::from_millis(10), Duration::from_millis(1)));
    for kind in [Kind::Attention(32), Kind::Settled] {
        for pattern in [Pattern::All, Pattern::Wrong] {
            let rig = rig_adapting(kind, true, Some(pattern), 64, small(), true, delay);
            for i in 0..4 {
                let tokens = prompt(5 + 9 * i, 3 + i as u32);
                let answer = rig.knows(&tokens, 60);
                assert_eq!(rig.run(&tokens, 60, 12), answer, "{kind:?} {pattern:?}");
            }
            let stats = rig.settled();
            match pattern {
                Pattern::All => assert!(stats.proposed > 60 && stats.accepted == stats.proposed, "{kind:?}: {stats:?}"),
                // asked at first for 3, then for 3 again after 16 and 48 steps; and the first
                // request a few more times while the steps with proposals are timed (the first
                // time at a number of rows is not used). The times are measured ones: on a
                // busy machine a slow plain step makes proposals look worth more, and 71 were
                // seen where 60 was the bound. Asked every step, it would be 12 a step, 2880.
                Pattern::Wrong => assert!(stats.proposed <= 120 && stats.accepted == 0, "{kind:?}: {stats:?}"),
                Pattern::Mixed(_) => {}
            }
        }
    }
}

struct Passing;

impl LogitsHook for Passing {
    fn logits(&mut self, _rows: &[HookRow], logits: Array) -> Result<Array> {
        Ok(logits)
    }
}

#[test]
fn a_logits_hook_sees_every_token_before_the_next() {
    let options = BatcherOptions { hook: Some(Box::new(Passing)), ..small() };
    let rig = rig_with(Kind::Attention(32), true, Some(Pattern::All), 64, options);
    let tokens = prompt(9, 1);
    let answer = rig.knows(&tokens, 30);
    assert_eq!(rig.run(&tokens, 30, 8), answer);
    let stats = rig.settled();
    assert_eq!((stats.verified, stats.proposed), (0, 0), "{stats:?}");
}

/// Prompt lookup through the batcher. The model's tokens double modulo 61 from the first on, so
/// they repeat every 60: from the 63rd on, the last two tokens occurred before and what followed
/// them then follows them now.
#[test]
fn prompt_lookup_proposes_what_followed_before() {
    for kind in [Kind::Attention(32), Kind::State { inside: true }, Kind::Settled] {
        let worker = Worker::spawn("lookup").unwrap();
        let extra = Arc::new(AtomicUsize::new(0));
        let model = worker.own(move || Ok(Toy { kind, peaked: true, extra, skewed: false, delay: None })).unwrap();
        let speculation =
            Speculation { adaptive: false, ..Speculation::new(PromptLookup { max_ngram: 3, min_ngram: 2 }) };
        let options = BatcherOptions { speculation: Some(speculation), ..small() };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        let tokens = vec![1u32];
        let mut request = Request::new(tokens.clone(), 240);
        request.speculate = 8;
        let got: Vec<u32> = handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(&tokens, 240), "{kind:?}");
        let start = Instant::now();
        while handle.stats().running > 0 && start.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let stats = handle.stats();
        // nothing to look up in the first 62 tokens; after them 9 tokens a step
        assert!(stats.accepted >= 150 && stats.accepted == stats.proposed, "{kind:?}: {stats:?}");
        assert!(stats.steps < 62 + 30, "{kind:?}: {stats:?}");
        drop(handle);
        drop(worker);
    }
}

/// What the skewed model gives for a sequence: its next `count` tokens, each from the sum of the
/// tokens before it.
fn skewed(tokens: &[u32], count: usize) -> Vec<u32> {
    let mut sum: u64 = tokens.iter().map(|&t| t as u64).sum();
    let mut out = Vec::new();
    for _ in 0..count {
        let next = ((sum + (sum % 4 == 0) as u64) % VOCABULARY as u64) as u32;
        out.push(next);
        sum += next as u64;
    }
    out
}

/// A proposer whose proposals are counted when they are not what its model gives for the
/// sequence asked about: a draft model whose cache or state is not where the sequence ends
/// proposes something else.
struct Checked<P: Proposer> {
    inner: P,
    skewed: bool,
    wrong: Arc<AtomicUsize>,
    proposed: Arc<AtomicUsize>,
}

impl<P: Proposer> Proposer for Checked<P> {
    fn propose(&mut self, cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>> {
        let proposals = self.inner.propose(cx, asks)?;
        for (ask, proposal) in asks.iter().zip(&proposals) {
            let right = match self.skewed {
                true => skewed(ask.tokens, proposal.len()),
                false => expected(ask.tokens, proposal.len()),
            };
            if proposal.len() > ask.most || *proposal != right {
                self.wrong.fetch_add(1, Ordering::SeqCst);
            }
            self.proposed.fetch_add(proposal.len(), Ordering::SeqCst);
        }
        Ok(proposals)
    }

    fn ended(&mut self, cx: &mut Cx<'_>, requests: &[u64]) {
        self.inner.ended(cx, requests)
    }
}

struct DraftRig {
    handle: BatchHandle,
    wrong: Arc<AtomicUsize>,
    proposed: Arc<AtomicUsize>,
    _worker: Worker,
}

/// A batcher of a [`Toy`] of `kind` with a draft model of `draft`, the same model or the skewed
/// one, whose proposals are checked against what it should give.
fn draft_rig(kind: Kind, draft: Kind, is_skewed: bool, peaked: bool, options: DraftOptions) -> DraftRig {
    let worker = Worker::spawn("draft").unwrap();
    let extra = Arc::new(AtomicUsize::new(0));
    let (first, second) = (extra.clone(), extra);
    let model = worker.own(move || Ok(Toy { kind, peaked, extra: first, skewed: false, delay: None })).unwrap();
    let small_model = worker
        .own(move || Ok(Toy { kind: draft, peaked: true, extra: second, skewed: is_skewed, delay: None }))
        .unwrap();
    let (wrong, proposed) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let proposer = Checked {
        inner: Draft::new(small_model, options),
        skewed: is_skewed,
        wrong: wrong.clone(),
        proposed: proposed.clone(),
    };
    let speculation =
        Some(Speculation { proposer: Box::new(proposer), max_tokens: 24, step_tokens: 64, adaptive: false });
    let handle = Batcher::spawn(&worker, model, BatcherOptions { speculation, ..small() }).unwrap();
    DraftRig { handle, wrong, proposed, _worker: worker }
}

fn draft_options() -> DraftOptions {
    DraftOptions { block_size: 8, blocks: 4, max_blocks: 256, max_sequences: 16, catch_up: 16, budget: None }
}

impl DraftRig {
    fn settled(&self) -> BatchStats {
        let start = Instant::now();
        loop {
            let stats = self.handle.stats();
            if (stats.running == 0 && stats.steps > 0) || start.elapsed() > Duration::from_secs(10) {
                return stats;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// A draft model that is the model itself proposes what the model picks: everything is accepted,
/// through the draft model's own cache and state, read in pieces of 16 tokens and put back after
/// every call. One that is another model is right where the two agree.
#[test]
fn a_draft_model_proposes_its_own_next_tokens() {
    let drafts =
        [Kind::Attention(32), Kind::Attention(16), Kind::State { inside: false }, Kind::State { inside: true }];
    for kind in [Kind::Attention(32), Kind::State { inside: true }, Kind::Settled] {
        for draft in drafts {
            for is_skewed in [false, true] {
                let rig = draft_rig(kind, draft, is_skewed, true, draft_options());
                for (i, speculate) in [1u32, 2, 5, 12].into_iter().enumerate() {
                    // prompts shorter and longer than what the draft model reads in a call
                    let tokens = prompt(3 + 23 * i, 2 + i as u32);
                    let mut request = Request::new(tokens.clone(), 60);
                    request.speculate = speculate;
                    let got: Vec<u32> = rig.handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
                    assert_eq!(got, expected(&tokens, 60), "{kind:?} {draft:?} {is_skewed} {speculate}");
                }
                let stats = rig.settled();
                let label = format!("{kind:?} {draft:?} skewed {is_skewed}: {stats:?}");
                assert_eq!(rig.wrong.load(Ordering::SeqCst), 0, "{label}");
                assert_eq!(rig.proposed.load(Ordering::SeqCst) as u64, stats.proposed, "{label}");
                assert!(stats.proposed > 100, "{label}");
                match is_skewed {
                    false => assert_eq!(stats.accepted, stats.proposed, "{label}"),
                    true => assert!(stats.accepted > 0 && stats.accepted < stats.proposed, "{label}"),
                }
            }
        }
    }
}

/// Requests that join and leave, some cancelled, with a draft model for all of them; and a
/// model that draws its tokens, so that the draft model's best tokens are mostly not accepted
/// and it goes back after every call.
#[test]
fn a_draft_model_follows_many_requests() {
    for (kind, draft) in [
        (Kind::Attention(32), Kind::State { inside: false }),
        (Kind::State { inside: true }, Kind::Attention(32)),
        (Kind::Settled, Kind::Attention(32)),
    ] {
        for peaked in [true, false] {
            // room for 6 requests in the draft model's cache: the others get no proposals
            let options = DraftOptions { max_sequences: 6, ..draft_options() };
            let rig = Arc::new(draft_rig(kind, draft, false, peaked, options));
            let mut threads = Vec::new();
            for i in 0..12usize {
                let rig = rig.clone();
                threads.push(std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(3 * i as u64));
                    let tokens = prompt(1 + i * 9, i as u32);
                    let count = 9 + (i * 5) % 31;
                    let mut request = Request::new(tokens.clone(), if i % 4 == 3 { 1000 } else { count as u32 });
                    request.speculate = [0, 3, 7][i % 3];
                    if !peaked {
                        request.sampling = Sampling::temperature(1.0, i as u64);
                    }
                    let mut generation = rig.handle.submit(request).unwrap();
                    let got: Vec<u32> = generation.by_ref().take(count).map(|t| t.unwrap()).collect();
                    // one in four is dropped here, mid-generation
                    drop(generation);
                    match peaked {
                        true => assert_eq!(got, expected(&tokens, count), "{kind:?} request {i}"),
                        false => assert_eq!(got.len(), count, "{kind:?} request {i}"),
                    }
                }));
            }
            for thread in threads {
                thread.join().unwrap();
            }
            let start = Instant::now();
            while rig.handle.stats().held > 0 && start.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(2));
            }
            let stats = rig.settled();
            let label = format!("{kind:?} peaked {peaked}: {stats:?}");
            assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{label}");
            assert_eq!(rig.wrong.load(Ordering::SeqCst), 0, "{label}");
            assert!(stats.proposed > 50, "{label}");
            match peaked {
                true => assert_eq!(stats.accepted, stats.proposed, "{label}"),
                false => assert!(stats.accepted < stats.proposed, "{label}"),
            }
        }
    }
}

/// The same draws with a draft model as without: a request that draws its tokens gets them.
#[test]
fn a_draft_model_changes_no_drawn_token() {
    for kind in [Kind::Attention(32), Kind::State { inside: true }, Kind::Settled] {
        let plain = rig_with(kind, false, None, 64, small());
        let rig = draft_rig(kind, Kind::Attention(32), false, false, draft_options());
        for seed in 0..4u64 {
            let tokens = prompt(20 + seed as usize, 4);
            let run = |handle: &BatchHandle, speculate: u32| -> Vec<u32> {
                let mut request = Request::new(tokens.clone(), 50);
                request.sampling = Sampling { top_k: Some(4), ..Sampling::temperature(1.0, seed) };
                request.speculate = speculate;
                handle.submit(request).unwrap().map(|t| t.unwrap()).collect()
            };
            assert_eq!(run(&rig.handle, 4), run(&plain.handle, 0), "{kind:?} seed {seed}");
        }
        let stats = rig.settled();
        assert!(stats.proposed > 100 && stats.accepted < stats.proposed, "{kind:?}: {stats:?}");
        assert_eq!(rig.wrong.load(Ordering::SeqCst), 0, "{kind:?}");
    }
}
