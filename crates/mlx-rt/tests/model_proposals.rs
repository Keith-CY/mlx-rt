//! Proposals made by the model that is served ([`BatchModel::propose`], [`ModelProposer`]):
//! whatever its head proposes, a request's tokens are those it gets without proposals.
//!
//! The model is that of `speculative.rs` read by attention: the next token is the sum of the
//! sequence's tokens modulo the vocabulary. Its head knows the token after the one a row picks
//! (the sum with that token added) and gives it right, wrong, or wrong at some places.
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mlx_rt::serve::{
    Ask, Attend, Batch, BatchHandle, BatchModel, BatchStats, Batcher, BatcherOptions, CacheView, CopyLookup, DraftRow,
    FrequencyPenalty, HookRow, LayerCache, LogitsHook, ModelProposer, Pick, PromptLookup, Request, Sampling,
    Speculation,
};
use mlx_rt::{Array, ChunkSize, Cx, Dtype, Result, Worker};

const VOCABULARY: i32 = 61;
const DIM: i32 = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Head {
    /// No head: the model does not propose
    None,
    /// The token after the picked one
    Right,
    /// Another token
    Wrong,
    /// Another token where the sum so far is a multiple of three
    Mixed,
    /// No head: the model drafts the four tokens it would give next, were nothing in their way
    Drafts,
    /// The token after the picked one, and from it the tokens after
    Further,
    /// As `Further`, with another token where the sum so far is a multiple of three
    FurtherMixed,
    /// As `Further`, giving each of its tokens a chance of 0.7
    Unsure,
}

/// The score of the one token `Head::Unsure` proposes, beside 60 others at 0: a chance of 0.7.
const UNSURE: f32 = 4.94;

/// What the head was called with, for the tests to look at.
#[derive(Default)]
struct Seen {
    /// Calls with no row wanted, and with some
    quiet: AtomicUsize,
    asked: AtomicUsize,
    /// For every span that does not sample: the position of its last token, and the token
    /// [`Batch::next`] gave after it
    next: Mutex<Vec<(i32, Option<u32>)>>,
    /// The most rows a call wanted
    most: AtomicUsize,
    /// Calls that went on from a proposal, and the most positions one was beyond its sequence
    further: AtomicUsize,
    deepest: AtomicUsize,
}

struct Toy {
    head: Head,
    seen: Arc<Seen>,
}

impl Toy {
    /// One row of scores per row of `sums`, the token `sum mod vocabulary` far the highest.
    fn scores(&self, sums: &Array) -> Result<Array> {
        let next = sums.reshape(&[-1, 1])?;
        let next = next.sub(&next.div(&Array::scalar(VOCABULARY as f32)?)?.floor()?.mul_scalar(VOCABULARY as f32)?)?;
        let ids = Array::arange(0.0, VOCABULARY as f64, 1.0, Dtype::Float32)?.reshape(&[1, VOCABULARY])?;
        ids.eq(&next)?.astype(Dtype::Float32)?.mul_scalar(30.0)
    }

    /// The head's scores: the model's, or lower ones for a head that is not sure.
    fn head_scores(&self, sums: &Array) -> Result<Array> {
        match self.head {
            Head::Unsure => self.scores(sums)?.mul_scalar(UNSURE / 30.0),
            _ => self.scores(sums),
        }
    }

    /// One for the rows whose sum the head is wrong at, zero for the others.
    fn off(&self, sums: &Array) -> Result<Array> {
        let third = sums.sub(&sums.div(&Array::scalar(3.0f32)?)?.floor()?.mul_scalar(3.0)?)?;
        match self.head {
            Head::Wrong => sums.mul_scalar(0.0)?.add_scalar(1.0),
            Head::Mixed | Head::FurtherMixed => third.eq(&Array::scalar(0.0f32)?)?.astype(Dtype::Float32),
            _ => sums.mul_scalar(0.0),
        }
    }
}

impl BatchModel for Toy {
    fn layers(&self) -> Vec<LayerCache> {
        vec![LayerCache::Attention { kv_heads: 1, head_dim: DIM, dtype: Dtype::Float32, window: None }]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [7; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let count = batch.len() as i32;
        let ids = batch.tokens()?.astype(Dtype::Float32)?;
        let mask: Vec<f32> = (0..DIM).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let values = ids.reshape(&[count, 1, 1])?.mul(&Array::from_f32(&mask, &[1, 1, DIM])?)?;
        let queries = Array::zeros(&[count, 1, DIM], Dtype::Float32)?;
        let mean = cache.attend(0, &queries, &values, &values, &Attend::new(1.0))?;
        // the sum of the tokens so far: the mean times the number of positions
        let positions = batch.positions()?.astype(Dtype::Float32)?.add_scalar(1.0)?;
        let sum = mean.reshape(&[count, DIM])?.range(1, 0..1)?.reshape(&[count])?.mul(&positions)?.round(0)?;
        let rows = sum.take(batch.sample_rows()?, 0)?;
        cache.put_aside(0, vec![rows.clone()]);
        self.scores(&rows)
    }

    fn proposes(&self) -> bool {
        !matches!(self.head, Head::None | Head::Drafts)
    }

    fn drafts(&self) -> bool {
        self.head == Head::Drafts
    }

    fn draft(&self, _cx: &mut Cx<'_>, asks: &[Ask<'_>], rows: &[DraftRow], _pick: Pick<'_>) -> Result<Vec<Vec<u32>>> {
        assert_eq!(asks.len(), rows.len());
        Ok(asks.iter().map(|ask| expected(ask.tokens, ask.most.min(4))).collect())
    }

    fn propose(
        &self,
        _cx: &mut Cx<'_>,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        picked: &Array,
        wanted: &[usize],
    ) -> Result<Option<Array>> {
        for (i, span) in batch.spans().iter().enumerate() {
            if !span.sample {
                self.seen.next.lock().unwrap().push((span.position + span.len as i32 - 1, batch.next(i)));
            } else {
                assert_eq!(batch.next(i), None, "a span that samples has no next token yet");
            }
        }
        assert_eq!(picked.shape(), [batch.samples() as i32]);
        assert!(wanted.windows(2).all(|pair| pair[0] < pair[1]) && wanted.iter().all(|&row| row < batch.samples()));
        self.seen.most.fetch_max(wanted.len(), Ordering::SeqCst);
        if wanted.is_empty() {
            self.seen.quiet.fetch_add(1, Ordering::SeqCst);
            return Ok(None);
        }
        self.seen.asked.fetch_add(1, Ordering::SeqCst);
        let [sums]: [Array; 1] = cache.aside(0).unwrap().to_vec().try_into().unwrap();
        // the sum once the picked token is read: the token after it
        let after = sums.add(&picked.astype(Dtype::Float32)?)?;
        let wanted: Vec<i32> = wanted.iter().map(|&row| row as i32).collect();
        let after = after.take(&Array::from_i32(&wanted, &[wanted.len() as i32])?, 0)?;
        // what the head goes on from: the sum with the picked token
        cache.put_aside(0, vec![sums, after.reshape(&[-1, 1])?]);
        Ok(Some(self.head_scores(&after.add(&self.off(&after)?)?)?))
    }

    fn proposes_further(&self) -> bool {
        matches!(self.head, Head::Further | Head::FurtherMixed | Head::Unsure)
    }

    fn proposal_state(&self, cache: &CacheView<'_>) -> Option<Array> {
        cache.aside(0)?.get(1).cloned()
    }

    fn propose_further(
        &self,
        _cx: &mut Cx<'_>,
        batch: &Batch,
        _cache: &mut CacheView<'_>,
        state: &Array,
        depth: usize,
    ) -> Result<Option<(Array, Array)>> {
        assert!(batch.spans().iter().all(|span| span.len == 1 && span.sample));
        assert_eq!(state.shape(), [batch.len() as i32, 1]);
        self.seen.further.fetch_add(1, Ordering::SeqCst);
        self.seen.deepest.fetch_max(depth, Ordering::SeqCst);
        // the sum once the proposed token is read: the token after it
        let sums = state.reshape(&[-1])?.add(&batch.tokens()?.astype(Dtype::Float32)?)?;
        Ok(Some((self.head_scores(&sums.add(&self.off(&sums)?)?)?, sums.reshape(&[-1, 1])?)))
    }
}

/// What the model gives: the running sums of the tokens, modulo the vocabulary.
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

struct Rig {
    handle: BatchHandle,
    seen: Arc<Seen>,
    _worker: Worker,
}

fn rig(head: Head, speculation: Option<Speculation>) -> Rig {
    rig_hooked(head, speculation, None)
}

fn rig_hooked(head: Head, speculation: Option<Speculation>, hook: Option<Box<dyn LogitsHook>>) -> Rig {
    let worker = Worker::spawn("model proposals").unwrap();
    let seen = Arc::new(Seen::default());
    let shared = seen.clone();
    let model = worker.own(move || Ok(Toy { head, seen: shared })).unwrap();
    let options = BatcherOptions {
        block_size: 8,
        step: ChunkSize::Fixed(24),
        blocks: 16,
        speculation,
        hook,
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    Rig { handle, seen, _worker: worker }
}

fn always(proposer: ModelProposer) -> Option<Speculation> {
    Some(Speculation { adaptive: false, ..Speculation::new(proposer) })
}

impl Rig {
    fn run(&self, tokens: &[u32], count: usize, speculate: u32) -> Vec<u32> {
        let mut request = Request::new(tokens.to_vec(), count as u32);
        request.speculate = speculate;
        self.handle.submit(request).unwrap().map(|t| t.unwrap()).collect()
    }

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

#[test]
fn the_models_proposals_change_no_token() {
    for head in [Head::Right, Head::Wrong, Head::Mixed] {
        let rig = rig(head, always(ModelProposer::new()));
        let mut handed = 0;
        for (i, speculate) in [1u32, 3].into_iter().enumerate() {
            // a prompt of several steps (24 tokens a step), and one of less than a block
            for length in [5 + 9 * i, 61] {
                let tokens = prompt(length, 3 + i as u32);
                let count = 41 + 3 * i;
                assert_eq!(rig.run(&tokens, count, speculate), expected(&tokens, count), "{head:?} {speculate}");
                handed += count as u64;
            }
        }
        let stats = rig.settled();
        assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{head:?}: {stats:?}");
        // the model proposes one token whatever a request allows
        assert_eq!(stats.proposed, stats.verified, "{head:?}: {stats:?}");
        match head {
            Head::Right => {
                assert_eq!(stats.accepted, stats.proposed, "{stats:?}");
                // a proposal at every step after a request's first token: two tokens a step
                assert!(stats.proposed * 2 + 8 >= handed, "{stats:?}");
            }
            Head::Wrong => assert!(stats.proposed > 100 && stats.accepted == 0, "{stats:?}"),
            _ => assert!(stats.accepted > 0 && stats.accepted < stats.proposed, "{stats:?}"),
        }
        // every prompt piece that did not end its prompt was given the prompt's next token
        let next = rig.seen.next.lock().unwrap();
        assert!(!next.is_empty());
        for &(position, token) in next.iter() {
            assert!(token.is_some(), "no next token after position {position}");
        }
        assert!(rig.seen.asked.load(Ordering::SeqCst) > 0);
    }
}

#[test]
fn a_prompt_piece_is_given_the_token_after_it() {
    let rig = rig(Head::Right, always(ModelProposer::new()));
    let tokens = prompt(61, 5);
    assert_eq!(rig.run(&tokens, 4, 1), expected(&tokens, 4));
    rig.settled();
    let next = rig.seen.next.lock().unwrap();
    // 61 tokens at 24 a step: pieces end at positions 23 and 47
    let by_position: HashMap<i32, Option<u32>> = next.iter().copied().collect();
    assert_eq!(by_position.get(&23), Some(&Some(tokens[24])), "{next:?}");
    assert_eq!(by_position.get(&47), Some(&Some(tokens[48])), "{next:?}");
    // the head is called for pieces that want nothing, to keep its cache
    assert!(rig.seen.quiet.load(Ordering::SeqCst) >= 2);
}

#[test]
fn requests_that_do_not_speculate_are_asked_nothing() {
    let rig = rig(Head::Right, always(ModelProposer::new()));
    let tokens = prompt(12, 2);
    assert_eq!(rig.run(&tokens, 30, 0), expected(&tokens, 30));
    let stats = rig.settled();
    assert_eq!((stats.verified, stats.proposed), (0, 0), "{stats:?}");
    assert_eq!(rig.seen.most.load(Ordering::SeqCst), 0);
}

/// A hook that leaves the requests with an odd number only token 7, and wants no other.
struct Sevens;

impl LogitsHook for Sevens {
    fn logits(&mut self, rows: &[HookRow], logits: Array) -> Result<Array> {
        let width = logits.shape()[1];
        let only: Vec<f32> = (0..width).map(|id| if id == 7 { 0.0 } else { f32::NEG_INFINITY }).collect();
        let free = vec![0.0f32; width as usize];
        let added: Vec<f32> =
            rows.iter().flat_map(|row| if row.request % 2 == 1 { only.clone() } else { free.clone() }).collect();
        logits.add(&Array::from_f32(&added, &[rows.len() as i32, width])?)
    }

    fn wants(&self, request: u64) -> bool {
        request % 2 == 1
    }
}

/// While a logits hook is at work the model is asked for no proposal, but its head is still
/// called at every step with the tokens picked, the hook's among them: what it keeps of a
/// sequence has no gap. Before and after, the model proposes as without a hook.
#[test]
fn the_head_reads_the_tokens_a_hook_picks() {
    let rig = rig_hooked(Head::Right, always(ModelProposer::new()), Some(Box::new(Sevens)));
    // request 0: not the hook's
    let tokens = prompt(30, 2);
    assert_eq!(rig.run(&tokens, 30, 1), expected(&tokens, 30));
    let before = rig.settled();
    assert!(before.accepted > 10 && before.accepted == before.proposed, "{before:?}");
    let asked = rig.seen.asked.load(Ordering::SeqCst);
    let quiet = rig.seen.quiet.load(Ordering::SeqCst);
    // request 1: the hook's, a prompt of two steps and 20 tokens
    let tokens = prompt(30, 3);
    assert_eq!(rig.run(&tokens, 20, 1), vec![7; 20]);
    let held = rig.settled();
    assert_eq!((held.proposed, held.verified), (before.proposed, before.verified), "{held:?}");
    assert_eq!(rig.seen.asked.load(Ordering::SeqCst), asked);
    // the head was called at each of the request's steps: two of the prompt, the second of which
    // gives the first token, and one for each token after it
    let called = rig.seen.quiet.load(Ordering::SeqCst) - quiet;
    assert!((20..=22).contains(&called), "{called} calls of the head");
    // request 2: as request 0
    let tokens = prompt(30, 4);
    assert_eq!(rig.run(&tokens, 30, 1), expected(&tokens, 30));
    let after = rig.settled();
    assert!(after.accepted >= before.accepted + 10 && after.accepted == after.proposed, "{after:?}");
}

/// What may follow `last` under the rule of [`Ruled`]: after a multiple of 5 only the token 3
/// further, and after any other token those that with it are not one more than a multiple of 4.
fn may_follow(last: u32, token: u32) -> bool {
    match last % 5 == 0 {
        true => token == (last + 3) % VOCABULARY as u32,
        false => (token + last) % 4 != 1,
    }
}

/// What the model gives under the rule: the running sum modulo the vocabulary where it may
/// follow, and where it may not the first token that may (the others score the same).
fn ruled(prompt: &[u32], count: usize) -> Vec<u32> {
    let mut sum: u64 = prompt.iter().map(|&t| t as u64).sum();
    let mut last = *prompt.last().unwrap();
    let mut out = Vec::new();
    for _ in 0..count {
        let natural = (sum % VOCABULARY as u64) as u32;
        let next = match may_follow(last, natural) {
            true => natural,
            false => (0..VOCABULARY as u32).find(|&token| may_follow(last, token)).unwrap(),
        };
        out.push(next);
        sum += next as u64;
        last = next;
    }
    out
}

/// A hook that holds the requests it wants (those with an odd number, or all) to
/// [`may_follow`], by the last of the tokens a row comes after and nothing else; that checks
/// proposed tokens or not, and expects the one token left after a multiple of 5 or not.
#[derive(Clone, Copy)]
struct Ruled {
    all: bool,
    checks: bool,
    expects: bool,
}

impl LogitsHook for Ruled {
    fn logits(&mut self, _rows: &[HookRow], _logits: Array) -> Result<Array> {
        panic!("the batcher calls `logits_after`")
    }

    fn logits_after(&mut self, rows: &[HookRow], seen: &[&[u32]], logits: Array) -> Result<Array> {
        let mut added = Vec::new();
        for (row, seen) in rows.iter().zip(seen) {
            let last = *seen.last().unwrap();
            added.extend((0..VOCABULARY as u32).map(|token| {
                match !self.wants(row.request) || may_follow(last, token) {
                    true => 0.0,
                    false => f32::NEG_INFINITY,
                }
            }));
        }
        logits.add(&Array::from_f32(&added, &[rows.len() as i32, VOCABULARY])?)
    }

    fn wants(&self, request: u64) -> bool {
        self.all || request % 2 == 1
    }

    fn checks_proposed(&self, _request: u64) -> bool {
        self.checks
    }

    fn admits(&mut self, _request: u64, seen: &[u32], proposed: &[u32]) -> usize {
        let mut last = *seen.last().unwrap();
        let mut admitted = 0;
        for &token in proposed {
            if !may_follow(last, token) {
                break;
            }
            admitted += 1;
            last = token;
        }
        admitted
    }

    fn expects(&mut self, _request: u64, seen: &[u32], most: usize) -> Vec<u32> {
        let mut last = *seen.last().unwrap();
        let mut expected = Vec::new();
        while self.expects && last % 5 == 0 && expected.len() < most {
            last = (last + 3) % VOCABULARY as u32;
            expected.push(last);
        }
        expected
    }
}

/// Under a hook that checks proposed tokens the model proposes too: its scores of the token
/// after the one picked are the hook's to change, with that token among those the row comes
/// after, before the proposal is picked from them. The head that knows the model's next token
/// then proposes the token the hook leaves the request, at every step.
#[test]
fn the_models_proposal_is_picked_under_the_hook() {
    for head in [Head::Right, Head::Wrong, Head::Mixed] {
        let hook = Ruled { all: true, checks: true, expects: false };
        let rig = rig_hooked(head, always(ModelProposer::new()), Some(Box::new(hook)));
        let tokens = prompt(12, 2);
        assert_eq!(rig.run(&tokens, 40, 1), ruled(&tokens, 40), "{head:?}");
        let stats = rig.settled();
        match head {
            // where the model's next token may not follow, the head's proposal is still the
            // token the request gets: the first that may. Two tokens a step after the first
            Head::Right => {
                assert!(stats.accepted == stats.proposed && stats.proposed >= 19, "{stats:?}");
                assert!(stats.steps <= 22, "{stats:?}");
            }
            Head::Wrong => assert!(stats.accepted < stats.proposed, "{stats:?}"),
            _ => {}
        }
    }
    // beside a request that is not the hook's
    let hook = Ruled { all: false, checks: true, expects: true };
    let rig = rig_hooked(Head::Right, always(ModelProposer::new()), Some(Box::new(hook)));
    let (free, held) = (prompt(12, 3), prompt(14, 4));
    let submit = |tokens: &[u32]| {
        let mut request = Request::new(tokens.to_vec(), 40);
        request.speculate = 1;
        rig.handle.submit(request).unwrap()
    };
    let (first, second) = (submit(&free), submit(&held));
    assert_eq!((first.id() % 2, second.id() % 2), (0, 1));
    let second = std::thread::spawn(move || second.map(|t| t.unwrap()).collect::<Vec<u32>>());
    assert_eq!(first.map(|t| t.unwrap()).collect::<Vec<u32>>(), expected(&free, 40));
    assert_eq!(second.join().unwrap(), ruled(&held, 40));
    let stats = rig.settled();
    // two tokens a step for each
    assert!(stats.accepted == stats.proposed && stats.proposed >= 36 && stats.steps <= 24, "{stats:?}");
}

/// What the model gives with every token that stands among the last 20 of the sequence (the
/// prompt included) losing `frequency` for each time it is there, and every token seen at all
/// losing `presence`: at each place the token with the highest score (30 for the running sum's
/// token, 0 for the others, less those), the lowest of equal ones.
fn penalised(prompt: &[u32], count: usize, frequency: f32, presence: f32) -> Vec<u32> {
    let mut seen = prompt.to_vec();
    for _ in 0..count {
        let next = expected(&seen, 1)[0];
        let recent = &seen[seen.len().saturating_sub(20)..];
        let score = |token: u32| {
            let times = recent.iter().filter(|&&t| t == token).count() as f32;
            let present = if seen.contains(&token) { presence } else { 0.0 };
            let score = if token == next { 30.0 } else { 0.0 };
            score - frequency * times - present
        };
        let best = (1..VOCABULARY as u32).fold(0, |best, token| if score(token) > score(best) { token } else { best });
        seen.push(best);
    }
    seen.split_off(prompt.len())
}

/// Under the frequency penalty, which checks proposed tokens, and under a presence penalty, the
/// model's proposals change no token: a request gets the tokens it gets without them. Each
/// penalty is above the model's score, so the model's token gives way to another wherever it
/// was seen (22 and 34 of the 48 tokens). Under the frequency
/// penalty the head's scores are the hook's to change, with the picked token among those the
/// row comes after, so the head that knows the model's next token proposes the token the
/// request gets, at every step.
#[test]
fn the_models_proposals_change_no_token_under_penalties() {
    let tokens = prompt(14, 3);
    let frequency = FrequencyPenalty::new(20);
    let reference = penalised(&tokens, 48, 31.0, 0.0);
    assert_ne!(reference, expected(&tokens, 48), "the penalty changes nothing");
    for (head, speculation) in [(Head::None, None), (Head::Right, always(ModelProposer::new()))]
        .into_iter()
        .chain([Head::Wrong, Head::Mixed].map(|head| (head, always(ModelProposer::new()))))
    {
        let rig = rig_hooked(head, speculation, Some(Box::new(frequency.clone())));
        let mut request = Request::new(tokens.clone(), 48);
        request.speculate = 1;
        let (generation, ()) = frequency.submit(Some(31.0), || Ok((rig.handle.submit(request)?, ()))).unwrap();
        assert_eq!(generation.map(|t| t.unwrap()).collect::<Vec<u32>>(), reference, "{head:?}");
        let stats = rig.settled();
        match head {
            Head::None => assert_eq!(stats.proposed, 0, "{stats:?}"),
            Head::Right => assert!(stats.accepted == stats.proposed && stats.proposed >= 23, "{stats:?}"),
            Head::Wrong => assert!(stats.proposed >= 40 && stats.accepted < stats.proposed, "{stats:?}"),
            _ => assert!(stats.proposed > 0, "{stats:?}"),
        }
    }

    let reference = penalised(&tokens, 48, 0.0, 31.0);
    assert_ne!(reference, expected(&tokens, 48), "the penalty changes nothing");
    for head in [Head::None, Head::Right, Head::Wrong, Head::Mixed] {
        let speculation = match head {
            Head::None => None,
            _ => always(ModelProposer::new()),
        };
        let rig = rig(head, speculation);
        let mut request = Request::new(tokens.clone(), 48);
        request.sampling = Sampling { presence_penalty: Some(31.0), ..Sampling::greedy() };
        request.speculate = 1;
        let out: Vec<u32> = rig.handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(out, reference, "{head:?}");
        let stats = rig.settled();
        assert_eq!(stats.proposed > 0, head != Head::None, "{head:?}: {stats:?}");
    }
}

/// A model's draft of several tokens is proposed like any tokens: without a hook all of it is
/// read and holds; under a hook that checks proposed tokens only the tokens the hook admits, one
/// after the other, are read, each row is the hook's to change, and the request gets what it
/// gets without a draft; under a hook that does not check them nothing is proposed.
#[test]
fn a_models_draft_is_checked_under_the_hook() {
    let tokens = prompt(12, 5);
    let rig = rig(Head::Drafts, always(ModelProposer::new()));
    assert_eq!(rig.run(&tokens, 40, 4), expected(&tokens, 40));
    let stats = rig.settled();
    assert!(stats.accepted == stats.proposed && stats.proposed >= 30 && stats.steps <= 12, "{stats:?}");

    for expects in [false, true] {
        let hook = Ruled { all: true, checks: true, expects };
        let rig = rig_hooked(Head::Drafts, always(ModelProposer::new()), Some(Box::new(hook)));
        assert_eq!(rig.run(&tokens, 40, 4), ruled(&tokens, 40), "expects {expects}");
        let stats = rig.settled();
        // the draft is right up to the first token the rule turns away, which is not read
        assert!(stats.proposed > 0 && stats.accepted == stats.proposed && stats.steps < 40, "{stats:?}");
    }

    let hook = Ruled { all: true, checks: false, expects: false };
    let rig = rig_hooked(Head::Drafts, always(ModelProposer::new()), Some(Box::new(hook)));
    assert_eq!(rig.run(&tokens, 40, 4), ruled(&tokens, 40));
    assert_eq!(rig.settled().proposed, 0);
}

#[test]
fn a_model_without_a_head_is_served_as_without_speculation() {
    let rig = rig(Head::None, always(ModelProposer::new()));
    let tokens = prompt(12, 4);
    assert_eq!(rig.run(&tokens, 30, 2), expected(&tokens, 30));
    let stats = rig.settled();
    assert_eq!((stats.verified, stats.proposed), (0, 0), "{stats:?}");
    assert_eq!(rig.seen.quiet.load(Ordering::SeqCst) + rig.seen.asked.load(Ordering::SeqCst), 0);
}

#[test]
fn another_proposer_is_taken_where_it_gives_more() {
    // after the prompt [1] every token is twice the one before, modulo 61: the tokens come
    // round after 60, and from there the lookup finds the run and proposes several, all right;
    // the head's one token is read where the lookup has fewer than two
    let rig = rig(Head::Right, always(ModelProposer::with(PromptLookup::default())));
    assert_eq!(rig.run(&[1], 120, 6), expected(&[1], 120));
    let stats = rig.settled();
    assert_eq!(stats.accepted, stats.proposed, "{stats:?}");
    // more than one token proposed a step, as the head alone never does
    assert!(stats.proposed > stats.verified, "{stats:?}");
    // free text: the lookup finds nothing, and the head proposes
    let tokens = prompt(13, 6);
    assert_eq!(rig.run(&tokens, 40, 6), expected(&tokens, 40));
    let after = rig.settled();
    assert!(after.verified > stats.verified + 10, "{after:?}");
    assert_eq!(after.accepted, after.proposed, "{after:?}");
}

#[test]
fn drawn_tokens_are_those_drawn_without_proposals() {
    let sampling = Sampling { temperature: 1.0, seed: 11, ..Sampling::greedy() };
    let run = |speculation: Option<Speculation>, speculate: u32| {
        let rig = rig(Head::Mixed, speculation);
        let tokens = prompt(10, 9);
        let mut request = Request::new(tokens, 48);
        request.sampling = sampling.clone();
        request.speculate = speculate;
        let out: Vec<u32> = rig.handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
        (out, rig.settled())
    };
    let (plain, _) = run(None, 0);
    let (with, stats) = run(always(ModelProposer::new()), 1);
    assert_eq!(plain, with);
    assert!(stats.accepted > 0 && stats.accepted < stats.proposed, "{stats:?}");
}

#[test]
fn adaptive_speculation_takes_the_models_proposals_too() {
    let rig = rig(Head::Right, Some(Speculation::new(ModelProposer::new())));
    let tokens = prompt(9, 1);
    assert_eq!(rig.run(&tokens, 200, 1), expected(&tokens, 200));
    let stats = rig.settled();
    // plain steps are measured first, then the proposals, all right, are asked for
    assert!(stats.accepted == stats.proposed && stats.proposed > 0, "{stats:?}");
}

/// A head that goes on from its own token ([`BatchModel::propose_further`]) gives a request as
/// many tokens a step as it asks for, and the request's tokens are those without proposals.
#[test]
fn a_head_that_goes_on_proposes_as_many_tokens_as_asked() {
    let rig = rig(Head::Further, always(ModelProposer::new()));
    let tokens = prompt(13, 2);
    assert_eq!(rig.run(&tokens, 81, 4), expected(&tokens, 81));
    let stats = rig.settled();
    assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{stats:?}");
    // after the first token, five tokens a step: one and four proposed, all right
    assert_eq!(stats.accepted, stats.proposed, "{stats:?}");
    assert!(stats.verified <= 18 && stats.proposed + 4 >= 4 * stats.verified, "{stats:?}");
    assert!(rig.handle.proposal_stats().accepted_by[4] >= 14);
    // three tokens after the head's first: up to two positions beyond the first
    assert_eq!(rig.seen.deepest.load(Ordering::SeqCst), 2);
    // a request that asks for one token is given the head's one, and the head does not go on
    let calls = rig.seen.further.load(Ordering::SeqCst);
    let tokens = prompt(61, 3);
    assert_eq!(rig.run(&tokens, 30, 1), expected(&tokens, 30));
    let after = rig.settled();
    assert_eq!(after.proposed - stats.proposed, after.verified - stats.verified, "{after:?}");
    assert_eq!(rig.seen.further.load(Ordering::SeqCst), calls);
}

/// Copies beside a head that goes on ([`CopyLookup`], [`ModelProposer::with_tokens`]): where the
/// sequence repeats a run, copies longer than the head's proposals are read, and the head's keep
/// the length they are given; the tokens are those without proposals.
#[test]
fn copies_beside_a_head_are_longer_than_its_proposals() {
    let rig = rig(Head::Further, always(ModelProposer::with(CopyLookup::default()).with_tokens(2)));
    // after the prompt [1] the tokens come round every 60: the last twelve recur from the 72nd on
    assert_eq!(rig.run(&[1], 120, 16), expected(&[1], 120));
    let stats = rig.settled();
    assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{stats:?}");
    assert_eq!(stats.accepted, stats.proposed, "{stats:?}");
    // steps that took more than the head's two tokens: copies
    let by = rig.handle.proposal_stats().accepted_by;
    assert!(by[3..].iter().sum::<u64>() >= 3, "{by:?}");
    // the head went on to one token after its own and no further
    assert_eq!(rig.seen.deepest.load(Ordering::SeqCst), 0);
}

#[test]
fn the_tokens_a_head_goes_on_to_change_no_token() {
    let rig = rig(Head::FurtherMixed, always(ModelProposer::new()));
    for (i, speculate) in [2u32, 3, 7].into_iter().enumerate() {
        for length in [5 + 9 * i, 61] {
            let tokens = prompt(length, 3 + i as u32);
            let count = 41 + 3 * i;
            assert_eq!(rig.run(&tokens, count, speculate), expected(&tokens, count), "{speculate}");
        }
    }
    let stats = rig.settled();
    assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{stats:?}");
    assert!(stats.accepted > 0 && stats.accepted < stats.proposed, "{stats:?}");
    assert!(stats.proposed > 2 * stats.verified, "{stats:?}");
    // drawn at a temperature: the tokens drawn without proposals
    let drawn = |speculate: u32| {
        let mut request = Request::new(prompt(10, 9), 48);
        request.sampling = Sampling { temperature: 1.0, seed: 11, ..Sampling::greedy() };
        request.speculate = speculate;
        rig.handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
    };
    assert_eq!(drawn(4), drawn(0));
}

/// Requests that ask for different numbers of tokens, decoding together: each gets its own.
#[test]
fn a_head_goes_on_for_each_request_as_far_as_it_asks() {
    for head in [Head::Further, Head::FurtherMixed] {
        let rig = rig(head, always(ModelProposer::new()));
        let asked = [(prompt(12, 3), 60, 2u32), (prompt(14, 4), 45, 5), (prompt(9, 5), 52, 1), (prompt(20, 6), 33, 0)];
        let streams: Vec<_> = asked
            .iter()
            .map(|(tokens, count, speculate)| {
                let mut request = Request::new(tokens.clone(), *count);
                request.speculate = *speculate;
                rig.handle.submit(request).unwrap()
            })
            .collect();
        for (stream, (tokens, count, speculate)) in streams.into_iter().zip(&asked) {
            let got: Vec<u32> = stream.map(|t| t.unwrap()).collect();
            assert_eq!(got, expected(tokens, *count as usize), "{head:?}: a request that asks for {speculate}");
        }
        let stats = rig.settled();
        assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{head:?}: {stats:?}");
        assert!(stats.proposed > stats.verified, "{head:?}: {stats:?}");
        if head == Head::Further {
            assert_eq!(stats.accepted, stats.proposed, "{stats:?}");
        }
    }
}

/// With a floor ([`ModelProposer::floor`]) the model's proposal ends where the chance the head
/// gives its tokens of all holding falls below it: of tokens at 0.7 each, two above 0.4, three
/// above 0.3 and none above 0.8.
#[test]
fn a_floor_ends_the_models_proposal() {
    let tokens = prompt(13, 2);
    for (floor, most) in [(0.0f32, 4u64), (0.4, 2), (0.3, 3), (0.8, 0)] {
        let rig = rig(Head::Unsure, always(ModelProposer::new().with_floor(floor)));
        assert_eq!(rig.run(&tokens, 81, 4), expected(&tokens, 81), "a floor of {floor}");
        let stats = rig.settled();
        assert_eq!(stats.accepted, stats.proposed, "a floor of {floor}: {stats:?}");
        assert!(stats.proposed <= most * stats.verified, "a floor of {floor}: {stats:?}");
        match most {
            0 => assert_eq!((stats.proposed, stats.verified), (0, 0), "a floor of {floor}: {stats:?}"),
            // but for a request's last steps
            _ => assert!(stats.proposed + most >= most * stats.verified, "a floor of {floor}: {stats:?}"),
        }
    }
    // one token asked for: the floor is that token's
    for (floor, proposes) in [(0.6f32, true), (0.8, false)] {
        let rig = rig(Head::Unsure, always(ModelProposer::new().with_floor(floor)));
        assert_eq!(rig.run(&tokens, 30, 1), expected(&tokens, 30), "a floor of {floor}");
        let stats = rig.settled();
        assert_eq!(stats.proposed > 10, proposes, "a floor of {floor}: {stats:?}");
        assert_eq!(rig.seen.further.load(Ordering::SeqCst), 0);
    }
}

/// With [`ModelProposer::further_from`] the head goes on only from a token it gave that chance:
/// of tokens at 0.7 each, it goes on from a chance of 0.6 and proposes its one token from 0.8.
/// The request's tokens are the same either way.
#[test]
fn a_head_goes_on_only_from_a_likely_token() {
    let tokens = prompt(13, 2);
    for (from, goes_on) in [(0.0f32, true), (0.6, true), (0.8, false)] {
        let rig = rig(Head::Unsure, always(ModelProposer::new().with_further_from(from)));
        assert_eq!(rig.run(&tokens, 81, 4), expected(&tokens, 81), "going on from {from}");
        let stats = rig.settled();
        assert_eq!(stats.accepted, stats.proposed, "going on from {from}: {stats:?}");
        match goes_on {
            // one and four proposed a step, but for the request's last steps
            true => assert!(stats.proposed + 4 >= 4 * stats.verified, "going on from {from}: {stats:?}"),
            // the head's one token at every step
            false => {
                assert!(stats.proposed > 30 && stats.proposed == stats.verified, "going on from {from}: {stats:?}")
            }
        }
        assert_eq!(rig.seen.further.load(Ordering::SeqCst) > 0, goes_on, "going on from {from}");
    }
    // a head that is sure goes on from any chance asked for
    let rig = rig(Head::Further, always(ModelProposer::new().with_further_from(0.9)));
    assert_eq!(rig.run(&tokens, 81, 4), expected(&tokens, 81));
    let stats = rig.settled();
    assert!(stats.accepted == stats.proposed && stats.proposed + 4 >= 4 * stats.verified, "{stats:?}");
}

/// With [`ModelProposer::further_among`] the head goes on while the batcher holds no more
/// requests than that: one request alone is given four tokens a step, and requests held together
/// get their own tokens whether the head went on for them or not.
#[test]
fn a_head_goes_on_among_few_requests() {
    let rig = rig(Head::Further, always(ModelProposer::new().with_further_among(1)));
    let tokens = prompt(13, 2);
    assert_eq!(rig.run(&tokens, 81, 4), expected(&tokens, 81));
    let alone = rig.settled();
    assert!(alone.accepted == alone.proposed && alone.proposed + 4 >= 4 * alone.verified, "{alone:?}");
    let calls = rig.seen.further.load(Ordering::SeqCst);
    assert!(calls >= 14);
    let asked = [(prompt(12, 3), 60u32), (prompt(14, 4), 60), (prompt(9, 5), 60)];
    let streams: Vec<_> = asked
        .iter()
        .map(|(tokens, count)| {
            let mut request = Request::new(tokens.clone(), *count);
            request.speculate = 4;
            rig.handle.submit(request).unwrap()
        })
        .collect();
    for (stream, (tokens, count)) in streams.into_iter().zip(&asked) {
        let got: Vec<u32> = stream.map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(tokens, *count as usize));
    }
    let stats = rig.settled();
    assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{stats:?}");
    // together the head's one token a step, but for the steps one of them was alone at
    let together = rig.seen.further.load(Ordering::SeqCst) - calls;
    assert!(together < 40, "the head went on {together} times for three requests held together");
}

/// Under a hook, and with penalties, a request is given the head's one token: the head does not
/// go on from it.
#[test]
fn a_head_does_not_go_on_where_the_tokens_before_are_read() {
    let hook = Ruled { all: true, checks: true, expects: false };
    let hooked = rig_hooked(Head::Further, always(ModelProposer::new()), Some(Box::new(hook)));
    let tokens = prompt(12, 2);
    assert_eq!(hooked.run(&tokens, 40, 4), ruled(&tokens, 40));
    let stats = hooked.settled();
    assert!(stats.proposed >= 19 && stats.proposed == stats.verified, "{stats:?}");
    assert_eq!(hooked.seen.further.load(Ordering::SeqCst), 0);
    let run = |speculation: Option<Speculation>, speculate: u32| {
        let rig = rig(Head::Further, speculation);
        let mut request = Request::new(prompt(10, 9), 48);
        request.sampling = Sampling { repetition_penalty: Some(1.3), ..Sampling::greedy() };
        request.speculate = speculate;
        let out: Vec<u32> = rig.handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
        (out, rig.settled(), rig.seen.further.load(Ordering::SeqCst))
    };
    let (plain, _, _) = run(None, 0);
    let (with, stats, further) = run(always(ModelProposer::new()), 4);
    assert_eq!(plain, with);
    assert_eq!((stats.proposed, further), (stats.verified, 0), "{stats:?}");
}
