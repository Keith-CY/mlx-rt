//! Requests that score given tokens ([`BatchHandle::score`]), on models whose scores are known
//! from the tokens before: the sum of a sequence's tokens so far, modulo the vocabulary, is the
//! token the model expects next, and the score of a token falls with its distance from that one.
//! The log probability of a token therefore says whether the row it was read from saw exactly
//! the tokens before it: the prompt's, found in the cache or read, and its own continuation's.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mlx_rt::serve::{
    Ask, Attend, Batch, BatchHandle, BatchModel, Batcher, BatcherOptions, CacheView, HookRow, LayerCache, LogitsHook,
    MemoryBudget, ModelProposer, Proposer, Request, ScoreRequest, Speculation,
};
use mlx_rt::{concatenate, Array, ChunkSize, Cx, Dtype, Result, Worker};

const VOCABULARY: i32 = 61;
const DIM: i32 = 32;
/// What a token's score falls by for each step it is away from the expected one.
const SLOPE: f32 = 0.25;

/// The scores of every token for rows whose expected tokens are `sums` modulo the vocabulary,
/// float32 `[rows]`: `[rows, vocabulary]`.
fn scores(sums: &Array) -> Result<Array> {
    let size = Array::scalar(VOCABULARY as f32)?;
    let wrap = |x: &Array| -> Result<Array> { x.sub(&x.div(&size)?.floor()?.mul(&size)?) };
    let next = wrap(sums)?.reshape(&[-1, 1])?;
    let ids = Array::arange(0.0, VOCABULARY as f64, 1.0, Dtype::Float32)?.reshape(&[1, VOCABULARY])?;
    wrap(&ids.sub(&next)?)?.mul_scalar(-SLOPE)
}

/// How a toy model keeps the sum of a sequence's tokens.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// One attention layer that averages its values, which hold the tokens
    Attention,
    /// A layer of state as well, which is what the scores are made from; with `inside`, the
    /// model keeps the state inside a piece ([`BatchModel::keeps_state_inside`])
    State { inside: bool },
    /// The state, set back to the last accepted token of a span with proposed tokens after the
    /// step ([`BatchModel::settle_state`])
    Settled,
}

/// The model. It counts the tokens it reads, and its passes. With `head`, it proposes the token
/// after the one each row picks ([`BatchModel::propose`]).
struct Sums {
    kind: Kind,
    head: bool,
    read: Arc<AtomicUsize>,
    passes: Arc<AtomicUsize>,
}

impl BatchModel for Sums {
    fn layers(&self) -> Vec<LayerCache> {
        let mut layers =
            vec![LayerCache::Attention { kv_heads: 1, head_dim: DIM, dtype: Dtype::Float32, window: None }];
        if self.kind != Kind::Attention {
            layers.push(LayerCache::State { shapes: vec![vec![1]], dtype: Dtype::Float32 });
        }
        layers
    }

    fn fingerprint(&self) -> [u8; 16] {
        [21; 16]
    }

    fn keeps_state_inside(&self) -> bool {
        self.kind == Kind::State { inside: true }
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

    fn proposes(&self) -> bool {
        self.head
    }

    fn propose(
        &self,
        _cx: &mut Cx<'_>,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        picked: &Array,
        wanted: &[usize],
    ) -> Result<Option<Array>> {
        assert_eq!(picked.shape(), [batch.samples() as i32]);
        assert!(wanted.iter().all(|&row| row < batch.samples()));
        // at a row that is scored and not its span's last, the token told is the one that follows
        if (0..batch.spans().len()).any(|span| batch.span_rows(span) > 1 && !batch.spans()[span].every) {
            let told = picked.to_vec::<u32>()?;
            let mut row = 0;
            for (i, span) in batch.spans().iter().enumerate() {
                let rows = batch.span_rows(i);
                if !span.every {
                    for k in 0..rows.saturating_sub(1) {
                        let after = span.start + span.len - rows + k + 1;
                        assert_eq!(told[row + k], batch.token_ids()[after], "the token after a scored row");
                    }
                }
                row += rows;
            }
        }
        if wanted.is_empty() {
            return Ok(None);
        }
        let [sums]: [Array; 1] = cache.aside(0).unwrap().to_vec().try_into().unwrap();
        // the sum once the picked token is read: the token after it
        let after = sums.add(&picked.astype(Dtype::Float32)?)?;
        let wanted: Vec<i32> = wanted.iter().map(|&row| row as i32).collect();
        Ok(Some(scores(&after.take(&Array::from_i32(&wanted, &[wanted.len() as i32])?, 0)?)?))
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        self.read.fetch_add(batch.len(), Ordering::SeqCst);
        self.passes.fetch_add(1, Ordering::SeqCst);
        let count = batch.len() as i32;
        let ids = batch.tokens()?.astype(Dtype::Float32)?;
        // the token in the first feature of the values, the rest zeros
        let mask: Vec<f32> = (0..DIM).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let values = ids.reshape(&[count, 1, 1])?.mul(&Array::from_f32(&mask, &[1, 1, DIM])?)?;
        let queries = Array::zeros(&[count, 1, DIM], Dtype::Float32)?;
        let mean = cache.attend(0, &queries, &values, &values, &Attend::new(1.0))?;
        let sums = match self.kind {
            Kind::Attention => {
                // the sum of the tokens so far: the mean times the number of positions
                let positions = batch.positions()?.astype(Dtype::Float32)?.add_scalar(1.0)?;
                mean.reshape(&[count, DIM])?.range(1, 0..1)?.reshape(&[count])?.mul(&positions)?.round(0)?
            }
            Kind::State { .. } | Kind::Settled => {
                let [state]: [Array; 1] = cache.state(1)?.try_into().unwrap();
                let (mut all, mut ends) = (Vec::new(), Vec::new());
                for (i, span) in batch.spans().iter().enumerate() {
                    let row = state.range(0, i as i32..i as i32 + 1)?.reshape(&[1])?;
                    let (start, len) = (span.start as i32, span.len as i32);
                    // after each of the span's tokens
                    let running = ids.range(0, start..start + len)?.cumsum(0, false, true)?.add(&row)?;
                    for &after in &span.keep {
                        let at = after as i32;
                        cache.keep_state(1, i, after, vec![running.range(0, at - 1..at)?.reshape(&[1, 1])?])?;
                    }
                    ends.push(running.range(0, len - 1..len)?.reshape(&[1, 1])?);
                    all.push(running);
                }
                cache.set_state(1, vec![concatenate(&ends.iter().collect::<Vec<_>>(), 0)?])?;
                if self.kind == Kind::Settled && batch.spans().iter().any(|span| span.every) {
                    let zero = Array::zeros(&[1], Dtype::Float32)?;
                    cache.put_aside(1, vec![state, concatenate(&[&zero, &ids.cumsum(0, false, true)?], 0)?]);
                }
                concatenate(&all.iter().collect::<Vec<_>>(), 0)?
            }
        };
        let rows = sums.take(batch.sample_rows()?, 0)?;
        if self.head {
            cache.put_aside(0, vec![rows.clone()]);
        }
        scores(&rows)
    }
}

/// The log probability of `token` after tokens that sum to `sum`.
fn log_probability(sum: u64, token: u32) -> f32 {
    let size = VOCABULARY as i64;
    let score = |t: i64| -(SLOPE as f64) * (t - (sum % size as u64) as i64).rem_euclid(size) as f64;
    let total: f64 = (0..size).map(|t| score(t).exp()).sum();
    (score(token as i64) - total.ln()) as f32
}

/// What a scoring request gets for `continuations` after `prompt`.
fn expected(prompt: &[u32], continuations: &[Vec<u32>]) -> Vec<Vec<f32>> {
    let before: u64 = prompt.iter().map(|&t| t as u64).sum();
    continuations
        .iter()
        .map(|continuation| {
            let mut sum = before;
            let mut out = Vec::new();
            for &token in continuation {
                out.push(log_probability(sum, token));
                sum += token as u64;
            }
            out
        })
        .collect()
}

/// The tokens the model picks after `prompt`: each the sum so far, modulo the vocabulary.
fn generated(prompt: &[u32], count: usize) -> Vec<u32> {
    let mut sum: u64 = prompt.iter().map(|&t| t as u64).sum();
    let mut out = Vec::new();
    for _ in 0..count {
        let next = (sum % VOCABULARY as u64) as u32;
        out.push(next);
        sum += next as u64;
    }
    out
}

fn tokens(length: usize, seed: u32) -> Vec<u32> {
    (0..length as u32).map(|i| (i * 7 + seed * 13 + i * i % 5) % VOCABULARY as u32).collect()
}

fn close(got: &[Vec<f32>], want: &[Vec<f32>], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (k, (got, want)) in got.iter().zip(want).enumerate() {
        assert_eq!(got.len(), want.len(), "{what}, continuation {k}");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() < 1e-4, "{what}, continuation {k}, token {i}: {g} for {w}");
        }
    }
}

/// A batcher and its model's counters. The handle is dropped before the worker, which waits for
/// the batcher's task.
struct Started {
    handle: BatchHandle,
    _worker: Worker,
    read: Arc<AtomicUsize>,
    passes: Arc<AtomicUsize>,
}

fn start(kind: Kind, options: BatcherOptions) -> Started {
    start_with(kind, false, options)
}

fn start_with(kind: Kind, head: bool, options: BatcherOptions) -> Started {
    let worker = Worker::spawn("batcher").unwrap();
    let (read, passes) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let (counted, passed) = (read.clone(), passes.clone());
    let model = worker.own(move || Ok(Sums { kind, head, read: counted, passes: passed })).unwrap();
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    Started { handle, _worker: worker, read, passes }
}

fn small() -> BatcherOptions {
    BatcherOptions { block_size: 8, step: ChunkSize::Fixed(24), blocks: 32, ..BatcherOptions::default() }
}

const KINDS: [Kind; 4] = [Kind::Attention, Kind::State { inside: false }, Kind::State { inside: true }, Kind::Settled];

fn settled(handle: &BatchHandle) -> mlx_rt::serve::BatchStats {
    let start = Instant::now();
    while handle.stats().running + handle.stats().waiting > 0 && start.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(2));
    }
    handle.stats()
}

#[test]
fn the_tokens_of_a_continuation_get_their_log_probabilities() {
    for kind in KINDS {
        let started = start(kind, small());
        // prompts that end inside a block, at the end of one, and are longer than a step; a
        // continuation of one token, of a few, and one longer than a block and than a step
        for (case, &(prompt, continuation)) in [(1, 1), (5, 3), (8, 1), (16, 9), (21, 30), (70, 12)].iter().enumerate()
        {
            let prompt = tokens(prompt, case as u32);
            let continuations = vec![tokens(continuation, 40 + case as u32)];
            let before = started.read.load(Ordering::SeqCst);
            let scores = started.handle.score(ScoreRequest::new(prompt.clone(), continuations.clone())).unwrap();
            let got = scores.wait().unwrap();
            close(&got, &expected(&prompt, &continuations), &format!("case {case}"));
            // every token but the continuation's last is read, once
            let read = started.read.load(Ordering::SeqCst) - before;
            assert_eq!(read, prompt.len() + continuations[0].len() - 1, "case {case}");
        }
        let stats = settled(&started.handle);
        assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0));
    }
}

#[test]
fn continuations_of_one_prompt_start_from_its_end_without_reading_it_again() {
    for kind in KINDS {
        for prompt_length in [3, 16, 21, 44] {
            let started = start(kind, small());
            let prompt = tokens(prompt_length, 2);
            // of one token, of several, of more than a block; more of them than a step has room
            // for at once
            let continuations: Vec<Vec<u32>> =
                (0..9).map(|k| tokens([1, 4, 1, 11, 2, 7, 1, 19, 3][k], k as u32)).collect();
            let mut scores = started.handle.score(ScoreRequest::new(prompt.clone(), continuations.clone())).unwrap();
            let got = loop {
                if let Some(got) = scores.wait_within(Duration::from_millis(50)).unwrap() {
                    break got;
                }
            };
            close(&got, &expected(&prompt, &continuations), &format!("a prompt of {prompt_length}"));
            assert_eq!(scores.cached(), Some(0));
            // the prompt once, and of every continuation all but its last token
            let rest: usize = continuations.iter().map(|c| c.len() - 1).sum();
            assert_eq!(started.read.load(Ordering::SeqCst), prompt.len() + rest, "a prompt of {prompt_length}");
            let stats = settled(&started.handle);
            assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0));
        }
    }
}

#[test]
fn continuations_of_one_token_take_no_pass_of_their_own() {
    let started = start(Kind::State { inside: true }, small());
    let prompt = tokens(20, 1);
    let continuations: Vec<Vec<u32>> = (0..16).map(|k| vec![k * 3 % VOCABULARY as u32]).collect();
    let got = started.handle.score(ScoreRequest::new(prompt.clone(), continuations.clone())).unwrap().wait().unwrap();
    close(&got, &expected(&prompt, &continuations), "sixteen tokens after one prompt");
    // one pass over the prompt, whose last row serves them all, and no token read twice
    assert_eq!(started.passes.load(Ordering::SeqCst), 1);
    assert_eq!(started.read.load(Ordering::SeqCst), 20);
}

#[test]
fn with_exact_resume_continuations_start_from_the_prompts_end() {
    // a prompt read in whole pieces, as far as each snapshot point: the piece that reads the
    // prompt's end still ends there, also with the steps counted to a budget
    for kind in [Kind::State { inside: false }, Kind::State { inside: true }, Kind::Settled] {
        for counted in [false, true] {
            let budget = MemoryBudget::new(1 << 30);
            let options = BatcherOptions {
                exact_resume: true,
                snapshot_every: Some(1),
                budget: counted.then(|| budget.clone()),
                step_reserve: counted.then_some(0),
                ..small()
            };
            let started = start(kind, options);
            for prompt_length in [3, 16, 21, 44, 70] {
                let prompt = tokens(prompt_length, prompt_length as u32);
                let continuations: Vec<Vec<u32>> = (0..5).map(|k| tokens([1, 4, 11, 2, 30][k], k as u32)).collect();
                let before = started.read.load(Ordering::SeqCst);
                let got = started
                    .handle
                    .score(ScoreRequest::new(prompt.clone(), continuations.clone()))
                    .unwrap()
                    .wait()
                    .unwrap();
                let what = format!("a prompt of {prompt_length}, steps counted: {counted}");
                close(&got, &expected(&prompt, &continuations), &what);
                // the prompt once, and of every continuation all but its last token
                let rest: usize = continuations.iter().map(|c| c.len() - 1).sum();
                assert_eq!(started.read.load(Ordering::SeqCst) - before, prompt.len() + rest, "{what}");
            }
            let stats = settled(&started.handle);
            assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0));
            assert!(budget.held() <= budget.limit(), "{budget:?}");
        }
    }
}

#[test]
fn more_continuations_than_sequences_wait_for_a_place() {
    for kind in KINDS {
        let started = start(kind, BatcherOptions { max_sequences: 2, ..small() });
        let prompt = tokens(13, 4);
        let continuations: Vec<Vec<u32>> = (0..7).map(|k| tokens(2 + k * 3, 9 + k as u32)).collect();
        let got =
            started.handle.score(ScoreRequest::new(prompt.clone(), continuations.clone())).unwrap().wait().unwrap();
        close(&got, &expected(&prompt, &continuations), "two sequences at once");
    }
}

#[test]
fn scoring_and_generating_requests_in_one_batch_get_what_they_get_alone() {
    for kind in KINDS {
        let prompts: Vec<Vec<u32>> = (0..6).map(|i| tokens(4 + i * 11, i as u32)).collect();
        let continuations = |i: usize| -> Vec<Vec<u32>> {
            (0..1 + i % 3).map(|k| tokens(1 + (i + k) * 2, (i * 5 + k) as u32)).collect()
        };
        // alone, each in a batcher of its own
        let alone: Vec<Vec<Vec<f32>>> = (0..6)
            .map(|i| {
                let started = start(kind, small());
                started.handle.score(ScoreRequest::new(prompts[i].clone(), continuations(i))).unwrap().wait().unwrap()
            })
            .collect();
        // together, with requests that generate, some after the same prompts
        let started = start(kind, small());
        let mut threads = Vec::new();
        for (i, scored) in prompts.iter().enumerate() {
            let handle = started.handle.clone();
            let (prompt, continuations) = (scored.clone(), continuations(i));
            threads.push(std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(2 * i as u64));
                let prompt = if i % 2 == 0 { prompt } else { tokens(9 + i * 7, 30 + i as u32) };
                let generation = handle.submit(Request::new(prompt.clone(), 5 + i as u32 * 4)).unwrap();
                let got: Vec<u32> = generation.map(|t| t.unwrap()).collect();
                assert_eq!(got, generated(&prompt, 5 + i * 4), "generating request {i}");
                Vec::new()
            }));
            let handle = started.handle.clone();
            let prompt = scored.clone();
            threads.push(std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(3 * i as u64));
                handle.score(ScoreRequest::new(prompt, continuations)).unwrap().wait().unwrap()
            }));
        }
        let together: Vec<Vec<Vec<f32>>> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        for i in 0..6 {
            let bits = |values: &[Vec<f32>]| -> Vec<Vec<u32>> {
                values.iter().map(|v| v.iter().map(|x| x.to_bits()).collect()).collect()
            };
            close(&alone[i], &expected(&prompts[i], &continuations(i)), &format!("request {i} alone"));
            assert_eq!(bits(&together[2 * i + 1]), bits(&alone[i]), "scoring request {i}");
        }
        let stats = settled(&started.handle);
        assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0));
    }
}

#[test]
fn a_scored_prompt_is_found_again_and_what_follows_it_is_not_kept() {
    for kind in KINDS {
        let started = start(kind, small());
        let prompt = tokens(29, 6);
        let continuations = vec![tokens(20, 1), tokens(3, 2), tokens(12, 3)];
        let got =
            started.handle.score(ScoreRequest::new(prompt.clone(), continuations.clone())).unwrap().wait().unwrap();
        close(&got, &expected(&prompt, &continuations), "the first time");
        // the same prompt again: its full blocks before its last token are found, by a request
        // that scores and by one that generates
        let before = started.read.load(Ordering::SeqCst);
        let mut again = started.handle.score(ScoreRequest::new(prompt.clone(), continuations.clone())).unwrap();
        let got = loop {
            if let Some(got) = again.wait_within(Duration::from_millis(50)).unwrap() {
                break got;
            }
        };
        close(&got, &expected(&prompt, &continuations), "the prompt found in the cache");
        assert_eq!(again.cached(), Some(24));
        let rest: usize = continuations.iter().map(|c| c.len() - 1).sum();
        assert_eq!(started.read.load(Ordering::SeqCst) - before, 5 + rest);
        let mut generation = started.handle.submit(Request::new(prompt.clone(), 3)).unwrap();
        assert_eq!(generation.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), generated(&prompt, 3));
        assert_eq!(generation.cached(), Some(24));
        // the prompt with a continuation after it, as a prompt: nothing of the continuation was
        // kept, not the block the prompt ends in either
        let longer = [&prompt[..], &continuations[0][..]].concat();
        let mut generation = started.handle.submit(Request::new(longer.clone(), 2)).unwrap();
        assert_eq!(generation.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), generated(&longer, 2));
        assert_eq!(generation.cached(), Some(24));
        // a request that scores finds what a request that generated left
        let other = tokens(50, 17);
        let answer: Vec<u32> =
            started.handle.submit(Request::new(other.clone(), 4)).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(answer, generated(&other, 4));
        let mut scores = started.handle.score(ScoreRequest::new(other.clone(), vec![answer.clone(), vec![5]])).unwrap();
        let got = loop {
            if let Some(got) = scores.wait_within(Duration::from_millis(50)).unwrap() {
                break got;
            }
        };
        close(&got, &expected(&other, &[answer, vec![5]]), "after a request that generated");
        assert_eq!(scores.cached(), Some(48));
    }
}

#[test]
fn scoring_requests_are_preempted_and_read_again_when_blocks_run_out() {
    for kind in KINDS {
        // 10 blocks of 8 at the most, for requests that need up to 7 each with their continuations
        let started = start(kind, BatcherOptions { blocks: 6, max_blocks: 10, ..small() });
        let requests: Vec<(Vec<u32>, Vec<Vec<u32>>)> = (0..5)
            .map(|i| {
                (tokens(10 + 6 * i, i as u32), (0..3).map(|k| tokens(1 + 4 * k + i, (i + 3 * k) as u32)).collect())
            })
            .collect();
        let waiting: Vec<_> = requests
            .iter()
            .map(|(prompt, continuations)| {
                started.handle.score(ScoreRequest::new(prompt.clone(), continuations.clone())).unwrap()
            })
            .collect();
        for (i, (scores, (prompt, continuations))) in waiting.into_iter().zip(&requests).enumerate() {
            close(&scores.wait().unwrap(), &expected(prompt, continuations), &format!("request {i}"));
        }
        let stats = settled(&started.handle);
        assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{stats:?}");
    }
}

/// Proposes the tokens the model will pick: each the sum so far, modulo the vocabulary.
struct Knows;

impl Proposer for Knows {
    fn propose(&mut self, _cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>> {
        Ok(asks.iter().map(|ask| generated(ask.tokens, ask.most)).collect())
    }
}

/// Requests that generate with proposed tokens, and requests that score after the same prompts
/// and others, submitted together: the tokens and the values each gets alone.
fn beside_proposals(started: &Started, what: &str) {
    let mut threads = Vec::new();
    for i in 0..4usize {
        let prompt = tokens(6 + i * 13, i as u32);
        let handle = started.handle.clone();
        let asked = prompt.clone();
        threads.push(std::thread::spawn(move || {
            let mut request = Request::new(asked.clone(), 40);
            request.speculate = 4;
            let got: Vec<u32> = handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
            assert_eq!(got, generated(&asked, 40), "generating request {i}");
        }));
        let handle = started.handle.clone();
        let what = what.to_string();
        threads.push(std::thread::spawn(move || {
            for round in 0..3 {
                let prompt = if round == 1 { tokens(5 + i * 9, 20 + i as u32) } else { prompt.clone() };
                let continuations: Vec<Vec<u32>> =
                    (0..4).map(|k| tokens(1 + (i + k + round) * 3, (i + 7 * k) as u32)).collect();
                let got =
                    handle.score(ScoreRequest::new(prompt.clone(), continuations.clone())).unwrap().wait().unwrap();
                close(&got, &expected(&prompt, &continuations), &format!("{what}, request {i}, round {round}"));
            }
        }));
    }
    for thread in threads {
        thread.join().unwrap();
    }
    let stats = settled(&started.handle);
    assert!(stats.accepted > 0, "{what}: {stats:?}");
    assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{what}: {stats:?}");
}

#[test]
fn scoring_beside_requests_whose_proposed_tokens_are_checked() {
    for kind in [Kind::Attention, Kind::State { inside: true }, Kind::Settled] {
        let speculation = Speculation { adaptive: false, ..Speculation::new(Knows) };
        let started = start(kind, BatcherOptions { speculation: Some(speculation), ..small() });
        beside_proposals(&started, "a proposer");
    }
}

#[test]
fn scoring_beside_requests_the_model_proposes_for() {
    let speculation = Speculation { adaptive: false, ..Speculation::new(ModelProposer::new()) };
    let started = start_with(Kind::Attention, true, BatcherOptions { speculation: Some(speculation), ..small() });
    beside_proposals(&started, "the model's head");
}

/// Records the requests whose rows it was handed, and those it was asked or told about.
struct Seen(Arc<Mutex<Vec<u64>>>);

impl LogitsHook for Seen {
    fn logits(&mut self, rows: &[HookRow], logits: Array) -> Result<Array> {
        assert_eq!(logits.shape()[0] as usize, rows.len());
        self.0.lock().unwrap().extend(rows.iter().map(|row| row.request));
        Ok(logits)
    }

    fn wants(&self, request: u64) -> bool {
        self.0.lock().unwrap().push(request);
        true
    }

    fn ended(&mut self, request: u64) {
        self.0.lock().unwrap().push(request);
    }
}

#[test]
fn the_logits_hook_is_not_asked_about_a_request_that_scores() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let started = start(Kind::Attention, BatcherOptions { hook: Some(Box::new(Seen(seen.clone()))), ..small() });
    let prompt = tokens(19, 3);
    let continuations = vec![tokens(6, 1), tokens(2, 2), tokens(1, 3)];
    let generation = started.handle.submit(Request::new(prompt.clone(), 12)).unwrap();
    let scores = started.handle.score(ScoreRequest::new(prompt.clone(), continuations.clone())).unwrap();
    let (generating, scoring) = (generation.id(), scores.id());
    close(&scores.wait().unwrap(), &expected(&prompt, &continuations), "beside a hooked request");
    assert_eq!(generation.map(|t| t.unwrap()).collect::<Vec<_>>(), generated(&prompt, 12));
    settled(&started.handle);
    let seen = seen.lock().unwrap();
    assert!(seen.contains(&generating));
    assert!(seen.iter().all(|&request| request == generating), "{seen:?} with the scoring request {scoring}");
}

#[test]
fn a_scoring_request_given_up_lets_go_of_what_it_holds() {
    let started = start(Kind::State { inside: true }, BatcherOptions { step: ChunkSize::Fixed(4), ..small() });
    let continuations: Vec<Vec<u32>> = (0..8).map(|k| tokens(40, k)).collect();
    let mut scores = started.handle.score(ScoreRequest::new(tokens(30, 1), continuations)).unwrap();
    assert!(scores.wait_within(Duration::from_millis(1)).unwrap().is_none());
    drop(scores);
    let stats = settled(&started.handle);
    assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{stats:?}");
    // cancelled from another thread, the wait ends with the error of a cancellation
    let scores = started.handle.score(ScoreRequest::new(tokens(300, 2), vec![tokens(200, 3), tokens(100, 4)])).unwrap();
    scores.canceller().cancel();
    assert!(scores.wait().unwrap_err().is_cancelled());
    // and nothing to score is refused
    assert!(started.handle.score(ScoreRequest::new(Vec::new(), vec![vec![1]])).is_err());
    assert!(started.handle.score(ScoreRequest::new(vec![1], Vec::new())).is_err());
    assert!(started.handle.score(ScoreRequest::new(vec![1], vec![vec![2], Vec::new()])).is_err());
}

#[test]
fn a_batch_gives_the_last_tokens_of_a_span_a_row_each() {
    use mlx_rt::serve::BatchSequence;
    let mut batch = Batch::new(8);
    let table = [0u32, 1];
    let sequence = |tokens: &'static [u32], sample: bool| BatchSequence {
        tokens,
        position: 0,
        table: &table,
        slot: 0,
        fresh: true,
        sample,
        bidirectional: &[],
    };
    batch.push(sequence(&[1, 2, 3], true)).unwrap();
    batch.push(sequence(&[4, 5, 6, 7, 8], false)).unwrap();
    batch.push(sequence(&[9, 10], true)).unwrap();
    batch.push(sequence(&[11, 12, 13], true)).unwrap();
    batch.sample_last(1, 3).unwrap();
    batch.sample_last(2, 0).unwrap();
    batch.sample_every(3).unwrap();
    assert!(batch.sample_last(1, 6).is_err(), "more rows than tokens");
    assert!(batch.sample_last(3, 1).is_err(), "a span that samples at every token");
    assert_eq!((0..5).map(|span| batch.span_rows(span)).collect::<Vec<_>>(), [1, 3, 0, 3, 0]);
    assert_eq!(batch.samples(), 7);
    assert_eq!(batch.sample_rows().unwrap().to_vec::<i32>().unwrap(), [2, 5, 6, 7, 10, 11, 12]);
    assert_eq!(batch.spans().iter().map(|span| span.sample).collect::<Vec<_>>(), [true, true, false, true]);
    // read as a piece of a prompt, not as proposed tokens
    assert!(batch.has_prompt());
    assert!(!batch.spans()[1].every);
}
