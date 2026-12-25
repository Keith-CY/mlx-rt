//! A batcher's idle work ([`BatcherOptions::idle`]): it runs while the batcher has no request and
//! only then, on a cache of its own, and a request is answered as it is without it.
//!
//! The model is the one of `batcher.rs`, whose next token is the sum of its sequence's tokens
//! modulo the vocabulary; it notes the spans of every pass it is asked for.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mlx_rt::serve::{
    Attend, Batch, BatchHandle, BatchModel, Batcher, BatcherOptions, CacheView, Idle, IdleWork, LayerCache, Request,
};
use mlx_rt::{Array, ChunkSize, Cx, Dtype, Error, Result, Worker};

const VOCABULARY: i32 = 61;
const DIM: i32 = 32;

/// Per pass, the position and the tokens of each of its spans.
type Passes = Arc<Mutex<Vec<Vec<(i32, Vec<u32>)>>>>;

struct Summing {
    passes: Passes,
}

impl BatchModel for Summing {
    fn layers(&self) -> Vec<LayerCache> {
        vec![LayerCache::Attention { kv_heads: 1, head_dim: DIM, dtype: Dtype::Float32, window: None }]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [9; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let ids = batch.token_ids();
        let spans = batch.spans().iter().map(|s| (s.position, ids[s.start..s.start + s.len].to_vec())).collect();
        self.passes.lock().unwrap().push(spans);
        let count = batch.len() as i32;
        let tokens = batch.tokens()?.astype(Dtype::Float32)?.reshape(&[count, 1, 1])?;
        let mask: Vec<f32> = (0..DIM).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let values = tokens.mul(&Array::from_f32(&mask, &[1, 1, DIM])?)?;
        let queries = Array::zeros(&[count, 1, DIM], Dtype::Float32)?;
        let mean = cache.attend(0, &queries, &values, &values, &Attend::new(1.0))?;
        let positions = batch.positions()?.astype(Dtype::Float32)?.add_scalar(1.0)?;
        let sum = mean.reshape(&[count, DIM])?.range(1, 0..1)?.reshape(&[count])?.mul(&positions)?.round(0)?;
        let next = sum.take(batch.sample_rows()?, 0)?;
        let next = next.sub(&next.div(&Array::scalar(VOCABULARY as f32)?)?.floor()?.mul_scalar(VOCABULARY as f32)?)?;
        let ids = Array::arange(0.0, VOCABULARY as f64, 1.0, Dtype::Float32)?.reshape(&[1, VOCABULARY])?;
        ids.eq(&next.reshape(&[-1, 1])?)?.astype(Dtype::Float32)?.mul_scalar(30.0)
    }
}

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

fn start(idle: Option<Idle>) -> (Worker, BatchHandle, Passes) {
    let passes = Passes::default();
    let worker = Worker::spawn("idle").unwrap();
    let noted = passes.clone();
    let model = worker.own(move || Ok(Summing { passes: noted })).unwrap();
    let options =
        BatcherOptions { block_size: 8, step: ChunkSize::Fixed(24), blocks: 16, idle, ..BatcherOptions::default() };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle, passes)
}

/// Waits until the batcher's counters say `done`, for two seconds at most.
fn until(handle: &BatchHandle, done: impl Fn(&mlx_rt::serve::BatchStats) -> bool) -> mlx_rt::serve::BatchStats {
    let start = Instant::now();
    while !done(&handle.stats()) && start.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(2));
    }
    handle.stats()
}

/// The tokens the idle work reads: a pass of theirs is one span at position 0.
const IDLE: [u32; 2] = [60, 59];

#[test]
fn the_model_reads_tokens_while_the_batcher_has_no_request() {
    let (_worker, handle, passes) = start(Some(Idle::tokens(Duration::from_millis(20), IDLE.to_vec())));
    let stats = until(&handle, |stats| stats.idle_runs >= 4);
    assert!(stats.idle_runs >= 4, "{} runs", stats.idle_runs);
    // nothing of the batcher's own was used: no step, no block held or cached, nobody running
    assert_eq!((stats.steps, stats.held, stats.cached, stats.running, stats.waiting), (0, 0, 0, 0, 0));
    let passes = passes.lock().unwrap();
    assert!(passes.len() >= 4);
    assert!(passes.iter().all(|pass| pass == &vec![(0, IDLE.to_vec())]));
    // at its pace, not as fast as it can
    assert!(stats.idle_runs <= 110, "{} runs within two seconds, one every 20 ms", stats.idle_runs);
}

#[test]
fn requests_are_answered_as_without_idle_work() {
    let answers = |idle: Option<Idle>| {
        let (_worker, handle, passes) = start(idle);
        let mut got = Vec::new();
        for round in 0..6usize {
            // a prompt, then the same prompt and more: its full blocks are found again
            let tokens = prompt(20 + round * 9, round as u32);
            let mut generation = handle.submit(Request::new(tokens.clone(), 12)).unwrap();
            let first: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
            assert_eq!(first, expected(&tokens, 12), "round {round}");
            std::thread::sleep(Duration::from_millis(12));
            let mut longer = tokens.clone();
            longer.extend(&first[..8]);
            let mut generation = handle.submit(Request::new(longer.clone(), 5)).unwrap();
            let second: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
            assert_eq!(second, expected(&longer, 5), "round {round}");
            got.push((first, second, generation.cached()));
            std::thread::sleep(Duration::from_millis(12));
        }
        let stats = until(&handle, |stats| stats.running == 0);
        let passes = passes.lock().unwrap().clone();
        (got, stats, passes)
    };
    let (plain, plain_stats, _) = answers(None);
    let (idle, idle_stats, passes) = answers(Some(Idle::tokens(Duration::from_millis(3), IDLE.to_vec())));
    assert_eq!(plain, idle);
    assert!(idle_stats.idle_runs > 0);
    assert_eq!(plain_stats.idle_runs, 0);
    // the cache holds what it holds without: the same blocks cached, the same tokens found in it
    assert_eq!(
        (plain_stats.cached, plain_stats.cached_tokens, plain_stats.steps, plain_stats.blocks),
        (idle_stats.cached, idle_stats.cached_tokens, idle_stats.steps, idle_stats.blocks)
    );
    // and no request shared a pass with the idle work
    let of_idle = |pass: &Vec<(i32, Vec<u32>)>| pass.iter().any(|span| span == &(0, IDLE.to_vec()));
    assert!(passes.iter().any(of_idle));
    assert!(passes.iter().filter(|pass| of_idle(pass)).all(|pass| pass.len() == 1));
}

#[test]
fn idle_work_does_not_run_while_a_request_runs() {
    let runs = Arc::new(AtomicUsize::new(0));
    let counted = runs.clone();
    let work = IdleWork::Run(Box::new(move |_cx: &mut Cx<'_>| {
        counted.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }));
    let (_worker, handle, _passes) = start(Some(Idle { every: Duration::from_millis(1), work }));
    until(&handle, |stats| stats.idle_runs >= 2);
    let tokens = prompt(30, 4);
    let mut generation = handle.submit(Request::new(tokens.clone(), 400)).unwrap();
    assert_eq!(generation.next().unwrap().unwrap(), expected(&tokens, 1)[0]);
    let before = runs.load(Ordering::SeqCst);
    let rest: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
    assert_eq!(rest, expected(&tokens, 400)[1..]);
    // the last token is handed out before the batcher is idle again
    assert_eq!(runs.load(Ordering::SeqCst), before);
    let after = until(&handle, |stats| stats.idle_runs as usize > before).idle_runs;
    assert!(after as usize > before);
}

#[test]
fn idle_work_that_fails_ends_and_the_batcher_goes_on() {
    let runs = Arc::new(AtomicUsize::new(0));
    let counted = runs.clone();
    let work = IdleWork::Run(Box::new(move |_cx: &mut Cx<'_>| match counted.fetch_add(1, Ordering::SeqCst) {
        0 | 1 => Ok(()),
        _ => Err(Error::new("no more")),
    }));
    let (_worker, handle, _passes) = start(Some(Idle { every: Duration::from_millis(2), work }));
    until(&handle, |stats| stats.idle_runs >= 3);
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(runs.load(Ordering::SeqCst), 3);
    assert_eq!(handle.stats().idle_runs, 3);
    let tokens = prompt(11, 2);
    let got: Vec<u32> = handle.submit(Request::new(tokens.clone(), 6)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 6));
    // more tokens than a block holds are refused the same way
    let (_worker, handle, passes) = start(Some(Idle::tokens(Duration::from_millis(2), prompt(9, 1))));
    until(&handle, |stats| stats.idle_runs >= 1);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(handle.stats().idle_runs, 1);
    assert!(passes.lock().unwrap().is_empty());
}

#[test]
fn the_batcher_ends_with_its_handles_while_idle_work_is_set() {
    let (worker, handle, _passes) = start(Some(Idle::tokens(Duration::from_millis(5), IDLE.to_vec())));
    until(&handle, |stats| stats.idle_runs >= 2);
    drop(handle);
    let start = Instant::now();
    drop(worker);
    assert!(start.elapsed() < Duration::from_secs(2));
}
