//! A batcher's idle work ([`BatcherOptions::idle`]): it runs while the batcher has no request and
//! only then, on a cache of its own, for its window after the batcher last had work, and a request
//! is answered as it is without it. The default work is done only for a model it helps.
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
    /// What [`BatchModel::idle_work_helps`] says
    helps: bool,
}

impl BatchModel for Summing {
    fn layers(&self) -> Vec<LayerCache> {
        vec![LayerCache::Attention { kv_heads: 1, head_dim: DIM, dtype: Dtype::Float32, window: None }]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [9; 16]
    }

    fn idle_work_helps(&self) -> bool {
        self.helps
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
    start_with(idle, true)
}

/// [`start`] with a model that says whether idle work `helps` it.
fn start_with(idle: Option<Idle>, helps: bool) -> (Worker, BatchHandle, Passes) {
    let passes = Passes::default();
    let worker = Worker::spawn("idle").unwrap();
    let noted = passes.clone();
    let model = worker.own(move || Ok(Summing { passes: noted, helps })).unwrap();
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
    let idle = Idle { every: Duration::from_millis(1), window: None, work, only_where_it_helps: false };
    let (_worker, handle, _passes) = start(Some(idle));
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
    let idle = Idle { every: Duration::from_millis(2), window: None, work, only_where_it_helps: false };
    let (_worker, handle, _passes) = start(Some(idle));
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

#[test]
fn a_batcher_reads_a_token_every_second_for_a_minute_by_default() {
    let idle = BatcherOptions::default().idle.expect("idle work by default");
    assert_eq!(
        (idle.every, idle.window, idle.only_where_it_helps),
        (Duration::from_secs(1), Some(Duration::from_secs(60)), true)
    );
    assert!(matches!(idle.work, IdleWork::Tokens(ref tokens) if tokens == &[0]));
    // work the caller chose is done for any model, for the same window
    let chosen = Idle::tokens(Duration::from_millis(5), IDLE.to_vec());
    assert_eq!((chosen.window, chosen.only_where_it_helps), (Some(Duration::from_secs(60)), false));
}

#[test]
fn the_idle_work_stops_when_its_window_is_over_and_starts_again_after_a_request() {
    let every = Duration::from_millis(10);
    let window = Duration::from_millis(500);
    let (_worker, handle, _passes) = start(Some(Idle { window: Some(window), ..Idle::tokens(every, IDLE.to_vec()) }));
    // the runs stop: none for 200 ms (after the first, which can be slow: it may be the first thing the
    // process computes)
    let stopped = |handle: &BatchHandle| {
        let start = Instant::now();
        let mut last = handle.stats();
        let mut since = Instant::now();
        while since.elapsed() < Duration::from_millis(200) && start.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
            let now = handle.stats();
            if now.idle_runs != last.idle_runs {
                (last, since) = (now, Instant::now());
            }
        }
        assert!(since.elapsed() >= Duration::from_millis(200), "the idle work goes on: {last:?}");
        last
    };
    until(&handle, |stats| stats.idle_runs > 0);
    let first = stopped(&handle);
    // at most one run per `every` within the window, and its cache let go of
    assert!((1..=50).contains(&first.idle_runs), "{} runs in a window of 50 periods", first.idle_runs);
    assert_eq!(first.idle_bytes, 0);
    // a request: the window starts again when it is answered
    let tokens = prompt(13, 3);
    let got: Vec<u32> = handle.submit(Request::new(tokens.clone(), 4)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 4));
    let again = until(&handle, |stats| stats.idle_runs > first.idle_runs);
    assert!(again.idle_runs > first.idle_runs);
    let second = stopped(&handle);
    assert!(
        second.idle_runs - first.idle_runs <= 50,
        "{} runs in the second window",
        second.idle_runs - first.idle_runs
    );
    assert_eq!(second.idle_bytes, 0);
}

#[test]
fn the_idle_cache_is_kept_until_the_window_is_over() {
    // a window long enough for two runs when the first is slow (the first thing the process computes)
    let idle = Idle { window: Some(Duration::from_secs(1)), ..Idle::tokens(Duration::from_millis(5), IDLE.to_vec()) };
    let (_worker, handle, _passes) = start(Some(idle));
    // one block of 8 positions of one attention layer: keys and values of 32 floats
    const BYTES: usize = 8 * 2 * 32 * 4;
    let stats = until(&handle, |stats| stats.idle_runs >= 2);
    assert_eq!(stats.idle_bytes, BYTES);
    // kept while a request runs within the window
    let tokens = prompt(20, 1);
    let generation = handle.submit(Request::new(tokens.clone(), 400)).unwrap();
    let busy = until(&handle, |stats| stats.running > 0);
    assert_eq!((busy.running, busy.idle_bytes), (1, BYTES), "{busy:?}");
    let got: Vec<u32> = generation.map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 400));
    // and let go of when the window after the request is over
    let over = until(&handle, |stats| stats.idle_bytes == 0);
    assert_eq!(over.idle_bytes, 0, "{over:?}");
}

#[test]
fn the_default_work_is_done_only_for_a_model_it_helps() {
    let runs = |idle: Idle, helps: bool| {
        let (_worker, handle, passes) = start_with(Some(idle), helps);
        let stats = until(&handle, |stats| stats.idle_runs >= 2);
        if stats.idle_runs == 0 {
            std::thread::sleep(Duration::from_millis(50));
        }
        let tokens = prompt(9, 5);
        let got: Vec<u32> = handle.submit(Request::new(tokens.clone(), 3)).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(&tokens, 3));
        let idle_passes = passes.lock().unwrap().iter().filter(|pass| pass == &&vec![(0, vec![0])]).count();
        (handle.stats().idle_runs, idle_passes)
    };
    let default = || Idle { every: Duration::from_millis(5), ..Idle::default() };
    // the default's token 0, for a model that says nothing against it
    let (helped, passes) = runs(default(), true);
    assert!(helped >= 2 && passes >= 2, "{helped} runs, {passes} passes");
    // none for a model that says it does not help, the time to two runs and more having passed
    assert_eq!(runs(default(), false), (0, 0));
    // work the caller chose: done all the same
    let (chosen, _) = runs(Idle::tokens(Duration::from_millis(5), vec![0]), false);
    assert!(chosen >= 2, "{chosen} runs");
}
