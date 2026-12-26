//! The batcher on a model whose next token is known from its prefix: one attention layer whose
//! queries are zero, so that it averages its values over the sequence, and values that hold the
//! token. The mean times the number of positions is the sum of the sequence's tokens, and the next
//! token is that sum modulo the vocabulary. Every token a sequence gets therefore depends on every
//! key and value of its own sequence being in the cache where it should be, and on nothing of
//! another sequence's.
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use mlx_rt::serve::{
    Attend, Batch, BatchHandle, BatchModel, Batcher, BatcherOptions, BlockCodec, BlockName, CacheView, DiskTier,
    Finish, Grant, HookRow, LayerCache, Level, LogitsHook, MediaCache, MemoryBudget, NameKeys, Next, Pressure,
    PromptShare, Request, Sampling, WriteBudget,
};
use mlx_rt::{concatenate, Array, ChunkSize, Cx, Dtype, Priority, Quantization, Result, Step, Worker};

const VOCABULARY: i32 = 61;
const DIM: i32 = 32;

/// The model; `peaked` makes the scores of tokens other than the next one far lower, so that a
/// draw at temperature 1 is the next token too.
struct Summing {
    peaked: bool,
}

impl BatchModel for Summing {
    fn layers(&self) -> Vec<LayerCache> {
        vec![LayerCache::Attention { kv_heads: 1, head_dim: DIM, dtype: Dtype::Float32, window: None }]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [7; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let count = batch.len() as i32;
        let tokens = batch.tokens()?.astype(Dtype::Float32)?.reshape(&[count, 1, 1])?;
        // the token in the first feature, the rest zeros
        let mask: Vec<f32> = (0..DIM).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let values = tokens.mul(&Array::from_f32(&mask, &[1, 1, DIM])?)?;
        let queries = Array::zeros(&[count, 1, DIM], Dtype::Float32)?;
        let mean = cache.attend(0, &queries, &values, &values, &Attend::new(1.0))?;
        // the sum of the tokens so far: the mean times the number of positions
        let positions = batch.positions()?.astype(Dtype::Float32)?.add_scalar(1.0)?;
        let sum = mean.reshape(&[count, DIM])?.range(1, 0..1)?.reshape(&[count])?.mul(&positions)?.round(0)?;
        let next = sum.take(batch.sample_rows()?, 0)?;
        let next = next.sub(&next.div(&Array::scalar(VOCABULARY as f32)?)?.floor()?.mul_scalar(VOCABULARY as f32)?)?;
        let ids = Array::arange(0.0, VOCABULARY as f64, 1.0, Dtype::Float32)?.reshape(&[1, VOCABULARY])?;
        let hit = ids.eq(&next.reshape(&[-1, 1])?)?.astype(Dtype::Float32)?;
        hit.mul_scalar(if self.peaked { 30.0 } else { 1.0 })
    }
}

/// What the model gives: the running sums of the tokens, modulo the vocabulary.
fn expected(prompt: &[u32], count: usize, stop: Option<u32>) -> Vec<u32> {
    let mut sum: u64 = prompt.iter().map(|&t| t as u64).sum();
    let mut out = Vec::new();
    for _ in 0..count {
        let next = (sum % VOCABULARY as u64) as u32;
        out.push(next);
        if Some(next) == stop {
            break;
        }
        sum += next as u64;
    }
    out
}

fn prompt(length: usize, seed: u32) -> Vec<u32> {
    (0..length as u32).map(|i| (i * 7 + seed * 13) % VOCABULARY as u32).collect()
}

fn start(options: BatcherOptions) -> (Worker, BatchHandle) {
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Summing { peaked: true })).unwrap();
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle)
}

fn small() -> BatcherOptions {
    BatcherOptions { block_size: 8, step: ChunkSize::Fixed(24), blocks: 16, ..BatcherOptions::default() }
}

#[test]
fn sequences_join_and_leave_at_every_step() {
    let (worker, handle) = start(small());
    let mut threads = Vec::new();
    for i in 0..12usize {
        let handle = handle.clone();
        threads.push(std::thread::spawn(move || {
            // arrivals spread over the steps of the others
            std::thread::sleep(Duration::from_millis(3 * i as u64));
            let tokens = prompt(1 + i * 9, i as u32);
            let count = 3 + (i * 5) % 17;
            let generation = handle.submit(Request::new(tokens.clone(), count as u32)).unwrap();
            let got: Vec<u32> = generation.map(|t| t.unwrap()).collect();
            assert_eq!(got, expected(&tokens, count, None), "request {i}");
        }));
    }
    for thread in threads {
        thread.join().unwrap();
    }
    // the counters are those of the batcher's last step, published after it hands out the end
    let start = Instant::now();
    while handle.stats().running > 0 && start.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(2));
    }
    let stats = handle.stats();
    assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0));
    drop(handle);
    drop(worker);
}

#[test]
fn stop_sequences_end_a_generation() {
    let (_worker, handle) = start(small());
    let tokens = prompt(20, 3);
    let all = expected(&tokens, 30, None);
    let stop = all[6];
    let mut request = Request::new(tokens.clone(), 30);
    request.stop = vec![vec![stop]];
    let mut generation = handle.submit(request).unwrap();
    let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 30, Some(stop)));
    assert_eq!(generation.finish(), Some(&Finish::Stop));
    let mut generation = handle.submit(Request::new(tokens, 4)).unwrap();
    assert_eq!(generation.by_ref().count(), 4);
    assert_eq!(generation.finish(), Some(&Finish::Length));
}

#[test]
fn a_prefix_hit_gives_the_same_tokens() {
    let (_worker, handle) = start(small());
    let tokens = prompt(70, 5);
    let first = handle.submit(Request::new(tokens.clone(), 5)).unwrap();
    let got: Vec<u32> = first.map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 5, None));
    // the same prompt and more: its full blocks are found
    let mut longer = tokens.clone();
    longer.extend(&got[..4]);
    longer.extend(prompt(20, 9));
    let mut second = handle.submit(Request::new(longer.clone(), 6)).unwrap();
    let got: Vec<u32> = second.by_ref().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&longer, 6, None));
    // 70 prompt tokens and 4 of the 5 generated were in the cache: 9 full blocks of 8
    assert_eq!(second.cached(), Some(72));
    // the same prompt with a salt finds nothing
    let mut salted = Request::new(longer.clone(), 2);
    salted.cache_salt = Some([1; 16]);
    let mut third = handle.submit(salted).unwrap();
    assert_eq!(third.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&longer, 2, None));
    assert_eq!(third.cached(), Some(0));
    assert!(handle.stats().cached_tokens >= 72);
}

#[test]
fn eviction_and_preemption_with_a_budget_of_a_few_blocks() {
    // 10 blocks of 8 for sequences that need up to 6 each
    let options = BatcherOptions { blocks: 6, max_blocks: 10, ..small() };
    let (_worker, handle) = start(options);
    let generations: Vec<_> = (0..6)
        .map(|i| {
            let tokens = prompt(10 + 5 * i, i as u32);
            let mut request = Request::new(tokens.clone(), 20);
            request.priority = if i % 2 == 0 { Priority::Normal } else { Priority::Background };
            (tokens, handle.submit(request).unwrap())
        })
        .collect();
    for (tokens, generation) in generations {
        let got: Vec<u32> = generation.map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(&tokens, 20, None));
    }
    let stats = handle.stats();
    assert!(stats.preempted > 0, "{stats:?}");
    assert_eq!(stats.blocks, 10);
    // a prompt that can never fit fails, and the batcher carries on
    let too_long = handle.submit(Request::new(prompt(200, 1), 2)).unwrap();
    assert!(too_long.into_iter().any(|t| t.is_err()));
    let tokens = prompt(9, 2);
    let got: Vec<u32> = handle.submit(Request::new(tokens.clone(), 3)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 3, None));
}

#[test]
fn under_a_cache_limit_the_pools_grow_before_cached_blocks_are_taken() {
    // pools of 16 blocks of 8 positions; a block is its keys and its values, 32 float32 each
    let per_block = 2 * 8 * DIM as usize * 4;
    for limited in [false, true] {
        let (worker, handle) = start(BatcherOptions { cache_limit: limited.then_some(64 * per_block), ..small() });
        // four prompts of 41 tokens, each of which leaves five full blocks: 20 blocks to keep
        let prompts: Vec<Vec<u32>> = (1..=4).map(|seed| prompt(41, seed)).collect();
        for tokens in &prompts {
            let got: Vec<u32> = handle.submit(Request::new(tokens.clone(), 2)).unwrap().map(|t| t.unwrap()).collect();
            assert_eq!(got, expected(tokens, 2, None), "limited: {limited}");
        }
        let stats = settled(&handle);
        // with room under the limit the pools grew for them; without a limit the fourth prompt
        // took the blocks of the first
        assert_eq!(stats.blocks > 16, limited, "{stats:?}");
        assert_eq!(stats.cached, if limited { 20 } else { 15 }, "{stats:?}");
        let mut again = handle.submit(Request::new(prompts[0].clone(), 2)).unwrap();
        assert_eq!(again.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&prompts[0], 2, None));
        assert_eq!(again.cached(), Some(if limited { 40 } else { 0 }), "limited: {limited}");
        drop(handle);
        drop(worker);
    }
}

#[test]
fn a_dropped_generation_lets_go_of_its_blocks() {
    let (_worker, handle) = start(small());
    let mut generation = handle.submit(Request::new(prompt(40, 1), 1000)).unwrap();
    generation.next().unwrap().unwrap();
    drop(generation);
    for _ in 0..200 {
        if handle.stats().running == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let stats = handle.stats();
    assert_eq!((stats.running, stats.held), (0, 0), "{stats:?}");
}

/// [`Summing`] whose every pass takes 5 ms: a long prompt is read for a while.
struct Slow;

impl BatchModel for Slow {
    fn layers(&self) -> Vec<LayerCache> {
        Summing { peaked: true }.layers()
    }

    fn fingerprint(&self) -> [u8; 16] {
        [10; 16]
    }

    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        std::thread::sleep(Duration::from_millis(5));
        Summing { peaked: true }.forward(cx, batch, cache)
    }
}

/// A batcher of [`Slow`] that reads 8 tokens a step: a prompt of 1600 tokens takes a second.
fn start_slow() -> (Worker, BatchHandle) {
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Slow)).unwrap();
    let handle = Batcher::spawn(&worker, model, BatcherOptions { step: ChunkSize::Fixed(8), ..small() }).unwrap();
    (worker, handle)
}

#[test]
fn a_wait_for_a_token_ends_after_its_time_and_the_generation_goes_on() {
    let (_worker, handle) = start_slow();
    let tokens = prompt(240, 1);
    let mut generation = handle.submit(Request::new(tokens.clone(), 4)).unwrap();
    // 30 steps of 5 ms before the first token
    assert_eq!(generation.next_within(Duration::from_millis(20)).unwrap(), Next::Pending);
    assert_eq!(generation.finish(), None);
    let began = Instant::now();
    let (mut got, mut pending) = (Vec::new(), 0);
    loop {
        match generation.next_within(Duration::from_millis(10)).unwrap() {
            Next::Token(token) => got.push(token),
            Next::Pending => pending += 1,
            Next::Ended => break,
        }
        assert!(began.elapsed() < Duration::from_secs(20), "{got:?}");
    }
    assert_eq!(got, expected(&tokens, 4, None));
    assert!(pending > 0);
    assert_eq!(generation.finish(), Some(&Finish::Length));
    assert_eq!(generation.next_within(Duration::ZERO).unwrap(), Next::Ended);
    // a request that fails gives its error once, then its end
    let (_worker, handle) = start(BatcherOptions { max_blocks: 16, ..small() });
    let mut failed = handle.submit(Request::new(prompt(200, 1), 1)).unwrap();
    let error = loop {
        match failed.next_within(Duration::from_secs(1)) {
            Ok(Next::Pending) => assert!(began.elapsed() < Duration::from_secs(20)),
            Ok(other) => panic!("{other:?}"),
            Err(error) => break error,
        }
    };
    assert!(error.is_no_room(), "{error}");
    assert_eq!(failed.next_within(Duration::ZERO).unwrap(), Next::Ended);
    assert_eq!(failed.finish(), None);
}

#[test]
fn a_request_is_cancelled_from_another_thread_while_its_prompt_is_read() {
    let (_worker, handle) = start_slow();
    // a second to read, and the thread that reads the tokens waits for the first one
    let mut generation = handle.submit(Request::new(prompt(1600, 1), 4)).unwrap();
    let canceller = generation.canceller();
    // timed once the read is under way: the request's admission and first steps are the first
    // computation of the process, and take what the system takes to make its kernels ready (up to
    // seconds), which is not what this test is about
    let start = Instant::now();
    while handle.stats().steps < 3 {
        assert!(start.elapsed() < Duration::from_secs(60), "the read does not start: {:?}", handle.stats());
        std::thread::sleep(Duration::from_millis(1));
    }
    let start = Instant::now();
    let other = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(60));
        assert!(!canceller.is_cancelled());
        canceller.cancel();
        canceller
    });
    assert!(generation.next().is_none());
    let took = start.elapsed();
    assert_eq!(generation.finish(), Some(&Finish::Cancelled));
    assert!(took >= Duration::from_millis(60) && took < Duration::from_millis(600), "{took:?}");
    let canceller = other.join().unwrap();
    assert!(canceller.is_cancelled());
    // the sequence is gone with what it held, long before its prompt would have been read
    let stats = settled(&handle);
    assert_eq!((stats.running, stats.waiting, stats.held), (0, 0, 0), "{stats:?}");
    assert!(stats.steps < 150, "{stats:?}");
    // cancelling again does nothing, and the batcher serves the next request
    canceller.cancel();
    let short = prompt(9, 2);
    let got: Vec<u32> = handle.submit(Request::new(short.clone(), 3)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&short, 3, None));
    // tokens handed out before a request is cancelled come first
    let tokens = prompt(9, 3);
    let mut generation = handle.submit(Request::new(tokens.clone(), 100_000)).unwrap();
    let first = generation.next().unwrap().unwrap();
    assert_eq!(first, expected(&tokens, 1, None)[0]);
    generation.canceller().cancel();
    // it ends long before the tokens it asked for
    let rest: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
    assert_eq!(rest, expected(&tokens, 1 + rest.len(), None)[1..]);
    assert_eq!(generation.finish(), Some(&Finish::Cancelled));
}

#[test]
fn draws_depend_on_the_seed_alone() {
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Summing { peaked: false })).unwrap();
    let handle = Batcher::spawn(&worker, model, small()).unwrap();
    let run = |others: usize| -> Vec<u32> {
        let background: Vec<_> = (0..others)
            .map(|i| {
                let mut request = Request::new(prompt(5 + 7 * i, i as u32), 30);
                request.sampling = Sampling { top_k: Some(20), ..Sampling::temperature(1.0, 100 + i as u64) };
                handle.submit(request).unwrap()
            })
            .collect();
        let mut request = Request::new(prompt(30, 4), 25);
        request.sampling = Sampling { top_p: Some(0.9), min_p: Some(0.05), ..Sampling::temperature(0.8, 42) };
        let got = handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
        drop(background);
        got
    };
    let alone = run(0);
    assert_eq!(run(5), alone);
    assert_eq!(run(3), alone);
    // and differ from a greedy run
    let greedy: Vec<u32> = handle.submit(Request::new(prompt(30, 4), 25)).unwrap().map(|t| t.unwrap()).collect();
    assert_ne!(greedy, alone);
}

/// Records at which step of the batcher each request first sampled.
struct FirstSample {
    steps: u64,
    seen: Arc<Mutex<Vec<(u64, u64)>>>,
}

impl LogitsHook for FirstSample {
    fn logits(&mut self, rows: &[HookRow], logits: Array) -> Result<Array> {
        self.steps += 1;
        let mut seen = self.seen.lock().unwrap();
        for row in rows.iter().filter(|row| row.generated == 0) {
            seen.push((row.request, self.steps));
        }
        Ok(logits)
    }
}

#[test]
fn prompts_are_read_most_urgent_first() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let hook = FirstSample { steps: 0, seen: seen.clone() };
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Summing { peaked: true })).unwrap();
    // hold the worker so that both requests are there at the batcher's first step
    let gate = std::sync::Arc::new(std::sync::Barrier::new(2));
    let held = gate.clone();
    let blocker = worker.spawn_task(Priority::Interactive, move |_| {
        held.wait();
        std::thread::sleep(Duration::from_millis(50));
        Ok(Step::Done(()))
    });
    gate.wait();
    let options = BatcherOptions { step: ChunkSize::Fixed(16), hook: Some(Box::new(hook)), ..small() };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    let mut slow = Request::new(prompt(64, 1), 2);
    slow.priority = Priority::Background;
    let mut urgent = Request::new(prompt(64, 2), 2);
    urgent.priority = Priority::Interactive;
    let slow = handle.submit(slow).unwrap();
    let urgent = handle.submit(urgent).unwrap();
    let (slow_id, urgent_id) = (slow.id(), urgent.id());
    assert_eq!(urgent.collect::<Result<Vec<_>>>().unwrap().len(), 2);
    assert_eq!(slow.collect::<Result<Vec<_>>>().unwrap().len(), 2);
    blocker.wait().unwrap();
    let seen = seen.lock().unwrap().clone();
    let step_of = |id: u64| seen.iter().find(|(r, _)| *r == id).unwrap().1;
    // 64 tokens in steps of 16: the urgent prompt takes the first four steps
    assert_eq!(step_of(urgent_id), 1, "{seen:?}");
    assert!(step_of(slow_id) > step_of(urgent_id), "{seen:?}");
}

/// [`Summing`] that records how many rows each of its passes had.
struct Rows {
    seen: Arc<Mutex<Vec<usize>>>,
}

impl BatchModel for Rows {
    fn layers(&self) -> Vec<LayerCache> {
        Summing { peaked: true }.layers()
    }

    fn fingerprint(&self) -> [u8; 16] {
        Summing { peaked: true }.fingerprint()
    }

    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        self.seen.lock().unwrap().push(batch.spans().len());
        Summing { peaked: true }.forward(cx, batch, cache)
    }
}

#[test]
fn in_turn_every_pass_has_the_one_row_of_a_sequence_alone() {
    for in_turn in [false, true] {
        let rows = Arc::new(Mutex::new(Vec::new()));
        let seen = rows.clone();
        let worker = Worker::spawn("batcher").unwrap();
        let model = worker.own(move || Ok(Rows { seen })).unwrap();
        // hold the worker so that every request is there at the batcher's first step
        let gate = std::sync::Arc::new(std::sync::Barrier::new(2));
        let held = gate.clone();
        let blocker = worker.spawn_task(Priority::Interactive, move |_| {
            held.wait();
            std::thread::sleep(Duration::from_millis(50));
            Ok(Step::Done(()))
        });
        gate.wait();
        let handle = Batcher::spawn(&worker, model, BatcherOptions { in_turn, ..small() }).unwrap();
        // prompts of two steps, of one and of less, each with 12 tokens to generate
        let prompts = [prompt(40, 1), prompt(20, 2), prompt(9, 3), prompt(24, 4)];
        let running: Vec<_> = prompts.iter().map(|p| handle.submit(Request::new(p.clone(), 12)).unwrap()).collect();
        for (generation, prompt) in running.into_iter().zip(&prompts) {
            let got: Vec<u32> = generation.map(|t| t.unwrap()).collect();
            assert_eq!(got, expected(prompt, 12, None), "in turn: {in_turn}");
        }
        blocker.wait().unwrap();
        let rows = rows.lock().unwrap().clone();
        if in_turn {
            // no pass has two rows, and each token after a sequence's first has its own
            assert!(rows.iter().all(|&n| n == 1), "{rows:?}");
            assert!(rows.len() >= 4 * 12, "{rows:?}");
        } else {
            assert!(rows.contains(&4), "{rows:?}");
        }
        drop(handle);
        drop(worker);
    }
}

#[test]
fn prompts_that_arrive_together_are_read_together() {
    for share in [PromptShare::Even, PromptShare::ShortestFirst] {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let hook = FirstSample { steps: 0, seen: seen.clone() };
        let worker = Worker::spawn("batcher").unwrap();
        let model = worker.own(|| Ok(Summing { peaked: true })).unwrap();
        // hold the worker so that every request is there at the batcher's first step
        let gate = std::sync::Arc::new(std::sync::Barrier::new(2));
        let held = gate.clone();
        let blocker = worker.spawn_task(Priority::Interactive, move |_| {
            held.wait();
            std::thread::sleep(Duration::from_millis(50));
            Ok(Step::Done(()))
        });
        gate.wait();
        let options =
            BatcherOptions { step: ChunkSize::Fixed(16), prompt_share: share, hook: Some(Box::new(hook)), ..small() };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        let prompts: Vec<Vec<u32>> = (0..4).map(|i| prompt(64, 20 + i)).collect();
        let generations: Vec<_> = prompts.iter().map(|p| handle.submit(Request::new(p.clone(), 3)).unwrap()).collect();
        let ids: Vec<u64> = generations.iter().map(|g| g.id()).collect();
        for (tokens, generation) in prompts.iter().zip(generations) {
            assert_eq!(generation.map(|t| t.unwrap()).collect::<Vec<_>>(), expected(tokens, 3, None));
        }
        blocker.wait().unwrap();
        let seen = seen.lock().unwrap().clone();
        let steps: Vec<u64> = ids.iter().map(|id| seen.iter().find(|(r, _)| r == id).unwrap().1).collect();
        match share {
            // four prompts of 64 tokens in steps of 16, a quarter of each step each: all four
            // sample first in the same step
            PromptShare::Even => assert!(steps.iter().all(|&s| s == steps[0]), "{steps:?}"),
            // one after the other, each decoding while the next is read
            PromptShare::ShortestFirst => assert!(steps.windows(2).all(|w| w[0] < w[1]), "{steps:?}"),
        }
    }
}

/// Holds `worker` until the returned closure is called, so that every request submitted
/// meanwhile is there at the batcher's first step.
fn hold(worker: &Worker) -> impl FnOnce() {
    let gate = Arc::new(std::sync::Barrier::new(2));
    let (held, release) = (gate.clone(), Arc::new(std::sync::Barrier::new(2)));
    let released = release.clone();
    let blocker = worker.spawn_task(Priority::Interactive, move |_| {
        held.wait();
        released.wait();
        Ok(Step::Done(()))
    });
    gate.wait();
    move || {
        release.wait();
        blocker.wait().unwrap();
    }
}

#[test]
fn requests_that_start_as_a_prompt_being_read_wait_for_it_and_read_their_own_ends() {
    // four prompts with the same first 96 tokens (12 blocks) and 8 tokens of their own, and one
    // that shares nothing, all there at the first step
    let head = prompt(96, 1);
    let mut prompts: Vec<Vec<u32>> = (0..4).map(|i| [&head[..], &prompt(8, 30 + i)[..]].concat()).collect();
    prompts.push(prompt(40, 50));
    for follow in [true, false] {
        let worker = Worker::spawn("batcher").unwrap();
        let model = worker.own(|| Ok(Summing { peaked: true })).unwrap();
        let release = hold(&worker);
        let options = BatcherOptions { step: ChunkSize::Fixed(16), follow, blocks: 128, ..small() };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        let mut generations: Vec<_> =
            prompts.iter().map(|p| handle.submit(Request::new(p.clone(), 3)).unwrap()).collect();
        release();
        for (tokens, generation) in prompts.iter().zip(&mut generations) {
            assert_eq!(generation.map(|t| t.unwrap()).collect::<Vec<_>>(), expected(tokens, 3, None));
        }
        let cached: Vec<usize> = generations.iter().map(|g| g.cached().unwrap()).collect();
        let stats = settled(&handle);
        match follow {
            // the first reads the 96 tokens, the three others wait for it and read 8 each; the
            // one that shares nothing waits for nobody
            true => {
                assert_eq!(cached, [0, 96, 96, 96, 0], "{stats:?}");
                assert_eq!(stats.followed, 3, "{stats:?}");
                assert!(stats.prompt_tokens <= 104 + 3 * 8 + 40, "{stats:?}");
            }
            // all five read beside each other, each all of its prompt
            false => {
                assert_eq!(cached, [0; 5], "{stats:?}");
                assert_eq!(stats.followed, 0, "{stats:?}");
                assert!(stats.prompt_tokens >= 4 * 100 + 40, "{stats:?}");
            }
        }
    }
}

#[test]
fn a_request_waits_for_a_snapshot_of_the_prompt_being_read_where_it_can_resume() {
    // a model with state, a snapshot every 2 blocks: three prompts with the same first 100
    // tokens. The last snapshot among the 12 blocks they share is at 96, where the others resume
    let head = prompt(100, 2);
    let prompts: Vec<Vec<u32>> = (0..3).map(|i| [&head[..], &prompt(9, 40 + i)[..]].concat()).collect();
    // and with a prompt that shares 20 tokens with them: less than is worth waiting for
    let short = [&head[..20], &prompt(30, 60)[..]].concat();
    for exact in [false, true] {
        let worker = Worker::spawn("batcher").unwrap();
        let passes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let model = worker.own(move || Ok(Running { inside: false, prompt_passes: passes })).unwrap();
        let release = hold(&worker);
        let options = BatcherOptions {
            step: ChunkSize::Fixed(16),
            snapshot_every: Some(2),
            exact_resume: exact,
            blocks: 128,
            ..small()
        };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        let all: Vec<&Vec<u32>> = prompts.iter().chain([&short]).collect();
        let mut generations: Vec<_> =
            all.iter().map(|p| handle.submit(Request::new((*p).clone(), 3)).unwrap()).collect();
        release();
        for (tokens, generation) in all.iter().zip(&mut generations) {
            assert_eq!(generation.map(|t| t.unwrap()).collect::<Vec<_>>(), expected(tokens, 3, None), "exact: {exact}");
        }
        let cached: Vec<usize> = generations.iter().map(|g| g.cached().unwrap()).collect();
        let stats = settled(&handle);
        assert_eq!(cached[..3], [0, 96, 96], "exact: {exact}: {stats:?}");
        assert_eq!(stats.followed, 2, "exact: {exact}: {stats:?}");
    }
}

#[test]
fn requests_that_wait_for_a_prompt_whose_request_is_cancelled_are_answered() {
    let head = prompt(160, 3);
    let prompts: Vec<Vec<u32>> = (0..3).map(|i| [&head[..], &prompt(8, 70 + i)[..]].concat()).collect();
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Slow)).unwrap();
    let release = hold(&worker);
    let options = BatcherOptions { step: ChunkSize::Fixed(8), blocks: 128, ..small() };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    let mut generations: Vec<_> = prompts.iter().map(|p| handle.submit(Request::new(p.clone(), 3)).unwrap()).collect();
    release();
    // the first, which the others wait for, is given up while it reads
    std::thread::sleep(Duration::from_millis(20));
    drop(generations.remove(0));
    for (tokens, generation) in prompts[1..].iter().zip(&mut generations) {
        assert_eq!(generation.map(|t| t.unwrap()).collect::<Vec<_>>(), expected(tokens, 3, None));
    }
    let stats = settled(&handle);
    assert!(stats.followed >= 1, "{stats:?}");
}

/// [`Summing`] whose first step waits until the test lets it go: requests submitted meanwhile
/// come after the first request's first piece was read.
struct Held {
    first: Mutex<Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>>,
}

impl BatchModel for Held {
    fn layers(&self) -> Vec<LayerCache> {
        Summing { peaked: true }.layers()
    }

    fn fingerprint(&self) -> [u8; 16] {
        [9; 16]
    }

    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        if let Some((started, go)) = self.first.lock().unwrap().take() {
            started.send(()).unwrap();
            go.recv().unwrap();
        }
        Summing { peaked: true }.forward(cx, batch, cache)
    }
}

#[test]
fn prompts_submitted_together_finish_together() {
    // with longer steps for a prompt read alone as well: the first request's first piece is a
    // step's all the same, or it would have read its prompt before the others came
    for (together, alone) in [
        (Duration::from_secs(60), None),
        (Duration::ZERO, None),
        (Duration::from_secs(60), Some(ChunkSize::Fixed(256))),
    ] {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let hook = FirstSample { steps: 0, seen: seen.clone() };
        let (started, on_start) = std::sync::mpsc::channel();
        let (go, on_go) = std::sync::mpsc::channel();
        let worker = Worker::spawn("batcher").unwrap();
        let model = worker.own(move || Ok(Held { first: Mutex::new(Some((started, on_go))) })).unwrap();
        let options =
            BatcherOptions { step: ChunkSize::Fixed(64), alone, together, hook: Some(Box::new(hook)), ..small() };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        // the first request's first piece is read before the other three come
        let prompts: Vec<Vec<u32>> = (0..4).map(|i| prompt(256, 30 + i)).collect();
        let mut generations = vec![handle.submit(Request::new(prompts[0].clone(), 3)).unwrap()];
        on_start.recv().unwrap();
        generations.extend(prompts[1..].iter().map(|p| handle.submit(Request::new(p.clone(), 3)).unwrap()));
        go.send(()).unwrap();
        let ids: Vec<u64> = generations.iter().map(|g| g.id()).collect();
        for (tokens, generation) in prompts.iter().zip(generations) {
            assert_eq!(generation.map(|t| t.unwrap()).collect::<Vec<_>>(), expected(tokens, 3, None));
        }
        let seen = seen.lock().unwrap().clone();
        let steps: Vec<u64> = ids.iter().map(|id| seen.iter().find(|(r, _)| r == id).unwrap().1).collect();
        if together > Duration::ZERO {
            // read at one pace from the second step on: all four sample first in the same step
            assert!(steps.iter().all(|&s| s == steps[0]), "{steps:?}");
        } else {
            // a piece ahead of the others, the first samples first and decodes while they are read
            assert!(steps[1..].iter().all(|&s| s > steps[0]), "{steps:?}");
        }
    }
}

#[test]
fn the_batcher_takes_the_priority_of_its_most_urgent_request() {
    let (worker, handle) = start(small());
    // Background: a task of Normal priority runs all its steps before the batcher's next one
    let mut request = Request::new(prompt(10, 1), 400);
    request.priority = Priority::Background;
    let mut slow = handle.submit(request).unwrap();
    slow.next().unwrap().unwrap();
    let (watch, recorded) = (handle.clone(), Arc::new(Mutex::new(Vec::new())));
    let into = recorded.clone();
    let mut left = 5;
    let task = worker.spawn_task(Priority::Normal, move |_| {
        into.lock().unwrap().push(watch.stats().steps);
        std::thread::sleep(Duration::from_millis(2));
        left -= 1;
        Ok(if left == 0 { Step::Done(()) } else { Step::More })
    });
    task.wait().unwrap();
    let recorded = recorded.lock().unwrap().clone();
    assert!(recorded.windows(2).all(|w| w[0] == w[1]), "the batcher stepped between: {recorded:?}");
    drop(slow);

    // Interactive: the batcher's request is done before a Normal task's step
    let mut request = Request::new(prompt(10, 2), 40);
    request.priority = Priority::Interactive;
    let mut fast = handle.submit(request).unwrap();
    fast.next().unwrap().unwrap();
    let watch = handle.clone();
    let task = worker.spawn_task(Priority::Normal, move |_| Ok(Step::Done(watch.stats().running)));
    assert_eq!(task.wait().unwrap(), 0, "a Normal task ran while an Interactive request was running");
    assert_eq!(fast.count(), 39);
}

/// Bytes of one block of `small()`: 8 positions of one head of 32 float32, keys and values.
const BLOCK_BYTES: usize = 8 * DIM as usize * 4 * 2;

fn run_together(handle: &BatchHandle, requests: &[(Vec<u32>, usize)]) {
    let threads: Vec<_> = requests
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, (tokens, count))| {
            let handle = handle.clone();
            std::thread::spawn(move || {
                let got: Vec<u32> =
                    handle.submit(Request::new(tokens.clone(), count as u32)).unwrap().map(|t| t.unwrap()).collect();
                assert_eq!(got, expected(&tokens, count, None), "request {i}");
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
    // a client has its last token before the batcher's thread has let its sequence go: what the
    // callers read next (cached blocks, pools) is of the batcher at rest
    let start = Instant::now();
    loop {
        let stats = handle.stats();
        if stats.running == 0 && stats.waiting == 0 {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(10), "still running: {stats:?}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Asks for `bytes` until granted, for up to 10 s.
fn request_until_granted(account: &mlx_rt::serve::Account, bytes: usize, level: Level) {
    let start = Instant::now();
    loop {
        match account.request(bytes, level) {
            Grant::Granted => return,
            Grant::Refused => panic!("refused: {account:?}"),
            Grant::Wait(wait) => {
                while !wait.is_woken() {
                    assert!(start.elapsed() < Duration::from_secs(10), "not granted: {:?}", account);
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
    }
}

#[test]
fn pools_grow_only_as_far_as_the_budget_grants() {
    // room for 12 blocks; two requests of 10 blocks each take turns
    let budget = MemoryBudget::new(12 * BLOCK_BYTES);
    let options = BatcherOptions { blocks: 4, budget: Some(budget.clone()), ..small() };
    let (_worker, handle) = start(options);
    run_together(&handle, &[(prompt(60, 1), 20), (prompt(60, 2), 20)]);
    let stats = handle.stats();
    assert!(stats.blocks <= 12, "{stats:?}");
    assert!(budget.held() <= budget.limit());
}

#[test]
fn what_the_budget_can_never_hold_fails_at_once_and_runs_under_a_higher_limit() {
    let budget = MemoryBudget::new(64 * BLOCK_BYTES);
    let options = BatcherOptions { blocks: 4, budget: Some(budget.clone()), ..small() };
    let (_worker, handle) = start(options);
    // another part of the program holds all but 4 blocks and cannot give them back
    let other = budget.account("other");
    other.set(60 * BLOCK_BYTES);
    let tokens = prompt(48, 1);
    let failed: Vec<_> = handle.submit(Request::new(tokens.clone(), 3)).unwrap().collect();
    assert!(matches!(failed.as_slice(), [Err(e)] if e.is_no_room()), "{failed:?}");
    assert_eq!(handle.stats().held, 0, "none of it was read");
    // what fits still runs
    let short = prompt(9, 2);
    let got: Vec<u32> = handle.submit(Request::new(short.clone(), 3)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&short, 3, None));
    // and so does the long one once the limit is higher
    budget.set_limit(128 * BLOCK_BYTES);
    let got: Vec<u32> = handle.submit(Request::new(tokens.clone(), 3)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 3, None));
    assert!(budget.held() <= budget.limit());
}

#[test]
fn another_holder_gets_cached_blocks_back() {
    let budget = MemoryBudget::new(64 * BLOCK_BYTES);
    let options = BatcherOptions { budget: Some(budget.clone()), ..small() };
    let (_worker, handle) = start(options);
    run_together(&handle, &[(prompt(100, 1), 10), (prompt(100, 2), 10), (prompt(100, 3), 10)]);
    let before = handle.stats();
    assert!(before.cached > 0 && before.blocks > 16, "{before:?}");
    // another part of the program wants all but 16 blocks: the batcher gives back cached blocks,
    // the least recently used first, and shrinks its pools (to a multiple of 16 blocks)
    let other = budget.account("other");
    request_until_granted(&other, budget.limit() - 16 * BLOCK_BYTES, Level::Cached);
    let after = handle.stats();
    assert!(after.cached < before.cached && after.cached <= 16, "{after:?}");
    assert!(after.bytes <= 16 * BLOCK_BYTES, "{after:?}");
    assert!(budget.held() <= budget.limit());
    // what was given back is counted: the blocks, and their bytes
    assert_eq!(before.reclaimed_blocks, 0, "{before:?}");
    assert!(after.reclaimed_blocks >= (before.cached - after.cached) as u64, "{after:?}");
    assert_eq!(after.reclaimed_bytes, after.reclaimed_blocks * BLOCK_BYTES as u64, "{after:?}");
    // this model keeps no state: no snapshot went with them
    assert_eq!(after.reclaimed_snapshots, 0, "{after:?}");
    // and it still serves, within what is left
    drop(other);
    run_together(&handle, &[(prompt(100, 1), 10)]);
}

#[test]
fn the_batcher_gives_back_before_or_after_another_cache_as_their_orders_say() {
    for batcher_first in [true, false] {
        let budget = MemoryBudget::new(128 * BLOCK_BYTES);
        let (batcher, other_cache) = if batcher_first { (0, 1) } else { (1, 0) };
        let options = BatcherOptions { budget: Some(budget.clone()), reclaim_order: batcher, ..small() };
        let (_worker, handle) = start(options);
        run_together(&handle, &[(prompt(100, 1), 10), (prompt(100, 2), 10), (prompt(100, 3), 10)]);
        let before = handle.stats();
        assert!(before.cached >= 24, "{before:?}");
        // a cache of media with 24 entries of a block's bytes each
        let media: MediaCache<u32, u8> =
            MediaCache::new(24 * BLOCK_BYTES).with_budget(&budget, "media").with_order(other_cache);
        for key in 0..24 {
            media.insert(key, 0, BLOCK_BYTES);
        }
        // 16 blocks more than fit (what the batcher's pools shrink by at the least), which either
        // could give back alone
        let other = budget.account("other");
        request_until_granted(&other, budget.limit() - budget.held() + 16 * BLOCK_BYTES, Level::Cached);
        let after = handle.stats();
        let given = (after.reclaimed_blocks, media.stats().reclaimed_bytes);
        match batcher_first {
            true => assert_eq!(given, (16, 0), "{after:?}"),
            false => assert_eq!(given, (0, 16 * BLOCK_BYTES as u64), "{after:?}"),
        }
        assert!(budget.held() <= budget.limit(), "{budget:?}");
    }
}

#[test]
fn critical_pressure_preempts_and_normal_lets_it_resume() {
    let budget = MemoryBudget::new(64 * BLOCK_BYTES).with_low_water(4 * BLOCK_BYTES);
    let options = BatcherOptions { budget: Some(budget.clone()), ..small() };
    // every pass takes 5 ms: the 300 tokens take a second and a half, so that the request is
    // still running when the pressure is set, however late this thread gets to it
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Slow)).unwrap();
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    let tokens = prompt(120, 4);
    let count = 300;
    let thread = {
        let (handle, tokens) = (handle.clone(), tokens.clone());
        std::thread::spawn(move || -> Vec<u32> {
            let mut request = Request::new(tokens, count as u32);
            request.priority = Priority::Background;
            handle.submit(request).unwrap().map(|t| t.unwrap()).collect()
        })
    };
    // under way
    let start = Instant::now();
    while handle.stats().running == 0 {
        assert!(start.elapsed() < Duration::from_secs(10), "not started: {:?}", handle.stats());
        std::thread::sleep(Duration::from_millis(2));
    }
    std::thread::sleep(Duration::from_millis(20));
    budget.set_pressure(Pressure::Critical);
    let start = Instant::now();
    while handle.stats().preempted == 0 {
        // a request that is over has nothing left to preempt: the test came too late, which is
        // not what it is about
        assert!(!thread.is_finished(), "the request ended before the pressure reached it: {:?}", handle.stats());
        assert!(start.elapsed() < Duration::from_secs(10), "not preempted: {:?}", handle.stats());
        std::thread::sleep(Duration::from_millis(2));
    }
    std::thread::sleep(Duration::from_millis(50));
    budget.set_pressure(Pressure::Normal);
    assert_eq!(thread.join().unwrap(), expected(&tokens, count, None));
    drop(handle);
    drop(worker);
}

/// [`Summing`] with a layer of state as large as a block of `small()`, which counts the steps a
/// sequence took part in: its snapshots weigh in a budget as the blocks do.
struct Wide;

/// A snapshot of [`Wide`]: its one layer of state.
const WIDE_SNAPSHOT_BYTES: u64 = BLOCK_BYTES as u64;

impl BatchModel for Wide {
    fn layers(&self) -> Vec<LayerCache> {
        let mut layers = Summing { peaked: true }.layers();
        layers.push(LayerCache::State { shapes: vec![vec![BLOCK_BYTES as i32 / 4]], dtype: Dtype::Float32 });
        layers
    }

    fn fingerprint(&self) -> [u8; 16] {
        [9; 16]
    }

    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let state = cache.state(1)?;
        let counted = state.into_iter().map(|s| s.add_scalar(1.0)).collect::<Result<Vec<_>>>()?;
        cache.set_state(1, counted)?;
        Summing { peaked: true }.forward(cx, batch, cache)
    }
}

/// What a request gives, read on a thread of its own. A request that has not ended after 20 s
/// fails the test: the worker is left behind, since its drop would wait for the request. The
/// worker and the handle come back in the order that drops the handle first.
fn answered(worker: Worker, handle: BatchHandle, request: Request) -> (Worker, BatchHandle, Vec<Result<u32>>) {
    let (sender, receiver) = std::sync::mpsc::channel();
    let submitter = handle.clone();
    std::thread::spawn(move || {
        let all: Vec<Result<u32>> = submitter.submit(request).unwrap().collect();
        let _ = sender.send(all);
    });
    match receiver.recv_timeout(Duration::from_secs(20)) {
        Ok(all) => (worker, handle, all),
        Err(_) => {
            let stats = handle.stats();
            std::mem::forget(worker);
            panic!("the request has not ended: {stats:?}");
        }
    }
}

#[test]
fn a_prompt_goes_on_when_only_its_own_snapshots_are_in_the_way() {
    // a budget of 44 blocks, a prompt of 40, and a snapshot as large as a block at every block:
    // the pools and the snapshots fill the budget together after 22 blocks, and the next block
    // fits only once a snapshot of the prompt's own has gone
    let budget = MemoryBudget::new(44 * BLOCK_BYTES);
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Wide)).unwrap();
    let options = BatcherOptions { budget: Some(budget.clone()), snapshot_every: Some(1), ..small() };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    let tokens = prompt(320, 1);
    let (worker, handle, got) = answered(worker, handle, Request::new(tokens.clone(), 3));
    let got: Vec<u32> = got.into_iter().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 3, None));
    assert!(budget.held() <= budget.limit(), "{budget:?}");
    // the snapshots that went are counted, though no block went with them
    let stats = handle.stats();
    assert!(stats.reclaimed_snapshots > 0, "{stats:?}");
    assert_eq!(stats.reclaimed_blocks, 0, "{stats:?}");
    assert_eq!(stats.reclaimed_bytes, stats.reclaimed_snapshots * WIDE_SNAPSHOT_BYTES, "{stats:?}");
    // and a request after it is served
    let short = prompt(9, 2);
    let (worker, handle, got) = answered(worker, handle, Request::new(short.clone(), 3));
    let got: Vec<u32> = got.into_iter().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&short, 3, None));
    drop(handle);
    drop(worker);
}

#[test]
fn another_holder_gets_cached_blocks_and_their_snapshots_back() {
    let budget = MemoryBudget::new(64 * BLOCK_BYTES);
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Wide)).unwrap();
    let options = BatcherOptions { budget: Some(budget.clone()), snapshot_every: Some(1), ..small() };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    // 12 blocks, with a snapshot as large as a block at the end of each but the last, which the
    // prompt's last token is in
    let tokens = prompt(96, 1);
    let (worker, handle, got) = answered(worker, handle, Request::new(tokens.clone(), 3));
    let got: Vec<u32> = got.into_iter().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 3, None));
    // the request has its last token before the batcher has let its sequence go and kept its
    // blocks: the counters to start from are those of the batcher at rest
    let before = settled(&handle);
    assert!(before.cached >= 12 && before.snapshots >= 11, "{before:?}");
    assert_eq!((before.reclaimed_blocks, before.reclaimed_snapshots, before.reclaimed_bytes), (0, 0, 0), "{before:?}");
    // another part of the program wants all of the budget but 16 blocks' bytes, what the pools
    // shrink to at the least: the snapshots have to go
    let other = budget.account("other");
    request_until_granted(&other, budget.limit() - 16 * BLOCK_BYTES, Level::Cached);
    let after = handle.stats();
    assert!(budget.held() <= budget.limit(), "{budget:?}");
    // the blocks that went and the snapshots that went, each counted, and the bytes of both
    assert!(after.reclaimed_blocks > 0, "{after:?}");
    assert_eq!(after.reclaimed_snapshots, (before.snapshots - after.snapshots) as u64, "{after:?}");
    assert!(after.reclaimed_snapshots > 0, "{after:?}");
    assert_eq!(
        after.reclaimed_bytes,
        after.reclaimed_blocks * BLOCK_BYTES as u64 + after.reclaimed_snapshots * WIDE_SNAPSHOT_BYTES,
        "{after:?}"
    );
    drop(other);
    drop(handle);
    drop(worker);
}

#[test]
fn what_another_holder_keeps_as_cached_memory_makes_room_for_a_prompt() {
    // a cache of media holds 30 of the budget's 44 blocks, all of which it gives back when asked:
    // a prompt of 40 blocks is not refused for them
    let budget = MemoryBudget::new(44 * BLOCK_BYTES);
    let media: MediaCache<u32, u8> = MediaCache::new(30 * BLOCK_BYTES).with_budget(&budget, "media");
    for key in 0..3 {
        media.insert(key, 0, 10 * BLOCK_BYTES);
    }
    assert_eq!(budget.held(), 30 * BLOCK_BYTES);
    let options = BatcherOptions { blocks: 4, budget: Some(budget.clone()), ..small() };
    let (worker, handle) = start(options);
    let tokens = prompt(320, 1);
    let (worker, handle, got) = answered(worker, handle, Request::new(tokens.clone(), 3));
    let got: Vec<u32> = got.into_iter().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 3, None));
    assert!(media.stats().bytes <= 3 * BLOCK_BYTES, "{:?}", media.stats());
    assert!(budget.held() <= budget.limit(), "{budget:?}");
    drop(handle);
    drop(worker);
}

#[test]
fn blocks_that_leave_memory_come_back_from_the_disk() {
    let dir = std::env::temp_dir().join(format!("mlx-rt-batcher-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let tokens = prompt(70, 5);
    let mut longer = tokens.clone();
    longer.extend(prompt(20, 9));
    {
        let disk = DiskTier::open(&dir, 1 << 24).unwrap();
        // 16 blocks and no more: the next requests take the first one's cached blocks
        let options = BatcherOptions { max_blocks: 16, disk: Some(disk.clone()), ..small() };
        let (_worker, handle) = start(options);
        run_together(&handle, &[(tokens.clone(), 5)]);
        run_together(&handle, &[(prompt(100, 1), 20)]);
        run_together(&handle, &[(prompt(100, 2), 20)]);
        // the files are written on the tier's thread, after the blocks were sent to it: counted
        // once those writes are done. Nothing was left unwritten
        disk.flush();
        assert!(disk.len() >= 8, "{} files", disk.len());
        assert_eq!(handle.stats().unspilled, 0);
        let mut generation = handle.submit(Request::new(longer.clone(), 6)).unwrap();
        let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(&longer, 6, None));
        // the 8 full blocks of the first 70 tokens came back from the disk
        assert_eq!(generation.cached(), Some(64));
    }
    // another batcher, later, with the same directory
    let disk = DiskTier::open(&dir, 1 << 24).unwrap();
    let (_worker, handle) = start(BatcherOptions { disk: Some(disk), ..small() });
    let mut generation = handle.submit(Request::new(longer.clone(), 6)).unwrap();
    let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&longer, 6, None));
    // at least those 8 blocks; more if the first batcher wrote the longer request's blocks too as it
    // ended
    let cached = generation.cached().unwrap();
    assert!(cached >= 64 && cached % 8 == 0, "{cached} cached");
    drop(handle);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Files in the tier's directory under the names another build of the library gave them: here
/// those of a build that named blocks by the model's fingerprint alone, as releases up to 0.3.2
/// did. This build names its blocks by the fingerprint with its own version and its commits of
/// MLX hashed in, so it finds none of them: the prompt is read in full, nothing is read from the
/// files, no request fails, and the blocks it writes itself come back in a later batcher.
#[test]
fn the_files_of_another_build_are_not_read() {
    let dir = Scratch::new("other-build");
    let tokens = prompt(70, 5);
    {
        let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
        let keys = NameKeys { fingerprint: Summing { peaked: true }.fingerprint(), ..NameKeys::default() };
        let mut parent = None;
        for block in tokens.chunks_exact(8) {
            let name = BlockName::new(parent, block, &keys);
            // what would give other tokens if it were taken for the block's keys and values
            let stale = Array::from_f32(&[1e6; 8 * DIM as usize], &[8, 1, DIM]).unwrap();
            disk.save(&name, keys.fingerprint, &[stale.clone(), stale]).unwrap();
            parent = Some(name);
        }
        assert_eq!(disk.len(), 8);
    }
    let stale = dir.sizes(".block.safetensors").len();
    {
        let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
        let (_worker, handle) = start(BatcherOptions { disk: Some(disk.clone()), ..small() });
        let mut generation = handle.submit(Request::new(tokens.clone(), 6)).unwrap();
        let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(&tokens, 6, None));
        assert_eq!(generation.cached(), Some(0));
        assert_eq!(disk.bytes_read(), 0);
        assert_eq!(settled(&handle).restored_blocks, 0);
    }
    // the other build's files are still there, beside this build's
    assert!(dir.sizes(".block.safetensors").len() >= stale + 8);
    let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
    let (_worker, handle) = start(BatcherOptions { disk: Some(disk.clone()), ..small() });
    let mut generation = handle.submit(Request::new(tokens.clone(), 6)).unwrap();
    let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 6, None));
    assert_eq!(generation.cached(), Some(64));
    assert!(disk.bytes_read() > 0);
}

/// The blocks of [`blocks_that_leave_memory_come_back_from_the_disk`] packed in 4 bits (and the
/// keys in 8, the values in 4): written to the files and read back as they are packed, in the
/// same batcher and in a later one; a batcher that packs otherwise finds none of them. The
/// model's values are a token and zeros, which 16 levels hold exactly: a group's range starts at
/// zero and ends at the token.
#[test]
fn blocks_packed_in_4_bits_come_back_from_the_disk() {
    let q = |bits| Some(Quantization::Affine { group_size: 32, bits });
    for (label, kv, key) in [("kv4", q(4), None), ("k8v4", q(4), q(8))] {
        let dir = Scratch::new(label);
        let packed = || BatcherOptions { kv_quantization: kv, key_quantization: key, ..small() };
        let tokens = prompt(70, 5);
        let mut longer = tokens.clone();
        longer.extend(prompt(20, 9));
        {
            let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
            let (_worker, handle) = start(BatcherOptions { max_blocks: 16, disk: Some(disk.clone()), ..packed() });
            run_together(&handle, &[(tokens.clone(), 5)]);
            run_together(&handle, &[(prompt(100, 1), 20)]);
            run_together(&handle, &[(prompt(100, 2), 20)]);
            // counted once the tier's thread has written what was sent to it
            disk.flush();
            assert!(disk.len() >= 8, "{label}: {} files", disk.len());
            assert_eq!(handle.stats().unspilled, 0, "{label}");
            let mut generation = handle.submit(Request::new(longer.clone(), 6)).unwrap();
            let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
            assert_eq!(got, expected(&longer, 6, None), "{label}");
            assert_eq!(generation.cached(), Some(64), "{label}");
        }
        // a block's file: 8 positions of one head of 32 features, keys and values, in 4 bits 16
        // bytes a position and in 8 bits 32, against 128 in float32
        let largest = dir.sizes(".block.safetensors").into_iter().max().unwrap();
        assert!(largest < 2 * 8 * 128, "{label}: a file of {largest} bytes");
        // a batcher that packs in 8 bits, and one that does not pack: other blocks, none found
        for other in [BatcherOptions { kv_quantization: q(8), ..small() }, small()] {
            let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
            let (_worker, handle) = start(BatcherOptions { disk: Some(disk), ..other });
            let mut generation = handle.submit(Request::new(tokens.clone(), 3)).unwrap();
            let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
            assert_eq!(got, expected(&tokens, 3, None), "{label}");
            assert_eq!(generation.cached(), Some(0), "{label}");
        }
        // a later batcher that packs the same way, with the same directory
        let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
        let (_worker, handle) = start(BatcherOptions { disk: Some(disk), ..packed() });
        let mut generation = handle.submit(Request::new(longer.clone(), 6)).unwrap();
        let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(&longer, 6, None), "{label}");
        let cached = generation.cached().unwrap();
        assert!(cached >= 64 && cached % 8 == 0, "{label}: {cached} cached");
    }
}

#[test]
fn a_key_packing_without_a_packing_of_the_values_is_refused() {
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Summing { peaked: true })).unwrap();
    let key_quantization = Some(Quantization::Affine { group_size: 32, bits: 8 });
    assert!(Batcher::spawn(&worker, model, BatcherOptions { key_quantization, ..small() }).is_err());
}

/// A directory of its own under the system's temporary directory, removed when dropped.
struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(label: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("mlx-rt-batcher-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Scratch(dir)
    }

    /// The sizes of the tier's files whose names end with `suffix`.
    fn sizes(&self, suffix: &str) -> Vec<u64> {
        std::fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap())
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(suffix))
            .map(|entry| entry.metadata().unwrap().len())
            .collect()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A batcher of [`Running`], whose tokens are right only if the state a prefix resumes from is
/// the one kept at its end.
fn start_running(options: BatcherOptions) -> (Worker, BatchHandle) {
    let worker = Worker::spawn("batcher").unwrap();
    let passes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let model = worker.own(move || Ok(Running { inside: false, prompt_passes: passes })).unwrap();
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle)
}

/// One request alone: its tokens, checked, and how many of its prompt's tokens were cached.
fn ask(handle: &BatchHandle, tokens: &[u32], count: usize) -> usize {
    let mut generation = handle.submit(Request::new(tokens.to_vec(), count as u32)).unwrap();
    let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(tokens, count, None));
    generation.cached().unwrap()
}

/// Runs `tokens` on a batcher of [`Running`] that ends afterwards, so that its cached blocks and
/// snapshots are all in the files of `dir`.
fn written_by_a_first_batcher(dir: &Scratch, tokens: &[u32], options: BatcherOptions) {
    let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
    let (worker, handle) = start_running(BatcherOptions { disk: Some(disk), ..options });
    assert_eq!(ask(&handle, tokens, 3), 0);
    drop(handle);
    drop(worker);
}

#[test]
fn a_prefix_longer_than_the_idle_pools_comes_back_from_the_disk() {
    let dir = Scratch::new("grow");
    // 12 full blocks of 8, and one snapshot, at the end of the twelfth: the prefix is resumed
    // there or nowhere
    let tokens = prompt(100, 3);
    let options = || BatcherOptions { blocks: 4, max_blocks: 64, snapshot_every: None, ..small() };
    written_by_a_first_batcher(&dir, &tokens, options());
    assert_eq!(dir.sizes(".snapshot.safetensors").len(), 1);
    // another batcher, whose pools start at 4 blocks: they grow for the 12 read back
    let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
    let (_worker, handle) = start_running(BatcherOptions { disk: Some(disk.clone()), ..options() });
    let longer = [&tokens[..], &prompt(10, 4)[..]].concat();
    assert_eq!(ask(&handle, &longer, 3), 96);
    let stats = settled(&handle);
    assert_eq!(stats.restored_blocks, 12, "{stats:?}");
    assert!(stats.blocks >= 14, "{stats:?}");
}

#[test]
fn a_prefix_that_cannot_be_installed_is_not_read() {
    let dir = Scratch::new("refused");
    let tokens = prompt(100, 3);
    let options = || BatcherOptions { blocks: 4, max_blocks: 64, snapshot_every: None, ..small() };
    written_by_a_first_batcher(&dir, &tokens, options());
    // pools that end at 8 blocks: the prefix's one snapshot is at its twelfth, so nothing of it
    // could be resumed, and nothing is read
    let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
    let (_worker, handle) = start_running(BatcherOptions { max_blocks: 8, disk: Some(disk.clone()), ..options() });
    // 6 blocks: fits, and shares 5 blocks with the prefix, none of which ends at a snapshot
    assert_eq!(ask(&handle, &tokens[..44], 3), 0);
    // the whole prompt cannot run in 8 blocks; it fails without the files being read
    let whole = handle.submit(Request::new(tokens.clone(), 3)).unwrap();
    assert!(whole.into_iter().any(|t| t.is_err()));
    assert_eq!(disk.bytes_read(), 0);
    let stats = settled(&handle);
    assert_eq!((stats.restored_blocks, stats.held), (0, 0), "{stats:?}");
    // and the batcher carries on
    assert_eq!(ask(&handle, &prompt(9, 2), 3), 0);
}

#[test]
fn a_restore_reads_the_one_snapshot_it_resumes_from() {
    let dir = Scratch::new("one-snapshot");
    // a snapshot every 2 blocks: 6 in the prompt's 12 full blocks
    let tokens = prompt(100, 1);
    let options = || BatcherOptions { snapshot_every: Some(2), ..small() };
    written_by_a_first_batcher(&dir, &tokens, options());
    let (blocks, snapshots) = (dir.sizes(".block.safetensors"), dir.sizes(".snapshot.safetensors"));
    assert!(blocks.len() >= 12 && snapshots.len() >= 6, "{} blocks, {} snapshots", blocks.len(), snapshots.len());
    // files of one kind are of one size
    let (block, snapshot) = (blocks[0], snapshots[0]);
    assert!(blocks.iter().all(|&b| b == block) && snapshots.iter().all(|&s| s == snapshot));
    let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
    let (_worker, handle) = start_running(BatcherOptions { disk: Some(disk.clone()), ..options() });
    // the whole prompt again: its 12 blocks, and the snapshot at the twelfth alone
    let longer = [&tokens[..], &prompt(5, 6)[..]].concat();
    assert_eq!(ask(&handle, &longer, 3), 96);
    assert_eq!(disk.bytes_read(), 12 * block + snapshot);
    // a prompt that shares its first 20 tokens resumes at 16: the blocks are in memory by now,
    // and the snapshot at the second block is read then
    let shared = [&tokens[..20], &prompt(9, 5)[..]].concat();
    assert_eq!(ask(&handle, &shared, 3), 16);
    assert_eq!(disk.bytes_read(), 12 * block + 2 * snapshot);
    let stats = settled(&handle);
    assert_eq!(stats.restored_blocks, 12, "{stats:?}");
}

/// The snapshots kept on the way through a prompt go to the files with the rest of what leaves
/// memory: a later batcher resumes a prompt that shares part of it at the last one in that part.
#[test]
fn the_snapshots_on_the_way_through_a_prompt_go_to_the_files_with_the_rest() {
    let dir = Scratch::new("on-the-way");
    // a snapshot every 2 blocks: 5 on the way through the prompt's 12 full blocks, one at its end
    let tokens = prompt(100, 1);
    let options = || BatcherOptions { snapshot_every: Some(2), ..small() };
    let shares = |tokens: &[u32], shared: usize, seed: u32| [&tokens[..shared], &prompt(9, seed)[..]].concat();
    {
        let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
        let (_worker, handle) = start_running(BatcherOptions { disk: Some(disk), ..options() });
        assert_eq!(ask(&handle, &tokens, 3), 0);
        assert_eq!(settled(&handle).snapshots, 6);
        // in memory, a prompt that shares its first 20 tokens resumes at the one at 16
        assert_eq!(ask(&handle, &shares(&tokens, 20, 5), 3), 16);
    }
    // written as the batcher ended: the prompt's six (16 to 96) and the end of the prompt that
    // resumed at 16 (24)
    assert_eq!(dir.sizes(".snapshot.safetensors").len(), 7);
    assert!(dir.sizes(".block.safetensors").len() >= 12);
    let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
    let (_worker, handle) = start_running(BatcherOptions { disk: Some(disk.clone()), ..options() });
    // a later batcher: the whole prompt resumes at its end, a prompt that leaves it after 70
    // tokens at 64, and one that leaves it before the first snapshot reads from its start
    assert_eq!(ask(&handle, &[&tokens[..], &prompt(5, 6)[..]].concat(), 3), 96);
    assert_eq!(ask(&handle, &shares(&tokens, 70, 7), 3), 64);
    assert_eq!(ask(&handle, &shares(&tokens, 12, 8), 3), 0);
}

#[test]
fn requests_that_arrive_together_read_the_files_of_the_prefix_they_share_once() {
    // a prompt of 12 full blocks in the files, with a snapshot every 2 blocks
    let tokens = prompt(100, 1);
    let options = || BatcherOptions { snapshot_every: Some(2), blocks: 128, ..small() };
    // four requests that go on from it, there at the first step of another batcher
    let longer: Vec<Vec<u32>> = (0..4).map(|i| [&tokens[..], &prompt(5, 20 + i)[..]].concat()).collect();
    for follow in [true, false] {
        let dir = Scratch::new(if follow { "read-once" } else { "read-by-each" });
        written_by_a_first_batcher(&dir, &tokens, options());
        let (block, snapshot) = (dir.sizes(".block.safetensors")[0], dir.sizes(".snapshot.safetensors")[0]);
        let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
        let worker = Worker::spawn("batcher").unwrap();
        let passes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let model = worker.own(move || Ok(Running { inside: false, prompt_passes: passes })).unwrap();
        let release = hold(&worker);
        let handle =
            Batcher::spawn(&worker, model, BatcherOptions { disk: Some(disk.clone()), follow, ..options() }).unwrap();
        let mut generations: Vec<_> =
            longer.iter().map(|p| handle.submit(Request::new(p.clone(), 3)).unwrap()).collect();
        release();
        for (tokens, generation) in longer.iter().zip(&mut generations) {
            assert_eq!(generation.map(|t| t.unwrap()).collect::<Vec<_>>(), expected(tokens, 3, None));
            assert_eq!(generation.cached(), Some(96), "follow: {follow}");
        }
        let stats = settled(&handle);
        match follow {
            // the 12 blocks and the snapshot at the twelfth, once
            true => {
                assert_eq!(disk.bytes_read(), 12 * block + snapshot, "{stats:?}");
                assert_eq!((stats.restored_blocks, stats.followed), (12, 3), "{stats:?}");
            }
            // every request reads them for itself
            false => assert!(disk.bytes_read() > 12 * block + snapshot, "{} {stats:?}", disk.bytes_read()),
        }
    }
}

#[test]
fn a_prefix_read_from_the_disk_is_resumed_by_a_request_that_waited_for_a_place() {
    let dir = Scratch::new("places");
    // two prompts of 12 full blocks of 8, each with its one snapshot at the end of the twelfth
    let (first, second) = (prompt(100, 3), prompt(100, 5));
    let options = || BatcherOptions { snapshot_every: None, max_blocks: 64, ..small() };
    {
        let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
        let (worker, handle) = start_running(BatcherOptions { disk: Some(disk), ..options() });
        assert_eq!(ask(&handle, &first, 3), 0);
        assert_eq!(ask(&handle, &second, 3), 0);
        drop(handle);
        drop(worker);
    }
    // another batcher with one place, which keeps 4 blocks for later requests: what is read back
    // for a request and not held by it is gone after the next step of another
    let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
    let limits = BatcherOptions { max_sequences: 1, cache_limit: Some(4 * BLOCK_BYTES), ..options() };
    let (_worker, handle) = start_running(BatcherOptions { disk: Some(disk.clone()), ..limits });
    // one request runs; two that go on from the prompts in the files wait for its place together
    let busy = prompt(30, 9);
    let longer = [[&first[..], &prompt(10, 4)[..]].concat(), [&second[..], &prompt(10, 6)[..]].concat()];
    let mut running = handle.submit(Request::new(busy.clone(), 40)).unwrap();
    let mut waiting: Vec<_> =
        longer.iter().map(|tokens| handle.submit(Request::new(tokens.clone(), 6)).unwrap()).collect();
    assert_eq!(running.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&busy, 40, None));
    assert_eq!(running.cached(), Some(0));
    for (generation, tokens) in waiting.iter_mut().zip(&longer) {
        assert_eq!(generation.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), expected(tokens, 6, None));
        // each resumed after its 12 blocks: the second was not read back while the first ran
        assert_eq!(generation.cached(), Some(96));
    }
    let stats = settled(&handle);
    assert_eq!(stats.restored_blocks, 24, "{stats:?}");
}

#[test]
fn blocks_given_back_for_the_cache_limit_come_back_from_the_disk() {
    let dir = Scratch::new("trim");
    let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
    // 4 blocks kept in memory; every prompt is 5 blocks with what it generates
    let options = BatcherOptions { cache_limit: Some(4 * BLOCK_BYTES), disk: Some(disk.clone()), ..small() };
    let (_worker, handle) = start(options);
    let first = prompt(40, 0);
    assert_eq!(ask(&handle, &first, 3), 0);
    for i in 1..5 {
        assert_eq!(ask(&handle, &prompt(40, i), 3), 0);
        assert!(settled(&handle).cached <= 4);
    }
    disk.flush();
    // the idle batcher is woken when the files are written, and lets go of what it lent
    let start = Instant::now();
    while handle.stats().spilling_bytes > 0 {
        assert!(start.elapsed() < Duration::from_secs(10), "still lent: {:?}", handle.stats());
        std::thread::sleep(Duration::from_millis(2));
    }
    let stats = settled(&handle);
    assert!(stats.spilled_blocks >= 16 && stats.unspilled == 0, "{stats:?}");
    // the first prompt left memory for the limit four prompts ago: its 4 full blocks are read back
    assert_eq!(ask(&handle, &first, 3), 32);
    let stats = settled(&handle);
    assert_eq!(stats.restored_blocks, 4, "{stats:?}");
    assert!(stats.cached <= 4, "{stats:?}");
}

/// Holds the disk tier's writes until it is opened: what leaves memory stays on its way to the
/// files for as long as a test wants.
#[derive(Default)]
struct Gate {
    open: Mutex<bool>,
    opened: Condvar,
}

impl Gate {
    fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.opened.notify_all();
    }

    fn close(&self) {
        *self.open.lock().unwrap() = false;
    }
}

/// Opens the gate when dropped.
struct Opens(Arc<Gate>);

impl Drop for Opens {
    fn drop(&mut self) {
        self.0.open();
    }
}

struct Gated(Arc<Gate>);

impl BlockCodec for Gated {
    fn seal(&self, bytes: Vec<u8>) -> Result<Vec<u8>> {
        let mut open = self.0.open.lock().unwrap();
        while !*open {
            open = self.0.opened.wait(open).unwrap();
        }
        Ok(bytes)
    }

    fn open(&self, bytes: Vec<u8>) -> Result<Vec<u8>> {
        Ok(bytes)
    }
}

/// Writes wait for the gate, as with [`Gated`]; the files read are counted, and apart those read
/// while it was shut.
struct GatedReads {
    gate: Arc<Gate>,
    reads: Mutex<(usize, usize)>,
    read: Condvar,
}

impl BlockCodec for GatedReads {
    fn seal(&self, bytes: Vec<u8>) -> Result<Vec<u8>> {
        Gated(self.gate.clone()).seal(bytes)
    }

    fn open(&self, bytes: Vec<u8>) -> Result<Vec<u8>> {
        let shut = !*self.gate.open.lock().unwrap();
        let mut reads = self.reads.lock().unwrap();
        reads.0 += 1;
        reads.1 += shut as usize;
        self.read.notify_all();
        Ok(bytes)
    }
}

#[test]
fn a_restore_is_read_before_the_blocks_that_make_room_for_it_are_written() {
    let dir = Scratch::new("read-first");
    let gate = Arc::new(Gate::default());
    gate.open();
    let codec = Arc::new(GatedReads { gate: gate.clone(), reads: Mutex::new((0, 0)), read: Condvar::new() });
    let disk = DiskTier::with_codec(&dir.0, 1 << 24, codec.clone()).unwrap();
    // pools of 16 blocks; the prompts of 100 tokens push what came before them to the disk
    let options = BatcherOptions { max_blocks: 16, disk: Some(disk.clone()), ..small() };
    let (_worker, handle) = start(options);
    let tokens = prompt(70, 5);
    assert_eq!(ask(&handle, &tokens, 5), 0);
    assert_eq!(ask(&handle, &prompt(100, 1), 20), 0);
    assert_eq!(ask(&handle, &prompt(100, 2), 20), 0);
    disk.flush();
    let before = settled(&handle).spilled_blocks;
    // from here on the writes wait: the blocks of the last prompt, which the restore takes once the
    // free ones are used up, go to the disk after its read, which is not kept behind them
    gate.close();
    let opener = {
        let codec = codec.clone();
        std::thread::spawn(move || {
            let reads = codec.reads.lock().unwrap();
            let (reads, _) = codec.read.wait_timeout_while(reads, Duration::from_secs(10), |r| r.0 == 0).unwrap();
            drop(reads);
            codec.gate.open();
        })
    };
    let longer = [&tokens[..], &prompt(20, 9)[..]].concat();
    assert_eq!(ask(&handle, &longer, 6), 64);
    opener.join().unwrap();
    let stats = settled(&handle);
    let (reads, shut) = *codec.reads.lock().unwrap();
    assert!(stats.spilled_blocks > before, "{stats:?}");
    assert!(reads >= 8 && shut > 0, "{reads} files read, {shut} of them while the writes waited");
}

#[test]
fn a_prefix_on_its_way_to_the_disk_is_read_back_once_written() {
    for state in [false, true] {
        let dir = Scratch::new(if state { "on-its-way-state" } else { "on-its-way" });
        let gate = Arc::new(Gate::default());
        let disk = DiskTier::with_codec(&dir.0, 1 << 24, Arc::new(Gated(gate.clone()))).unwrap();
        // 4 blocks kept in memory; every prompt is 5 blocks with what it generates
        let options = BatcherOptions { cache_limit: Some(4 * BLOCK_BYTES), disk: Some(disk.clone()), ..small() };
        let (_worker, handle) = if state { start_running(options) } else { start(options) };
        let first = prompt(40, 0);
        assert_eq!(ask(&handle, &first, 3), 0);
        // the next prompt pushes the first one's 5 full blocks out of memory, to the disk, where they
        // wait for the gate; with state, and the snapshot at the end of the fourth, the last block
        // before the prompt's last token
        assert_eq!(ask(&handle, &prompt(40, 1), 3), 0);
        let stats = settled(&handle);
        assert!(stats.spilling_bytes > 0 && stats.spilled_blocks >= 5 && disk.is_empty(), "{stats:?}");
        // the first prompt and more, while they are still on their way: read once they are written
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                gate.open();
            })
        };
        let longer = [&first[..], &prompt(10, 4)[..]].concat();
        let blocks = if state { 4 } else { 5 };
        assert_eq!(ask(&handle, &longer, 3), 8 * blocks, "with state: {state}");
        opener.join().unwrap();
        let stats = settled(&handle);
        assert_eq!(stats.restored_blocks, blocks as u64, "with state: {state}: {stats:?}");
    }
}

#[test]
fn nothing_waits_for_the_disk_when_the_spill_limit_is_reached() {
    let dir = Scratch::new("spill-limit");
    let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
    // no bytes may be on their way to the disk: what leaves memory is dropped as without a tier
    let options =
        BatcherOptions { cache_limit: Some(4 * BLOCK_BYTES), spill_limit: 0, disk: Some(disk.clone()), ..small() };
    let (_worker, handle) = start(options);
    for i in 0..5 {
        assert_eq!(ask(&handle, &prompt(40, i), 3), 0);
    }
    disk.flush();
    let stats = settled(&handle);
    assert!(stats.unspilled > 0 && stats.spilled_blocks == 0 && stats.spilling_bytes == 0, "{stats:?}");
    assert!(disk.is_empty());
    assert_eq!(ask(&handle, &prompt(40, 0), 3), 0);
}

#[test]
fn blocks_given_back_beyond_the_spill_limit_wait_in_memory_for_the_writes_on_their_way() {
    let dir = Scratch::new("spill-wait");
    let gate = Arc::new(Gate::default());
    let disk = DiskTier::with_codec(&dir.0, 1 << 24, Arc::new(Gated(gate.clone()))).unwrap();
    // nothing kept in memory for later requests, and room for 4 blocks on their way to the files
    let options =
        BatcherOptions { cache_limit: Some(0), spill_limit: 4 * BLOCK_BYTES, disk: Some(disk.clone()), ..small() };
    let (_worker, handle) = start(options);
    // dropped before the batcher, also when an assertion fails: its end waits for the writes
    let _opens = Opens(gate.clone());
    // a prompt of 12 full blocks: as it ends, the 4 at its head go to the files, where they wait
    // for the gate, the next 4 stay in memory rather than being dropped, and the last 4, beyond
    // what may wait besides what is on its way, are dropped
    let tokens = prompt(100, 1);
    assert_eq!(ask(&handle, &tokens, 3), 0);
    let stats = settled(&handle);
    assert_eq!((stats.spilled_blocks, stats.unspilled, stats.cached), (4, 4, 4), "{stats:?}");
    assert!(disk.is_empty());
    // as the writes are done the batcher, idle, is woken and sends the rest
    gate.open();
    let start = Instant::now();
    while handle.stats().cached > 0 || handle.stats().spilling_bytes > 0 {
        assert!(start.elapsed() < Duration::from_secs(10), "still in memory: {:?}", handle.stats());
        std::thread::sleep(Duration::from_millis(2));
    }
    disk.flush();
    let stats = settled(&handle);
    assert_eq!((stats.spilled_blocks, stats.unspilled), (8, 4), "{stats:?}");
    assert_eq!(disk.len(), 8);
    // the prompt's head comes back from the files
    assert_eq!(ask(&handle, &[&tokens[..], &prompt(5, 2)[..]].concat(), 3), 64);
    assert_eq!(settled(&handle).restored_blocks, 8);
}

#[test]
fn blocks_waiting_in_memory_for_the_disk_tier_are_taken_when_no_block_is_free() {
    let dir = Scratch::new("spill-wait-taken");
    let gate = Arc::new(Gate::default());
    let disk = DiskTier::with_codec(&dir.0, 1 << 24, Arc::new(Gated(gate.clone()))).unwrap();
    // pools of 16 blocks that cannot grow, nothing kept for later requests, and room for 4 blocks
    // on their way to the files
    let options = BatcherOptions {
        max_blocks: 16,
        cache_limit: Some(0),
        spill_limit: 4 * BLOCK_BYTES,
        disk: Some(disk.clone()),
        ..small()
    };
    let (_worker, handle) = start(options);
    let _opens = Opens(gate.clone());
    // 4 blocks of the first prompt on their way to the files, 4 waiting in memory for them
    let tokens = prompt(100, 1);
    assert_eq!(ask(&handle, &tokens, 3), 0);
    assert_eq!(settled(&handle).cached, 4);
    // a prompt of 14 blocks finds 12 free and takes 2 of those waiting, as it would take cached
    // blocks without the tier, rather than waiting for them: dropped, and the pools as they were
    let before = settled(&handle).unspilled;
    assert_eq!(ask(&handle, &prompt(105, 2), 3), 0);
    let stats = settled(&handle);
    assert_eq!(stats.blocks, 16, "{stats:?}");
    assert!(stats.unspilled >= before + 2, "{stats:?}");
    gate.open();
    let start = Instant::now();
    while handle.stats().cached > 0 || handle.stats().spilling_bytes > 0 {
        assert!(start.elapsed() < Duration::from_secs(10), "still in memory: {:?}", handle.stats());
        std::thread::sleep(Duration::from_millis(2));
    }
    // the first prompt's head, written first, comes back from the files
    disk.flush();
    assert!(ask(&handle, &[&tokens[..], &prompt(5, 3)[..]].concat(), 3) >= 32);
}

#[test]
fn under_a_write_budget_what_the_tier_would_not_write_is_dropped() {
    let dir = Scratch::new("write-budget");
    let disk = DiskTier::open(&dir.0, 1 << 24).unwrap();
    let options = || BatcherOptions { cache_limit: Some(4 * BLOCK_BYTES), disk: Some(disk.clone()), ..small() };
    let lent_back = |handle: &BatchHandle| {
        disk.flush();
        let start = Instant::now();
        while handle.stats().spilling_bytes > 0 {
            assert!(start.elapsed() < Duration::from_secs(10), "still lent: {:?}", handle.stats());
            std::thread::sleep(Duration::from_millis(2));
        }
        settled(handle)
    };
    // without a budget, what five prompts of 5 blocks leave is all written, and counted
    {
        let (_worker, handle) = start(options());
        for i in 0..5 {
            assert_eq!(ask(&handle, &prompt(40, i), 3), 0);
        }
        let stats = lent_back(&handle);
        assert!(stats.spilled_blocks >= 16 && stats.unspilled == 0, "{stats:?}");
    }
    let (files, written) = (disk.len() as u64, disk.bytes_written());
    assert!(files >= 16 && written == disk.bytes(), "{files} files, {written} bytes written, {} there", disk.bytes());
    assert_eq!(disk.over_budget(), (0, 0));
    // with room for six more blocks in a period that does not end here: other prompts leave
    // memory as before, six of their blocks are written and the rest dropped, counted by the
    // batcher, which gathers no more than the budget's bytes, however late the tier writes
    let block = written / files;
    let budget = 6 * block + block / 2;
    disk.set_write_budget(Some(WriteBudget { bytes: budget, period: Duration::from_secs(3600) }));
    let (_worker, handle) = start(options());
    for i in 10..15 {
        assert_eq!(ask(&handle, &prompt(40, i), 3), 0);
    }
    let stats = lent_back(&handle);
    assert_eq!(disk.bytes_written(), written + 6 * block, "{stats:?}");
    assert_eq!(disk.len() as u64, files + 6);
    assert!(stats.unspilled >= 10 && stats.spilled_blocks * BLOCK_BYTES as u64 <= budget, "{stats:?}");
    assert_eq!(disk.write_failures(), 0);
    // what was written before the budget is read back; what was dropped is read as a prompt
    assert_eq!(ask(&handle, &prompt(40, 0), 3), 32);
    let dropped = (10..15).filter(|&i| ask(&handle, &prompt(40, i), 3) == 0).count();
    assert!(dropped >= 1, "{dropped} of 5 prompts read anew");
}

#[test]
fn what_is_on_its_way_to_the_files_takes_from_the_write_budget() {
    let dir = Scratch::new("write-budget-on-the-way");
    let gate = Arc::new(Gate::default());
    let disk = DiskTier::with_codec(&dir.0, 1 << 24, Arc::new(Gated(gate.clone()))).unwrap();
    // room for six blocks and a half by their bytes in memory, the files a header more
    let budget = (6 * BLOCK_BYTES + BLOCK_BYTES / 2) as u64;
    disk.set_write_budget(Some(WriteBudget { bytes: budget, period: Duration::from_secs(3600) }));
    let options = BatcherOptions { cache_limit: Some(4 * BLOCK_BYTES), disk: Some(disk.clone()), ..small() };
    let (_worker, handle) = start(options);
    let _opens = Opens(gate.clone());
    // five prompts of 5 blocks leave memory while nothing is written: what the batcher sends
    // takes from the budget's room as it goes, not once it is written
    for i in 0..5 {
        assert_eq!(ask(&handle, &prompt(40, i), 3), 0);
    }
    let stats = settled(&handle);
    assert!(stats.spilled_blocks * BLOCK_BYTES as u64 <= budget && stats.unspilled >= 10, "{stats:?}");
    assert_eq!(disk.bytes_written(), 0);
    // once the tier writes, as many files as the budget holds are written, and the rest of what
    // was sent is counted as over it
    gate.open();
    disk.flush();
    let stats = settled(&handle);
    let (files, bytes) = (disk.len() as u64, disk.bytes());
    assert!(files > 0 && bytes <= budget && bytes + bytes / files > budget, "{files} files, {bytes} bytes");
    assert_eq!(files + disk.over_budget().0, stats.spilled_blocks + stats.spilled_snapshots, "{stats:?}");
}

/// A batcher with a hook that records at which step each request first sampled.
/// The steps at which requests first sampled, by request.
type Seen = Arc<Mutex<Vec<(u64, u64)>>>;

fn recorded(options: BatcherOptions) -> (Worker, BatchHandle, Seen) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let hook = FirstSample { steps: 0, seen: seen.clone() };
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Summing { peaked: true })).unwrap();
    let options = BatcherOptions { hook: Some(Box::new(hook)), ..options };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle, seen)
}

#[test]
fn a_short_prompt_goes_before_a_long_one_of_the_same_priority() {
    let options = BatcherOptions { step: ChunkSize::Fixed(16), max_blocks: 1024, ..small() };
    let (_worker, handle, seen) = recorded(options);
    // 250 steps: still being read when the short one comes, however late this thread sees the
    // third step
    let long_tokens = prompt(4000, 1);
    let long = handle.submit(Request::new(long_tokens.clone(), 3)).unwrap();
    // the long prompt under way
    while handle.stats().steps < 3 {
        std::thread::sleep(Duration::from_millis(1));
    }
    let short_tokens = prompt(20, 2);
    let short = handle.submit(Request::new(short_tokens.clone(), 3)).unwrap();
    let (long_id, short_id) = (long.id(), short.id());
    assert_eq!(short.map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&short_tokens, 3, None));
    assert_eq!(long.map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&long_tokens, 3, None));
    let seen = seen.lock().unwrap().clone();
    let step_of = |id: u64| seen.iter().find(|(r, _)| *r == id).unwrap().1;
    assert!(step_of(short_id) < step_of(long_id), "{seen:?}");
}

#[test]
fn a_long_prompt_is_not_starved_by_short_ones() {
    let options = BatcherOptions {
        step: ChunkSize::Fixed(16),
        max_blocks: 4096,
        prompt_share: PromptShare::ShortestFirst,
        ..small()
    };
    let (_worker, handle, seen) = recorded(options);
    let long_tokens = prompt(400, 1);
    let long = handle.submit(Request::new(long_tokens.clone(), 2)).unwrap();
    while handle.stats().steps < 1 {
        std::thread::sleep(Duration::from_millis(1));
    }
    // a stream of short prompts, each taking a whole step, for longer than the long one needs
    let shorts: Vec<(Vec<u32>, mlx_rt::serve::Generation)> = (0..300)
        .map(|i| {
            let tokens = prompt(16, 10 + i);
            let generation = handle.submit(Request::new(tokens.clone(), 1)).unwrap();
            (tokens, generation)
        })
        .collect();
    let long_id = long.id();
    assert_eq!(long.map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&long_tokens, 2, None));
    let mut last_short = 0;
    for (tokens, generation) in shorts {
        let id = generation.id();
        assert_eq!(generation.map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&tokens, 1, None));
        last_short = last_short.max(id);
    }
    let seen = seen.lock().unwrap().clone();
    let step_of = |id: u64| seen.iter().find(|(r, _)| *r == id).unwrap().1;
    // 400 tokens in chunks of 16: 25 chunks, one in every 9 steps at worst
    assert!(step_of(long_id) <= 25 * 9 + 2, "the long prompt sampled first at step {}", step_of(long_id));
    assert!(step_of(long_id) < step_of(last_short), "{} {}", step_of(long_id), step_of(last_short));
}

#[test]
fn cached_blocks_stay_under_the_cache_limit_and_keep_their_heads() {
    let options = BatcherOptions { cache_limit: Some(4 * BLOCK_BYTES), ..small() };
    let (_worker, handle) = start(options);
    for i in 0..5 {
        run_together(&handle, &[(prompt(40, i), 3)]);
        let stats = handle.stats();
        assert!(stats.cached <= 4, "{stats:?}");
    }
    // the last prompt's first four blocks are what is left: its end went first
    let tokens = prompt(40, 4);
    let mut again = handle.submit(Request::new(tokens.clone(), 3)).unwrap();
    assert_eq!(again.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&tokens, 3, None));
    assert_eq!(again.cached(), Some(32));
}

/// [`Summing`] with a layer of state as well, which counts the steps a sequence took part in:
/// snapshots of it are kept with the blocks of prompts.
struct Counting;

impl BatchModel for Counting {
    fn layers(&self) -> Vec<LayerCache> {
        let mut layers = Summing { peaked: true }.layers();
        layers.push(LayerCache::State { shapes: vec![vec![DIM]], dtype: Dtype::Float32 });
        layers
    }

    fn fingerprint(&self) -> [u8; 16] {
        [8; 16]
    }

    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let state = cache.state(1)?;
        let counted = state.into_iter().map(|s| s.add_scalar(1.0)).collect::<Result<Vec<_>>>()?;
        cache.set_state(1, counted)?;
        Summing { peaked: true }.forward(cx, batch, cache)
    }
}

#[test]
fn snapshots_go_with_the_blocks_that_are_taken() {
    // 16 blocks, a snapshot at every block: distinct prompts of 5 blocks take the cached blocks
    // of the ones before, and their snapshots must go with them
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Counting)).unwrap();
    let options = BatcherOptions { max_blocks: 16, snapshot_every: Some(1), ..small() };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    for i in 0..12 {
        run_together(&handle, &[(prompt(40, i), 2)]);
        let stats = handle.stats();
        assert_eq!(stats.blocks, 16, "{stats:?}");
        assert!(stats.snapshots <= stats.held + stats.cached, "{stats:?}");
    }
    // and a prefix is still found at a snapshot
    let tokens = prompt(40, 11);
    let mut again = handle.submit(Request::new(tokens.clone(), 2)).unwrap();
    assert_eq!(again.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&tokens, 2, None));
    assert!(again.cached().unwrap() >= 32, "{:?}", again.cached());
}

#[test]
fn a_request_names_where_its_state_is_kept() {
    // blocks of 8 and no snapshots but at the ends of prompts: two prompts with the same first 24
    // tokens share nothing a third can resume, unless the first asks for a snapshot there
    let shared = prompt(24, 1);
    let with = |tail: u32| [shared.clone(), prompt(20, tail)].concat();
    for (asked, found) in [(Vec::new(), 0), (vec![27], 24)] {
        let worker = Worker::spawn("batcher").unwrap();
        let model = worker.own(|| Ok(Counting)).unwrap();
        let options = BatcherOptions { snapshot_every: None, ..small() };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        let first = Request { snapshots: asked, ..Request::new(with(2), 2) };
        let mut first = handle.submit(first).unwrap();
        assert_eq!(first.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&with(2), 2, None));
        let tokens = with(3);
        let mut second = handle.submit(Request::new(tokens.clone(), 2)).unwrap();
        assert_eq!(second.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&tokens, 2, None));
        assert_eq!(second.cached(), Some(found));
    }
}

/// The batcher's counters once the step that sent the last token has ended.
fn settled(handle: &BatchHandle) -> mlx_rt::serve::BatchStats {
    let start = Instant::now();
    loop {
        let stats = handle.stats();
        if (stats.running == 0 && stats.steps > 0) || start.elapsed() > Duration::from_secs(10) {
            return stats;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_prompt_alone_is_read_in_steps_of_its_own_size() {
    // steps of 8 tokens, of 64 for a prompt with nothing beside it
    let options = BatcherOptions { step: ChunkSize::Fixed(8), alone: Some(ChunkSize::Fixed(64)), ..small() };
    let (_worker, handle) = start(options);
    let tokens = prompt(100, 1);
    let got: Vec<u32> = handle.submit(Request::new(tokens.clone(), 1)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 1, None));
    // 8 tokens (a first piece is a step's), then 64 and 28; in steps of 8 it would be 13
    let before = settled(&handle).steps;
    assert!(before <= 3, "{:?}", handle.stats());
    // beside a request that decodes, a prompt is read in steps of 8 again: 7 of its tokens a step
    let mut beside = handle.submit(Request::new(prompt(5, 2), 400)).unwrap();
    beside.next().unwrap().unwrap();
    let before = handle.stats().steps;
    let tokens = prompt(100, 3);
    let got: Vec<u32> = handle.submit(Request::new(tokens.clone(), 1)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 1, None));
    assert!(handle.stats().steps - before >= 13, "{:?}", handle.stats());
}

#[test]
fn snapshots_of_running_requests_count_against_the_limits() {
    // a snapshot of `Counting` is DIM float32s; a snapshot at every block, two kept at most,
    // whether the snapshot limit or the prefix cache's says so
    let snapshot = DIM as usize * 4;
    let limits = [
        BatcherOptions { snapshot_limit: Some(2 * snapshot), ..small() },
        BatcherOptions { cache_limit: Some(2 * snapshot), ..small() },
    ];
    for (case, limit) in limits.into_iter().enumerate() {
        let worker = Worker::spawn("batcher").unwrap();
        let model = worker.own(|| Ok(Counting)).unwrap();
        let handle = Batcher::spawn(&worker, model, BatcherOptions { snapshot_every: Some(1), ..limit }).unwrap();
        // 40 tokens: snapshots at the ends of its first four blocks
        let tokens = prompt(40, 5);
        let mut generation = handle.submit(Request::new(tokens.clone(), 12)).unwrap();
        let mut got = Vec::new();
        for token in generation.by_ref() {
            got.push(token.unwrap());
            if got.len() == 4 {
                // decoding: its blocks are held, and their snapshots bounded all the same
                let stats = handle.stats();
                assert!(stats.held > 0 && stats.snapshots <= 2, "case {case}: {stats:?}");
            }
        }
        assert_eq!(got, expected(&tokens, 12, None));
        if case == 1 {
            // the prefix cache's limit is below one block: what the request leaves is not kept
            continue;
        }
        // the most recent snapshots stay: the prefix is found up to the last of them
        let mut again = handle.submit(Request::new(tokens.clone(), 2)).unwrap();
        assert_eq!(again.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&tokens, 2, None));
        assert_eq!(again.cached(), Some(32), "case {case}");
    }
}

/// A model whose state is the sum of its sequence's tokens so far, and whose next token is that
/// sum modulo the vocabulary: a snapshot gives the right tokens only if it was kept at its own
/// position. With `inside`, it keeps the state inside a piece ([`BatchModel::keeps_state_inside`]).
/// Counts its passes over prompts.
struct Running {
    inside: bool,
    prompt_passes: Arc<std::sync::atomic::AtomicUsize>,
}

impl BatchModel for Running {
    fn layers(&self) -> Vec<LayerCache> {
        let mut layers = Summing { peaked: true }.layers();
        layers.push(LayerCache::State { shapes: vec![vec![1]], dtype: Dtype::Float32 });
        layers
    }

    fn fingerprint(&self) -> [u8; 16] {
        [10; 16]
    }

    fn keeps_state_inside(&self) -> bool {
        self.inside
    }

    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        if batch.has_prompt() {
            self.prompt_passes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        // the keys and values written as by the other models, their logits not used
        Summing { peaked: true }.forward(cx, batch, cache)?;
        let [state]: [Array; 1] = cache.state(1)?.try_into().unwrap();
        // the array, not the ids on the host: a step sent ahead reads a token not known there yet
        let ids = batch.tokens()?.astype(Dtype::Float32)?;
        let (mut sums, mut samples) = (Vec::new(), Vec::new());
        for (i, span) in batch.spans().iter().enumerate() {
            let row = state.range(0, i as i32..i as i32 + 1)?;
            let start = span.start as i32;
            let sum = |n: usize| -> Result<Array> {
                ids.range(0, start..start + n as i32)?.sum(None, false)?.reshape(&[1, 1])
            };
            for &after in &span.keep {
                cache.keep_state(1, i, after, vec![row.add(&sum(after)?)?])?;
            }
            sums.push(row.add(&sum(span.len)?)?);
            if span.sample {
                samples.push(i as i32);
            }
        }
        let sums = concatenate(&sums.iter().collect::<Vec<_>>(), 0)?;
        cache.set_state(1, vec![sums.clone()])?;
        let next = sums.take(&Array::from_i32(&samples, &[samples.len() as i32])?, 0)?.reshape(&[-1, 1])?;
        let next = next.sub(&next.div(&Array::scalar(VOCABULARY as f32)?)?.floor()?.mul_scalar(VOCABULARY as f32)?)?;
        let ids = Array::arange(0.0, VOCABULARY as f64, 1.0, Dtype::Float32)?.reshape(&[1, VOCABULARY])?;
        ids.eq(&next)?.astype(Dtype::Float32)?.mul_scalar(30.0)
    }
}

#[test]
fn with_exact_resume_a_prompt_is_read_in_the_same_pieces_from_any_of_its_points() {
    // blocks of 8, a model that keeps its state inside a piece, and no snapshots but those asked
    // for and at a prompt's last full block
    for exact in [false, true] {
        let worker = Worker::spawn("batcher").unwrap();
        let passes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = passes.clone();
        let model = worker.own(move || Ok(Running { inside: true, prompt_passes: counted })).unwrap();
        let options =
            BatcherOptions { step: ChunkSize::Fixed(64), snapshot_every: None, exact_resume: exact, ..small() };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        let read = || passes.swap(0, std::sync::atomic::Ordering::SeqCst);
        let ask = |tokens: &[u32], snapshots: Vec<u32>| {
            let request = Request { snapshots, ..Request::new(tokens.to_vec(), 3) };
            let mut generation = handle.submit(request).unwrap();
            let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
            assert_eq!(got, expected(tokens, 3, None), "exact: {exact}");
            generation.cached().unwrap()
        };
        // 40 tokens with a point at 16 and one at 32, the last full block: one pass, or one to
        // each point and one for the rest
        let first = prompt(40, 1);
        assert_eq!(ask(&first, vec![16]), 0);
        assert_eq!(read(), if exact { 3 } else { 1 }, "exact: {exact}");
        // 54 tokens that start with those: there are snapshots at 16 and 32. A request that names
        // 16 resumes at 32 all the same, or at 16, its own point, and reads on to 48 and to the end
        let longer = [&first[..], &prompt(14, 6)[..]].concat();
        assert_eq!(ask(&longer, vec![16]), if exact { 16 } else { 32 }, "exact: {exact}");
        assert_eq!(read(), if exact { 2 } else { 1 }, "exact: {exact}");
        // one that names 32 as well resumes there: with `exact_resume` it names 16 too, since
        // the blocks before 32 were read in a piece that ends at 16
        let other = [&first[..], &prompt(14, 7)[..]].concat();
        assert_eq!(ask(&other, vec![16, 32]), 32, "exact: {exact}");
        assert_eq!(read(), if exact { 2 } else { 1 }, "exact: {exact}");
        // and the same prompt again resumes at its last full block
        assert_eq!(ask(&other, vec![16, 32]), 48, "exact: {exact}");
        assert_eq!(read(), 1, "exact: {exact}");
        // the next turn: the prompt, the three tokens of its answer and more, naming where the
        // prompt before it ended. The answer's blocks and state are found again, or only what was
        // read as a prompt
        let answer = expected(&other, 3, None);
        let next = [&other[..], &answer[..], &prompt(10, 8)[..]].concat();
        assert_eq!(ask(&next, vec![16, 32, 48]), if exact { 48 } else { 56 }, "exact: {exact}");
        drop(handle);
        drop(worker);
    }
}

/// A model whose answer tells the pieces its prompt was read in: beside its token, every
/// position keeps how many positions of its sequence the pass that read it had, and the next
/// token is the sum of both over the sequence, plus the sum of the tokens as the state has it,
/// modulo the vocabulary. So a request gives the tokens it gives when read from its start only
/// if every block it finds was read in the pieces it would have read it in, and the state it
/// resumes from is the one after those blocks. Counts its passes over prompts.
struct Pieces {
    prompt_passes: Arc<std::sync::atomic::AtomicUsize>,
}

impl BatchModel for Pieces {
    fn layers(&self) -> Vec<LayerCache> {
        let mut layers = Summing { peaked: true }.layers();
        layers.push(LayerCache::State { shapes: vec![vec![1]], dtype: Dtype::Float32 });
        layers
    }

    fn fingerprint(&self) -> [u8; 16] {
        [11; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        if batch.has_prompt() {
            self.prompt_passes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        let count = batch.len() as i32;
        let ids = batch.tokens()?.astype(Dtype::Float32)?;
        // the token in the first feature, the length of the position's piece in the second
        let rows: Vec<f32> =
            batch.spans().iter().flat_map(|span| std::iter::repeat_n(span.len as f32, span.len)).collect();
        let unit = |at: i32| -> Result<Array> {
            let mask: Vec<f32> = (0..DIM).map(|i| if i == at { 1.0 } else { 0.0 }).collect();
            Array::from_f32(&mask, &[1, 1, DIM])
        };
        let values = ids.reshape(&[count, 1, 1])?.mul(&unit(0)?)?;
        let values = values.add(&Array::from_f32(&rows, &[count, 1, 1])?.mul(&unit(1)?)?)?;
        let queries = Array::zeros(&[count, 1, DIM], Dtype::Float32)?;
        let mean = cache.attend(0, &queries, &values, &values, &Attend::new(1.0))?;
        let positions = batch.positions()?.astype(Dtype::Float32)?.add_scalar(1.0)?;
        let both = mean.reshape(&[count, DIM])?.range(1, 0..2)?.sum(Some(1), false)?;
        let read = both.mul(&positions)?.round(0)?.take(batch.sample_rows()?, 0)?;
        // the state: the sum of the sequence's tokens so far
        let [state]: [Array; 1] = cache.state(1)?.try_into().unwrap();
        let (mut sums, mut samples) = (Vec::new(), Vec::new());
        for (i, span) in batch.spans().iter().enumerate() {
            let row = state.range(0, i as i32..i as i32 + 1)?;
            let start = span.start as i32;
            sums.push(row.add(&ids.range(0, start..start + span.len as i32)?.sum(None, false)?.reshape(&[1, 1])?)?);
            if span.sample {
                samples.push(i as i32);
            }
        }
        let sums = concatenate(&sums.iter().collect::<Vec<_>>(), 0)?;
        cache.set_state(1, vec![sums.clone()])?;
        let kept = sums.take(&Array::from_i32(&samples, &[samples.len() as i32])?, 0)?.reshape(&[-1])?;
        let next = read.add(&kept)?.reshape(&[-1, 1])?;
        let next = next.sub(&next.div(&Array::scalar(VOCABULARY as f32)?)?.floor()?.mul_scalar(VOCABULARY as f32)?)?;
        let ids = Array::arange(0.0, VOCABULARY as f64, 1.0, Dtype::Float32)?.reshape(&[1, VOCABULARY])?;
        ids.eq(&next)?.astype(Dtype::Float32)?.mul_scalar(30.0)
    }
}

/// A batcher on [`Pieces`], with the count of its passes over prompts.
fn start_pieces(options: BatcherOptions) -> (Worker, BatchHandle, Arc<std::sync::atomic::AtomicUsize>) {
    let worker = Worker::spawn("batcher").unwrap();
    let passes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = passes.clone();
    let model = worker.own(move || Ok(Pieces { prompt_passes: counted })).unwrap();
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle, passes)
}

/// The tokens a request gets and how many of its prompt's tokens were found in the cache.
fn answer(handle: &BatchHandle, tokens: &[u32], snapshots: &[u32]) -> (Vec<u32>, usize) {
    let request = Request { snapshots: snapshots.to_vec(), ..Request::new(tokens.to_vec(), 3) };
    let mut generation = handle.submit(request).unwrap();
    let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
    (got, generation.cached().unwrap())
}

#[test]
fn with_exact_resume_blocks_read_in_other_pieces_are_not_found() {
    // blocks of 8, steps of 64, snapshots where a request asks and at a prompt's last full block
    let options = || BatcherOptions {
        step: ChunkSize::Fixed(64),
        blocks: 64,
        snapshot_every: None,
        exact_resume: true,
        ..small()
    };
    let first = prompt(40, 1);
    let longer = [&first[..], &prompt(32, 6)[..]].concat();
    let other = [&longer[..56], &prompt(20, 9)[..]].concat();
    // read from its start by a batcher that has seen nothing: pieces of 48, of 24 to the last
    // full block, and the rest
    let (worker, handle, _) = start_pieces(options());
    let (alone, cached) = answer(&handle, &other, &[48]);
    assert_eq!(cached, 0);
    drop(handle);
    drop(worker);

    let (worker, handle, _) = start_pieces(options());
    // 40 tokens: a piece of 32, to the last full block, whose four blocks stay in the cache
    assert_eq!(answer(&handle, &first, &[]).1, 0);
    // 72 tokens that start with those and name 48: 32 is not a point of this prompt, so it is
    // read from its start in a piece of 48, which computes the first four blocks again, in
    // another piece than the cached ones were read in, and leaves a snapshot at 48
    assert_eq!(answer(&handle, &longer, &[48]).1, 0);
    // a prompt that shares 56 tokens with it and names 48 resumes there, after the blocks of
    // the piece of 48 and not after those of the piece of 32, and gives what it gives alone
    let (resumed, cached) = answer(&handle, &other, &[48]);
    assert_eq!(cached, 48);
    assert_eq!(resumed, alone);
    // the first prompt again still finds its own blocks
    assert_eq!(answer(&handle, &first, &[]).1, 32);
    drop(handle);
    drop(worker);
}

#[test]
fn points_closer_than_the_spacing_are_passed_over_by_every_request_alike() {
    // blocks of 8, steps of 64, regular snapshots every 64 positions; points less than 3 blocks
    // after the end of the piece before them are passed over
    let options = |spacing: i32| BatcherOptions {
        step: ChunkSize::Fixed(64),
        blocks: 64,
        snapshot_every: Some(8),
        exact_resume: true,
        point_spacing: spacing,
        ..small()
    };
    let first = prompt(110, 2);
    let next = [&first[..], &prompt(30, 5)[..]].concat();
    for spacing in [0, 3] {
        // the answers of a batcher that has seen nothing
        let alone: Vec<Vec<u32>> = [(&first, vec![40u32, 48, 104]), (&next, vec![40, 48, 104, 109, 110])]
            .into_iter()
            .map(|(tokens, points)| {
                let (worker, handle, _) = start_pieces(options(spacing));
                let (got, cached) = answer(&handle, tokens, &points);
                assert_eq!(cached, 0);
                drop(handle);
                drop(worker);
                got
            })
            .collect();
        let (worker, handle, passes) = start_pieces(options(spacing));
        let read = || passes.swap(0, std::sync::atomic::Ordering::SeqCst);
        // 110 tokens with points at 40, 48 and 104, the regular one at 64 and the last full
        // block at 104: pieces to each of them and the rest, or 48 passed over (8 after 40)
        let (got, _) = answer(&handle, &first, &[40, 48, 104]);
        assert_eq!(got, alone[0], "spacing {spacing}");
        assert_eq!(read(), if spacing == 0 { 5 } else { 4 }, "spacing {spacing}");
        // the same again resumes at its last full block
        let (got, cached) = answer(&handle, &first, &[40, 48, 104]);
        assert_eq!((got, cached), (alone[0].clone(), 104), "spacing {spacing}");
        assert_eq!(read(), 1, "spacing {spacing}");
        // the next turn names where the first ended, and resumes at 104: the piece that ends
        // there is the first request's. It reads on to the regular point at 128, to its own
        // last full block at 136, which is passed over 8 after 128, and to its end
        let (got, cached) = answer(&handle, &next, &[40, 48, 104, 109, 110]);
        assert_eq!((got, cached), (alone[1].clone(), 104), "spacing {spacing}");
        assert_eq!(read(), if spacing == 0 { 3 } else { 2 }, "spacing {spacing}");
        // a request that shares 60 tokens and names the same points resumes at 48, or at 40
        // where 48 is passed over
        let other = [&first[..60], &prompt(12, 8)[..]].concat();
        let (_, cached) = answer(&handle, &other, &[40, 48]);
        assert_eq!(cached, if spacing == 0 { 48 } else { 40 }, "spacing {spacing}");
        drop(handle);
        drop(worker);
    }
}

#[test]
fn snapshots_kept_inside_a_piece_resume_their_prefixes() {
    for inside in [false, true] {
        let worker = Worker::spawn("batcher").unwrap();
        let passes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = passes.clone();
        let model = worker.own(move || Ok(Running { inside, prompt_passes: counted })).unwrap();
        // pieces of up to 64 tokens, snapshots every two blocks of 8 and at a prompt's last full block
        let options = BatcherOptions { step: ChunkSize::Fixed(64), snapshot_every: Some(2), ..small() };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        let first = prompt(40, 1);
        let got: Vec<u32> = handle.submit(Request::new(first.clone(), 3)).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(&first, 3, None), "inside: {inside}");
        // snapshots at 16 and 32: in the one pass of the prompt, or at the ends of passes of 16, 16 and 8
        let read = passes.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(read, if inside { 1 } else { 3 }, "inside: {inside}");
        // a prompt that shares the first 20 tokens resumes at 16, one that adds to the first at 32
        let shared = [&first[..20], &prompt(9, 5)[..]].concat();
        let longer = [&first[..], &prompt(5, 6)[..]].concat();
        for (tokens, cached) in [(shared, 16), (longer, 32)] {
            let mut generation = handle.submit(Request::new(tokens.clone(), 3)).unwrap();
            let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
            assert_eq!(got, expected(&tokens, 3, None), "inside: {inside}, resumed at {cached}");
            assert_eq!(generation.cached(), Some(cached), "inside: {inside}");
        }
        drop(handle);
        drop(worker);
    }
}

#[test]
fn a_lone_step_keeps_no_more_snapshots_than_the_limit_holds() {
    let worker = Worker::spawn("batcher").unwrap();
    let passes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let model = worker.own(move || Ok(Running { inside: true, prompt_passes: passes })).unwrap();
    // a snapshot of `Running` is one float32; a snapshot at every block of 8, two kept at most;
    // steps of 8 tokens, of 64 for a prompt with nothing beside it
    let options = BatcherOptions {
        step: ChunkSize::Fixed(8),
        alone: Some(ChunkSize::Fixed(64)),
        snapshot_every: Some(1),
        snapshot_limit: Some(2 * 4),
        ..small()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    // 8 tokens, then a lone step of 64 with seven snapshots inside it and one at its end, then 28
    let tokens = prompt(100, 4);
    let got: Vec<u32> = handle.submit(Request::new(tokens.clone(), 1)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(&tokens, 1, None));
    let stats = settled(&handle);
    assert!(stats.steps <= 3 && stats.snapshots <= 2, "{stats:?}");
    // the most recent snapshots stay: the prefix is found up to the last of them
    let mut again = handle.submit(Request::new(tokens.clone(), 2)).unwrap();
    assert_eq!(again.by_ref().map(|t| t.unwrap()).collect::<Vec<_>>(), expected(&tokens, 2, None));
    assert_eq!(again.cached(), Some(96));
}

#[test]
fn the_next_turn_resumes_after_the_answer_it_continues() {
    // with steps sent ahead of their tokens, and without (a hook needs every token first)
    for ahead in [true, false] {
        let worker = Worker::spawn("batcher").unwrap();
        let passes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let model = worker.own(move || Ok(Running { inside: true, prompt_passes: passes })).unwrap();
        let hook: Option<Box<dyn LogitsHook>> = match ahead {
            true => None,
            false => Some(Box::new(FirstSample { steps: 0, seen: Arc::new(Mutex::new(Vec::new())) })),
        };
        let options = BatcherOptions { step: ChunkSize::Fixed(64), hook, ..small() };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        // a prompt of 20 tokens and 13 out: decoding reads positions 20 to 31, through the ends
        // of the blocks at 24 and 32
        let first = prompt(20, 3);
        let answer: Vec<u32> = handle.submit(Request::new(first.clone(), 13)).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(answer, expected(&first, 13, None), "ahead: {ahead}");
        // the next turn, the prompt and the answer and more, resumes at the end of the answer's
        // last full block (at the prompt's own snapshot, 16, without it)
        let next = [&first[..], &answer[..], &prompt(6, 7)[..]].concat();
        let mut generation = handle.submit(Request::new(next.clone(), 3)).unwrap();
        let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(&next, 3, None), "ahead: {ahead}");
        assert_eq!(generation.cached(), Some(32), "ahead: {ahead}");
        drop(handle);
        drop(worker);
    }
}

#[test]
fn an_answer_that_stops_before_a_block_end_keeps_its_snapshot_before() {
    // with steps sent ahead of their tokens, and without (a hook needs every token first)
    for ahead in [true, false] {
        let worker = Worker::spawn("batcher").unwrap();
        let passes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let model = worker.own(move || Ok(Running { inside: true, prompt_passes: passes })).unwrap();
        let hook: Option<Box<dyn LogitsHook>> = match ahead {
            true => None,
            false => Some(Box::new(FirstSample { steps: 0, seen: Arc::new(Mutex::new(Vec::new())) })),
        };
        let options = BatcherOptions { step: ChunkSize::Fixed(64), hook, ..small() };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        // a prompt of 20 tokens and an answer that stops at its twelfth token, at position 31: the
        // step that would read it ends the block at 32, and one sent ahead is built before the
        // stop is known
        let first = prompt(20, 3);
        let all = expected(&first, 13, None);
        let stop = all[10..12].to_vec();
        assert!(!all[..11].windows(2).any(|w| w == stop.as_slice()));
        let mut request = Request::new(first.clone(), 13);
        request.stop = vec![stop];
        let answer: Vec<u32> = handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(answer, all[..12], "ahead: {ahead}");
        // the next turn resumes after the answer's snapshot at 24
        let next = [&first[..], &answer[..], &prompt(6, 7)[..]].concat();
        let mut generation = handle.submit(Request::new(next.clone(), 3)).unwrap();
        let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
        assert_eq!(got, expected(&next, 3, None), "ahead: {ahead}");
        assert_eq!(generation.cached(), Some(24), "ahead: {ahead}");
        drop(handle);
        drop(worker);
    }
}

/// Records the requests the batcher told it are gone, and wants none of them.
struct Gone(Arc<Mutex<Vec<u64>>>);

impl LogitsHook for Gone {
    fn logits(&mut self, _rows: &[HookRow], logits: Array) -> Result<Array> {
        Ok(logits)
    }

    fn wants(&self, _request: u64) -> bool {
        false
    }

    fn ended(&mut self, request: u64) {
        self.0.lock().unwrap().push(request);
    }
}

#[test]
fn the_hook_is_told_once_of_every_request_that_is_gone() {
    let gone = Arc::new(Mutex::new(Vec::new()));
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Summing { peaked: true })).unwrap();
    let options = BatcherOptions { step: ChunkSize::Fixed(16), hook: Some(Box::new(Gone(gone.clone()))), ..small() };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    // answers read to their end, several at once: told before the end reaches the reader
    let mut generations: Vec<_> =
        (0..5).map(|i| handle.submit(Request::new(prompt(10 + i, i as u32), 6)).unwrap()).collect();
    let mut ids = Vec::new();
    for generation in &mut generations {
        assert_eq!(generation.by_ref().map(|t| t.unwrap()).collect::<Vec<u32>>().len(), 6);
        assert!(gone.lock().unwrap().contains(&generation.id()));
        ids.push(generation.id());
    }
    // answers given up, before a token and after one: told at the batcher's next step, which
    // the request read after them waits for
    for read_one in [false, true] {
        let mut given_up = handle.submit(Request::new(prompt(40, 9), 40)).unwrap();
        if read_one {
            given_up.next().unwrap().unwrap();
        }
        ids.push(given_up.id());
        drop(given_up);
        let mut read = handle.submit(Request::new(prompt(12, 4), 3)).unwrap();
        assert_eq!(read.by_ref().map(|t| t.unwrap()).collect::<Vec<u32>>().len(), 3);
        ids.push(read.id());
        let mut told = gone.lock().unwrap().clone();
        told.sort_unstable();
        ids.sort_unstable();
        assert_eq!(told, ids, "given up after a token: {read_one}");
    }
}

/// A model whose step panics.
struct Panics;

impl BatchModel for Panics {
    fn layers(&self) -> Vec<LayerCache> {
        vec![LayerCache::Attention { kv_heads: 1, head_dim: DIM, dtype: Dtype::Float32, window: None }]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [8; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, _batch: &Batch, _cache: &mut CacheView<'_>) -> Result<Array> {
        panic!("no forward here")
    }
}

/// A batcher whose task ended tells its requests what it ended with: those it had, and those that
/// come after, none of which waits for a token that never comes.
#[test]
fn a_batcher_that_stopped_says_why() {
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Panics)).unwrap();
    let handle = Batcher::spawn(&worker, model, small()).unwrap();
    let said = |error: mlx_rt::Error| {
        let text = error.to_string();
        assert!(text.contains("the batcher stopped") && text.contains("no forward here"), "{text}");
    };
    let mut first = handle.submit(Request::new(prompt(5, 1), 4)).unwrap();
    said(first.next().unwrap().unwrap_err());
    assert!(first.next().is_none());
    for seed in 2..6 {
        // refused at once, or taken just before the batcher was gone and ended like the first
        match handle.submit(Request::new(prompt(5, seed), 4)) {
            Err(error) => said(error),
            Ok(mut late) => said(late.next().unwrap().unwrap_err()),
        }
    }
    said(handle.submit(Request::new(prompt(5, 9), 4)).err().unwrap());
}

/// [`Running`] with a state as wide as four blocks of `small()`, every element the sum of the
/// sequence's tokens so far: its snapshots weigh in the prefix cache's limit, and one kept at
/// another position than its own gives other tokens.
struct Tally;

/// A snapshot of [`Tally`]
const TALLY_BYTES: usize = 4 * BLOCK_BYTES;

impl BatchModel for Tally {
    fn layers(&self) -> Vec<LayerCache> {
        let mut layers = Summing { peaked: true }.layers();
        layers.push(LayerCache::State { shapes: vec![vec![TALLY_BYTES as i32 / 4]], dtype: Dtype::Float32 });
        layers
    }

    fn fingerprint(&self) -> [u8; 16] {
        [12; 16]
    }

    fn keeps_state_inside(&self) -> bool {
        true
    }

    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        Summing { peaked: true }.forward(cx, batch, cache)?;
        let [state]: [Array; 1] = cache.state(1)?.try_into().unwrap();
        let ids = batch.tokens()?.astype(Dtype::Float32)?;
        let (mut sums, mut samples) = (Vec::new(), Vec::new());
        for (i, span) in batch.spans().iter().enumerate() {
            let row = state.range(0, i as i32..i as i32 + 1)?;
            let start = span.start as i32;
            let sum = |n: usize| -> Result<Array> {
                ids.range(0, start..start + n as i32)?.sum(None, false)?.reshape(&[1, 1])
            };
            for &after in &span.keep {
                cache.keep_state(1, i, after, vec![row.add(&sum(after)?)?])?;
            }
            sums.push(row.add(&sum(span.len)?)?);
            if span.sample {
                samples.push(i as i32);
            }
        }
        let sums = concatenate(&sums.iter().collect::<Vec<_>>(), 0)?;
        cache.set_state(1, vec![sums.clone()])?;
        let next = sums.range(1, 0..1)?.take(&Array::from_i32(&samples, &[samples.len() as i32])?, 0)?;
        let next = next.sub(&next.div(&Array::scalar(VOCABULARY as f32)?)?.floor()?.mul_scalar(VOCABULARY as f32)?)?;
        let ids = Array::arange(0.0, VOCABULARY as f64, 1.0, Dtype::Float32)?.reshape(&[1, VOCABULARY])?;
        ids.eq(&next)?.astype(Dtype::Float32)?.mul_scalar(30.0)
    }
}

/// A batcher on [`Tally`] with pieces of up to 64 tokens and no snapshots but those asked for and
/// at a prompt's last full block.
fn tally(options: BatcherOptions) -> (Worker, BatchHandle) {
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Tally)).unwrap();
    let options = BatcherOptions { step: ChunkSize::Fixed(64), ..options };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle)
}

/// One token after `tokens`, with snapshots asked for at `snapshots`, one request at a time: the
/// prompt tokens found in the cache. Comes back once the counters are those of the request's last
/// step, which are published after its end is handed out.
fn resumed_at(handle: &BatchHandle, tokens: &[u32], snapshots: Vec<u32>) -> usize {
    let before = handle.stats().steps;
    let request = Request { snapshots, ..Request::new(tokens.to_vec(), 1) };
    let mut generation = handle.submit(request).unwrap();
    let got: Vec<u32> = generation.by_ref().map(|t| t.unwrap()).collect();
    assert_eq!(got, expected(tokens, 1, None), "{} tokens", tokens.len());
    let start = Instant::now();
    loop {
        let stats = handle.stats();
        if stats.steps > before && stats.running == 0 {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(10), "still running: {stats:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
    generation.cached().unwrap()
}

/// What is kept for later requests, in bytes: the cached blocks and the snapshots, as the
/// batcher's own count says too (no disk tier here, so none held back for it).
fn kept(handle: &BatchHandle) -> usize {
    let stats = handle.stats();
    let kept = stats.cached * BLOCK_BYTES + stats.snapshot_bytes;
    assert_eq!(stats.kept_bytes, kept, "{stats:?}");
    kept
}

#[test]
fn a_conversation_under_a_full_prefix_cache_keeps_resuming_at_its_newest_turn() {
    // a prefix cache of 8 snapshots' bytes, and a tool loop of 10 requests, each the one before
    // and 16 tokens more (2 blocks), with a snapshot at the end of every turn's prompt: by the
    // sixth the cache is full. The snapshots of the earlier turns go, not the newest turn's end
    for exact in [true, false] {
        let limit = 8 * TALLY_BYTES;
        let options = BatcherOptions { cache_limit: Some(limit), snapshot_every: None, exact_resume: exact, ..small() };
        let (worker, handle) = tally(options);
        let all = prompt(16 * 10 + 1, 3);
        for turn in 1..=10usize {
            let tokens = &all[..16 * turn + 1];
            // the ends of the turns before, where this request may resume
            let points = (1..turn as u32).map(|before| 16 * before).collect();
            let cached = resumed_at(&handle, tokens, points);
            assert_eq!(cached, 16 * (turn - 1), "exact: {exact}, turn {turn}");
            assert!(kept(&handle) <= limit, "exact: {exact}, turn {turn}: {:?}", handle.stats());
        }
        // 20 blocks and the 3 snapshots that fit beside them, those of the last turns
        let stats = handle.stats();
        assert_eq!((stats.cached, stats.snapshots), (20, 3), "exact: {exact}: {stats:?}");
        drop(handle);
        drop(worker);
    }
}

#[test]
fn under_a_full_prefix_cache_the_snapshots_on_the_way_go_before_the_ends_of_other_prompts() {
    // prompts of 49 tokens with a snapshot every 2 blocks: 6 blocks, two snapshots on the way (16
    // and 32) and one at the end (48), 18 blocks' bytes each, 10 with the one at the end alone.
    // The limit holds the three prompts with the snapshots at their ends, not with the others
    let limit = 31 * BLOCK_BYTES;
    for exact in [true, false] {
        // and the pools have a free block for every block read: nothing is taken for one
        let options = BatcherOptions {
            cache_limit: Some(limit),
            snapshot_every: Some(2),
            exact_resume: exact,
            blocks: 64,
            ..small()
        };
        let (worker, handle) = tally(options);
        let prompts: Vec<Vec<u32>> = (1..=3).map(|seed| prompt(49, seed)).collect();
        assert_eq!(resumed_at(&handle, &prompts[0], Vec::new()), 0);
        // while there is room the ones on the way are kept
        assert_eq!(handle.stats().snapshots, 3, "exact: {exact}");
        for (at, tokens) in prompts.iter().enumerate().skip(1) {
            assert_eq!(resumed_at(&handle, tokens, Vec::new()), 0, "exact: {exact}, prompt {at}");
            assert!(kept(&handle) <= limit, "exact: {exact}, prompt {at}: {:?}", handle.stats());
        }
        // every prompt still resumes at its end, the least recently used one too
        for (at, tokens) in prompts.iter().enumerate() {
            let longer = [&tokens[..], &prompt(4, 20 + at as u32)[..]].concat();
            assert_eq!(resumed_at(&handle, &longer, Vec::new()), 48, "exact: {exact}, prompt {at}");
            assert!(kept(&handle) <= limit, "exact: {exact}, prompt {at}: {:?}", handle.stats());
        }
        drop(handle);
        drop(worker);
    }
}

#[test]
fn a_snapshot_other_prompts_branch_off_at_is_not_given_up_for_a_later_one() {
    // a head of 16 tokens that every prompt starts with, a snapshot at its end; a conversation
    // that grows by 16 tokens a turn, and between its turns other prompts of 33 tokens that
    // share the head alone. The head's snapshot is where they part from the conversation: it
    // stays, the conversation still resumes at its newest turn, and what goes is the ends of the
    // other prompts and the conversation's earlier turns
    for exact in [true, false] {
        let limit = 8 * TALLY_BYTES;
        let options = BatcherOptions { cache_limit: Some(limit), snapshot_every: None, exact_resume: exact, ..small() };
        let (worker, handle) = tally(options);
        let head = prompt(16, 1);
        let turns = [&head[..], &prompt(16 * 6 + 1, 2)[..]].concat();
        assert_eq!(resumed_at(&handle, &turns[..33], vec![16]), 0, "exact: {exact}");
        for turn in 2..=6usize {
            let other = [&head[..], &prompt(17, 10 + turn as u32)[..]].concat();
            assert_eq!(resumed_at(&handle, &other, vec![16]), 16, "exact: {exact}, beside turn {turn}");
            assert!(kept(&handle) <= limit, "exact: {exact}, beside turn {turn}: {:?}", handle.stats());
            let points = (1..=turn as u32).map(|before| 16 * before).collect();
            let cached = resumed_at(&handle, &turns[..16 + 16 * turn + 1], points);
            assert_eq!(cached, 16 * turn, "exact: {exact}, turn {turn}");
            assert!(kept(&handle) <= limit, "exact: {exact}, turn {turn}: {:?}", handle.stats());
        }
        // and one more prompt on the head still resumes there
        let other = [&head[..], &prompt(17, 30)[..]].concat();
        assert_eq!(resumed_at(&handle, &other, vec![16]), 16, "exact: {exact}");
        drop(handle);
        drop(worker);
    }
}

#[test]
fn a_prompt_larger_than_the_prefix_cache_is_shortened_to_the_last_snapshot_that_fits() {
    // 12 blocks with a snapshot every 4, each as large as 4 blocks: 24 blocks' bytes, under a
    // limit of 14. The two earlier snapshots, on the way through the prompt, are not enough to
    // keep the last block, so the prompt is shortened from its end, and they stay until the one
    // at the fourth block is enough: 10 blocks and the snapshot at the eighth stay, where the
    // prompt is resumed
    let limit = 14 * BLOCK_BYTES;
    let (worker, handle) = tally(BatcherOptions { cache_limit: Some(limit), snapshot_every: Some(4), ..small() });
    let tokens = prompt(97, 5);
    assert_eq!(resumed_at(&handle, &tokens, Vec::new()), 0);
    let stats = handle.stats();
    assert_eq!((stats.cached, stats.snapshots), (10, 1), "{stats:?}");
    assert_eq!(resumed_at(&handle, &tokens, Vec::new()), 64);
    // a prompt that leaves it before the eighth block finds no snapshot to resume from
    let other = [&tokens[..40], &prompt(9, 6)[..]].concat();
    assert_eq!(resumed_at(&handle, &other, Vec::new()), 0);
    drop(handle);
    drop(worker);
}
