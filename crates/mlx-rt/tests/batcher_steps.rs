//! What the batcher's steps take, as it measures them by MLX's peak ([`BatchStats::step_bytes`]),
//! and MLX's cache sized by them ([`BatcherOptions::fit_mlx_cache`]). In a process of their own:
//! MLX's peak is the process's, and another batcher's steps beside these would be counted in
//! theirs.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mlx_rt::serve::{
    Ask, Attend, Batch, BatchHandle, BatchModel, BatchStats, Batcher, BatcherOptions, CacheView, HookRow, LayerCache,
    LogitsHook, MemoryBudget, Next, Proposer, Request, Speculation,
};
use mlx_rt::{Array, ChunkSize, Cx, Dtype, Result, Worker};

const VOCABULARY: i32 = 61;
const DIM: i32 = 32;
/// float32s in a mebibyte
const MIB: i32 = 1 << 18;

/// The logits of the model of `tests/batcher.rs`, whose next token is the sum of the sequence's
/// tokens modulo the vocabulary, with the keys and values written to layer 0. `zero`, a scalar 0,
/// is added to the values: what it is computed from is computed in every step, also one whose
/// logits are not read.
fn summing(batch: &Batch, cache: &mut CacheView<'_>, zero: Option<&Array>) -> Result<Array> {
    let count = batch.len() as i32;
    let tokens = batch.tokens()?.astype(Dtype::Float32)?.reshape(&[count, 1, 1])?;
    let mask: Vec<f32> = (0..DIM).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    let mut values = tokens.mul(&Array::from_f32(&mask, &[1, 1, DIM])?)?;
    if let Some(zero) = zero {
        values = values.add(zero)?;
    }
    let queries = Array::zeros(&[count, 1, DIM], Dtype::Float32)?;
    let mean = cache.attend(0, &queries, &values, &values, &Attend::new(1.0))?;
    let positions = batch.positions()?.astype(Dtype::Float32)?.add_scalar(1.0)?;
    let sum = mean.reshape(&[count, DIM])?.range(1, 0..1)?.reshape(&[count])?.mul(&positions)?.round(0)?;
    let next = sum.take(batch.sample_rows()?, 0)?;
    let next = next.sub(&next.div(&Array::scalar(VOCABULARY as f32)?)?.floor()?.mul_scalar(VOCABULARY as f32)?)?;
    let ids = Array::arange(0.0, VOCABULARY as f64, 1.0, Dtype::Float32)?.reshape(&[1, VOCABULARY])?;
    ids.eq(&next.reshape(&[-1, 1])?)?.astype(Dtype::Float32)?.mul_scalar(30.0)
}

fn attention() -> LayerCache {
    LayerCache::Attention { kv_heads: 1, head_dim: DIM, dtype: Dtype::Float32, window: None }
}

/// That model with a buffer of a mebibyte per token of the step made and read: a step that reads
/// a prompt takes far more memory than one that decodes.
struct Wide;

impl BatchModel for Wide {
    fn layers(&self) -> Vec<LayerCache> {
        vec![attention()]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [11; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        // a mebibyte per token, made and read, adding nothing
        let count = batch.len() as i32;
        let zero = Array::arange(0.0, (count * MIB) as f64, 1.0, Dtype::Float32)?.sum(None, false)?.mul_scalar(0.0)?;
        summing(batch, cache, Some(&zero))
    }
}

/// That model with a state of 4 MiB per sequence that it leaves as it is: each snapshot of the
/// state is 4 MiB, and a step makes nothing else of that size.
struct Stateful;

const STATE: i32 = 4 * MIB;
const STATE_BYTES: usize = STATE as usize * 4;

impl BatchModel for Stateful {
    fn layers(&self) -> Vec<LayerCache> {
        vec![attention(), LayerCache::State { shapes: vec![vec![STATE]], dtype: Dtype::Float32 }]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [12; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let logits = summing(batch, cache, None)?;
        // the arrays the step before wrote, when it was this sequence's: nothing new
        let state = cache.state(1)?;
        cache.set_state(1, state)?;
        Ok(logits)
    }
}

/// That model with a second layer of keys and values, of 256 KiB a token, that it does not read
/// or write: pools of 2 MiB a block of 8, which only making them larger or smaller copies.
struct Roomy;

const ROOMY_HEAD: i32 = 32 * 1024;
const ROOMY_BLOCK_BYTES: usize = 8 * 2 * ROOMY_HEAD as usize * 4;

impl BatchModel for Roomy {
    fn layers(&self) -> Vec<LayerCache> {
        vec![
            attention(),
            LayerCache::Attention { kv_heads: 1, head_dim: ROOMY_HEAD, dtype: Dtype::Float32, window: None },
        ]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [13; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        summing(batch, cache, None)
    }
}

/// That model with a state of one number per sequence, which it leaves as it is, and a buffer
/// made and read in every step: `fixed` bytes, `per_token` bytes for each token of the step, and
/// `per_position` bytes for each token and each position of the longest sequence in it. With
/// `roomy`, it has [`Roomy`]'s second layer of keys and values: blocks of 2 MiB. Notes the pieces
/// of prompts it reads: the sequence's row of the state, where the piece starts, and its tokens.
#[derive(Default)]
struct Shaped {
    fixed: usize,
    per_token: usize,
    per_position: usize,
    roomy: bool,
    pieces: Arc<Mutex<Vec<(u32, i32, usize)>>>,
}

impl BatchModel for Shaped {
    fn layers(&self) -> Vec<LayerCache> {
        let mut layers = vec![attention(), LayerCache::State { shapes: vec![vec![1]], dtype: Dtype::Float32 }];
        if self.roomy {
            layers.push(LayerCache::Attention {
                kv_heads: 1,
                head_dim: ROOMY_HEAD,
                dtype: Dtype::Float32,
                window: None,
            });
        }
        layers
    }

    fn fingerprint(&self) -> [u8; 16] {
        [14; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let spans = batch.spans();
        let context = spans.iter().map(|span| span.position as usize + span.len).max().unwrap_or(0);
        let bytes = self.fixed + batch.len() * (self.per_token + context * self.per_position);
        let zero = Array::arange(0.0, (bytes / 4) as f64, 1.0, Dtype::Float32)?.sum(None, false)?.mul_scalar(0.0)?;
        if batch.has_prompt() {
            let read = spans.iter().filter(|span| span.len > 1).map(|span| (span.slot, span.position, span.len));
            self.pieces.lock().unwrap_or_else(|e| e.into_inner()).extend(read);
        }
        let logits = summing(batch, cache, Some(&zero))?;
        let state = cache.state(1)?;
        cache.set_state(1, state)?;
        Ok(logits)
    }
}

/// A hook that changes nothing: with it, no step is sent ahead of its tokens.
struct Unchanged;

impl LogitsHook for Unchanged {
    fn logits(&mut self, _rows: &[HookRow], logits: Array) -> Result<Array> {
        Ok(logits)
    }
}

/// One test at a time: MLX's counters are the process's.
static ONE: Mutex<()> = Mutex::new(());

/// The batcher's counters once the step that sent the last token has ended.
fn settled(handle: &BatchHandle) -> BatchStats {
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
fn mlx_cache_follows_the_kind_of_step() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Wide)).unwrap();
    // steps of 8 tokens, of 64 for a prompt with nothing beside it. With a hook no step is sent
    // ahead of its tokens, so every decoding step is measured with the one before it complete: a
    // step sent ahead whose predecessor has already given its buffer back measures nothing, and
    // while no decoding step has measured anything MLX keeps what the largest step took. When
    // that happens depends on how the two threads are scheduled.
    let options = BatcherOptions {
        block_size: 8,
        blocks: 32,
        step: ChunkSize::Fixed(8),
        alone: Some(ChunkSize::Fixed(64)),
        fit_mlx_cache: true,
        hook: Some(Box::new(Unchanged)),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    // a first piece of 8 tokens, lone steps of 64 and 28, then 40 tokens decoded
    let tokens: Vec<u32> = (0..100u32).map(|i| (i * 7 + 3) % VOCABULARY as u32).collect();
    // (the tokens are those of `tests/batcher.rs`'s model: checked there)
    let got: Vec<u32> = handle.submit(Request::new(tokens, 40)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got.len(), 40);
    let stats = settled(&handle);
    // a lone step of 64 tokens made a buffer of 64 MiB, the first piece one of 8, a decoding step
    // one of 1
    assert!(stats.lone_step_bytes >= 64 << 20, "{stats:?}");
    assert!((8 << 20..64 << 20).contains(&stats.prompt_step_bytes), "{stats:?}");
    assert!(stats.decode_step_bytes < 16 << 20, "{stats:?}");
    assert_eq!(stats.step_bytes, stats.lone_step_bytes, "{stats:?}");
    // after the decoding steps, MLX keeps what a decoding step takes, not what the lone step took
    assert_eq!(stats.mlx_cache_limit, 16 << 20, "{stats:?}");
}

/// Proposes as many tokens as it may at its first `times` calls, nothing after: tokens outside
/// the vocabulary, which are never accepted, so that every such step checks all it was given.
struct Early {
    calls: usize,
    times: usize,
}

impl Proposer for Early {
    fn propose(&mut self, _cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>> {
        self.calls += 1;
        let proposing = self.calls <= self.times;
        Ok(asks.iter().map(|ask| if proposing { vec![VOCABULARY as u32 + 1; ask.most] } else { Vec::new() }).collect())
    }
}

#[test]
fn steps_with_proposed_tokens_are_measured_apart_and_kept_room_for() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Wide)).unwrap();
    // three steps with 31 proposed tokens, of a mebibyte each, then decoding steps of one token
    let speculation = Speculation {
        proposer: Box::new(Early { calls: 0, times: 3 }),
        max_tokens: 31,
        step_tokens: 31,
        adaptive: false,
    };
    let options = BatcherOptions {
        block_size: 8,
        blocks: 32,
        step: ChunkSize::Fixed(64),
        fit_mlx_cache: true,
        speculation: Some(speculation),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    let mut request = Request::new(vec![1, 2, 3, 4], 40);
    request.speculate = 31;
    let got: Vec<u32> = handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got.len(), 40);
    let stats = settled(&handle);
    assert_eq!((stats.verified, stats.proposed, stats.accepted), (3, 93, 0), "{stats:?}");
    // a step with proposed tokens made a buffer of 32 MiB, a decoding step one of 1: measured
    // apart
    assert!(stats.checked_step_bytes >= 32 << 20, "{stats:?}");
    assert!(stats.decode_step_bytes < 16 << 20, "{stats:?}");
    // and the decoding steps after them kept room for their buffers
    assert_eq!(stats.mlx_cache_limit, stats.checked_step_bytes.div_ceil(16 << 20) * (16 << 20), "{stats:?}");
}

/// That model noting, at each step, whether it reads a prompt and how many MiB of inputs MLX puts
/// in a command buffer then.
struct Buffers(Arc<Mutex<Vec<(bool, u32)>>>);

impl BatchModel for Buffers {
    fn layers(&self) -> Vec<LayerCache> {
        vec![attention()]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [14; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let megabytes = mlx_rt::metal::command_buffer_limits()?.megabytes;
        self.0.lock().unwrap().push((batch.has_prompt(), megabytes));
        summing(batch, cache, None)
    }
}

#[test]
fn decoding_steps_fill_command_buffers_to_their_own_limit() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let program = mlx_rt::metal::command_buffer_limits().unwrap();
    // off unless asked for: a step that reads a prompt right after decoding takes longer with it
    assert_eq!(BatcherOptions::default().decode_buffer_megabytes, None);
    for decode in [Some(4096), None] {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let worker = Worker::spawn("batcher").unwrap();
        let noted = seen.clone();
        let model = worker.own(move || Ok(Buffers(noted))).unwrap();
        let options = BatcherOptions {
            block_size: 8,
            blocks: 32,
            step: ChunkSize::Fixed(4),
            decode_buffer_megabytes: decode,
            ..BatcherOptions::default()
        };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        // a prompt of 10 tokens in three steps, and 6 tokens out
        let got: Vec<u32> = handle.submit(Request::new((1..=10).collect(), 6)).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(got.len(), 6);
        drop(handle);
        drop(worker);
        let seen = seen.lock().unwrap().clone();
        assert!(seen.iter().any(|&(prompt, _)| prompt) && seen.iter().any(|&(prompt, _)| !prompt), "{seen:?}");
        for &(prompt, megabytes) in &seen {
            let expected = match decode {
                Some(decode) if !prompt => decode,
                _ => program.megabytes,
            };
            assert_eq!(megabytes, expected, "{decode:?}: {seen:?}");
        }
        // and the program's limit when the batcher has ended
        assert_eq!(mlx_rt::metal::command_buffer_limits().unwrap(), program);
    }
}

#[test]
fn a_snapshot_of_generated_tokens_is_not_held_beside_the_one_it_replaces() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // steps sent ahead of their tokens, and not (a hook needs every token first): a step that
    // keeps a snapshot of generated tokens lets go of the one it replaces before it makes its
    // own, so that no step holds the two
    for with_hook in [false, true] {
        let worker = Worker::spawn("batcher").unwrap();
        let model = worker.own(|| Ok(Stateful)).unwrap();
        let hook: Option<Box<dyn LogitsHook>> = with_hook.then(|| Box::new(Unchanged) as Box<dyn LogitsHook>);
        let options =
            BatcherOptions { block_size: 8, blocks: 32, fit_mlx_cache: true, hook, ..BatcherOptions::default() };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        mlx_rt::memory::reset_peak().unwrap();
        handle.reset_peak();
        // a prompt of 4 tokens and 40 out: snapshots of generated tokens at 8, 16, 24, 32 and 40
        let got: Vec<u32> = handle.submit(Request::new(vec![1, 2, 3, 4], 40)).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(got.len(), 40);
        let stats = settled(&handle);
        // the last one is kept
        assert_eq!((stats.snapshots, stats.snapshot_bytes), (1, STATE_BYTES), "hook: {with_hook}, {stats:?}");
        // the most active at once: the sequence's state and one snapshot, not two
        assert!(stats.mlx_peak < 3 * STATE_BYTES, "hook: {with_hook}, {stats:?}");
        // and no decoding step took a snapshot's bytes more than it gave back
        assert!(stats.decode_step_bytes < STATE_BYTES / 2, "hook: {with_hook}, {stats:?}");
        drop(handle);
        drop(worker);
    }
}

#[test]
fn pools_made_smaller_when_idle_are_not_a_step() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Roomy)).unwrap();
    // pools of 16 blocks to start with, and no prefix cache: once the request has ended, no block
    // is in use, and the idle batcher makes the pools grown for it 16 blocks long again
    let options = BatcherOptions {
        block_size: 8,
        blocks: 16,
        cache_limit: Some(0),
        fit_mlx_cache: true,
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    let tokens: Vec<u32> = (0..300u32).map(|i| (i * 7 + 3) % VOCABULARY as u32).collect();
    let got: Vec<u32> = handle.submit(Request::new(tokens, 8)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got.len(), 8);
    let start = Instant::now();
    let mut stats = handle.stats();
    while stats.blocks != 16 && start.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(1));
        stats = handle.stats();
    }
    assert_eq!(stats.blocks, 16, "the pools were not made smaller: {stats:?}");
    // making them smaller copied the 16 blocks kept (32 MiB): not counted as a decoding step's,
    // which MLX's cache would keep room for
    assert!(stats.decode_step_bytes < 16 * ROOMY_BLOCK_BYTES / 2, "{stats:?}");
}

/// The batcher's counters once it has no step left to run and counts nothing for one.
fn at_rest(handle: &BatchHandle) -> BatchStats {
    let start = Instant::now();
    loop {
        let stats = handle.stats();
        let idle = stats.running == 0 && stats.waiting == 0 && stats.steps > 0 && stats.step_reserved == 0;
        if idle || start.elapsed() > Duration::from_secs(10) {
            return stats;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn tokens_of(length: u32) -> Vec<u32> {
    (0..length).map(|i| (i * 7 + 3) % VOCABULARY as u32).collect()
}

#[test]
fn the_memory_of_a_step_is_counted_to_the_budget_while_steps_run() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Wide)).unwrap();
    let budget = MemoryBudget::new(1 << 30);
    // steps of 32 prompt tokens, a mebibyte each; nothing known of the model before it runs
    let options = BatcherOptions {
        block_size: 8,
        blocks: 32,
        step: ChunkSize::Fixed(32),
        budget: Some(budget.clone()),
        step_reserve: Some(0),
        hook: Some(Box::new(Unchanged)),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    let mut generation = handle.submit(Request::new(tokens_of(1920), 64)).unwrap();
    // the most counted for a step while the prompt was read, and while tokens came
    let (mut reading, mut decoding, mut held, mut got) = (0, 0, 0, 0);
    let start = Instant::now();
    loop {
        let next = generation.next_within(Duration::from_micros(200)).unwrap();
        let reserved = handle.stats().step_reserved;
        held = held.max(budget.held());
        match (next, got) {
            (Next::Ended, _) => break,
            (Next::Token(_), _) => got += 1,
            (Next::Pending, 0) => reading = reading.max(reserved),
            // the counters are those of the last step that ended: a few tokens after the prompt
            (Next::Pending, 8..) => decoding = decoding.max(reserved),
            (Next::Pending, _) => {}
        }
        assert!(start.elapsed() < Duration::from_secs(60), "{:?}", handle.stats());
    }
    assert_eq!(got, 64);
    // a step of 32 tokens was measured to take 32 MiB and more, and the steps after it had that
    // counted, also at a context longer than any measured; a step that decodes one token a
    // mebibyte
    assert!((32 << 20..96 << 20).contains(&reading), "{reading}, {:?}", handle.stats());
    assert!((1 << 20..8 << 20).contains(&decoding), "{decoding}, {:?}", handle.stats());
    assert!(held >= 32 << 20, "{held}");
    // the first step of each kind was counted as nothing: it is the most a step passed its count
    let stats = at_rest(&handle);
    assert!((32 << 20..64 << 20).contains(&stats.step_reserve_short), "{stats:?}");
    // with no step to run, nothing is counted but what is kept
    assert_eq!(stats.step_reserved, 0, "{stats:?}");
    assert_eq!(budget.held(), stats.bytes, "{stats:?}");
}

#[test]
fn a_step_is_cut_to_the_room_its_memory_has_and_a_prompt_with_none_fails_before_it_is_read() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Wide)).unwrap();
    // room for the memory of a step of some 90 tokens, and steps of 128
    let budget = MemoryBudget::new(96 << 20);
    let options = BatcherOptions {
        block_size: 8,
        blocks: 32,
        step: ChunkSize::Fixed(128),
        budget: Some(budget.clone()),
        step_reserve: Some(0),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    let got: Vec<u32> = handle.submit(Request::new(tokens_of(1200), 4)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got.len(), 4);
    let stats = at_rest(&handle);
    // the first step, of which nothing was known, read 128 tokens and took 128 MiB; every step
    // after it was cut to what the budget had left
    assert!(stats.fitted >= 8, "{stats:?}");
    assert!((128 << 20..192 << 20).contains(&stats.prompt_step_bytes), "{stats:?}");
    assert!(stats.step_reserve_short >= 128 << 20, "{stats:?}");
    assert!(budget.held() <= budget.limit(), "{budget:?}");
    // under a limit that the smallest step, of 16 tokens, does not fit, a prompt fails at once
    budget.set_limit(8 << 20);
    let steps = handle.stats().steps;
    let failed: Vec<_> = handle.submit(Request::new(tokens_of(300), 4)).unwrap().collect();
    assert!(matches!(failed.as_slice(), [Err(e)] if e.is_no_room()), "{failed:?}");
    assert_eq!((handle.stats().steps, handle.stats().held), (steps, 0), "none of it was read");
    // and runs again under one that it fits
    budget.set_limit(96 << 20);
    let got: Vec<u32> = handle.submit(Request::new(tokens_of(300), 4)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got.len(), 4);
}

#[test]
fn a_prompt_ends_with_an_error_when_the_room_for_its_steps_is_taken_while_it_is_read() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(Wide)).unwrap();
    let budget = MemoryBudget::new(96 << 20);
    let options = BatcherOptions {
        block_size: 8,
        blocks: 32,
        step: ChunkSize::Fixed(32),
        budget: Some(budget.clone()),
        step_reserve: Some(0),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    // steps of 32 tokens and 32 MiB, long enough to be met on its way
    let mut generation = handle.submit(Request::new(tokens_of(64_000), 4)).unwrap();
    assert_eq!(generation.next_within(Duration::from_millis(50)).unwrap(), Next::Pending);
    // another part of the program takes all but 4 MiB beside the batcher's blocks, and cannot
    // give it back. What the batcher counts for the step it is running is not left out: it gives
    // that back to size its next step. It is taken from the blocks the stats say, not from the
    // budget's count less the step's: the budget counts a step's need from the step's start, the
    // stats once it has run, and read in between the two differ by a step's need, which was then
    // left over (as when the second step, the first with a measured need, is running)
    let other = budget.account("other");
    other.set(budget.limit() - handle.stats().bytes - (4 << 20));
    let start = Instant::now();
    let error = loop {
        match generation.next_within(Duration::from_millis(100)) {
            Ok(Next::Pending) => assert!(start.elapsed() < Duration::from_secs(20), "{:?}", handle.stats()),
            Ok(other) => panic!("{other:?}"),
            Err(error) => break error,
        }
    };
    assert!(error.is_no_room(), "{error}");
    // and what fits is served after it
    drop(other);
    let got: Vec<u32> = handle.submit(Request::new(tokens_of(40), 4)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got.len(), 4);
}

/// [`Wide`] with its second step half a second long: the first whose need is measured, and so
/// counted to the budget for as long as it runs before the stats have it.
struct SlowSecond(AtomicUsize);

impl BatchModel for SlowSecond {
    fn layers(&self) -> Vec<LayerCache> {
        vec![attention()]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [13; 16]
    }

    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        if self.0.fetch_add(1, Ordering::SeqCst) == 1 {
            std::thread::sleep(Duration::from_millis(500));
        }
        Wide.forward(cx, batch, cache)
    }
}

#[test]
fn a_prompt_ends_with_an_error_when_the_room_is_taken_while_its_first_measured_step_runs() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(|| Ok(SlowSecond(AtomicUsize::new(0)))).unwrap();
    let budget = MemoryBudget::new(96 << 20);
    let options = BatcherOptions {
        block_size: 8,
        blocks: 32,
        step: ChunkSize::Fixed(32),
        budget: Some(budget.clone()),
        step_reserve: Some(0),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    let mut generation = handle.submit(Request::new(tokens_of(64_000), 4)).unwrap();
    // the first step has run, of which nothing was known, and the second is running with its
    // need counted: the budget holds it, the stats do not
    let start = Instant::now();
    while handle.stats().steps == 0 || budget.held() < handle.stats().bytes + (16 << 20) {
        assert!(start.elapsed() < Duration::from_secs(10), "{:?}", handle.stats());
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(handle.stats().step_reserved, 0, "{:?}", handle.stats());
    let other = budget.account("other");
    other.set(budget.limit() - handle.stats().bytes - (4 << 20));
    let start = Instant::now();
    let error = loop {
        match generation.next_within(Duration::from_millis(100)) {
            Ok(Next::Pending) => assert!(start.elapsed() < Duration::from_secs(20), "{:?}", handle.stats()),
            Ok(other) => panic!("{other:?}"),
            Err(error) => break error,
        }
    };
    assert!(error.is_no_room(), "{error}");
    // the step that was running when the room was taken, and none after it
    assert_eq!(handle.stats().steps, 2, "{:?}", handle.stats());
}

/// A [`Shaped`] model on a worker of its own, in a batcher that reads prompts in whole pieces of
/// 64 tokens, in blocks of 8 with a snapshot point every 8 blocks, and counts its steps of `step`
/// tokens to `budget`.
fn whole_pieces(model: Shaped, step: usize, budget: &MemoryBudget) -> (Worker, BatchHandle) {
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(move || Ok(model)).unwrap();
    let options = BatcherOptions {
        block_size: 8,
        blocks: 32,
        step: ChunkSize::Fixed(step),
        snapshot_every: Some(8),
        exact_resume: true,
        budget: Some(budget.clone()),
        step_reserve: Some(0),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle)
}

/// The pieces noted since the last call, by sequence: where each starts and its tokens.
fn pieces_read(pieces: &Mutex<Vec<(u32, i32, usize)>>) -> Vec<Vec<(i32, usize)>> {
    let read = std::mem::take(&mut *pieces.lock().unwrap_or_else(|e| e.into_inner()));
    let mut slots: Vec<u32> = read.iter().map(|&(slot, ..)| slot).collect();
    slots.sort_unstable();
    slots.dedup();
    let of = |slot: u32| read.iter().filter(|&&(s, ..)| s == slot).map(|&(_, at, len)| (at, len)).collect();
    slots.into_iter().map(of).collect()
}

/// How many tokens the request was answered with.
fn answer(generation: mlx_rt::serve::Generation) -> usize {
    generation.map(|t| t.unwrap()).collect::<Vec<u32>>().len()
}

#[test]
fn a_long_step_after_one_short_prompt_is_not_counted_many_times_over() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // 64 MiB whatever the step reads and an eighth of a mebibyte for each token: a prompt of 16
    // tokens takes 66 MiB, a step of 128 tokens 80 MiB
    let model = Shaped { fixed: 64 << 20, per_token: 1 << 17, ..Shaped::default() };
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(move || Ok(model)).unwrap();
    let budget = MemoryBudget::new(512 << 20);
    let options = BatcherOptions {
        block_size: 8,
        blocks: 32,
        step: ChunkSize::Fixed(128),
        budget: Some(budget.clone()),
        step_reserve: Some(0),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    let got: Vec<u32> = handle.submit(Request::new(tokens_of(16), 1)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got.len(), 1);
    let short = at_rest(&handle);
    assert!((64 << 20..128 << 20).contains(&short.prompt_step_bytes), "{short:?}");
    // a second prompt of 16 tokens is counted as the first was measured, not as a step of 128
    let other: Vec<u32> = tokens_of(16).into_iter().map(|t| (t + 1) % VOCABULARY as u32).collect();
    let got: Vec<u32> = handle.submit(Request::new(other, 1)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got.len(), 1);
    // then steps of 128 tokens, eight times the tokens of the only steps measured: the first of
    // them is counted as no more than twice those, where eight times would not fit the budget
    // and the step would be cut
    let mut generation = handle.submit(Request::new(tokens_of(1200).into_iter().rev().collect(), 1)).unwrap();
    let mut most = 0;
    let start = Instant::now();
    loop {
        let next = generation.next_within(Duration::from_micros(200)).unwrap();
        most = most.max(handle.stats().step_reserved);
        if next == Next::Ended {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(60), "{:?}", handle.stats());
    }
    let stats = at_rest(&handle);
    assert_eq!(stats.fitted, 0, "{stats:?}");
    // and nothing cached was let go of for it
    assert_eq!((stats.reclaimed_blocks, stats.reclaimed_snapshots), (0, 0), "{stats:?}");
    assert!(most < 2 * short.prompt_step_bytes + (16 << 20), "{most}, {stats:?}");
    assert!(budget.held() <= budget.limit(), "{budget:?}");
}

#[test]
fn with_exact_resume_a_piece_that_does_not_fit_is_not_read_and_none_is_cut() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // a mebibyte for each token of a step: a piece of 64 tokens takes 64 MiB
    let pieces = Arc::new(Mutex::new(Vec::new()));
    let model = Shaped { per_token: 1 << 20, pieces: pieces.clone(), ..Shaped::default() };
    let budget = MemoryBudget::new(1 << 30);
    let (_worker, handle) = whole_pieces(model, 128, &budget);
    let ask = |tokens: Vec<u32>| handle.submit(Request::new(tokens, 2)).unwrap();
    // 300 tokens: pieces of 64 as far as the last full block, at 296, and the rest
    let whole = vec![(0, 64), (64, 64), (128, 64), (192, 64), (256, 40), (296, 4)];
    assert_eq!(answer(ask(tokens_of(300))), 2);
    assert_eq!(pieces_read(&pieces), vec![whole.clone()]);
    let measured = at_rest(&handle).prompt_step_bytes;
    assert!((64 << 20..96 << 20).contains(&measured), "{measured}");
    // room for one piece's step and not for two: two prompts, whose pieces a step of 128 tokens
    // would read two of, are read a piece a step, in the same pieces
    budget.set_limit(budget.held() + measured + measured / 2);
    let (fitted, steps) = (handle.stats().fitted, handle.stats().steps);
    let first = ask(tokens_of(300).into_iter().rev().collect());
    let second = ask(tokens_of(300).into_iter().map(|t| (t + 1) % VOCABULARY as u32).collect());
    assert_eq!(answer(first), 2);
    assert_eq!(answer(second), 2);
    assert_eq!(pieces_read(&pieces), vec![whole.clone(), whole.clone()]);
    let stats = at_rest(&handle);
    assert!(stats.fitted > fitted, "{stats:?}");
    // eight steps for the pieces of 64, and at most two more for each prompt
    assert!(stats.steps - steps >= 9, "{stats:?}");
    assert!(budget.held() <= budget.limit(), "{budget:?}");
    // room for three quarters of a piece's step: a prompt ends with an error before any of it is
    // read, where a step cut to the room would have read 48 tokens of it
    budget.set_limit(budget.held() + measured * 3 / 4);
    let steps = handle.stats().steps;
    let other: Vec<u32> = tokens_of(300).into_iter().map(|t| (t + 2) % VOCABULARY as u32).collect();
    let failed: Vec<_> = ask(other.clone()).collect();
    assert!(matches!(failed.as_slice(), [Err(e)] if e.is_no_room()), "{failed:?}");
    assert_eq!(handle.stats().steps, steps, "none of it was read");
    assert_eq!(pieces_read(&pieces), Vec::<Vec<(i32, usize)>>::new());
    // and under a limit it fits, it is read in the pieces every prompt is read in
    budget.set_limit(1 << 30);
    assert_eq!(answer(ask(other)), 2);
    assert_eq!(pieces_read(&pieces), vec![whole]);
}

#[test]
fn cached_blocks_go_until_a_piece_fits_before_its_prompt_is_refused() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // blocks of 2 MiB, and 16 MiB for a step that reads a piece of 64 tokens, beside what the
    // pools made larger for its blocks take while they are copied
    let model = Shaped { per_token: 1 << 18, roomy: true, ..Shaped::default() };
    let budget = MemoryBudget::new(1 << 30);
    let (_worker, handle) = whole_pieces(model, 64, &budget);
    let ask = |tokens: Vec<u32>| handle.submit(Request::new(tokens, 2)).unwrap();
    // 600 tokens: 75 blocks, which stay cached
    assert_eq!(answer(ask(tokens_of(600))), 2);
    let stats = at_rest(&handle);
    assert!(stats.cached >= 75 && stats.prompt_step_bytes >= 16 << 20, "{stats:?}");
    // room for a step and a half beside what is held: another prompt as long is read with the
    // blocks the cached ones give up, a few for each step. Pools made smaller in blocks of 16
    // leave a step short of what one pass gave back; the cached blocks go on going until the
    // piece fits, and the prompt is not refused while there are any
    budget.set_limit(budget.held() + stats.prompt_step_bytes * 3 / 2);
    for turn in 1..4 {
        let other: Vec<u32> = tokens_of(600).into_iter().map(|t| (t + turn) % VOCABULARY as u32).collect();
        assert_eq!(answer(ask(other)), 2, "prompt {turn}");
        let stats = at_rest(&handle);
        assert!(budget.held() <= budget.limit(), "prompt {turn}: {budget:?}, {stats:?}");
    }
}

#[test]
fn free_blocks_of_the_pools_go_before_a_piece_is_refused() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // pools of 512 blocks of 2 MiB to start with, a gibibyte, of which a prompt of 300 tokens
    // takes 38; and 16 MiB for a step that reads a piece of 64 tokens
    let model = Shaped { per_token: 1 << 18, roomy: true, ..Shaped::default() };
    let worker = Worker::spawn("batcher").unwrap();
    let model = worker.own(move || Ok(model)).unwrap();
    let budget = MemoryBudget::new(2 << 30);
    let options = BatcherOptions {
        block_size: 8,
        blocks: 512,
        step: ChunkSize::Fixed(64),
        snapshot_every: None,
        exact_resume: true,
        budget: Some(budget.clone()),
        step_reserve: Some(0),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    // the pools are made on the worker
    let start = Instant::now();
    while budget.held() < 512 * ROOMY_BLOCK_BYTES {
        assert!(start.elapsed() < Duration::from_secs(10), "{budget:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
    // room for half a step beside the pools as they are: the step's room is in the pools' free
    // blocks, which are given back before the prompt's second piece (the first is counted as
    // nothing) would be refused. Nothing is cached, and no snapshot is kept before the prompt's
    // last full block: the free blocks are all there is to give
    budget.set_limit(budget.held() + (8 << 20));
    let mut generation = handle.submit(Request::new(tokens_of(300), 2)).unwrap();
    let (mut most, mut got) = (0, 0);
    let start = Instant::now();
    loop {
        match generation.next_within(Duration::from_micros(200)).unwrap() {
            Next::Ended => break,
            Next::Token(_) => got += 1,
            Next::Pending => most = most.max(budget.held()),
        }
        assert!(start.elapsed() < Duration::from_secs(60), "{:?}", handle.stats());
    }
    assert_eq!(got, 2);
    // and what the budget was counted never passed its limit
    assert!(most <= budget.limit(), "{most}, {budget:?}");
    let stats = at_rest(&handle);
    assert!(stats.blocks < 512 && budget.held() <= budget.limit(), "{stats:?}, {budget:?}");
}

#[test]
fn a_prompt_whose_later_pieces_cannot_fit_is_refused_before_it_is_read() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // 8 MiB for a step of 64 tokens and 16 KiB more for each position of its context: 40 MiB at
    // 2048 positions, 136 MiB at 8192
    let pieces = Arc::new(Mutex::new(Vec::new()));
    let model = Shaped { per_token: 1 << 17, per_position: 256, pieces: pieces.clone(), ..Shaped::default() };
    let budget = MemoryBudget::new(1 << 30);
    let (_worker, handle) = whole_pieces(model, 64, &budget);
    let ask = |tokens: Vec<u32>| handle.submit(Request::new(tokens, 2)).unwrap();
    // a prompt of 2048 tokens is read: the steps at its contexts are measured
    assert_eq!(answer(ask(tokens_of(2048))), 2);
    let measured = at_rest(&handle).prompt_step_bytes;
    assert!((32 << 20..72 << 20).contains(&measured), "{measured}");
    pieces_read(&pieces);
    // under a limit with room for half as much again as the largest of them, a prompt of 1800
    // tokens is read
    budget.set_limit(budget.held() + measured + measured / 2);
    let shorter: Vec<u32> = tokens_of(1800).into_iter().rev().collect();
    assert_eq!(answer(ask(shorter)), 2);
    assert_eq!(pieces_read(&pieces).concat().len(), 1800 / 64 + 1);
    at_rest(&handle);
    // one of 2048 tokens and one of 8192 are refused before any of them is read: their pieces
    // up to 2048 positions need what the steps there were measured to take, and no step of 16
    // tokens stands in for them
    budget.set_limit(budget.held() + measured * 7 / 8);
    for length in [2048, 8192] {
        let steps = handle.stats().steps;
        let longer: Vec<u32> = tokens_of(length).into_iter().map(|t| (t + 3) % VOCABULARY as u32).collect();
        let failed: Vec<_> = ask(longer).collect();
        assert!(matches!(failed.as_slice(), [Err(e)] if e.is_no_room()), "{length}: {failed:?}");
        assert_eq!(handle.stats().steps, steps, "{length}: none of it was read");
        assert_eq!(pieces_read(&pieces), Vec::<Vec<(i32, usize)>>::new(), "{length}");
    }
    // a prompt of 512 tokens, whose pieces take 16 MiB at the most, is read under that limit
    let short: Vec<u32> = tokens_of(512).into_iter().map(|t| (t + 4) % VOCABULARY as u32).collect();
    assert_eq!(answer(ask(short)), 2);
    assert!(budget.held() <= budget.limit(), "{budget:?}");
    pieces_read(&pieces);
    at_rest(&handle);
    // with room for half as much again as the steps at 2048 positions took, a prompt of 8192
    // tokens is not refused by what steps at shorter contexts took: its pieces beyond them
    // might take no more. They take more with every position, and the request ends where the
    // steps measured on its way say that the next piece does not fit
    budget.set_limit(budget.held() + measured + measured / 2);
    let long: Vec<u32> = tokens_of(8192).into_iter().map(|t| (t + 5) % VOCABULARY as u32).collect();
    let failed: Vec<_> = ask(long).collect();
    assert!(matches!(failed.as_slice(), [Err(e)] if e.is_no_room()), "{failed:?}");
    let read = pieces_read(&pieces).concat().len();
    assert!((2048 / 64..8192 / 64).contains(&read), "{read}");
    assert!(budget.held() <= budget.limit(), "{budget:?}");
    // and the next one as long is refused before any of it is read
    let steps = at_rest(&handle).steps;
    let next: Vec<u32> = tokens_of(8192).into_iter().map(|t| (t + 6) % VOCABULARY as u32).collect();
    let failed: Vec<_> = ask(next).collect();
    assert!(matches!(failed.as_slice(), [Err(e)] if e.is_no_room()), "{failed:?}");
    assert_eq!(handle.stats().steps, steps, "none of it was read");
    assert_eq!(pieces_read(&pieces), Vec::<Vec<(i32, usize)>>::new());
}

#[test]
fn a_piece_not_read_for_want_of_room_refuses_the_next_request_before_it_is_read() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // 8 MiB for a step of 64 tokens and 128 KiB more for each position of its context: 8 MiB
    // more with every step, so the steps measured so far say less than the next one takes
    let pieces = Arc::new(Mutex::new(Vec::new()));
    let model = Shaped { per_token: 1 << 17, per_position: 2048, pieces: pieces.clone(), ..Shaped::default() };
    let budget = MemoryBudget::new(1 << 30);
    let (_worker, handle) = whole_pieces(model, 64, &budget);
    let ask = |tokens: Vec<u32>| handle.submit(Request::new(tokens, 2)).unwrap();
    assert_eq!(answer(ask(tokens_of(512))), 2);
    let measured = at_rest(&handle).prompt_step_bytes;
    assert!((64 << 20..112 << 20).contains(&measured), "{measured}");
    pieces_read(&pieces);
    let rest = budget.held();
    // under limits a few MiB apart, so that the piece that does not fit is short of room by
    // less than a step's growth under one of them at the least
    for (nth, more) in [0usize, 3 << 20, 6 << 20].into_iter().enumerate() {
        budget.set_limit(rest + measured * 3 / 2 + more);
        // a prompt of 2048 tokens ends where the next piece does not fit, after steps of as many
        // tokens were measured at contexts near it
        let shift = 10 + 2 * nth as u32;
        let long: Vec<u32> = tokens_of(2048).into_iter().map(|t| (t + shift) % VOCABULARY as u32).collect();
        let failed: Vec<_> = ask(long).collect();
        assert!(matches!(failed.as_slice(), [Err(e)] if e.is_no_room()), "{more}: {failed:?}");
        let read = pieces_read(&pieces).concat().len();
        assert!(read < 2048 / 64 && (nth > 0 || read > 512 / 64), "{more}: {read}");
        assert!(budget.held() <= budget.limit(), "{more}: {budget:?}");
        // and the next one as long is refused before any of it is read
        let steps = at_rest(&handle).steps;
        let next: Vec<u32> = tokens_of(2048).into_iter().map(|t| (t + shift + 1) % VOCABULARY as u32).collect();
        let failed: Vec<_> = ask(next).collect();
        assert!(matches!(failed.as_slice(), [Err(e)] if e.is_no_room()), "{more}: {failed:?}");
        assert_eq!(handle.stats().steps, steps, "{more}: none of it was read");
        assert_eq!(pieces_read(&pieces), Vec::<Vec<(i32, usize)>>::new(), "{more}");
        at_rest(&handle);
    }
    // a prompt that ends before that piece is read under the last of them
    let shorter: Vec<u32> = tokens_of(576).into_iter().map(|t| (t + 20) % VOCABULARY as u32).collect();
    assert_eq!(answer(ask(shorter)), 2);
    assert!(budget.held() <= budget.limit(), "{budget:?}");
}

/// [`Wide`], noting MLX's cache limit in every step: whether the step reads a prompt, and the
/// limit while it is built.
struct Limited {
    limits: Arc<Mutex<Vec<(bool, usize)>>>,
}

impl BatchModel for Limited {
    fn layers(&self) -> Vec<LayerCache> {
        vec![attention()]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [15; 16]
    }

    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        // the limit is read by setting it: to what it is, at the second call
        let limit = mlx_rt::memory::set_cache_limit(0)?;
        mlx_rt::memory::set_cache_limit(limit)?;
        self.limits.lock().unwrap_or_else(|e| e.into_inner()).push((batch.has_prompt(), limit));
        Wide.forward(cx, batch, cache)
    }
}

/// The limits [`Limited`] noted with `options`, over a prompt of 100 tokens read in steps of 8
/// and of 64 and 40 tokens decoded, with MLX's cache limit at `outside` before; and the limit
/// after the request.
fn limits_noted(outside: usize, options: BatcherOptions) -> (Vec<(bool, usize)>, usize) {
    mlx_rt::memory::set_cache_limit(outside).unwrap();
    let limits = Arc::new(Mutex::new(Vec::new()));
    let worker = Worker::spawn("batcher").unwrap();
    let noted = limits.clone();
    let model = worker.own(move || Ok(Limited { limits: noted })).unwrap();
    let options = BatcherOptions {
        block_size: 8,
        blocks: 32,
        step: ChunkSize::Fixed(8),
        alone: Some(ChunkSize::Fixed(64)),
        hook: Some(Box::new(Unchanged)),
        ..options
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    let tokens: Vec<u32> = (0..100u32).map(|i| (i * 7 + 3) % VOCABULARY as u32).collect();
    let got: Vec<u32> = handle.submit(Request::new(tokens, 40)).unwrap().map(|t| t.unwrap()).collect();
    assert_eq!(got.len(), 40);
    settled(&handle);
    drop(handle);
    drop(worker);
    let after = mlx_rt::memory::set_cache_limit(outside).unwrap();
    let limits = limits.lock().unwrap_or_else(|e| e.into_inner()).clone();
    (limits, after)
}

#[test]
fn mlx_cache_is_bounded_while_a_prompt_is_read_and_put_back() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let outside = 1 << 30;
    // without the option: the program's limit in every step
    let (limits, after) = limits_noted(outside, BatcherOptions::default());
    assert!(limits.iter().any(|&(prompt, _)| prompt) && limits.iter().any(|&(prompt, _)| !prompt), "{limits:?}");
    assert!(limits.iter().all(|&(_, limit)| limit == outside), "{limits:?}");
    assert_eq!(after, outside);
    // with it: its bytes in the steps that read the prompt, the program's limit in the others
    // and afterwards; and nothing kept during those steps with 0
    for bound in [4 << 20, 0] {
        let options = BatcherOptions { prompt_mlx_cache: Some(bound), ..BatcherOptions::default() };
        let (limits, after) = limits_noted(outside, options);
        let reading: Vec<usize> = limits.iter().filter(|&&(prompt, _)| prompt).map(|&(_, limit)| limit).collect();
        let decoding: Vec<usize> = limits.iter().filter(|&&(prompt, _)| !prompt).map(|&(_, limit)| limit).collect();
        assert!(reading.len() >= 3 && reading.iter().all(|&limit| limit == bound), "{bound}: {limits:?}");
        assert!(decoding.len() >= 39 && decoding.iter().all(|&limit| limit == outside), "{bound}: {limits:?}");
        assert_eq!(after, outside, "{bound}");
    }
    // a limit that is lower already stays
    let options = BatcherOptions { prompt_mlx_cache: Some(8 << 20), ..BatcherOptions::default() };
    let (limits, after) = limits_noted(1 << 20, options);
    assert!(limits.iter().all(|&(_, limit)| limit == 1 << 20), "{limits:?}");
    assert_eq!(after, 1 << 20);
    mlx_rt::memory::set_cache_limit(outside).unwrap();
}

#[test]
fn the_prompt_bound_and_the_cache_fitted_to_the_steps_take_the_lower() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let outside = 1 << 30;
    // the cache fitted to the steps: a lone step of 64 tokens takes 64 MiB, so the second lone
    // step would run under at least that; bounded at 4 MiB it runs under 4 MiB, and the decoding
    // steps under what they were fitted to (16 MiB)
    let options = BatcherOptions { fit_mlx_cache: true, prompt_mlx_cache: Some(4 << 20), ..BatcherOptions::default() };
    let (limits, _) = limits_noted(outside, options);
    let reading: Vec<usize> = limits.iter().filter(|&&(prompt, _)| prompt).map(|&(_, limit)| limit).collect();
    assert!(reading.len() >= 3 && reading.iter().all(|&limit| limit == 4 << 20), "{limits:?}");
    let last = limits.last().copied();
    assert_eq!(last, Some((false, 16 << 20)), "{limits:?}");
    // and a bound above what the steps were fitted to leaves the fitted limit
    let options = BatcherOptions { fit_mlx_cache: true, prompt_mlx_cache: Some(1 << 29), ..BatcherOptions::default() };
    let (limits, _) = limits_noted(outside, options);
    let reading: Vec<usize> = limits.iter().filter(|&&(prompt, _)| prompt).map(|&(_, limit)| limit).collect();
    assert!(reading.iter().all(|&limit| limit <= 1 << 29), "{limits:?}");
    assert!(reading.last().is_some_and(|&limit| limit < 1 << 29), "{limits:?}");
    mlx_rt::memory::set_cache_limit(outside).unwrap();
}
