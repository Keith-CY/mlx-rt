//! What the batcher's steps take, as it measures them by MLX's peak ([`BatchStats::step_bytes`]),
//! and MLX's cache sized by them ([`BatcherOptions::fit_mlx_cache`]). In a process of their own:
//! MLX's peak is the process's, and another batcher's steps beside these would be counted in
//! theirs.
use std::sync::Mutex;
use std::time::{Duration, Instant};

use mlx_rt::serve::{
    Ask, Attend, Batch, BatchHandle, BatchModel, BatchStats, Batcher, BatcherOptions, CacheView, HookRow, LayerCache,
    LogitsHook, Proposer, Request, Speculation,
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
    // steps of 8 tokens, of 64 for a prompt with nothing beside it
    let options = BatcherOptions {
        block_size: 8,
        blocks: 32,
        step: ChunkSize::Fixed(8),
        alone: Some(ChunkSize::Fixed(64)),
        fit_mlx_cache: true,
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
