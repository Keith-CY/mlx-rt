//! Whether a prompt fits, told before it is read: the peak of the process's memory while a
//! request reads a prompt of a given length in pieces of a given length, and the longest piece
//! with which it stays under a limit.
//!
//! A [`LoadEstimate`] says what the weights hold. What a request adds
//! is of four kinds, each with its own rule ([`ReadNeeds`]):
//!
//! - the **cache**, which grows with the prompt: the keys, values and rows of every position
//!   ([`CacheNeeds::of`] takes them from the model's layers), in pools that grow by a quarter at a
//!   time, and the snapshots of the state kept along the prompt;
//! - the **step**: what a step that reads a piece takes while it runs and gives back when it
//!   ends ([`StepNeed`]). It grows with the piece, and somewhat with the context the piece's
//!   tokens attend to. It is measured, not derived: an architecture's module has the figures of
//!   the checkpoint they were measured on (`qwen4::STEP_NEED`), and a running batcher measures
//!   its own ([`StepNeed::measured`]);
//! - **MLX's cache of free buffers** during the step: at most the bound set for the steps that
//!   read prompts ([`BatcherOptions::prompt_mlx_cache`](mlx_rt::serve::BatcherOptions)), and
//!   without one about as much as the step takes;
//! - what the process holds that is **no array** ([`PROCESS_OVERHEAD`]).
//!
//! The piece is the one thing of these a program chooses freely: a shorter piece takes less and
//! reads the prompt more slowly. [`ReadNeeds::fit`] gives the longest that fits. The length of the
//! pieces changes the answers a little, as every change of what is computed together does, so a
//! program that needs the same answer for the same request keeps one length; choosing by the
//! memory there is, is for a program that would otherwise refuse the request.
//!
//! The figures are predictions. `docs/bench.md` has what they were measured against and how far
//! off they were; a program leaves that much room.
use mlx_rt::serve::LayerCache;

use crate::estimate::{Held, LoadEstimate, PartKind};

/// What a process that has computed with MLX holds beyond its arrays while a prompt is read:
/// about 0.3 GB that the system counts to the process for the GPU, outside what MLX reports,
/// and some tens of megabytes of the program itself.
pub const PROCESS_OVERHEAD: u64 = 350_000_000;

/// What a step that reads a piece of a prompt takes while it runs, beyond the weights and the
/// cache: `fixed + per_token * piece + per_token_context * piece * context` bytes, for a piece of
/// `piece` tokens whose last token is at position `context`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepNeed {
    /// Bytes of a step whatever its piece
    pub fixed: u64,
    /// Bytes for each token of the piece
    pub per_token: u64,
    /// Bytes for each token of the piece and each position before the piece's end: what
    /// attention over the context takes
    pub per_token_context: f64,
}

impl StepNeed {
    /// The bytes of a step that reads `piece` tokens ending at position `context`.
    pub fn bytes(&self, piece: usize, context: usize) -> u64 {
        let attention = self.per_token_context * piece as f64 * context as f64;
        self.fixed.saturating_add(self.per_token.saturating_mul(piece as u64)).saturating_add(attention as u64)
    }

    /// From one measured step: `bytes` taken by a step that read `tokens` prompt tokens
    /// ([`BatchStats::lone_step_bytes`](mlx_rt::serve::BatchStats) or `prompt_step_bytes` of a
    /// batcher that measures its steps, with the tokens of its steps). All of it is counted to
    /// the tokens: a longer piece is then taken to need more than it does by the part that does
    /// not grow, and a longer context is not accounted for, so measure at the longest.
    pub fn measured(tokens: usize, bytes: u64) -> StepNeed {
        StepNeed { fixed: 0, per_token: bytes.div_ceil(tokens.max(1) as u64), per_token_context: 0.0 }
    }

    /// With every part larger by `percent` percent: the room for prompts whose steps take more
    /// than those measured.
    pub fn with_margin(self, percent: u32) -> StepNeed {
        let scale = |bytes: u64| bytes.saturating_add(bytes.saturating_mul(percent as u64) / 100);
        StepNeed {
            fixed: scale(self.fixed),
            per_token: scale(self.per_token),
            per_token_context: self.per_token_context * (1.0 + percent as f64 / 100.0),
        }
    }
}

/// What a model's cache keeps of a sequence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheNeeds {
    /// Bytes of a block of positions: keys, values and rows of every layer
    pub block_bytes: u64,
    /// The positions of a block
    pub block_size: u32,
    /// Bytes of one sequence's state over the layers that keep one: a snapshot takes as much
    pub state_bytes: u64,
}

impl CacheNeeds {
    /// Of a model with these layers ([`BatchModel::layers`](mlx_rt::serve::BatchModel::layers))
    /// in blocks of `block_size` positions, the keys and values kept in the element type the
    /// layers give (not packed: [`BatcherOptions::kv_quantization`](mlx_rt::serve::BatcherOptions)
    /// makes them less).
    pub fn of(layers: &[LayerCache], block_size: i32) -> CacheNeeds {
        let (mut block, mut state) = (0u64, 0u64);
        for layer in layers {
            match layer {
                LayerCache::Attention { kv_heads, head_dim, dtype, .. } => {
                    block += 2 * (*kv_heads as u64) * (*head_dim as u64) * block_size as u64 * dtype.size() as u64;
                }
                LayerCache::Rows { shape, dtype, every } => {
                    let row = shape.iter().product::<i32>() as u64 * dtype.size() as u64;
                    block += (block_size / every.max(&1)) as u64 * row;
                }
                LayerCache::State { shapes, dtype } => {
                    let values: u64 = shapes.iter().map(|shape| shape.iter().product::<i32>() as u64).sum();
                    state += values * dtype.size() as u64;
                }
                LayerCache::None => {}
            }
        }
        CacheNeeds { block_bytes: block, block_size: block_size.max(1) as u32, state_bytes: state }
    }

    /// Bytes for each position, over a whole block.
    pub fn per_token(&self) -> f64 {
        self.block_bytes as f64 / self.block_size.max(1) as f64
    }
}

/// What reading a prompt alone takes beyond the weights, as a batcher with these options reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadNeeds {
    pub cache: CacheNeeds,
    /// The blocks the pools start with ([`BatcherOptions::blocks`](mlx_rt::serve::BatcherOptions))
    pub blocks: u32,
    /// The blocks between two snapshots of the state inside a prompt
    /// ([`BatcherOptions::snapshot_every`](mlx_rt::serve::BatcherOptions)); `None` for one at the
    /// prompt's end only
    pub snapshot_every: Option<u32>,
    /// The most bytes of snapshots kept (the lower of
    /// [`BatcherOptions::snapshot_limit`](mlx_rt::serve::BatcherOptions) and
    /// [`BatcherOptions::cache_limit`](mlx_rt::serve::BatcherOptions) where they are set); `None`
    /// for all of them
    pub snapshot_limit: Option<u64>,
    pub step: StepNeed,
    /// The bound on MLX's cache of free buffers while a step reads prompts
    /// ([`BatcherOptions::prompt_mlx_cache`](mlx_rt::serve::BatcherOptions), or a lower limit
    /// the program set for every step); `None` for no bound, where the cache is taken to hold
    /// as much again as the step takes
    pub mlx_cache: Option<u64>,
    /// What the process holds that is no array ([`PROCESS_OVERHEAD`])
    pub overhead: u64,
}

impl ReadNeeds {
    /// For a model whose cache keeps `cache` and whose steps take `step`, with the batcher's
    /// defaults: pools of 256 blocks to start with, a snapshot every 16 blocks and all of them
    /// kept, no bound on MLX's cache.
    pub fn new(cache: CacheNeeds, step: StepNeed) -> ReadNeeds {
        ReadNeeds {
            cache,
            blocks: 256,
            snapshot_every: Some(16),
            snapshot_limit: None,
            step,
            mlx_cache: None,
            overhead: PROCESS_OVERHEAD,
        }
    }

    /// The bytes of the pools once a sequence of `tokens` positions is in them: they grow from
    /// [`ReadNeeds::blocks`] by a quarter at a time, to a multiple of 16 blocks, so they hold up
    /// to a quarter more than the sequence needs.
    pub fn pool_bytes(&self, tokens: usize) -> u64 {
        // the block the next piece starts is taken with the last one read
        let needed = (tokens as u64).div_ceil(self.cache.block_size as u64) + 1;
        let mut capacity = (self.blocks as u64).max(16);
        while capacity < needed {
            capacity = (capacity + capacity / 4).div_ceil(16) * 16;
        }
        capacity * self.cache.block_bytes + self.cache.state_bytes
    }

    /// The bytes of the snapshots of the state kept along a prompt of `tokens` tokens.
    pub fn snapshot_bytes(&self, tokens: usize) -> u64 {
        let blocks = tokens as u64 / self.cache.block_size as u64;
        // one at the prompt's last full block, and one every so many blocks before it
        let count = match self.snapshot_every {
            Some(every) => blocks / every.max(1) as u64 + u64::from(blocks % every.max(1) as u64 != 0),
            None => u64::from(blocks > 0),
        };
        // no more of them than the limit holds whole
        let count = match (self.snapshot_limit, self.cache.state_bytes) {
            (Some(limit), state) if state > 0 => count.min(limit / state),
            _ => count,
        };
        count * self.cache.state_bytes
    }

    /// The peak of the process's memory while a prompt of `prompt` tokens is read alone in pieces
    /// of `piece` tokens by a model that holds `loaded`, by part. The step counted is the last
    /// whole piece's, which attends to the longest context.
    pub fn peak(&self, loaded: &LoadEstimate, prompt: usize, piece: usize) -> Peak {
        let piece = piece.clamp(1, prompt.max(1));
        let step = self.step.bytes(piece, prompt);
        Peak {
            weights: process_bytes(loaded),
            cache: self.pool_bytes(prompt).saturating_add(self.snapshot_bytes(prompt)),
            step,
            buffers: self.mlx_cache.map_or(step, |bound| bound.min(step)),
            overhead: self.overhead,
        }
    }

    /// The longest piece, of `pieces`, with which a prompt of `prompt` tokens is predicted to
    /// stay within `budget` bytes of process memory, and the peak predicted with it; or that
    /// none fits, with the peak of the shortest.
    pub fn fit(&self, loaded: &LoadEstimate, prompt: usize, budget: u64, pieces: Pieces) -> Fit {
        let step = pieces.multiple.max(1);
        let least = pieces.min.max(1).div_ceil(step) * step;
        let mut piece = (pieces.max.max(least) / step) * step;
        // the peak grows with the piece: from the longest down
        while piece > least && self.peak(loaded, prompt, piece).total() > budget {
            piece -= step;
        }
        let peak = self.peak(loaded, prompt, piece);
        match peak.total() <= budget {
            true => Fit::Fits { piece, peak },
            false => Fit::TooLong { peak },
        }
    }
}

/// The pieces [`ReadNeeds::fit`] chooses among: the multiples of `multiple` from `min` to `max`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pieces {
    pub min: usize,
    pub max: usize,
    pub multiple: usize,
}

impl Default for Pieces {
    /// From 128 to 2,048 tokens, as a batcher's steps by time are
    /// ([`ChunkSize::Target`](mlx_rt::ChunkSize)), in multiples of 64.
    fn default() -> Pieces {
        Pieces { min: 128, max: 2048, multiple: 64 }
    }
}

/// The predicted peak of the process's memory while a prompt is read, by part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Peak {
    /// The weights in the process's memory ([`process_bytes`])
    pub weights: u64,
    /// The pools of the cache and the snapshots of the state
    pub cache: u64,
    /// What the step takes while it runs
    pub step: u64,
    /// MLX's cache of free buffers during the step
    pub buffers: u64,
    /// What the process holds that is no array
    pub overhead: u64,
}

impl Peak {
    pub fn total(&self) -> u64 {
        [self.weights, self.cache, self.step, self.buffers, self.overhead]
            .into_iter()
            .fold(0, |sum, bytes: u64| sum.saturating_add(bytes))
    }
}

/// What [`ReadNeeds::fit`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// The prompt is predicted to fit read in pieces of `piece` tokens, the longest that do
    Fits { piece: usize, peak: Peak },
    /// The prompt is not predicted to fit even in the shortest pieces, whose peak this is
    TooLong { peak: Peak },
}

/// The bytes of weights the system counts as memory of the process once the model has been
/// used: those in memory ([`LoadEstimate::resident_bytes`]) and what is kept of a table read by
/// row, whose row cache is the process's. Not what is kept of experts left in files: the pages
/// of the experts in use are the system's copy of the files, which it keeps in memory without
/// counting them to the process.
pub fn process_bytes(loaded: &LoadEstimate) -> u64 {
    let kept: u64 = loaded
        .parts
        .iter()
        .map(|part| match (part.kind, part.held) {
            (PartKind::Experts, _) => 0,
            (_, Held::Files { kept }) => kept.min(part.bytes),
            _ => 0,
        })
        .sum();
    loaded.resident_bytes().saturating_add(kept)
}

#[cfg(test)]
mod tests {
    use mlx_rt::Dtype;

    use super::*;
    use crate::estimate::Part;

    fn loaded() -> LoadEstimate {
        let mut loaded = LoadEstimate::new("test", 20_000_000_000);
        loaded.add(Part::new(PartKind::Model, Held::Memory, 10, 3_000_000_000));
        loaded.add(Part::new(PartKind::RowTable, Held::Files { kept: 200_000_000 }, 3, 2_000_000_000));
        loaded.add(Part::new(PartKind::Experts, Held::Files { kept: 4_000_000_000 }, 80, 12_000_000_000));
        loaded
    }

    fn needs() -> ReadNeeds {
        let layers = [
            LayerCache::Attention { kv_heads: 2, head_dim: 256, dtype: Dtype::Bfloat16, window: None },
            LayerCache::Rows { shape: vec![64], dtype: Dtype::Bfloat16, every: 16 },
            LayerCache::State { shapes: vec![vec![1000], vec![24]], dtype: Dtype::Float32 },
            LayerCache::None,
        ];
        let step = StepNeed { fixed: 64_000_000, per_token: 1_000_000, per_token_context: 4.0 };
        ReadNeeds::new(CacheNeeds::of(&layers, 32), step)
    }

    #[test]
    fn the_cache_of_a_models_layers() {
        let cache = needs().cache;
        // keys and values of 2 heads of 256 in 2 bytes, 32 positions; 2 rows of 64 in 2 bytes
        assert_eq!(cache.block_bytes, 2 * 2 * 256 * 32 * 2 + 2 * 64 * 2);
        assert_eq!(cache.state_bytes, 1024 * 4);
        assert_eq!(cache.per_token(), cache.block_bytes as f64 / 32.0);
    }

    #[test]
    fn the_pools_grow_by_a_quarter_and_the_snapshots_with_the_prompt() {
        let mut needs = needs();
        let block = needs.cache.block_bytes;
        // up to the 256 blocks the pools start with, less the block the next piece starts
        assert_eq!(needs.pool_bytes(100), 256 * block + 4096);
        assert_eq!(needs.pool_bytes(255 * 32), 256 * block + 4096);
        // then 320, 400, 512, 640
        assert_eq!(needs.pool_bytes(256 * 32), 320 * block + 4096);
        assert_eq!(needs.pool_bytes(20_000), 640 * block + 4096);
        // a snapshot every 16 blocks and one at the end
        assert_eq!(needs.snapshot_bytes(31), 0);
        assert_eq!(needs.snapshot_bytes(16 * 32), 4096);
        assert_eq!(needs.snapshot_bytes(20_000), 40 * 4096);
        needs.snapshot_limit = Some(10_000);
        assert_eq!(needs.snapshot_bytes(20_000), 2 * 4096);
        needs.snapshot_every = None;
        assert_eq!(needs.snapshot_bytes(20_000), 4096);
    }

    #[test]
    fn the_peak_by_part_and_the_longest_piece_that_fits() {
        let (loaded, mut needs) = (loaded(), needs());
        // the experts kept are not the process's memory; the table's row cache is
        assert_eq!(process_bytes(&loaded), 3_200_000_000);
        let peak = needs.peak(&loaded, 20_000, 1024);
        assert_eq!(peak.weights, 3_200_000_000);
        assert_eq!(peak.cache, needs.pool_bytes(20_000) + needs.snapshot_bytes(20_000));
        assert_eq!(peak.step, 64_000_000 + 1024 * 1_000_000 + 4 * 1024 * 20_000);
        // without a bound, MLX's cache as much again; with one, no more than it
        assert_eq!(peak.buffers, peak.step);
        assert_eq!(peak.total(), peak.weights + peak.cache + 2 * peak.step + PROCESS_OVERHEAD);
        needs.mlx_cache = Some(64 << 20);
        let bounded = needs.peak(&loaded, 20_000, 1024);
        assert_eq!(bounded.buffers, 64 << 20);
        assert_eq!(bounded.total(), peak.total() - peak.step + (64 << 20));
        // a piece longer than the prompt is the prompt
        assert_eq!(needs.peak(&loaded, 100, 1024), needs.peak(&loaded, 100, 100));

        // the longest piece under a budget: the peak grows with the piece
        let pieces = Pieces::default();
        let all = needs.peak(&loaded, 20_000, 2048).total();
        assert_eq!(
            needs.fit(&loaded, 20_000, all, pieces),
            Fit::Fits { piece: 2048, peak: needs.peak(&loaded, 20_000, 2048) }
        );
        let Fit::Fits { piece, peak } = needs.fit(&loaded, 20_000, all - 1, pieces) else { panic!("fits") };
        assert_eq!((piece, peak), (1984, needs.peak(&loaded, 20_000, 1984)));
        let Fit::Fits { piece, peak } = needs.fit(&loaded, 20_000, bounded.total(), pieces) else { panic!("fits") };
        assert_eq!(piece, 1024);
        assert!(peak.total() <= bounded.total() && needs.peak(&loaded, 20_000, 1088).total() > bounded.total());
        // not even the shortest
        let least = needs.peak(&loaded, 20_000, 128);
        assert_eq!(needs.fit(&loaded, 20_000, least.total(), pieces), Fit::Fits { piece: 128, peak: least });
        assert_eq!(needs.fit(&loaded, 20_000, least.total() - 1, pieces), Fit::TooLong { peak: least });
        // pieces of one length
        let one = Pieces { min: 512, max: 512, multiple: 1 };
        assert!(matches!(needs.fit(&loaded, 20_000, all, one), Fit::Fits { piece: 512, .. }));
    }

    #[test]
    fn a_step_need_from_one_measured_step() {
        let need = StepNeed::measured(1024, 1_500_000_000);
        assert_eq!(need.bytes(1024, 0), 1_500_000_256);
        assert_eq!(need.bytes(512, 80_000), 750_000_128);
        let wider = StepNeed { fixed: 100, per_token: 1000, per_token_context: 2.0 }.with_margin(30);
        assert_eq!(wider, StepNeed { fixed: 130, per_token: 1300, per_token_context: 2.6 });
    }
}
