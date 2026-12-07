//! Serving many sequences of one model at once: a KV cache in blocks shared between sequences,
//! and attention over it.
//!
//! What an engine needs to serve several clients from one model on one [`Worker`](crate::Worker)
//! without a cache buffer per sequence:
//!
//! - [`PagedCache`]: per attention layer, one pool of keys and one of values made of fixed-size
//!   blocks of positions; a sequence holds a table of block numbers. Blocks are counted, so
//!   sequences with a common prefix share its full blocks; a full block can be named
//!   ([`BlockName`]) by a hash of its parent's name, its tokens and what else decides its contents,
//!   and stays cached under that name after its last sequence lets go of it, until the space is
//!   needed. Layers whose state is per sequence and not per position (recurrent layers,
//!   convolutions) have a pool of slots instead.
//! - [`Batch`]: the tokens of one step, of several sequences, flattened into one list with each
//!   sequence's span, positions and block table, as vLLM lays a step out.
//! - [`CacheView::attend`]: what a model's attention layer calls with its queries, keys and
//!   values. It writes the new keys and values into the blocks and returns the attention of every
//!   token over its own sequence: decoding sequences through [`paged_attention`], a Metal kernel
//!   that reads the blocks through the tables; prompt chunks by gathering their blocks and MLX's
//!   fused attention.
mod batcher;
mod blocks;
mod budget;
mod cache;
mod disk;
mod name;
mod paged;
mod sample;

pub use batcher::{
    BatchHandle, BatchModel, BatchStats, Batcher, BatcherOptions, Finish, Generation, HookRow, LogitsHook, Media,
    PromptShare, Request,
};
pub use budget::{Account, Grant, Level, MemoryBudget, Pressure, PressureWatch, Reclaim};
pub use cache::{Attend, Batch, BatchSequence, CacheView, LayerCache, PagedCache, Span};
pub use disk::{BlockCodec, DiskTier};
pub use name::{BlockName, NameKeys};
pub use paged::{
    paged_attention, paged_attention_kv, supports as paged_supports, supports_packed as paged_supports_packed, PagedKv,
    PagedOptions,
};
pub use sample::Sampling;
