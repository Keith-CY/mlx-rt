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
//! - [`CacheView::attend_selected`] and [`LayerCache::Rows`], for architectures whose queries
//!   read a chosen subset of their sequence's positions: attention over the positions a model
//!   lists per query, and rows of the model's own kept in the blocks beside the keys and values
//!   (what it picks the positions by).
//! - [`Speculation`]: tokens proposed for a decoding sequence by a [`Proposer`] (looked up in
//!   the sequence itself, [`PromptLookup`] and [`CopyLookup`], or made by a smaller model), read
//!   with its last token in one step and accepted as far as they are the tokens the model picks.
//! - [`FrequencyPenalty`]: a penalty on a token for each time it stands among the last tokens of
//!   its sequence, as a [`LogitsHook`] or a part of one.
//! - [`BatchHandle::score`]: the log probabilities of given tokens after a prompt
//!   ([`ScoreRequest`]), without generating: the texts that may follow one prompt are read in the
//!   steps of the other requests, each from the prompt's end.
mod adapt;
mod batcher;
mod blocks;
mod budget;
mod cache;
mod crc;
mod disk;
mod idle;
mod media;
mod name;
mod paged;
mod penalty;
mod sample;
mod selected;
mod speculate;

pub use batcher::{
    BatchHandle, BatchModel, BatchStats, Batcher, BatcherOptions, Canceller, DraftRow, Finish, Generation, HookRow,
    LogitsHook, Media, MediaPlaces, Next, Pick, PromptShare, ProposalStats, Request, ScoreRequest, Scores,
};
pub use budget::{Account, Grant, Level, MemoryBudget, Pressure, PressureWatch, Reclaim};
pub use cache::{
    Attend, Batch, BatchSequence, CacheView, GroupRead, LayerCache, PagedCache, Placement, Selected, SelectedGroups,
    SelectedRead, Span,
};
pub use disk::{BlockCodec, DiskTier, WriteBudget};
pub use idle::{Idle, IdleRun, IdleWork};
pub use media::{MediaCache, MediaCacheStats};
pub(crate) use name::siphash128;
pub use name::{content_hash, BlockName, NameKeys};
pub use paged::{
    paged_attention, paged_attention_kv, supports as paged_supports, supports_packed as paged_supports_packed,
    supports_packed_bits as paged_supports_packed_bits, PagedKv, PagedOptions,
};
pub use penalty::FrequencyPenalty;
pub use sample::Sampling;
pub use selected::{
    layout as selected_group_layout, matrices_available as selected_matrices_available,
    matrices_run as selected_matrices_run, selected_group_attention, supports as selected_groups_supported,
    GroupKernel, GroupLayout, GroupOptions,
};
pub use speculate::{Ask, CopyLookup, ModelProposer, PromptLookup, Proposer, Speculation};
