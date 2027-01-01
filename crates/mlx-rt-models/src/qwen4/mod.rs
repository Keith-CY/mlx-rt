//! Qwen4 (`qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`): the text model, served by the library's
//! batcher.
//!
//! - [`config`]: the numbers of `config.json`.
//! - [`model`]: the layers and the forward pass over a batch with a paged cache.
//! - [`hyper`]: the norm and the hyper-connections around every branch.
//! - [`qsa`]: attention over the blocks a scorer selects.
//! - [`places`]: the rotary encoding of attention, on the three axes an image's tokens are placed by.
//! - [`moe`]: the mixture of experts.
//! - [`mapped`]: the experts left in files and read where they lie.
//! - [`mtp`]: the multi-token-prediction head, with which the model proposes tokens.
//! - [`shortlist`]: the tokens the head scores, when it scores fewer than the vocabulary.
//! - [`dflash`]: a draft model of its own files that guesses several tokens from the model's
//!   hidden states.
//! - [`ple`] and [`hash`]: the n-gram layer, whose table stays in the checkpoint's files.
//! - [`served`]: the model as the batcher takes it.
//! - [`vision`]: the vision tower, an image's pixels in, the embeddings of its soft tokens out.
//! - [`image`]: image files decoded and prepared for the tower as mlx-vlm prepares them.
//! - [`load`]: the loader of the [`Registry`](crate::Registry), the layouts of names it reads,
//!   and what it holds of a checkpoint, told from the headers of the files ([`estimate_with`]).
//!
//! The gated delta layers are Qwen3.5's ([`crate::qwen35::model::GatedDelta`]) with a sigmoid
//! output gate. The loader reads the vision tower of a checkpoint that has one, unless it is asked
//! not to, and leaves the multi-token-prediction head in the files unless it is asked for
//! ([`load_with`]). An image's tokens are placed by their rows and columns ([`places`],
//! [`image::grid_places`]); video is not read.
pub mod config;
pub mod dflash;
pub mod experts_coded;
pub mod experts_kernel;
pub mod experts_tiles;
pub mod hash;
pub mod hyper;
pub mod hyper_kernel;
pub mod image;
pub mod load;
pub mod mapped;
pub mod model;
pub mod moe;
pub mod moe_kernel;
pub mod mtp;
pub mod places;
pub mod ple;
pub mod qsa;
pub mod served;
pub mod shortlist;
pub mod vision;

pub use load::{estimate, estimate_with, load, load_with, Options, MODEL_TYPES};

/// What a step that reads a piece of a prompt takes while it runs
/// ([`fit::StepNeed`](crate::fit::StepNeed)), as measured on Qwen4-35B-A3B with its head
/// (`docs/bench.md`): a model of other widths or depths takes other amounts, and measures its own
/// ([`StepNeed::measured`](crate::fit::StepNeed::measured)).
pub const STEP_NEED: crate::fit::StepNeed =
    crate::fit::StepNeed { fixed: 65_000_000, per_token: 980_000, per_token_context: 4.1 };
pub use mapped::ExpertFiles;
pub use ple::{TableOptions, TableUse};
pub use shortlist::{ShortlistStats, ShortlistUse};
