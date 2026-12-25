//! Language models written against [`mlx_rt`], to depend on rather than copy: each architecture
//! with its weights read from a checkpoint in MLX's format, its forward pass over the batcher's
//! paged cache ([`mlx_rt::serve`]), and checks against mlx-lm and mlx-vlm in this crate's tests.
//! One of them is an encoder, which the batcher does not run: texts and images in, vectors out.
//! One hears: sound in, text out.
//!
//! The architectures, one cargo feature each, all on by default:
//!
//! - [`qwen35`] (feature `qwen35`): Qwen3.5, the text model, with adapters (LoRA, DoRA).
//! - [`gemma4`] (feature `gemma4`): Gemma 4, the text model with its mixture of experts and its
//!   vision tower.
//! - [`qwen4`] (feature `qwen4`, which turns `qwen35` on for its gated delta layers): Qwen4, the
//!   text model, with its n-gram table read from the checkpoint's files by row, and its vision
//!   tower.
//! - [`embedding_gemma2`] (feature `embedding_gemma2`, which turns `gemma4` on for its vision
//!   tower): EmbeddingGemma 2, the encoder of texts and images. Not a model of the registry
//!   below, which answers its `model_type` with an error that says so.
//!
//! - [`qwen3_asr`] (feature `qwen3_asr`): Qwen3-ASR, speech to text: log-mel features, an audio
//!   tower whose rows are a request's media, and a Qwen3 text decoder that the batcher runs. The
//!   registry loads the decoder; [`qwen3_asr::open`] gives the tower with it.
//!
//! [`wav`], with every feature set: a WAV file's bytes to samples of one channel at the rate an
//! audio model hears at, which is what their feature extractors take.
//!
//! An engine that ships some of them compiles only those:
//!
//! ```toml
//! mlx-rt-models = { version = "0.1", default-features = false, features = ["qwen35"] }
//! ```
//!
//! # The registry
//!
//! A checkpoint's `config.json` names its architecture in `model_type`. A [`Registry`] maps each
//! `model_type` to a [`Loader`], a function that builds the model of a [`Checkpoint`]: what the
//! batcher runs ([`AnyModel`]), the vision tower if there is one ([`Vision`]), and the adapters
//! asked for in the [`LoadOptions`]. [`Registry::builtin`] has the architectures compiled in, by
//! every `model_type` each reads ([`qwen35::MODEL_TYPES`], [`gemma4::MODEL_TYPES`], [`qwen4::MODEL_TYPES`],
//! [`qwen3_asr::MODEL_TYPES`]);
//! [`Registry::load`] opens a checkpoint and calls the loader of its `model_type`. Loading
//! happens on the thread that is to hold the model's arrays, the batcher's [`mlx_rt::Worker`].
//!
//! An architecture of another crate is one more entry, added by the program that builds the
//! registry: [`Registry::register`] makes a loader the one for a `model_type`, a new one or one
//! of this crate's, which it then replaces. Nothing registers itself; a registry has what its
//! program put in it, so two registries in one program can differ.
//!
//! ```no_run
//! use mlx_rt::serve::{Batch, BatchModel, CacheView, LayerCache};
//! use mlx_rt::{Array, Cx, Result};
//! use mlx_rt_models::{Checkpoint, LoadOptions, Loaded, Registry};
//!
//! /// A model of another architecture, as the batcher takes it.
//! struct Mine;
//!
//! impl BatchModel for Mine {
//!     fn layers(&self) -> Vec<LayerCache> {
//!         unimplemented!()
//!     }
//!     fn fingerprint(&self) -> [u8; 16] {
//!         unimplemented!()
//!     }
//!     fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
//!         unimplemented!()
//!     }
//! }
//!
//! /// Reads the configuration and takes the weights from `checkpoint.params`.
//! fn load_mine(checkpoint: Checkpoint, _options: &LoadOptions) -> Result<Loaded> {
//!     checkpoint.params.finish()?;
//!     Ok(Loaded::new(Mine))
//! }
//!
//! let mut registry = Registry::builtin();
//! registry.register("mine", load_mine);
//! // on the worker: a checkpoint of `"model_type": "mine"` by the loader above, a Qwen3.5 or
//! // Gemma 4 checkpoint by this crate's
//! let loaded = registry.load("model-directory", &LoadOptions::default())?;
//! # Ok::<(), mlx_rt::Error>(())
//! ```
//!
//! # Before loading
//!
//! What a checkpoint takes once loaded can be told from the headers of its files, without
//! reading a weight: [`Registry::estimate`] gives the bytes of weights in memory, those left in
//! the files and read when used, and those unread ([`LoadEstimate`]), and refuses a checkpoint
//! its loader would not read ([`CheckError`]). See [`estimate`].
//!
//! ```no_run
//! use mlx_rt_models::{LoadOptions, Registry};
//!
//! let estimate = Registry::builtin().estimate("model-directory", &LoadOptions::default())?;
//! println!("{estimate}");
//! // the weights, with what a table or experts left in files keep in memory at most
//! let weights = estimate.held_bytes();
//! # let _ = weights;
//! # Ok::<(), mlx_rt_models::CheckError>(())
//! ```
#[cfg(feature = "embedding_gemma2")]
pub mod embedding_gemma2;
pub mod estimate;
pub mod fit;
#[cfg(any(feature = "embedding_gemma2", feature = "qwen3_asr"))]
mod fourier;
#[cfg(feature = "gemma4")]
pub mod gemma4;
#[cfg(any(feature = "gemma4", feature = "qwen4"))]
pub mod image;
#[cfg(feature = "qwen4")]
mod packed_rows;
pub mod profile;
#[cfg(feature = "qwen35")]
pub mod qwen35;
#[cfg(feature = "qwen3_asr")]
pub mod qwen3_asr;
#[cfg(feature = "qwen4")]
pub mod qwen4;
mod registry;
pub mod wav;

pub use estimate::{CheckError, CheckpointFiles, Held, LoadEstimate, Part, PartKind, StoredArray};
pub use registry::{
    AnyModel, Checkpoint, Estimator, ImageEncoder, ImageReader, ImageTokens, LoadOptions, Loaded, Loader, NamedAdapter,
    PreparedImage, Registry, Vision,
};
