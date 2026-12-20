//! EmbeddingGemma 2 on top of `mlx-rt` (`model_type` `embedding_gemma2`): an encoder, a text, an
//! image or a sound in, one normalized vector out. The `embedding_gemma2` feature, which turns
//! `gemma4` on for the vision tower and for reading image files.
//!
//! - [`model`]: the text encoder, its configuration, and the vectors of texts, images and sounds.
//! - The image tower is Gemma 4's ([`crate::gemma4::vision`]), and so is the preparation of an
//!   image file ([`crate::gemma4::image`]).
//! - [`audio`]: the audio tower, and [`features`]: the log-mel features it reads, made on the
//!   host from 16 kHz samples. Reading sound files and resampling are the program's.
//! - [`load()`]: what the [`Registry`](crate::Registry) has for the `model_type`, an error that
//!   says the model is an encoder. An encoder has no scores for the batcher to sample from and
//!   keeps nothing between calls, so it is not a [`BatchModel`](mlx_rt::serve::BatchModel):
//!   [`Model::open`] builds it, on the thread that is to hold its arrays, and
//!   [`Model::embed_tokens`], [`Model::embed_image`] and [`Model::embed_audio`] are called there,
//!   each call a step of a task on a [`Worker`](mlx_rt::Worker).
//!
//! [`Model::open`] builds the vision tower and leaves the audio tower's weights in the files;
//! [`Model::open_with`] takes which towers to build ([`Towers`]).
//!
//! ```no_run
//! use mlx_rt::{Priority, Step, Worker};
//! use mlx_rt_models::embedding_gemma2::features::Extractor;
//! use mlx_rt_models::embedding_gemma2::{Model, Towers};
//! use mlx_rt_models::gemma4::image;
//!
//! let worker = Worker::spawn("embeddings")?;
//! let model = worker.own(|| Model::open_with("model-directory", Towers::ALL))?;
//!
//! // token ids as the checkpoint's tokenizer gives them, with its first and last tokens
//! let texts: Vec<Vec<u32>> = vec![vec![2, 23391, 1902, 1], vec![2, 236746, 1]];
//! let embedder = model.clone();
//! let vectors: Vec<f32> = worker
//!     .spawn_task(Priority::Normal, move |cx| {
//!         let rows: Vec<&[u32]> = texts.iter().map(Vec::as_slice).collect();
//!         // [texts, 768], each row of length one
//!         let vectors = cx.with(&embedder, |model| model.embed_tokens(&rows))?;
//!         Ok(Step::Done(vectors.to_vec_f32()?))
//!     })
//!     .wait()?;
//!
//! // an image file, decoded and resized on any thread, then through the tower on the worker
//! let options = worker.run_with(&model, |model| model.image_options(280))?;
//! let prepared = image::prepare(&image::decode(&std::fs::read("photo.jpg")?)?, &options)?;
//! let vector: Vec<f32> = worker.run_with(&model, move |model| model.embed_image(&prepared)?.to_vec_f32())?;
//!
//! // a sound: 16 kHz samples in -1 to 1, their features on any thread, then the tower
//! let samples: Vec<f32> = vec![0.0; 16000];
//! let extractor = Extractor::new(&worker.run_with(&model, |model| model.feature_options())?)?;
//! let features = extractor.log_mel(&samples)?;
//! let heard: Vec<f32> = worker.run_with(&model, move |model| model.embed_audio(&features)?.to_vec_f32())?;
//! # let _ = (vectors, vector, heard);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
pub mod audio;
pub mod features;
pub mod model;

use mlx_rt::{Error, Result};

pub use audio::{Audio, AudioConfig};
pub use model::{Config, LayerConfig, Model, Towers, IMAGE_BUDGETS};

use crate::{Checkpoint, LoadOptions, Loaded};

/// The `model_type` of the checkpoints [`Model::open`] reads.
pub const MODEL_TYPES: &[&str] = &["embedding_gemma2"];

/// What the [`Registry`](crate::Registry) has for [`MODEL_TYPES`]: an error. The registry's
/// models are the batcher's, which generate; this one is an encoder, built with [`Model::open`]
/// or [`Model::from_checkpoint`].
pub fn load(checkpoint: Checkpoint, _options: &LoadOptions) -> Result<Loaded> {
    Err(Error::new(format!(
        "{}: model_type {} is an encoder, which the batcher does not run: build it with \
         embedding_gemma2::Model::open and call its embed_tokens, embed_image and embed_audio",
        checkpoint.path.display(),
        checkpoint.model_type
    )))
}
