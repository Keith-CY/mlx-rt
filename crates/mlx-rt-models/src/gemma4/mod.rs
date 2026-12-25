//! Gemma 4 on top of `mlx-rt`, served by the library's batcher (`model_type` `gemma4` or
//! `gemma4_text`). The `gemma4` feature.
//!
//! - [`model`]: the text model (with its mixture of experts), read through the batcher's paged
//!   cache, and loading the weights, quantized or plain.
//! - [`vision`]: the vision tower, an image's pixels in, the embeddings of its soft tokens out.
//! - [`image`]: image files decoded and prepared for the tower as mlx-vlm prepares them.
//! - [`served`]: the model as the batcher takes it.
//! - [`load()`]: the loader of the [`Registry`](crate::Registry), with the vision tower;
//!   [`estimate()`]: what it holds, told from the headers of the files.
pub mod image;
mod load;
pub mod model;
pub mod served;
pub mod vision;

pub use load::{estimate, load, MODEL_TYPES};
