//! Gemma 4 on top of `mlx-rt`, served by the library's batcher.
//!
//! - [`model`]: the text model (with its mixture of experts), read through the batcher's paged
//!   cache, and loading the weights, quantized or plain.
//! - [`vision`]: the vision tower, an image's pixels in, the embeddings of its soft tokens out.
//! - [`image`]: image files decoded and prepared for the tower as mlx-vlm prepares them.
//! - [`served`]: the model as the batcher takes it.
pub mod image;
pub mod model;
pub mod served;
pub mod vision;
