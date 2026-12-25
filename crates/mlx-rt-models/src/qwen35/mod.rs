//! Qwen3.5, the text model (`model_type` `qwen3_5` or `qwen3_5_text`; the vision tower of a
//! checkpoint that has one is not loaded). The `qwen35` feature.
//!
//! - [`model`]: the forward pass with its cache, and loading the weights, quantized or plain.
//! - [`delta_kernel`]: the gated delta recurrence with mlx-lm's own Metal kernels.
//! - [`conv_step`]: one decoding step of the gated delta layers' convolution as one kernel.
//! - [`served`]: the model served to many sequences at once by the library's batcher.
//! - [`load()`]: the loader of the [`Registry`](crate::Registry), with the adapters asked for;
//!   [`estimate()`]: what it holds, told from the headers of the files.
pub mod conv_step;
pub mod delta_kernel;
mod load;
pub mod model;
pub mod served;

pub use load::{estimate, load, MODEL_TYPES};
