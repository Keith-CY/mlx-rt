//! Qwen3.5 text generation on top of `mlx-rt`: an example of the engine code the library is for.
//!
//! - [`model`]: the forward pass with its cache, and loading the weights, quantized or plain.
//! - [`delta_kernel`]: the gated delta recurrence with mlx-lm's own Metal kernels.
//! - [`conv_step`]: one decoding step of the gated delta layers' convolution as one kernel.
//! - [`chat`]: the tokenizer and the chat format.
//! - [`engine`]: the model on a worker thread, driven from any other.
//! - [`served`]: the model served to many sequences at once by the library's batcher.
//! - [`score`]: the loss of every token of a text, read as the server reads a prompt (perplexity).
//! - [`trace`]: the stream after every layer against a recording of the Python reference.
pub mod chat;
pub mod conv_step;
pub mod delta_kernel;
pub mod engine;
pub mod model;
pub mod score;
pub mod served;
pub mod trace;
