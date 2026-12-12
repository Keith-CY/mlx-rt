//! Qwen3.5 text generation on top of `mlx-rt`: an example of the engine code the library is for,
//! around the model of `mlx-rt-models`.
//!
//! - [`engine`]: the model on a worker thread, driven from any other.
//! - [`score`]: the loss of every token of a text, read as the server reads a prompt (perplexity).
//! - [`trace`]: the stream after every layer against a recording of the Python reference.
//!
//! The model is `mlx_rt_models::qwen35`, whose modules are here under the paths this crate's
//! programs use: [`model`] (the forward pass with its cache, and loading the weights),
//! [`delta_kernel`] and [`conv_step`] (its kernels), and [`served`] (the model served to many
//! sequences at once by the library's batcher). [`chat`], the tokenizer and the chat format, is
//! `mlx_rt_chat::qwen35`.
pub mod engine;
pub mod score;
pub mod trace;

pub use mlx_rt_chat::qwen35 as chat;
pub use mlx_rt_models::qwen35::{conv_step, delta_kernel, model, served};
