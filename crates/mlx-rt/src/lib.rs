//! MLX for people who build inference engines.
//!
//! The foundations the rest stands on:
//!
//! - [`Array`]: a handle whose GPU memory is released when the value is dropped. `Clone` shares the
//!   same data and only counts a reference.
//! - Errors as values: MLX reports failures through a C++ exception that mlx-c turns into a callback.
//!   The callback installed here records the message for the calling thread, and every operation
//!   returns [`Result`]; nothing aborts the process.
//! - One thread: MLX keeps its stream and encoder state per thread and an array must be used on the
//!   thread that built it, so [`Array`] is neither `Send` nor `Sync`.
//!
//! On top of them, the array operations: element types and conversion, shapes and indexing,
//! element-wise arithmetic, comparisons and reductions. Operations are methods that return
//! [`Result`]. There are no `+` or `*` operators on arrays: an operator has to return an array, and
//! a shape or type mismatch would then have to panic or be hidden.
//!
//! And what a language model's forward pass needs beyond those: [`fast`] has MLX's fused
//! attention, normalizations, rotary position encoding and gated delta rule; [`quantized_matmul`] multiplies by
//! packed weights; [`load_safetensors`] reads weights; [`random`] draws samples.
//!
//! And what an engine is built around: a [`Worker`] is the thread that owns a model's arrays and
//! runs the jobs other threads hand it, with [`Owned`] handles to what stays there between jobs;
//! [`eval_all`] and [`async_eval`] run a step's computation and [`synchronize`] waits for the GPU;
//! [`Compiled`] traces a function once and runs it as fused kernels afterwards; [`memory`] has the
//! allocator's counters and limits.
mod array;
mod compile;
mod dtype;
mod error;
mod eval;
pub mod fast;
mod io;
pub mod memory;
mod ops;
mod quant;
pub mod random;
mod shape;
mod worker;

pub use array::Array;
pub use compile::Compiled;
pub use dtype::{Dtype, Element};
pub use error::{Error, Result};
pub use eval::{async_eval, eval_all, synchronize};
pub use io::{load_safetensors, save_safetensors, version};
pub use ops::{conv1d, einsum, where_};
pub use quant::{dequantize, quantize, quantized_matmul, Quantization};
pub use shape::{concatenate, stack};
pub use worker::{Owned, Ticket, Worker};
