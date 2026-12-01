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
//! attention, normalizations and rotary position encoding; [`quantized_matmul`] multiplies by
//! packed weights; [`load_safetensors`] reads weights; [`random`] draws samples.
mod array;
mod dtype;
mod error;
pub mod fast;
mod io;
pub mod memory;
mod ops;
mod quant;
pub mod random;
mod shape;

pub use array::Array;
pub use dtype::{Dtype, Element};
pub use io::{load_safetensors, save_safetensors, version};
pub use ops::{einsum, where_};
pub use quant::{dequantize, quantize, quantized_matmul, Quantization};
pub use shape::{concatenate, stack};
pub use error::{Error, Result};
