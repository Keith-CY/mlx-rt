//! MLX for people who build inference engines.
//!
//! This first cut has the foundations the rest stands on:
//!
//! - [`Array`]: a handle whose GPU memory is released when the value is dropped. `Clone` shares the
//!   same data and only counts a reference.
//! - Errors as values: MLX reports failures through a C++ exception that mlx-c turns into a callback.
//!   The callback installed here records the message for the calling thread, and every operation
//!   returns [`Result`]; nothing aborts the process.
//! - One thread: MLX keeps its stream and encoder state per thread and an array must be used on the
//!   thread that built it, so [`Array`] is neither `Send` nor `Sync`.
mod array;
mod error;

pub use array::{Array, Dtype};
pub use error::{Error, Result};
