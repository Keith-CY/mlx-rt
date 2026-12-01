//! Running the computation of several arrays at once.
//!
//! A forward pass leaves a graph behind every array it returns and nothing has run yet. An engine
//! evaluates what it keeps, the logits and the KV cache, after each prefill chunk and each decode
//! step; until then the intermediates of the step stay alive as nodes of that graph.
use mlx_rt_sys as sys;

use crate::array::{Array, Stream};
use crate::error::{check, install_handler, Result};
use crate::shape::ArrayList;

/// Runs the computation behind every one of `arrays` in one pass and waits for it. What they have
/// in common is computed once.
pub fn eval_all(arrays: &[&Array]) -> Result<()> {
    let list = ArrayList::of(arrays);
    check(unsafe { sys::mlx_eval(list.raw) })
}

/// Starts the computation behind `arrays` and returns without waiting for the GPU. Reading one of
/// them, or evaluating it, waits for the result. An engine uses this to start the next decode step
/// while it handles the token of the current one.
pub fn async_eval(arrays: &[&Array]) -> Result<()> {
    let list = ArrayList::of(arrays);
    check(unsafe { sys::mlx_async_eval(list.raw) })
}

/// Waits until the GPU has finished everything this thread has started, and MLX has let go of
/// what that work was holding.
///
/// [`eval_all`] and the reads return as soon as the results are there. The buffers the work read,
/// and its temporaries, are released a moment later and from another thread: MLX keeps them until
/// Metal reports the command buffer they were used in as complete, and Metal reports that on a
/// thread of its own. Until then they count as active memory, also when their arrays have been
/// dropped. So [`memory::active`] read right after a computation can be higher, by the size of
/// what the computation used, than the same read a moment later.
///
/// An engine calls this before it reads the counters to decide something, such as whether a model
/// has gone before the next one is loaded. Between decode steps it has no use. A [`Worker`] that
/// has stopped has done it: MLX synchronizes a thread's work when the thread ends.
///
/// [`memory::active`]: crate::memory::active
/// [`Worker`]: crate::Worker
pub fn synchronize() -> Result<()> {
    install_handler();
    let stream = Stream::default_gpu();
    check(unsafe { sys::mlx_synchronize(stream.raw) })
}
