//! Running the computation of several arrays at once.
//!
//! A forward pass leaves a graph behind every array it returns and nothing has run yet. An engine
//! evaluates what it keeps, the logits and the KV cache, after each prefill chunk and each decode
//! step; until then the intermediates of the step stay alive as nodes of that graph.
use mlx_rt_sys as sys;

use crate::array::Array;
use crate::error::{check, Result};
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
