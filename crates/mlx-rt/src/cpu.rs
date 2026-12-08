//! Operations on the CPU instead of the GPU.
//!
//! Every thread has two streams of MLX's: the GPU stream, which every operation of this library
//! is built on, and a CPU stream. [`on_cpu`] has the operations a closure builds go to the CPU
//! stream instead, as `with mx.stream(mx.cpu):` does in Python. It is for a step's small
//! host-side work (a few numbers that are not worth a round trip to the GPU), for float64, which
//! MLX computes only there, and for comparing the two backends. The decompositions of
//! [`crate::linalg`], which MLX has only on the CPU, go there by themselves.
//!
//! The choice is per thread and per closure: nothing is process-wide, another thread is not
//! affected, and a [`Worker`](crate::Worker) starts every step on the GPU stream, also a step let
//! in at a yield point of one that is inside [`on_cpu`].
//!
//! An array built on one stream can be used by an operation on the other: MLX waits for the
//! stream that computes it. It is only where the operation runs that differs, and, in the last
//! places, what it gives.
//!
//! This needs MLX's CPU backend, the `cpu` cargo feature (on by default). Without it [`on_cpu`]
//! is an error before the closure runs, and [`available`] is false.
use std::cell::Cell;

use crate::error::{Error, Result};

thread_local! {
    /// Whether the calling thread is inside [`on_cpu`].
    static SCOPED: Cell<bool> = const { Cell::new(false) };
}

/// Sets the calling thread's choice of stream and puts the earlier one back on drop, also when
/// the closure panics.
struct Scope(bool);

impl Scope {
    fn enter(cpu: bool) -> Scope {
        Scope(SCOPED.with(|scoped| scoped.replace(cpu)))
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        SCOPED.with(|scoped| scoped.set(self.0));
    }
}

/// Whether the calling thread builds its operations on its CPU stream.
pub(crate) fn scoped() -> bool {
    SCOPED.with(|scoped| scoped.get())
}

/// Runs `work` as outside of any [`on_cpu`]: what a worker's step starts as.
pub(crate) fn on_gpu<R>(work: impl FnOnce() -> R) -> R {
    let _scope = Scope::enter(false);
    work()
}

/// Whether this build has MLX's CPU backend (the `cpu` cargo feature), which [`on_cpu`] and the
/// decompositions of [`crate::linalg`] need.
pub const fn available() -> bool {
    cfg!(feature = "cpu")
}

/// The error of asking for the CPU in a build without MLX's CPU backend; `what` is what asked.
pub(crate) fn require(what: &str) -> Result<()> {
    match available() {
        true => Ok(()),
        false => Err(Error::new(format!(
            "{what} runs on MLX's CPU backend, which this build leaves out (the `cpu` cargo feature of mlx-rt)"
        ))),
    }
}

/// Runs `work` with the operations it builds on the calling thread's CPU stream instead of its
/// GPU stream, and returns what it returns.
///
/// What decides is where an operation is built, not where its result is evaluated: an array
/// built inside and evaluated after the closure has returned is still computed on the CPU. The
/// arrays that go in and come out are ordinary arrays, to be used on either side. Calls nest.
///
/// A [`Compiled`](crate::Compiled) function keeps the streams it was traced with, and custom
/// Metal kernels run on the GPU wherever they are called.
///
/// ```
/// use mlx_rt::{on_cpu, Array, Dtype};
///
/// # if mlx_rt::cpu::available() {
/// // float64 is computed on the CPU only
/// let x = Array::from_slice(&[1.0f64, 1e-12], &[2]).unwrap();
/// let sum = on_cpu(|| x.sum(None, false)).unwrap();
/// assert_eq!(sum.dtype(), Some(Dtype::Float64));
/// assert_eq!(sum.item::<f64>().unwrap(), 1.0 + 1e-12);
/// # }
/// ```
pub fn on_cpu<R>(work: impl FnOnce() -> Result<R>) -> Result<R> {
    require("on_cpu")?;
    crate::error::install_handler();
    let _scope = Scope::enter(true);
    work()
}
