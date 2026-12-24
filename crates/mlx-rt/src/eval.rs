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
    probe::mark(b'e');
    let out = check(unsafe { sys::mlx_eval(list.raw) });
    probe::mark(b'E');
    out
}

/// Starts the computation behind `arrays` and returns without waiting for the GPU. Reading one of
/// them, or evaluating it, waits for the result. An engine uses this to start the next decode step
/// while it handles the token of the current one.
pub fn async_eval(arrays: &[&Array]) -> Result<()> {
    let list = ArrayList::of(arrays);
    probe::mark(b'a');
    let out = check(unsafe { sys::mlx_async_eval(list.raw) });
    probe::mark(b'A');
    out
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

/// Probe only: timestamps of evaluations and of marks set by callers, written to the file named
/// by `MLX_RT_PROBE_LOG` as lines of `nanoseconds kind`.
#[doc(hidden)]
pub mod probe {
    use std::io::Write;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    struct Log {
        start: Instant,
        file: std::io::BufWriter<std::fs::File>,
        flushed: Instant,
    }

    fn log() -> Option<&'static Mutex<Log>> {
        static LOG: OnceLock<Option<Mutex<Log>>> = OnceLock::new();
        LOG.get_or_init(|| {
            let path = std::env::var_os("MLX_RT_PROBE_LOG")?;
            let file = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(path).ok()?);
            Some(Mutex::new(Log { start: Instant::now(), file, flushed: Instant::now() }))
        })
        .as_ref()
    }

    /// Whether the log is on.
    pub fn on() -> bool {
        log().is_some()
    }

    /// One event of `kind` now.
    pub fn mark(kind: u8) {
        mark_with(kind, 0)
    }

    /// One event of `kind` now, with a number.
    pub fn mark_with(kind: u8, extra: u64) {
        let Some(log) = log() else { return };
        let now = Instant::now();
        let mut log = log.lock().unwrap();
        let at = (now - log.start).as_nanos() as u64;
        let _ = writeln!(log.file, "{at} {} {extra}", kind as char);
        // flushed at the marks between steps, at most twice a second
        if kind == b's' && (now - log.flushed).as_millis() > 500 {
            let _ = log.file.flush();
            log.flushed = now;
        }
    }

    /// Writes what is buffered.
    pub fn flush() {
        if let Some(log) = log() {
            let _ = log.lock().unwrap().file.flush();
        }
    }
}
