//! Arrays over memory that MLX does not own.
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};

use mlx_rt_sys as sys;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{check, install_handler, Result};

/// What is called once MLX no longer needs memory it was given.
type Release = Box<dyn FnOnce() + Send>;

/// Called by the runtime layer exactly once, on whatever thread lets go of the memory last.
unsafe extern "C" fn release_external(payload: *mut c_void) {
    let release = Box::from_raw(payload.cast::<Release>());
    let _ = catch_unwind(AssertUnwindSafe(move || release()));
}

impl Array {
    /// An array of `shape` and `dtype` over `length` bytes at `data`, memory the caller owns, and
    /// whether MLX copied it (`true`) or took it as it is (`false`).
    ///
    /// MLX takes the memory without a copy when Metal accepts it for a buffer without a copy
    /// (`newBufferWithBytesNoCopy`): `data` must start on a page boundary (16 KiB on Apple
    /// silicon), and Apple documents `length` as a whole number of pages. Otherwise MLX copies the
    /// values into memory of its own, and says so here, where mlx-c's
    /// `mlx_array_new_data_managed` does not. MLX never writes into memory it was given this way.
    ///
    /// `release` is called exactly once: without a copy, when MLX no longer needs the memory,
    /// which is after the last array using it is gone *and* the GPU work that read it has
    /// completed, possibly on a thread of Metal's; after a copy, or if this fails, before this
    /// returns. It must not call MLX.
    ///
    /// # Safety
    ///
    /// `data` must point to `length` bytes that stay valid, and are not changed while an array
    /// reads them, until `release` is called. `length` must be at least the array's size in bytes.
    pub unsafe fn from_external(
        data: *mut u8,
        length: usize,
        shape: &[i32],
        dtype: Dtype,
        release: impl FnOnce() + Send + 'static,
    ) -> Result<(Array, bool)> {
        install_handler();
        let release: Release = Box::new(release);
        let payload = Box::into_raw(Box::new(release));
        let mut out = Array::empty();
        let mut copied = false;
        check(sys::mlx_rt_array_new_external(
            &mut out.raw,
            &mut copied,
            data.cast(),
            length,
            shape.as_ptr(),
            shape.len() as i32,
            dtype.raw(),
            payload.cast(),
            Some(release_external),
        ))?;
        Ok((out, copied))
    }
}

/// The page size of the virtual memory: what [`Array::from_external`] needs memory aligned to.
pub fn page_size() -> usize {
    unsafe { sys::mlx_rt_page_size() }
}
