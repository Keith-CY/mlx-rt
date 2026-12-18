//! What MLX's allocator holds, for the whole process.
//!
//! Memory an array used goes back to a cache when the last reference to it ends, to be handed out
//! again; it is not counted as active from then on. The last reference is not always the array's
//! handle: work on the GPU that read or wrote the memory holds it until a moment after the work
//! is done, and lets go from another thread. To read the counters once that has happened, call
//! [`synchronize`](crate::synchronize) first, on the thread that ran the work.
use mlx_rt_sys as sys;

use crate::error::{check, install_handler, Result};
use crate::params::Parameters;
use crate::shape::ArrayList;

fn read(get: unsafe extern "C" fn(*mut usize) -> i32) -> Result<usize> {
    install_handler();
    let mut bytes = 0usize;
    check(unsafe { get(&mut bytes) })?;
    Ok(bytes)
}

/// Bytes held by live arrays, and by GPU work that has only just finished: see
/// [`synchronize`](crate::synchronize).
pub fn active() -> Result<usize> {
    read(sys::mlx_get_active_memory)
}

/// The highest [`active`] has been since the start, or since [`reset_peak`].
pub fn peak() -> Result<usize> {
    read(sys::mlx_get_peak_memory)
}

/// Bytes kept for reuse that no array holds.
pub fn cache() -> Result<usize> {
    read(sys::mlx_get_cache_memory)
}

/// Bytes of the buffers behind the arrays `value` holds: what a model's weights or a KV cache
/// occupy. A buffer that several of the arrays share is counted once, and a buffer is counted
/// whole, also when an array is a view of a part of it. The arrays must have been evaluated; one
/// that has not is an error.
///
/// Unlike the counters of this module this is not a figure for the process. It is exact for the
/// value given. Two values that share buffers each count them, so their sizes add up to more than
/// the two measured together, in one list.
///
/// ```
/// use mlx_rt::{memory, Array};
///
/// let weights = Array::from_f32(&vec![1.0; 1024], &[1024]).unwrap();
/// weights.eval().unwrap();
/// let once = memory::held(&weights).unwrap();
/// assert!(once >= 4096);
/// // the same buffer twice is counted once
/// assert_eq!(memory::held(&[weights.clone(), weights]).unwrap(), once);
/// ```
pub fn held<P: Parameters + ?Sized>(value: &P) -> Result<usize> {
    install_handler();
    let list = ArrayList::of(&value.arrays());
    let mut bytes = 0usize;
    check(unsafe { sys::mlx_get_array_buffer_size(&mut bytes, list.raw) })?;
    Ok(bytes)
}

/// Starts [`peak`] again from zero.
pub fn reset_peak() -> Result<()> {
    install_handler();
    check(unsafe { sys::mlx_reset_peak_memory() })
}

/// Returns the cached memory to the system.
pub fn clear_cache() -> Result<()> {
    install_handler();
    check(unsafe { sys::mlx_clear_cache() })
}

fn swap(set: unsafe extern "C" fn(*mut usize, usize) -> i32, bytes: usize) -> Result<usize> {
    install_handler();
    let mut previous = 0usize;
    check(unsafe { set(&mut previous, bytes) })?;
    Ok(previous)
}

/// How much MLX lets itself hold, in bytes: [`active`] and [`cache`] together.
pub fn limit() -> Result<usize> {
    read(sys::mlx_get_memory_limit)
}

/// Sets [`limit`] and returns what it was. It is a guideline, not a wall: near it MLX gives cached
/// memory back and waits for running work before it allocates more, and an allocation fails only
/// when the system has nothing left. The default is one and a half times the working set the
/// device recommends.
pub fn set_limit(bytes: usize) -> Result<usize> {
    swap(sys::mlx_set_memory_limit, bytes)
}

/// Sets how many bytes [`cache`] may keep for reuse and returns the previous bound. With 0 nothing
/// is kept: memory goes back to the system as arrays are dropped. The default is the memory limit.
pub fn set_cache_limit(bytes: usize) -> Result<usize> {
    swap(sys::mlx_set_cache_limit, bytes)
}

/// Sets how many bytes of MLX's memory the system keeps resident, which it otherwise may page out
/// or compress, and returns the previous bound. The default is 0: none. More than the working set
/// the device recommends is an error. Needs macOS 15.
pub fn set_wired_limit(bytes: usize) -> Result<usize> {
    swap(sys::mlx_set_wired_limit, bytes)
}

/// How many bytes the system recommends a process keep on the GPU at most. It is the largest
/// value [`set_wired_limit`] takes, and what an engine sets that limit to while it generates, so
/// the weights are not paged out between one token and the next.
pub fn recommended_working_set() -> Result<usize> {
    device_size(c"max_recommended_working_set_size")
}

/// How many bytes of memory the machine has.
pub fn physical() -> Result<usize> {
    device_size(c"memory_size")
}

/// One of the sizes MLX reports of the GPU's device.
fn device_size(name: &std::ffi::CStr) -> Result<usize> {
    /// Frees mlx-c's table of device properties on every way out.
    struct Info(sys::mlx_device_info);
    impl Drop for Info {
        fn drop(&mut self) {
            unsafe { sys::mlx_device_info_free(self.0) };
        }
    }
    install_handler();
    let mut info = Info(unsafe { sys::mlx_device_info_new() });
    let gpu = unsafe { sys::mlx_device_new_type(sys::mlx_device_type::MLX_GPU, 0) };
    let status = unsafe { sys::mlx_device_info_get(&mut info.0, gpu) };
    unsafe { sys::mlx_device_free(gpu) };
    check(status)?;
    let mut bytes = 0usize;
    check(unsafe { sys::mlx_device_info_get_size(&mut bytes, info.0, name.as_ptr()) })?;
    Ok(bytes)
}
