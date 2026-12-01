//! What MLX's allocator holds, for the whole process.
//!
//! Memory an array used goes back to a cache when the array is dropped, to be handed out again;
//! it is not counted as active from then on.
use mlx_rt_sys as sys;

use crate::error::{check, install_handler, Result};

fn read(get: unsafe extern "C" fn(*mut usize) -> i32) -> Result<usize> {
    install_handler();
    let mut bytes = 0usize;
    check(unsafe { get(&mut bytes) })?;
    Ok(bytes)
}

/// Bytes held by live arrays.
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
