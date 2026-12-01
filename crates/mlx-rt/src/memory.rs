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
