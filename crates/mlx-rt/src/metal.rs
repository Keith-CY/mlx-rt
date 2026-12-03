//! MLX's shader library: where it comes from.
//!
//! MLX's kernels that are not templated are in a shader library, `mlx.metallib`, which MLX loads
//! the first time it uses the GPU. With the `embed-metallib` feature (on by default) its bytes
//! are inside the program and are given to MLX from memory, so the program needs no file beside
//! it and can be copied alone. Without the feature MLX looks for the file: beside the executable,
//! in a `Resources` directory beside it, then at the path where the build of this library left
//! it, which is right only on the machine that built it.
//!
//! The templated kernels are compiled from sources inside MLX's static library the first time
//! each is used (MLX's `MLX_METAL_JIT`, on in this build), so they need no file either.
use std::ffi::CStr;

use mlx_rt_sys as sys;

use crate::error::{check, install_handler, Result};

/// Gives MLX the embedded bytes, once, before anything else of MLX runs; called with the error
/// handler's installation, which every entry point of this crate goes through.
#[cfg(feature = "embed-metallib")]
pub(crate) fn register_embedded() {
    let bytes = sys::MLX_METALLIB;
    // only stores the pointer: no error to report here, and the bytes are static
    unsafe { sys::mlx_rt_metal_set_library_data(bytes.as_ptr().cast(), bytes.len()) };
}

/// The size in bytes of the shader library inside this program: 0 without the `embed-metallib`
/// feature.
pub fn embedded_size() -> usize {
    #[cfg(feature = "embed-metallib")]
    {
        sys::MLX_METALLIB.len()
    }
    #[cfg(not(feature = "embed-metallib"))]
    {
        0
    }
}

/// Where MLX loaded its shader library from: `"data"` for the bytes inside the program,
/// otherwise the path of the file. `None` until MLX has loaded it, at its first use of the GPU.
pub fn library_origin() -> Result<Option<String>> {
    install_handler();
    unsafe {
        let mut text = sys::mlx_string_new();
        let status = sys::mlx_rt_metal_library_origin(&mut text);
        let origin = if status == 0 {
            let data = sys::mlx_string_data(text);
            Some(if data.is_null() { String::new() } else { CStr::from_ptr(data).to_string_lossy().into_owned() })
        } else {
            None
        };
        sys::mlx_string_free(text);
        check(status)?;
        Ok(origin.filter(|o| !o.is_empty()))
    }
}
