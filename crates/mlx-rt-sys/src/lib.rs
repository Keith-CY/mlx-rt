//! Raw bindings to MLX through its C API (mlx-c). Everything here is `unsafe`; use the `mlx-rt` crate.
#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, clippy::all)]
include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

/// The bytes of MLX's shader library (`mlx.metallib`) as built with the core, for
/// [`mlx_rt_metal_set_library_data`]. With `MLX_METAL_JIT` on (the default) it holds the kernels
/// that are not templated; the others are compiled from sources inside `libmlx.a` at first use.
#[cfg(feature = "embed-metallib")]
pub static MLX_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lib/mlx.metallib"));
