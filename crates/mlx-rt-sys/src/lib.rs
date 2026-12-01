//! Raw bindings to MLX through its C API (mlx-c). Everything here is `unsafe`; use the `mlx-rt` crate.
#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, clippy::all)]
include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
