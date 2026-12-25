//! Raw bindings to MLX through its C API (mlx-c). Everything here is `unsafe`; use the `mlx-rt` crate.
#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, clippy::all)]
include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

/// The bytes of MLX's shader library (`mlx.metallib`) as built with the core, for
/// [`mlx_rt_metal_set_library_data`]. With `MLX_METAL_JIT` on (the default) it holds the kernels
/// that are not templated; the others are compiled from sources inside `libmlx.a` at first use.
#[cfg(feature = "embed-metallib")]
pub static MLX_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lib/mlx.metallib"));

/// The commits of MLX and of mlx-c this crate builds its core from, 40 hexadecimal digits each:
/// the `mlx` and `mlx-c` lines of the crate's `prebuilt.txt`, which CI checks against the
/// submodules in `vendor/`.
pub fn pinned_commits() -> (&'static str, &'static str) {
    let table = include_str!("../prebuilt.txt");
    let commit = |name: &str| {
        table
            .lines()
            .find_map(|line| {
                let mut words = line.split_whitespace();
                (words.next() == Some(name)).then(|| words.next()).flatten()
            })
            .unwrap_or("")
    };
    (commit("mlx"), commit("mlx-c"))
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_pinned_commits_are_read_from_the_table() {
        let (mlx, mlx_c) = super::pinned_commits();
        for commit in [mlx, mlx_c] {
            assert_eq!(commit.len(), 40, "{commit:?}");
            assert!(commit.bytes().all(|b| b.is_ascii_hexdigit()), "{commit:?}");
        }
        assert_ne!(mlx, mlx_c);
    }
}
