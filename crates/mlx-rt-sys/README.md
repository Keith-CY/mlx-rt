# mlx-rt-sys

Raw bindings to [MLX](https://github.com/ml-explore/mlx) through its C API,
[mlx-c](https://github.com/ml-explore/mlx-c), and to the runtime layer of
[mlx-rt](https://crates.io/crates/mlx-rt): C functions next to mlx-c's for arrays over memory MLX does
not own, MLX's shader library from memory, and the Core ML and Core AI bridges. Everything here is
`unsafe`; use the `mlx-rt` crate.

The build script builds MLX and mlx-c as static libraries from the sources this package carries
(`vendor/`, at the commits the repository pins), with the repository's patches (`patches/`) and runtime
layer (`runtime/`), and generates the bindings with bindgen. It needs Apple silicon, Xcode with the Metal
toolchain and CMake, and the network while CMake configures MLX, which downloads metal-cpp,
nlohmann/json and fmt. With the `prebuilt` feature it takes the core prebuilt from a GitHub release
instead, checked against the SHA-256 in `prebuilt.txt` (see `prebuilt.rs`). On docs.rs nothing is built: the bindings come from
`docs-bindings.rs`.

## License

Licensed under either of Apache License, Version 2.0 or MIT license, at your option.

MLX and mlx-c are MIT licensed by Apple Inc.: their licenses are `vendor/mlx/LICENSE` and
`vendor/mlx-c/LICENSE` in this package, and MLX's notices for the code it includes from other projects
are in `vendor/mlx/ACKNOWLEDGMENTS.md`.
