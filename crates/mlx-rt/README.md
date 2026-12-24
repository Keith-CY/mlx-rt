# mlx-rt

MLX for people who build inference engines, in Rust.

[MLX](https://github.com/ml-explore/mlx) does the computing. This crate builds one pinned version of MLX
and [mlx-c](https://github.com/ml-explore/mlx-c) with it (through
[mlx-rt-sys](https://crates.io/crates/mlx-rt-sys)) and puts on top of them:

- arrays whose memory is released when their handle is dropped, and failures that come back as `Result`,
  never as a process exit;
- a worker thread that owns a model's arrays and runs the work of other threads as tasks of steps by
  priority, with cancellation, chunked prefill, yield points between layers, and a gate that shares the GPU
  between workers;
- Core ML models on MLX arrays, run from a worker's steps, for the Neural Engine; with the `coreai`
  feature, Core AI models too.

Apple silicon Macs only, for inference only. The crate is at 0.3: a new minor version may change
the interface. What it measures against other MLX servers, and who it is and is not for, is in
the [repository's README](https://github.com/Keith-CY/mlx-rt#readme).

## Use

Apple silicon, macOS 14 or later, Xcode with the Metal toolchain, CMake, Rust 1.85 or later.

```sh
cargo add mlx-rt
```

The first build compiles MLX and mlx-c from the sources that mlx-rt-sys carries and takes several
minutes; while CMake configures MLX it downloads metal-cpp, nlohmann/json and fmt. With the `prebuilt`
feature the core comes prebuilt from a GitHub release instead, and neither the Metal toolchain nor CMake
is needed.

The features and the prebuilt core are described in the repository's
[docs/build.md](https://github.com/Keith-CY/mlx-rt/blob/main/docs/build.md), Core ML and Core AI in
[docs/neural-engine.md](https://github.com/Keith-CY/mlx-rt/blob/main/docs/neural-engine.md), and what
the library measures in its [README](https://github.com/Keith-CY/mlx-rt#readme); the API in the
[documentation](https://docs.rs/mlx-rt).

## License

Licensed under either of Apache License, Version 2.0 or MIT license, at your option. MLX and mlx-c are
MIT licensed by Apple Inc.; their licenses are in the mlx-rt-sys package.
