# mlx-rt

MLX for people who build inference engines, in Rust.

[MLX](https://github.com/ml-explore/mlx) does the computing. This project puts three things on top of it:

- **A pinned core.** MLX and [mlx-c](https://github.com/ml-explore/mlx-c) are vendored at fixed commits
  (`vendor/`) and built together, so a given version of this library is one known version of MLX.
- **A Rust API with deterministic lifetimes.** An array's memory is released when its handle is dropped;
  failures come back as `Result`, never as a process exit.
- **A scheduling runtime for Metal and the Neural Engine** (planned). How GPU work from several models and
  requests is queued and yields, and how data moves between MLX and Core ML, belongs in the library rather
  than in every engine built on it.

Status: early. What is there: the build of the pinned core, raw bindings (`mlx-rt-sys`), and the safe API
(`mlx-rt`) up to what a language model's forward pass needs: arrays, error handling, the operations, weight
loading, and a worker thread that owns a model's arrays and takes jobs from other threads. The scheduling
runtime is not started. See [docs/design.md](docs/design.md) for where it is going.

Not affiliated with Apple or the MLX project. The crates are `mlx-rt` and `mlx-rt-sys`. The crate named `mlx-rs` on crates.io is a different,
existing project (oxiglade/mlx-rs).

## Build

Apple silicon, macOS 14 or later, Xcode with the Metal toolchain, CMake, Rust 1.85 or later.

```sh
git clone --recurse-submodules https://github.com/Keith-CY/mlx-rt
cd mlx-rt
cargo test
```

The first build compiles MLX from source and takes several minutes.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
Contributions are accepted under the same terms.

MLX and mlx-c are MIT licensed by Apple Inc.; see `vendor/`.
