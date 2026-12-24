# Build

What the build needs and does, the prebuilt core, and the cargo features of `mlx-rt`. The short
version is in the [README](../README.md#build).

## From source

Apple silicon, macOS 14 or later, Xcode with the Metal toolchain, CMake, Rust 1.85 or later.

```sh
git clone --recurse-submodules https://github.com/Keith-CY/mlx-rt
cd mlx-rt
cargo test
```

The first build compiles MLX from source and takes several minutes.

From crates.io (`cargo add mlx-rt`) it is the same build: the `mlx-rt-sys` package carries what
the build reads from `vendor/` (MLX's and mlx-c's sources, CMake files and licenses), `patches/`
and `runtime/`, to which `crates/mlx-rt-sys` has links in this repository. Either way, CMake
downloads metal-cpp, nlohmann/json and fmt while it configures MLX. On docs.rs nothing is built: the
bindings come from `crates/mlx-rt-sys/docs-bindings.rs`, which a source build regenerates into
its output directory and CI compares with the file.

## The deployment target

MLX is built for macOS 14.0 unless `MACOSX_DEPLOYMENT_TARGET` names a later version. On Apple M5
and later, build with `MACOSX_DEPLOYMENT_TARGET=26.2` (or later) and an SDK of 26.2 or later:
only then does MLX include its kernels for the GPU's neural accelerators, which read a prompt
about three times faster there. The program then starts only on macOS 26.2 or later. The
prebuilt archives are built for 14.0.

## Without a Metal toolchain: the prebuilt core

MLX, mlx-c and this library's runtime layer can come prebuilt instead: static libraries, the
shader library and the generated bindings, built by the release workflow and attached to a
GitHub release as archives (about 9 MB each). Then neither the Metal toolchain nor CMake is
needed, only the Command Line Tools.

```toml
mlx-rt = { version = "0.3", features = ["prebuilt"] }
```

The archive is downloaded once into `$CARGO_HOME/mlx-rt-prebuilt` and checked against the SHA-256
recorded in `crates/mlx-rt-sys/prebuilt.txt`; if that fails, the build falls back to the source
build and says why in a warning. Without the feature nothing is downloaded.

An archive is named by what it is built from, not by this library's version: a digest of the
pinned commits of MLX and mlx-c, `patches/`, `runtime/` and the build scripts
(`tools/core_id.sh` prints it), then the features and the deployment target, as in
`mlx-rt-core-3f2a9c81d0b7-coreml-macos14.0-arm64.tar.gz`. The archives of one core are on a GitHub
release of their own (`core-3f2a9c81d0b7`), and `prebuilt.txt` lists each with its SHA-256 and
address, so versions of this library that do not change the core use the same archives. A version
is tagged on a commit that already lists the archives of its core, and published from that commit
([release.md](release.md)).

`MLX_RT_PREBUILT_DIR` points the build at an unpacked archive in a local directory instead, without
the feature. `MLX_RT_PREBUILT_URL` is a directory (a URL, `file://` too) to download the listed
archives from instead of their release, for a mirror; they are checked against the same SHA-256.
`MLX_RT_PREBUILT_TABLE` is a file whose lines are used instead of `prebuilt.txt`'s, for archives
of one's own (`tools/pack_core.sh` makes them). Archives are published only on GitHub releases;
see `crates/mlx-rt-sys/prebuilt.rs`.

## One executable

MLX's shader library is inside the program (the `embed-metallib` feature, on by default) and is
given to MLX from memory, so a program built on this library needs no file beside it: the
executable can be copied alone. It links only system libraries and frameworks.

The `coreml` feature, on by default, adds `mlx_rt::coreml` and links the Core ML, CoreVideo and IOSurface
frameworks. A program without Core ML, the shader library still inside it:

```toml
mlx-rt = { version = "0.3", default-features = false, features = ["cpu", "embed-metallib"] }
```

The `cpu` feature, on by default, is MLX's CPU backend. Every operation of this library runs on
the GPU unless a program asks for the CPU (`on_cpu`, `linalg`), so an engine that does not can
leave it out, and its executable is about 10 MB smaller (`examples/serve` does: 11.9 MB against
22.7). Without it:

- MLX has no CPU kernels and no default CPU stream: `on_cpu` and the decompositions of
  `mlx_rt::linalg` are errors;
- the Core ML bridge cannot convert an input to float64 (a model input declared Float64 given as
  another type, or a float64 array that is not row-contiguous): an error instead of a copy;
- reading safetensors, `.npy` and `.npz` files still works: MLX reads them on a CPU stream
  without a kernel, and this library makes one per thread for it. Arrays read on one thread are
  evaluated on that thread, as with the backend: MLX's CPU streams belong to the thread that
  made them.

With the backend, `mlx_rt::on_cpu` runs the operations of a closure on the calling thread's CPU
stream instead (float64 arithmetic, a step's small host-side work), and `mlx_rt::linalg` has the
decompositions MLX computes only there (`svd`, `qr`, `eigh`, `inv`, `solve`, ...); without it
both are errors that say so. A program on the GPU alone, without Core ML:

```toml
mlx-rt = { version = "0.3", default-features = false, features = ["embed-metallib"] }
```

The prebuilt core of a release has the CPU backend; a build without it builds MLX from source.

## Optional features

Off by default, each for one thing a program may already use:

| Feature | Adds | Dependency |
|---|---|---|
| `half` | `half::f16` and `half::bf16` as element types, beside the library's own `F16` and `Bf16` | `half` 2 |
| `num-complex` | `num_complex::Complex<f32>` as an element type, beside the library's own `Complex` | `num-complex` 0.4 |
| `npz-deflate` | `load_npz` for archives written with compression (`np.savez_compressed`), and `save_npz_compressed` to write them | `miniz_oxide` 0.9 |

Without them the library's only dependency is `serde_json`.

The `coreai` feature, also off by default, needs the macOS 27 SDK: see
[neural-engine.md](neural-engine.md#core-ai-macos-27).
