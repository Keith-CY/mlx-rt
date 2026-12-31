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

Built for macOS 26.2 (below), MLX computes float32 products and attention in TF32 on Apple M5 and
later, which rounds them and makes them depend on how many rows a product has. The tests compare
float32 results exactly, so run them there with TF32 off, as MLX's own tests are:

```sh
MLX_ENABLE_TF32=0 MACOSX_DEPLOYMENT_TARGET=26.2 cargo test
```

Without it, 133 of the 1,052 tests of 0.4.0 fail on an M6 built for macOS 26.2; with it, none.

From crates.io (`cargo add mlx-rt`) it is the same build: the `mlx-rt-sys` package carries what
the build reads from `vendor/` (MLX's and mlx-c's sources, CMake files and licenses), `patches/`
and `runtime/`, to which `crates/mlx-rt-sys` has links in this repository. Either way, CMake
downloads metal-cpp, nlohmann/json and fmt while it configures MLX. On docs.rs nothing is built: the
bindings come from `crates/mlx-rt-sys/docs-bindings.rs`, which a source build regenerates into
its output directory and CI compares with the file.

## The deployment target

MLX is built for macOS 14.0 unless `MACOSX_DEPLOYMENT_TARGET` names a later version, and a program
built that way starts on macOS 14 and later, on every Apple silicon Mac.

For Apple M5 and later, build for macOS 26.2:

```sh
MACOSX_DEPLOYMENT_TARGET=26.2 cargo build --release
```

or, for every build of a project, in its `.cargo/config.toml`:

```toml
[env]
MACOSX_DEPLOYMENT_TARGET = "26.2"
```

Only for a target of 26.2 or later, with an SDK of 26.2 or later (Xcode 26.2), does MLX include
its kernels for the neural accelerators of the GPU, which those chips have. They are what reads
a prompt:

| Apple M6 32 GB, Qwen4-35B-A3B (3-bit experts), a prompt of 4,096 tokens | built for 14.0 | built for 26.2 |
|---|---:|---:|
| Prompt, tokens/s (median of 6 runs, lowest to highest) | 589 (588 to 589) | 1,589 (1,226 to 1,630) |
| Decode, ms a step (median, lowest to highest) | 25.97 (25.46 to 29.14) | 25.89 (25.54 to 42.04) |

The same source, MLX 0.33.0, built for each target; pieces of 2,048 tokens, 64 steps with the
proposal head, the runs of the two builds in turns. Decoding is the same: a step's products are
small and take the ordinary kernels in both.

What the target changes besides the speed:

- **Where the program runs.** One built for 26.2 is for macOS 26.2 or later only: the compiler
  was told that everything macOS 26.2 has is there. What it does on an earlier system has not
  been tried. On a chip before M5 it runs as the 14.0 build does: MLX picks the ordinary kernels
  at run time (on an Apple M3 Ultra, the same token ids from both builds and the same speed).
- **The results, on M5 and later.** The accelerator kernels round differently from the ordinary
  ones, so the two builds do not give the same bits there. In the measurement above the greedy
  continuation of the two builds was the same for four tokens and differed from the fifth on;
  each build gave the same 64 tokens in all six of its runs. Compare a 26.2 build with a
  reference by tolerance, not bit for bit, as with any other change of kernel.

`mlx_rt::metal::built_for()` is the macOS the MLX in a program was built for (`"14.0"`,
`"26.2"`), for a program that wants to say at start-up that it is the slower build on the chip
it finds itself on.

### Why the variable, and nothing else, decides

A build takes its target from `MACOSX_DEPLOYMENT_TARGET` alone, from source and with the
prebuilt core alike. Unset, it is 14.0, also on a Mac with an M5 and macOS 26, where a build for
26.2 would be two to three times faster at reading prompts. The reasons:

- `MACOSX_DEPLOYMENT_TARGET` is where a build says which systems its program is for: Rust, the
  C and C++ compilers and CMake read it to decide what they may take for granted, and the
  linker writes it into the executable (`minos`). MLX built for 26.2 takes macOS 26.2 for
  granted. If the build took that core while the variable said otherwise, the executable
  would claim an earlier macOS than its contents need, and fail there at whatever point it
  first needs what that system lacks, with nothing said at build time. So the core must never
  be for a later macOS than the variable says, and the simplest rule that keeps that is to read
  the same variable.
- The machine that builds is not where every program runs: a release built on a CI image with
  macOS 26, or on a developer's M5, is shipped to Macs with macOS 14 and 15. Following the
  build machine would make the fast core the default exactly where it breaks programs without
  a word at build time.
- A cargo feature would be turned on for a whole dependency graph by any one crate in it, and
  the linker would know nothing of it: the same mismatch, decided by a dependency.
- A variable of this library's own would have to be set together with
  `MACOSX_DEPLOYMENT_TARGET` to be right, and could be set without it.

The cost is that the fast kernels are not the default: a program for M5 and later has to say
that it needs macOS 26.2. A program for both kinds of Mac is two executables, one built for
each target.

## Without a Metal toolchain: the prebuilt core

MLX, mlx-c and this library's runtime layer can come prebuilt instead: static libraries, the
shader library and the generated bindings, built by the release workflow and attached to a
GitHub release as archives (about 9 MB each). Then neither the Metal toolchain nor CMake is
needed, only the Command Line Tools.

A release has the core built for macOS 14.0 and for macOS 26.2, and a build takes one by its
deployment target, as above:

| `MACOSX_DEPLOYMENT_TARGET` | SDK | Archive |
|---|---|---|
| unset, or below 26.2 | any | built for 14.0 |
| 26.2 or later | 26.2 or later | built for 26.2, with the accelerator kernels |
| 26.2 or later | earlier than 26.2 | built for 14.0: the SDK cannot link the other |

In general: the archive built for the latest macOS that is not later than the target and not
later than the SDK (`xcrun --sdk macosx --show-sdk-version`). A source build with an SDK older
than 26.2 leaves the accelerator kernels out in the same way, whatever the target.

```toml
mlx-rt = { version = "0.4", features = ["prebuilt"] }
```

The archive is downloaded once into `$CARGO_HOME/mlx-rt-prebuilt` and checked against the SHA-256
recorded in `crates/mlx-rt-sys/prebuilt.txt`; if that fails, the build falls back to the source
build and says why in a warning. Without the feature nothing is downloaded.

An archive is named by what it is built from, not by this library's version: a digest of the
pinned commits of MLX and mlx-c, `patches/`, `runtime/` and the build scripts
(`tools/core_id.sh` prints it), then the features and the macOS it is built for, as in
`mlx-rt-core-3f2a9c81d0b7-coreml-macos14.0-arm64.tar.gz` and
`mlx-rt-core-3f2a9c81d0b7-coreml-macos26.2-arm64.tar.gz`. The archives of one core are on a GitHub
release of their own (`core-3f2a9c81d0b7`), and `prebuilt.txt` lists each with its SHA-256 and
address, so versions of this library that do not change the core use the same archives. A version
is tagged on a commit that already lists the archives of its core, and published from that commit
([release.md](release.md)).

`MLX_RT_PREBUILT_DIR` points the build at an unpacked archive in a local directory instead, without
the feature; it is used if it is built for the build's target or an earlier macOS. `MLX_RT_PREBUILT_URL` is a directory (a URL, `file://` too) to download the listed
archives from instead of their release, for a mirror; they are checked against the same SHA-256.
`MLX_RT_PREBUILT_TABLE` is a file whose lines are used instead of `prebuilt.txt`'s, for archives
of one's own (`tools/pack_core.sh` makes them, for any macOS from 14.0). Archives are published only on GitHub releases;
see `crates/mlx-rt-sys/prebuilt.rs`.

## One executable

MLX's shader library is inside the program (the `embed-metallib` feature, on by default) and is
given to MLX from memory, so a program built on this library needs no file beside it: the
executable can be copied alone. It links only system libraries and frameworks.

The `coreml` feature, on by default, adds `mlx_rt::coreml` and links the Core ML, CoreVideo and IOSurface
frameworks. A program without Core ML, the shader library still inside it:

```toml
mlx-rt = { version = "0.4", default-features = false, features = ["cpu", "embed-metallib"] }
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
mlx-rt = { version = "0.4", default-features = false, features = ["embed-metallib"] }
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
