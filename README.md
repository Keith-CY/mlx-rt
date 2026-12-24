# mlx-rt

MLX for people who build inference engines, in Rust.

[MLX](https://github.com/ml-explore/mlx) does the computing. This project puts three things on top of it:

- **A pinned core.** MLX and [mlx-c](https://github.com/ml-explore/mlx-c) are vendored at fixed commits
  (`vendor/`) and built together, so a given version of this library is one known version of MLX.
- **A Rust API with deterministic lifetimes.** An array's memory is released when its handle is dropped;
  failures come back as `Result`, never as a process exit.
- **A scheduling runtime for Metal and the Neural Engine** (started). How GPU work from several models and
  requests is queued and yields, and how data moves between MLX and Core ML, belongs in the library rather
  than in every engine built on it. There now: a worker runs its work as tasks of steps by priority
  (interactive, normal, background), with cancellation, and reads a long prompt as such a task in chunks of
  a size or of a duration, so that a request someone waits for gets in between them, or, with yield points
  between the layers of the forward pass, between two layers. Several workers behind one gate share the GPU
  by the same rules. Core ML models run from a worker's steps on MLX arrays, for the Neural Engine, with
  inputs and outputs handed over without a copy where the conditions allow, and a task waits for a
  prediction while the worker's other tasks use the GPU.

Status: early. What is there: the build of the pinned core, raw bindings (`mlx-rt-sys`), and the safe API
(`mlx-rt`) up to what a language model's forward pass needs: arrays, error handling, the operations, weight
loading, compiled functions (`mx.compile`), a worker thread that owns a model's arrays and takes jobs
from other threads, and helpers for loading a model from a checkpoint: its arrays as a tree, and linear
and embedding layers that read plain or quantized weights as the checkpoint has them. Models written with it,
Qwen3.5 and Gemma 4, are a crate of their own beside the library, `mlx-rt-models`, checked against mlx-lm and
mlx-vlm. The scheduling runtime has its first parts: priorities between the steps of tasks on
a worker, cancellation, chunked prefill, yield points inside a step, and a gate between workers (`Task`,
`Priority`, `Prefill`, `Cx::yield_point`, `Gate`; what the order promises and what it does not is in the
documentation of `Worker` and `Gate`), and the first part of the runtime layer: C and Objective-C++
functions next to mlx-c's for Core ML models whose inputs and outputs are MLX arrays (`mlx_rt::coreml`,
`Step::Wait`). See [docs/design.md](docs/design.md) for where it is going.

Not affiliated with Apple or the MLX project. The crate named `mlx-rs` on crates.io is a different,
existing project (oxiglade/mlx-rs).

## Layout

| Directory | What it holds |
|---|---|
| `crates/mlx-rt-sys` | The pinned core's build (MLX and mlx-c in `vendor/`, the runtime layer in `runtime/`) and the raw bindings |
| `crates/mlx-rt` | The library: the safe API, the scheduling runtime, and what serving many sequences takes (`mlx_rt::serve`: the batcher, the paged KV cache, the prefix cache in memory and on disk, speculative decoding, the memory budget, a cache of what towers made of media, adapters) |
| `crates/mlx-rt-models` | Models on the library, to depend on: Qwen3.5, Gemma 4 and Qwen4 (the last two with their vision towers) and the EmbeddingGemma 2 encoder of texts, images and sounds ([docs/embedding-gemma2.md](docs/embedding-gemma2.md)), Qwen3-ASR speech to text ([docs/qwen3-asr.md](docs/qwen3-asr.md)), a cargo feature each, and a registry that picks the model of a checkpoint by its `model_type`, to which a program adds architectures of other crates |
| `crates/mlx-rt-chat` | What goes between a chat request and the model's token ids: a checkpoint's tokenizer and chat template rendered as Hugging Face transformers renders it, a request's messages to its prompt, generated tokens to text with stop strings. It does not depend on mlx-rt |
| `crates/mlx-rt-server` | The OpenAI-compatible server as a library: a chat-completions request to a batcher request, generated tokens to response chunks, error bodies, an optional HTTP layer with server-sent events, and the points where a product sets its limits, its authorisation, its routes and its fields |
| `examples/serve` | An OpenAI-compatible server on the batcher, the models, the chat crate and the server crate: the reference engine of the benchmarks |
| `examples/qwen35`, `examples/gemma4` | Generation and the checks against a real checkpoint, and the measurements made on the models (`sched_bench`, `perplexity` and others) |
| `examples/qwen3_asr` | WAV files to text with Qwen3-ASR, and its check against a real checkpoint's reference with times and memory |
| `examples/size` | The smallest program on the library that computes something real: what an engine's executable costs |

## Build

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

MLX is built for macOS 14.0 unless `MACOSX_DEPLOYMENT_TARGET` names a later version. On Apple M5
and later, build with `MACOSX_DEPLOYMENT_TARGET=26.2` (or later) and an SDK of 26.2 or later:
only then does MLX include its kernels for the GPU's neural accelerators, which read a prompt
about three times faster there. The program then starts only on macOS 26.2 or later. The
prebuilt archives are built for 14.0.

### Without a Metal toolchain: the prebuilt core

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
([docs/release.md](docs/release.md)).

`MLX_RT_PREBUILT_DIR` points the build at an unpacked archive in a local directory instead, without
the feature. `MLX_RT_PREBUILT_URL` is a directory (a URL, `file://` too) to download the listed
archives from instead of their release, for a mirror; they are checked against the same SHA-256.
`MLX_RT_PREBUILT_TABLE` is a file whose lines are used instead of `prebuilt.txt`'s, for archives
of one's own (`tools/pack_core.sh` makes them). Archives are published only on GitHub releases;
see `crates/mlx-rt-sys/prebuilt.rs`.

### One executable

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

### Optional features

Off by default, each for one thing a program may already use:

| Feature | Adds | Dependency |
|---|---|---|
| `half` | `half::f16` and `half::bf16` as element types, beside the library's own `F16` and `Bf16` | `half` 2 |
| `num-complex` | `num_complex::Complex<f32>` as an element type, beside the library's own `Complex` | `num-complex` 0.4 |
| `npz-deflate` | `load_npz` for archives written with compression (`np.savez_compressed`), and `save_npz_compressed` to write them | `miniz_oxide` 0.9 |

Without them the library's only dependency is `serde_json`.

## Core ML and the Neural Engine

`mlx_rt::coreml` loads a Core ML model (`.mlmodelc`, or a `.mlpackage` compiled on load) for the CPU, or
for the CPU and the Neural Engine, and runs it from a worker's step on MLX arrays; a model with several
functions is loaded one function at a time, by name (`Model::load_function`, macOS 15). An input is read by
Core ML in the array's own memory when the array has the input's element type and is contiguous; an
output is written by Core ML into page-aligned memory that MLX then takes as the array's memory. Where
that does not hold, one copy is made, and every prediction reports which input or output was copied and
why. `Model::predict_now` blocks the worker for the prediction; `Model::predict` lets the step return
`Step::Wait`, so that the worker's other tasks run on the GPU until Core ML has ended. Core ML's modes that
use the GPU are not offered: their work would bypass the worker's order. See the module's documentation
and milestone 6 in [docs/design.md](docs/design.md) for what is and is not copied, and for the tests that
need a Neural Engine and the measurements.

## Core AI (macOS 27)

The `coreai` feature, off by default because it needs the macOS 27 SDK (Xcode 27), adds `mlx_rt::coreai`
for Core AI models (`.aimodel`, `.aimodelc`) on MLX arrays, and `mlx_rt::neural`, which uses Core AI where
the system has it and Core ML elsewhere. A program built with it still runs on macOS 14. Inputs, outputs and
states are handed over as views of the arrays' own Metal buffers, without a copy. There are three choices of
compute units, each with one way of running:

- `CpuOnly`: `Function::predict` (a `Step::Wait`) or `predict_now`.
- `PreferGpu`: `Function::predict_ordered` only. Core AI's GPU work is encoded on the worker's own command
  queue, in order with MLX's work and inside a `Gate`.
- `PreferNeuralEngine`: `Function::predict_ordered` only. MLX's work on the worker is completed first, since
  Core AI does not wait for the queue before the Neural Engine reads its inputs.

Core AI's default choice of units is not offered: its GPU work goes to a queue of its own. See milestone 7
in [docs/design.md](docs/design.md) for the measurements behind this.

## Example: Qwen3.5

`examples/qwen35` is what an engine on this library looks like: the Qwen3.5 text model of `mlx-rt-models`
with its cache, 4-bit weights from safetensors, the Hugging Face tokenizer, and greedy generation with the
model on a `Worker` thread. It needs a local copy of `mlx-community/Qwen3.5-9B-4bit`.

```sh
export MLX_RT_QWEN35_DIR=<the model directory>
cargo run --release -p qwen35 -- --prompt "Why is the sky blue?" --max-tokens 48
# compare with what mlx-lm computed for three prompts
cargo run --release -p qwen35 -- --check crates/mlx-rt-models/reference/qwen35-9b-4bit.json
```

It is an example, not an engine: one user message per run, the chat template written out by hand for
that case with thinking switched off (no Jinja), greedy decoding only, text only.

The same package has `sched_bench`, which measures on that model what the scheduling runtime's design
depends on: how long decode steps and prefill chunks are, what shorter ones cost, and what two threads on
the GPU do to each other, without a gate and with one; and how long a request waits behind a long prompt
through the scheduler, with yield points between the layers and without. See
[docs/sched-bench.md](docs/sched-bench.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
Contributions are accepted under the same terms.

MLX and mlx-c are MIT licensed by Apple Inc.; see `vendor/`. The `mlx-rt-sys` package carries
their licenses, and MLX's notices for the code it includes from other projects
(`ACKNOWLEDGMENTS.md`).
