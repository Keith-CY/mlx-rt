# MLX RT

[![crates.io](https://img.shields.io/crates/v/mlx-rt.svg)](https://crates.io/crates/mlx-rt)
[![docs.rs](https://img.shields.io/docsrs/mlx-rt)](https://docs.rs/mlx-rt)
[![CI](https://github.com/Keith-CY/mlx-rt/actions/workflows/ci.yml/badge.svg)](https://github.com/Keith-CY/mlx-rt/actions/workflows/ci.yml)
[![license](https://img.shields.io/crates/l/mlx-rt.svg)](#license)

MLX for people who build inference engines, in Rust: a pinned build of
[MLX](https://github.com/ml-explore/mlx), a safe API over it, and the runtime a local model server
needs (continuous batching, a paged KV cache, prefix reuse, scheduling of GPU work), shipped as
one executable with no Python beside it.

## In numbers

`examples/serve`, an OpenAI-compatible server written on the library, beside mlx-lm's server and a
server over mlx-swift-lm, on the same files of `mlx-community/Qwen3.5-9B-4bit`:

<!-- numbers: written by tools/bench/release_numbers.py render; edit the script, not the table -->
| | MLX RT | mlx-lm | mlx-swift-lm |
|---|---|---|---|
| First token of a short request while three clients send 8192-token prompts (p95, M6 32 GB) | **0.6 s** | 27 s | 31 s |
| Output with 8 clients (M6 32 GB) | **105 tok/s** | 91 | 26 |
| Peak memory with 8 clients (M6 32 GB) | 7.0 GiB | 12.3 GiB | **5.8 GiB** |
| One stream (M3 Ultra 256 GB) | **116 to 117 tok/s** | 98 | 111 |
| What is shipped | **one executable, 14.2 MB** | a Python environment, 497 MB | 34 MB |

Timings and memory are two rounds' medians, a range where they differ: MLX RT 0.3.6 on the M6 32 GB
(2026-12-29), 0.4.0 on the M3 Ultra 256 GB (2027-01-01). Every measure, setting and version:
[docs/numbers.md](docs/numbers.md).

Where MLX RT does not lead in that release, beyond the spread of the rounds:

- M6 32 GB: mlx-swift-lm's a 4096-token prompt read in one stream, 1084 to 1121 tok/s against 1013
  to 1014; mlx-swift-lm's time per output token with 4 clients (p95), 33.7 to 33.8 ms against 42.0
  to 42.3; mlx-swift-lm's time per output token with 8 clients (p95), 34.5 ms against 47.0;
  mlx-swift-lm's peak memory with 8 clients, 5.79 to 5.81 GiB against 6.96 to 6.98.
- M3 Ultra 256 GB: mlx-swift-lm's time per output token with 4 clients (p95), 8.8 to 10.2 ms
  against 14.6; mlx-lm's output with 8 clients, 177.5 tok/s against 174.9 to 175.5; mlx-swift-lm's
  time per output token with 8 clients (p95), 9.5 to 11.1 ms against 15.9 to 16.0; mlx-swift-lm's
  peak memory with 8 clients, 6.23 to 6.27 GiB against 13.86 to 13.87; mlx-lm's first token of a
  conversation's fourth turn (median), 125 to 126 ms against 135 to 136; mlx-swift-lm's time from
  launch to the first token, 0.42 to 0.43 s against 0.48.
<!-- /numbers -->

![One short request is sent to three servers, MLX RT's, mlx-lm's and one over mlx-swift-lm, while three clients send each of them 8192-token prompts, Qwen3.5-9B-4bit on two machines. On the Apple M6 32 GB the first token comes after 0.60 s from MLX RT, after 26.91 s from mlx-lm and after 26.19 s from mlx-swift-lm; on the M3 Ultra 256 GB after 0.54 s, 18.31 s and 21.61 s. The clock runs 16 times faster through the waits for the other two.](docs/media/short-request.gif)

- **One file, no Python.** The executable links only system libraries, with MLX's shaders inside
  it, and gives its first token 0.45 to 0.50 s after it is launched in five of six starts (0.86 s
  in the sixth).
- **The answers are checked.** Under [SiliconBench](https://github.com/WindChimeRan/SiliconBench)'s
  script, unmodified, all 200 prompts are token for token what
  mlx-lm's server reads, and greedy answers part from mlx-lm's only where its own scores of the two
  tokens are a near tie ([the comparison](docs/bench.md#siliconbench-at-033)).
- **Every line is published, the missed ones too**: versions, commands and all results are in
  [docs/bench.md](docs/bench.md), and each release's figures in [docs/numbers.md](docs/numbers.md),
  which one script measures and writes for each release, the list above included. The Swift
  server runs one request at a time: it peaks lower with 8 clients and gives a running request its
  tokens sooner. On SiliconBench's long agent prompts, 16 at once, the first token comes after
  31.5 s on average against mlx-lm's 24.0 s.

**Qwen4.** `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` from the same server at its defaults: the
checkpoint's multi-token-prediction head proposes tokens, and its n-gram table stays in the files,
read by row. mlx-lm 0.32.2 and mlx-swift-lm 3.33.0 do not load it.

| Qwen4-35B-A3B-oQ3e-mtp | M6 32 GB | M3 Ultra 256 GB |
|---|---|---|
| One stream: decode | 76 tok/s | 167 to 169 |
| One stream: a 4096-token prompt read | 1380 to 1386 tok/s | 2086 to 2101 |
| 8 clients: output | 129 to 130 tok/s | 198 to 200 |
| 8 clients: peak memory | 19.7 GiB | 26.5 to 26.7 |
| A conversation's fourth turn: first token | 250 to 251 ms | 97 |

MLX RT 0.3.5, two rounds, 2026-12-29 ([docs/bench.md](docs/bench.md#qwen4-at-035-the-readmes-figures)).

![A question about lightning and thunder is answered by Qwen4-35B-A3B-oQ3e-mtp on mlx-rt-serve, the text appearing as it was streamed on two machines: on the Apple M6 32 GB 183 tokens in 2.99 s, 61 tokens a second; on the M3 Ultra 256 GB 164 tokens in 1.29 s, 127 tokens a second.](docs/media/qwen4.gif)

## Quick start

Apple silicon, macOS 14 or later, Xcode with the Metal toolchain, CMake, Rust 1.85 or later. On
Apple M5 and later, build with `MACOSX_DEPLOYMENT_TARGET=26.2` ([Build](#build)).

**The server.** It takes a checkpoint in MLX's format from a local directory: Qwen3.5 (such as
`mlx-community/Qwen3.5-9B-4bit`), Gemma 4 with images, or Qwen4. The first build compiles MLX
from source and takes several minutes.

```sh
git clone --recurse-submodules https://github.com/Keith-CY/mlx-rt
cd mlx-rt
cargo run --release -p serve -- --model <the model directory>
# mlx-rt-serve: ... on http://127.0.0.1:8080 once the model is loaded

curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Why is the sky blue?"}],
  "max_tokens": 64, "stream": true,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

![The quick start's two commands are typed: mlx-rt-serve with a model directory, then the chat completion request with curl and "stream": true. Below them the answer to "Why is the sky blue?" appears piece by piece on two machines: on the Apple M6 32 GB the server listens after 0.39 s, the first token comes after 0.08 s and 64 tokens take 2.16 s; on the M3 Ultra 256 GB it listens after 0.46 s, the first token comes after 0.07 s and 64 tokens take 0.60 s.](docs/media/quickstart.gif)

The executable is `target/release/mlx-rt-serve`. `mlx-rt-serve --help` prints its options (memory
budget, prefix cache on disk, adapters, speculative decoding, `response_format`) and what it does
not do: the comment at the top of [examples/serve/src/main.rs](examples/serve/src/main.rs).

**The library.**

```toml
[dependencies]
mlx-rt = "0.4"
# or, without the Metal toolchain and CMake, on a prebuilt core:
# mlx-rt = { version = "0.4", features = ["prebuilt"] }
```

```rust
use mlx_rt::{Array, Worker};

fn main() -> mlx_rt::Result<()> {
    // An array's memory is released when its handle is dropped.
    let a = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    let b = Array::from_f32(&[10.0, 20.0], &[2])?;
    assert_eq!(a.add(&b)?.to_vec_f32()?, vec![11.0, 22.0, 13.0, 24.0]);

    // A failed operation is an `Err`, not a process exit.
    let c = Array::from_f32(&[1.0, 2.0, 3.0], &[3])?;
    assert!(a.add(&c).is_err());

    // Arrays stay on the thread that built them. A worker owns a model's arrays
    // and runs the jobs other threads hand it.
    let worker = Worker::spawn("model")?;
    let probabilities = worker.run(|| {
        let x = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
        x.matmul(&x)?.softmax(-1)?.to_vec_f32()
    })?;
    assert_eq!(probabilities.len(), 4);
    Ok(())
}
```

A model's forward pass on the library, from a checkpoint's file to the next token, is about
fifty lines: [examples/size/src/main.rs](examples/size/src/main.rs). An engine is
[examples/serve](examples/serve). The API is on [docs.rs](https://docs.rs/mlx-rt).

## What is in the box

- **A pinned core.** MLX and [mlx-c](https://github.com/ml-explore/mlx-c) are vendored at fixed
  commits (`vendor/`) and built together, so a given version of this library is one known version
  of MLX. It can come prebuilt, without the Metal toolchain ([docs/build.md](docs/build.md)).
- **A Rust API with deterministic lifetimes** (`mlx-rt`). An array's memory is released when its
  handle is dropped; failures come back as `Result`, never as a process exit. It covers what a
  model's forward pass needs: the operations, weight loading (safetensors, plain or quantized
  layers as the checkpoint has them; a ternary layer stored unpacked is packed, exactly, into
  2 bits as it is loaded; a blockwise Hadamard rotation folded into a layer), compiled functions
  (`mx.compile`), custom Metal kernels,
  and a worker thread that owns a model's arrays and takes jobs from other threads.
- **Serving many sequences** (`mlx_rt::serve`): a batcher (continuous batching), a KV cache in
  blocks shared between sequences with a common prefix, a prefix cache in memory and on disk,
  speculative decoding (copies of a request's own repeated text, prompt lookup, a draft model, a
  model's own multi-token-prediction head),
  a memory budget, LoRA and DoRA adapters chosen per request, and a hook on the scores for
  answers held to a grammar ([docs/structured-output.md](docs/structured-output.md)). The design
  and its measurements are milestone 9 of [docs/design.md](docs/design.md).
- **A scheduling runtime for Metal.** A worker runs its work as tasks of steps by priority
  (interactive, normal, background), with cancellation; a long prompt is read as such a task in
  chunks of a size or of a duration, with yield points between the layers of the forward pass, so
  that a request someone waits for gets in between them; several workers behind one gate share
  the GPU by the same rules (`Task`, `Priority`, `Prefill`, `Cx::yield_point`, `Gate`; what the
  order promises and what it does not is in the documentation of `Worker` and `Gate`). What it
  was designed from: [docs/sched-bench.md](docs/sched-bench.md).
- **Models** (`mlx-rt-models`, a cargo feature each): Qwen3.5, and its ternary packs with
  Hadamard rotations (Ternary Bonsai 2); Gemma 4 and Qwen4, both with
  their vision towers ([docs/qwen4-design.md](docs/qwen4-design.md)); the EmbeddingGemma 2 encoder of
  texts, images and sounds ([docs/embedding-gemma2.md](docs/embedding-gemma2.md)); and Qwen3-ASR
  speech to text ([docs/qwen3-asr.md](docs/qwen3-asr.md)). Each is checked against its reference
  implementation, and a registry picks the model of a checkpoint by its `model_type`, to which a
  program adds architectures of other crates.
- **Chat** (`mlx-rt-chat`): a checkpoint's tokenizer and chat template rendered as Hugging Face
  transformers renders it, a request's messages to its prompt, generated tokens to text with stop
  strings, and answers held to a JSON Schema. It does not depend on MLX RT.
- **Core ML and the Neural Engine, and Core AI on macOS 27.** Core ML models run from a worker's
  steps on MLX arrays, with inputs and outputs handed over without a copy where the conditions
  allow, and a task waits for a prediction while the worker's other tasks use the GPU; the
  `coreai` feature does the same for Core AI models
  ([docs/neural-engine.md](docs/neural-engine.md); shipping such models as packages of data:
  [the guide](docs/guide-neural-engine-packages.md)).

## Good fit, not a fit

A good fit when you are writing a local inference engine or server for Apple silicon and want:

- MLX's kernels from Rust, with nothing of Python or of a Swift runtime in what you ship;
- several requests served at once from one copy of the weights, within a memory budget, with
  conversations that resume from their cached prefix;
- a say in when GPU work starts: interactive requests ahead of background ones, several models
  on one GPU, or a model on the Neural Engine beside them.

Not a fit, or not yet:

- **Other platforms.** Apple silicon Macs only: no Intel, no Linux, no iOS or visionOS targets.
  The library is built for macOS 14.0; CI tests it on macOS 15 and runs what it built on the
  hosted macOS 15, 26 and 27 images, and macOS 14 itself has not been run.
- **Training.** There are no gradients, optimizers or module system: the library is for inference.
- **A catalogue of models.** The five architectures above are what there is; another one is
  written on the library, in your crate or here.
- **A complete server.** `examples/serve` is the reference engine of the benchmarks. It does not
  have `n` > 1, log probabilities, `tool_choice`, images by URL or file path, or audio; the tool
  calls of models other than Qwen4 are sent as text.
- **A stable API.** The crates are at 0.3 and a new minor version may change the interface.

See [docs/design.md](docs/design.md) for the design, its milestones and where it is going.

## Layout

| Directory | What it holds |
|---|---|
| `crates/mlx-rt-sys` | The pinned core's build (MLX and mlx-c in `vendor/`, the runtime layer in `runtime/`) and the raw bindings |
| `crates/mlx-rt` | The library: the safe API, the scheduling runtime, and what serving many sequences takes (`mlx_rt::serve`: the batcher, the paged KV cache, the prefix cache in memory and on disk, speculative decoding, the memory budget, a cache of what towers made of media, adapters) |
| `crates/mlx-rt-models` | Models on the library, to depend on, a cargo feature each: Qwen3.5, Gemma 4 and Qwen4 (the last two with their vision towers), EmbeddingGemma 2, Qwen3-ASR, and the registry by `model_type` |
| `crates/mlx-rt-chat` | What goes between a chat request and the model's token ids: tokenizer, chat template, messages to prompt, tokens to text. It does not depend on MLX RT |
| `crates/mlx-rt-server` | The OpenAI-compatible server as a library: requests to batcher requests, tokens to response chunks, an optional HTTP layer, and the points where a product sets its limits, authorisation, routes and fields |
| `examples/serve` | An OpenAI-compatible server on the batcher, the models, the chat crate and the server crate: the reference engine of the benchmarks |
| `examples/qwen35`, `examples/gemma4` | Generation and the checks against a real checkpoint, and the measurements made on the models (`sched_bench`, `perplexity` and others) |
| `examples/qwen4` | Where the time of Qwen4 goes: a prompt read in chunks and decode steps, timed whole and part by part; and `kl`, how far a checkpoint's distributions are from a reference's |
| `examples/qwen3_asr` | WAV files to text with Qwen3-ASR, and its check against a real checkpoint's reference with times and memory |
| `examples/grammar` | A grammar of one's own on the batcher: a logits hook, written with the public items alone, that holds an answer to one of a few given texts |
| `examples/size` | The smallest program on the library that computes something real: what an engine's executable costs |
| `docs/` | The design, the benchmarks with their raw results (`docs/bench/`), and a note for each model |

## Build

Apple silicon, macOS 14 or later, Xcode with the Metal toolchain, CMake, Rust 1.85 or later.

```sh
git clone --recurse-submodules https://github.com/Keith-CY/mlx-rt
cd mlx-rt
cargo test
```

The first build compiles MLX from source and takes several minutes. From crates.io
(`cargo add mlx-rt`) it is the same build.

Without the Metal toolchain and CMake, the core comes prebuilt from a GitHub release (about 9 MB,
downloaded once and checked against a recorded SHA-256; a build that cannot use it falls back to
the source build and says why):

```toml
mlx-rt = { version = "0.4", features = ["prebuilt"] }
```

MLX is built for macOS 14.0 unless `MACOSX_DEPLOYMENT_TARGET` names a later version. On Apple M5
and later, build with `MACOSX_DEPLOYMENT_TARGET=26.2` (or later) and an SDK of 26.2 or later:
only then does MLX include its kernels for the GPU's neural accelerators, which read a prompt
two to three times faster there. The program is then for macOS 26.2 or later only, which is
why it is not the default. The prebuilt core comes built for both, and a build takes the one for
its target ([docs/build.md](docs/build.md#the-deployment-target)).

The prebuilt core in full, the cargo features (`cpu`, `coreml`, `embed-metallib`, `coreai` and
the optional element types), and what leaving MLX's CPU backend out of an executable saves and
costs: [docs/build.md](docs/build.md).

## Example: Qwen3.5

`examples/qwen35` is what an engine on this library looks like: the Qwen3.5 text model of `mlx-rt-models`
with its cache, 4-bit weights from safetensors, the Hugging Face tokenizer, and greedy generation
with the model on a `Worker` thread. It needs a local copy of `mlx-community/Qwen3.5-9B-4bit`.

```sh
export MLX_RT_QWEN35_DIR=<the model directory>
cargo run --release -p qwen35 -- --prompt "Why is the sky blue?" --max-tokens 48
# compare with what mlx-lm computed for three prompts
cargo run --release -p qwen35 -- --check crates/mlx-rt-models/reference/qwen35-9b-4bit.json
```

The same check for a ternary model, `prism-ml/Ternary-Bonsai-2-4B-mlx-2bit`, with the directory of
that model: `--check crates/mlx-rt-models/reference/ternary-bonsai-2-4b.json`.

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

Not affiliated with Apple or the MLX project. The crate named `mlx-rs` on crates.io is a different,
existing project (oxiglade/mlx-rs).
