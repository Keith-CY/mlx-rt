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
  by the same rules.

Status: early. What is there: the build of the pinned core, raw bindings (`mlx-rt-sys`), and the safe API
(`mlx-rt`) up to what a language model's forward pass needs: arrays, error handling, the operations, weight
loading, compiled functions (`mx.compile`), a worker thread that owns a model's arrays and takes jobs
from other threads, and helpers for loading a model from a checkpoint: its arrays as a tree, and linear
and embedding layers that read plain or quantized weights as the checkpoint has them. An example outside the library, `examples/qwen35`, runs a real model with it and is
checked against mlx-lm. The scheduling runtime has its first parts: priorities between the steps of tasks on
a worker, cancellation, chunked prefill, yield points inside a step, and a gate between workers (`Task`,
`Priority`, `Prefill`, `Cx::yield_point`, `Gate`; what the order promises and what it does not is in the
documentation of `Worker` and `Gate`). See [docs/design.md](docs/design.md) for where it is going.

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

## Example: Qwen3.5

`examples/qwen35` is what an engine on this library looks like: the Qwen3.5 text model with its cache,
4-bit weights from safetensors, the Hugging Face tokenizer, and greedy generation with the model on a
`Worker` thread. It needs a local copy of `mlx-community/Qwen3.5-9B-4bit`.

```sh
export MLX_RT_QWEN35_DIR=<the model directory>
cargo run --release -p qwen35 -- --prompt "Why is the sky blue?" --max-tokens 48
# compare with what mlx-lm computed for three prompts
cargo run --release -p qwen35 -- --check examples/qwen35/reference/qwen35-9b-4bit.json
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

MLX and mlx-c are MIT licensed by Apple Inc.; see `vendor/`.
