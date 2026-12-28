# mlx-rt-models

Language models on [mlx-rt](https://crates.io/crates/mlx-rt), for inference engines to depend on.
Each architecture reads a checkpoint in MLX's format, quantized or plain, and runs its forward pass over
the paged cache of MLX RT's batcher (`mlx_rt::serve`). One is an encoder, which the batcher does not run: rows of
token ids or an image in, one normalized vector for each out. One hears: samples of sound in, text out.

| Feature | Architecture | `model_type` |
|---|---|---|
| `qwen35` | Qwen3.5, the text model, with adapters (LoRA, DoRA); also its ternary packs with Hadamard rotations, such as `prism-ml/Ternary-Bonsai-2-4B-mlx-2bit` | `qwen3_5`, `qwen3_5_text`, `prism_hadamard_qwen35` |
| `gemma4` | Gemma 4, the text model with its mixture of experts and its vision tower | `gemma4`, `gemma4_text` |
| `qwen4` | Qwen4, the text model (hyper-connections, gated delta layers, attention over selected blocks, a mixture of experts, and an n-gram table read from the checkpoint's files by row) and its vision tower | `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp` |
| `qwen3_asr` | Qwen3-ASR, speech to text: log-mel features from samples, the audio tower, and the text decoder, which the batcher runs with the tower's rows as a request's media. The registry loads the decoder; `qwen3_asr::open` gives the tower with it | `qwen3_asr` |
| `embedding_gemma2` (turns `gemma4` on) | EmbeddingGemma 2, the encoder of texts, images and sounds: `embedding_gemma2::Model::embed_tokens`, `embed_image` and `embed_audio`, not through the registry | `embedding_gemma2` |

These architectures are what there is; another one is written on MLX RT, in your crate or here.
The crate is at 0.3: a new minor version may change the interface.

## Use

Apple silicon, macOS 14 or later, and what MLX RT's build needs. The architectures are on by default;
an engine that ships some of them compiles only those:

```toml
mlx-rt-models = { version = "0.3", default-features = false, features = ["qwen35"] }
```

A `Registry` maps a checkpoint's `model_type` to a loader. `Registry::builtin()` has the architectures
compiled in; a program adds those of other crates with `Registry::register`, and nothing registers
itself:

```rust
let mut registry = mlx_rt_models::Registry::builtin();
registry.register("mine", my_crate::load);
// on the batcher's worker
let loaded = registry.load(path, &mlx_rt_models::LoadOptions::default())?;
```

What a loader takes and gives back is in the [documentation](https://docs.rs/mlx-rt-models). The tests,
which check the models against mlx-lm and mlx-vlm on small models, are in the
[repository](https://github.com/Keith-CY/mlx-rt/tree/main/crates/mlx-rt-models).

## License

Licensed under either of Apache License, Version 2.0 or MIT license, at your option.
