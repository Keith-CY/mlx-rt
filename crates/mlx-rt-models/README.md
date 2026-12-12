# mlx-rt-models

Language models written against [mlx-rt](https://github.com/Keith-CY/mlx-rt), for engines to depend on:
each architecture reads a checkpoint in MLX's format, quantized or plain, and runs its forward pass over
the paged cache of mlx-rt's batcher (`mlx_rt::serve`). The repository's tests check them against mlx-lm
and mlx-vlm on small models.

| Feature | Architecture | `model_type` |
|---|---|---|
| `qwen35` | Qwen3.5, the text model, with adapters (LoRA, DoRA) | `qwen3_5`, `qwen3_5_text` |
| `gemma4` | Gemma 4, the text model with its mixture of experts and its vision tower | `gemma4`, `gemma4_text` |

Both are on by default. An engine that ships some of them compiles only those:

```toml
mlx-rt-models = { version = "0.1", default-features = false, features = ["qwen35"] }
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

See the crate's documentation for what a loader takes and gives back.

Apple silicon and macOS 14 or later, as mlx-rt. Licensed under either of Apache License, Version 2.0 or
MIT license, at your option.
