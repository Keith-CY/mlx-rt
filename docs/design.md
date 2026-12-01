# Design

## What this is

A library, not an engine: other programs link it. It is a language binding to MLX plus a runtime, for
people writing local inference engines on Apple silicon.

## Layers

| Layer | Language | What it holds |
|---|---|---|
| Core | C++ (MLX itself, at a pinned commit, with patches in `patches/` when upstream has not shipped a fix) | Arrays, the lazy graph, Metal kernels, memory |
| Runtime | C++ with some Objective-C++, next to MLX and using its internal classes | Scheduling of GPU work; Neural Engine jobs through Core ML; moving data between the two |
| C interface | C | All of mlx-c, plus the runtime's functions. This is the stable surface every binding uses |
| Binding | Rust (`mlx-rt-sys` raw, `mlx-rt` safe) | What engine authors write against |

The runtime uses MLX's internal classes on purpose: the C API exposes streams, a memory limit and little
else, and command submission, queueing between models, and buffer sharing with Core ML are not reachable
through it. The price is that every MLX release may need changes here, which is why the core is pinned and
shipped together with the library.

## Decisions taken

- **Rust on top.** Handles to GPU memory need a deterministic release; ownership gives that without
  hand-written frees. The tokenizer and weight-format libraries engine authors need are Rust already.
- **Bindings generated from our own C interface**, not built on an existing crate: the interface here is a
  superset of mlx-c.
- **Arrays are not `Send`.** MLX does not support using an array on a thread other than the one that built
  it. Work crosses threads as jobs handed to the thread that owns the arrays (a `Worker`), not as arrays.
- **Arrays are values; a write gives a new array.** `slice_update` and `with_range` return the array
  with a slice replaced and leave the one they were called on as it was, so a clone never changes
  under its holder. The speed of writing in place is still there: MLX reuses a buffer instead of
  copying it when nothing else refers to the array by the time the result is computed, which is the
  case when a cache replaces its array by the result (`buffer = buffer.with_range(..)`). That is how
  the example's KV cache fills room it allocated once.
- **Errors are values.** mlx-c reports a failure through a callback whose default prints and exits. The
  callback installed here records the message per thread and each call returns `Result`.
- **The Neural Engine is reached through Core ML**, the public route, from the runtime layer, so every
  binding gets it through the C interface.

## Lessons taken from other bindings

Issues other projects hit, and what is done about each here:

| Seen elsewhere | Here |
|---|---|
| Releases lagging MLX by months | The core is a submodule at a tag; moving it is one commit plus whatever the runtime needs |
| Building needs the Metal toolchain on every user's machine | Planned: prebuilt core as a release artifact, source build as the fallback |
| Shader library path baked in at build time and wrong after install | Planned: the shader library embedded in the binary and handed to Metal from memory |
| A C++ exception aborting the process | Error callback, `Result` everywhere |
| Leaks on error paths with hand-written frees | `Drop` |
| Data races from process-wide defaults | No process-wide mutable defaults in the safe API |

## First milestones

1. Done: the pinned core builds; raw bindings; arrays, errors, a few operations; tests on the GPU.
2. Done: the operation set an LLM forward pass needs: indexing, reshaping, reductions, the `fast`
   functions (attention, RMS norm, RoPE), quantized matmul, safetensors loading. Parity tests against the
   Python MLX at the same version.
3. Done: the thread that owns arrays. A `Worker` is one thread with a queue; other threads submit closures
   and get back what they return, which has to be `Send`, so an array cannot leave. What stays between
   jobs (a model, a KV cache) is an `Owned` value in a table on that thread, named elsewhere by a handle
   that is `Send` without any `unsafe`. A panic in a job is an error for its submitter. Also `eval_all`
   and `async_eval` over several arrays, and the allocator's memory, cache and wired limits.
   No scope for intermediates was built: other bindings need one to free a step's temporaries together,
   and here `Drop` frees each as it goes out of scope.
4. Done: a real model end to end. `examples/qwen35` runs Qwen3.5-9B (4-bit) text generation on the
   library, model and cache as `Owned` values on a `Worker`, and checks it against mlx-lm 0.32.2. For
   three prompts the prompt's token ids and the first token are equal, the 20 highest scores after the
   prompt are within 0.125 (the model runs in bfloat16, where scores of this size are 0.0625 to 0.125
   apart), and 32 of 32 greedy tokens agree. The differences in the scores come from the gated delta
   layers alone: mlx-lm computes their recurrence with a Metal kernel of its own, the example with
   MLX's `fast::gated_delta_update`, and the two round differently in float32. The attention layers
   agree bit for bit.
   The model is outside the library on purpose: architectures are the engine author's business, the
   library has to make them easy to write. What writing one showed missing went in: `conv1d`,
   `logaddexp`, `fast::gated_delta_update`, `contiguous`, arithmetic with a scalar in the array's own
   element type, `memory::recommended_working_set`, and errors a job makes itself. Seen and still
   missing: `compile`, to fuse a chain of small operations into one kernel; writing into a slice of
   an array, for a KV cache that is allocated once; `synchronize`; making one `Owned` value from
   another.
   `synchronize` went in later, with the reason it is needed: memory that GPU work used is
   released a moment after the work's result is there, from a thread of Metal's, so a reading of
   the allocator's counters is only settled after it.
   Milestone 4.5 closes the two that cost speed, one at a time:
   - `Compiled` is `mx.compile`: a Rust closure from arrays to arrays that MLX traces once per kind
     of input and replays as fused kernels. MLX keeps the recordings per thread, so a `Compiled` is
     not `Send`, like an array, and lives with the model on its `Worker`; for the same reason the
     closure does not have to be `Send`. An error the closure returns comes back from the call as
     it is, and a panic inside it is caught at the C boundary and comes back as an error. The
     example compiles the element-wise chains mlx-lm compiles: the activations and the fade gate
     of the gated delta layers. Left out: the process-wide switches (`enable_compile`,
     `disable_compile`, the compile mode), because the safe API has no process-wide mutable
     defaults and the `MLX_DISABLE_COMPILE` environment variable does for debugging; declared
     state (`inputs=` and `outputs=` of the Python API), which exists for Python objects that a
     function mutates and which a Rust closure passes as arguments and results; and compiling
     functions with keyword arguments or gradients.
   Milestone 4.6, loading helpers, for what the example wrote by hand for every layer: array
   names put together with `format!`, and every array listed a second time to evaluate it.
   - `Params` is a checkpoint (one or more safetensors files, or a model directory) as a tree
     addressed by dotted path. A loader gets its subtree and takes `weight`; a missing array is
     an error with the full path; `finish` is an error listing what nobody took, apart from
     prefixes declared as ignored. Weights that are misnamed or unknown to the code fail the load.
   - `Linear` and `Embedding` are plain or quantized according to whether the checkpoint has
     `scales` for them, which is how mlx-lm decides. How a layer is packed comes from the
     `quantization` entry of `config.json`, with its per-layer entries, and is checked against
     the arrays' shapes and element types. Left unread, as an error for the layer concerned:
     `global_scale`, layers that quantize their input, and the older `quantization_config`
     formats mlx-lm converts on load.
   - `Parameters` is a trait with one required method that visits `(name, &Array)`. It is
     written by hand, one line per field; a derive macro would need a proc-macro crate and was
     left for when the hand-written form is felt.
   - Not a module system: no registry of layers, no training state, no gradients. The helpers
     load and hold weights for inference and stay on their thread like the arrays.
5. First runtime capability: yielding and priorities between models and requests on the GPU.
   Not designed yet. The measurements the design waits for are a program of the example,
   `sched_bench`; [sched-bench.md](sched-bench.md) says what each of them answers. With it came
   `memory::held`, the bytes behind the arrays a model or a cache holds.
6. Second: zero-copy hand-over between MLX arrays and Core ML.
