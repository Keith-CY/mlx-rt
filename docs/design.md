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
4. First runtime capability: yielding and priorities between models and requests on the GPU.
5. Second: zero-copy hand-over between MLX arrays and Core ML.
