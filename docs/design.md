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
| Models | Rust (`mlx-rt-models`), beside the library rather than in it | Architectures written on the binding (Qwen3.5, Gemma 4), a cargo feature each, and a registry from a checkpoint's `model_type` to a loader, which a program extends with architectures of other crates. An encoder (EmbeddingGemma 2, [embedding-gemma2.md](embedding-gemma2.md)) is a module beside them that the registry does not load: it has no cache and generates nothing, and is called in a step on a worker. A model that hears (Qwen3-ASR, [qwen3-asr.md](qwen3-asr.md)) is its text decoder to the registry and the batcher; its audio tower is called in a step, and its rows are a request's media, as an image's are |
| Chat | Rust (`mlx-rt-chat`), beside the library and independent of it | A checkpoint's tokenizer and chat template, chat requests to prompts, generated tokens to text |

The runtime uses MLX's internal classes on purpose: the C API exposes streams, a memory limit and little
else, and command submission, queueing between models, and buffer sharing with Core ML are not reachable
through it. The price is that every MLX release may need changes here, which is why the core is pinned and
shipped together with the library. The first part of the scheduling, the order of steps between them, needs
none of MLX's internals and is written in Rust, in `mlx-rt` (milestone 5).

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
| Building needs the Metal toolchain on every user's machine | Planned (milestone 10): prebuilt core as a release artifact, source build as the fallback |
| Shader library path baked in at build time and wrong after install | Planned (milestone 10): the shader library embedded in the binary and handed to Metal from memory |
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
   library has to make them easy to write. (The models written since, this one included, are a
   crate of their own beside the library, `mlx-rt-models`: an engine depends on the architectures
   it ships, each a cargo feature, and registers its own beside them.) What writing one showed missing went in: `conv1d`,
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
   The measurements it was designed from are a program of the example, `sched_bench`;
   [sched-bench.md](sched-bench.md) says what each of them answers. With it came `memory::held`,
   the bytes behind the arrays a model or a cache holds.
   The first version is done, in pure Rust above mlx-c: no change to MLX, no new C functions.
   - What there is to work with. Once `eval` is called, its thread cannot hand the GPU to anyone
     before it returns, and Metal has no public priority for a queue or a command buffer. So the
     unit a library above MLX can yield at is one evaluation, a decode step or a chunk of a
     prompt, and a priority can only decide which step starts next.
   - A `Worker` runs tasks. A task is a closure that the worker calls once per step and that
     returns `Step::More` or `Step::Done(result)`. After every step the worker runs a step of the
     most urgent task that has one (`Priority::Interactive`, `Normal`, `Background`); tasks of one
     priority take turns in the order they came. A step borrows values through its `Cx` (`with`,
     `with2`, `own`) and gives them back when it returns, so two tasks can alternate on one model.
     `Task` has `wait`, `cancel` and `set_priority`; a `TaskControl` does the same from other
     threads; a cancelled task's `wait` gives an error for which `Error::is_cancelled` is true.
     `run`, `submit` and their `_with` variants are tasks of one step at `Normal`, so alone on a
     worker they run in the order they were submitted, as before. `Owned` handles can be cloned
     now: a task keeps the values it uses alive, and a value is dropped on the worker when its
     last handle goes.
   - Promised, in the documentation of `Worker`: once a task has been submitted, no step of a
     lower priority starts before it has ended, has been cancelled or has been lowered;
     a cancelled task runs no further step. The worker picks the next step under the same lock
     under which tasks are queued, raised, lowered and cancelled, and a task waiting for its next
     step is always in the line of its priority, so the rule holds at every pick. Not promised:
     any bound in milliseconds (a task waits for the rest of the running step, plus what that step
     left running on the GPU); interrupting work already given to the GPU; anything about other
     processes, the window server or Core ML; progress of lower priorities under a constant load
     of higher ones; memory isolation.
   - `Prefill` reads a prompt as a task, one chunk per step. The loop is mlx-lm's: after each
     chunk the cache's arrays are evaluated and MLX's buffer cache is cleared, and the last piece
     is left for the step that makes the result. `ChunkSize::Fixed(n)` cuts the prompt as
     `tokens.chunks(n)`; `ChunkSize::Target { step, min, max }` sizes every chunk from the time of
     the one before, so that a step takes about `step`, in multiples of `min`. The default is a
     target of 300 ms with chunks of 128 to 2048 tokens. `Chunker`, the sizing on its own, is there
     for a task that reads a prompt its own way. On the small model of the tests, a prompt read by
     `Prefill` gives bit for bit what the same chunks read by hand give, and what the prompt read
     at once gives up to the rounding of sums taken in another order (by up to about 1e-6 in the
     scores). MLX's quantized matrix product takes a matrix-vector kernel (`qmv`) for a product of
     fewer rows than a limit that depends on the GPU, and that kernel sums each row in another
     order than the matrix-matrix ones. For the layers of the small model the limit is 14 on the
     M1 and M2 class of the CI runners and 33 on an M6, so pieces of 32 tokens give the bits of
     the prompt at once on the first and not on the second; the first product of the first layer
     already differs, with reduced float32 precision (`MLX_ENABLE_TF32`) on or off. Pieces of 48
     tokens or more, above every limit in MLX's table, give the same bits. Plain products,
     attention and the gated delta recurrence gave the same bits for every split tried.
   - Memory. `WorkerOptions` can have the worker give MLX's buffer cache back after it has been
     idle for a while, and measure each task's memory around its steps (`Task::memory`: the
     process's peak during the task's steps, and the most a step rose above what was held when it
     started). The figure belongs to the task only because one worker runs one step at a time.
     Both are off unless asked for, so a worker behaves as before. MLX's limits stay one for the
     process; a per-model limit is not something MLX or a wrapper can enforce.
   - The numbers the defaults come from. Indicative only: one run of `sched_bench` on
     Qwen3.5-9B (4-bit) on an M3 Ultra with 256 GB while the machine was under other load. A
     decode step took 12–20 ms; a prefill chunk of 2048 tokens about 2 s, of 512 about 0.5 s, of
     256 about 0.28 s. Against 2048-token chunks, chunks of 1024 kept 98 % of the throughput, 512
     85–92 %, 256 about 87 %, 128 71 %. With the prompt cut by hand into 512-token jobs on the
     worker as it was (first come, first served), a short request's first token came after at
     most 0.52 s (95th percentile), against 23 s with the prompt as one job. So 300 ms: chunks of
     about 256 tokens on that machine, a wait of about a third of a second for a request of a
     higher priority, for about a tenth of the prompt's throughput. During one long prompt MLX's
     buffer cache grew to 7.7–24.6 GiB without clearing and stayed at 0.8–3.0 GiB with
     `clear_cache` after every chunk, at 2.5–4.6 ms per call, about 1 % of a 300 ms step; so
     `Prefill` clears after every chunk unless told not to. `sched_bench sched` measures the
     scheduler itself the same way, for a run on a quiet machine to compare with these.
   - Several models share one worker in this version. Two workers each have their own Metal command
     queue and nothing decides between them: measured in the same run, a decode step took about
     800 ms next to the other worker's prefill against 12 ms alone, about 70 times as long. Hence the
     gate of the third part below; the task interface stays the same.

   The second part, yield points inside a step, is done the same way, in Rust above mlx-c.
   - What it is. A step that takes long, such as a chunk of a prompt read through all the layers
     of a model, calls `Cx::yield_point` between two layers with the arrays it has built so far
     (the stream and what the layer wrote to its cache). If the task has been cancelled, the yield
     point returns an error for which `is_cancelled` is true, and the step returns it. If the task
     is `Interactive`, nothing can be more urgent and the yield point returns at once. Otherwise
     it evaluates the arrays and, if a task of a higher priority than its own is waiting, runs
     that task's steps on the worker thread, inside its own step, until no task of a higher
     priority is left waiting; then the step goes on.
   - Why it evaluates whether or not anyone waits. A forward pass builds its graph in a few
     milliseconds and the GPU runs it when it is evaluated, at the end of the step. A yield point
     that evaluated only when someone waits would be passed while the graph is built, before the
     GPU has started, and a request arriving a moment later would wait for the whole step all the
     same. So the step is evaluated a layer at a time, and that is what a yield point costs when
     nobody waits: M5 of `sched_bench` measured exactly that, an evaluation at every layer
     boundary, and saw no cost on chunks of 256 tokens and a decode step 83 % longer. Yield points
     are for prefill, not for decoding, and at `Interactive` they cost nothing. The check whether
     a task is waiting is one atomic read: the worker keeps a mask of the lines that have tasks,
     updated under its lock whenever a line changes.
   - Borrowing. The steps let in run while the step that yielded holds its values, so values are
     borrowed through guards now, with the rules of a `RefCell` checked per value: `Cx::borrow`
     to read one (any number at a time), `Cx::borrow_mut` to change it (one, and no reader);
     `with` and `with2` borrow to change. A value borrowed to change it is out of the worker's
     table while the guard lives, and one borrowed to read it is shared through an `Rc`, so the
     table stays usable for the steps let in, with no `unsafe`. A step let in may read what the
     yielding step reads, which is what lets a request use a model while a prompt is read with
     it; it cannot have what the yielding step changes, nor change what it reads. Asking for such
     a value gives an error for which `Error::is_lent` is true. A step that returns that error is
     not ended: the worker sets it aside and calls it again, from its start, once the step that
     yielded has returned, and before that task's next step. So a step that can be let in should
     borrow before it changes anything of its own; `run_with`, the other jobs and `Prefill` do.
     A check at run time rather than a type-level design because which values a step names is
     known only when it runs: handles are numbers in a table that the yielding step and the steps
     let in share. Calling the step again rather than failing it because a request should not
     fail for having arrived while another task held what it needs.
   - Nesting. Only tasks of a higher priority than the yielding one are let in, never the same or
     a lower one, so steps nest at most two deep (a background step lets in a normal one, which
     lets in an interactive one).
   - Promised, in the documentation of `Worker`: at a yield point, a task of a higher priority
     that was waiting when it was reached starts before the yielding step goes on, it and every
     other task of a higher priority until none is left; a step let in that needs a lent value
     runs after the step, as above, and before any further step that is not more urgent than it:
     meanwhile the step's yield points let in only more urgent ones. The yield points of a
     cancelled task's running step return an error. Not promised: a bound in
     time (the wait is now the rest of a layer, however long the author's layers are); a task
     queued at the moment a yield point looks may be seen only at the next one.
   - `Prefill::spawn_yielding` hands the chunk and the last piece the step's `Cx`, borrows the
     model to read it and the cache to change it, and times a chunk without what was let in, so a
     time target still follows the prompt's own speed. The example engine reads every prompt this
     way, at the priority it is given, with a yield point after every layer but the last (after
     the last comes the evaluation of the step anyway). Its `--check` reads each prompt at
     `Normal`, where every yield point evaluates, and once more at `Interactive`, where none does,
     and requires the same bits. On the small model of the tests a prompt read with yield points
     gives the bits it gives without, and a request let in at one changes neither result.
   - What it leaves as a wait is one layer: in M5, a layer of a 2048-token chunk took 63 ms
     (median), the slowest layer of a chunk 118 ms (median over the chunks) and 214 ms at most,
     against about 2 s for the chunk. `sched_bench yield` measures the cost when nobody waits, a
     yield point by itself, and the first token of a request arriving during a prefill with yield
     points, for a run on a quiet machine.
   - Not in this version: the gate between workers (the third part); keeping one layer in flight,
     which would hide the cost of evaluating at every layer at the price of a second layer of
     wait; anything that needs MLX's internals, such as a hook inside its evaluation loop; ageing,
     so that waiting tasks of a low priority move up; admission of tasks by a memory budget.

   The third part, a gate between workers, is done the same way, in Rust above mlx-c.
   - What it is. Workers made with the same `Gate` (`WorkerOptions::gate`) pass a token between
     them, and only the worker that holds it runs a step. Each keeps its own thread, stream and
     Metal command queue, so the CPU work of several models (building graphs, sampling,
     detokenizing) overlaps and a model can go with its thread; the order of steps a worker keeps
     for its own tasks holds across all of them. Ungated workers do not change.
   - How. A mutex, a condition variable, and for every worker that waits a wish: the most urgent
     line of its tasks, or, while one of its steps is paused at a yield point, that step's line if
     it is more urgent; and a turn number. A worker's lines report their most urgent line to the
     gate, under the worker's lock, whenever they change, so a task waits at the gate from the
     moment it is queued. The holder looks under the gate's lock at the end of every step: it keeps
     the token unless another worker waits for a more urgent line, or for the same line once the
     holder has run a step; workers of one priority thus take turns, a step each, in the order they
     asked. At a yield point the holder reads an atomic mask of the lines that workers wait for,
     with no lock and no evaluation; if one is more urgent than the yielding step, it hands the
     token over and waits, and when the token comes back a paused step goes before others of its
     line. Before it hands the token over, a worker waits for the GPU to finish its work
     (`synchronize`), so the next holder finds the GPU free of it; a worker that keeps the token
     does not wait, and a decode loop one step ahead keeps its overlap.
   - Waiting is a wait on the condition variable. While a worker waits, its tasks can be queued,
     raised, lowered and cancelled, and a value whose last handle is dropped wakes it to drop the
     value and wait again.
   - No deadlock on drop or panic: a panic in a step is caught as before and the worker goes on
     deciding at the end of the step; a worker thread that ends, however it ends, leaves the gate
     and passes the token on if it held it. A step that waits for a task of another worker behind
     the same gate would wait forever, because it holds the token: `Task::wait` (and so
     `Worker::run`) refuses that with an error.
   - Promised, in the documentation of `Gate`: once a task has been submitted to a worker behind
     the gate, no step of a lower priority starts on any worker behind it before the task has
     ended, has been cancelled or has been lowered; at a yield point, a more urgent task waiting on
     any worker behind the gate runs before the yielding step goes on. Not solved: MLX's limit of
     ten command buffers in flight and its memory counters and limits are one for the process
     (behind a gate only the holder commits work, but other threads using MLX still count and still
     make the holder wait); other processes, the window server and Core ML; work outside steps,
     such as a value's destructor that evaluates something; waits other than `Task::wait` on a
     task of another worker behind the gate; any bound in time.
   - Tested with two and three workers for the order across workers, turns within a priority,
     yield points that hand the token over and get it back, raising a task while its worker waits,
     values dropped while a worker waits, a panic in a step, dropping a worker while it holds the
     token and while it waits for it, the refused wait, ungated workers next to a held gate; and a
     stress test of four workers with random priorities, steps, yield points and cancellations, in
     which no two workers ever run steps at the same time. `sched_bench`'s M3 now also runs its
     two jobs behind a gate.
   - Not in this version: a gate per resource, so that work on the Neural Engine (milestone 6) does
     not wait for the GPU's token; anything that needs MLX's internals; ageing; admission by a
     memory budget.
6. In progress: Core ML models on MLX arrays, for the Neural Engine, with the hand-over between them
   free of copies where the conditions allow, and a step that waits for Core ML while the GPU works
   for other tasks.
   - Where. The first part of the runtime layer: `runtime/`, C++ against MLX (`src/array.cpp`) and
     Objective-C++ against Core ML (`src/coreml.mm`, with automatic reference counting and no MLX
     header), behind C functions of this library (`mlx/rt/array.h`, `mlx/rt/coreml.h`) that are
     compiled into the mlx-c library (`runtime/runtime.cmake`, put there by `mlx-rt-sys`'s build
     script) and bound by bindgen with the rest. A pure-Rust bridge over the `objc2` crates would
     have done for this version, but every binding gets this through the C interface, and the
     next steps need MLX's classes (below). `mlx_rt::coreml` is the safe side.
   - The C functions. `mlx_rt_array_new_external` wraps memory MLX does not own and says whether
     MLX copied it; `mlx_rt_page_size`. `mlx_rt_coreml_available_devices`, `_compile`,
     `_model_load` / `_load_function` / `_free` / `_inputs` / `_outputs` / `_input` / `_output`, `_prepare_input`,
     `_prediction_new` / `_free` / `_set_input` / `_set_backing` / `_run` / `_start` / `_done` /
     `_output`; two functions for tests that give the addresses Core ML was given.
   - In Rust: `coreml::Model::load` (a `.mlmodelc`, or a `.mlpackage` compiled first; fixed shapes;
     Float16, Float32, Float64 and Int32), `Model::load_function` (one function, by name, of a
     model that has several: its inputs and outputs are that function's; macOS 15, an error before
     it; each function is a model of its own, as it is to Core ML), `Model::predict_now` (in a
     step, blocking the worker),
     `Model::predict` returning a `Prediction` whose `wait` the step returns as `Step::Wait` and
     whose `finish` reads the outputs in the next step, `Outputs` with a `Report` that says for
     every input and output what was copied and why (`Copied`), `coreml::devices`,
     `coreml::compile`; and `Array::from_external`.
   - What is copied, and when:

     | Direction | How | Copy on the host |
     |---|---|---|
     | MLX to Core ML | The array is evaluated on the worker, kept there (pinned) and given to Core ML as `MLMultiArray(dataPointer:shape:dataType:strides:deallocator:)` over its own memory; MLX does not reuse that memory while the pin is held, and the deallocator lets go of the pin | None if the array has the input's element type and is row-major without gaps; otherwise one, on the GPU, before: a conversion (`Converted`; Float32 to Float16 is one) or a contiguous copy of a view (`Contiguous`) |
     | Core ML to MLX | Each output gets page-aligned memory of whole pages (`mmap`), given to Core ML as its backing (`MLPredictionOptions.outputBackings`); if the result is that same object, MLX takes the memory with `allocator::make_buffer`, which is `newBufferWithBytesNoCopy` | None if Core ML used the backing and Metal took the memory; one if Core ML used memory of its own (`CoreMlAllocated`, a copy out of its multi-array) or Metal refused the memory (`Refused`) |

     Core ML's documentation says it may ignore a backing and that the way to tell is the identity
     of the object it returns (`outputBackings`, developer.apple.com/documentation/coreml/mlpredictionoptions/outputbackings);
     that is the check. Metal takes memory without a copy only from a page-aligned address
     (developer.apple.com/documentation/metal/mtldevice/makebuffer(bytesnocopy:length:options:deallocator:)),
     and MLX's own constructor over such memory copies without saying so when Metal refuses
     (`array(void*, Shape, Dtype, deleter)` in `vendor/mlx/mlx/array.cpp`): the runtime layer
     calls `make_buffer` itself so that a copy is reported. It also takes memory without a copy
     only from a page-aligned address, and only if the buffer then reads at that address: on the
     CI runner Metal accepted an address 64 bytes past a page boundary, which Apple does not
     document. MLX lets go of memory it took this way
     after the last array is gone and the GPU work that read it has completed, possibly on a
     thread of Metal's, so the function that frees it calls no MLX.
   - No copy on the host is not the same as no copy: inside a prediction Core ML may convert an
     input to Float16 or lay it out for the Neural Engine, and no API says when. Apple recommends
     IOSurface-backed Float16 buffers for that (WWDC22, "Optimize your Core ML usage",
     developer.apple.com/videos/play/wwdc2022/10027). Only a trace (the Core ML instrument's data
     lane) or a timing shows it.
   - Compute units: CPU only and CPU with Neural Engine. Core ML's modes with the GPU submit Metal
     work of their own, beside the worker's and outside the order of its steps and of a `Gate`,
     the case that `sched_bench` M3 measured as two threads on the GPU; they stay out until that
     work can be ordered. Without a Neural Engine, a model loaded for the CPU and the Neural Engine
     runs on the CPU, and Core ML does not say so; `coreml::devices` lists what it can use.
   - The waiting step. `Step::Wait(Wait)` takes a task out of the lines until its `Waker`, which is
     `Send`, is called or dropped, from any thread; it then goes to the back of the line of its
     priority. Meanwhile the worker runs other tasks' steps, whatever their priority, and behind a
     gate it does not ask for the token for that task. The promise in `Worker`'s documentation
     says so: no step of a lower priority starts before the task has ended, has been cancelled or
     lowered, except while it waits for work outside the worker. Cancelling a waiting task ends it
     at once; Core ML has no way to stop a prediction, so the prediction runs to its end and lets
     go of what it was given then. Arrays never leave the worker: Core ML gets memory and gives
     memory back, and the arrays it reads are pinned on the worker (`Cx::pin`) until it lets go of
     them, from whatever thread. Dropping the worker does not wait for that: the arrays still
     pinned then outlive it and are dropped when Core ML lets go of them, on Core ML's thread
     (#17; see milestone 6).
   - Threads. A `Model` is `Send` and `Sync`. Core ML's synchronous prediction is not thread-safe
     (WWDC23, "Improve Core ML integration with async prediction",
     developer.apple.com/videos/play/wwdc2023/10049), so the runtime layer serializes those of one
     model; the asynchronous one is, and its completion comes on a thread of Core ML's, where only
     a flag is set and the task woken.
   - The feature. `coreml`, on by default in `mlx-rt` and `mlx-rt-sys`; it compiles the Core ML
     source and links Core ML, CoreVideo and IOSurface (the last two for the Float16 surfaces of
     the next step). `default-features = false` leaves all of that out; CI checks that build with
     clippy. Requires macOS 14 (asynchronous prediction), which the build targets already.
   - Tested in CI, on a hosted runner (a virtual machine on an M1, macOS 15), where Core ML reports
     a CPU and a GPU ("Apple Paravirtual device") and no Neural Engine:
     with a small model made in a CI step by `tools/make_coreml_model.py` (coremltools 8.3.0,
     MIL builder; Float16 and Float32 inputs and outputs) rather than kept in the repository as a
     binary, and a second one with two functions, each loaded by name: each has its own inputs and
     outputs and computes its own values, `load` gives the default one, and a name the model does
     not have is an error. Inputs are read at the array's address and outputs are the memory Core ML was given,
     page-aligned and taken by MLX at that address; a Float32 input is reported converted, a
     broadcast reported made contiguous, an output left to Core ML reported copied, memory off a
     page boundary reported copied (`Refused`); values within Float16 tolerance of a reference computed from
     the model's formulas; both compute units; outputs outliving the model; errors for inputs that
     do not fit; a task waiting for a prediction and reading it in its next step, a background
     task running meanwhile, and cancelling while the prediction runs; external memory taken
     without a copy, released once after the GPU work that read it, and copied and released at
     once off a page boundary. The scheduling of waiting tasks is tested with a fake engine
     (`tests/wait.rs`). A first CI step prints the devices Core ML reports
     (`tools/coreml_devices.swift`).
   - Not tested in CI, which has no Neural Engine: anything it does, its numerics in Float16,
     whether Core ML still copies inside a prediction, timings, and GPU and Neural Engine work at
     the same time. The tests named `ane_` are ignored and run on a Mac that has one:
     `MLX_RT_COREML_TEST_MODEL=<dir>/tiny.mlpackage cargo test -p mlx-rt --test coreml -- --ignored ane_ --nocapture`
     (the model from `tools/make_coreml_model.py <dir>`; an absolute path, since the tests run in
     the crate's directory). The measurements are `crates/mlx-rt/examples/coreml_bench.rs`
     (`wrap`, `load`, `predict`, `beside`, commands in its first lines): copying against wrapping
     per MB, a load from a new path against a cached one, the first prediction against the steady
     state, and a decode-shaped GPU step alone and beside an encoder on the Neural Engine.
   - Run once on an Apple M6 with 32 GB (macOS 27.0.1; Core ML reports 32 Neural Engine cores),
     while the machine was shared with other work, so the numbers are a first look rather than a
     baseline. The `ane_` tests pass, and so does the full test suite since the chunked prefill
     test of `qwen35` allows for the rounding of its 32-token pieces on this GPU (above). Medians;
     ranges are over runs.
     - Where it runs. `tools/coreml_compute_plan.swift` (Core ML's `MLComputePlan`) puts all 48
       operations of the encoder (24 convolutions, 12 GELUs, 12 additions) on the Neural Engine
       when loaded for the CPU and Neural Engine, and on the CPU when loaded for the CPU only. The
       five operations of the test model are on the CPU in both: it is too small, and partly
       Float32, for the Neural Engine. So the `ane_` tests check the hand-over with a model loaded
       for the Neural Engine, not the Neural Engine's arithmetic; the encoder's numerics below do.
       The timings agree: 0.80 ms on the Neural Engine against 2.41 ms on the CPU, about 8 and 2.7
       TFLOP/s for its 6.4 GFLOP.
     - Numerics in Float16. The encoder on a Float16 input, against a float64 computation from the
       same weights (output RMS 10.4), predicted through coremltools: on the Neural Engine a
       relative L2 error of 0.27% and a largest error of 0.14; on the CPU only 1.4% and 0.67. The
       Neural Engine is the closer of the two.
     - Copies. The reports say no copy at the boundary on either unit: the Float16 input read at
       the array's address, the output the memory Core ML was given; an output left to Core ML is
       copied once, a Float32 input converted once. Whether Core ML copies inside a prediction is
       not visible from outside; with 128 KB in and out, a copy would take microseconds, under
       what the timings resolve (0.80 ms with the output in this library's memory, 0.83 ms left
       to Core ML, 0.96 ms with a Float32 input converted on the GPU first).
     - Timings. The encoder on Float16 [1, 512, 1, 128]:

       | | CPU only | CPU and Neural Engine |
       |---|---|---|
       | Load from a new path (Core ML specializes the model) | 52 ms | 431 ms |
       | Load from a path loaded before (95th percentile) | 0.18 ms (49 ms) | 8.9 ms (399 ms) |
       | First prediction after a load | 5.7 to 7.2 ms | 1.2 to 1.3 ms |
       | Prediction, steady | 2.41 ms | 0.80 ms |

       `compile` of the package took 23 ms. Handing memory over: at 256 MB, MLX takes
       page-aligned memory in 0.012 ms, against 9.0 ms for a `memcpy` and 5.6 ms for a Float32
       to Float16 conversion on the GPU; memory off a page boundary is copied (8.8 ms).
     - Beside the GPU. A decode step of 1 GB of Float16 weights takes 10.1 ms alone. With the
       encoder predicting in a loop at the same priority:

       | Encoder | Decode step | Encoder prediction |
       |---|---|---|
       | none | 10.1 ms | CPU 2.1 to 2.4 ms, Neural Engine 0.83 to 1.15 ms alone |
       | on the CPU, on the decode's worker | 9.9 to 10.7 ms | one per decode step |
       | on the CPU, on a worker of its own | 10.8 to 13.2 ms | 2.5 to 2.7 ms |
       | on the Neural Engine, on the decode's worker | 10.9 to 11.1 ms | one per decode step |
       | on the Neural Engine, on a worker of its own | 15.5 to 15.8 ms | 0.87 ms |

       The Neural Engine runs beside the GPU at its own speed (about 530 predictions during 30
       decode steps), but the decode, which is bound by memory bandwidth, takes about 55% longer:
       the encoder reads its 50 MB of weights at every prediction, near 60 GB/s, from the same
       memory. On the decode's worker the encoder gets one prediction per decode step and costs
       the decode 8 to 10%. So Neural Engine work is not free beside a decode, and the lane in
       front of Core ML (next) needs its limit in flight for that, not only its order.
     - A model keeps its latest inputs. From a model's second prediction on, Core ML keeps the
       inputs of its latest prediction until the next prediction or until the model goes, on both
       units. The pins of those inputs stayed on the worker until then, and dropping the worker
       waited for them: a test that kept a clone of its model across two predictions on
       short-lived workers never ended (#17). Now a worker that is dropped leaves the arrays still
       pinned behind: they outlive its thread, in a table of the library, and each is dropped when
       Core ML lets go of it, on Core ML's thread. That is safe because such an array is evaluated
       and nothing else can reach it once its worker has ended; dropping it only counts down
       references and gives its buffer back to MLX's allocator, which has a lock of its own. The
       memory comes back as before, at the model's next prediction or when it goes. The tests keep
       one model across predictions on short-lived workers again, on the CPU in CI and on the
       Neural Engine by hand. A long-lived worker that predicts in a loop holds one prediction's
       inputs too many, which is harmless.
   - A guide to what an engine puts around this, shipping a model for the Neural Engine as a package of
     data that is verified before use and falls back to MLX:
     [guide-neural-engine-packages.md](guide-neural-engine-packages.md).
   - Next, in this order: IOSurface-backed Float16 buffers (`MLMultiArray(pixelBuffer:shape:)`,
     `kCVPixelFormatType_OneComponent16Half`) as inputs and output backings, wrapped by MLX at the
     surface's base address, kept only if the measurement shows that they beat page-aligned host
     memory on the Neural Engine; a lane in front of Core ML that orders Neural Engine requests by
     priority with a limit in flight; Core ML's GPU units once there is a way to order their work.
     Not planned for now: flexible and enumerated shapes, `MLState` (its buffers are Core ML's),
     and batch predictions (backings are ignored there). Core AI is milestone 7.
7. In progress: Core AI models on MLX arrays, beside Core ML. Core AI is the framework Apple
   introduced at WWDC26 for neural networks on the CPU, GPU and Neural Engine (session 324, "Meet
   Core AI", developer.apple.com/videos/play/wwdc2026/324; documentation at
   developer.apple.com/documentation/coreai). What follows separates what Apple's documentation
   says from what is inferred from it; the inferences are the open questions at the end.
   - What the documentation says.
     - Availability: macOS 27.0 (iOS, iPadOS, Mac Catalyst, tvOS, visionOS and watchOS 27.0 too).
       The reference exists in Swift only; Core ML's pages have an Objective-C variant, Core AI's
       do not.
     - Core ML is not deprecated on macOS 27: no Core ML symbol carries a deprecation, and its
       overview now ends "If your app integrates AI models using the latest architectures and
       inference techniques, see Core AI", while Core AI's overview sends "model types other than
       neural networks, such as decision trees" to Core ML. So milestone 6 stays, and is the only
       route before macOS 27.
     - Models: `AIModel(contentsOf:options:)` loads a `.aimodel` (a portable directory) or an
       `.aimodelc` (compiled ahead of time by `xcrun coreai-build compile`, one per device
       architecture, named after `AIModel.deviceArchitectureName`). Loading specializes the
       model for the device and caches the result in `AIModelCache.default`, "the shared cache
       scoped to your app bundle"; `AIModelCache.model(for:options:)` returns a cached one or
       `nil` without specializing, `AIModel.specialize` specializes without loading, bookmarks
       survive deleting the source. A model holds one or more named `InferenceFunction`s, which
       own the weights and intermediate buffers, are `Sendable` and may run from several tasks at
       once. Inputs and outputs may have dynamic dimensions (`?`); `expectFrequentReshapes`
       skips the per-shape optimization for a sequence that grows by one token.
     - Making models: `coreai-torch` (PyPI, Python 3.11 or later, PyTorch 2.8 or later) converts a
       `torch.export` program; `coreai-core` (PyPI 1.0.0, wheels for macOS 26 arm64 and Linux
       x86_64, Python 3.11 to 3.15, no PyTorch) builds a graph directly and saves an `.aimodel`
       (apple.github.io/coreai-torch, "Constructing a CoreAI Graph"), and has a runtime of its own
       in the package that runs on the CPU only ("the in-package Core AI runtime doesn't support
       delegates"; the system's is used on macOS with `USE_OS_COREAI=1`). `coreai-opt` compresses
       PyTorch models before conversion. No document describes loading or converting an
       `.mlpackage` or `.mlmodelc`.
     - Values: `NDArray` owns its memory (row-major by default, any strides, an
       `InterleaveLayout`); element types include Float16, BFloat16, Float32, the 8- and 4-bit
       floats and integers from 1 to 128 bits. Over memory it does not own there are views:
       `NDArray.RawView` and `MutableRawView` over a `RawSpan`, an `MTLBuffer` ("must have `shared`
       storage mode"; byte offset, shape, strides) or a locked `IOSurface`. They are
       non-escapable and "unsafe": the caller keeps everyone else off the memory while a view
       lives. Over plain virtual memory "you may incur a copy of the view into the required memory
       primitive if it cannot be toll-free converted". No alignment is stated.
     - Running: `InferenceFunction.run(inputs:states:outputViews:) async throws`. Inputs are
       `NDArray`s or views (`InferenceFunction.Inputs`); outputs either come back as new arrays,
       row-major and contiguous, or are written into views the caller passes (`outputViews`);
       states are views "read, and updated in-place during inference", which is how a KV cache is
       carried (session 324). `NDArrayDescriptor.preferredStrides` are "the strides that avoid
       data layout transformations during inference"; other strides are accepted at the price of
       a copy.
     - Compute units: `SpecializationOptions.default` (all units, chosen for the lowest
       latency), `.cpuOnly`, or `init(preferredComputeUnitKind:)`, which falls back to the other
       allowed units for operations the preferred one cannot run. `allowedComputeUnitKinds` is
       read-only. There is no "CPU and Neural Engine" set as in Core ML.
     - Metal: `ComputeStream(commandQueue:)` "will encode its work to the provided command
       queue", and `InferenceFunction.encode(inputs:states:outputViews:to:)` puts an inference on a
       stream and returns `AsyncValue`s, futures that later encodes take as inputs and that are
       awaited to read the result; `AsyncValue(unsafeBuffer:...)` and `AsyncMutableValue` wrap
       a shared `MTLBuffer` the same way. `ComputeStream.currentWorkCompleted()` waits for what
       was encoded.
     - Nothing is said about cancelling an inference, or about whether Core AI copied an input.
   - What it would change here, if the open questions below come out right:

     | | Milestone 6, Core ML | Core AI |
     |---|---|---|
     | Inputs | `MLMultiArray` over a pinned array's memory | A view over the pinned array's own `MTLBuffer`: MLX allocates shared buffers (`vendor/mlx/mlx/backend/metal/allocator.cpp`), so no address or page condition |
     | Outputs | A backing Core ML may ignore; detected by identity | `outputViews` over a buffer from MLX's allocator, made an array afterwards; whether Core AI may still write elsewhere is not documented |
     | KV cache | `MLState`, whose buffers are Core ML's (left out) | States as views over MLX buffers, so a cache can be MLX arrays that both sides use |
     | GPU | Left out: its work is outside the worker's order and the `Gate` | Possibly allowed: work encoded on the worker's own command queue, inside a step |
     | Neural Engine without the GPU | `CpuAndNeuralEngine` | Not expressible; only CPU alone, a preference, or all |
     | Copy report | Host copies, and whether the backing was used | Host copies, and whether the strides were the preferred ones; nothing about copies inside Core AI |

   - Goals: run a Core AI function as a step of a task on a `Worker`, with the same promises as
     milestone 6: arrays stay on the worker, inputs pinned until Core AI lets go, the wait is a
     `Step::Wait`, a report of what was copied; states that are MLX arrays; Core AI's GPU work
     inside the order of steps and the `Gate`, or no GPU; on macOS before 27, or without the
     feature, Core ML as before.
   - The shim. A Swift file, `runtime/src/coreai.swift`, behind C functions in
     `mlx/rt/coreai.h`, named like milestone 6's: `mlx_rt_coreai_available` (macOS 27 or later
     at run time, checked with `#available`), `_available_units`, `_model_load` (path, units,
     cache directory) / `_free` / `_functions`, `_function_load` / `_free` / `_inputs` /
     `_outputs` / `_states` / `_descriptor` (shape, element type, preferred strides, dynamic
     dimensions), `_prediction_new` / `_set_input` / `_set_output` / `_set_state` / `_start` /
     `_done` / `_output` / `_free`, and `_encode` for the ordered GPU path. The memory functions
     take an `MTLBuffer` and a byte offset that `array.cpp` takes from the pinned array; Swift gets
     the buffer as an unretained pointer and builds the `RawView`s inside the task that runs,
     because views are non-escapable and cannot be kept between C calls. `@_cdecl` functions are
     synchronous: `_start` starts a `Task` that awaits `run` and calls a C completion (function
     pointer and context, as milestone 6's) that sets a flag and wakes the step. What crosses into
     the task is wrapped in `@unchecked Sendable` structs of plain pointers; the model and the
     function are `Sendable` already. Swift errors become the runtime's error strings.
   - Building. CMake's Makefile generator, which the `cmake` crate uses, does not compile Swift,
     so `mlx-rt-sys`'s build script runs `swiftc -parse-as-library -emit-library -static`
     itself and links the result with the Swift runtime of the OS (`/usr/lib/swift`). The
     feature is `coreai`, off by default, because it needs the macOS 27 SDK (Xcode 27); the
     deployment target stays macOS 14, every Core AI call sits under `#available(macOS 27, *)`,
     and the framework is linked weakly, so one binary runs on older systems and reports Core AI
     unavailable there. In Rust, `mlx_rt::coreai` mirrors `mlx_rt::coreml` (`Model::load`,
     `Function`, `predict` returning a `Prediction` to wait for, `Outputs` with a `Report`), and a
     small `neural::Model` takes an `.aimodel` and an `.mlpackage` of the same model and uses
     the first that loads: Core AI when it is available, Core ML otherwise. The formats differ, so
     the fallback needs both files; there is no conversion between them.
   - Compute units, in two steps. First `CpuOnly` alone, and `All` only through the ordered path:
     the inference encoded with `encode` on a `ComputeStream` made over the command queue of the
     worker's MLX stream (reachable from MLX's current command buffer), inside a step that holds
     the `Gate`, after MLX's pending work has been committed, and the step waiting on the result as
     a `Step::Wait`. A preferred Neural Engine is offered only once the measurements say where its
     fallback work runs. (The plan before the measurements; what was built from them is in
     "Compute units, from the answers" below: `All` is gone.)
   - Open questions, each to be answered on the machine with a Neural Engine before the API is
     fixed:
     1. Does Core AI keep to the views it is given: are inputs read and outputs and states written
        at the `MTLBuffer`s passed, or copied? The Core AI instrument's data and a test that
        compares addresses (as milestone 6's) should tell.
     2. With a `ComputeStream` over the worker's queue, does all of Core AI's GPU work go to that
        queue, and how is Neural Engine work ordered against it? Does `run`, without a stream, use a
        queue of its own? MLX's buffers are created with untracked hazards, so Core AI must not read
        them before MLX's writes complete; the shim commits and waits first unless the answer
        allows less.
     3. Where does specialization cache for a program that is not an app bundle, and how long
        does it take for a small and a large model; is an `.aimodelc` from `coreai-build` worth
        shipping?
     4. What does cancelling the Swift task do to a running inference? Until known, as with Core
        ML: the inference runs to its end and lets go of its inputs then.
     5. Is a function safe to run from two workers at once with different states (the
        documentation says a function may run from several tasks)?
     6. Are the preferred strides of common models row-major? If not, inputs are copied on the GPU
        into the preferred layout before, and reported as such.
     7. What units does the hosted runner's virtual machine report?
   - Tests. CI: a job on GitHub's `xcode-27` runner (an arm64 virtual machine with macOS 27.0.1,
     Xcode 27.0 to 27.2, Rust 1.100 and Python 3.15, per actions/runner-images) builds with
     `coreai`, prints the units Core AI reports (`tools/coreai_devices.swift`), makes a small
     model with `tools/make_coreai_model.py` (pinned `coreai-core`, no PyTorch, nothing
     checked in) and runs the CPU-only tests: values against the formulas, the report,
     outputs and states written into MLX arrays, errors for wrong shapes and types, a waiting
     task with a background task beside it, cancelling while an inference runs, and Core AI
     reported unavailable when the shim is told to act as on an older system (on the calling
     thread only, so that the other tests may run beside it). The `macos-15` job
     goes on building without the feature, and with `coreai` it must fail clearly, not link
     wrongly. The reference values can also come from `coreai-core`'s own runtime. By hand, on
     the Mac with macOS 27 and a Neural Engine: the tests named `ane_` and a `coreai_bench` with
     the same model through Core ML and Core AI — time to load the first time and from the cache,
     steady-state inference, copies seen in a trace, a decode-shaped MLX step alone and beside an
     inference with the GPU allowed through the ordered path, and the answers to the questions
     above.
   - Where it stands. Built as planned, with these differences in the shim: one setter,
     `mlx_rt_coreai_prediction_set` (kind: input, output or state; the value's index; the
     `MTLBuffer`, byte offset and shape; a pin and its release), in place of three; values
     described by `_function_count` and `_function_value` (name, element type, shape with `-1` for
     a dynamic dimension, preferred strides); `_prediction_finish` checks that each output came
     back in the buffer it was given and copies it there otherwise, and reports it; the cache
     directory argument is reserved (`NULL`), since Core AI's own cache is the only one it
     offers. In Rust: `coreai::{is_available, units, Model, Function, State, Prediction, Outputs,
     Report}`, `Function::predict_now`, `predict` (a `Step::Wait`) and `predict_ordered` (the
     ordered path, which first waits for the worker's MLX stream, then encodes on a
     `ComputeStream` over its command queue), and `neural::Model`. A model loaded with a preferred
     unit runs only through `predict_ordered`. The program needs `MACOSX_DEPLOYMENT_TARGET` 14.0 and a run
     path to `/usr/lib/swift` (both in the workspace's `.cargo/config.toml`), since Rust's default
     target of 11.0 makes the Swift runtime libraries load from `@rpath`.
   - Answers, from the CI job (an M1 virtual machine with macOS 27.0.1, CPU only) and from an
     Apple M6 32 GB with macOS 27.0.1 and Xcode 27.2 (by hand: the `ane_` tests, `coreai_bench`,
     and `tools/coreai_probe.swift` with the models of `tools/make_coreai_probe_models.py`). "Seen"
     is what a run printed or asserted, "inferred" is not checked. Another program used the Neural
     Engine and about half a CPU core during the runs on the M6 (`ANECompilerService` was idle
     during them), so its timings are preliminary. On the M6, Core AI reports the CPU, the GPU and
     the Neural Engine, and `deviceArchitectureName` "h18g".
     1. Copies. It depends on the call and the unit (seen, by timing with 256 MB values and in
        Instruments' Time Profiler):
        - `run` on the CPU (`.cpuOnly`) reads and writes the views in place: an input as a view
          over a shared `MTLBuffer`, over page-aligned memory or over memory 2 bytes off a page
          costs what an `NDArray` of Core AI's own does (3.9 to 4.1 ms for a 256 MB row sum; a
          `memcpy` of 256 MB takes 8.3 ms), and an output view costs nothing either.
        - `run` with the GPU or the Neural Engine allowed copies the views, a shared `MTLBuffer`
          included: a 256 MB input costs 14 to 23 ms more than an `NDArray` (22 ms against 5.4 ms
          with `.default`), a 256 MB output view 26 to 37 ms more than an output returned (42
          against 4.9 ms with the GPU preferred). The profile shows the time in `_platform_memmove` called
          from CoreAIRuntime (in an IOSurface completion callback), about 650 of 980 samples.
        - `encode` with `AsyncValue(unsafeBuffer:)` and `AsyncMutableValue(unsafeBuffer:)` over
          shared `MTLBuffer`s copies neither: with the GPU preferred, 9.8 ms with the output
          written into the buffer and 9.5 ms with it returned, and one `memmove` sample in the
          whole profile.
        So the shim's two routes are the copy-free ones: `run` for the CPU alone, `encode` for any
        other unit.
        A `run` with the GPU or the Neural Engine would copy, which is one more reason to keep
        those units to the ordered path. Outputs and states came back in the buffers given on
        every unit (seen: the `ane_` ordered test and the bench report no copy). With every unit
        the preferred strides of a Float32 [1, 4] value are [16, 1] and `minimumByteCount` is 64
        (rows padded to 64 bytes), but Core AI wrote no byte past an output's 16 bytes and ran with
        an output buffer of exactly 16 bytes (seen, on all four unit choices).
     2. The queue. The probe replaced Metal's command buffer `commit` and event methods with
        logging ones, labelled the stream's queue, and put GPU work on that queue before and after
        an inference of the encoder:
        - GPU preferred: `encode` returns in 0.3 ms and every command buffer of the inference is
          on the given queue (5 commits there, none elsewhere; seen). Work committed before it
          on the queue is waited for (a fill that ended 100 ms later was in the input) and work
          after it sees the output (seen). Without a stream, `run` uses a Metal 4 queue of its
          own (seen).
        - `.default` (the library's `All`): Core AI chose the GPU for the encoder (2.2 to 2.4 ms;
          Metal work, no Neural Engine activity in the Core AI instrument's hardware track), but
          its compute went to a queue of its own (3 commits there; 2 on the given queue, each
          signalling a shared event; seen). `encode` blocks the calling thread until the work
          already on the given queue has ended and the inference has run (it returned 0.6 to
          2.4 ms after a 100 ms fill on the queue ended; seen), so the order holds both ways, but the worker's
          thread waits inside `encode` and the GPU work is not on the worker's queue.
        - Neural Engine preferred: `run` does no Metal work at all (seen). `encode` runs the
          inference at once, blocking the caller for about 1 ms, and does not wait for work
          already on the given queue: the inference read the input before a fill on the queue
          wrote it (seen, three times out of three). Work put on the queue after `encode` returns
          sees the output, since the inference has ended by then. So Neural Engine work is not
          ordered after GPU work on the stream, and the shim's wait for the worker's MLX stream
          before encoding is required, not a precaution.
        For the library: `All` through `encode` is ordered but is not "all of Core AI's GPU work on
        the worker's queue"; the GPU preferred is. That is the case for offering "GPU preferred"
        instead of `All` on the ordered path, which is what was done (below).
     3. The cache. A program that is not an app bundle caches under
        `~/Library/Caches/coreai-cache/<OS build>/<program name>/<model hash>/<options hash>`
        (seen). The key is the model's content, not its path: a copy of the `.aimodel` at a new
        path loads from the cache (1.7 ms median, CPU) and the same model has the same hash in two
        programs. A test binary's name has Cargo's hash in it, so every rebuild of it specializes
        again. Timings (first load, then later loads):

        | Model | CPU only | `.default` | GPU preferred | Neural Engine preferred |
        |---|---|---|---|---|
        | Encoder, 50 MB | 88 ms, 0.7 ms | 110 ms, 9.8 ms | | 607 ms, 4.0 ms |
        | Encoder, 384 MB | 482 ms, 2.5 ms | 294 ms, 55 ms | 258 ms, 52 ms | 74.8 s, 8.5 ms |
        | 384 MB, `.aimodelc` | | 223 ms, 54 ms | 153 ms, 55 ms | 67 ms, 10 ms |

        `xcrun coreai-build compile --architecture h18g --preferred-compute neural-engine` took
        109 s and wrote 768 MB; without `--preferred-compute`, 0.6 s and 384 MB. An `.aimodelc`
        is found in the cache before its first load (`AIModelCache.model(for:options:)` returns
        it). So an `.aimodelc` is worth shipping for a large model meant for the Neural Engine
        (75 s to 67 ms on the first launch), and not for the CPU or the GPU, where the first
        specialization takes a fraction of a second. It is one file per architecture and doubles
        the download.
     4. Cancelling. Cancelling the Swift task that awaits `run` does not stop the inference: with
        the 384 MB encoder (54 ms on the CPU, 20 to 23 ms with `.default` and the GPU, 12 to 19 ms
        on the Neural Engine), cancels at 1.5 to 20 ms all returned the full outputs when the
        inference would have ended anyway, with no `CancellationError`, and the next inference
        took its usual time (seen on the CPU, the GPU and the Neural Engine). The shim's handling
        (the inference runs to its end, then the pins are let go) is the right one.
     5. Seen on the CPU: one function ran from two workers at once with states of their own, for
        20 rounds, with the right values on both. Not rechecked on the M6 for the other units.
     6. Preferred strides. For the encoder (Float16 [1, 512, 1, 128]) and the row sums, row-major
        on every unit (seen). For the test model with the GPU or the Neural Engine allowed, a
        Float32 [1, 4] value prefers [16, 1]: different only in a dimension of size 1, which the
        library already treats as row-major (`prefers_row_major`), so nothing is copied (seen: the
        `ane_` report). Inferred: values whose rows are not a multiple of 64 bytes, in a dimension
        larger than 1, would prefer padded rows on those units.
     7. Seen: `cpu` alone, and `deviceArchitectureName` "unknown". Core ML on the `macos-15` runner
        reports the CPU and a paravirtual GPU.
     8. Which unit runs what. Core AI has no compute plan in its interface (seen in the macOS 27.2
        SDK: no plan type; `SpecializationOptions` has only `allowedComputeUnitKinds` and
        `preferredComputeUnitKind`), and `coreai-build inspect --compute --ops` lists the
        operations and the element types, not units. The Core AI instrument names the delegate
        (MPSGraph for the encoder on every choice, as one "streaming function", so no split per
        operation) and its hardware tracks show the unit: Neural Engine intervals with the Neural
        Engine preferred, MPSGraph command buffers on the GPU with `.default` and with the GPU
        preferred (seen). `.default` did not choose the Neural Engine for the encoder even though
        it is faster there (0.97 against 2.2 ms).
   - Compute units, from the answers. `coreai::ComputeUnits` is three choices, each with the one
     route that copies nothing:

     | Choice | Core AI option | Route | Why |
     |---|---|---|---|
     | `CpuOnly` | `.cpuOnly` | `run` (`predict`, `predict_now`) | Reads and writes the views in place; no Metal work |
     | `PreferGpu` | `preferredComputeUnitKind: .gpu` | `encode` only (`predict_ordered`) | Every command buffer on the worker's queue, after the work before it and before the work after it; `encode` returns in 0.3 ms |
     | `PreferNeuralEngine` | `preferredComputeUnitKind: .neuralEngine` | `encode` only (`predict_ordered`) | `AsyncValue`s over the arrays' buffers, no copy; Core AI does not wait for the queue, so the library completes MLX's work first; `encode` blocks for the inference |

     `predict_ordered` always completes the worker's MLX stream before encoding
     (`mlx_rt_gpu_queue` synchronizes it, and every input is evaluated when it is prepared): with
     the GPU preferred that only commits MLX's open command buffer ahead of Core AI's, with the
     Neural Engine preferred it is what keeps the inference from reading inputs not yet written.
     `predict` and `predict_now` refuse a model with a preferred unit, in Rust and in the shim
     (`mlx_rt_coreai_prediction_start` fails for it): `run` would copy every value, and with the
     GPU its work would go to a queue of Core AI's own.

     `All` (`.default`) was removed: given the worker's queue, its compute still went to a queue
     of Core AI's own, `encode` blocked the worker until the inference had run, and it chose the
     GPU (2.2 ms) over the Neural Engine (0.97 ms) for the encoder. In the C header its value (1)
     is retired, so a caller built against the old header gets an error, not another unit.

     `neural::Units` follows: `Cpu` (Core AI `CpuOnly`, Core ML `CpuOnly`), `NeuralEngine` (Core AI
     `PreferNeuralEngine`, Core ML `CpuAndNeuralEngine`) and `Gpu` (Core AI `PreferGpu`). Core ML has
     no GPU mode whose work keeps to the worker's order (milestone 6), so `Gpu` through Core ML
     runs on the CPU, and `neural::Model::units` says `Cpu`: a fallback that is reported rather than
     an error, since a `neural::Model` is there to run wherever it is loaded.
   - The three choices on the Apple M6 32 GB (macOS 27.0.1; nothing else on the Neural Engine this
     time, so the times are lower than the preliminary ones below). Seen with the `ane_` tests,
     `coreai_bench` and `tools/coreai_probe.swift`:

     | | `CpuOnly` | `PreferGpu` | `PreferNeuralEngine` |
     |---|---|---|---|
     | Copies (library report; 256 MB probes) | None | None; encode 3.8 ms with a 256 MB input over a buffer, 9.4 ms over an `NDArray`; 256 MB in and out 5.4 ms against 30 ms with `run` | None; 4.1 against 6.7 ms; 9.0 against 33 ms |
     | Command buffers of the inference | No Metal work | All on the worker's queue | No compute on any queue other than the worker's (3 commits there, the probe's own blit and two event signals) |
     | Work before it on the queue | Waited for by the library | Waited for by Core AI as well (an input written by a 57 to 75 ms fill was read after it, 3 of 3) | Not waited for by Core AI (the inference read the unwritten input, 3 of 3); `predict_ordered` completes MLX's work first, and the `ane_` test with 0.5 TFLOP of MLX work before the inference agrees with the reference |
     | `predict_ordered` / `predict` returns in | 0.005 ms (`predict`) | 0.28 ms (0.37 ms in the test) | 0.76 ms (0.81 ms in the test): the inference has run |
     | Encoder, steady | 1.94 ms | 1.99 ms alone; 0.80 ms after the decode's warm-up | 0.79 ms alone; 0.69 ms after it |
     | First load from a new path, 50 MB encoder | 99 ms | 70 ms | 608 ms |
     | Beside the decode (7.7 ms alone): decode step, encoder on a worker of its own | 8.4 ms, encoder 2.39 ms | 8.0 ms, encoder 5.4 ms | 10.2 ms, encoder 1.00 ms (306 in 30 steps) |

     Core ML on the same run: CPU 2.01 ms, CPU and Neural Engine 1.76 ms alone and 0.94 ms beside
     the decode, which then took 11.6 ms. On its own worker the Neural Engine preferred costs the
     decode about 33% for 10 inferences a step; Core ML 51% for 12. On the decode's worker every
     route leaves the decode at 7.5 to 8.0 ms, since the encoder runs between decode steps.

   - Core AI against Core ML on the M6, the encoder (Float16 [1, 512, 1, 128], 12 blocks); the
     Core AI "Neural Engine preferred" route was a local experiment, not in the library (`run`,
     with a unit choice added to the shim for the measurement):

     | | Core AI | Core ML |
     |---|---|---|
     | Load from a new path, CPU only | 88 ms the first time, 1.7 ms for a copy of a model seen before | 55 ms each time |
     | Load from a new path, Neural Engine | 607 ms the first time, 5.4 ms for a copy | 418 to 444 ms each time |
     | Load from the same path again, CPU only | 0.7 ms | 0.19 ms |
     | Load from the same path again, Neural Engine | 4.0 ms | 11 ms |
     | Prediction, steady, CPU only | 2.33 ms | 2.41 ms |
     | Prediction, steady, Neural Engine | 0.97 to 0.99 ms | 1.34 to 1.45 ms alone, 0.87 ms beside the decode |
     | Prediction, steady, `.default` (GPU, ordered path) | 2.19 to 2.37 ms | |

     Beside the decode step (1 GB of Float16 weights, 10.2 to 10.7 ms alone), the encoder at the
     decode's priority:

     | Encoder | Decode step, same worker | Decode step, worker of its own | Encoder on its own worker |
     |---|---|---|---|
     | Core AI, CPU only | 10.6 ms | 12.1 ms | 2.36 ms |
     | Core AI, `.default` (GPU, ordered path) | 10.7 ms | 14.6 ms | 5.9 ms |
     | Core AI, Neural Engine preferred | 10.7 ms | 14.7 ms | 0.97 ms (445 in 30 steps) |
     | Core ML, CPU only | 11.1 ms | 12.0 ms | 2.39 ms |
     | Core ML, CPU and Neural Engine | 11.1 to 11.3 ms | 15.4 ms | 0.87 ms (521 in 30 steps) |

     Core ML beside the decode agrees with milestone 6's numbers on this machine (0.87 ms a
     prediction, the decode from 10.1 to 15.5 to 15.8 ms); alone it predicted in 1.34 to 1.45 ms
     today against 0.80 ms then, which the other program on the Neural Engine may explain. On the
     Neural Engine the two are close: Core AI 0.97 ms alone and beside, Core ML 0.87 ms beside;
     the decode takes 44% longer beside Core AI and 51% beside Core ML, which made 15% more
     predictions in the same time, so the cost per prediction is about the same and comes from
     memory bandwidth, as in milestone 6. With the GPU (`.default`), the encoder and the decode
     share the GPU: the encoder's time more than doubles and the decode takes 40% longer.
   - Not in this milestone: images (`CVPixelBuffer` values), `LanguageModelSession` and the
     Foundation Models framework, Core AI's custom Metal kernels, compression (`coreai-opt`), and
     downloading or choosing `.aimodelc` files per architecture.

## Next milestones

Milestones 1 to 7 made the library able to run one model of one family well, next to others, on
the GPU and the Neural Engine. The next four are what an author of a local inference engine on
Apple silicon still has to write by hand, or cannot write at all, before an engine on this library
can serve the models people run today to several clients at once and ship as one file:

| # | What | Why first | Size |
|---|---|---|---|
| 8 | Kernels and operations for more model families | Every later milestone runs models that need them: mixture-of-experts layers, vision and audio encoders, and a paged attention kernel for 9 | L |
| 9 | Serving runtime: continuous batching, a KV cache store, memory accounting | What turns a model on a `Worker` into a server for several clients | L |
| 10 | Shipping form: prebuilt core, embedded shader library, one executable, a size budget, MLX upgrades | What a downstream engine needs to be installed and kept current | M |
| 11 | Reference engine and public benchmarks | Proves 8 to 10 together, on public models, against public baselines, with numbers fixed beforehand | L |

The rules of the first milestones stay: architectures belong to the engine author and stay out of
the library (examples show them); arrays are not `Send`; no process-wide mutable defaults in the
safe API; every promise is written down with what is not promised; CI runs on GitHub's hosted
`macos-15` (an M1 virtual machine with a CPU and a paravirtual GPU, a few GB of memory, no Neural
Engine) and `xcode-27` runners, and what needs a real Mac is a test or a program run by hand,
named as such. Sizes: S is days, M a week or two, L several weeks.

### 8. Kernels and operations for more model families

Today the library has what a dense decoder-only text model needs (milestone 2 and what milestone 4
found missing): about 75 of mlx-c's 267 operation functions and 5 of its fast functions. Mixture-of-
experts models, vision-language models and audio models need more, and some of what they need is
not an operation at all but a kernel that the model's authors wrote themselves, as mlx-lm did for
the gated delta recurrence. This milestone has seven parts.

**8a. Custom Metal kernels from Rust.**

- Goals. What `mx.fast.metal_kernel` is in Python and `MLXFast.metalKernel` in Swift: a kernel
  body in Metal Shading Language, named inputs and outputs, a grid and a threadgroup size,
  template arguments (integers, booleans, element types), the shapes and element types of the
  outputs, an optional value the outputs are filled with first, and whether inputs are made
  row-contiguous before the call. As safe API, usable inside a `Compiled` closure like any other
  operation, with its errors (a kernel that does not compile, a wrong number of inputs) as
  `Result` values rather than aborts.
- What is there to work with. mlx-c 0.8.0 has `mlx_fast_metal_kernel_new` (name, input and output
  names, source, header, `ensure_row_contiguous`, `atomic_outputs`), a config object
  (`_config_add_output_arg`, `_add_template_arg_{int,bool,dtype}`, `_set_grid`,
  `_set_thread_group`, `_set_init_value`, `_set_verbose`) and `mlx_fast_metal_kernel_apply`. MLX
  compiles the generated source into a Metal library once per process and keeps it under a name
  made of the kernel's name, a hash of its source and the compile options
  (`vendor/mlx/mlx/backend/metal/custom_kernel.cpp`); the generated source includes the template
  arguments and, for inputs that are not row-contiguous, their shapes, so every distinct
  instantiation is compiled once and reused after.
- Design sketch. The kernel object holds strings and a C++ function object, no array, so it can
  be built once and shared: `MetalKernel` is `Send` and `Sync` if the C++ side is safe to call
  from two threads (to be checked, below), and a model keeps it in a field or a `OnceLock`. The
  outputs it returns are arrays of the calling thread, like every other operation. Caching of the
  compiled kernel is MLX's, per process, keyed by source; what the library adds is that building
  the descriptor and the C strings happens once per kernel rather than once per call, and a
  counter of first-use compilations (`MetalKernel::compilations`), so an engine can tell a kernel
  that recompiles every step because its template arguments vary with the sequence length.
- Public API:

  ```rust
  pub struct KernelSource<'a> {
      pub name: &'a str,
      pub inputs: &'a [&'a str],
      pub outputs: &'a [&'a str],
      pub source: &'a str,
      pub header: &'a str,            // helper functions, `#include`s of MLX's own headers
      pub row_contiguous: bool,       // copy inputs that are not, before the call (default true)
      pub atomic_outputs: bool,
  }
  pub enum TemplateArg { Int(i32), Bool(bool), Dtype(Dtype) }
  pub struct Launch<'a> {
      pub grid: [i32; 3],
      pub threadgroup: [i32; 3],
      pub outputs: &'a [(&'a [i32], Dtype)],
      pub template: &'a [(&'a str, TemplateArg)],
      pub init_value: Option<f32>,
  }
  impl MetalKernel {
      pub fn new(source: &KernelSource<'_>) -> Result<MetalKernel>;
      pub fn call(&self, inputs: &[&Array], launch: &Launch<'_>) -> Result<Vec<Array>>;
  }
  ```

  The grid is in threads, as in MLX (not in threadgroups as in Metal's `dispatchThreadgroups`),
  and the documentation says so with an example, because it is the most common mistake with this
  API in the other bindings' issue trackers.
- The first users, inside the repository: the gated delta recurrence of `examples/qwen35` written
  as mlx-lm's kernel (so the example can match mlx-lm bit for bit where milestone 4 could only
  match it within rounding), and the paged attention kernel of milestone 9.
- Left out: CUDA kernels (`mlx_fast_cuda_kernel_*`; this library is for Apple silicon); custom
  gradients (`mx.custom_function`); kernels compiled ahead of time into a Metal binary archive.
- Open questions. Is `mlx_fast_metal_kernel_apply` safe from two threads with one kernel object
  (the C++ closure captures only strings and shape information; to be read and tested)? What does
  the first-use compilation cost per kernel, and does Metal's own shader cache make it cheaper on
  the second launch of the process, or does a server pay it at every start (measured in 10)?
- Tests. CI: kernels from MLX's own Python tests of `metal_kernel` (copy, element-wise with
  template arguments, strided inputs with `row_contiguous` off, `init_value` with atomic
  outputs, a kernel inside `Compiled`), against the Python MLX of the pinned version through
  `tools/make_reference.py`; errors for a source that does not compile and for a missing output
  shape; the compilation counter. The CI runner's paravirtual GPU runs Metal compute, so all of
  this runs there. Real Mac: speed of the example's gated delta kernel against
  `fast::gated_delta_update`. Size: S.
- Done (`fast::MetalKernel`, `KernelSource`, `Launch`, `TemplateArg`; tests in
  `crates/mlx-rt/tests/kernel.rs`). What was learned:
  - Threads. `MetalKernel` is `Send` and `Sync`. MLX's function object captures its
    configuration by value, and its call operator is const. The cache of generated sources it
    shares takes a mutex on every access, and the Metal device caches compiled libraries under a
    lock of its own. One kernel object was used from four workers at once in the tests.
  - Where errors surface. `call` checks the counts, sizes and names. A source that does not
    compile, or a threadgroup larger than the pipeline allows, fails at evaluation, with the
    Metal compiler's message, and the thread keeps working. MLX writes the source only when it
    knows the inputs: it declares a scalar input as a reference, an input with fewer than 8
    elements in the constant address space, and any other input as a device pointer. So no
    earlier check is possible without evaluating.
  - What compilation costs. Measured on an Apple M6 with 32 GB by `delta_bench` in the
    example. The first call of mlx-lm's packed gated delta kernel took 41 ms in a fresh process,
    compilation included, and MLX's own kernel 68 ms (MLX compiles it just in time too). In a
    second process both took under 1 ms: Metal's shader cache keeps the compiled code across
    process starts, so a server pays the cost once per machine and kernel source, not at every
    start. Milestone 10 measures it again with the embedded shader library.
  - The example's gated delta layers now run mlx-lm 0.32.2's own kernels (generic and packed,
    `crates/mlx-rt-models/src/qwen35/delta_kernel.rs`). The small model's layers then match the Python
    reference exactly, in float32 and in bfloat16; before, they matched within rounding.
    `Config::recurrence` switches back to `fast::gated_delta_update`. Speed at 16 key heads and
    32 value heads of 128, bfloat16, with a float32 state (median per call, evaluated):

    | Positions | mlx-lm's kernel | `fast::gated_delta_update` |
    |---|---|---|
    | 1 | 0.14 ms | 0.15 ms |
    | 16 | 0.16 ms | 0.18 ms |
    | 128 | 0.32 ms | 0.50 ms |
    | 512 | 0.89 ms | 1.74 ms |
    | 2048 | 3.06 ms | 6.61 ms |

    For one position (a decode step) the two are equal. For a prompt chunk the packed kernel takes
    half the time: it keeps 32 elements of the state per thread and sums with an explicit
    butterfly, where MLX's kernel uses one SIMD-group per row and `simd_sum`.

**8b. Mixture-of-experts operations.**

- Goals. Everything a sparse MoE layer needs, plain and quantized, without a loop over experts
  on the host: routing (top-k of the router's scores, their weights normalised or not), the
  experts' products for the chosen experts only, and the weighted sum back.
- The operations. `gather_mm` and `gather_qmm` (a matrix product where each row of the input picks
  its weight matrix from a stack by index; the quantized one with group size, bits and mode
  checked as `quantized_matmul` is today, `sorted_indices` as a flag), `argpartition` and
  `partition` (top-k without a full sort, which mlx-lm's routers use), `put_along_axis`,
  `scatter`, `scatter_add` (and `_max`, `_min`, `_prod`), `segmented_mm`, `take` with an
  array of several axes (`gather`). All are in mlx-c already; this is binding them with the
  library's checks.
- Helpers, small and free of any architecture, in a `moe` module:

  ```rust
  pub struct Routing { pub experts: Array, pub weights: Array }   // [tokens, k] each
  pub fn top_k_route(scores: &Array, k: i32, normalize: bool) -> Result<Routing>;
  pub struct Sorted { pub order: Array, pub inverse: Array, pub experts: Array }
  pub fn sort_by_expert(experts: &Array) -> Result<Sorted>;      // for long prefills
  pub struct SwitchLinear { .. }                                 // [experts, out, in], plain or quantized
  impl SwitchLinear {
      pub fn load(p: &mut Params, quant: Option<Quantization>) -> Result<SwitchLinear>;
      pub fn forward(&self, x: &Array, experts: &Array, sorted: bool) -> Result<Array>;
  }
  ```

  `SwitchLinear` is to experts what `Linear` is to a dense layer: plain or quantized according to
  the checkpoint, the packing checked against `config.json`. `sort_by_expert` is mlx-lm's trick of
  sorting tokens by expert when there are many of them (a prefill chunk), so that `gather_qmm`
  reads each expert's weights once; for a decode step it is not used.
- Left out: the router itself (softmax or sigmoid, bias terms, shared experts, group-limited
  routing are each architecture's business and are a few lines over these operations);
  expert-parallel execution across devices; loading only the experts in use (offloading), which is
  an engine's policy on top of `Params`.
- Open questions. Does `gather_qmm` with `sorted_indices` beat the unsorted form already from a
  few hundred tokens, as in mlx-lm, on every GPU class? Are there quantized expert layouts in
  public checkpoints that `Params` cannot read (per-expert scales stored separately, fused
  gate and up projections)?
- Tests. CI: parity of every operation against Python MLX, plain and quantized at 4 and 8 bits;
  a toy MoE layer with random weights against mlx-lm's `SwitchGLU` (written by
  `tools/make_reference.py`), sorted and unsorted, with equal outputs. Real Mac: speed of a MoE
  layer of a public checkpoint's shapes. Size: S to M.
- Done. The operations: `gather_mm`, `gather_qmm`, `segmented_mm`, `Array::argpartition`,
  `partition`, `put_along_axis`, `gather`, `scatter`, `scatter_add`, `_max`, `_min`, `_prod`,
  `flatten`, `unflatten`, `floor_divide`, `remainder`, the bitwise operations and shifts, `view`,
  `to_fp8` and `from_fp8`. The `moe` module has `top_k_route`, `sort_by_expert` (with
  `Sorted::rows` and `Sorted::unsort`) and `SwitchLinear`. `SwitchLinear::load` takes a `&Params`
  and reads the packing from the checkpoint's quantization config, as `Linear::load` does, rather
  than taking a `Quantization` argument as sketched above. Tests: `crates/mlx-rt/tests/moe.rs`.
  What was learned:
  - The references for the products are computed on the CPU. On an Apple M6, the prebuilt
    Python wheel of MLX 0.32.5 computes a sorted `gather_mm` and `segmented_mm` on the GPU 1e-2
    away from the CPU, on sums of 32 products of values near one. MLX built from source, as this
    library builds it, agrees with the CPU to 1e-5. A reference made on the GPU would have
    recorded the wheel's kernels rather than the operation.
  - A toy layer of mlx-lm's `SwitchGLU` (8 experts, 2 per token, plain and 4- and 8-bit, 4 tokens
    unsorted and 40 sorted) matches mlx-lm to 2e-7.
  - Sorted against unsorted, at the shapes of Qwen3-30B-A3B's 4-bit conversion (128 experts of
    2048 to 768 to 2048, 8 per token, bfloat16; the median of evaluated calls of the whole
    layer: the routing, the sorting in the sorted column, the products and the weighted sum;
    `crates/mlx-rt/examples/moe_bench.rs`; Apple M6, 32 GB; MLX built for macOS 14.0, the
    default, so without its kernels for the GPU's neural accelerators):

    | Tokens | Unsorted | Sorted |
    |---|---|---|
    | 1 | 0.31 ms | 0.33 ms |
    | 8 | 1.23 ms | 1.12 ms |
    | 32 | 4.37 ms | 2.85 ms |
    | 128 | 17.0 ms | 5.25 ms |
    | 512 | 68.0 ms | 12.5 ms |
    | 2048 | 273 ms | 42.9 ms |

    Sorting wins from 8 tokens, which is 64 (token, expert) pairs: mlx-lm's threshold. Only one
    GPU class has been measured so far. Which expert layouts public checkpoints have, and which
    of them load, is answered below ("Expert layouts in public checkpoints").
  - Other packings. Mixed-precision conversions of large checkpoints pack their layers
    differently from one another: 3 bits for the stacks of experts, 4 to 8 bits for the layers
    that need more, groups of 32 and 128 beside the usual 64, each layer's packing an entry of its
    own in `config.json`. MLX packs 1 to 6 and 8 bits in groups of 32, 64 and 128, and the
    library passes all of them through; until then its tests had 4 and 8 bits in groups of 64.
    Now `quantize`, `dequantize`, `quantized_matmul`, `gather_qmm` (sorted and not), `Linear` and
    `Embedding` (rows, and the table as a head) are compared with Python MLX's `QuantizedLinear`
    and `QuantizedEmbedding` at (bits, group size) (3, 64), (5, 64), (6, 64), (4, 32), (8, 128),
    (2, 128), (1, 32), (3, 32) and (6, 128), two of them in bfloat16 as well (the `quant` group of
    `tools/make_reference.py`, `tests/quant.rs`); every one of the 21 pairs MLX packs goes through
    a round trip against the unpacked matrix; and a model directory whose `config.json` has a
    default and six entries of other packings is read layer by layer (`tests/params.rs`). Nothing
    in the library had to change. Float32 products agree with the CPU's to 2.3e-5 on sums of up
    to 256 products; the packed integers are equal. In bfloat16, unpacking on the GPU and on the
    CPU differ by one unit in the last place on some elements (1.6e-2 at values of 2 to 4).
  - A block at a large checkpoint's shapes: 256 experts of 2048 to 512 to 2048 features in 3
    bits, 8 per token, with a shared expert in 8 bits in groups of 128 behind a sigmoid gate and a
    plain router, against mlx-lm's `Qwen2MoeSparseMoeBlock` (the `moe_block` group,
    `tests/moe.rs`); three sequences of eight tokens and three of one, in float32 and bfloat16,
    each with its pairs sorted by expert and unsorted. The weights (300 MB packed) are not
    stored: both sides make them from a formula in integer operations that wrap, and the test
    first checks samples of the formula against the reference's. The block is assembled in the
    test, read by path with each layer's packing from a `config.json` entry. The 27 tokens are
    the first of a pool of 1024 made by the formula whose 8th router score is an eighth of itself
    or more above the 9th, in float32 and in bfloat16 alike; the generator asserts it for each of
    the four cases (the smallest gaps: 0.128 and 0.127 in float32, 0.127 and 0.132 in bfloat16).
    Without that choice a reference is not one: among 256 scores of 8 bits of precision the 8th
    and 9th of a token are often equal or a unit in the last place apart (a first version of this
    reference had such a token), and which experts a partition then takes is an accident of the
    implementation. The test routes on its own and gets the reference's 8 experts for every token
    in both types, with scores within 1.2e-8 in float32 and 9.8e-4 in bfloat16 (one unit in the
    last place of the largest); outputs of up to 13 within 5.7e-6 of the CPU's in float32 and
    9.4e-2 in bfloat16 (three units in the last place at 4 to 8). Sorted and unsorted give the
    same bits. Nothing in the `moe` module had to change.
  - Sorted against unsorted at those shapes (`moe_bench` prints both checkpoints' shapes now
    and times what it timed before; three runs, the range of their medians; Apple M6, 32 GB;
    built with `MACOSX_DEPLOYMENT_TARGET=26.2`, so with MLX's kernels for the GPU's neural
    accelerators, which the build of the table above is without):

    | Tokens | 128 experts, 4 bits: unsorted | sorted | 256 experts, 3 bits: unsorted | sorted |
    |---|---|---|---|---|
    | 1 | 0.300 to 0.308 ms | 0.314 to 0.325 ms | 0.212 to 0.228 ms | 0.237 to 0.243 ms |
    | 8 | 1.26 to 1.27 ms | 1.14 to 1.15 ms | 0.750 to 0.752 ms | 0.724 to 0.730 ms |
    | 32 | 4.41 to 4.47 ms | 2.82 to 2.84 ms | 2.48 to 2.49 ms | 1.94 to 1.95 ms |
    | 128 | 17.4 to 17.6 ms | 3.60 to 3.67 ms | 9.61 to 9.68 ms | 3.90 ms |
    | 512 | 69.8 to 70.3 ms | 5.99 to 6.01 ms | 37.8 to 37.9 ms | 5.50 to 5.51 ms |
    | 2048 | 281 ms | 15.4 ms | 152 ms | 12.8 to 13.0 ms |

    Sorting wins from 8 tokens at both.

    The 128-expert columns are the layer of the first table, and their sorted times are shorter
    than that table's from 128 tokens: two thirds of it there, a third at 2048 tokens (15.4 ms
    against 42.9). The build is the whole difference. When the first table was measured MLX was
    always built for macOS 14.0; what the example times, the `moe` module and the revision of
    MLX are the same for both tables. `moe_bench` of the revision before this work and of this
    one, each built both ways, the four programs in turns three times in one session with
    nothing else computing (the sorted column of the 128-expert layer, the range of the three
    medians):

    | Tokens | Before, built for 14.0 | Before, for 26.2 | Now, built for 14.0 | Now, for 26.2 |
    |---|---|---|---|---|
    | 32 | 2.82 to 2.83 ms | 2.81 to 2.84 ms | 2.82 to 2.83 ms | 2.82 to 2.84 ms |
    | 128 | 5.16 to 5.18 ms | 3.53 to 3.61 ms | 5.17 to 5.18 ms | 3.50 to 3.56 ms |
    | 512 | 12.5 ms | 5.89 to 6.02 ms | 12.5 ms | 5.87 to 5.92 ms |
    | 2048 | 42.9 to 43.0 ms | 15.2 ms | 42.9 to 43.0 ms | 15.2 to 15.3 ms |

    Unsorted, 2048 tokens take 278 to 284 ms in all four: in this layer the kernels for the
    neural accelerators change the sorted products only, and only from about a hundred tokens.
    The 256-expert layer built for 14.0: sorted 6.71 to 6.73 ms at 128 tokens, 10.3 ms at 512
    and 32.4 ms at 2048, its other times as in the table.
  - Expert layouts in public checkpoints. The open question is settled: public checkpoints do
    have expert layouts that `SwitchLinear::load` did not read, in MLX's own format as well, and
    the library now reads them. Surveyed on 2026-12-09: 152 repositories on Hugging Face, 103 of
    them conversions to MLX's format by 25 converters and 49 as published; 146 have experts, of
    about 50 architectures by their `model_type`. Read without an account: listings, `config.json` and the headers of the
    safetensors files, no weights. The repositories with their revisions, the scripts and one
    row per repository are in `docs/bench/moe-layouts/`. What loading does with each layout was
    read in mlx-lm 0.32.2 and in its main branch at 3c5fda5: most of its 43 model files with
    stacked experts stack tensors stored per expert in `sanitize`, and those for Gemma 4,
    Qwen3.5, Granite, Llama 4, GPT-OSS and Muse Spark halve an array that holds the gate and up
    projections together. What its model code sees is a stack per projection whatever the file
    has (DBRX's is the exception: it keeps a layer per expert).

    | Layout of the expert matrices | Where | Reading it |
    |---|---|---|
    | One stack per projection, `[experts, outputs, inputs]`: `weight`, and for a packed stack `scales` and `biases` | 81 of the 98 conversions with experts (Qwen3, Qwen3.5 and 3.6, Qwen4, Qwen3-Next, Gemma 4, DeepSeek-V2 to V4, GPT-OSS, Llama 4, Granite 4.0-H, Phi-3.5-MoE, Kimi K2 to K3, GLM, MiniMax, LFM2, ERNIE 4.5, Mistral Small 4 and others); as published, Step-3.5-Flash | `SwitchLinear::load`, as it is. Every stack agrees with the packing `config.json` declares for it: affine at 2 to 8 bits in groups of 32, 64 and 128, mxfp4, nvfp4, by layer in mixed-precision conversions |
    | The same with a scale per expert: nvfp4 stacks with a `global_scale` array `[experts]` and `global_scale` in their config entry | three conversions: `mlx-community/MiniMax-M3.1-Flash-Text-4bit`, `MiniMax-M3.1-Flash-oQ4e-mtp`, `Muse-Spark-Open-816B-A42B-oQ4e` | `SwitchLinear::load`, since this work; an error before |
    | The gate and up projections as one packed stack, `[experts, 2 × inner, inputs]` | one conversion: `mlx-community/MiniMax-M3-4bit` | `SwitchLinear::load`; the model halves the output |
    | One layer per expert: `experts.{e}.<projection>.weight` of `[outputs, inputs]`, packed ones with `scales` and `biases` each | ten conversions: Mixtral (six, one of them plain float16), OLMoE, Qwen1.5-MoE and DBRX at 4 bits, made before mlx-lm kept experts stacked; and `inferencerlabs/Kimi-K3.1-Pro-MLXse` in mxfp4, which keeps the experts of each layer in a file of their own. As published, 23 repositories in plain bfloat16 (Mixtral, Qwen3, Qwen3-Next, DeepSeek-V2, OLMoE, Phi-3.5-MoE, GLM-4.7-Flash, Kimi-Linear, LFM2, ERNIE 4.5, MiniMax-M3 and others) | `SwitchLinear::load_each`, new: it stacks them, packed or plain, without unpacking |
    | A plain stack with the gate and up projections in one array | as published only: Qwen3.5, 3.6, 3.8 and Qwen4, Gemma 4, Granite 3.0 and 4.0-H (seven repositories, `[experts, 2 × inner, inputs]`); Llama 4 by mlx-lm's code, its repository being closed without an account (inputs first, the two side by side) | `split`, a transpose where needed, and `SwitchLinear::new`: the engine author's two lines, tested against mlx-lm's stacks |
    | A packed format of the publisher's own | as published, 17 repositories: fp8 with scales of their own per block or group (DeepSeek-V3 and V3.2, Kimi-K2, MiniMax-M2.5 and M3, GLM-5.3-Flash, Mistral Small 4, this one with the gate and up projections in one array as well); mxfp4 as bytes with the gate's and the up projection's rows alternating (GPT-OSS); nvfp4 as bytes with `weight_scale` and a scalar `weight_scale_2` per expert (NVIDIA's packings of Qwen3.6, Gemma 4 and MiniMax-M3); other packings as integers or bytes (Kimi-K2.5 and K3, DeepSeek-V4 and V4.1, MiMo, AMD's packing of Muse Spark) | a transformation the engine author writes, as mlx-lm's `sanitize` does: `from_fp8`, `view` and arithmetic, then `SwitchLinear::new`, or `quantized` and `with_global_scale` where the packing is one MLX has |
    | Packed as MLX packs, declared somewhere else than in `quantization` | three conversions: `inferencerlabs/Ling-3.1-flash-1019-MLX-Q6` (under `quantization_config` alone), and `mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp` and `ddalcu/DeepSeek-V4.1-Flash-1017-MLX-Serve-iQ-MLX-3.0bpw` (under a key of their converter) | `SwitchLinear::load` with a `QuantizationConfig` the engine author builds (`with_layer`) |
    | Not representable | the last of those three declares `quantize_input` for its experts: `SwitchLinear` does not quantize its input (`gather_qqmm` is the operation). `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-13.5GB` is in a format of its own, with code books | |

    What changed in the library:
    - `SwitchLinear::load_each` takes the subtrees of the experts and stacks them: each expert is
      read and checked as `Linear::load` reads a dense layer, with the packing its own path has
      in the config, and the packed arrays are stacked as they are (the packing runs along the
      inputs, so the stack of packed matrices is the packed stack). Experts that are not all
      plain or all packed the same way, of one shape, with a bias each or none, are refused by
      the name of the first that differs. It serves the per-layer expert files of the Kimi K3.1
      conversion too, read with `Params::load`; reading only the experts in use from such files
      stays the engine's policy.
    - A stack packed as nvfp4 with a scale per expert is read: `SwitchLinear::load` takes the
      `global_scale` array when the checkpoint has one, the config's `global_scale` on an nvfp4
      entry is no longer an error, `SwitchLinear::with_global_scale` builds one by hand, and
      `gather_qmm_scaled` is the operation (MLX computes it on the GPU only). On a dense layer,
      with another packing, or with another shape than one float32 per expert, it is an error;
      so is a config that declares one the checkpoint does not have.
    - `true` and `false` as a layer's entry in `quantization` are read (`false`: the layer is
      not quantized; `true`: the default). Two of the surveyed conversions have hundreds of
      `false` entries, for their normalization layers and routers
      (`mlx-community/dots.llm1.inst-mixed-4-6bit`, `DeepSeek-Coder-V2-Lite-Instruct-4bit-AWQ`),
      and `Params::from_dir` refused their `config.json` whole.

    Tests (`tests/moe.rs`, the `moe_layouts` group of `tools/make_reference.py`; small random
    layers written by Python MLX 0.32.5 and mlx-lm 0.32.2): experts stored one layer each, plain
    in float16, in 4 bits, as mxfp4 and with a bias each, stacked by `load_each` into the arrays
    mlx-lm's own Mixtral loading stacks, bit for bit, and giving `SwitchGLU`'s output to 1.3e-5;
    a stack with the gate and up projections in one array, by rows and by columns, halved into
    mlx-lm's stacks; an nvfp4 stack with a scale per expert as mlx-lm's `quantize_model` writes
    it, config entry included, against the plain layer of the unpacked matrices on the CPU
    (within 9.2e-5 on outputs of up to 172; equal to mlx-lm's own output on the GPU of an Apple
    M3 Ultra, and 6.6e11 away without the scales). Not done: no checkpoint of the survey was
    loaded, so "reads" rests on the headers and on these small layers; the five repositories
    that need an account and one whose headers are not JSON were not read.

**8c. What vision and audio encoders need.**

- Goals. The operations of the encoders of today's public vision-language and speech models
  (ViT and SigLIP style image towers, Qwen-VL's patch embedding over frames, Whisper-style audio
  front ends, convolutional codecs and vocoders), with the same parity tests.
- The operations, by need:

  | Need | Operations |
  |---|---|
  | Patch embeddings, convolutional towers | `conv2d`, `conv3d`, `conv_general` (dilation, input dilation, groups, flipped kernels) |
  | Decoders, vocoders, upsampling convolutions | `conv_transpose1d`, `conv_transpose2d`, `conv_transpose3d` |
  | Pooling of patches into fewer tokens | average and max pooling in 1, 2 and 3 dimensions, written over `as_strided` and reductions as MLX's Python and Swift layers do |
  | Resizing positional embeddings, upsampling | interpolation: nearest, linear and cubic, with and without aligned corners (`Upsample` in mlx-swift, `nn.Upsample` in Python) |
  | Padding | `pad` with modes (constant, edge) and `pad_symmetric`; reflect padding for audio frames |
  | Normalisation | `layer_norm` without weight or bias (have; tests for it), group norm and instance norm as functions; batch norm for inference (fixed statistics) |
  | Activations | GELU exact, tanh approximation and the fast approximation; quick GELU; SiLU, ReLU, squared ReLU, softplus, GLU; as plain functions over existing operations, compiled where mlx-lm compiles them |
  | Softmax in full precision | the `precise` flag of `softmax` (on bfloat16 inputs) |
  | Positions | `sin`, `cos` (sinusoidal embeddings, multimodal RoPE built by the model), `rope` with an array of offsets and custom frequencies (`mlx_fast_rope_dynamic`; also needed by milestone 9) |
  | Audio front end | `rfft`, `irfft`, `fft`, window functions (`hanning`, `hamming`), log-mel built from them in the example |
  | Attention variants | sinks in `scaled_dot_product_attention` (mlx-c takes them; the binding passes null today) |
  | Image arithmetic | `floor`, `ceil`, `round`, `clip` (have), `floor_divide`, `remainder`, comparisons (have), logical operations |

- Left out: decoding images and audio files (an engine takes a crate for that, `image` or
  `symphonia`; the library takes arrays); preprocessing pipelines (resizing to a model's grid,
  normalising with a model's mean and deviation), which the example writes from operations;
  modules for these layers (functions only, consistent with milestone 4.6).
- Open questions. Are MLX's convolutions in channels-last layout fast enough for the patch
  embedding of high-resolution images, or does a model want a `conv2d` expressed as a reshape and
  a matrix product (as some MLX ports do)? Cubic interpolation exists in mlx-swift's `Upsample`
  and Python's `nn.Upsample` as compositions of operations; written here the same way, or as a
  custom kernel of 8a?
- Tests. CI: parity of every operation against Python MLX at the pinned version, for each mode and
  element type; a small ViT block and a small Whisper-style front end with random weights against
  references written by the Python tools. Real Mac: the vision tower of milestone 11's model
  against mlx-vlm. Size: M.
- Done. The operations: `conv2d`, `conv3d`, `conv_general` (with `ConvOptions`),
  `conv_transpose1d/2d/3d`; `Array::pad_mode` with `Pad::{Constant, Edge, Reflect, Symmetric}`,
  `pad_symmetric`, `as_strided`, `moveaxis`, `flip`; `sin`, `cos`, `floor`, `ceil`, `round`,
  `ne`, `logical_and/or/not`, `isnan`, `isinf`, `nan_to_num`, `real`, `imag`; `all`, `any`,
  `argmin`, `prod`, `var`, `std` and `sum/mean/max/min_axes`; `softmax_precise`; `norm` and
  `l2_norm`; `fast::rope_dynamic` (offsets in an array, a scalar or one per sequence, with
  `Frequencies::Base` or `Frequencies::Periods`) and
  `fast::scaled_dot_product_attention_with_sinks`. The `fft` module has `fft`, `ifft`, `rfft`,
  `irfft`, `Norm`, `hanning` and `hamming` (symmetric or periodic), with `Dtype::Complex64`. The
  `nn` module has the activations (`gelu`, `gelu_approx`, `gelu_fast_approx`, `silu`, `relu`,
  `relu_squared`, `softplus`, compiled once per thread as Python compiles them; `glu`),
  `group_norm` (MLX's and PyTorch's grouping), `instance_norm`, `batch_norm`, `max_pool` and
  `avg_pool` over any number of axes, and `upsample_nearest`, `upsample_linear` and
  `upsample_cubic` with aligned corners and antialiasing. These are ports of MLX's Python layers
  (`mlx/nn/layers/*.py` at the pinned version), the same operations in the same order. Tests:
  `crates/mlx-rt/tests/encoders.rs`, 109 cases of the reference group `encoders`. What was
  learned:
  - Every operation and layer matches Python MLX bit for bit on the GPU, in float32 and in
    bfloat16 where both are tested, except the products: the convolutions, the ViT block and the
    audio front end, whose references are computed on the CPU, agree to 5e-6.
  - Attention with sinks joins the list of operations whose references are made on the CPU. On
    an Apple M6, the prebuilt wheel's GPU computes these small float32 attentions (head size 8,
    which takes MLX's composed path) 5e-4 away from the CPU, in the matrix products; MLX built from
    source agrees with the CPU to 1e-7.
  - Pads wider than the axis are allowed in the reflect and symmetric modes: MLX goes on
    mirroring, as NumPy does.
  - The open question on channels-last convolutions, measured (median per evaluated call;
    `crates/mlx-rt/examples/patch_bench.rs`; Apple M6, 32 GB):

    | Patch embedding | Element type | Convolution | Reshape and matrix product |
    |---|---|---|---|
    | 896 by 896 image, patches of 14, 1152 features (`conv2d`) | float32 | 2.25 ms | 1.85 ms |
    | the same | bfloat16 | 1.95 ms | 1.69 ms |
    | 2 frames of 448 by 448, patches of 2 by 14 by 14, 1280 features (`conv3d`) | float32 | 6.28 ms | 0.95 ms |
    | the same | bfloat16 | 4.22 ms | 0.87 ms |

    For a two-dimensional patch embedding the convolution is within 20% of the matrix product
    and is the plainer way to write it. For a three-dimensional one, with stride equal to the
    kernel, the matrix product is five to seven times faster: a model should write that patch
    embedding as a reshape and a product (the example has the function), as some MLX ports do.
  - Cubic interpolation is written as a composition of operations, as in Python and Swift. It
    resizes position embeddings once per image size, so a custom kernel would not pay for
    itself; the composition is also what makes the results equal Python's.
  - The vision tower of milestone 11's model against mlx-vlm: done with milestone 11
    (`mlx-rt-models`' Gemma 4: its embeddings against mlx-vlm's in the tests, its answers in the
    gate).
  - Not done here: RoPE scaling variants as functions building `Frequencies::Periods` (Llama 3's,
    YaRN's), which a model can write from its configuration until a second model needs the same one.

**8d. The gap list.**

What MLX's Swift binding (mlx-swift 0.33.0: the `MLX`, `MLXNN`, `MLXFast`, `MLXLinalg`,
`MLXRandom` and `MLXFFT` modules) and mlx-c 0.8.0 offer, against what `mlx-rt` exposes today.
Counts are of mlx-c functions bound by the safe crate (variants of one operation, such as
`sum`, `sum_axis` and `sum_axes`, count separately), from `vendor/mlx-c/mlx/c/*.h` and
`crates/mlx-rt/src`:

| mlx-c header | Bound | Of |
|---|---|---|
| `ops.h` | 218 | 267 |
| `fast.h` (without CUDA) | 20 | 22 |
| `random.h` | 13 | 19 |
| `linalg.h` | 21 | 21 |
| `fft.h` | 16 | 16 |
| `memory.h` | 10 | 10 |
| `io.h` | 7 | 10 |
| `transforms.h`, `compile.h` | 3 | 19 |
| `export.h` | 10 | 10 |
| `distributed.h` | 0 | 8 |
| `metal.h` | 2 | 5 |

By area, against the Swift surface. "8a" to "8g" say where an item was done, and "9", "10" where
a missing one is planned. The items this table once marked "later" (missing and wanted, with no
milestone) are done in 8g.

| Area | Have | Missing | Deliberately not, and why |
|---|---|---|---|
| Making arrays | `from_slice`, `scalar`, `zeros`, `ones`, `full`, `arange`, `from_external`, `to_vec`, `item`; `view` as another element type, `to_fp8`/`from_fp8` (8b); `eye`, `identity`, `linspace`, `tri`, `meshgrid`, `zeros_like`, `ones_like`, `full_like` (8d) | an array's `MTLBuffer` as Swift's `asMTLBuffer` (the runtime layer has it internally since milestone 6; public with 9's disk tier) | Swift's literal and nested-collection initialisers: a Rust slice and a shape say the same |
| Element-wise | `add`, `sub`, `mul`, `div`, `power`, `maximum`, `minimum`, `neg`, `square`, `abs`, `clip`, `exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `sigmoid`, `erf`, `logaddexp`, comparisons, scalar forms; bitwise operations and shifts (8b); `sin`, `cos`, `floor`, `ceil`, `round`, `floor_divide`, `remainder`, `logical_*`, `ne`, `isnan`/`isinf`, `nan_to_num`, `real`/`imag` (8b, 8c); `expm1`, `log1p`, `log2`, `log10`, `erfinv`, `sign`, `reciprocal`, `trunc`, `tan`, `sinh`, `cosh`, the inverse trigonometric and hyperbolic functions, `arctan2`, `isfinite`, `isposinf`, `isneginf`, `logical_xor`, `isclose`, `allclose`, `array_equal`, `divmod` (8d) | | `conjugate`; `degrees`/`radians` |
| Reductions and scans | `sum`, `mean`, `max`, `min`, `argmax`, `logsumexp`, `cumsum`; `all`, `any`, `argmin`, `prod`, `var`, `std`, reductions over several axes (8c); `cumprod`, `cummax`, `cummin`, `logcumsumexp`, `median`, `count_nonzero`, `diff`, `trace` (8d) | | |
| Shapes and indexing | `reshape`, `transpose`, `swap_axes`, `expand_dims`, `squeeze`, `split`, `concatenate`, `stack`, `broadcast_to`, `slice`, `slice_update`, `take`, `take_along_axis`, `repeat`, `tile`, `pad`, `tril`, `triu`, `contiguous`, `where_`; `put_along_axis`, `scatter*`, `gather`, `flatten`, `unflatten` (8b); `pad` modes, `as_strided`, `moveaxis`, `flip` (8c); `slice_dynamic`, `slice_update_dynamic` (offsets as arrays, so a compiled step does not retrace per position), `slice_update_add/prod/max/min`, `masked_scatter`, `roll`, `unstack`, `broadcast_arrays`, `diag`, `diagonal`, `atleast_1d/2d/3d` (8d) | | Swift's subscript sugar (`a[0..., .newAxis]`): Rust has no variadic subscripts, and the explicit forms say the same |
| Host values | `bool`, the integers, `f32`, `f64` as element types; `F16`, `Bf16` and `Complex` for float16, bfloat16 and complex64, and the `half` and `num-complex` crates' types behind features (8f) | | |
| Sorting and selection | `sort`, `argsort`, `topk`; `argpartition`, `partition` (8b); `searchsorted`, `unique` (with the size of the result given, as MLX has it) (8d) | | |
| Products | `matmul`, `einsum`, `quantized_matmul`, `quantize`, `dequantize`; `gather_mm`, `gather_qmm`, `segmented_mm` (8b); `addmm`, `outer`, `inner`, `tensordot`, `vecdot`, `kron`, `qqmm`/`gather_qqmm` (quantized activations) (8d); `block_masked_mm`, `hadamard_transform` (8g) | | |
| Convolutions | `conv1d`; `conv2d`, `conv3d`, `conv_general`, `conv_transpose1d/2d/3d` (8c) | | |
| `MLXFast` | attention (no mask, causal, array mask; with sinks, 8c), `rms_norm`, `layer_norm`, `rope` (integer offset; array offsets and custom frequencies, 8c), `gated_delta_update`; `metal_kernel` (8a) | a paged attention kernel, which no binding has (9, written with 8a) | `cuda_kernel` (not Apple silicon); `cross_entropy` (training) |
| Random | `seed`, `key`, `split`, `normal`, `uniform`, `categorical`; `gumbel`, `bernoulli`, `randint`, `permutation`, `shuffle`, `truncated_normal` (8d) | | `laplace`, `multivariate_normal` (no inference use); Swift's process-wide default key (no process-wide mutable defaults: a key is passed) |
| Linear algebra | `norm`, `l2_norm` (8c); all of `MLXLinalg` in the `linalg` module (8f): `inv`, `tri_inv`, `pinv`, `solve`, `solve_triangular`, `cholesky`, `cholesky_inv`, `qr`, `svd`, `singular_values`, `eigh`, `eigvalsh`, `eig`, `eigvals`, `lu`, `lu_factor`, `det`, `slogdet`, `cross`, `matrix_norm`; on the CPU where MLX has them only there | | |
| FFT | `rfft`, `irfft`, `fft`, `ifft`, `hanning`, `hamming` (8c); `fft2`/`ifft2`/`rfft2`/`irfft2`, `fftn`/`ifftn`/`rfftn`/`irfftn`, `fftshift`/`ifftshift`, `fftfreq`/`rfftfreq`, `bartlett`, `blackman`, `stft`/`istft` (8f) | | |
| `MLXNN` | `Linear`, `Embedding` (plain or quantized), `Params`, `Parameters`; `SwitchLinear` (8b); activations, normalisations, pooling, upsampling as functions (8c); the remaining activations of `mlx.nn` (`leaky_relu`, `elu`, `selu`, `celu`, `prelu`, `relu6`, `mish`, `hardswish`, `hard_tanh`, the shrinks, `softsign`, `log_sigmoid`, `log_softmax`, `softmin`, `step`), sinusoidal positional encoding and the ALiBi bias as functions (8d) | RoPE scaling variants as functions building frequencies for `rope` (when a second model needs the same one) | `Module` and its reflection, `Sequential`, `Dropout`, `BatchNorm` training statistics, `RNN`/`LSTM`/`GRU`, `MultiHeadAttention`, `Transformer`, losses, `MLXOptimizers`, `valueAndGrad`: training, or architecture, which is the engine author's (milestone 4) |
| Transforms | `eval`, `eval_all`, `async_eval`, `Compiled` (and shapeless); `ImportedFunction` and `export_function` for functions exported from Python and back (8f); `Exporter`, which adds traces to one file call by call, and `export_function_with` and `Exporter::with_named` for functions with keyword arguments (8g) | | `grad`, `vjp`, `jvp`, `vmap`, custom functions (training) |
| Devices and streams | a GPU stream per thread, `synchronize`; the thread's CPU stream inside `on_cpu` (8f) | | a process-wide default device or stream (Swift's `Device.withDefaultDevice` is scoped; Rust gets the same from `Worker`) |
| Memory | all of `memory.h`, `held`, `recommended_working_set` | a memory budget across models and caches (9; Swift's `WiredMemoryManager` covers the wired limit only) | |
| Input and output | safetensors load and save, with metadata; chosen rows of a stored array read from its file (8e); safetensors from memory, `.npy` load (path and memory) and save, `.npz` load (path and memory) (8f); safetensors and `.npy` to memory, `.npz` save (path and memory, stored or compressed) (8g) | | GGUF (MLX built without it; checkpoints in safetensors) |
| Metal | `start_capture`/`stop_capture` for GPU traces and `device_info` (8f); the shader library from memory (10) | | |
| Distributed | | | All of it for now: one machine. Revisited after 11 |

Most important missing items when this list was first written, in the order of these
milestones: `metal_kernel`; `gather_qmm`, `gather_mm`, `argpartition` and scatter;
`conv2d`/`conv3d`/`conv_transpose`; `rope` with array offsets; `slice_update_dynamic`; attention
sinks; `sin`/`cos`; FFT. All but `slice_update_dynamic` are bound by 8a to 8c. `slice_dynamic`
and `slice_update_dynamic`, the samplers' `gumbel`, `bernoulli` and `randint`, and the rest of
the array operations an engine author meets when porting a model (the rows marked 8d above)
followed, each checked against the Python MLX of the pinned version (the `ops` group of
`tools/make_reference.py`, `tests/ops_reference.rs`); the counts and the table are as of that, of 8f and of 8g.
What is left first is milestone 9's paged attention kernel. No item that Swift has and this library deliberately leaves out is needed to run a model
forward; all are training, modules, or process-wide state. Size of 8d: S (the table, kept current
by 10's upgrade job).

`addmm` is the one of these that MLX 0.33.0 computes wrongly on the GPU, in cases the Python
reference of that version has wrong too, so `tests/addmm.rs` checks it against the host instead.
Two changes that MLX has taken after 0.33.0 are carried as patches until the pin has them:

- `patches/mlx/0004-addmm-column-bias-stride.patch`: a matrix times a column read its bias with
  the stride of the bias's last axis, where the bias changes along the rows. A column that is not
  contiguous (a transposed row, a column sliced from a wider matrix), and one column for a whole
  batch of products, gave values off by more than 1; a column as made for one product was right.
- `patches/mlx/0005-addmm-alpha-beta-and-rows-past-the-end.patch`: a matrix times a matrix left
  the bias out of the product for alpha 0 and beta 1 (the result was not the bias), read it for
  alpha 1 and beta 0 (a bias of NaN made the result NaN), and read rows of it past the end of a
  product with fewer rows than a block.

No model of this library and nothing in its serving code calls `addmm` or reaches these kernels
with a bias: a model's products are the plain ones, whose results the patches leave as they were
(the same token ids from Qwen3.5 and Qwen4, and the same step time).

**8e. Rows of a table that stays on disk.**

- Goal. Some models have a table of many gigabytes of which a token uses a few rows (an embedding
  addressed by hashes, for one). Loading it costs its size in memory for the sake of a few
  kilobytes per step. The library reads chosen rows from the safetensors file instead; which rows,
  and what is done with them, is the model's.
- API (`crates/mlx-rt/src/table.rs`). `StoredArrays::open(files)` or `::from_dir(dir)` reads the
  headers and nothing else: names, element types, shapes, places, checked against the files' sizes.
  `stored.table(&[names])` is a table of plain rows; `stored.quantized_table(&[paths], scheme)` one
  of quantized rows (`weight`, `scales` and `biases` of each path, checked against the scheme as
  `Linear::load` checks a layer). Several names are a table stored in parts, the rows numbered
  through them. `RowTable::read(&[u64])` gives `Rows`, the bytes of the rows asked for in the order
  asked; `Rows::unpack` gives one array (quantized rows unpacked by MLX), `Rows::arrays` the packed
  elements, scales and biases as a small quantized table, `Rows::embedding` an `Embedding` of them;
  `RowTable::take` is `read` and `unpack`. A row is an index along the first axis, so the matrices
  of a stack of experts are rows too. Failures are `Err`: a name the files do not have, arrays that
  are not rows of one table or not packed as the scheme says, a row past the end, a read that
  fails. There is no state outside the values: nothing is cached or read ahead by the library.
- Threads. `StoredArrays`, `RowTable` and `Rows` hold no MLX array and are `Send` and `Sync`;
  reads are `pread`, which keeps no position, so several threads read one table at once. Turning
  `Rows` into arrays belongs to the thread that computes.
- Cost. A call sorts its rows by place and reads each distinct row once, rows within 4 KiB of each
  other in one read: one `pread` per row and stored array, three for a quantized row with biases.
  `with_readers(n)` shares a call's reads among up to `n` threads (one for every 8 reads at
  least), which helps where the rows are not in the file cache.
- Measured (`crates/mlx-rt/examples/rows_bench.rs`; Apple M6, 32 GB, internal SSD): a table of
  6.00 GiB, 80.5 million rows of 128 features in 4 bits in groups of 32 (80 bytes a row) in 16
  parts, 16 random rows per token. Cold means the file was put out of the file cache before the
  call (`msync` with `MS_INVALIDATE`; `mincore` then reported 0 % of it resident every time);
  cached means the same rows read a second time. Two runs of three sets of rows each, the range
  of the six:

  | Tokens (rows) | Cold, 1 reader | Cold, 4 readers | Cold, 16 readers | Cached, 1 reader | Cached, 16 readers | Unpacking |
  |---|---|---|---|---|---|---|
  | 1 (16) | 7.6 to 7.7 ms | 1.0 to 3.4 ms | 3.1 ms | 0.015 to 0.021 ms | 0.055 to 0.068 ms | 0.32 to 0.44 ms |
  | 16 (256) | 49 to 52 ms | 13.6 to 15.5 ms | 7.1 to 7.2 ms | 0.22 ms | 0.53 to 0.60 ms | 0.23 to 0.48 ms |
  | 256 (4096) | 746 to 766 ms | 195 to 202 ms | 71 to 72 ms | 3.8 to 4.8 ms | 8.9 to 9.4 ms | 0.34 to 0.78 ms |
  | 4096 (65536) | 7.35 to 7.84 s | 1.99 to 2.03 s | 0.70 s | 65 to 66 ms | 123 to 125 ms | 0.75 to 1.56 ms |

  Cold, one reader reads 2 100 to 8 900 rows a second and 16 readers up to 94 000; from the file
  cache one reader reads 0.76 to 1.18 million rows a second. An earlier run of the same
  single-reader path gave 3.2 to 7.5 ms for one token's 16 cold rows, so that cell varies more
  between runs than within one. More readers make cached reads slower: 3 times for one token
  (the threads cost more than the reads) and 2 to 2.5 times for more, so the number of readers
  is the caller's choice and 1 is the default. Unpacking is one MLX evaluation and does not
  depend on where the rows came from (its column is the range over all the runs' 18 calls).
- Not covered: writing; a table whose rows are not along the first axis; file systems and disks
  other than this one; memory pressure, under which the file cache keeps fewer rows; rows read
  ahead or kept by the library (a model that wants its frequent rows resident keeps them itself).

**8f. The CPU stream, linear algebra, host values and files.**

- The CPU stream. Every operation of this library ran on the calling thread's GPU stream, and
  `Array::build` was the one place that chose it. MLX's factorizations run only on the CPU
  (LAPACK through Accelerate), and float64 is computed only there, so a second stream is needed,
  without giving up "a thread's work is on its own stream".
  - What was proposed and built: `on_cpu(|| ...)`, a scope. Inside it every operation of this
    library on the calling thread is put on that thread's CPU stream; when it returns, on an
    error or a panic too, the thread is back on its GPU stream. The scope is the thread's: other
    threads are not affected, and it nests. `Array::build` asks `Stream::current()`, so the
    existing operations follow without a `stream` parameter each (Python has the parameter;
    Swift has the scope, as `Device.withDefaultDevice`).
  - The CPU-only functions of `linalg` do not need the scope: they put their own operation on
    the CPU stream wherever they are called, since there is no other place it could run. Python
    asks for `stream=mx.cpu` there and fails without it. Their inputs may come from the GPU and
    their results go back into GPU work: MLX evaluates across streams.
  - A `Worker` step runs outside any scope even when the thread that owns the worker is inside
    one: a scheduled step is GPU work by contract, and it opens its own scope when it wants one.
  - Arrays are not bound to a stream. What a scope decides is where the operations built inside
    it run; an array built inside and evaluated outside still computes on the CPU. Reading a
    float64 array whose elements are not laid out in order (`to_vec`) makes its copy on the CPU
    wherever it is called.
  - Without the `cpu` feature `on_cpu` and every CPU-only function return an error that names
    the feature, before MLX is called. Creating, reading and saving arrays never needed the
    backend and still do not; loading files does not either.
  - Errors. A singular matrix, a matrix that is not positive definite and the like are found
    when the result is evaluated: MLX keeps the exception of a CPU task in its stream and raises
    it at the evaluation, which this library returns as `Err` there.
- Linear algebra: all 21 functions of mlx-c's `linalg.h`. `inv`, `tri_inv`, `pinv`, `solve`,
  `solve_triangular`, `cholesky`, `cholesky_inv`, `qr`, `svd` and `singular_values`, `eigh`,
  `eigvalsh`, `eig`, `eigvals`, `lu`, `lu_factor`, `det`, `slogdet` on the CPU; `cross` and
  `matrix_norm` on the current stream (the nuclear norm and the orders 2 and -2 need singular
  values, so the CPU). Bound from MLX and not taken from a Rust linear algebra crate: the
  results are MLX arrays that stay in the graph, and they equal Python's (on the test machine,
  bit for bit).
- Transforms: the transforms over several axes (`fft2` to `irfftn`), `fftshift`/`ifftshift`,
  `fftfreq`/`rfftfreq`, the `bartlett` and `blackman` windows, bound from mlx-c. `stft` and
  `istft` are in MLX's C++ core but not in mlx-c 0.8.0, so the runtime layer has the two
  functions (`runtime/src/fft.cpp`) and the numbers are MLX's own.
- Host values. float16, bfloat16 and complex64 arrays are made from slices and read back
  without a cast on the way: `F16` and `Bf16` (16 bits, conversions to and from `f32`) and
  `Complex` are this library's own small types, laid out as MLX's. The `half` and `num-complex`
  crates' types are element types too behind the features of those names, off by default: a
  program that already has them uses them, and one that does not is not given two crates for
  three plain types.
- Files. `.npy` is read and written by MLX (`load_npy`, `load_npy_bytes`, `save_npy`); MLX reads
  through callbacks, so a file is not read into memory first. `.npz` is a zip archive of `.npy`
  files, which MLX reads only in Python (with Python's `zipfile`): this library reads the
  archive's directory itself (about 150 lines: stored entries, zip64) and gives each entry's
  region to MLX. Compressed archives (`np.savez_compressed`) need the `npz-deflate` feature,
  which adds `miniz_oxide`; without it they are an error that names the feature. The
  checksum of a compressed entry is verified; a stored entry's is not, since its bytes are
  not read here. Safetensors loads from memory too (`load_safetensors_bytes`).
  Writing `.npz`, and writing safetensors or `.npy` to memory, came with 8g.
- Exported functions. `ImportedFunction` loads a function that `mx.export_function` (Python),
  Swift or `export_function` here wrote, and calls it with positional and named arrays;
  `export_function` writes one trace of a closure. The exporter that collects several traces
  into one file, and exporting with named arguments, came with 8g. MLX gave the operations of an
  imported function the first stream of their device in the process, which may belong to
  another thread, and a call from the loading thread then failed ("There is no Stream(gpu, n)
  in current thread"): `patches/mlx/0002-import-on-the-calling-threads-stream.patch` gives them
  the loading thread's default stream. To be offered upstream.
- Devices. `metal::device_info` (the GPU's name and architecture, memory size, largest buffer,
  recommended working set, buffer limit) and `metal::start_capture`/`stop_capture`.
- Tests against Python MLX 0.32.5 (`tools/make_reference.py`, groups `signal`, `host`, `linalg`,
  `files`, `functions`), and error cases for each group; `tests/no_cpu.rs` for the build
  without the CPU backend. Size of 8f: M.

**8g. What the gap list had left for later.**

The three rows of 8d's table that were marked "later": two products, the exporter with keyword
arguments, and writing files to memory and as `.npz`.

- Products. `block_masked_mm` and `Array::hadamard_transform`, bound from mlx-c.
  - `block_masked_mm` is a matrix product with whole blocks of 32 by 32 or 64 by 64 elements
    left out: of the left side, of the right side, of the result, one mask element per block. A
    bool mask keeps or drops its blocks; a mask of numbers multiplies them. On the CPU MLX has
    it for float32 alone (another type is an error when the result is evaluated); on the GPU
    for float16 as well.
  - `hadamard_transform` is along the last axis, for lengths `m * 2^k` with `m` of 1, 12, 20 or
    28. Another length is an error when the result is evaluated, not when the operation is
    built. float16 and bfloat16 are kept; whole numbers become float32.
  - Against Python MLX 0.32.5 on the CPU (the `products` group, 23 cases; the float16 product
    from the same values as float32, rounded): the masked product within 5.2e-6 of its size,
    on the GPU and on the CPU (whose sums differ between machines as the GPU's do), the
    transform equal in float32 on both and within 1.5e-3 of its size in float16.
- The exporter. `Exporter` is `mx.exporter`: it traces its function once per kind of input and
  adds each trace to one file. `Exporter::new` is mlx-c's exporter. mlx-c 0.8.0 makes an exporter
  from a function of positional arguments only, and the keyword arguments of
  `mlx_function_exporter_apply_kwargs` are then inputs of the trace that the function is never
  given; so the runtime layer has one function, `mlx_rt_function_exporter_new_kwargs`
  (`runtime/src/export.cpp`), for `Exporter::with_named`. `export_function_with` is mlx-c's
  `mlx_export_function_kwargs`. A function with named inputs is a closure over the positional
  inputs and a map of the named ones. What was learned:
  - A trace that fails finishes the exporter. MLX records a trace's kind before it runs the
    function and keeps the record when the function fails; the next trace with as many inputs is
    compared with that empty record, which reads out of bounds (Python MLX 0.32.5 crashes on
    it). `Exporter` returns an error for every trace after a failed one instead. A repetition of
    a kind it has is refused by MLX before anything is recorded, and the exporter goes on.
  - The file is created, or emptied, when the exporter is made, and is whole after every
    trace: MLX rewrites the count of traces in its header each time. A trace whose function
    failed writes nothing; one that fails while it is written leaves a file that does not load.
  - Captured arrays have to be evaluated first. One that is not goes into the file as the
    operations that compute it, and one still to be read from a file (a weight just loaded)
    fails the trace: MLX has no file form for the read.
  - How MLX tells traces apart. It compares a new trace with an earlier one input by input,
    the named inputs after the positional ones in the order of their names, and requires only
    that the earlier trace's names are among the new one's. So after a positional trace of two
    inputs, a trace of one input and one named input of the same types and shapes is refused
    as a repetition; in the other order both are in the file and each call finds its own. For
    the same reason a loaded function takes the last positional inputs of a trace under any
    names. Both are documented and tested as they are.
  - Not bound: the text MLX can store with an exported function (`metadata` of the C++
    `exporter`, which mlx-c does not pass on or read back), and exporting to a callback instead
    of a file.
- Files to memory. `save_npy_bytes` and `save_safetensors_bytes` give MLX a writer over a
  vector (`mlx_save_writer`, `mlx_save_safetensors_writer`), so the bytes are MLX's own: a
  `.npy` file is byte for byte Python's, and so is a safetensors file of one array. With several
  arrays the order of the arrays in a safetensors file is that of MLX's hash map and differs from
  one call to another and between a file and memory (the map is copied once more on the way to
  a file); what a reader finds is the same. The bytes are a copy of the values.
- `.npz`. MLX writes archives only in Python, with `zipfile`, so `save_npz` and
  `save_npz_bytes` write the archive here, about 100 lines beside the reader of 8f: each array
  as MLX's `.npy` bytes, stored, in the order of the names, with the format's first date, so
  that the same arrays give the same bytes; sizes, places and counts that do not fit 32 bits
  in the zip64 layout; to a file beside the path that takes the path's place when it is
  complete. `save_npz_compressed` deflates each array and needs the `npz-deflate` feature, as
  reading such an archive does. One array's file at a time is in memory. An empty name is
  refused: Python MLX reads `.npy` back as the name `.npy`. No test writes 4 GiB, so the zip64
  layout is tested forced, on a small archive.
- Tests. Against Python MLX 0.32.5: the groups `products` and `written` of
  `tools/make_reference.py` (the second holds a safetensors file of one array and a function
  with optional keyword arguments exported with `mx.exporter` for four kinds of input, which
  the tests export again themselves and compare with what Python computed); the functions of
  `functions` exported here with several traces and with named inputs; the bytes of `.npy`
  files. In the other direction `tools/read_written.py` has Python MLX and NumPy read what the
  tests wrote (they leave it in the directory `MLX_RT_WRITTEN_DIR` names): the `.npy` and
  safetensors bytes, the archives stored, compressed, in the zip64 layout and with names
  outside ASCII, checksums included, and the three exported functions, loaded with
  `mx.import_function` and called. It is run by hand, since CI has no Python MLX; the tests ran
  on an Apple M3 Ultra with 256 GB and Python read their files on an Apple M1 Max with 64 GB,
  with equal arrays and results throughout. Error cases for each function, and
  `tests/no_cpu.rs` for the build without the CPU backend. Size of 8g: S.

### 9. Serving runtime: continuous batching and KV/memory

- Goals. One model on one `Worker` serving many sequences at once: sequences join and leave at
  every step; prompts are read in chunks mixed with the decoding of other sequences; KV cache
  memory is allocated in fixed blocks rather than one buffer per sequence, shared between
  sequences with a common prefix, kept after a request ends for the next one that starts the same
  way, and given back under memory pressure; all of it inside the priority, yield and `Gate` model
  of milestone 5, so that batching is one more task on a worker and not a second scheduler.
  Architectures stay outside: the library defines what a model implements to be batched.

- How others do it (public documentation and code):

  | | Batching | KV memory | Prefix reuse | Under memory pressure |
  |---|---|---|---|---|
  | vLLM | One scheduler step per forward pass; a token budget per step; decoding sequences first, prompt chunks fill the rest (chunked prefill); all tokens of a step flattened into one batch | Paged: fixed blocks of tokens, a block table per sequence, attention kernels that read through the tables | Automatic prefix caching: a full block is named by a hash of its tokens and of its parent's hash (plus extra keys), shared by reference count; freed blocks stay cached in LRU order until reused | Preemption of the latest sequences, recomputed later (or swapped to host memory) |
  | mlx-lm (`BatchGenerator`, server) | A prompt batch and a generation batch; prompts prefilled in batches of a few, in steps of up to 2048 tokens, then merged into the generation batch; sequences of different lengths aligned by left padding and a mask | One contiguous cache per layer for the whole batch (`BatchKVCache`), extended, filtered and merged by copying when sequences join and leave | `LRUPromptCache`: a trie over token sequences holding whole caches, the nearest prefix copied for a new request, trimmed to a byte limit | Trimming the prompt cache by bytes |
  | llama.cpp server | A fixed number of slots; continuous batching on by default; prompt tokens and decode tokens of all slots in one batch, split into micro-batches | One unified KV buffer whose cells are tagged with the sequences they belong to, so a cell can be shared | Per slot: the longest common prefix with the slot's previous prompt is kept (`cache_prompt`); optionally shifted chunk reuse (`--cache-reuse`); slots saved to and restored from files | Context shifting, fixed slot count |
  | oMLX (an MLX server) | mlx-lm's `BatchGenerator` | Blocks with prefix sharing and copy-on-write, after vLLM | A hot tier in memory and a cold tier on SSD in safetensors files, restored on a matching prefix even after a restart; recurrent layers' state stored beside the blocks | Offload of blocks to the SSD tier; a memory guard |

  What carries over to Apple silicon: memory is unified, so there is no "swap to host" tier; the
  second tier is the disk. The GPU is one, shared with the window server and other processes, and
  bandwidth-bound in decode, so a larger decode batch is close to free up to a point and a long
  prefill chunk is not (milestone 5's numbers). MLX's attention reads contiguous keys and values,
  so paging needs either a gather before attention or a kernel of its own. And the hybrid models
  common today (gated delta, Mamba-style and sliding-window layers beside full attention) have
  per-sequence state that is not per token, which a block cache must handle explicitly.

- The design chosen.
  - **The batch is a task.** A `Batcher` is a task on the model's worker, one per model, that runs
    one step per scheduling turn: admit, build the step's batch, run the model's forward once,
    sample, hand tokens out. Requests come from any thread through a `BatchHandle` (`Send`,
    `Clone`), which takes token ids and returns a stream of token ids; arrays never leave the
    worker, as in milestone 3. The task's priority is that of its most urgent running or waiting
    request, updated by the batcher itself at every step through `set_priority`; between models
    and across a `Gate` everything stays as milestone 5 promised.
  - **Decode first, prompts fill the budget.** Each step takes one token of every decoding
    sequence, then prompt chunks, most urgent request first, until the step's token budget is
    reached. The budget is a `ChunkSize::Target` as `Prefill` has, sized from the time of the
    previous steps, so a step takes about the target (300 ms by default for prompt work, which is
    what milestone 5 measured as a third of a second of wait for a tenth of the throughput) and a
    decode-only step takes what it takes. A step with prompt tokens has yield points between
    layers, unless its priority is `Interactive`; a decode-only step has none (milestone 5
    measured an evaluation per layer at 83 % of a decode step's time).
  - **One forward over all tokens.** The step's tokens are flattened, decode tokens and prompt
    chunks together, with per-sequence spans and positions, as in vLLM: the matrix products, which
    are most of a decode step's memory traffic, read the weights once for all sequences. Attention
    is the only part that needs to know about sequences, and that is the library's (next item).
    If the measurement shows that a mixed forward is slower than two (one decode batch, one
    prompt chunk), the batcher runs two forwards in the step instead; the model interface is the
    same.
  - **Attention over the cache is the library's, the rest is the model's.** The model computes
    queries, keys and values (projections, norms, its RoPE with the positions the batch gives) and
    calls `cache.attend(layer, q, k, v, &opts)`, which writes the new keys and values into the
    sequence's blocks and returns the attention output for every token, causal within each
    sequence. The library owns the memory layout, so it owns the kernel: a paged attention kernel
    written with 8a for decode tokens (reading keys and values through the block table, no
    gather), and for prompt chunks a gather of the sequence's blocks into a contiguous view then
    MLX's `scaled_dot_product_attention`, which is compute-bound there and where a gather costs
    little against the chunk. Options per layer: sliding window, attention sinks, logit soft cap,
    a scale, and spans of bidirectional attention (image tokens in some vision-language models).
  - **Blocks.** Per attention layer, one pool array of keys and one of values, shaped
    `[blocks, kv_heads, block_size, head_dim]`, in the model's element type. A block holds
    `block_size` tokens (32 by default, measured against 16 and 64). Each sequence has a block
    table on the host (`Vec<u32>`), turned into a small `int32` array per step. New keys and values
    are written with `scatter` (or `slice_update_dynamic`) into the pool and the pool replaced by
    the result, which MLX does in place when the pool has no other reference, as the example's
    cache does with `slice_update` today; a test checks that with the memory counters. The pool
    grows by reallocation at a step boundary (one copy of what is live, by a quarter, up to the
    budget; it doubled until milestone 11's measurements; for cached blocks under the prefix
    cache's limit by an eighth, since the blocks the limit then has no room to cache stay free) and shrinks by moving live blocks down and slicing, when the worker is idle;
    preallocating all memory at start, as servers on discrete GPUs do, would take memory from the
    rest of the machine, which on a Mac is the user's.
  - **Per-sequence state.** Layers whose state is per sequence (gated delta and other recurrent
    layers, convolution states) declare its shape; the library keeps one slot per running sequence
    in a state pool `[slots, ...]` and passes the model the rows of the step's sequences, taken
    with `take` and written back with `put_along_axis`. Sliding-window layers drop blocks older than
    the window from the sequence's table (the block is freed if no other sequence holds it).
  - **Prefix cache.** A full block is named by a 128-bit hash of its parent's name, its tokens and
    extra keys: a fingerprint of the model's weights and cache layout, hashed with the version
    of this library and the commits of MLX and mlx-c it is built from (what a block holds depends
    on the code that computed it: the files of the disk tier that another build wrote are never
    found, and go as the directory's limit takes them), a salt the caller may give per request (so that clients who must not share caches do not), and the hashes of images or
    audio whose placeholder tokens the block contains. Shared blocks are counted; only full blocks
    are shared, and a sequence's last, partial block is its own, so a block is never written while
    shared and no copy-on-write is needed. A block whose count drops to zero keeps its name and
    goes to an LRU list; allocation takes unnamed free blocks first, then the least recently used
    named ones. For models with per-sequence state a prefix can only be resumed where the state at
    that point was kept: the batcher stores a snapshot of the state at the end of every prompt
    (rounded down to a block) and, optionally, every `n` blocks during prefill, attached to the
    block's name; a lookup takes the longest chain of blocks that ends at a snapshot. A snapshot
    goes with its block's name, whether the block is evicted or taken by an allocation. A
    finished sequence's blocks go to the list from its last block to its first, so that the
    least recently used end of a cached prefix goes first and the prefix is shortened, not cut
    off at its head. What the list and the snapshots keep can be bounded on its own
    (`BatcherOptions::cache_limit`), the least recently used given back first. One thing goes
    before a cached block that ends at a snapshot: the snapshots at earlier blocks of the same
    prompt, which that one stands in for (a request that agrees with the prompt as far as the
    later snapshot resumes there), when they are enough to keep the block. A conversation that
    grows turn by turn then gives up the snapshots of its earlier turns and keeps resuming at
    its newest, where its newest snapshot used to go first. A snapshot that a request resumed
    from while a later one was kept is where prompts part (the end of a system prompt several
    conversations share): it is not given up this way.
    The snapshots kept on the way through a prompt (every `n` blocks, not at its end and not at
    a point the request named) are of use to a request that shares less of the prompt; the
    requests that send it again, and the next turn of its conversation, resume at a later one.
    So once a later snapshot of the prompt is kept, those on the way are the first to go, before
    any cached block and before the snapshot at the end of any prompt, the least recently made
    first and of whichever prompt, when they are enough. With a disk tier they go to its files
    as the rest of what leaves memory does: a request that shares less of a prompt no longer in
    memory resumes from them there. One that a request has resumed from is no longer on the way:
    it is kept as the ones at the ends of prompts are. The last one of a prompt that is still
    being read, or whose end has left memory, is where that prompt is resumed, and goes as any
    other. Under a small limit the cache then holds the ends of prompts, where it held the
    snapshots on the way through the most recent ones.
    A request whose prompt starts as one that a running request is still reading does not read
    that start a second time beside it (`BatcherOptions::follow`, on by default): it stays in
    the waiting line, taking no place, until the running request has read what the two have in
    common as far as the waiting one can resume (for a model with state, the last snapshot
    point among the blocks they share), and is then admitted and finds the blocks, and the
    snapshot, in the cache. It waits only for at least eight blocks more than memory and the
    disk tier give it already; requests behind it are admitted past it; and when the running
    request ends, is cancelled or is preempted first, it is admitted with what there is. Its
    tokens are those of a request that comes after the other has finished.
  - **Memory accounting.** A `MemoryBudget` (`Send`, `Sync`) is shared by everything that holds
    memory on purpose: weights (counted once, from `held`), KV pools, state pools, the prefix
    cache. It has a limit and a low-water mark. A holder registers as a `Reclaim` with what it can
    give back and at what cost, in three levels: cached blocks no one uses (cheapest), blocks of
    the disk tier's candidates (written, then dropped), and running sequences of the lowest
    priority, latest first (preempted: their blocks dropped, the request put back in the waiting
    line, its prefix recomputed or found again in the prefix cache). Reclaiming is cooperative,
    because arrays are not `Send`: the budget asks the owning worker, through a control job that
    runs before the next step, and the batcher that needs memory waits as a `Step::Wait` for the
    bytes or, after a bounded wait, leaves the request waiting rather than failing the process.
    The limit can be changed while everything runs (`MemoryBudget::set_limit`). A sequence that
    the budget can never hold, whatever the other holders give back (`Account::room`: the limit
    less what they hold and cannot give back), fails before any of it is read, with an error
    that says so (`Error::is_no_room`), as does one longer than the batcher's blocks.
    The system's memory pressure (`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`, a public API that needs
    no privilege) lowers the budget's limit: on a warning, cached blocks go down to the low-water
    mark; on critical, `Background` sequences are preempted too. MLX's own limits stay what they
    are, one for the process (milestone 3). MLX's cache of free buffers is outside the budget;
    `fit_mlx_cache` bounds it by what the batcher's steps take, measured by MLX's peak, per kind
    of step (decoding only, reading prompts, a prompt read alone): before each step the limit is
    the most a step of its kind or a smaller one has taken, so that between the steps that read
    prompts the cache keeps what decoding takes, not what the largest lone step took.
    `prompt_mlx_cache` bounds it lower for the steps that read prompts alone, to save memory at
    a long prompt's peak: the limit is set before such a step and put back after it, so that
    decoding keeps its buffers (docs/bench.md, "MLX's cache bounded while a prompt is read").
    MLX ends a command buffer once its inputs pass a limit (50 MiB on a Max or an Ultra), the
    weights and the pools of keys and values counted with the rest, and each buffer's end costs
    the GPU time: `decode_buffer_megabytes` raises the limit for the steps that only decode, whose
    inputs are mostly those (`metal::set_command_buffer_limits`), and puts it back for the steps
    that read prompts (docs/bench.md, "Decoding steps at 8 clients: MLX's command buffers"). It is
    off by default: a step that reads a prompt right after decoding steps run so takes longer
    (docs/bench.md, "The command buffers' limit and a conversation's next turn"). A step
    that keeps snapshots of the state lets go first of what keeping them lets go of after it:
    the snapshot of generated tokens that each one replaces, and what the snapshot and prefix
    cache limits give back with the new ones counted. In a decoding step built on the tokens of
    the step before, those at block ends are taken once that step has been read, so that an
    answer that stopped there keeps the snapshot before. A model that keeps states inside a
    piece gives each row's own copy, made where its recurrence reaches the place kept: MLX runs
    the operations that nothing else reads last, so a copy taken at the end of the step would
    hold every layer's state at that place for the whole batch through the step. A step that
    runs no model is not measured: an idle batcher's copy of the pools made smaller would
    otherwise count as a decoding step. The pools grow and shrink one array at a time, each copy
    evaluated before the next is made, so that the old and new pools are not both held whole.
    With no step in flight, what a step kept is read once MLX has let go of what its work used
    (`synchronize`): Metal reports the work complete on a thread of its own, and until then its
    buffers count as active, so that the step would seem to keep them.
  - **Idle work** (`BatcherOptions::idle`, on by default for a minute after the last request).
    A model that has computed nothing for a second or two answers its next request late: the
    first token comes 0.1 s later for Qwen4-35B-A3B on an M3 Ultra and 0.14 s later on an M6
    (docs/bench.md, "The first token after an idle time"); the GPU slows down within half a
    second. The batcher runs work every given time while it has nothing running, waiting, loading
    or submitted: tokens read by the model on a one-block cache of their own (`IdleWork::Tokens`),
    which keeps the GPU from slowing down, or a closure of its own (`IdleWork::Run`). By default
    (`Idle::default`) the model reads token 0 every second, for a window of a minute after the
    batcher last had work: the runs cost processor time and power while they go on (7 % of a
    core on the M3 Ultra), so they stop when the window is over, and the first request after it
    is as late as without them; the next request starts the window again. The work's cache is
    made at its first run and kept until the window is over, through the requests within it
    (`BatchStats::idle_bytes`): made anew at the end of each request instead, the first token 5 s
    after a request came 7 ms later on the M3 Ultra. Nothing of the pools, the prefix cache or the
    requests' sampling is touched; a request submitted while the work runs waits for the rest of
    that run. Its runs and their time are counted (`BatchStats::idle_runs`, `idle_micros`).
    A worker that gives MLX's cache back after an idle time longer than the pace
    (`WorkerOptions::clear_cache_when_idle`) does so only once the window is over.
    - The default work is done only for a model that says it helps (`BatchModel::idle_work_helps`,
      true by default; `Idle::only_where_it_helps`). Qwen4 with its experts in files says no:
      there the first token after an idle time was 70 ms late with a token read every second as
      without, so the reads would cost power for nothing. The rule is the model's, not the
      server's, so that every engine on the batcher gets it; work the caller chose
      (`Idle::tokens`, or an `Idle` with `only_where_it_helps` false) is done for any model.
  - **In turn** (`BatcherOptions::in_turn`, off by default). Rows computed in one pass round
    differently in the last bits than each alone, and a model whose quantization leaves two tokens
    close answers differently in a batch than alone. With the option a step is for one sequence,
    the next in turn among those of the most urgent priority: every pass has the one row it has
    when the sequence is alone, so its answer does not depend on who else is running. The
    sequences are admitted together and share the cache as before; the throughput is one
    sequence's. `BatcherOptions::alone` is not used.
  - **Exact resume** (`BatcherOptions::exact_resume`, off by default). A model with state reads a
    prompt in pieces, and the same tokens read in other pieces round differently in the last
    bits: with a prefix in the cache a request reads less in its first piece than without, and a
    model whose quantization leaves two tokens close can answer differently. With the option a
    prompt's pieces depend on the prompt alone: each runs to the next of its snapshot points and
    ends there (also for a model that keeps its state inside a piece, and whatever the step has
    left), a request resumes only at one of its own points, and only what was read as a prompt
    is found again (the blocks and the state of generated tokens are not kept for later
    requests). The engine names the same points for the same start of a prompt
    (`mlx_rt_chat::Text::turn_points` finds them for a chat request: the end of the system
    message, the start of each assistant message, where the answer starts). The name of a block
    tells the pieces its positions were read in beside their tokens, so a request finds a block
    only if it would read the same tokens in the same pieces from its start: two requests whose
    points differ share the blocks up to the last piece they have in common, and a snapshot is
    never resumed after blocks that another partition of the prompt left under the same tokens
    (before, a prompt that ended inside a piece of a longer one left blocks that the longer
    one's later readers mixed with its own, and answered differently with the cache than
    without). `BatcherOptions::point_spacing` passes over the points that lie closer than a
    number of blocks to the end of the piece before them, the same way in every request: a
    pass has a fixed cost (docs/qwen4-design.md), so two points a few blocks apart cost more as
    two pieces than the blocks between them cost to read again. Measured with
    Qwen4-35B-A3B-oQ3e: the same request streamed and not, a prompt with the cache on and off,
    and three rounds of tool calls with the cache on and off gave the same text three times out
    of three, where each differed without the option. Requests read in one step with others
    still differ from the same requests alone: a step's tokens are one batch.
  - **Disk tier, optional.** Given a directory, named blocks that leave memory are written there
    rather than dropped, and found there by name: on every way out of memory (taken by an
    allocation, given back for the prefix-cache limit, the snapshot limit or the budget, or
    still cached when the batcher ends). A step does not copy a block's bytes to the host and
    never waits for the disk: on the worker the blocks that leave are gathered out of the pools
    into a buffer of their own on the GPU (the pools go on being written), and a thread of the
    store reads the bytes where MLX keeps them, checksums them and writes the files; snapshots
    are lent as they are. The memory on its way to the files is counted in the budget and bounded
    (`spill_limit`, 1 GiB by default); of what leaves memory beyond it the heads of prefixes are
    written first. The rest of what is given back for the prefix-cache limit stays in memory,
    over the limit, and is sent while the batcher is idle, as the writes before it are done (the
    tier's thread wakes the batcher as each batch is written): a prompt that leaves memory all at
    once as it ends, under a small limit, would otherwise lose its end. Its blocks are held
    meanwhile as a sequence's are and its snapshots kept apart, up to another `spill_limit`, so
    that no step a request waits for gathers them or goes through them; an allocation that finds
    no block free, or the budget, takes them as cached blocks, and what an allocation or the
    budget takes beyond the room is dropped unwritten, as without a tier. The tier counts the bytes it writes
    (`DiskTier::bytes_written`) and may be given a write budget (`DiskTier::set_write_budget`,
    so many bytes in a period, none by default) for a disk whose wear matters: a file that would
    go over it is not written and is counted, and the batcher gathers no more than the budget
    has left less what it has sent that is not written yet. Two safetensors files per block at most,
    `<name>.block.safetensors` with every layer's keys and values and, where a snapshot of the
    state was kept at the block's end, `<name>.snapshot.safetensors` with the state alone; each
    has the model fingerprint, the version of the format and a checksum in its metadata. Read
    back: before a request starts, the batcher takes a block for each block its prefix lacks in
    memory (the pools grow for them as for a running request), and reads only what got one, as
    far as the request can resume: for a model with state, as far as the last block with a
    snapshot, and that one snapshot. The other snapshots of the prefix stay in their files; a
    later request that shares less of the prompt finds the blocks in memory and reads the one
    snapshot it resumes from. The blocks and snapshots written to make room
    for the read go to the store's thread after it: the thread does one thing at a time, in
    order, the read does not need them, and the request waits for the read (a file the read
    does need, such as a snapshot let go of for the room, is written first). The store's
    thread reads into page-aligned memory, and the worker wraps it with `Array::from_external`
    (no copy, milestone 6) and scatters it into the pool in one write per layer; the request
    waits as a `Step::Wait` meanwhile, and other sequences step. It has
    one of the `max_sequences` places while its prefix is read, and runs as soon as the read is
    in, before the other waiting requests: what is read back is cached memory like any other,
    and a request left waiting for a sequence to end would find its blocks taken by the running
    prompts, or its snapshot gone for the snapshot limit, and read its whole prompt after the
    files were read for it. So no more prefixes are read at once than there are places. The
    checksum is CRC-32C over the tensors' bytes, computed in four interleaved lanes with the
    processor's CRC instructions (a table where there are none), and checked a megabyte at a
    time as the file is read, while the bytes are in the processor's cache: a changed byte, a
    cut file or a file of another length is found as before, at several times the speed of the
    keyed hash (SipHash-2-4) of the version before. A file that fails its checksum or
    fingerprint, or that another version of the format wrote (the version before included), is
    a miss and is removed (the first version's files are removed when the directory is opened).
    A request that comes while its prefix is still on its way to the files does not find it.
    The directory has a size limit, LRU by last use, a snapshot going with its block, and an
    index rebuilt from the files at start. Prompts become files on disk, so the tier is off
    unless a directory is given (`--disk-cache` in `examples/serve`), and a caller who needs the
    files sealed gives a `BlockCodec` that transforms the bytes on their way out and in; the
    library chooses no key.

- What a model implements:

  ```rust
  pub enum LayerCache {
      Attention { kv_heads: i32, head_dim: i32, dtype: Dtype, window: Option<i32> },
      State { shapes: Vec<Vec<i32>>, dtype: Dtype },   // per-sequence, fixed size
      None,
  }
  pub trait BatchModel: 'static {
      fn layers(&self) -> Vec<LayerCache>;
      fn fingerprint(&self) -> [u8; 16];               // names the weights and the layout
      /// Logits for `batch.sample_rows()`, one row per sequence that samples this step.
      fn forward(&self, cx: &mut Cx, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array>;
  }
  pub struct Batch { .. }       // tokens [T], positions [T], spans per sequence, sample rows,
                                // optional input embeddings for multimodal tokens
  impl CacheView<'_> {
      pub fn attend(&mut self, layer: usize, q: &Array, k: &Array, v: &Array, o: &Attend) -> Result<Array>;
      pub fn state(&self, layer: usize) -> Result<Vec<Array>>;      // rows of the step's sequences
      pub fn set_state(&mut self, layer: usize, state: Vec<Array>) -> Result<()>;
  }
  pub struct BatcherOptions {
      pub block_size: i32, pub max_sequences: usize, pub step: ChunkSize,
      pub budget: MemoryBudget, pub disk: Option<DiskTier>, pub snapshot_every: Option<i32>,
  }
  impl Batcher {
      pub fn spawn<M: BatchModel>(worker: &Worker, model: Owned<M>, o: BatcherOptions) -> Result<BatchHandle>;
  }
  impl BatchHandle {
      pub fn submit(&self, r: Request) -> Result<Generation>;  // Send; tokens as they come; drop to cancel
  }
  pub struct Request {
      pub tokens: Vec<u32>, pub max_tokens: u32, pub stop: Vec<Vec<u32>>,
      pub sampling: Sampling, pub priority: Priority, pub cache_salt: Option<[u8; 16]>,
      pub media: Vec<Media>,    // embeddings an encoder made, with their content hash and token span
      pub adapter: Option<AdapterRef>, // a low-rank adapter loaded beside the model (9d)
      pub snapshots: Vec<u32>,  // models with state: prompt positions to keep the state at as well
  }
  ```

  Sampling runs batched on the worker over the step's logits, one row per sequence with its own
  settings: greedy, temperature, top-k, top-p, min-p, repetition and presence penalties, a seed per
  request. The rows that draw are one chain over `[rows, vocabulary]`: their scores are sorted
  once, for top-k and top-p both, and filtered, given their noise and picked together; a row's
  token is the one it would get alone, scores equal to the k-th best all kept. A `LogitsHook` lets an engine mask logits (grammar-constrained output) without the
  library knowing grammars ([structured-output.md](structured-output.md) says what a hook is asked
  and what it must bring; `examples/grammar` is one written with the public items alone). The token ids reach the host once per step, which is the step's
  synchronisation point; the next step's graph is built while the GPU finishes, as mlx-lm's
  generation loop does, except at steps where sequences join or leave. Encoders (vision, audio)
  are run by the engine, as tasks of their own on the same worker or on the Neural Engine
  (milestones 6 and 7), and their outputs enter a request as `Media`.

  A request can also ask what the model gives tokens it is handed, without generating
  (`BatchHandle::score`): a prompt and the token sequences that may follow it, answered with the
  log probability of every one of those tokens given the prompt and the tokens before it.

  ```rust
  impl BatchHandle {
      pub fn score(&self, r: ScoreRequest) -> Result<Scores>;  // Send; wait() for the values; drop to cancel
  }
  pub struct ScoreRequest {
      pub prompt: Vec<u32>, pub continuations: Vec<Vec<u32>>,
      pub priority: Priority, pub cache_salt: Option<[u8; 16]>, pub media: Vec<Media>,
      pub adapter: Option<AdapterRef>, pub snapshots: Vec<u32>,
  }
  ```

  The prompt is read once, as a generating request reads it (found in the prefix cache as far as
  it is there, its full blocks kept for later requests). The row after its last token gives the
  first token of every continuation, so continuations of one token cost no pass of their own. A
  longer continuation is read as one piece with a row of scores per token, where a generating
  request would take a step per token; the first of them goes on in the prompt's sequence, and
  each other one in a sequence of its own that starts from the prompt's end: it shares the
  prompt's full blocks, gets a copy of the partial last block, and for layers with a state per
  sequence a copy of the state after the prompt's last token. Nothing of the prompt is read
  again. The continuations' blocks are not named: nothing after the prompt is kept in the prefix
  cache. The sequences of a scoring request are scheduled, preempted and counted against
  `max_sequences` like any other, in the same steps as requests that generate; a `LogitsHook`
  is not asked about them. The values are the scores as the model computes them (before any
  hook or sampling setting), cast to float32, each less the logarithm of the summed exponentials
  of its row.

  They are what a generating request forced along the same tokens would see, to the rounding of
  the scores: a piece of several tokens and a step of one token round a model's products in
  other orders, as two batches of other sizes do. They are not promised to be the same bits.

- Promised, in the documentation of `Batcher`: a sequence's tokens are those it would get alone
  with the same sampling and seed, up to the rounding of products whose kernel depends on the
  number of rows (milestone 5 described when); joins, leaves, preemption and prefix hits do not
  change that; a request's step order follows its priority as milestone 5's tasks do; memory held
  by the batcher does not pass its budget except by one step's worth of new blocks. Not promised:
  a bound in time; fairness between requests of one priority beyond taking turns at admission;
  that a preempted request keeps its place.
- Left out: draft models and multi-token prediction heads (speculative decoding with proposals
  looked up in the sequence is 9c); splitting one model across workers or machines; any HTTP,
  chat template or tokenizer, which are the engine's (11). Several adapters (LoRA) in one batch
  were left out at first and are 9d.
- Open questions. Is one mixed forward faster than a decode forward plus a prompt forward on
  Apple GPUs, and from which number of decode sequences? Which block size makes the paged decode
  kernel as fast as MLX's attention on a contiguous cache (the target: within 5 % for one
  sequence)? Does `scatter` into a pool held once really stay in place inside a `Compiled` step?
  How often should hybrid models snapshot state, given that a snapshot of a 9B hybrid model's
  recurrent layers is on the order of tens of MB per sequence (measured in the fourth memory
  pass: 50 MiB for Qwen3.5-9B, where the keys and values of the 512 tokens between two snapshots
  are 16 MiB, so that the snapshots are most of what the prefix cache keeps)? Quantized KV: does a dequantizing kernel keep decode at
  the same speed while halving the cache? (Answered in 9b: yes within 1 %, in 8 bits and in 4;
  what 4 bits cost is in the answers, not in the speed: 0.6 % of perplexity at windows of 2,048
  tokens, as in mlx-lm.)
- Tests. CI, on the small model of the repository made to implement `BatchModel` and on a
  fake model for the scheduling: batched greedy output equal to the output of each sequence alone
  for mixed prompt lengths; sequences joining and leaving at every step; a prefix hit giving the
  same tokens and logits within the rounding above as a cold run; eviction and preemption with a
  budget of a few blocks; the disk tier written, dropped, and read back to the same bits, and a
  corrupted file treated as a miss; the priority promises with the fake model, as
  `tests/wait.rs` does today; the pool updated in place (memory counters, as
  `slice_update_memory.rs`); the paged decode kernel against MLX's attention on a gathered cache.
  Real Mac: throughput and latency at 1 to 16 sequences, block sizes, the mixed forward against
  two, memory pressure with other programs running (11). Size: L.

**9a. Attention over selected positions, and rows kept beside the keys.**

- Goals. Some architectures do not let a query attend to every earlier position once the context
  is long. A small scorer picks, per query, a bounded set of positions (in public models: the
  best-scoring blocks of a few tokens, plus the query's own unfinished block) and attention reads
  only those; `mlx_lm/kernels/sparse_attention.py` (MIT) names three such families. Two things
  are missing in the cache layer for a model of that kind to be served, and both are free of any
  architecture:
  1. *Rows kept with the blocks.* The scorer keeps a little data per position or per group of
     positions (a compressed key per group, say). It has to live where the keys and values live:
     found again with a shared prefix, written to the disk tier and read back with its block,
     moved when the pools shrink, counted in the block's bytes.
  2. *Attention with a selection.* `CacheView::attend` with, per query, the positions it may
     read, for a step that mixes decoding sequences and prompt chunks.
  What the scorer computes, how it picks, and when a selection is worth making are the model's.
- API.

  ```rust
  pub enum LayerCache {
      Attention { .. }, State { .. }, None,        // as before
      /// One row of `shape` per `every` positions, kept in the blocks
      Rows { shape: Vec<i32>, dtype: Dtype, every: i32 },
  }
  impl CacheView<'_> {
      /// rows [tokens, ...shape] of the step's tokens (a layer with `every` 1)
      pub fn set_rows(&mut self, layer: usize, rows: &Array) -> Result<()>;
      /// rows [n, ...shape] of one span's sequence from its row `first` on
      pub fn set_rows_of(&mut self, layer: usize, span: usize, first: i32, rows: &Array) -> Result<()>;
      /// rows `range` of one span's sequence, [n, ...shape], those written in this step included
      pub fn rows(&self, layer: usize, span: usize, range: Range<i32>) -> Result<Array>;
      /// `attend`, each token reading only the positions of its row of `selected.positions`
      pub fn attend_selected(&mut self, layer: usize, queries: &Array, keys: &Array, values: &Array,
                             o: &Attend<'_>, selected: &Selected<'_>) -> Result<Array>;
  }
  pub struct Selected<'a> {
      /// int32 [tokens, width]: positions in the token's own sequence; negative entries are none
      pub positions: &'a Array,
      pub read: SelectedRead,       // Auto, Gather or Mask
  }
  ```

  A model declares a `Rows` layer as one more entry of `BatchModel::layers`, at an index of its
  own choosing (the entries are the model's numbering, not the network's). Row `r` of a sequence
  belongs to positions `r * every` to `(r + 1) * every - 1` and lies in the block of those
  positions, so `every` has to divide the block size; the pool is
  `[blocks, block_size / every, ...shape]`. Only full blocks are shared and a prefix is resumed
  at a block boundary, so the rows of a shared block are complete, provided the model writes a
  group's row in the step that reads the group's last position, and provided a row depends on
  nothing but the tokens before the end of its group (the rule the keys and values already
  follow).

  The selection is an array, not host data: it comes out of a top-k on the GPU and is not read
  back. Each row lists positions of the token's own sequence, in any order, each at most once
  and none after the token itself; the rows are padded with negative entries to a common width.
  The library does not check this (the array is not evaluated when the step is built); a
  position listed twice counts twice when rows are gathered.
- What reads the selection. Two ways, chosen per span:
  - *Gather*: the selected rows of keys and of values are gathered out of the pools through the
    block table (`[queries, width]` blocks and offsets), each query becomes a batch entry of
    MLX's fused attention with a mask for its padding. The cost is `queries * width` rows,
    whatever the context: the way for a decoding step once the context exceeds the width.
  - *Mask*: the span's blocks are gathered into contiguous keys as `attend` does, and the
    selection becomes a boolean mask `[queries, context]`. The cost is that of dense attention,
    so nothing is saved, but nothing is gathered per query: the way for a prompt chunk, where
    `queries * width` rows of keys and values would be several GiB.
  `SelectedRead::Auto` picks between them from the sizes; the rule is fixed by measurement (see
  Done). Decoding sequences with a selection do not go through the paged kernel: its point is to
  read every key of a sequence through the table, and a selection is a gather already.
- Reading and writing rows in one step. Like the keys, a pool of rows is replaced by the result
  of a scatter into it, in place when nothing else holds the pool: a step writes its rows first
  and reads afterwards (`rows` gives the rows just written too). A pool is computed when
  something of the step reads it, or with the other pools at the end of a step; in the steps
  the batcher sends ahead of their tokens only the state is evaluated, so a model whose step
  writes rows that nothing of the step reads lets the writes queue up until the next step that
  is not sent ahead.
- What the paged cache, the snapshots and the disk tier carry. The pools of a `Rows` layer are
  block arrays like the keys and values: `read_block(s)`, `write_block(s)`, `grow`, `shrink`,
  `bytes_per_block`, `arrays` and `layer_arrays` include them, in the order of the layers. The
  batcher and the disk tier move blocks as lists of arrays and need no change: a block's file
  has the rows as further tensors, a file written by a model with another layout fails the
  shape check on install and is a miss (the model's fingerprint names the layout already).
  Snapshots are the per-sequence state of `State` layers and are untouched; rows are per
  position and are never in a snapshot.
- Left out, on purpose.
  - Any scoring rule, the grouping of positions, the choice of k: the model's.
  - A selection together with a sliding window, a soft cap, sinks or bidirectional spans:
    `attend_selected` is an error for a layer or options that have one. No public model
    combines them.
  - A kernel that reads selected rows straight from the pools for a whole prompt chunk (what
    mlx-lm's `indexed_attention` does on a contiguous cache). Without it a prompt chunk with a
    selection costs what dense attention costs; with it, less. It needs the paged kernel's
    table lookup inside a per-query loop and is its own piece of work, to be measured against
    the mask.
  - Reading blocks from the disk tier on demand in the middle of a sequence (keys of old
    blocks left on disk until a selection asks for them). The selection is known only inside
    the layer that reads it, with no step in between to wait on the disk.
  - Rows whose shape changes with the sequence, and rows that are not a function of the prefix.
  - A step in which some sequences select and others do not: `attend_selected` takes a row for
    every token. A sequence still short enough to read everything lists everything, and is
    then read under a mask without the paged kernel (slower than `attend`, see the table).
- Tests. `crates/mlx-rt/tests/selected.rs`, on the cache alone: steps that mix prompt chunks and
  decoding sequences, each token with a selection of its own (random positions in no order,
  padding in front or behind, rows of one entry), against attention written out in float32
  under the mask the selection stands for, gathered, masked and as `Auto` picks, plain and with
  keys and values packed in 8 bits; every position selected against `attend`; a chunk whose
  gathered rows take several calls; rows per position and per group written, read back inside
  and across blocks, read and written with their blocks, kept when the pools grow and shrink;
  what is refused. `crates/mlx-rt/tests/selected_batcher.rs`, in the batcher: a model whose
  next token is right only if every key, value and row of its sequence is where it belongs,
  with sequences joining and leaving, a prefix found again with its rows, blocks that leave
  memory for the disk tier and come back in the same batcher and in a later one, and blocks
  written by a model with other rows not installed.
- Done. As sketched. What was learned:
  - The batcher and the disk tier needed no change, and no file format changed: a block's file
    lists its arrays, and the rows are more of them.
  - Gather against mask, one layer of 16 query heads and 2 key heads of 256 in bfloat16, blocks
    of 32, every query listing 2051 positions (512 groups of four and its own group), the
    writing of the step's keys and values included; the range of three runs of
    `crates/mlx-rt/examples/selected_bench.rs`, each the median of 50 steps (10 for chunks), in
    ms, Apple M6, 32 GB:

    | Sequences x tokens | Context | `attend`, every position | Selected, gathered | Selected, masked |
    |---|---|---|---|---|
    | 1 x 1 | 1024 | 0.21–0.46 | 0.31–0.36 | 0.21–0.28 |
    | 1 x 1 | 4096 | 0.28–0.32 | 0.32–0.41 | 0.39–0.57 |
    | 1 x 1 | 16384 | 0.63–0.73 | 0.31–0.34 | 1.23–1.91 |
    | 1 x 1 | 65536 | 1.98–2.25 | 0.30–0.37 | 5.07–7.10 |
    | 8 x 1 | 1024 | 0.39–0.44 | 1.95–2.54 | 0.92–1.40 |
    | 8 x 1 | 4096 | 1.11–1.20 | 2.24–3.11 | 2.50–3.58 |
    | 8 x 1 | 16384 | 3.80–4.08 | 2.65–3.13 | 13.3–13.5 |
    | 8 x 1 | 65536 | 16.1–16.6 | 2.49–3.37 | 54.5–55.0 |
    | 1 x 32 | 4096 | 1.56–2.09 | 8.92–14.5 | 1.73–1.94 |
    | 1 x 32 | 16384 | 6.56–7.58 | 12.2–13.2 | 7.07–7.44 |
    | 1 x 32 | 65536 | 26.2–30.3 | 10.7–11.6 | 27.2–28.1 |
    | 1 x 256 | 4096 | 6.85–7.13 | 91.3–103 | 6.30–7.41 |
    | 1 x 256 | 16384 | 24.0–24.3 | 101–105 | 23.4–25.3 |
    | 1 x 256 | 65536 | 92.0–95.2 | 66.8–91.9 | 78.7–95.8 |
    | 1 x 1024 | 16384 | 76.9–89.8 | not run: 4.0 GiB of rows | 77.7–92.6 |
    | 1 x 1024 | 65536 | 297–355 | not run | 300–356 |

    Gathering costs about 0.3 ms per query whatever the context and however many queries there
    are (it is bound by copying the rows: 2051 rows of 2 KiB of keys and as many of values per
    query). The mask costs what `attend` costs for a chunk, and more than the paged kernel for
    a decoding sequence, since the blocks are gathered per sequence. So gathering is right for
    decoding from a context of about 3000 positions on (against the mask), and it beats
    reading every position with the paged kernel from 5000 to 11000 on (1 and 8 sequences); for
    a chunk of 32 tokens from about 25000 on, for a chunk of hundreds only from about 64000.
    `SelectedRead::Auto` compares `170 * width` with `context` times 100 for one token, 13 for
    a chunk under 64 tokens and 5.5 for a longer one, which are these costs in ns.
  - What a model with a selection gains today is therefore in decoding at long contexts. For
    prompt chunks the selection is honoured at the cost of dense attention; the kernel named
    under "left out" is what would change that.
  - A model that uses neither is served as before. The correctness gate of `tools/bench` gives
    the same answers as the build before this change. Workload 3 of `tools/bench` (Qwen3.5 9B
    in 4 bits, `examples/serve`), the build before and this one alternating, three rounds of
    three runs each, Apple M6, 32 GB; the range over the nine runs, for the time per output
    token and the peak over the three rounds:

    | Measure | Before | With this change |
    |---|---|---|
    | 4 clients, tok/s | 67.7–72.2 (median 69.7) | 68.0–70.3 (median 69.2) |
    | 4 clients, time per output token, p95, ms | 42.3–43.2 | 43.1–43.3 |
    | 8 clients, tok/s | 99.5–103.7 (median 101.2) | 98.8–102.8 (median 100.6) |
    | 8 clients, time per output token, p95, ms | 48.1–48.8 | 48.1–48.6 |
    | Peak footprint at 8 clients, GiB | 6.86–7.09 | 6.86–7.10 |

    The first round of the build before, which ran first of all, was the fastest of the six
    (72.1–72.2 and 102.7–103.7 tok/s against 68.5–69.2 and 98.8–100.2 for this build right
    after it); in the second and third rounds this build was ahead by 0.4 to 1.5 tok/s in the
    round's median. The difference is inside what the rounds differ by.

**9b. Keys and values in 8 and 4 bits.**

- Goals. The KV cache in fewer bytes. A model holds `2 * kv_heads * head_dim` elements per
  position and attention layer: 32 KiB a position in bfloat16 for the eight attention layers of
  Qwen3.5-9B, 3 GiB for 100,000 positions. Milestone 9 left quantized blocks out; the third
  memory pass of milestone 11 added 8 bits, and this adds 4, both behind one option that is off
  by default and on the cache's interface as it is: a model still calls `attend`, and the blocks
  are still named, shared between sequences, written to the disk tier and read back.
- How others do it (public code and papers):
  - mlx-lm, `QuantizedKVCache` (`mlx_lm/models/cache.py`, the same in 0.32.2 and on main at
    3c5fda5): `mx.quantize` of the keys and of the values as they are appended, along the
    head's features, one scale and one bias per position, head and group of 64 features, the
    same bits for both (8 by default; `KVCache.to_quantized` defaults to 4). Attention is two
    `mx.quantized_matmul` over the packed arrays (`quantized_scaled_dot_product_attention`),
    without sinks. `--kv-bits`, `--kv-group-size`, and `--quantized-kv-start` (5000): the cache
    stays plain until it holds that many positions. Its server serves one request at a time
    with it.
  - llama.cpp: `--cache-type-k` and `--cache-type-v` take a type each (`common/arg.cpp`:
    f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1): the keys may be kept wider than the
    values. Its `q4_0` and `q8_0` are blocks of 32 elements with one scale and no bias.
  - KIVI (Liu et al., arXiv:2402.02750): keys quantized per channel (across positions), values
    per token (across features), down to 2 bits, with the most recent positions kept in full
    precision until a group of them is complete.
  - KVQuant (Hooper et al., arXiv:2401.18079): per-channel quantization of the keys before the
    rotary embedding, levels that are not evenly spaced, fitted offline on calibration data,
    and outliers kept apart in full precision; under 4 bits.
- The design chosen.
  - **The scheme is mlx-lm's**: MLX's affine quantization (`Quantization::Affine { group_size,
    bits }`, bits 8 or 4, groups of 32, 64 or 128 features), so that the gate has a reference
    that packs the same way. An element is `scale * q + bias`, `q` of 8 or 4 bits packed four
    or eight to a uint32 word, the first in the lowest bits; every position, key head and
    group of features has a scale and a bias of its own, in the layer's element type. Per
    position, a head of 256 features in bfloat16 takes 512 bytes plain, 272 in 8 bits and 144
    in 4 with groups of 64 (0.53 and 0.28), 160 in 4 bits with groups of 32.
  - **What the rounding takes.** The 256 or 16 levels of a group are a scale apart, start at
    the end of the group's range that is further from zero, and include zero (MLX moves the
    scale for that). An element is read within half a scale of what was written, or, at the
    other end of the range, where the levels can stop short of it, within one scale: a 15th of
    the group's range in 4 bits.
  - **A position's packed form depends on that position alone**: not on its neighbours, not
    on the step that wrote it, not on how the prompt was cut into pieces. That is what lets
    the rest of the cache go unchanged: a block is complete when its positions are written,
    a shared prefix's blocks are the same whoever wrote them, and a sequence alone gets the
    tokens it gets in a batch. It is also why the keys are not quantized per channel, as KIVI
    and KVQuant do: a scale across positions is known only when a group of positions is
    complete, so the newest positions would have to be kept plain in a second pool and packed
    later, and a block would be written twice.
  - **Pools.** `PagedCache::with_quantization` makes each attention layer's key pool and value
    pool three arrays: the packed elements `[blocks, kv_heads, block_size, head_dim * bits /
    32]` uint32, the scales and the biases `[blocks, kv_heads, block_size, head_dim /
    group_size]`. `attend` packs what the step writes (`quantize`, then one scatter per array).
  - **The kernel.** The paged decode kernel has a second way of loading a key and a value,
    chosen when the pools are packed: a lane reads its words and its group's scale and bias
    and unpacks in float32 as it reads. The bits of the keys and of the values are two
    template arguments of that one source; a lane's features are whole words, or a part of
    one (a head of 128 features in 4 bits: a lane's four are half a word). Heads of 128, 256
    and 512 features. The kernel for plain pools is the same source with the plain loading
    and is not changed. Prompt chunks, `attend_selected` and heads the kernel does not take
    gather the blocks and unpack them with `dequantize` before MLX's attention.
  - **Keys in other bits than the values**, as llama.cpp allows:
    `PagedCache::with_quantizations(keys, values)`, `BatcherOptions::key_quantization`, both
    packed, with one group size.
  - **Prefix cache, disk tier, snapshots.** A block is a list of arrays to the batcher and to
    the disk tier; packed, a layer gives six. They are gathered, written and read as they are
    packed, and the file format does not change. The batcher makes the bits (of the values,
    and of the keys where they differ) and the group size part of the fingerprint, which is
    part of a block's name: blocks packed in another way are never found, in memory or in a
    directory another setting wrote. Snapshots are the state of `State` layers and are not
    packed.
  - `examples/serve`: `--kv-bits 8|4|off`, `--kv-group-size 32|64|128`, `--key-bits 8|4`.
- Promised: with the option off nothing changes. With it on, attention reads the keys and
  values as rounded above, and everything milestone 9 promises holds for that model: a
  sequence's tokens are those it would get alone, and joins, leaves, preemption, prefix hits
  and blocks that come back from the disk tier do not change them. Not promised: that the
  answers are those of the model with a plain cache, or close to them by any measure; in 4
  bits they are not (see Done). The option stays off by default. What packing costs in
  perplexity is measured (Done), not promised. `qwen35::score` and `--bin perplexity` of
  `examples/qwen35` score a text through the batched pass and the paged cache the batcher runs,
  plain or packed as the options pack it; on the small model of the tests their losses are
  mlx-lm's read the same way, within float tolerance plain and within 1e-3 of the largest loss
  packed.
- Left out.
  - Per-channel scales for the keys, uneven levels, calibration, outliers kept apart (KIVI,
    KVQuant): each needs positions kept plain until a group is complete, or data from outside
    the request.
  - A plain part of the cache: the newest positions (KIVI) or the first ones (mlx-lm's
    `--quantized-kv-start`).
  - Keys or values plain beside the other packed; other bits than 8 and 4; the float formats
    of `Quantization` (`Mxfp4`, `Nvfp4`), which have no bias.
  - Packing blocks only when they leave memory for the disk tier.
- Tests. `crates/mlx-rt/tests/paged.rs`: `attend` over steps that mix decoding sequences and
  prompt chunks with the pools in 4 bits, in 8, and the keys in one and the values in the
  other, against attention written out in float32 over the keys and values rounded the same
  way, within 2e-5 (heads of 128 and 256 through the kernel, of 64 gathered; a window, sinks,
  a soft cap); the kernel over packed pools against itself over the same pools unpacked by
  MLX, in bfloat16, within 2e-2 (a lane's features half a word, a word, two words); what is
  refused; the bound of the rounding above, on what the cache stored; packed blocks read and
  written whole and several at once, their bytes. `tests/selected.rs`: a selection over
  pools in 4 bits. `tests/batcher.rs`: blocks packed in 4 bits (and the keys in 8) leave
  memory for the disk tier and come back in the same batcher and in a later one, and a
  batcher that packs otherwise finds none of them. `examples/qwen35/tests/perplexity.rs`: the
  losses of `qwen35::score` on the small model, read through the cache in pieces, against
  mlx-lm's read the same way (`tools/loss_reference.py`): plain in float32 within 1e-4 of the
  largest loss and in bfloat16 within 5e-2, packed in 8 and 4 bits (groups of 32) within 1e-3
  and ten times closer to mlx-lm's packed losses than those are to its plain ones, so that a
  run that did not pack fails; settings read together give what each gives alone.
- Done. As sketched; the numbers are in [bench.md](bench.md#keys-and-values-in-4-bits), Apple
  M3 Ultra 256 GB, Qwen3.5 9B in 4-bit weights, bfloat16 against 8 and 4 bits in one session.
  - **Speed: the same.** One stream decodes at 114.3 to 116.9 tok/s in all three, each at both
    ends of the range in one round or the other; 8 clients at 175.6 to 177.2 tok/s, with a
    time per output token 0.1 to 0.2 ms (1 %) longer at the median with a packed cache, 8 bits
    and 4 alike. The kernel alone reads packed blocks of long sequences in 0.9 to 1.2 times
    the time of plain ones and of 512 positions in up to 1.4 times, 4 bits as 8.
  - **Memory: what the arithmetic says.** The keys and values of 10,240 positions take 0.313
    GiB plain, 0.166 in 8 bits and 0.088 in 4. In the benchmark's run at 8 clients that is
    0.15 and 0.22 GiB of a server that holds 6.5 to 6.7 GiB, the rest being weights, state
    and snapshots.
  - **The gate: 4 bits do not pass it.** Against mlx-lm in bfloat16 the 32 greedy tokens
    differ in all three prompts (from tokens 20, 10 and 11); against mlx-lm with the same 4
    bits, in two of three (from tokens 21 and 11). mlx-lm's own 4-bit answers differ from its
    bfloat16 ones in two of three. Keys in 8 bits with values in 4, and groups of 32, do not
    bring the answers back. Every difference is at a token where the reference's two best
    scores are within three steps of bfloat16; by milestone 4's rule of one step, 4 bits fail
    by one prompt against either reference. In 8 bits the one difference is the bfloat16 tie
    of the gate, as without packing.
  - **Perplexity: MLX RT's packed cache loses what mlx-lm's loses.** WikiText-2's test text,
    its first 131,072 tokens in windows of 2,048, 8,192 and 32,768 tokens, each read from an
    empty cache in pieces of 512 through the engine's own cache with every position scored, so
    that every read of attention is of the keys and values as the cache stores them, in both
    engines ([bench.md](bench.md#keys-and-values-in-4-and-8-bits-quality)). Perplexity; its
    change against the plain cache of the same engine, in perplexity and in the mean loss in
    nats a token (standard error over windows); and MLX RT's change of the mean loss less
    mlx-lm's, token by token (standard error over tokens):

    | Window | Tokens scored | Setting | MLX RT | change | mlx-lm | change | MLX RT's change less mlx-lm's, nats a token |
    |---:|---:|---|---:|---:|---:|---:|---:|
    | 2,048 | 131,008 | bfloat16 | 8.7908 | – | 8.7908 | – | – |
    | | | 8 bits | 8.8011 | +0.12 %; +0.0012 ± 0.0004 | 8.8009 | +0.12 %; +0.0012 ± 0.0004 | +0.000019 ± 0.000014 |
    | | | 4 bits | 8.8433 | +0.60 %; +0.0060 ± 0.0012 | 8.8433 | +0.60 %; +0.0060 ± 0.0012 | +0.000009 ± 0.000014 |
    | | | keys 8, values 4 | 8.8232 | +0.37 %; +0.0037 ± 0.0009 | – | – | – |
    | | | 4 bits, groups of 32 | 8.8254 | +0.39 %; +0.0039 ± 0.0011 | – | – | – |
    | | | 4 bits, groups of 128 | 8.8095 | +0.21 %; +0.0021 ± 0.0017 | – | – | – |
    | 8,192 | 131,056 | bfloat16 | 8.3636 | – | 8.3636 | – | – |
    | | | 8 bits | 8.3692 | +0.07 %; +0.0007 ± 0.0004 | 8.3692 | +0.07 %; +0.0007 ± 0.0004 | +0.000001 ± 0.000010 |
    | | | 4 bits | 8.3945 | +0.37 %; +0.0037 ± 0.0024 | 8.3945 | +0.37 %; +0.0037 ± 0.0024 | +0.000007 ± 0.000013 |
    | | | keys 8, values 4 | 8.3776 | +0.17 %; +0.0017 ± 0.0016 | – | – | – |
    | 32,768 | 131,068 | bfloat16 | 7.9027 | – | 7.9027 | – | – |
    | | | 8 bits | 7.9064 | +0.05 %; +0.0005 ± 0.0011 | 7.9064 | +0.05 %; +0.0005 ± 0.0011 | +0.000002 ± 0.000003 |
    | | | 4 bits | 7.8698 | -0.42 %; -0.0042 ± 0.0046 | 7.8698 | -0.42 %; -0.0042 ± 0.0046 | +0.000001 ± 0.000003 |
    | | | keys 8, values 4 | 7.8964 | -0.08 %; -0.0008 ± 0.0013 | – | – | – |

    With the plain cache the engines give every token the same loss within 1e-6 nats. In 4
    bits MLX RT's mean loss rises by 0.000009, 0.000007 and 0.000001 nats a token more than
    mlx-lm's, each within one standard error: the same, the difference under 0.2 % of the rise
    that 4 bits cause. 4 bits change the most likely next token at 4.0 to 4.3 % of the
    positions (a mean KL divergence of 0.020 to 0.029 nats from the plain cache's
    distribution), 8 bits at 1.4 % (0.0026 to 0.0043), keys in 8 bits with values in 4 at 2.8
    to 3.1 % (0.010 to 0.014). Perplexity rises by 0.60 % in 4 bits at windows of 2,048 (five
    standard errors) and 0.37 % at 8,192 (1.5); at 32,768 it falls within one standard error,
    four windows being too few to resolve a change of this size (keys in 8 bits and values in 4
    likewise). Groups of 32 and 128 put the divergence at 0.016 and 0.024 nats against 0.020
    for 64.
  - serve and mlx-lm's generation differ in when they pack: mlx-lm starts from a plain cache
    and packs it after the first forward pass that leaves `--quantized-kv-start` positions in
    it, so that with `--quantized-kv-start 0` the first piece of a prompt read from an empty
    cache (up to 2,048 tokens; all but the last token of the gate's prompts) reads its own keys
    and values plain, and every pass after it, the one that gives the answer's first token
    included, reads them packed, its own piece's too (`QuantizedKVCache.update_and_fetch`
    packs a piece before it returns the cache); serve packs before the step reads, so that
    every token reads rounded keys and values and a sequence's tokens do not depend on how its
    prompt was cut. Reading a piece's own keys plain would take rounding out of the reading of
    a prompt, at the price of that promise; it is not tried. (This said at first that every
    piece of a prompt, and the answer's first token, read plain in mlx-lm: only the first
    piece does. Read through a packed cache in the same pieces, the two engines' losses are
    the same; the perplexity above.)
  - What this leaves: 4 bits are for a caller who has measured its own task with them. The
    schemes that keep answers at 4 bits and under in the papers (scales per channel for the
    keys, outliers kept apart, a plain part) are the ones left out above.

**9c. Speculative decoding.**

- Goals. More than one token of a sequence from one forward pass of the model, where the next
  tokens can be guessed: a decoding step is bound by reading the weights once, and reading them
  for five tokens of one sequence costs little more than for one. Milestone 9 left this out as a
  later milestone over the same interface: the batcher asks something for the next tokens of a
  decoding sequence, reads them in one step with the sequence's last token, and keeps those the
  model would have picked itself. What proposes is not the batcher's: tokens looked up in the
  sequence, a smaller model, a prediction head. Off by default, and with it on a request's
  tokens are those it gets without it.
- How others do it (public code, read at the commits named; papers):

  | | What proposes | How a proposal is checked | The cache after a rejection | With batching |
  |---|---|---|---|---|
  | mlx-lm (`generate.py`, `speculative_generate_step`; the same at 0.32.2 and on main at 3c5fda5) | A draft model, one forward pass per token, with the request's sampler; `--draft-model`, `--num-draft-tokens` (3 on the command line, 2 in the function) | One pass of the model over the last token and the draft tokens, each place sampled, then token equality (`if tn != dtn: break`): the argmax when greedy, the sampled token otherwise; no acceptance by probabilities | `trim_prompt_cache` of both caches by the tokens not accepted. A cache that cannot be trimmed is refused: Qwen3.5's layers with a recurrent state (`ArraysCache`) make the model one mlx-lm does not decode speculatively | None: the server serves a request with a draft model alone (`is_batchable = draft_model is None`) |
  | mlx-vlm (main at 4a59281, `speculative/`) | A draft model, or a head that reads the model's hidden states (`--draft-kind mtp`, `eagle3`, `dflash`); for Qwen3.5 the checkpoint's multi-token prediction head, `block_size - 1` tokens (2) | Up to the first token that is not the model's choice at its place, greedy or sampled alike | A transaction on the cache: KV trimmed; for the recurrent layers the state after every token of the checking pass is recorded and the one at the accepted length kept | Yes, the rows cut to the earliest rejection among them: its batch cache is one rectangle |
  | llama.cpp (master at 756aea7, `common/speculative.cpp`, the server) | A draft model (`--spec-draft-model`, `--spec-draft-n-max` 3, stopped where its own probability falls under `--spec-draft-p-min`); heads on the model's hidden states (MTP, EAGLE3, others); several n-gram look-ups in the sequence or in a pool shared by the slots (`--spec-type ngram-*`); they can be chained | Equality with the token the model samples; with a temperature and a draft that gives probabilities, the rejection rule of the papers (accept with min(1, p/q), else draw from the normalized max(0, p - q)) | The positions after the accepted ones removed from the sequence (`seq_rm`); a model whose memory cannot do that (recurrent) is checkpointed before the check and, on a partial acceptance, restored and the accepted tokens read again | The draft runs for all slots in one batch of its own context; the tokens to check join the model's shared batch, `1 + n` per slot |
  | vLLM (main at 4145bc3, `vllm/v1/worker/gpu/spec_decode`, the scheduler) | N-gram look-up in the prompt and output on the GPU (the longest match of `prompt_lookup_min` to `_max` tokens, the latest of them), a draft model, heads on the model's hidden states (EAGLE, MTP, others); `num_speculative_tokens` | Greedy: the model's argmax. Sampled: the rejection rule, a proposal without probabilities counting as certain (accepted with the model's probability of it) | Nothing is undone: the request's count of computed tokens is lowered by the rejected ones, and their slots in its blocks are written over by the next step | Every decoding request is scheduled with `1 + K` tokens against the step's token budget |

  The rejection rule is Leviathan et al. (arXiv:2211.17192) and Chen et al. (arXiv:2302.01318):
  with the model's distribution p and the draft's q, a token drawn from q is kept with
  probability min(1, p/q) and otherwise replaced by a draw from the normalized max(0, p - q),
  which leaves the output distributed as p. Prompt lookup is Saxena's `prompt-lookup-decoding`
  (the continuation of the first earlier match of the last 3 tokens, then 2, then 1; 10 tokens).

  What carries over. vLLM's handling of the cache is the paged cache's own: positions beyond a
  sequence's length are not part of it. mlx-vlm's recorded states are what a hybrid model needs,
  and the batcher has them already: a model can keep its state at places inside a span
  (`Span::keep`, made for snapshots). What does not: the rejection rule needs the draft's
  probabilities and gives the model's distribution, not the request's tokens; here a draw is a
  function of the seed and the token's index (9), so the token drawn at a place is known
  whatever was read before it, and a proposal can be compared with it exactly.
- The design chosen.
  - **A proposer is asked, the batcher checks.** `BatcherOptions::speculation` holds a
    `Proposer`: at every step it is given the decoding sequences whose requests allow it
    (`Request::speculate`, the most tokens per step; 0 by default) with their tokens so far, and
    answers with the tokens it expects next, any number up to what was asked, none where it has
    nothing. It runs on the batcher's worker inside the step. Nothing it answers can change a
    token: it decides how many forward passes a request takes.
  - **The check is one span.** A sequence with `k` proposed tokens reads `1 + k` tokens in the
    step, its last token and the proposed ones, as one span that samples at every token
    (`Span::every`, `Batch::sample_every`): `Batch::sample_rows` lists every row of it, so a
    model that makes its logits from the hidden states at those rows needs no change. The
    token picked at row `j` is compared with the proposed token `j + 1`; the sequence gets the
    picked tokens up to and including the first that differs: `1 + accepted` tokens, the model's
    own choice at every place.
  - **Attention reads such a span through the paged kernel**, a row per token: the block table
    of the sequence for each, and a length that ends at the token itself. The step writes all
    its keys before it reads, so a row sees the proposed tokens before it and not those after.
    It is the kernel a decoding sequence is read by without proposals, not the gathered blocks
    of a prompt chunk: no copy of the sequence's keys, and the same arithmetic as the plain step.
  - **Sampled output is checked the same way, not by the rejection rule.** Row `j` is picked
    with the request's own sampler at the index the token will have (and, for the penalties,
    with the proposed tokens before it counted as seen). A draw depends on the seed and that
    index alone, so it is the token the request gets without speculation, and it is accepted
    as a proposal exactly when the two are equal. Sampled output is therefore the same tokens,
    not only the same distribution; the price is that a proposer's guess is accepted less often
    than under the rejection rule, which accepts a likely token even where the draw would have
    been another.
  - **The paged cache drops nothing: rejected positions were never in the sequence.** The
    proposed tokens' keys and values are written at the positions after the sequence's length,
    in blocks of its own: blocks beyond its last full one are held by it alone (9), taken from
    the free and cached ones or from pools made larger, never by preempting a sequence. After
    the step its length grows by the tokens it got; what lies beyond is written over by the
    next step, which writes before it reads. Packed in 8 or 4 bits it is the same: a position's
    packed form is its own (9b). A block is named, and so shared, kept for later requests,
    counted for the prefix cache or written to the disk tier, only when the sequence's length
    passes its end: a name is a hash of accepted tokens, and a named block holds accepted
    positions only. Rows kept beside the keys (9a) follow the keys: a row of a group that ends
    beyond the length is not the sequence's yet.
  - **State is set to the last accepted token in the step itself.** Layers with a state per
    sequence read the whole span, so after it their state is that after the last proposed
    token. A model that settles its state (`BatchModel::settles_state`, Qwen3.5) is given,
    after its forward pass and before anything of the step is evaluated, how many tokens of
    each span stay (`BatchModel::settle_state`): an int32 array that the batcher computes from
    the group's picked tokens and the proposals (misses counted with a cumulative sum, no
    reading of the tokens), so that the number is known only on the GPU, in the step's one
    evaluation. Qwen3.5's gated delta layers keep what they need for it
    (`CacheView::put_aside`: queries, keys, values, decay and step size of the spans with
    proposed tokens, the memory they started from, the convolution's input; and the state of
    the step's other spans) and run the recurrence of those spans once more from the start
    with every position after the last that stays left out: a decay of one and a step size of
    zero leave the memory as it was, bit for bit, so that one kernel launch gives the state at
    a different place in each span; the convolution's state is three rows of its input, taken
    where the stay ends. The layer's state is then the other spans' and the settled one,
    joined in one copy; the state the forward pass sets is replaced before anything is
    evaluated, and is never computed. The first version (ab3ded7) asked for the state after
    every token of the span (`Span::keep`), ran the recurrence in one part per token for it,
    and wrote back the one after the last accepted token in a second evaluation after the
    tokens were read; a model that only keeps its state inside a span
    (`BatchModel::keeps_state_inside`) is still served that way, and one that does neither is
    not speculated. With settling, a span ends at the end of a block at the latest: the
    state at a block end is a snapshot, and the span's own end gives it when every proposed
    token stays (and the next step's, when not).
  - **What a step with proposed tokens holds.** Until the settling, at the step's end, it
    holds what a plain step of its sequences holds and the memory the spans with proposed
    tokens started from: in a buffer of their own (a gather of their rows) when other spans are
    in the step, as a view of the step's memory would hold the memory of every sequence to the
    end, and as that view when every span has proposed tokens. (In MLX a slice shares its
    input's buffer, `mlx/backend/common/slicing.cpp`, where a gather writes one of its own,
    `mlx/backend/metal/indexing.cpp`; MLX at cfc675e, as vendored.) Before (to 6bc95f8) the
    settling read such a view, and the state of all the spans was joined before the settling
    and spliced again by it: beside sequences decoding one token, a step held the gated delta
    state of every sequence twice more to its end, 0.8 GiB at 8 sequences of Qwen3.5-9B (50
    MiB a sequence; 1.2 GiB beyond what was held before and after the step, against 0.2 for a
    plain step). MLX's cache keeps room for what those steps take between the plain decoding
    steps (`BatcherOptions::fit_mlx_cache`), so that each reuses the buffers of the last: with
    the copies gone that room is about half what it was. Steps with proposed tokens are measured
    apart (`BatchStats::checked_step_bytes`), and steps that read prompts, which give the cache
    back at their end, are sized without them. Sizing the plain steps' cache without them too
    (tried at 235822c) took that room off, but every step with proposed tokens after a plain
    one made its buffers again, and the adaptive rule, timing those steps longer, backed off
    more often: on Qwen3.5-9B the text to repeat came at 295 to 313 tok/s against 390 to 413 on
    main (bench.md). What is left beyond a plain step is the memory the spans with proposed
    tokens started from, the settled state beside it, and the gather of every row's state
    when the order of the rows changes (the batcher puts sequences with proposed tokens after
    those of one token). Not done: settling in a second evaluation after the tokens are read,
    which would hold none of it but make every such step wait for its tokens before the
    settling is sent; settling layer by layer, which MLX's order of evaluation does not
    give.
  - **One pass of the projections, spans padded to one shape.** In a step with proposed
    tokens Qwen3.5's gated delta layers run their four input projections and their output
    projection once over all the step's tokens, as the attention and the MLPs do, where the
    spans of different lengths were grouped and projected group by group; and the spans with
    proposed tokens run their convolution and recurrence as one batch, each padded at its end
    to the longest (what comes after a span's end changes nothing before it, and the state
    after the padding is not kept).
  - **In a step with the others.** The spans with proposed tokens stand with the decoding
    sequences, before the prompt chunks; they come out of the step's token budget, so a step
    with proposals reads that many fewer prompt tokens and aims at the same length. A step of
    decoding sequences and proposals alone has no yield points, like a decoding step
    (`Batch::has_prompt` does not count such a span). The proposed tokens of a step are bounded
    over all sequences (`Speculation::step_tokens`, 32) and per sequence
    (`Speculation::max_tokens`, 16, and the request's own number), given to the most urgent
    requests first and to those of one priority in turn. While some request is reading its
    prompt they are bounded by the step as well: no more than half of the tokens the step has
    for prompts once every decoding sequence has its one. Without that, in a batcher whose
    step is smaller than what is proposed, a prompt was not read at all until the proposals
    of the others ended.
  - **With adapters (9d), every proposed token is read with the request's adapter.** A span's
    adapter (`Span::adapter`) is that of every one of its tokens (`Batch::token_adapters`),
    the proposed ones included, so the layers that see the flat tokens (attention, the MLPs,
    and in a step with proposed tokens the gated delta layers' projections, which then run
    over all the step's tokens) give each row of a checked span the request's adapter. The
    blocks that accepted tokens fill are named as every block of the request is, with the
    adapter's key. Speculation is not turned off for requests with an adapter: nothing in the
    check depends on which weights produced the scores.
  - **Asked only where it pays** (`Speculation::adaptive`, on by default; `false` asks every
    step for as many as the bounds allow, the first version's rule). A step with proposed
    tokens costs more than a plain one twice over: its rows go through every product (on the
    Apple M3 Ultra a decoding step of Qwen3.5 9B in 4-bit weights takes 9.2 ms for one row,
    15.7 for four, 28 for sixteen, waited for), and it cannot be sent ahead, so the 2 ms in
    which the next step is built are no longer hidden behind the one before (a plain step of
    one sequence sent ahead: 7.4 ms). So the batcher decides each step whom to ask and for
    how many:
    - Per request (`Record`): the share of checked positions accepted and of asks answered,
      both weighted 0.7 per step to the past, from a prior of 80 % and one answer so that a
      request's proposals are tried before anything is known of them; and the most tokens it
      is asked for, 3 at first, two more after a step that accepted all, one fewer after one
      that did not (the heuristic schedule of Hugging Face transformers' assisted generation,
      `candidate_generator.py`, `update_candidate_strategy`, read at 9b33931).
    - Per step size (`Curve`): the measured time between the ends of consecutive steps of
      decoding sequences only, by rows, less the time spent in the proposer; one curve for steps
      sent ahead and built while the step before ran, one for steps sent ahead but built while
      no step ran (after a step waited for, or after the proposer gave nothing), one for steps
      waited for. A step built while the one before ran is not timed when nothing is built while
      it runs (the step after it asks for proposals): the time since the step before ended is
      then only what was left of it, its building having been counted with that one; such tails
      (3.7 ms where a step takes 8.4) made plain steps look cheaper than they are. The
      proposer's time is kept apart, per token of the longest proposal it gave and by the
      number of sequences asked. Without that split, a draft model (the proposer this was
      measured with, left out of this change: [#77](https://github.com/Keith-CY/mlx-rt/pull/77)) reading the prompts of four
      requests (85 ms a step) was counted as the plain step's time, which then looked so slow
      that proposals of eight sequences always looked worth it. Its first time at a number of
      sequences is not used either: the draft model's first call compiles its kernels (8.2 ms
      a token, where later calls for four sequences took 6.3), and kept as the proposer's time
      it was never measured again, nothing being asked for at that price. A time is a running mean in which
      a new one weighs a quarter and counts as one and a half times the mean at most: with a
      draft model at 4 clients four plain steps of thirty took 51 to 95 ms where the others
      took 14, the plain step read 36 ms, and proposals for all four looked worth it at every
      step. A step of proposals is weighed against a plain step of as many sequences
      measured in the last 256 steps; without one, the step is plain, and measured. Rows not
      measured are on the line between the nearest measured ones; beyond the last, on the
      steeper of the lines from the one before and from a plain step, or, with nothing measured
      beyond a plain step, as cheap as one, so that they are tried and then known. The first
      time measured at a number of rows is not used (the first step of a shape compiles its
      kernels), nor one older than 256 steps, 4096 for a step waited for (a moment when the
      machine was busy with something else would otherwise keep proposals off for good;
      measuring a step waited for again means asking for proposals that may not pay, so it is
      kept longer).
    - What a step that asks costs: with the chance that some proposer gives something, a step
      waited for of the rows expected then, plus the proposer's time; with the chance that
      none does, a plain step; and either way the restart, what a plain step built while
      nothing ran costs more than one sent ahead: the step after one that checked proposals is
      built so, and so is a step whose proposers gave nothing. Without the restart, and with a
      proposer that seldom answers priced by the share of steps it answers, asking looked
      nearly free, and a request whose prompt lookup found nothing was asked at every step.
    - A proposer that gives nothing because it is still reading a request's tokens
      (`Proposer::reading`: a draft model behind on a prompt) does not count as one that did
      not answer. Before, with the draft model of [#77](https://github.com/Keith-CY/mlx-rt/pull/77), the four or so steps in which
      it read a 1,000-token prompt took the request's share of answers from 1 to 0.1, and on a
      text it would have copied its proposals then looked worth little.
    - The choice (`choose`): every slot `j` of every request with the chance that it is
      filled and it and the `j - 1` before it accepted, `answers × rate^j`; slots ranked by it
      and taken while the expected tokens per millisecond of the step grow, if they come to
      1.05 times the plain step's at least (the estimates are of a few steps each); and no
      request's expected tokens per millisecond below 95 % of what the plain step gives it, so
      a request's proposals are not expected to slow the others' tokens by more than that.
      This is vLLM's adaptive verification (`vllm/v1/worker/gpu/spec_decode/
      adaptive_verification.py`, read at 302223b): survival probabilities ranked over all
      requests, the draft budget the argmax of expected accepted tokens over profiled step
      cost. vLLM's probabilities come from the draft's confidence (a fitted estimator,
      `acceptance_estimator.py`); here they come from what was accepted, which works for a
      proposer without probabilities, as prompt lookup is.
    - Back-off: a request that is passed over for 16 steps is asked again with its record as at
      the start (if that pays, as for a new request); while those probes fail, the wait doubles,
      to 256 steps at most, and one accepted token starts it over. Probes of one token, tried
      first, were never asked for where a step that asks costs a restart (one token is not worth
      it), so a request that had backed off once was never asked again. llama.cpp's n-gram pool
      does the like (`common/speculative.cpp` at f7c9e79: five checks in a row with under a
      quarter accepted reset it).
    - Nothing is proposed while a prompt is read: a step with prompt tokens is the step the
      prompt's own requests wait for, and a step of proposals would take its room.
    - When nobody is asked, the step is sent ahead as without speculation: only a step that
      will check proposals waits for the tokens of the one before.
  - **What one request's speculation may cost the others**, each bounded:
    - Rows: at most `step_tokens` more tokens in a step, each a row of every matrix product
      and of the attention kernel. Measured below.
    - Prompt tokens: a step with proposed tokens reads that many fewer tokens of prompts, at
      most half of what it would have read.
    - Steps are not sent ahead when proposals are asked for: without speculation the
      batcher builds a decoding step on the tokens of the one before while it runs (9); a
      proposer needs those tokens. With `adaptive` only the steps that ask wait; without it,
      while any running request allows proposals every step waits for the last one's tokens.
    - The proposer's own time, inside the step. Looking up tokens is microseconds.
    - Memory: for a model with state, what the settling reads (the span's queries, keys and
      values, the memory it started from) until the step is evaluated, or for a model that
      keeps its state inside a span the states after each proposed token until the step's
      tokens are read, `k` states per sequence (for Qwen3.5-9B 50 MiB each); blocks
      for the proposed positions, at most `ceil(k / block_size)` per sequence beyond what it
      would hold.
    - Nobody is preempted for proposed tokens. They can take a cached block of an earlier
      request sooner than the sequence would have, or one it would not have needed had it
      ended first: at most `ceil(k / block_size)` blocks per sequence.
  - **The proposer in the library.** `PromptLookup`: the longest run of the sequence's last
    tokens (`max_ngram` down to `min_ngram`, both 3 by default) that occurs earlier in it,
    prompt and output alike, at its latest occurrence; what followed it is proposed (vLLM's
    choice of match; the first match and a run of one token, as in the original, propose more
    and are right less often). The least run was 2 until 25e6cf9: on a text that counts, two
    tokens have nearly always occurred before, and the 21 to 23 checks that the adaptive rule
    still made there, 5 to 8 of 61 to 66 proposed tokens accepted, cost 1 to 2 % of the
    decode rate; with 3, 4 checks and no difference measured.
    `CopyLookup`, the default of `examples/serve`: the same latest occurrence of a long run
    (12 tokens), which free text seldom repeats, so that it can stand beside a model's own
    proposals (`ModelProposer::with`) without taking their steps; 8 tokens, twice as many
    after a copy that held whole, up to 16, and a pause of eight asks after four copies in a
    row of which nothing held (per sequence, dropped when it ends). The model's own proposals
    keep their own limit (`Proposer::model_tokens`, `ModelProposer::with_tokens`): beside
    `PromptLookup` they took its `num_draft_tokens` and lost on free text
    ([bench.md](bench.md#copies-of-a-requests-own-tokens---copy)).
- API.

  ```rust
  pub trait Proposer: Send + 'static {
      /// for each ask, up to `ask.most` tokens expected to follow `ask.tokens`
      fn propose(&mut self, cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>>;
      fn ended(&mut self, cx: &mut Cx<'_>, requests: &[u64]) {}   // their sequences left
  }
  pub struct Ask<'a> { pub request: u64, pub tokens: &'a [u32], pub prompt: usize, pub most: usize }
  pub struct Speculation {
      pub proposer: Box<dyn Proposer>, pub max_tokens: usize, pub step_tokens: usize,
      pub adaptive: bool,                     // ask only where it pays; true in Speculation::new
  }
  pub trait BatchModel {
      ..
      fn settles_state(&self) -> bool { false }
      // after forward, on the same view: state of each span after its first stay[i] tokens
      fn settle_state(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>, stay: &Array) -> Result<()>;
  }
  impl CacheView<'_> {
      pub fn put_aside(&mut self, layer: usize, arrays: Vec<Array>);   // kept for the step
      pub fn aside(&self, layer: usize) -> Option<&[Array]>;
  }
  pub struct PromptLookup { pub max_ngram: usize, pub min_ngram: usize }
  pub struct BatcherOptions { .., pub speculation: Option<Speculation> }
  pub struct Request { .., pub speculate: u32 }
  pub struct Span { .., pub every: bool }     // a row of the logits per token
  impl Batch { pub fn sample_every(&mut self, span: usize) -> Result<()>; }
  pub struct BatchStats { .., pub verified: u64, pub proposed: u64, pub accepted: u64 }
  ```

  `examples/serve`: `--prompt-lookup on` with `--prompt-lookup-max` and `--prompt-lookup-min`
  (vLLM's names), `--num-draft-tokens` (mlx-lm's name: the most tokens proposed for a request at
  a step, 10 by default), `--draft-step-tokens` (the most over all requests in a step, 32),
  `--speculation adaptive|always` (adaptive by default); a request's `num_draft_tokens` lowers
  its own number, to 0 for none; `/v1/stats` has `verified`, `proposed_tokens` and
  `accepted_tokens`.
- Promised: with the option off nothing changes. With it on, a proposed token is handed out
  only if it is the token picked at its place by the request's own sampler: a request's tokens
  are those it gets without proposals, greedy or drawn with the same seed, wherever the model's
  scores are the same, and on the models of the tests, whose arithmetic is exact, every token
  is. Joins, leaves, preemption, prefix hits, packed blocks and blocks that come back from the
  disk tier do not change that, nor requests with adapters beside requests without. No block
  that is named, shared, cached or written to a file
  holds a position of a token that was not accepted, and no snapshot is of a state that read
  one. A request's proposed tokens preempt nobody, are at most `step_tokens` rows of a step,
  and take at most half of what a step has for prompts; with `adaptive`, none while a prompt
  is read, and a step that asks for none is sent ahead as without speculation.
  Not promised: the same text from a real model. The scores of a step with proposed tokens are
  rounded otherwise than those of a step without: it has more rows (milestone 9's own
  reservation for a step with more sequences), and a layer with a state per sequence reads the
  span as a piece of several tokens, as it reads a prompt, where a plain step reads one. Where
  the model's two best tokens are that close, the other one can be picked, and the text goes
  on from it: in bfloat16 the scores come in steps (0.125 at their usual size), and free text
  meets such a place within a few hundred tokens (see Done). Nor is it promised that
  speculation is faster, for the request or for the others: `adaptive` asks for proposals
  where the measured costs and the record of what was accepted expect them to pay and no
  request's expected rate to fall below 95 % of the plain step's, and expectations can be
  wrong for a step (a probe, a request whose text changes from copying to writing, a cost
  measured when the machine was busier); see Done for what was measured. Nor that a proposer
  is asked at every step; nor a share of the step's proposed tokens beyond taking turns.
- Left out.
  - A draft model as the proposer (`Draft<M>`: a second `BatchModel` on the batcher's worker
    with a paged cache of its own; the server's `--draft-model`). It was written and measured
    with this design (Done) and is left out of this change, in [#77](https://github.com/Keith-CY/mlx-rt/pull/77): under the adaptive
    rule it gained nothing measured, and switched on it lengthened the other clients' time per
    token at the 95th percentile. So is `examples/qwen35`'s reading of checkpoints whose output
    layer is their embedding table (`tie_word_embeddings`, the smaller Qwen3.5 checkpoints),
    which only the draft model used.
  - A prediction head. The layout is public: `mlx-community/Qwen3.5-9B-MTP-4bit` (222dfd2)
    is the head of the 9B checkpoint alone, 31 arrays: a linear layer over the concatenated
    token embedding and hidden state, each normed, one full-attention decoder layer, a final
    norm, the model's own embedding table and output layer; mlx-vlm runs it and proposes 2
    tokens with it. mlx-lm drops the `mtp.*` arrays and has no reference for it. A head reads
    the model's hidden state at the last accepted token, which `BatchModel::forward` does not
    hand out (it returns logits), and keeps a KV cache of its own that follows the accepted
    tokens. So it needs one more thing of the interface (the hidden states at the sampled rows,
    given to the proposer) and a reference to check the head against (mlx-vlm's, which the
    Gemma 4 example already uses for its vision tower). Not done in this milestone.
  - The rejection rule for sampled output (accepting by probabilities): it would accept more
    of a draft model's tokens at a temperature, and give tokens that depend on the proposer.
  - A draft model on another worker. The trait allows it (a proposer may ask whoever it
    likes), but a step would wait for the other worker; a proposer that answers from what
    another worker finished earlier, late by a step, is the form that would not block.
  - Proposers chained (look up first, draft where nothing is found), a draft that stops where
    its own probability is low (llama.cpp's `p-min`), probabilities of acceptance from the
    draft's own confidence (vLLM's estimator) in place of the record of what was accepted.
  - A step with proposals sent ahead: the proposer would have to answer for a token not yet
    known (a draft model could, from its own guess of it; prompt lookup cannot).
  - Speculation for a request a `LogitsHook` wants, unless the hook says that what it does to a
    row depends only on the tokens the row comes after (`LogitsHook::checks_proposed`): a hook
    that does not is given every token of its requests once, in order. A hook that does is
    given the rows of proposed tokens with those tokens, refuses the proposed tokens its
    request cannot have (`admits`), changes the model's own proposal's scores before it is
    picked, and may propose tokens itself (`expects`: where a grammar leaves one token, or
    knows what stands between two values); `tests/speculative.rs` and `tests/model_proposals.rs`
    hold the tokens to those picked under the hook with nothing proposed. The requests beside
    one the hook wants are proposed tokens as without it; no step is sent ahead of its tokens
    while one runs.
- Tests. `tests/speculative.rs`, on small models with exact arithmetic (attention through the
  paged kernel and through gathered blocks; a state per sequence, kept inside a span or not):
  the tokens with proposals are those without, for proposers that are always right, always
  wrong and wrong at random places, alone and beside other requests, across block ends, with
  packed blocks, with a prefix resumed in memory and from the disk tier, with requests
  cancelled in the middle, greedy and drawn; the bound per step, nobody preempted, half a step
  left to prompts. A model with a state that it settles runs every one of those tests too. Adaptive speculation: proposals always accepted go on and grow,
  proposals never accepted stop but for probes; the choice, the back-off and the curves alone
  in `serve/adapt.rs`. `crates/mlx-rt-models/tests/qwen35/batch.rs`: on the repository's small Qwen3.5 in
  float32, proposals of a known answer with one token wrong at a moving place give the tokens
  of the model alone, and a later prompt resumes at the snapshot of a block end reached by
  them. With adapters: `tests/lora_batcher.rs`, requests with three adapters and with none in
  one batcher, proposals always right, always wrong and cut and wrong at moving places, get the
  tokens of the same requests without proposals, and the blocks that accepted proposals filled
  are found again by the same adapter and by no other; `crates/mlx-rt-models/tests/qwen35/adapters.rs`,
  the small Qwen3.5 in float32 with its LoRA and DoRA adapters and none, on the same prompts
  in one batcher, the same with the three proposers. `examples/serve/tests/serve.rs`: the
  server with prompt lookup answers as without it, on its small checkpoint, adaptive and
  always.
- Done. As sketched; the numbers are in
  [bench.md](bench.md#speculative-decoding-prompt-lookup-and-a-draft-model). The draft model's
  numbers below were measured with the draft-model proposer, which is left out of this change
  ([#77](https://github.com/Keith-CY/mlx-rt/pull/77)); they are kept as measured. The first version
  (ab3ded7), which asked for proposals at every step: Apple M3 Ultra 256 GB, Qwen3.5 9B in
  4-bit weights, one stream and 4 and 8 clients, without proposals, with prompt lookup (10
  tokens) and with Qwen3.5 0.8B as the draft model (3 tokens), two rounds that agree to 1 %.
  - **Where the output repeats the input, prompt lookup is 3.3 times as fast.** A text of 384
    tokens to repeat: 389 and 392 tok/s against 118.5 and 117.0; every one of the 1154
    proposed tokens accepted, 11 tokens from each of 119 steps.
  - **Everywhere else it is slower, by half on the benchmark's own text.** The counting
    answers of workload 1: 56.4 tok/s against 117.4. Their last two tokens have nearly always
    occurred before, and what followed them then is not what follows now: 746 steps read
    proposed tokens, 7 each on average, and 105 of the 5250 were accepted. A story: 96.6 and 97.1 tok/s
    against 119.4 and 118.3, with 72 steps of 1276 reading proposed tokens and 4 accepted.
    Two costs show: a step that reads 7 to 10 proposed tokens takes 23 to 27 ms where a
    plain one takes 8.4 (16 to 18 ms with 3), and a step of a request that allows proposals
    is not sent ahead, 9.6 ms without any proposed token.
  - **The draft model: 1.1 and 1.2 times where it is nearly always right, 0.6 where it is
    not.** Counting, 89 % of its tokens accepted: 131.4 and 129.8 tok/s against 117.4 and
    117.5. The text to repeat, all accepted: 144.0 and 144.5 against 118.5 and 117.0. A story,
    35 % accepted: 74.3 and 74.9 against 119.4 and 118.3. A step with 3 proposed tokens and the
    draft model's three passes takes 27 to 28 ms: it pays from 2.3 accepted tokens of 3.
  - **The other requests pay.** 4 clients: 137.5 and 138.1 tok/s without proposals, 136.4 and
    137.4 with the draft model, 55.8 and 56.3 with prompt lookup. 8 clients: 177.5 and 177.9,
    147.5 and 149.7 (time per output token 24 ms against 15.7), 63.7 and 66.7 (90 to 96 ms
    against 15.7). With prompt lookup 2 to 3 % of 53,000 proposed tokens were accepted there:
    every step read 20 rows of them on average for nothing. Peak footprint at 8 clients: 8.1
    GiB, 10.0 with the draft model, 10.7 with prompt lookup.
  - **The text is not always the same.** Every token given out is one the model picked, but
    the five stories of 256 tokens differ from those without proposals in both rounds, with
    either proposer, from some character between the 26th and the 707th of about 1170; the
    five texts to repeat are equal, and each server gives its own answers again in the second
    round. Of the gate's three answers of 32 tokens, prompt lookup gives the three of the
    server without proposals and the draft model two: the poem parts at its 7th token, where
    mlx-lm's own scores of the two tokens are one step of bfloat16 apart; so are they, or equal,
    at the four places in the stories where they could be read. A step
    with proposed tokens rounds its scores otherwise, and after the first such step the
    sequence's state carries that on.
  - What that left: the mechanism held, and paid where proposals were right. With those
    defaults a server was slower on everything but copying, for every client. What the second
    version changed for it: a step with proposed tokens that costs what its rows cost (the
    settling), and proposals asked for only where they are expected to pay (`adaptive`).
  The second version (25e6cf9; main at 0c45583 in the same rounds, two rounds, the second in
  the reverse order):
  - **The step costs what its rows cost, which is more than was aimed at.** One sequence with
    1, 2 and 4 proposed tokens: 1.24, 1.45 and 1.62 times a plain step (the aim was 1.3 with up
    to 4); eight sequences with 1 to 4 each: 1.67 to 5.05 times, where a plain step of 16
    sequences is itself 1.62 times one of 8. Against a plain step of as many rows it is within
    4 %.
  - **Off is main**, to 1.1 % in every line of both rounds, with the same answers.
  - **Prompt lookup: 3.5 and 2.9 times on the text to repeat** (409 and 336 tok/s against 117),
    and off's rates elsewhere: the story 117.9 and 116.5 tok/s against 118.1 and 118.4, 4 and
    8 clients to 0.5 %, the other clients beside one that repeats a text unchanged. Counting
    was 0.9 and 1.9 % slower with runs of 2 tokens; with runs of 3, the default since
    (e823ed2, two more rounds), it is 0.5 and 0.6 % under off and the text to repeat comes at
    434 tok/s, 3.7 times.
  - **On a machine busy with other work the gain can go missing.** In one round run beside
    other load prompt lookup repeated the text at off's rate: 78 tokens proposed, all accepted,
    and no more asked for. A checked step's time is measured only when proposals are asked for,
    a plain step's at every step; one measured while the machine was slow stays for up to 4096
    steps beside a plain step's time that recovered. Never slower than off in any round. Not
    fixed: a checked step measured as a multiple of the plain step of its moment.
  - **The draft model is not asked.** Its rates are off's in every line; the other clients'
    time per token at the 95th percentile is up to 3 ms longer where it reads a new request's
    prompt. Asked at every step it reaches 133 and 141 tok/s on the two texts it predicts
    (117 without) and 79 on the story (118): the rule weighs a new request at 80 % accepted,
    where by its measured costs three passes of this draft model do not pay, and so never
    learns that a text is predicted. Not done: weighing a request's first proposals at the best case, and counting
    what a draft model must read before it proposes. So the draft model is left out of this
    change ([#77](https://github.com/Keith-CY/mlx-rt/pull/77)).
  - **The text**: with either proposer workload 6's stories are those without in both rounds,
    nothing having been checked while they were written. In the gate, started on a new server,
    one story of five with the draft model had proposals checked and parts from the server's
    own. The reservation stands.
  - **After main's adapters were merged in (14894d8), against main at b6f7361**, three rounds:
    prompt lookup repeats the text at 380.6 and 436.0 tok/s against 117.3 (3.2 and 3.7 times;
    306.1 in a round built for macOS 14.0); on single streams it is 0.3 to 0.7 % under off on
    counting and up to 0.4 % on the story in every round, at 4 and 8 clients off's rate or
    more. Off is main to 0.5 % on every line but workload 9 at 2 clients, where the branch,
    off or with prompt lookup, sometimes settles for the rest of a pass into a third rate of
    the repeating client (79 to 80 tok/s, where main alternates 76 and 97): 9 passes of 14
    across the rounds measured, main none of 8. The steps planned and their memory are main's;
    the cause was in the Qwen3.5 example (next point).
  - **Off against main in workload 9, found and fixed (2b78eb2).** Splitting the gated delta
    layer for checked spans had `mix` reshape the qkv projection to `[batch, length, -1]`, which
    MLX never finds equal to the array's own shape: a reshape node in every gated delta layer
    that main's graph does not have. It changes no value, but made the step that ends both
    prompts of a run of workload 9 take 330 ms against main's 333, at the edge (328 ms) where
    the prompt chunk size the batcher learns from that step rounds to 384 tokens rather than
    256; from there the next runs read their prompts in other pieces, the third rate. Shown
    with a step trace and two mixed builds (the branch's library with main's example is main,
    main with the split is off; bench.md). With the width written out the step takes 333.5 ms
    and every step of the workload is main's. Two rounds after it, off is main to 0.5 % on
    every line, workload 9 run for run; prompt lookup repeats the text at 371.3 and 319.9
    tok/s (3.2 and 2.7 times, medians of 3), on single streams 0.5 to 0.7 % under off in one
    round and above it in the other. The sensitivity itself, a chunk size learned from the
    clock that turns a 1 % change of one step's time into another way of reading the next
    prompts, is main's and stays as it is.
  - **Prompt lookup's peak memory, found and mostly taken off (2211518).** With prompt lookup
    the peak footprint at 8 clients was 0.7 to 1.1 GiB over off's. Two causes, found with a
    step trace and `verify_parts --memory` (bench.md): a step with proposed tokens beside
    sequences of one token held every sequence's gated delta state twice more to its end, and
    such steps sized MLX's cache for every decoding step (the point "What a step with proposed
    tokens holds" above). After the change, two rounds:
    7.56 and 8.06 GiB with prompt lookup against 8.35 and 8.20 on main with it, and 7.38 to
    7.39 off; the change's other runs at 7.33 to 7.38, main's five of six over 7.7. What is
    left comes in runs whose steps check several sequences at once (731 MiB for the largest
    such step in round 2, and the cache's room for it). The text to repeat at 406.5 and 403.7
    tok/s against 400.3 and 393.8, every other line within 0.6 % of main with prompt lookup but
    8 clients' p95 time per output token in one round (1.1 %), off main's to 0.5 %. A first
    version (235822c) also sized the decoding steps' cache without the steps with proposed
    tokens: its peaks were no lower (7.48 and 8.09 GiB in two rounds), and the adaptive rule
    backed off more often in workloads 1, 6 and 3 run in one server, the text to repeat at 295
    to 305 tok/s against 390 to 395, so the decoding steps keep room for those steps.

**9d. Adapters (LoRA, DoRA) chosen per request.**

- Goals. One set of weights in memory, and requests that each use a different low-rank
  adapter, or none, in the same step of the batcher: a server of many fine-tunes of one model
  at the memory of one. Nothing is merged into the weights (a merged copy is a second model
  in memory, where an adapter is tens to hundreds of MiB), and there is no forward pass per
  adapter (which would undo the batching of this milestone).
  Training, merging and converting adapters are not here: `mlx_lm.lora`, `mlx_lm.fuse` and
  PEFT do them, and a fused checkpoint loads like any other.

- How others do it (sources read for this section: mlx-lm 0.32.2, `mlx_lm/tuner/lora.py`,
  `dora.py`, `utils.py`, and the same files on `main` at 3c5fda5; PEFT 0.22.0,
  `src/peft/tuners/lora/`; vLLM 0.35.0 at 4cc0dd4, `vllm/lora/` and
  `vllm/v1/core/kv_cache_utils.py`; the papers of S-LoRA, Sheng et al., arXiv:2311.03285, and
  Punica, Chen et al., arXiv:2310.18547; and the adapter files of public repositories on
  Hugging Face, by their headers):

  | | Where adapters are | A batch with several | Ranks | Prefix cache | DoRA |
  |---|---|---|---|---|---|
  | mlx-lm | `LoRALinear` wraps a layer: `linear(x) + scale * (x @ lora_a) @ lora_b`; `load_adapters` converts the model's layers and loads the file | No: the adapter is part of the model object | Any, one per file | Per model object | `DoRALinear`: the output times `m / norm(W + scale * (lora_a @ lora_b)^T)` per output |
  | vLLM | `--lora-modules name=path`; each adapter is a model id of `/v1/models` with the base as `parent`; loading at run time behind a switch | Every adapted layer holds a stack of the loaded adapters' matrices, padded to `--max-lora-rank`, the scale folded into B; a kernel gets an index per token, -1 for none; a batch without adapters skips it | Padded to the largest | The adapter's name and path are extra keys of every block's hash | No |
  | S-LoRA | Adapters in main memory, paged into GPU memory with the KV blocks ("unified paging") | Kernels that gather each row's matrices by index (MBGMM, MBGMV) without padding; reports padding and batched matrix products as slower | Different ranks without padding | Not described | No |
  | Punica | – | SGMV: rows grouped in segments by adapter, one shrink and one expand per segment | One rank in its measurements (16) | Not described | No |

  mlx-lm's files: `adapters.safetensors` with `<layer>.lora_a` of `[inputs, rank]`,
  `<layer>.lora_b` of `[rank, outputs]` and for DoRA `<layer>.m` of `[outputs]`, named by the
  layer's path in the model; `adapter_config.json` with `fine_tune_type` (`lora`, `dora` or
  `full`), `num_layers` and `lora_parameters` (`rank`, `scale`, `dropout`, optional `keys`).
  The scale multiplies the product as it is; there is no alpha. PEFT's:
  `adapter_model.safetensors` with `base_model.model.<layer>.lora_A.weight` of
  `[rank, inputs]`, `lora_B.weight` of `[outputs, rank]` and `lora_magnitude_vector`; the
  scale is `lora_alpha / r`, or `lora_alpha / sqrt(r)` with `use_rslora`; `alpha_pattern`
  overrides it per layer; layers are named as `transformers` names them, which for a model
  converted to MLX's format can differ from the checkpoint's names by a prefix.

- Sketch (`mlx_rt::lora`).

  ```rust
  pub struct AdapterSet;                     // the adapters loaded beside one model; Clone, on the model's thread
  impl AdapterSet {
      pub fn new() -> AdapterSet;
      pub fn linear(&self, path: &str, base: Linear) -> Result<AdaptedLinear>; // a layer that can be adapted
      pub fn insert(&self, adapter: Adapter) -> Result<AdapterRef>;            // checked against the layers
      pub fn remove(&self, adapter: AdapterRef) -> Result<bool>;               // when nothing uses it any more
      pub fn rows(&self, ids: &[Option<u32>]) -> Result<AdapterRows>;          // the adapter of each row of a pass
      pub fn bytes(&self) -> usize;
  }
  impl Adapter {
      pub fn from_dir(dir) -> Result<Adapter>;        // mlx-lm's layout or PEFT's, by the file that is there
      pub fn lora(self, layer, lora_a, lora_b, scale) -> Result<Adapter>;      // or built from arrays
      pub fn dora(self, layer, lora_a, lora_b, m, scale) -> Result<Adapter>;
      pub fn rename(self, path: impl Fn(&str) -> String) -> Result<Adapter>;   // PEFT's names to the model's
  }
  impl AdaptedLinear {
      pub fn forward(&self, x: &Array, rows: &AdapterRows) -> Result<Array>;   // x: [rows, ..., inputs]
  }
  pub struct Request { /* ... */ pub adapter: Option<AdapterRef> }             // serve
  impl Batch { pub fn token_adapters(&self) -> Vec<Option<u32>>; pub fn has_adapters(&self) -> bool; }
  ```

  A model is written with `AdaptedLinear` where it had `Linear`, each made by
  `AdapterSet::linear` under its path in the checkpoint, which is the name adapters know it
  by. Its batched forward pass asks the set for the rows of the step (`token_adapters`: the
  adapter of every flat token, from the spans of the batch) and hands them to every layer.
  The library knows no architecture here either: which layers can be adapted is what the
  model wraps.

  - *The computation.* For the rows of a pass, `y = x W^T` is one product over all rows, as
    without adapters. The rows that name an adapter with matrices for the layer get
    `scale * (x A) B` added, computed for those rows only, one of two ways chosen for each
    adapter in every pass by its number of rows (a step's rows are the same for every layer,
    so the plan is made once per distinct list of rows and kept):
    - *Few rows, as vectors.* The rows of an adapter with at most 64 rows in the pass
      (`AdapterSet::set_vector_rows`), each of one position, as a decoding step has them, are
      each multiplied by their adapter's matrices as vectors, in the order of the pass, the
      rows of all such adapters of one element type in the same two products: MLX's
      `gather_mm` with an unsorted index per row, which takes its gathered matrix-vector
      kernels (`gemv_gather` over `A` laid `[rank, inputs]`, `gemv_t_gather` over `B` as it
      is). That is S-LoRA's gathered matrix-vector products with MLX's own kernels, and it
      costs about what one adapter's two products cost, however many adapters the rows use.
    - *More rows, together.* The rows of an adapter with more (a prompt's piece), and the rows
      of the one adapter of all the rows of a pass, are multiplied by two plain `matmul`s by
      its matrices, as Punica's segments, and so are sequences of several positions
      (`[sequences, length, inputs]`, as Qwen3.5's gated delta layers take the spans of a step).
      Where the two ways cross depends on how many adapters share the products: over Qwen3.5
      9B's layers (216 of 4096 inputs, 32 of 12288), products per row cost less than two
      adapters' own products up to 32 rows each and more from 64, and less than eight adapters'
      own up to 64 rows each ([`chain_rows.txt`](bench/adapters/chain_rows.txt)). In the server,
      eight prompts read at once on eight adapters, about 40 rows each a step, reached their
      first token in 9.85 s with a limit of 64 and 11.17 s with 32. One pair of gathered products
      for the sequences of all the adapters (MLX's `gather_mm` with an index per sequence) was
      tried for the gated delta layers and was slower than a pair per adapter (10.06 s against
      9.33 with two adapters).
    - *Not the sorted gather.* MLX's `gather_mm` with sorted indices (milestone 8f's), which
      this change used at first for every pass with two adapters or more, goes to
      `gather_mm_rhs` for a decoding step's rows: one threadgroup for each tile of 16 rows by
      64 outputs, walking all the inputs. A shrink to a rank of 8 to 64 is one tile wide, so
      the product takes that walk's time whatever the number of adapters, 7 to 19 times one
      adapter's plain products, and a step of two adapters or more cost 7 times a plain step.
      For a prompt's rows it was slower than a plain product per adapter in every case
      measured. `segmented_mm` of 8f does not fit either: it multiplies every row by every
      segment's matrix and adds, which for an adapter per row is the work of all adapters on
      all rows.
  - *Rows without an adapter are bit-identical.* When the adapted rows of a pass are all
    vectors of one element type and the rows without an adapter are no more than the limit,
    those go along with the vectors (with the matrices of one of the step's adapters), and a
    compiled `where` gives them the base output as it was computed; otherwise the adapted rows
    are taken out and written over the base output by `scatter`. Either way a row without an
    adapter keeps the bits of the base product. A step in which no request has an adapter does
    not ask for rows at all (`has_adapters`), and every layer is then `Linear` by the same
    operations: a model with adapters loaded and unused builds the graph of a model without.
    What remains is that the base product of a mixed step has other rows in it, as in any
    batch (the promise of 9 about rounding).
  - *Different ranks: one buffer, read through windows; not padded, not grouped.* The adapters
    of one element type (DoRA apart from LoRA) are kept in one buffer per matrix and layer,
    `[rows, inputs]` for the `A`s and `[rows, outputs]` for the `B`s, each adapter's `rank`
    rows after another's, by rank from the smallest. The products as vectors read a view of
    the buffers (`as_strided`, no copy) with a window as high as the largest rank among the
    pass's adapters starting at every row, each row indexed by the first row of its adapter.
    The rows of a window past an adapter's rank are the next adapter's; a `where` between the
    two products sets their part of `x A` to zero. Sorted by rank, a window of the largest rank
    of some adapters started at any of them stays within the buffer. So ranks mixed in a step
    are one pair of products, and nothing is padded: padding to the largest rank, as vLLM
    does, makes every adapter cost what the largest costs in memory (with ranks 8 and 64, 8
    times the small one's), and a stack per rank, as this change had at first, costs a pair of
    products and a scatter per rank in a step. Since a window reads another adapter's
    matrices, matrices with values that are not finite are refused (`0 * inf` would not leave
    them out).
  - *Quantized bases.* The base product is the packed layer's own (`quantized_matmul`); the
    adapter's matrices stay in the element type of their file (float32 as mlx-lm and PEFT
    write them), the low-rank part is computed in it and cast to the type of `x`, as
    `LoRALinear` does over `QuantizedLinear`. Nothing is unpacked for LoRA.
  - *DoRA: done.* mlx-lm's `DoRALinear` scales the whole output per feature by
    `m / norm(W + scale * (A B)^T)`. The norm does not depend on `x`, so it is computed once
    when the adapter is inserted (the one place a packed base is unpacked, one layer at a
    time, and dropped), and kept as a gain of `[outputs]` in float32 per adapter. A DoRA row
    is `(x W^T + low rank) * gain + bias`. mlx-lm computes the norm in every pass, in the
    type of the weights; the difference is within the tolerance of the tests.
  - *Memory.* An adapter holds `rank * (inputs + outputs)` elements per layer it changes, in
    its file's element type, a scale, and for DoRA a float32 per output. The buffers are
    contiguous, so inserting or removing an adapter rebuilds those of its element type in the
    layers it changes (a copy of those adapters, once). `AdapterSet::bytes` and
    `bytes_of` report it; an engine counts it with the weights (`BatchModel::weight_bytes`).
  - *Loading and unloading while requests run.* A set belongs to the model's thread.
    `insert` and `remove` are called from a job on the batcher's worker, which runs between
    two steps; no step sees a half-built stack. An `AdapterRef` is what crosses threads, and
    it keeps its adapter: `remove` takes the caller's reference and unloads at once if no
    request holds another, and otherwise marks the adapter, which goes when the last request
    with it is gone (the set looks at the next step that asks for rows). New requests cannot
    name a removed adapter because nothing can hand them its reference.
  - *The KV cache and prefix hashes.* Keys and values computed under an adapter are not those
    of the base model. An adapter has a key: a 128-bit hash of the bytes of its file, of the
    names of its layers, their scales and whether it is DoRA. The batcher hashes the
    request's adapter key into the name of each of its blocks, beside the model's
    fingerprint and the salt, and a block's name has its parent's in it: every block and
    snapshot of the request, in memory and in the disk tier, belongs to that adapter. A
    request without an adapter hashes nothing more than before: the names of existing caches
    on disk do not change. The key is of the contents, not of a name or of the adapter's
    number in its set: the same file loaded twice, or in a later process, has the same key
    and finds its blocks, and another file loaded later under the same name does not. An
    adapter built from arrays (`Adapter::new`) is named by the key its caller gives it.
  - *Whose adapter.* The numbers of loaded adapters come from one sequence for the process,
    so a reference to an adapter of another model's set is no adapter of this one: the set
    refuses it (`adapter ... is not loaded`) where a number per set would have run the
    request with another adapter under the first one's key. The step fails, as a step whose
    model fails does; handing a batcher the references of its own model's set is the
    engine's part.

- Promised. A row without an adapter gets from an `AdaptedLinear` the bits `Linear` gives
  the same batch. A row with an adapter gets what it gets alone with that adapter, up to the
  rounding of products whose kernel depends on the number of rows, as 9 promises for
  batching. A prefix is found only by requests with the same adapter (by content), salt and
  model. An adapter in use is not unloaded. What does not fit is an error that names the
  array: a layer the model does not have (with the nearest path it does have), shapes that
  are not the layer's, elements that are not floating-point numbers of 16 or 32 bits, one
  matrix without the other, magnitudes without DoRA and the reverse, a rank other than the
  configuration's, PEFT options that are not read, matrices with values that are not finite.
- Not promised. That an adapted model's answers are mlx-lm's to the bit (the DoRA gain is
  computed once and in float32; products are gathered, row by row or together by the number
  of rows). Any bound on the time to load an adapter: the buffers of its element type are
  rebuilt. That 64 rows is where the two ways cross on other machines: it is measured on the
  M3 Ultra only, and `AdapterSet::set_vector_rows` sets it.
- Left out, with the reason:
  - Adapters for embeddings (`LoRAEmbedding`, PEFT's `lora_embedding_A`), for stacks of
    experts (`LoRASwitchLinear`) and for convolutions; PEFT's `modules_to_save`, trained
    biases, `fan_in_fan_out`, and patterns that are regular expressions. Their files are
    refused by name. The first two are a gather of another shape each; the two public
    adapters in mlx-lm's layout found for Qwen3.5 9B have none of them.
  - `fine_tune_type: full` files: whole weights, not an adapter.
  - Casting adapters to the model's type (bfloat16) at load: half the memory, and other
    answers than mlx-lm's; a caller can cast the arrays before `Adapter::lora`.
  - Adapters in the memory budget of the batcher as a pool of their own, and paging them
    with the KV blocks as S-LoRA does: they are counted with the weights. With hundreds of
    adapters loaded that will matter.
  - Loading and unloading over HTTP in `examples/serve` (vLLM's `/v1/load_lora_adapter`):
    the library does it; the example takes its adapters at start.
- Tests. `crates/mlx-rt/tests/lora.rs`, against arrays mlx-lm 0.32.2 computed
  (`tools/make_reference.py lora`): one adapter for every row is `LoRALinear` and `DoRALinear`
  over plain weights, weights in 4 bits and in 8, with float32 and bfloat16 inputs, flat and
  with a sequence axis (within 5e-5 of the largest value in float32, 2e-2 in bfloat16); a
  batch whose rows use six adapters of three ranks, LoRA and DoRA, and none, is mlx-lm's
  layer of each row's adapter and each row as it comes out alone, and its rows without an
  adapter are the bits of `Linear`, with every row as vectors, none, and the one-row adapters
  as vectors, the three against each other too; a pass of decoding rows on adapters of two
  ranks and on none, beside a prompt's piece of 80 rows on one adapter, against plain
  products row by row, in float32 and bfloat16, by the default and both other ways; adapters
  removed while references to them remain, and after; a directory as mlx-lm's trainer writes
  it and the same adapter as PEFT lays it out, against mlx-lm's `load_adapters`; every error
  above, by its text; the number of another set's adapter, refused. `tests/lora_batcher.rs`, on a model whose answer says which adapter a
  row had: twelve requests with four adapters joining and leaving share the steps and get
  their own answers; a prefix is found by a request with its adapter and by no other, with
  none, or with another salt; blocks written to the disk tier under an adapter are found by
  a later batcher's adapter of the same values (another object, another number) and not by
  an adapter of other values, by none, or by another; adapters loaded and unloaded between
  the steps of running requests. `crates/mlx-rt-models/tests/qwen35/adapters.rs`, on the small Qwen3.5 model: requests with a
  LoRA adapter on every linear layer, with a DoRA adapter, and with none, decoded together by
  the batcher, get the tokens and the scores mlx-lm's model gets with each adapter loaded
  (`tools/adapter_reference.py`; within 1e-4 in float32, 5e-2 in bfloat16, as the tests of
  9 allow), and a model with adapters loaded and unused gives the bits of one without.
  `examples/serve/tests/serve.rs`: adapters as models of `/v1/models` beside the base model
  named by `--served-model-name`, chosen by `model`, alone and at once, the prefix cache per
  adapter, `/tokenize` the same with an adapter's name, 404 for a name that is neither, and an
  adapter by the base model's name refused at the start.
- Done. As sketched; the numbers are in
  [bench.md](bench.md#adapters-chosen-per-request-workload-7), Apple M3 Ultra 256 GB, Qwen3.5 9B
  in 4-bit weights, eight random adapters on all 248 linear layers, main's server and this
  change's first version (every pass of two adapters or more by the sorted gather, 4ae400b) run
  beside this one in the same rounds. The products as vectors: three rounds, the first at a5879a2
  beside main at f4cce45, the others at 474dc8e (main at 0c45583 merged in) beside that main.
  - **Loaded and unused, or none: main's speed.** At 8 clients main, this server without
    adapters and with eight of rank 16 loaded and none asked for get 177.2 to 177.9 tok/s beside
    main at f4cce45 (three rounds at d3dc608, one at a5879a2) and 174.7 to 176.9 beside main at
    0c45583 (two quiet rounds at 474dc8e), main within 0.03 ms per output token of the branch
    at the median in each but one (0.09, main's the same as the server with unused adapters).
    One stream decodes at 115.4 to 118.0 tok/s on main and 116.1 to 118.1 on this server over
    those rounds. Two more rounds at 474dc8e ran beside other work on the machine and are in
    bench.md: level where all three servers shared the load. The pool, the budget held and
    MLX's peak are main's; unused adapters add their arrays and nothing else.
  - **One adapter for all the rows of a step: 1.40 to 1.45 times the time per output token** at
    8 clients (22.18 ms against 15.70 at rank 16 in round 1, 22.41 against 16.00 in round 2),
    where the first version takes 1.56 to 1.61 and mlx-lm 1.58: the same two products a layer,
    with `A` read through a transposed view and the scale, cast and sum compiled into one kernel.
  - **Two adapters or more in a step: what one costs, or less, in each of three rounds.** With
    two or eight adapters, 0.86 to 0.92 times one adapter's time per output token at ranks 8 and
    16, 0.92 to 0.93 (two) and 1.08 to 1.10 (eight) at rank 64, 1.10 to 1.13 for eight adapters
    of three ranks: 1.22 to 1.63 times the base model, where the sorted gather took 4.2 to 4.6
    times one adapter on one rank and 12.2 to 12.4 times on three. 8 clients on eight adapters
    of rank 16 get 137 to 140 tok/s together against 54.5. With prompts read in the same steps
    (8 clients starting half a second apart), eight adapters decode at one adapter's cost (24.7
    to 25.4 ms per output token at the median against 26.0 to 26.2 on one; the sorted gather
    121.8 to 122.0), and each prompt reaches its first token sooner (6.3 to 6.5 s against 9.7).
  - **Prompts: as before or sooner, but on eight adapters of rank 64.** Eight prompts read at
    once reach their first token at most 1.3% later than on the first version with two or eight
    adapters of rank 8 or 16 (3 to 4% sooner at rank 16 at the merged head), and in half the
    time on eight of three ranks (10.4 to 10.8 s against 21.5 to 22.1). On eight adapters of
    rank 64 they are 5% later in rounds 2 and 3 (10.33 s against 9.83) and 8% in round 1; on
    two of rank 64 level in rounds 2 and 3 (9.67 to 9.68 s against 9.70) and 4% later in round
    1. The limit of 64 rows was chosen from measurements at rank 16; the chain at rank 64 puts
    the rows worth reading as vectors near 32 an adapter. A limit by rank is not in.
  - **Memory: the arrays.** MLX holds 82.3 to 82.5, 165.1 and 660.4 to 660.6 MiB per adapter
    of rank 8, 16 and 64 (10.3 MiB a unit of rank for this model in float32), and the process's
    footprint 1.13 times that. Before MLX's cache was emptied after loading, eight adapters of rank 16 left
    the footprint 5.1 GiB over a server without them. The buffers of every rank hold the same
    arrays as the stacks per rank did: the peak footprint in workload 7 is the first version's
    within 0.15 GiB in every run but one (eight adapters of rank 8: 8.75 GiB against 8.39).
  - **The gate** (run on the first version, at d3dc608). A public adapter trained with mlx-lm for this checkpoint
    (`jjjhenriksen/Qwen3.5-9B-MLX-research-qa-lora-experimental` at e674eed: rank 16, the last
    block's seven layers) and a random LoRA adapter on every layer give mlx-lm's greedy answers
    with the same adapter in all three prompts of the gate; a random DoRA adapter in two, and in
    the third from a token where mlx-lm's two best scores are equal. The model without the
    adapter answers otherwise in two or three of the prompts for each. Run again at 474dc8e:
    the public adapter in all three; the random LoRA and a random DoRA adapter in two each, the
    third parting at a token where the two scores are equal in mlx-lm's own output (for the
    LoRA adapter that answer was mlx-lm's at d3dc608: one adapter's products round otherwise
    now). All pass under milestone 4's rule, in both runs.


**9e. What a checkpoint holds, told before it is loaded.**

- Goals. An engine refuses a model that will not fit before it reads the first weight, not
  halfway through loading it; and it says of a checkpoint its loader would not read what is
  wrong with it, as an error it can match on. Both from `config.json` and the headers of the
  `.safetensors` files alone: milliseconds for a checkpoint of 30 GB, on any thread, with
  nothing computed. Only the library knows what each architecture does with its files, so
  the answer is the library's, per `model_type`, with the options that change it.

- The design chosen.
  - **The headers** (`mlx-rt`). `safetensors_headers` gives, for one file or the files of a
    directory in the order they are loaded, each array's name, element type, shape and place,
    and the file it is in. It opens the files and reads the headers with the reader that
    `StoredArrays` and `weights_fingerprint` use, so what it refuses is what loading refuses.
    `Dtype::from_safetensors` is the element type a header names, for those that are read.
    `Quantization::stored_fault` is the check a packed layer is loaded with (`Linear::load`),
    on a header's element types and shapes instead of on arrays; the loader calls the same
    function.
  - **The estimate** (`mlx-rt-models`, `estimate`). `CheckpointFiles::open` is a checkpoint as
    its configuration and headers describe it. An architecture's estimator sorts every array
    into a part (`Part`: the model, a tower, the experts, a table of rows, a head that
    proposes, a draft model, adapters) held one of three ways (`Held`): in memory once the
    loader returns; in the files and read by parts when used, with the most that is then kept
    in memory (the rows of a table's row cache, the experts in use under their limit); or
    unread. `LoadEstimate` adds them up: `resident_bytes`, `in_files_bytes` and `kept_bytes`,
    `unread_bytes`, and `held_bytes`, the most the weights hold.
  - **By `model_type`.** The `Registry` has an estimator beside each loader
    (`Registry::estimate`, `register_estimator`). The architectures with options of their own
    have a function that takes them, beside the loader that does: `qwen4::estimate_with` with
    `qwen4::Options` (the multi-token-prediction head read or not, the vision tower read or
    not, the experts in memory or in files under a limit, the rows the table's cache keeps, a
    draft model), `embedding_gemma2::estimate_with` with the towers to build,
    `qwen3_asr::estimate_speech` for the decoder with its audio tower. A program that
    registers a loader with options registers the estimator with the same options. What a
    loader leaves in the files is said once, in a constant or a function that the loader and
    the estimator both read: the paths left unread, where the table and the stacks of the
    experts are, where a head is found, which layout of names a checkpoint is in.
  - **The check.** The estimator's error is a `CheckError`: a `model_type` without a loader
    (or with a loader and no estimator), files that are not read, an element type that is not
    read, a quantized layer whose declared scheme is not read or whose arrays are not packed
    that way, an embedding table or a number of layers that is not the configuration's,
    arrays the loader has no use for, and what a loader refuses for its own reasons (adapters
    for an architecture that takes none, a Qwen4 table that is not the configuration's).
  - **No policy.** The library reports. Whether a model is loaded is the program's decision:
    `examples/serve` says the estimate before it loads and, with `--fit-weights on`, stops
    when the estimate is over its memory budget.

- What is not counted. The estimate is of weights. The blocks of the KV cache and the states
  of the sequences, the memory a step needs while it runs, and the buffers MLX keeps for
  reuse (`memory::cache`) depend on the requests: they are what the `MemoryBudget` accounts
  and bounds. Nor is the memory of the process that is no array: MLX and Metal themselves
  (see the footprint below).
- The peak of a prompt read (`mlx_rt_models::fit`). What reading a prompt alone adds to the
  weights is predicted from the estimate, with a rule for each kind: the KV pools, which grow by
  a quarter at a time, and the snapshots the batcher's options keep (`CacheNeeds::of`, from the
  model's layers); the memory a step takes while it runs, linear in the piece with a term for
  the context (`StepNeed`: measured, not derived, per architecture, `qwen4::STEP_NEED`, or from a
  step a batcher measured); MLX's free buffers during the step (`prompt_mlx_cache`, or as much
  again as the step without it); and a constant for the process (`PROCESS_OVERHEAD`).
  `ReadNeeds::fit` gives the longest piece predicted to keep a prompt of a given length within a
  limit. The library predicts; choosing the piece by it is the program's (`examples/serve`
  `--fit-prompt-tokens`, `--fit-memory`). Measured against the peaks of a server in
  docs/bench.md ("The peak of a prompt read, predicted").

- Promised. `resident_bytes` is within 0.5 % of what MLX holds for live arrays when the
  loader has returned (`memory::active`), for the architectures of `mlx-rt-models` in every
  mode of their loaders, or within 8 MiB for a model so small that its constants weigh more.
  What a table or experts left in files keep in memory stays under `kept_bytes`.
- Not promised. That a checkpoint the check accepts loads: an array missing inside a layer is
  found by the loader. The footprint of the process. The draft model's bytes when it is
  packed as it is read (`Options::draft_bits`): the estimate is of the draft as stored.

- Tests. `crates/mlx-rt/tests/layout.rs`: the headers of a directory, the element types by
  name, the checks of packed arrays. `crates/mlx-rt-models/tests/estimate.rs`: on the small
  models of the repository, the estimate against the bytes of the arrays of the model built
  from the same file (Qwen3.5 plain, tied and with adapters, Gemma 4 with and without its
  tower, Qwen3-ASR with and without its audio tower, EmbeddingGemma 2 with each choice of
  towers), equal to the byte but for the constants a Qwen3.5 layer computes when it is built,
  which are counted apart; and every error of the check, on checkpoints written as headers
  with no weights behind them. `tests/qwen4/estimate.rs`: the small Qwen4 in both layouts of
  names (within the vectors it makes when built), with and without its head, the row cache against what the table says its cache
  holds when full, the experts in files under limits from none to all against the model
  loaded that way and its pool's limit, the input embedding table in the files
  (`embedding_in_files`) with and without the head against the model loaded that way, and
  refused with a draft model.

- Done. As sketched. Measured on the checkpoints at hand (Apple M3 Ultra, 256 GB), each mode
  in a process of its own (`cargo run --release -p mlx-rt-models --example inspect --
  <checkpoint> --load`): the estimate's bytes in memory; the bytes of the buffers of the
  model's arrays (`weight_bytes`); what MLX holds for live arrays after the load; and how
  much the footprint of the process grew.

  | checkpoint, mode | estimate, bytes | buffers | MLX active | estimate against active | footprint grew |
  |---|---:|---:|---:|---:|---:|
  | Qwen3.5-9B-4bit | 5,038,041,600 | 5,038,053,936 | 5,038,053,936 | -0.0002 % | 5,333,487,264 |
  | EmbeddingGemma 2 (bf16), text alone | 542,005,296 | 542,005,296 | 542,006,832 | -0.0003 % | 545,866,136 |
  | EmbeddingGemma 2, with the vision tower | 877,520,944 | 877,520,944 | 877,522,480 | -0.0002 % | 882,049,672 |
  | EmbeddingGemma 2, with both towers | 1,488,743,984 | 1,488,752,176 | 1,489,609,044 | -0.058 % | 1,779,958,984 |
  | Qwen4-35B-A3B-oQ3e-mtp, as `load` | 17,569,842,168 | 17,572,869,342 | 17,572,871,790 | -0.017 % | 17,881,117,128 |
  | Qwen4, with the head | 18,055,099,000 | 18,058,213,726 | 18,058,216,342 | -0.017 % | 18,366,952,192 |
  | Qwen4, text only | 16,676,699,672 | 16,679,009,470 | 16,679,011,918 | -0.014 % | 16,984,928,064 |
  | Qwen4, text only, with the head | 17,161,956,504 | 17,164,353,854 | 17,164,356,470 | -0.014 % | 17,472,680,080 |
  | Qwen4, experts in files, limit 4 GiB | 3,476,980,728 | 3,480,007,902 | 3,480,010,350 | -0.087 % | 3,799,239,296 |
  | Qwen4, experts in files, text only, with the head | 3,069,095,064 | 3,071,492,414 | 3,071,495,030 | -0.078 % | 3,373,861,192 |
  | Qwen4, embedding table in files | 17,029,497,848 | 17,032,525,022 | 17,032,527,470 | -0.018 % | 17,343,311,920 |
  | Qwen4, embedding table in files, with the head | 17,514,754,680 | 17,517,869,406 | 17,517,872,022 | -0.018 % | 17,827,524,992 |
  | Qwen4, experts and embedding table in files, limit 4 GiB | 2,936,636,408 | 2,939,663,582 | 2,939,666,030 | -0.103 % | 3,241,986,256 |
  | Qwen4, experts and embedding table in files, with the head | 3,421,893,240 | 3,425,023,518 | 3,425,026,134 | -0.091 % | 3,728,509,472 |
  | Qwen4, experts in files, with the head | 3,962,237,560 | 3,965,352,286 | 3,965,354,902 | -0.079 % | 4,269,706,144 |

  - **The estimate is under what MLX holds by the vectors the models make when they are
    built**: constants they compute, which are in no file, and for Qwen4 the weights of its
    norms, kept in float32 where the files have bfloat16. 12 KB for Qwen3.5-9B, 0.9 MB for
    EmbeddingGemma 2's audio tower, 2.3 to 3.1 MB for Qwen4, which is 0.017 % of the model in
    memory at the most and 0.103 % of what is left of it with the experts and the embedding
    table in files. The matrices take what the files have for them, packed as they are stored:
    the text encoder alone, which computes nothing, is exact in its buffers.
  - **Left in the files.** Qwen4's n-gram table, 12,800,286,722 bytes, in every mode; its row
    cache is estimated at 192,937,984 bytes kept at most, which is what the table says its
    cache holds when full (184 MiB). With the experts in files, their stacks as well,
    14,092,861,440 bytes, of which the limit's 4 GiB are kept: after a prompt of 2,048 tokens
    and 64 steps the pool had 4,293,918,720 bytes of experts in use, and MLX 6.99 GB active
    with the cache of that sequence, under the 7.96 GB of `held_bytes`. The files the loader
    writes for the experts are 14,093,516,800 bytes: an expert padded to whole pages adds
    0.005 %. With the input embedding table in the files (`embedding_in_files`), its
    540,344,320 bytes as well, none of them kept: every mode holds that much less, to the
    byte.
  - **The footprint of the process grows by more than the weights, by a constant.** 0.29 to
    0.32 GB over what MLX holds in the runs whose loader computes something, whatever the size
    of the model (5 % of Qwen3.5-9B, 1.7 % of Qwen4, 9 to 10 % of Qwen4 with its experts in
    files), and 4 MB in the two runs whose loader computes nothing (the text encoder alone and
    with its vision tower). It is not weights and does not grow with them: it is there once a
    process has computed something with MLX, and a program that compares the estimate with the
    memory of the machine leaves room for it once, beside the room for what the requests need.
  - **Not at hand.** No Gemma 4 or Qwen3-ASR checkpoint with its weights, and no draft model
    for Qwen4: those are compared on the small models of the tests only.

### 10. Shipping form

- Goals. An engine built on this library is installed without a Metal toolchain, as one
  executable with no files beside it, of a known size, and moves to a new MLX within days of its
  release.
- **Prebuilt core.** A release workflow on the `macos-15` runner builds, for each combination of
  the `coreml` feature (on, off), the static libraries (`libmlx.a`, `libmlxc.a` with the runtime
  layer), the shader library and the generated bindings, and attaches them to a GitHub release
  as archives named by a digest of what they are built from (the pinned commits of MLX and
  mlx-c, `patches/`, `runtime/`, the build scripts), the features and the deployment target; the
  release is the core's own, named by the same digest, so that versions of the library with the
  same core share it, and a version is tagged on a commit that already lists its archives
  (`docs/release.md`). `mlx-rt-sys` carries the SHA-256 and the address of each archive in its
  source. Its build script uses,
  in this order: a directory given by `MLX_RT_PREBUILT_DIR`; with the `prebuilt` feature, the
  archive downloaded once into Cargo's home and checked against the hash; otherwise, or when
  either fails, the source build of today, with a `cargo:warning` saying why. No network access
  happens without the feature, so offline and sandboxed builds keep working. The `coreai` feature's
  Swift library is small and built from source by `swiftc`, which ships with the Command Line
  Tools; it needs no Metal toolchain.
- **The shader library from memory.** MLX looks for `mlx.metallib` beside the executable, in a
  `Resources` directory, in a Swift package bundle, then at a path set at run time
  (`load_default_library` in `vendor/mlx/mlx/backend/metal/device.cpp`); the path printed by
  the build script today is right only on the machine that built it. A patch in `patches/`
  (offered upstream) adds a way to give MLX the library's bytes, which it hands to Metal with
  `newLibraryWithData:error:`, before any path is tried. `mlx-rt` embeds the bytes with
  `include_bytes!` behind a default feature, `embed-metallib`, and registers them the first time
  the library is used (where the error handler is installed today). With `MLX_METAL_JIT` on, the
  templated kernels are compiled from sources already inside `libmlx.a` at first use, so the
  embedded library is the small part; the alternative (JIT off) is larger and needs no compilation
  at run time, and 11 measures which a server should ship.
- **One executable.** The libraries are static already. What remains dynamic is the system's:
  Metal, Foundation, Accelerate, Core ML, Core AI (weak), `libc++`, `libSystem` and the Swift
  runtime in `/usr/lib/swift`. A CI check runs `otool -L` on the reference engine of 11 and fails
  on any library outside `/System` and `/usr/lib`, then copies the executable alone to an empty
  directory and runs a test generation there.
- **Size budget.** `examples/size`, a program that loads the small model and runs one forward, is
  built in release with `lto = "fat"`, one codegen unit, `strip` and `panic = "abort"`. CI
  records the executable's size, the size of its `__TEXT` segment, the embedded shader library,
  and the share of MLX, the runtime and Rust code (from the linker's map file), writes them into
  the job summary, and fails when the total grows more than 5 % over `size-budget.toml`, which a
  pull request may raise only by changing that file, with the reason in its description. The
  first measurement sets the budget; 11 compares it with the other bindings' equivalents.
- **MLX upgrades.** A scheduled workflow (weekly, and on demand) looks for new tags of MLX and
  mlx-c; for each, it opens a draft pull request that moves the submodules, applies `patches/`
  (and says which patches upstream has taken and which no longer apply), regenerates the parity
  references with the Python MLX of the new version (`tools/make_reference.py`, the example's
  reference tools), runs the whole CI, and lists the functions mlx-c added or removed (from its
  headers) so that 8d's table is updated in the same pull request. When mlx-c lags MLX, as today
  (mlx-c 0.8.0 built against MLX 0.32.5), and a new operation has no C function yet, the runtime
  layer adds it: the C interface here is a superset of mlx-c's. Targets: a patch release of MLX in
  this library within 3 days, a minor release within 14 days, unless a test fails, in which case
  the pull request says what failed.
- Left out: universal binaries (Intel Macs have no MLX GPU backend); iOS and visionOS targets
  (later); a dynamic library for other languages (the C interface exists; packaging it is not
  this milestone); publishing the prebuilt archives anywhere but GitHub releases.
- The questions this milestone started with, and where they stand (the measurements are under
  "Done"). Does Metal's `newLibraryWithData:` accept MLX's library on every macOS from 14 on? On
  15, 26 and 27 it does, and what Metal checks says it should on 14; macOS 14 itself has not been
  run. Does a JIT kernel compile once per machine or once per process? Once per user and machine:
  Metal keeps both stages of the compilation on disk, and a later process finds them, with one
  exception that depends on the directory of the executable. How large are the static
  libraries? 35 MB and 1.6 MB, 9.2 MB as an archive; they stay off the crate.
- Tests. CI: the release workflow on pull requests that touch it (built, not published); a job
  that builds with `MLX_RT_PREBUILT_DIR` pointing at those archives and runs the tests; the source
  fallback when the archive's hash does not match; the tests run from a copy of the test binary in
  an empty directory, with no shader library beside it; the `otool` check; the size job. Real Mac:
  first-use compilation costs with and without JIT. Size: M.
- Done. Shader library from memory: `patches/mlx/0001-metallib-from-memory.patch` adds
  `metal::set_metallib_data` and `get_metallib_origin`, the runtime layer wraps them
  (`mlx/rt/metal.h`), and `mlx_rt::metal` reports the origin; the feature `embed-metallib` is
  on by default. Prebuilt core: `.github/workflows/release.yml`, `tools/pack_core.sh`,
  `crates/mlx-rt-sys/prebuilt.rs` and `prebuilt.txt`, the `prebuilt` feature and
  `MLX_RT_PREBUILT_DIR`. One executable and size: `examples/size`, the `size` profile,
  `tools/size_report.py`, `size-budget.toml` and the size job of CI; the job after it runs
  the same executables on every hosted macOS image. Upgrades:
  `tools/mlx_upgrade.py` and `.github/workflows/mlx-upgrade.yml`. What was learned:
  - The archive's `MANIFEST` also carries a digest of `patches/`, `runtime/` and the build
    scripts. Without it, an archive of the same version built from other patches would be
    used.
  - An archive is 9.2 MB compressed. Inside: `libmlx.a` is 35.0 MB, `libmlxc.a` with the
    runtime layer is 1.6 MB, and `mlx.metallib` is 3.8 MB with JIT on. That is under crates.io's
    limit, but the archives stay off the crate as planned: the crate would carry one build
    per feature set.
  - **`newLibraryWithData:` and the macOS versions.** Metal took the embedded library on every
    system it was given to. macOS 14 is not among them.
    - What the library is (`docs/bench/metallib/header.txt`): the prebuilt core's
      `mlx.metallib` names macOS 14.0 as its platform in its header, and each of its 410
      functions is Metal 3.1 in AIR 2.6. The build asks for no language version. The Metal
      compiler takes it from the deployment target: a library of one function built for 13.0,
      14.0, 15.0, 26.0 and 27.0 came out as Metal 3.0, 3.1, 3.2, 4.0 and 4.1. Metal 3.1 is
      the language of macOS 14 ([Metal Shading Language
      Specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf),
      1.6.10).
    - What Metal checks is the language version (`docs/bench/metallib/loads.txt`, with
      `tools/metallib_load.swift`). macOS 26.4.1 refused a library built for 27.0: "This
      library is using language version 4.1 which is not supported on this OS". It took one
      built for 26.5 (Metal 4.0), and those built for 13.0 to 26.4. A newer system takes an
      older language, and the library for 14.0 is in the oldest language a system from 14 on
      can be asked for. A core built for a later target (`MACOSX_DEPLOYMENT_TARGET=26.2`, for
      the kernels of the neural accelerators) carries Metal 4.0, which by the same check a
      system before macOS 26 would refuse; its program does not start there either.
    - Apple's documentation has `newLibraryWithData:error:` from macOS 10.11 on, for "the
      data from a precompiled Metal library"
      ([MTLDevice](https://developer.apple.com/documentation/metal/mtldevice/makelibrary(data:))).
      It does not say which systems take a library built for which target; the above is
      measured.
    - Where it ran. The core was built for 14.0 on macOS 15 with Xcode 16.4 everywhere: on
      the two Macs the archive the release workflow made, with the executables linked on
      macOS 26.4.1, and on the runners what CI's build jobs made. The test
      `tests/metallib.rs` and `examples/size`, each copied alone into an empty directory
      (`docs/bench/metallib/`):

      | macOS | Machine | Shader library from the program's bytes |
      |---|---|---|
      | 15.8.2 | GitHub-hosted runner `macos-15`: Apple M1 (Virtual), paravirtual GPU | loaded; the test and the forward pass run |
      | 26.7.2 | GitHub-hosted runner `macos-26`, the same kind of machine | loaded; the test and the forward pass run |
      | 27.0.1 | GitHub-hosted runner `xcode-27`, the same kind of machine | loaded; the test and the forward pass run |
      | 26.4.1 | Apple M3 Ultra 256 GB | loaded; the test and the forward pass run |
      | 27.0.1 | Apple M6 32 GB | loaded; the test and the forward pass run |

    - CI runs this on every pull request: the job "built for 14.0, on ..." takes what the
      build jobs made on macOS 15 and runs it on every macOS image GitHub hosts for Apple
      silicon (`macos-15`, `macos-26`, `xcode-27`). Those machines are virtual and their GPU
      is a paravirtual device, so they show what a system's Metal accepts, not what a GPU's
      driver does with it.
    - Not covered: macOS 14 on any machine. GitHub retired its `macos-14` image on 2 November
      2026 ([changelog](https://github.blog/changelog/2026-10-01-github-actions-macos-14-runner-image-retirement)),
      and no Mac with macOS 14 was at hand. Nor macOS 15 on a real GPU. That the executables
      start on macOS 14 (their `minos` is 14.0) is unrun for the same reason.
  - When no shader library can be loaded, MLX reads the errors of six attempts from an array
    it did not initialise, and one of the six is made only in a SwiftPM build: the process
    trapped (SIGTRAP) with no message. `patches/mlx/0003-metallib-load-errors-start-null.patch`
    starts the array at null, so the failure is MLX's exception with the errors it has.
  - Fat LTO internalizes Rust's builtins, so `__isPlatformVersionAtLeast`, which MLX's
    objects call behind `@available`, no longer links. `mlx-rt-sys` now passes clang's
    runtime library (`libclang_rt.osx.a`) to the final link, unbundled.
  - Size of `examples/size` (`size` profile, stripped): 17,082,400 bytes on the CI runner
    (Xcode 16.4) and 17,681,440 with Xcode 27.2. From the linker's map: MLX 74 %, the
    embedded shader library 22 %, Rust code (the example, the library, the Qwen3.5 model)
    2.7 %, mlx-c 0.6 %, and under 1 KB of the runtime layer that the program reaches. It
    links only `/usr/lib` and `/System` libraries and runs alone in an empty directory.
  - JIT against no JIT, `examples/size` on the Apple M6 32 GB: the executable is 17.7 MB
    against 168 MB (the full shader library is 154 MB). Time to the first token of the small
    model: with JIT, about 41 ms in the first run of a new executable (in a directory whose
    kernels were found; see the next entry) and about 20 ms after;
    without JIT, 165 to 372 ms in a first run and 70 ms after. On the CI runner's virtual
    GPU, with JIT: 7.2 s in the first process on a fresh machine, 0.96 s in the second.
  - **A kernel compiled at run time is compiled once per user and machine, not once per
    process**, with one exception. `crates/mlx-rt/examples/kernel_cache_bench.rs` builds a
    custom kernel whose source carries a number from the command line, so that a run can ask
    for a source the machine has never seen; `tools/kernel_cache.sh` runs it in one process
    after another; `tools/metal_stages.swift` times the two stages Metal goes through apart,
    without MLX: the source to a library (`newLibraryWithSource:`), and the library's
    function to a pipeline (`newComputePipelineStateWithFunction:`). MLX's own kernels
    compiled just in time go the same way. The first use of the kernel, ms, the range over
    three series (`docs/bench/kernel-cache/`):

    | The process that asks | Apple M6 32 GB, macOS 27.0.1 | Apple M3 Ultra 256 GB, macOS 26.4.1 |
    |---|---|---|
    | the first one, for a source new to the machine | 67–104 | 53–87 |
    | the same process, for a second new source | 35–42 | 41–43 |
    | the same process, the second call | 0.1–0.3 | 0.3–0.7 |
    | the same process, a new kernel object of the same source | 0.1–0.2 | 0.2–0.3 |
    | the next process, the same executable | 0.4 | 1.2 |
    | the same executable, one character of the source changed | 68–88 | 80–83 |
    | a copy of the executable under another name, same directory | 0.4–0.6 | 1.1–1.2 |
    | another executable with the source (a debug build), same directory | 0.4–0.7 | 0.9–1.3 |
    | a copy in another directory, its path as long as the first's | 0.3–0.6 | 0.7–1.3 |
    | a copy in a directory with a path of another length | 53–55 | 36–69 |
    | that copy once more | 0.4 | 0.8–1.3 |

    The two stages apart, ms, source to library / function to pipeline:

    | The process that asks | Apple M6, macOS 27.0.1 | Apple M3 Ultra, macOS 26.4.1 |
    |---|---|---|
    | the first one | 27–33 / 16–17 | 35–45 / 20–22 |
    | the next process | 1.7–1.9 / 1.7–1.9 | 2.0–2.3 / 2.1–2.3 |
    | a copy in a directory with a path of another length | 28–32 / 1.8–1.9 | 33–37 / 2.1–2.2 |

    - Metal keeps both stages on disk and finds them by the source: the next process pays
      about a millisecond where the first paid 53 to 104, and one changed character is a new
      kernel. The executable's name and its contents (a debug build of the same example)
      made no difference; nor did longer arguments, a larger environment or another working
      directory, tried once each on the M6.
    - The exception is the first stage. A process found the library of a source only if its
      executable lay in a directory whose path was as long as that of the executable that
      compiled it: `q/x1`, `q/x2`, `q/z1`, `r/x1` and `qq/x` shared one compilation, `q/x12`
      and `q/x1/sub` did not, in every run on both systems
      (`docs/bench/kernel-cache/directories.sh`). The pipeline was found from everywhere. Why
      the length of the path matters we do not know, and Apple documents none of this: it is
      what these two systems did, and it may change.
    - For a server: installed in one place, it compiles a kernel once per user and machine,
      whatever is restarted or rebuilt. Moved to a directory with a path of another length,
      it pays the first stage once more, a good half of the first cost, for every kernel. A
      release that changes a kernel's source compiles that kernel anew, once. Ship JIT on; 11
      measures the first request of a real model.
    - Where Metal keeps it, for a program that is not an application bundle:
      `com.apple.metal/` in the user's cache directory (`getconf DARWIN_USER_CACHE_DIR`), in
      `libraries.data` and `functions.data` with a `.list` beside each, in two
      subdirectories named by numbers. Every program of the user without a bundle identifier
      writes to the same files: they hold 388 MB of libraries on the M3 Ultra and 309 MB on
      the M6. Apple names a "system-wide shader cache that accelerates
      creating pipeline objects that have been created from previous runs of the
      application" ([Build GPU binaries with Metal, WWDC
      2020](https://developer.apple.com/videos/play/wwdc2020/10615/)), which is the second
      stage; it does not say where the cache is, and we found no statement that source
      compilation is cached too.
    - What the exception costs a whole model (`docs/bench/kernel-cache/first-token.sh`):
      `examples/size` run from a directory with a path of a length not used before took
      2.05 s to the first token of the small model on the M6 and 2.15 s on the M3 Ultra, as
      it would if every kernel MLX compiles just in time went through the first stage again
      (which stage the time went to was not measured there). Its next run took 29 and 36 ms,
      and a copy in another directory of that length 40 and 58 ms. A machine that has never
      run the program pays this and the second stage.
    - On the hosted runners (macOS 15.8.2, 26.7.2 and 27.0.1; virtual machines that had
      never run the program) the pattern is the same: 77 to 173 ms for a new source, 6 to
      18 ms in the next process, 64 to 113 ms from a directory with a path of another
      length. The first stage alone took 0.4 to 1.2 ms where it was found and 32 to 92 ms
      where it was not. The second stage timed alone says nothing there: the first pipeline
      a process makes on the paravirtual device takes 39 to 111 ms, found or not.
    - Not covered: a restart of the machine (they are shared and were not restarted for
      this). On the M3 Ultra the cache's files were made in May 2026 and the machine last
      started in October 2026, so the files outlive a restart; whether every entry does was
      not tried. Nor a system update, another user, a sandboxed program or an application
      bundle.
  - MLX upgrades: daily rather than weekly, so that the 3-day target for patch releases can
    hold. Pull requests opened with the workflow's token start no workflows of their own, so
    the upgrade workflow starts CI and the release workflow on its branch.
  - Not done here: offering the MLX patch upstream; the first GitHub release with archives,
    and the hashes it gives for `prebuilt.txt`.

### 11. Reference engine and public benchmarks

- Goals. Show, with public models and public baselines, that an engine on this library is at
  least as fast as the engines engine authors would otherwise start from, and better where the
  runtime should make it better (latency under concurrency, memory, size, start-up), with the
  thresholds fixed before the first run.
- **The engine.** `examples/serve`, outside the library like the models (`mlx-rt-models`) and its
  chat (`mlx-rt-chat`): an OpenAI-compatible local server (`/v1/chat/completions` and
  `/v1/completions` with streaming over server-sent events, `/v1/models`; usage figures in every
  response) over milestone 9's batcher, with tokenizers and chat templates from public crates.
  Models, each implemented from its public reference and checked against it as milestone 4 did:
  Qwen3.5 text (the existing example's model, made a `BatchModel`), and a Gemma 4
  mixture-of-experts checkpoint with its vision encoder, from mlx-lm and mlx-vlm, using 8b and 8c.
  Weights are the public 4-bit MLX conversions; nothing is converted by this repository.
- **The harness.** `tools/bench`, a client that drives any OpenAI-compatible server and a
  launcher that starts each server with its documented settings for concurrency, measures, and
  writes one JSON file per run and a table. Servers compared, all on the same model files, the
  same machine and the same prompts:
  - `examples/serve`;
  - mlx-lm's server (`mlx_lm.server`, with its batch generation; mlx-vlm's server for the vision
    workload), at the version the parity references use;
  - a server over mlx-swift: the Swift language-model library of the MLX project (`MLXLMCommon`, from
    mlx-swift-lm, which mlx-swift-examples builds on) behind a minimal OpenAI-compatible front end kept in `tools/bench/swift-server`, using batched
    generation if that library offers it at the time, and saying so in the report if not.
- **Workloads.** Greedy sampling; output lengths fixed by `max_tokens` with prompts that do not
  stop early, and token counts taken from the usage figures; one warm-up run; medians and 95th
  percentiles over at least 5 runs; the machine reported by chip and memory; versions of all
  three recorded.
  1. Single stream: a 512-token prompt, 256 tokens out. Decode tokens per second; prefill tokens
     per second on a 4096-token prompt.
  2. Time to first token under concurrency: three clients each sending 8192-token prompts back to
     back; a fourth sending a 64-token prompt 2 s after the one before started, or when it has
     ended if that is later, and then 0 to 1 s later at random (until the numbers after 0.4.0
     without the random wait: those came at the same point of a server's steps again and again,
     docs/bench.md). The fourth's time to first token, median and 95th percentile.
  3. Throughput: 4 and 8 clients, each with distinct 1024-token prompts and 256 tokens out.
     Total output tokens per second and the 95th percentile of time per output token.
  4. Prefix reuse: a 2048-token system prompt and a conversation of four turns; time to first
     token of turn 4 against the same prompt sent cold.
  5. Vision (Gemma 4): one image and a 64-token question; time to first token and decode speed.
  - Peak memory: the server process's largest physical footprint
    (`proc_pid_rusage`, `ri_phys_footprint`, for the process the launcher started) during
    workload 3 at 8 clients. For `examples/serve` also what its prefix cache keeps for later
    requests then (cached blocks and snapshots, bounded by `--prefix-cache`, by default a 32nd of
    the memory budget), read with the footprint, and the peak without it. Workload 3 runs after
    workloads 1 and 2 in the same server, and its prompts share no prefix: what the cache keeps
    there is what the setting allows, not what the run needs, so it is given beside the peak
    rather than in it.
  - Size: what an engine author ships: the executable for `examples/serve`; the built product
    plus its resources for the Swift server; the Python environment with its dependencies for
    mlx-lm.
  - Start-up: from launch to the first successful `/v1/models`, and to the first token of a
    one-token request, with the weights in the file cache.
- **What winning means.** First, correctness gates, without which no speed counts: greedy output
  equal to mlx-lm's for 32 tokens on the reference prompts (Qwen3.5) and to mlx-vlm's on the image
  prompts (Gemma 4), under milestone 4's rule for bfloat16 rounding. Then, against the better of
  the two other servers on each line:

  | Measure | Winning |
  |---|---|
  | Single-stream decode and prefill | at least 0.98 times (no loss beyond noise; all three run MLX's kernels) |
  | Time to first token under concurrency (2), 95th percentile | at most 0.5 times, and under 1 s |
  | Throughput at 4 clients | at least 1.0 times |
  | Throughput at 8 clients | at least 1.15 times, with time per output token at most 1.0 times |
  | Prefix reuse (4) | turn 4 at most 0.2 times its cold time, and no slower than the others |
  | Vision (5) | time to first token at most 1.0 times |
  | Peak memory (3 at 8 clients) | at most 1.0 times without what the prefix cache keeps, which is given beside it; and the KV pool within 10 % of the bytes of the tokens it holds, those of the running requests and those kept |
  | Size | at most 0.5 times the Swift server's, at most 0.1 times mlx-lm's environment |
  | Start-up to first token | at most 0.5 times mlx-lm's, at most 1.0 times the Swift server's |

  Winning is all gates and all lines, on two machines: one with a base or Pro chip and one with a
  Max or Ultra chip. A line missed is published with its number, not left out. The results go to
  `docs/bench.md` with the commands that made them.
- Left out: comparisons with engines not built on MLX (llama.cpp and others: different kernels and
  quantization formats, so a comparison measures the formats as much as the runtime); any model
  that needs weights not public; tool calling and structured output beyond what the OpenAI
  interface needs to pass through; a user interface.
- Open questions. Does a fixed-length workload favour any server through how it handles stop
  sequences? Is the mlx-swift server, written for the benchmark, representative, or is there a
  maintained one by then that should be used instead? How much do the runs vary on a machine
  with other work on it, and is 5 runs enough for the 0.98 line?
- Tests. CI on `macos-15`: `examples/serve` builds, starts with the small model of the repository
  (random weights, so outputs are checked for shape and determinism, not sense), answers every
  endpoint including streaming, and survives clients that disconnect mid-stream; the harness runs
  against it at 4 clients for a few seconds and writes a well-formed report. Real Mac: everything
  measured above, by hand, with the public weights. Size: L.
- Partly done. `examples/serve` (binary `mlx-rt-serve`): the OpenAI-compatible server on the
  batcher, with Qwen3.5 and Gemma 4 (images in chat messages, below); chat templates through
  minijinja with its Python-compatible methods, tokenizers from the `tokenizers` crate, streaming as
  server-sent events in chunked transfer encoding. `tools/bench`: the harness (`bench.py`) and the
  Swift server (`swift-server`, on mlx-swift-lm 3.33.0, which has no batched generation, so it runs
  one request at a time; on mlx-swift 0.33.1 with every package pinned exactly since 2026-12-09,
  on 0.33.0 before). CI builds the server in the size profile, copies it alone into an empty
  directory, runs every endpoint and a client that disconnects mid-stream against the small model,
  and runs the harness's smoke workload against it. The items below are in the order they were
  done; where every line stands now, against the other servers at their latest releases on both
  machines, is the last item before "Not done".
  - First machine, Apple M6 32 GB, results in `docs/bench.md`. Met: prefill (1.05 times), time to
    first token under concurrency (809 ms at the 95th percentile against 24.5 s), throughput at
    4 clients (1.03 times), start-up to the first token (0.34 times mlx-lm's, 0.73 times the
    Swift server's), size against mlx-lm's environment (0.058 times). Missed and published: decode
    (0.97 times the Swift server's), throughput at 8 clients (1.12 times, with time per output
    token 1.47 times), prefix reuse in absolute time (176 ms against 158 ms; the ratio, 0.08, is
    met), peak memory (23.1 GiB against 12.2 GiB: no memory budget was set, and the snapshots of
    cached blocks taken by allocations stayed; see below), size against the Swift server (0.74
    times; met since without MLX's CPU backend, see below). The correctness gate passes under
    milestone 4's rule; one of three answers differs at a token whose two best scores are one
    bfloat16 step apart.
  - What the first run found: `mlx-rt-sys` fixed MLX's deployment target at macOS 14.0, and MLX
    builds its kernels for the GPU's neural accelerators (M5 and later) only for 26.2 or later.
    Prefill was 304 tok/s against mlx-lm's 950 until the build honored
    `MACOSX_DEPLOYMENT_TARGET` (default still 14.0), then 1155.
  - Peak memory, after the first run: the batcher kept the snapshots of cached blocks that an
    allocation had taken (they went only once there were twice as many as blocks: 14.6 GiB of
    snapshots at the end of workload 3), and the example set no budget. Now a snapshot goes with
    its block's name; `examples/serve` counts everything in a `MemoryBudget` of the working set the
    GPU recommends (`--memory-budget`, 25.0 GiB on the first machine) and keeps at most an eighth
    of it for later requests (`--prefix-cache`, cached blocks and snapshots, least recently used
    first); the pools grow by a quarter instead of doubling. Peak footprint at 8 clients 10.41 GiB,
    from 23.07 (mlx-lm 12.44 in the same session, 0.84 times), with throughput, time per output
    token and turn 4 of workload 4 unchanged. Still missed: against the Swift server (5.96 GiB,
    one request at a time; 1.75 times), and the KV clause read against the run's tokens (the pool
    is exactly the blocks in use, but 480 of its 800 are cached prefixes of earlier requests:
    2.5 times). Throughput at 8 clients is still missed (1.09 times mlx-lm's in the same
    session, time per output token 1.43 times): a decoding sequence pays for the other prompts
    read beside it however they are cut, and steps of 150 ms instead of 300 lowered throughput
    (96.1 tok/s) without lowering the 95th percentile of time per output token (70.0 ms).
  - Peak memory, second pass: at 10.42 GiB the peak was the weights, 2.16 GiB of snapshots and
    480 blocks kept from earlier requests (within the 3.1 GiB prefix cache), and 2.64 GiB of
    MLX's cache of free buffers, which no budget counted. `examples/serve` limits MLX's cache to a
    32nd of the budget (`--mlx-cache`, 0.78 GiB on the first machine) and keeps a 32nd for later
    requests (`--prefix-cache`, was an eighth); `--snapshot-every` sets the batcher's spacing of
    snapshots (16 blocks, unchanged, measured best of those tried). Peak footprint at 8 clients
    7.16 and 7.14 GiB in two runs, from 10.42: 0.59 times mlx-lm's, met; the KV pool is the
    running requests' blocks, 1.00 times the bytes of the run's tokens, so the KV clause is met;
    throughput at 8 clients 104.0 and 103.2 tok/s (as with MLX's CPU backend; see the next item),
    time per output token and turn 4 of workload 4 unchanged. Still missed against the
    Swift server (5.96 GiB, one request at a time; 1.20 times): eight sequences' KV and state
    alone are 1.0 GiB over the weights; the lowest measured (MLX's cache and the prefix cache at
    0.39 GiB each, snapshots at prompt ends only) was 6.48 GiB, 1.09 times. One request at a time
    (`--max-sequences 1`), as the Swift server reads them, serve peaks at 5.82 GiB, 0.98 times:
    what is over it at 8 clients is the eight sequences read at once.
  - Size, after the first run: most of the executable was MLX's CPU backend (its binary, indexing
    and copy kernels for every element type), which serve never computes with. `mlx-rt-sys` and
    `mlx-rt` have a `cpu` feature, on by default, so the library's default build keeps the
    backend; without it MLX is built with `MLX_BUILD_CPU=OFF`: no CPU kernels and no default CPU
    stream, so an operation on a CPU stream is an error, and so is the Core ML bridge's conversion
    of an input to float64; safetensors files are still read, on a CPU stream the library makes per
    thread. `examples/serve` is built without it: 11,932,944 bytes against 22,700,928 with it (same
    source and toolchain), 0.38 times the Swift server's and 0.030 times mlx-lm's environment, met;
    with the backend, 0.73 and 0.057 times. Without it serve passes the correctness gate with the
    same answers as with it and gives the same greedy answers elsewhere; its benchmark lines are
    within the run-to-run spread but throughput at 8 clients, 1.2 % lower on average (101.4 and
    101.7 tok/s in its two runs against 102.4 to 103.1 in four with the backend). Measured again
    with the two builds alternating run by run, they read the same at 8 clients (100.1 to 101.4
    tok/s without the backend, 98.0 to 101.4 with it, MLX's cache limited and not): the gap was
    the order of the runs.
  - Decode: the batcher sent every decoding step to the GPU before reading the last one's tokens,
    with the KV pools among what it evaluated. An evaluation holds what it is given until it has
    run, so the next step, built meanwhile, copied each pool it wrote into instead of writing in
    place: 0.8 ms of a 32 ms step with serve's 256 blocks, 3.2 ms with 1024. A step sent ahead is
    now evaluated by its tokens and the recurrent state only. Decode 31.3 and 31.2 tok/s against
    the Swift server's 31.6 and 31.4 in one session, 0.99 times, met (main 0.96 and 0.97 times in
    the same session); the correctness gate gives the same answers. Compiling each layer's
    decoding step was tried and not kept (at most 0.1 ms a step). On Gemma 4 the same copies
    were 3.2 ms of a 31.8 ms step (60 pools): decode after an image 35.7 and 35.6 tok/s against
    mlx-vlm's 35.8 and 35.8 in one session (the machine in Low Power Mode), 1.00 and 0.99 times,
    from 0.89 times before in that session (0.85 at full power, 50.0 against 58.8). At full
    power: 57.8 and 57.0 tok/s against 58.2 and 57.9, 0.99 and 0.98 times, from 0.85 and 0.86.
  - 8 clients: the batcher read the prompts of a step shortest rest first, so of prompts that
    arrive together the first decoded while the others were read beside it, and its time per
    output token counted that reading. A step's prompt tokens are now shared evenly among the
    prompts waiting at one priority (`PromptShare::Even`, the default; a prompt whose rest is at
    most twice its share is read at once), and the Qwen3.5 example runs the prompt pieces of one
    length as one batch in its gated delta layers (the even share alone cost 5 % of the rate).
    In one session against mlx-lm's 93.0 tok/s and 47.2 ms: 107.5 tok/s, 1.16 times, met (main
    1.12 times), and 51.2 ms at the 95th percentile of time per output token, 1.08 times (main
    1.41 times), still missed: 35 of 40 streams are below mlx-lm's, and one per run, the request
    that reached the batcher first, decodes in the steps that finish the others' prompts.
    Prompts at one priority submitted within 20 ms of each other (`BatcherOptions::together`,
    `--together-ms`) are now read at one pace, the same part of each one's rest in every step, so
    that the first of them finishes reading with the others. In a later session every stream of a
    run took the same time per output token: 46.9 and 46.8 ms at the 95th percentile against
    mlx-lm's 47.9, 0.98 times, met (51.6 ms without the pacing, 1.08 times); tokens per second
    1.12 and 1.08 times (1.12 times without the pacing), short of 1.15 in that session though the
    same code met it in the first, cause not found.
  - Peak memory, third pass: with prompts read together the peak was 6.55 to 7.04 GiB in five runs
    (1.10 to 1.18 times the Swift server's): the weights, the pools (the budget counted the state
    of all 16 slots), two snapshots of the state for each of the eight prompts (0.79 GiB) and MLX's
    cache, which filled to its limit (0.78 GiB) with buffers of batch shapes no step ran again when
    the requests finished. MLX's cache is now sized by what the batcher's steps take
    (`BatcherOptions::fit_mlx_cache`, `--mlx-cache steps`, the default: 0.20 to 0.25 GiB on the
    first machine); the pools count the state slots in use; snapshots of running requests count
    against the prefix cache's limit and the budget, and `--snapshot-cache` bounds them alone;
    a prompt step reads no more than the budget's room holds (`fit_steps`; where it acted it cost
    nothing measured, and what it saves is not shown); keys and values can be kept in 8 bits
    (`--kv-bits 8`, off by default; answers change). With the defaults the peak is 6.49 to
    6.56 GiB in four runs, 1.09 to 1.10 times, still missed, with rates inside the spread of the
    base's runs. With two snapshots kept (`--snapshot-cache 0.1`) it is 5.85 to 5.93 GiB, 0.98 to
    0.99 times, and with keys and values in 8 bits as well 5.71 GiB, 0.96 times: under the Swift
    server's by an option, not by default, since fewer conversations then resume from where they
    stopped. The gate with the defaults gives the same answers as before; with 8 bits, against
    mlx-lm with the same quantization, three of three answers are equal on the first machine and
    two of three on the second (the third at the token of the bfloat16 tie, its scores not read).
    These were measured before the snapshots of generated tokens of the next item. The two
    together, as main is now, in a later session at full power with the Swift server run again
    (5.98 and 5.96 GiB): 6.86 and 6.91 GiB with the defaults, 1.15 and 1.16 times, still missed
    (main before this pass 7.33 and 7.30 GiB, 1.23 and 1.22 times); 6.24 and 6.31 GiB with
    `--snapshot-cache 0.1`, 1.04 and 1.06 times, no longer under; 5.75 and 5.74 GiB with
    `--snapshot-cache 0`, 0.96 times, and then no turn resumes a prefix (turn 4 of workload 4
    takes its cold time, 2280 ms). The largest step measured is 0.60 GiB with the snapshots of
    generated tokens, where it was 0.20 to 0.25, and MLX's cache follows it.
  - Prefix reuse: a model with state resumes only where the batcher kept a snapshot of it, and the
    fourth turn of workload 4 resumed at the third prompt's last one, before the answer, and read
    the other 132 tokens in two passes, the batcher ending a piece at the snapshot it kept inside
    it. A model can now keep its state at positions inside a piece (`BatchModel::keeps_state_inside`,
    `Span::keep`, `CacheView::keep_state`; the Qwen3.5 example does), and the batcher keeps a
    snapshot at the end of each block of a decoding sequence's generated tokens, replacing the one
    before it, so the next turn resumes after the answer: 100 tokens in one pass. Turn 4 133.4 ms
    against mlx-lm's 159.7 in one session, 0.84 times, and 0.06 times its cold time, met (main
    178.8 ms, 1.12 times); a pass of 132 tokens took 143 ms where one of 128 took 121. The cost:
    each decoding sequence holds one snapshot of its state, and the peak at 8 clients is 7.54 GiB
    against 7.04 (throughput unchanged), 1.26 times the Swift server's.
  - Main measured again on the first machine at full power, one session (610a3d3, before the
    third memory pass was merged; mlx-lm ran workload 1 only and the Swift server workload 3
    only, so the lines against them are not decided again but for start-up): decode 31.9 tok/s, prefill
    1194 tok/s (1113 and 1097 against mlx-lm's 944 and 940 in another hold, where every server's
    rate fell from run to run), the short request's first token after 688 ms at the 95th
    percentile, 75.0 tok/s at 4 clients, 107.2 tok/s at 8 clients (103.0 to 107.2 in five runs)
    with 45.2 ms of time per output token at the 95th percentile, turn 4 after 133.4 ms, 0.065
    times its cold time. Peak memory as in the third pass's item above, and main's own peak read
    7.30 to 7.33 GiB in three runs and 7.54 and 7.55 in two with the same counters, cause not
    found. Start-up to the first token: 0.62 and 0.66 s against mlx-lm's 1.27 and 1.28 s, 0.49
    and 0.52 times, at the threshold; 0.64 and 0.66 s against the Swift server's 0.36 and 0.34 s,
    1.75 and 1.96 times, missed, where the first session read 0.85 s for it and 0.73 times.
  - Second machine, Apple M3 Ultra 256 GB, results in `docs/bench.md`. Met: time to first token
    under concurrency (791 ms at the 95th percentile against 19.8 s), start-up to the first token
    (0.45 times mlx-lm's, 0.20 times the Swift server's), the prefix reuse ratio (0.07), size (the
    same executable). Missed and published: decode (0.94 times the Swift server's with the decode
    change: the batched step's paged attention and state pool, 9.56 against 7.72 ms a step for
    the single-sequence path), prefill (0.88 times mlx-lm's: its pieces were shorter than mlx-lm's; with longer steps for a
    prompt read alone, yield points that send ahead and the rule that keeps a request's first
    piece a step's, 1.00 times in a later session, met, with 1.04 times at 4 clients, met, and
    1.00 times at 8, missed, in that session), 4 and 8 clients (0.98
    and 0.93 times, time per output token 2.09 times; with the even share 1.00 times at 4
    clients and 0.98 times in time per output token, met, and 0.97 times at 8 clients, what is
    left being the prefill rate; with the pacing the time per output token is 0.83 times, at 3 %
    fewer tokens per second in one comparison, 0.96 and 0.94 times at 4 and 8 clients), prefix
    reuse in absolute time (167 against 126 ms; 157 against 126 ms with both prefix changes, one
    pass of 100 tokens taking 152 to 155 ms there), peak memory
    against the Swift server (1.75 times) and the KV clause (the pool 2.50 times the run's tokens:
    a 32nd of a 222.7 GiB budget keeps earlier requests' blocks). The correctness gate: two of three
    answers equal to mlx-lm's, the second differing at the same token as on the first machine.
  - Second machine, main measured again in one session on 2026-12-06 beside mlx-lm (main at
    65524c6, before the first-piece rule was merged; the Swift server did not run, so no line is
    read against it there): decode 117.5 tok/s against 97.9 and 97.8, 1.20 times; prefill 0.93
    times (1.00 times with the first-piece rule in that session); time to first token under
    concurrency 595 ms at the 95th percentile (mlx-lm not run on it); 4 and 8 clients 0.98 and
    0.95 times on main before the rule (1.04 and 1.00 times with it), time per output token at 8
    clients 15.7 ms against 18.8, 0.83 times, met; turn 4 after 158.5 and 157.1 ms against 126.2
    and 126.4, 1.26 and 1.24 times, missed in absolute time (0.070 times its cold time; 1.09
    times with the rule's yield points); peak at 8 clients 7.72 GiB in a server that ran
    workload 3 only, 0.60 times mlx-lm's, with the pool at 1.00 times the run's tokens, and 9.97
    GiB with the pool at 2.50 times in a server that had run workloads 1 and 2 first; start-up
    to the first token 0.48 to 0.50 times mlx-lm's. The gate as before. Main with the rule and
    the third memory pass together is not measured on that machine.
  - Gemma 4, workload 5 and its gate: `examples/gemma4` (now in `mlx-rt-models`), written from mlx-lm 0.32.2 and mlx-vlm
    0.8.3. The text model is a `BatchModel` on the paged cache (sliding-window and full layers, the
    full ones with keys that are also the values and a partial rotation, 128 experts with 8 per
    token through 8b's `moe` beside a dense MLP, the final soft cap, attention both ways over an
    image's tokens); the vision tower uses 8c's operations (patch embedding with position tables, 2D
    rotation, 3×3 pooling, the projection into the text model). Pictures are read in Rust (PNG,
    JPEG, EXIF orientation) and resized with Pillow's bicubic filter in fixed point, so the tower
    sees the numbers mlx-vlm gives it. serve picks the model by `model_type`, takes `image_url`
    parts with `data:` URLs, makes each image's embeddings on the batcher's worker and gives them to
    the request as media (blocks named by a hash of the pixels, so a repeated image reuses its
    cache). CI: the text model, the tower, a prompt with an image through the batcher, and the image
    reading against Python on small random models, and images through the server. First machine,
    checkpoint `mlx-community/gemma-4-26b-a4b-it-4bit` (15.3 GB, fits the 32 GB machine): the text
    model against mlx-lm: all three prompts pass, scores within 0.125, two of the continuations
    parting at ties. The gate against mlx-vlm: passes under milestone 4's rule, two answers equal
    and the third parting at a tie (mlx-vlm's scores of the two tokens equal). Workload 5: time to
    first token 825 ms against 807 (mlx-vlm) and 710 (the Swift server with `MLXVLM`): 1.16 times,
    missed; decode after the image 50.0 tok/s against 58.8 and 56.2. Where the time went: the
    tower's attention, 190 of its 490 ms, ran on MLX's ordinary kernel because the tower passed a
    mask of zeros and padded heads as mlx-vlm does; MLX uses its kernel for the neural
    accelerators there only without a mask. Without the mask and the padding, in one session
    with the Swift server (the machine in Low Power Mode, every server 1.6 times slower): 1185
    and 1187 ms against 1207 and 1200, 0.98 and 0.99 times, from 1.11 and 1.12 times before the
    change in that session; met there. At full power, with the decode change as well: 701.5 and
    706.3 ms against 704.2 and 705.8, 0.996 and 1.001 times, from 1.17 times before in that
    session: level with the Swift server, met in one round by 2.7 ms and missed in the other by
    0.5 ms. The tower's embeddings differ from mlx-vlm's by rounding since, and all three answers
    of the gate part from mlx-vlm's at ties (two before): it passes under milestone 4's rule.
    Workload 5 on the Apple M3 Ultra 256 GB (no mlx-vlm there, and no image gate: its server did
    not start in that machine's environment): time to first token 523.9 ms against the Swift
    server's 498.3, 1.05 times, missed (1.07 before; MLX's kernel for the neural accelerators is
    not used on that GPU); decode after the image 110.7 tok/s against 116.9, 0.95 times, from
    0.87.
  - Gemma 4, the tower's norms of queries, keys and values (81 a picture) through MLX's RMS norm
    kernel on their float32 cast instead of element-wise operations: workload 5's time to first
    token at full power 672.3 and 671.1 ms against the Swift server's 703.6 and 704.9, 0.956 and
    0.952 times, from 700.6 and 699.6 ms (0.996 and 0.992 times) before in that session. The gate
    passes under milestone 4's rule, two answers equal and the first parting at a tie.
  - Gemma 4 on the second machine, in the session of 2026-12-06 (no Swift server, and mlx-vlm
    for the gate only): the image gate ran, main's three answers equal to mlx-vlm's. The tower's
    norms gain nothing there: workload 5's time to first token 520.3 and 520.6 ms against 520.8
    and 520.9 before them. The text model's `--check` fails there against the committed
    reference (20 highest scores within 0.52 to 1.07 where 0.25 is allowed): the reference is
    mlx-lm's scores on the machine it was made on, and they differ between the two machines by
    up to 1.06. Against a reference made on that machine two prompts pass (0.04 and 0.03) and the
    Chinese one is 0.53 off, not explained.
  - The other servers at their latest releases, measured again on 2026-12-09 on both machines
    (`docs/bench.md`, "The other servers at their latest releases"): mlx-swift-lm 3.33.0 (no
    newer release; no batched generation, released or on its main branch, so the Swift server
    still runs one request at a time) on mlx-swift 0.33.1, which vendors MLX 0.32.5 where 0.33.0
    vendored 0.32.4, every package of the Swift server pinned exactly; mlx-lm 0.32.2 with mlx
    0.32.5 (no newer release of either); mlx-vlm 0.8.4 (from 0.8.3); serve at e69110b, one
    executable for both machines. The three servers in turns in one session a machine, two
    rounds or more, ratios within a round. The gates pass under milestone 4's rule with the
    answers serve gave before. First machine: met: decode (1.00 times the Swift server's),
    prefill (1.09 and 1.08 times), time to first token under concurrency (0.024 times), 4
    clients (1.11 and 1.12 times), time per output token at 8 clients (0.99 and 0.97 times),
    prefix reuse (0.77 times mlx-lm's, 0.06 of its cold time), size (0.37 times the Swift
    server's, 0.026 times mlx-lm's environment), workload 5's time to first token (0.953 and
    0.966 times the Swift server's; the image gate as before, two answers equal and the first
    parting at a tie), start-up in three rounds of four (0.24 to 0.26 times mlx-lm's, 0.08 to
    1.00 times the Swift server's); missed: tokens per second at 8 clients in one round of two
    (1.148 times, and 1.162 in the other), peak memory against the Swift server (1.27 times: its
    peak is 0.2 GiB lower than in the earlier sessions, and serve's MLX cache, sized by the
    largest step, is larger after workloads 1 and 2 in the same server), start-up in one round
    of four (0.84 s, 0.69 times mlx-lm's and 2.58 times the Swift server's). Second machine:
    met: decode (1.04 and 1.03 times the Swift server's), prefill (1.00 times mlx-lm's), time to
    first token under concurrency (0.036 and 0.031 times), 4 clients (1.03 and 1.02 times), time
    per output token at 8 clients (0.77 and 0.84 times), the prefix reuse ratio (0.066),
    workload 5's time to first token (0.98 to 0.99 times the better of mlx-vlm and the Swift
    server in four rounds, where it was 1.05 times; level with the Swift server on mlx-swift
    0.33.0 in the same holds), size (0.21 and 0.026 times), start-up (0.18 and 0.22 times
    mlx-lm's, 0.08 and 0.88 times the Swift server's); missed: tokens per second at 8 clients
    (1.00 times), turn 4 in absolute time (1.09 and 1.07 times mlx-lm's), peak memory (1.64
    times the Swift server's) and the KV clause (2.50 times the run's tokens in a server that
    ran workloads 1 and 2 first). The Swift server on mlx-swift 0.33.1 against the same sources
    on 0.33.0, alternated: on Qwen3.5 decode the same within 1 % and prefill within 4 %; on
    Gemma 4 with an image it decodes a third slower on the second machine (71 to 78 tok/s
    against 117.3 to 117.8), and not on the first (0.99 times); why was not looked into.
  - A third-party benchmark: `examples/serve` as one engine under SiliconBench's `benchmark.py`
    (arXiv 2609.19169, run unmodified; `docs/bench-siliconbench.md`), beside mlx-lm's server, on the
    second machine. What it needed, read from the script and from mlx-lm's server: the chat template
    rendered as transformers renders it (blocks trimmed, `tojson` as `json.dumps`, values as Python
    writes them, keys in the request's order) with earlier tool calls' arguments read from strings
    of JSON, without which main refused 99 of the agent split's 100 requests;
    `stream_options.include_usage`; `POST /tokenize`; `--api-key`, `--served-model-name`; status 0
    on SIGTERM. The model's tool calls stay text in `content`: the script records only `content`,
    and mlx-lm's server, which reads them out, has 51 or 52 of the agent split's 100 requests
    counted as failed for it. The prompts of both splits are mlx-lm's token for token (200 of 200).
    Answers at concurrency 1: chat 64 of 100 equal to mlx-lm's, the others parting where mlx-lm's
    scores of the two tokens are within one bfloat16 step but one (two steps); agent 28 of the 48
    mlx-lm's server sends text for, the other 20 within one step, and 48 of the other 52 equal to
    mlx-lm's `generate`. Each server against itself at 8 and 16 parts about as often. No request of
    `examples/serve` failed at any level of either split with its defaults. Chat at 1: decode 1.20
    times mlx-lm's; at 8 and 16: 1.69 and 1.86 times its output rate, first tokens 4.0 and 3.0 times
    sooner, a half and a third of its footprint. Agent: prompts are most of the work and neither
    server reads them faster for having more at once; the footprint is a half and a third of
    mlx-lm's at 8 and 16, but the time to first token at 16 is worse than mlx-lm's, 50.6 s on
    average and 156.8 s at the 99th percentile against 21.9 and 76.4 s, from the even share of a
    step's prompt tokens among 16 long prompts waiting. With the shortest rest first
    (`--prompt-share shortest`) the average is 35.7 s and the median 7.8 s, but the longest prompts
    wait behind the short ones that keep arriving: 236.1 s at the 99th percentile and one request
    past the script's limit of 300 s. A share that also bounds a prompt's wait was not tried.
  - Peak memory, fourth pass (`docs/bench.md`, "Peak memory, fourth pass"), on the first
    machine, main and the branch in turns in the same holds, six rounds. At 8 clients main's
    peak was in a step that read the eight prompts and kept snapshots of the state inside its
    piece: the batcher copied each row's state out of the batch's with gathers that nothing in
    the step read, which MLX evaluates last, so every gated delta layer's state at that place
    stayed to the end of the step (about 0.37 GiB), in some runs and not others with where the
    steps cut the prompts. The copies are now made where each part of the recurrence ends; MLX's
    cache is sized by the kind of step (decoding only, reading prompts, a prompt read alone);
    a step that keeps snapshots makes room for them first; and a step that runs no model is not
    measured. The peak at 8 clients is 6.68 to 6.83 GiB after workloads 1 and 2 where main's is
    7.16 to 7.40, and 6.56 to 6.68 GiB in a server of its own where main's is 7.00 to 7.29, with
    the same rates and the same answers: 1.15 to 1.18 and 1.13 to 1.16 times the Swift server's
    5.77 and 5.79, still missed. (Workload 2's short requests, which it sends at the end of a
    step, start a step later more often than with main; sent at any point of a step, their first
    token is main's.) Without the snapshots the prefix cache keeps, what is left (the weights, the eight
    sequences' pools, the step and what is outside MLX) is 5.94 GiB, 1.03 times: the rest is the
    prefix cache's 0.78 GiB, a 32nd of the budget, mostly snapshots of 50 MiB. A smaller share
    lowers the peak and slows turn 4 (154 and 370 ms at 0.39 and 0.2 GiB, against 123), and
    snapshots at the end of prompts only lose a shared system text's reuse; neither is a
    default. Second machine: bounded at 2 GiB where a 32nd of the budget is 7.0 GiB, the
    prefix cache lowers the peak at 8 clients by 1.66 GiB with the same rates and turn 4, and
    sixteen conversations of their own resume nothing at either, bounded by the pool's free
    blocks; a default share bounded at 2 GiB is proposed, not made.
  - Not done: a check of the text model that holds on both machines. (Workload 5 on the second
    machine against the Swift server with the tower's norms and against mlx-vlm, not done
    before, is in the item above.)

The order is the order of dependence: 9's paged kernel is written with 8a and its batched RoPE is
8c's; 11 needs 8b and 8c for its second model, 9 for every concurrent workload and 10 for its
size and start-up lines.
