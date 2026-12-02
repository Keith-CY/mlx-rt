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
     `_model_load` / `_free` / `_inputs` / `_outputs` / `_input` / `_output`, `_prepare_input`,
     `_prediction_new` / `_free` / `_set_input` / `_set_backing` / `_run` / `_start` / `_done` /
     `_output`; two functions for tests that give the addresses Core ML was given.
   - In Rust: `coreml::Model::load` (a `.mlmodelc`, or a `.mlpackage` compiled first; fixed shapes;
     Float16, Float32, Float64 and Int32), `Model::predict_now` (in a step, blocking the worker),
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
     them, from whatever thread; dropping the worker waits for that.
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
     binary. Inputs are read at the array's address and outputs are the memory Core ML was given,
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
       units; the pins of those inputs stay on the worker until then, and dropping the worker
       waits for them. The `ane_` prediction test kept a clone of its model across two predictions on
       short-lived workers and never ended; it now loads a model per prediction. A long-lived
       worker that predicts in a loop holds one prediction's inputs too many, which is harmless.
   - Next, in this order: a worker whose drop does not wait for the inputs Core ML keeps for a
     model that outlives it (#17: the pins go to the model rather than the worker, or are
     released with a copy, and a bounded wait reports what is left); IOSurface-backed Float16 buffers (`MLMultiArray(pixelBuffer:shape:)`,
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
