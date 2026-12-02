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
     `Prefill` gives bit for bit what the same chunks read by hand give, and, in pieces of 32 tokens
     or more, what the prompt read at once gives. Pieces of 16 tokens or fewer differ from the
     prompt read at once in the last bits (by up to about 1e-6 in the scores): MLX's quantized
     matrix product takes another kernel for a product of few rows. Plain products, attention and
     the gated delta recurrence gave the same bits for every split tried.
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
6. Second: zero-copy hand-over between MLX arrays and Core ML.
