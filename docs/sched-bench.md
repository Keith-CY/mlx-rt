# sched_bench: measurements for the scheduling design

The next milestone is about how GPU work of several requests and models yields. What a library above
MLX can control is when the next evaluation starts: a decode step, or one chunk of a prompt. Whether
that is enough depends on numbers that have to be measured on a real model: how long those units are,
what making them shorter costs, and what the GPU does when two threads use it at once.

`sched_bench` takes those measurements. It is a second program in the Qwen3.5 example
(`examples/qwen35/src/bin/sched_bench/`) and runs on a local copy of `mlx-community/Qwen3.5-9B-4bit`.
`m1` to `m7` and `ttft` were taken before the library had a scheduler and use the worker the way it was
then: jobs, run in the order they were submitted, which the scheduler keeps for jobs. `sched` runs the
interactive request of `ttft` through the scheduler, and `yield` does the same with yield points between
the layers of the long prompt's forward pass. This note says how to run it and what each
measurement answers. It holds no results: numbers belong to a machine and a day, and go where the
decision they support is written down.

## Running it

```sh
export MLX_RT_QWEN35_DIR=<the model directory>
cargo build --release -p qwen35
# everything, with the settings of a full run
target/release/sched_bench all --out results.jsonl --note "what else the machine was doing"
python examples/qwen35/tools/sched_report.py results.jsonl > results.md
```

`all` runs the measurements below one after the other; `m1` … `m7`, `ttft`, `sched` and `yield` run one of
them. Every
record is a line of JSON, written as soon as it is measured and appended to the file of `--out`, so a run
that is stopped keeps what it has. The first record of a run holds the settings, the system's load
averages and the text of `--note`; every measurement ends with a record of how long it took and the load
averages then. `sched_report.py` prints the records of a file as tables, medians with the 95th percentile.

Run it on a machine that is doing nothing else, and say so in the note, or say what it was doing: all of
these are timings on a shared GPU. A full run takes about 95 minutes on an M3 Ultra, most of it the
arrivals of `ttft` (about 35 minutes), of `sched` (about 20) and of `yield` (about 20).

Settings, with their defaults:

| Argument | Default | |
|---|---|---|
| `--prompt-tokens` | 16384 | Length of the long prompt, made-up English text |
| `--chunks` | 128,256,512,1024,2048 | Prefill chunk sizes of M1 and M6 |
| `--decode-steps` | 200 | Decode steps per timing |
| `--arrivals` | 30 | Short requests per configuration of `ttft` |
| `--ttft-chunks` | 0,2048,512,256 | Chunk sizes of the background prefill in `ttft`; 0 is the whole prompt as one job |
| `--sched-sizes` | t300,512 | How the scheduler cuts the background prefill in `sched`: `t300` is a target of 300 ms per chunk with chunks of 128 to 2048 tokens (the library's default), `t300:256:1024` the same between 256 and 1024 tokens, a number a fixed size |
| `--yield-sizes` | 2048,t300 | How the background prefill is cut in `yield`, written as for `--sched-sizes` |
| `--yield-calls` | 100000 | How many yield points `yield` times one after the other, at each priority, to see what one costs by itself |
| `--pair-chunk` | 2048 | Chunk size of the prefill in M3 and M4 |
| `--m7-chunk` | 256 | Chunk size of the prefill in M7 |
| `--m5-chunks` | 2048,256 | Chunk sizes of M5 |
| `--m2-ops`, `--m2-mb` | 5,10,25,100,400 | Values of the two commit thresholds in M2 |
| `--m2-chunks`, `--m2-tokens` | 2048,256 and 8192 | Chunk sizes of M2 and how much of the prompt it reads |
| `--seed` | 1 | For the prompt's text and the arrival times |
| `--model`, `--tiny` | | A model directory instead of the environment variable; or the four-layer model of the tests |

With `--tiny crates/mlx-rt-models/tests/qwen35/reference/tiny_f32.safetensors` and small sizes the whole set runs in
seconds on random token ids. That is what the test `examples/qwen35/tests/sched_bench.rs` does: it checks
that every measurement runs and writes its records, not what the numbers are.

## How the model is driven

The same in every measurement, and written out in `rig.rs`:

- A prompt is read in pieces. After a piece that is not the last, the cache's arrays are evaluated and
  nothing else, as mlx-lm's prefill loop does. The last piece also evaluates the scores and the token
  picked.
- Decoding "ahead" is the example engine's loop: the step that reads a token is started with
  `async_eval` before that token is read, so two steps overlap. Decoding "sync" builds one step,
  evaluates it and waits.
- Before anything is timed, one or two pieces of each chunk size are read into a cache that is thrown
  away: the first pass at a new length is slower than the ones after it.
- A prompt read with one chunk size is compared only with the same prompt read with the same chunk size.
  Another chunking runs kernels on other shapes and may differ in the last bits.

## The measurements

### M1: how long the units are

Decode step time, ahead and sync, after the short prompt and after the long one. Prefill of the long
prompt into an empty cache at each chunk size: tokens per second and the time of every chunk, from the
first, which finds an empty cache, to the last, which attends over the whole prompt.

Answers: how long a request waits if work yields only between evaluations, for each chunk size; and what
short chunks cost in throughput. If chunks short enough for the wait that is wanted cost little, yielding
between evaluations is enough.

### M2: how MLX cuts an evaluation into command buffers

During an evaluation MLX commits a command buffer whenever the open one holds more than a number of
kernel dispatches or more than a number of input elements (in units of 2^20, called MB in MLX), and once
at the end. The thresholds default by GPU family and can be set with `MLX_MAX_OPS_PER_BUFFER` and
`MLX_MAX_MB_PER_BUFFER`. MLX reads each from the environment the first time it is needed and keeps the
value, so a sweep takes one process per setting: `m2` starts itself again for each.

MLX has no counter of command buffers and mlx-c exposes none. The count is taken without a change to MLX:
`buffers.rs` replaces the `commit` method of the system's command buffer class, through the Objective-C
runtime, with one that counts and calls the original. It counts every command buffer the process
commits; the child processes run one worker and nothing else.

Reported per setting, for a decode step and for a prefill chunk: command buffers per evaluation, per
layer of the model, and the evaluation's time divided by the count. That last number is an average. The
buffers of one evaluation are not equally long, and their individual times are not measured: that takes
a GPU trace. MLX also commits the open buffer when more than ten are in flight, which depends on how far
the GPU is behind, so the count varies a little between identical steps.

Answers: whether a command buffer is a much shorter unit than a layer. A hook inside MLX's evaluation
loop could yield between command buffers, a forward pass that offers yield points can yield between
layers; if the two are about as fine, the hook buys nothing. And what smaller buffers cost.

### M3: two threads, two queues, no gate, then a gate

MLX gives every thread its own stream and every stream its own Metal command queue, so two workers can
commit at the same time and the driver decides what runs. The model is loaded twice, once per worker
(arrays stay on the thread that made them). One worker reads the long prompt, the other decodes: each
alone, then together, the decode loop started first and stopped a little after the prefill has ended.

Reported: decode step time alone and during the other worker's prefill, and prefill tokens per second
alone and with the decode running.

Answers: how the GPU divides time between two busy queues of one process. If a decode on its own queue
keeps a usable step time next to a prefill, several workers need no gate between them; if it stalls, they
do. What is measured is the two threads as MLX runs them, not the driver alone: MLX's limit on command
buffers in flight is one count for the whole process, so a thread can also wait inside its evaluation
for the other thread's buffers to finish. Telling the two apart takes a GPU trace.

Then the same two jobs behind a `Gate`, on a second pair of workers with the model loaded again. One worker
runs the decode loop as a task of the interactive priority, one decode step per step. The other reads the
long prompt as a background `Prefill` task in chunks of `--pair-chunk`, first without yield points and then
with one between every two layers. Each runs alone, then the decode loop starts a third of the way into the
prefill. Reported: the decode loop's first step (its prompt, including the wait for the gate) and its later
steps, alone and during the prefill; the prefill's time alone and with the decode loop, the time of its
steps and of its yield points; and whether the prefill's result is the same bits as its run alone. Behind
the gate the decode loop keeps the GPU while it has steps to run, so the prefill waits for it: the
prefill's time grows by the decode loop's.

Answers, for the gated part: whether a decode step behind a gate takes about what it takes alone, and how
long the first one waits for the prefill's current chunk or layer.

### M4: the same with thread classes

M3 with the decoding thread at the user-interactive quality-of-service class and the prefilling thread
at utility, then at background, set with `pthread_set_qos_class_self_np` (`qos.rs`). Each configuration
measures its own "alone" figures, because a lower class slows the prefilling thread's own CPU work
whether or not anything competes with it.

Answers: whether the class of the committing thread changes how the GPU is shared. Metal has no public
priority for a queue or a command buffer; this is the one related control that is public.

### M5: an evaluation at every layer boundary

The example model's forward pass can call back after each layer (`Model::hidden_with_boundaries`, which
the example's yield points go through). Here the callback evaluates what the pass has built so far, which
is what a yield point between layers does. Decode steps and prefill chunks are run both
ways, with one evaluation and with one per layer.

Reported: step and chunk time both ways, and the time of each layer, with the slowest layer of every
step or chunk. Both ways give the same scores bit for bit when the chunking is the same; the record has
a fingerprint of the scores to check it.

Answers: the upper bound of what yield points inside a forward pass cost (they would evaluate only when
something waits), and the wait they would leave: one layer of the running chunk.

### M6: memory at chunk boundaries

For each chunk size, a prefill with the allocator's peak reset before every chunk and read after it
(after `synchronize`), once as it is and once with `clear_cache` after every chunk, which is what mlx-lm
does.

Reported: the peak of a chunk over what was active before the prefill; how large the allocator's cache
of free buffers gets; what `clear_cache` takes and what the prefill's throughput is with it; what the
model and a filled KV cache hold (`memory::held`); and for the first chunks, without `synchronize`, how
long after the evaluation the counter of active memory keeps changing.

Answers: what a chunk size means for memory, whether clearing at chunk boundaries costs time, and
whether a scheduler has to wait before it reads the counters between two steps.

### M7: a decode loop that is switched away from

One worker, two requests, alternating: a decode step of A, then a prefill chunk of B. A decodes ahead
and leaves its step running across the switch; or decodes ahead and waits for the step before the
switch, which is what handing the GPU to another worker would need; or does not start ahead at all.
Against each of the two alone.

Reported: the time spent in A's steps and in B's chunks, the total against the two alone, and whether
B's result is the one of its run alone.

Answers: what the one-step-ahead loop loses when another task's step comes between its steps.

### ttft: a short request during a long prefill

The experiment the milestone is about, in its simplest form on today's `Worker`. A background prefill of
the long prompt runs on a worker; at a random point of it a short request arrives from another thread:
one job that reads the short prompt into a new cache and returns its first token. The prefill is one job
(chunk 0), which is how the example reads a prompt today, or one job per chunk, each submitted when the
one before has returned. The worker runs jobs in the order they were submitted, so a request that
arrives during a chunk runs before the next chunk: plain submission order is all the yielding there is.

Reported, per chunking: the time from the request's submission to its first token (median, 95th
percentile, largest), with the request alone as the floor; the background's time alone and with the
request; peak memory; and whether the background's token and scores are, bit for bit, those of its
undisturbed run with the same chunking. An arrival that comes after the background has ended, which
happens when the load changes during a run, is counted apart.

Answers: what an interactive request waits today, and what hand-chunking already gives, before any
scheduler exists.

### sched: the same through the scheduler

`ttft` with the library's scheduler doing the work that the order of submission did there. The long
prompt is read by a `Prefill` task at the background priority, cut as each entry of `--sched-sizes` says;
the short request is a task of one step at the interactive priority that arrives at a random point of it,
from another thread. Each chunking is run once before it is measured, so that the shapes it picks have
been seen, then once alone, then once per arrival. The prefill clears MLX's buffer cache after every
chunk, as `Prefill` does by default.

Reported, per chunking: the request alone (the floor) and, per arrival, the time from its submission to
its first token and the part of it spent waiting for its step to start; the background's time alone and
with the request, its chunk sizes and the time of each of its steps, and its peak memory; and whether its
token and scores are those of its undisturbed run. A time target picks its chunk sizes by the clock, so a
run is compared bit for bit with the undisturbed one only when it read the same chunks; the record says
how many did.

Answers: what the scheduler gives an interactive request against `ttft`'s numbers for the same machine,
and what a chunk size chosen by time costs the background against fixed sizes. The pass mark from the
design: a request's first token at the 95th percentile within the floor, one background step and one
decode step.

### yield: yield points between the layers

The library's yield points (`Cx::yield_point`) in the long prompt's forward pass, after every layer but the
last, read through `Prefill::spawn_yielding` at the background priority. A yield point evaluates what the
pass has built so far whether or not anything waits, so that the step is evaluated a layer at a time, and
lets in the steps of more urgent tasks when there are any. Three parts, the first and the last for each
entry of `--yield-sizes`:

- Nobody waiting. The prompt is read once to see the shapes, then once without yield points and once with
  them, nothing else on the worker. Reported: the time and tokens per second both ways, the time of each
  step, the time of each yield point (the evaluation of one layer, which is also what a request arriving
  then would wait), peak memory, and whether the result is the same bits both ways when the chunks are the
  same.
- One yield point by itself. A task calls `--yield-calls` yield points one after the other with an array
  that is already computed, at each priority. At the interactive priority a yield point returns at once;
  at the others it calls an evaluation, which finds nothing to do, and reads whether a task is waiting.
  Reported: nanoseconds per call.
- A request arriving. `sched`'s interactive request during the prefill with yield points, recorded the
  same way (marked `YIELD`). The request borrows the model to read it, as the prefill does, so it is let
  in at the next yield point.

Answers: what yield points cost when nobody waits, against the same chunks without them; and how long an
interactive request waits with them, against `sched`'s numbers for the same machine. With yield points the
wait should be about one layer of the running chunk instead of the rest of the chunk, so large chunks,
which keep the prompt's throughput, need not mean a long wait.

## What is not measured

- The time of individual command buffers, and how the GPU interleaves two queues below the level of an
  evaluation. Both need a GPU trace (Instruments' Metal System Trace).
- The scheduler with the load of a second model on the same worker, or with a long decode as the load.
- Other models, other chips, batches larger than one.
