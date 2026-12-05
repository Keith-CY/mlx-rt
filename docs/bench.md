# Benchmarks: an OpenAI-compatible server on mlx-rt against mlx-lm and mlx-swift

Milestone 11 of [design.md](design.md): `examples/serve` (an OpenAI-compatible local server on the
batcher of milestone 9) against the server of mlx-lm and a server over mlx-swift-lm, on the same
model files, machine and prompts. The thresholds were fixed in the design before the first run.
Every line is published, the missed ones too. The raw results are in [`bench/`](bench/), one JSON
file per server, with every run's values. serve's column is its run as it is built and set up now:
without MLX's CPU backend ([below](#size-without-mlxs-cpu-backend)) and with the memory defaults
of the [second pass](#peak-memory-second-pass-what-is-kept-and-mlxs-cache), in a later session on
the same machine as the other two; the runs of the memory sections are in
[`bench/memory/`](bench/memory/).

## Setup

- Machine: Apple M6 32 GB (a base chip), macOS 27.0.1, Xcode 27.2. Other users' programs were
  running on it (a desktop session), so small differences are within noise.
- Model: `mlx-community/Qwen3.5-9B-4bit` from Hugging Face (public; 4-bit affine, group size 64),
  the same directory for all three servers.
- Servers, each with its documented settings for concurrency, nothing tuned:

  | Server | Version | Command |
  |---|---|---|
  | serve | mlx-rt 5fd7fe6 with the size and memory changes below (MLX 0.32.5), the `size` profile without MLX's CPU backend, Xcode 26.5, Rust 1.97.1, `MACOSX_DEPLOYMENT_TARGET=26.2` (see below); earlier runs 53e44e6, Xcode 27.2, Rust 1.100.1 | `mlx-rt-serve --model <dir> --port <port>` (its defaults on this machine: memory budget 25.0 GiB, prefix cache and MLX's cache 0.78 GiB each; earlier runs 3.1 GiB of prefix cache and MLX's cache not limited) |
  | mlx-lm | mlx-lm 0.32.2, mlx 0.32.5, Python 3.12.16 | `python -m mlx_lm server --model <dir> --port <port> --decode-concurrency 32 --prompt-concurrency 8` |
  | swift | mlx-swift-lm 3.33.0, mlx-swift 0.33.0, swift-transformers 1.4.0 | `swift-server --model <dir> --port <port>` (`tools/bench/swift-server`, Release build with Xcode) |

  mlx-swift-lm 3.33.0 has no batched generation: `tools/bench/swift-server` runs one request at a
  time and queues the others. Its lines under concurrency measure that, not a weakness of MLX.
- Harness: `tools/bench/bench.py` (Python standard library and `tokenizers`), run from mlx-lm's
  environment. Greedy decoding, output lengths fixed by `max_tokens` with prompts that ask the
  model to count (checked against the usage figures), one warm-up per workload, medians and 95th
  percentiles over 5 runs (10 probes in workload 2, 20 streams per client count in workload 3).
  Prompts are text made from a word list to an exact token count, each starting with a number of
  its own so that only workload 4 shares prefixes. The workloads are described at the top of
  `bench.py`.
- Peak memory: the server process's largest `ri_phys_footprint` (`proc_pid_rusage`), sampled every
  50 ms during workload 3 at 8 clients.

Commands:

```sh
# the servers
MACOSX_DEPLOYMENT_TARGET=26.2 cargo build --profile size -p serve     # the build measured (earlier runs: --release)
python -m venv py && py/bin/pip install mlx-lm==0.32.2 tokenizers
# xcodebuild, not swift build: MLX's shaders are compiled into the bundle beside the executable
(cd tools/bench/swift-server && xcodebuild -scheme swift-server -destination platform=macOS \
   -configuration Release -derivedDataPath <dd> -skipMacroValidation build)

# correctness gate, then the runs
py/bin/python tools/bench/bench.py gate --model <dir> --out res-gate --server mlx-lm --server serve \
   --command 'serve=target/size/mlx-rt-serve --model {model} --port {port}'
py/bin/python tools/bench/bench.py run --server serve  --model <dir> --out res --runs 5 \
   --command 'target/size/mlx-rt-serve --model {model} --port {port}'
py/bin/python tools/bench/bench.py run --server mlx-lm --model <dir> --out res --runs 5
py/bin/python tools/bench/bench.py run --server swift  --model <dir> --out res --runs 5 \
   --command '<dd>/Build/Products/Release/swift-server --model {model} --port {port}'
py/bin/python tools/bench/bench.py table res
```

## Correctness gate

Greedy chat answers of 32 tokens to three prompts (`GATE_PROMPTS` in `bench.py`), against
mlx-lm's server ([`bench/gate.json`](bench/gate.json)):

- Built for macOS 14.0: all three equal.
- Built for 26.2 (the build measured below): two equal. In the third, the 10th token differs
  ("To" against "A"). At that position mlx-lm's own scores for the two are 22.75 and 22.625: one
  bfloat16 step apart, a tie within milestone 4's rule for bfloat16 rounding. The kernels for the
  neural accelerators round differently from the ordinary ones, and the two servers read the
  prompt in pieces of different shapes.

The gate passes under milestone 4's rule; it does not pass bit for bit with the 26.2 build.

## Results

| Measure | mlx-lm | serve | swift |
|---|---:|---:|---:|
| 1. decode, tok/s (median) | 30.5 | 30.3 | 31.7 |
| 1. prefill of 4096 tokens, tok/s (median) | 950 | 1098 | 1098 |
| 2. time to first token of the short request, ms (median) | 711 | 659 | 29300 |
| 2. time to first token of the short request, ms (p95) | 24489 | 872 | 30129 |
| 3. 4 clients, output tok/s (median) | 68.3 | 71.3 | 28.3 |
| 3. 4 clients, time per output token, ms (p95) | 41.0 | 48.9 | 31.8 |
| 3. 8 clients, output tok/s (median) | 91.5 | 104.0 | 28.2 |
| 3. 8 clients, time per output token, ms (p95) | 45.7 | 67.1 | 32.1 |
| 3. peak footprint at 8 clients, GiB | 12.16 | 7.16 | 5.96 |
| 4. turn 4 time to first token, ms (median) | 158 | 178 | 2400 |
| 4. the same prompt cold, ms (median) | 2490 | 2104 | 2396 |
| 4. turn 4 / cold (median) | 0.06 | 0.08 | 1.00 |
| start-up to `/v1/models`, s | 0.60 | 0.59 | 0.37 |
| start-up to the first token, s | 1.83 | 0.65 | 0.85 |
| size of what is shipped, MB | 398.3 | 11.9 | 31.0 |

Since this run, decoding steps no longer copy the KV pools: serve decodes at 31.3 and 31.2 tok/s
against the Swift server's 31.6 and 31.4 in one session, 0.99 × ([Decode](#decode-a-step-sent-ahead-copied-the-kv-pools)).
And prompts that arrive together are read together: at 8 clients serve reads 107.5 tok/s against
mlx-lm's 93.0 in one session, with a time per output token of 51.2 ms against 47.2 at the 95th
percentile ([8 clients](#8-clients-prompts-that-arrive-together-read-together)).

serve's single-stream lines vary from run to run on this machine more than the 2 % of the
threshold: its first run after the memory changes read 30.8 tok/s and 1154 tok/s, and the run of
6bdd975 30.7 and 1155 (the changes do not touch the single-stream path). In every serve run of
the second session, before the changes and after, one of the streams of workload 3 ended at 221
tokens (the model's end token) where 256 were asked for; the throughput counts the tokens that
arrived.

mlx-lm's server reset or broke some connections during workload 3 (`BrokenPipeError`,
`ConnectionResetError`, `OSError 22`, recorded in its JSON file); its throughput there counts the
tokens that arrived.

Size: serve is the executable built with the `size` profile and without MLX's CPU backend, as
`examples/serve` is built now (11,932,944 bytes with Xcode 26.5 and Rust 1.97.1; it needs no other
file and links only system libraries). Built with the library's default features, the CPU backend
in, the same source is 22,700,928 bytes with that toolchain, and the first run's build (6bdd975,
Xcode 27.2) was 22,997,376: see [Size](#size-without-mlxs-cpu-backend). swift is the
`swift-server` executable (26,270,672 bytes) plus the resource bundles beside it (4,741,266
bytes, mostly MLX's shader library); mlx-lm is the Python environment it was installed into
(398,256,009 bytes in its files, Python itself not counted).

## Against the thresholds

Each line against the better of the other two servers, as the design defines winning.

| Measure | Threshold | Measured | |
|---|---|---|---|
| Single-stream decode | ≥ 0.98 × | 31.3 and 31.2 against 31.6 and 31.4 (swift) in one session: 0.99 × in both rounds, with the change of [Decode](#decode-a-step-sent-ahead-copied-the-kv-pools) (main in the same session 0.96 × and 0.97 ×; the run in the table above 30.3 against 31.7, 0.95 ×) | met |
| Single-stream prefill | ≥ 0.98 × | 1098 against 1098 (swift): 1.00 × (second run 1087: 0.99 ×; earlier runs 1049 and 1154: 0.96 × and 1.05 ×) | met in both runs of this session |
| Time to first token under concurrency, p95 | ≤ 0.5 × and under 1 s | 872 ms against 24489 ms (mlx-lm): 0.04 × | met |
| Throughput at 4 clients | ≥ 1.0 × | 71.3 against 68.3 (mlx-lm): 1.04 × | met |
| Throughput at 8 clients | ≥ 1.15 ×, time per output token ≤ 1.0 × | Time per output token at the 95th percentile: 46.9 and 46.8 ms against 47.9 ms (mlx-lm) in one session, 0.98 ×, with [prompts submitted together read at one pace](#8-clients-prompts-that-arrive-together-read-together) (51.6 ms without it, 1.08 ×; main 66.5 ms in an earlier session, 1.41 ×; the run in the table above 67.1 against 45.7 ms, 1.47 ×). Tokens per second: 107.5 against 93.0 in one session, 1.16 ×, with prompts read together; in the later session 103.5 and 100.5 against 92.8, 1.12 × and 1.08 × (104.0 and 103.6 without the pacing, 1.12 ×; main in the first session 104.6, 1.12 ×; the run above 104.0 against 91.5, 1.14 ×) | time per output token met; tokens per second met in one session, missed in the next |
| Prefix reuse | turn 4 ≤ 0.2 × its cold time, and no slower than the others | 0.08 ×; 178 ms against 158 ms (mlx-lm) | half met: the ratio, not the absolute time |
| Vision (Gemma 4) | time to first token ≤ 1.0 × | not measured | missed |
| Peak memory | ≤ 1.0 ×, and the KV cache within 10 % of the bytes of its tokens | 7.16 GiB (second run 7.14) against 12.16 (mlx-lm; 12.44 in its second session): 0.59 ×, met; against 5.96 (swift, one request at a time): 1.20 ×, missed. Pool: 1.00 × the bytes of the run's tokens, all of its blocks held by the running requests, met | missed against swift only |
| Size | ≤ 0.5 × the Swift server's, ≤ 0.1 × mlx-lm's environment | without MLX's CPU backend, as serve is built: 11.9 MB, 0.38 × and 0.030 ×; with it (the library's default features): 22.7 MB, 0.73 × and 0.057 × (the first run's build 0.74 × and 0.058 ×) | met without the CPU backend; with it, half met |
| Start-up to first token | ≤ 0.5 × mlx-lm's, ≤ 1.0 × the Swift server's | 0.35 × and 0.77 × | met |

And on one machine only: the design asks for a base or Pro chip and a Max or Ultra chip. These are
the base-chip results; the other machine is still to be run.

What the misses come from, as far as measured:

- **Decode against swift** (0.95 × in the run above; met since): the batcher sent each decoding
  step ahead with the KV pools among what it evaluated, so the next step copied the pools instead
  of writing into them, 0.8 ms of every token with serve's pools. See
  [Decode](#decode-a-step-sent-ahead-copied-the-kv-pools).
- **8 clients** (time per output token 1.47 × in the run above, 0.98 × since; tokens per second
  1.14 × in the run above, 1.16 × in one session since and 1.08 × to 1.12 × in the next): serve
  read the prompts of a step shortest rest first, so of the eight prompts of a run, which arrive
  together, the first one read decoded while the other seven were read beside it, and its time
  per output token counted all of that reading, however it was cut (with steps of 150 ms the
  95th percentile was 70.0 ms, 67.6 at 300 ms:
  [`bench/memory/serve-step-150ms.json`](bench/memory/serve-step-150ms.json)). They are now
  shared evenly and read together, the pieces of one length batched in the gated delta layers,
  and prompts submitted within 20 ms of each other are read at one pace, so that the first of
  them finishes reading with the others. What is left is tokens per second, which the same code
  met in one session and missed in the next, cause not found. See
  [8 clients](#8-clients-prompts-that-arrive-together-read-together).
- **Peak memory against swift** (1.20 ×): the Swift server holds one request at a time, and its
  5.96 GiB are the weights and one sequence. At 8 clients serve holds the weights (4.7 GiB), the KV
  of the eight sequences (0.63 GiB for their 10,240 tokens) and their state slots (0.39 GiB), the
  snapshots of the prompts being read and MLX's buffers of the step: at most 6.39 GiB in MLX's
  arrays, plus up to 0.78 GiB of MLX's cache of free buffers. The lowest measured, with MLX's
  cache and the prefix cache at 0.39 GiB each and snapshots at the end of prompts only, was 6.48
  GiB (1.09 ×) with throughput unchanged: below 1.0 × needs eight requests in what the Swift
  server needs for one.
- **Vision**: the Gemma 4 model of the design (mixture of experts with a vision encoder) is not
  implemented yet, so workload 5 was not run.

## Peak memory: a budget and a limit on what is kept

The first run of serve peaked at 23.07 GiB at 8 clients, and a rerun of the same code (057d087)
again. What it held, read from its counters (`GET /v1/stats`, sampled by the harness): the KV pool had grown to 1024 blocks by doubling, 320
of them held by the running requests and 704 cached from earlier ones; and 14.6 GiB of snapshots
of the recurrent state (50 MiB each for this model). The snapshots were the leak: a snapshot is
kept with the name of the block it ends, and when an allocation took a cached block for another
sequence the block lost its name but its snapshot stayed, until there were twice as many
snapshots as blocks (2048 here, 100 GiB). And `examples/serve` set no memory budget.

What changed:

- A snapshot goes with its block's name, whether the block is evicted or taken by an allocation.
- `BatcherOptions::cache_limit`: the most bytes kept for later requests, cached blocks and
  snapshots together, the least recently used given back after every step. A finished sequence's
  blocks are cached from its last to its first, so an eviction shortens a cached prefix instead of
  cutting off its head. With a budget, the batcher also gives cached memory back whenever the
  budget's total is over its limit (snapshots are made without asking it).
- The pools grow by a quarter (at least what the step needs) instead of doubling, and shrink when
  the batcher is idle and the pools are more than a quarter larger than what is in them (was
  twice).
- `examples/serve` counts the weights, the pools and the snapshots in a `MemoryBudget` of the
  working set the GPU recommends (`--memory-budget <GiB>`, `off` for none; 25.0 GiB on this
  machine), which follows the system's memory pressure, and keeps at most an eighth of it for later
  requests (`--prefix-cache <GiB>`, `off` for no limit of its own; 3.1 GiB here).

The same harness, the same machine, one session: serve at 057d087 (before) and at 53e44e6 (after,
two full runs), and mlx-lm 0.32.2 for workloads 3 and 4 between them.

| Measure | serve before | serve after (run 1) | serve after (run 2) | mlx-lm |
|---|---:|---:|---:|---:|
| 3. peak footprint at 8 clients, GiB | 23.07 | 10.42 | 10.41 | 12.44 |
| 3. KV pool, blocks (held by running requests) | 1024 (320) | 800 (320) | 800 (320) | – |
| 3. largest bytes of snapshots, GiB | 14.57 | 2.16 | 2.16 | – |
| 3. largest held in the budget (weights, pools, snapshots), GiB | – | 8.42 | 8.42 | – |
| 3. largest of MLX's cache of free buffers, GiB | – | 2.64 | 2.64 | – |
| 3. 8 clients, output tok/s (median) | 102.2 | 103.2 | 103.1 | 94.6 |
| 3. 8 clients, time per output token, ms (p95) | 68.2 | 67.6 | 67.6 | 47.2 |
| 3. 4 clients, output tok/s (median) | 69.0 | 70.3 | 70.2 | 67.6 |
| 4. turn 4 time to first token, ms (median) | 177 | 176 | 175 | 159 |
| 4. turn 4 / cold (median) | 0.08 | 0.08 | 0.08 | 0.08 | 0.06 |
| 1. decode, tok/s (median) | 30.4 | 30.8 | 30.2 | – |
| 1. prefill of 4096 tokens, tok/s (median) | 1100 | 1154 | 1049 | – |
| 2. time to first token of the short request, ms (p95) | 894 | 798 | 895 | – |

Peak memory went from 23.07 to 10.41 GiB, 0.84 × mlx-lm's in the same session, with throughput,
time per output token and prefix reuse unchanged. The peak is the weights (4.7 GiB),
the pools and state slots (1.6 GiB), what is kept for later requests (up to 3.1 GiB, the
snapshots most of it) and MLX's buffers of the step being run and its cache of free ones. The
first serve run of the session (before) and the first after the changes started with the weights
not yet in the file cache: their start-up times (1.77 and 1.31 s to `/v1/models`) are left out of
the tables above; run 2 started in 0.60 s. The correctness gate gave the same answers as in the
first run ([`bench/gate.json`](bench/gate.json)).

Files: [`memory/serve-before.json`](bench/memory/serve-before.json),
[`memory/serve-run-1.json`](bench/memory/serve-run-1.json),
[`memory/serve-run-2.json`](bench/memory/serve-run-2.json),
[`memory/mlx-lm.json`](bench/memory/mlx-lm.json).

## Peak memory, second pass: what is kept, and MLX's cache

After the first pass serve peaked at 10.42 GiB at 8 clients (in every run of this session, with
MLX's CPU backend and without). At the peak its budget held 8.42 GiB: the weights (4.7 GiB), a pool
of 800 blocks of which the running requests held 320 (the other 480 were prefixes kept from
earlier workloads), and 2.16 GiB of snapshots of the state, most of the 3.1 GiB kept for later
requests. MLX's cache of free buffers, which no budget counts, reached 2.64 GiB.

What changed in `examples/serve`:

- `--mlx-cache <GiB>`: the most MLX keeps in its cache of free buffers, by default a 32nd of the
  memory budget (0.78 GiB on this machine); `off` leaves MLX's own limit.
- `--prefix-cache`: by default a 32nd of the budget (0.78 GiB here) instead of an eighth (3.1 GiB).
- `--snapshot-every <blocks|off>`: the batcher's `snapshot_every`, unchanged by default (16), for
  the sweep below.

The sweep, in the same session on the same machine, every build without MLX's CPU backend. The
sweep's build also gave MLX's cache back after a second without work; that changed nothing
measured (with no limit on the cache it read the same as the build without it: 10.41 GiB, 101.5
tok/s), and the final build leaves it out.

| Settings | peak, GiB | pool / bytes of the run's tokens | pool blocks (held) | snapshots, GiB | MLX's cache, GiB | 8 clients, tok/s | time per output token, ms (p95) | turn 4, ms (/ cold) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before: prefix cache 3.1 GiB, MLX's cache not limited (two runs) | 10.42 | 2.50 | 800 (320) | 2.16 | 2.64 | 101.4, 101.7 | 68.6, 68.7 | 176 (0.08) |
| MLX's cache 0.78 GiB | 9.00 | 2.50 | 800 (320) | 2.16 | 0.79 | 103.1 | 67.7 | 175 (0.08) |
| and prefix cache 0.78 GiB: the new defaults | 7.11 | 1.00 | 320 (320) | 0.79 | 0.78 | 103.7 | 67.3 | 178 (0.08) |
| the same, snapshots at the end of prompts only | 7.03 | 1.25 | 400 (320) | 0.54 | 0.78 | 104.2 | 68.2 | 178 (0.09) |
| prefix cache 1.56 GiB, snapshots every 64 blocks | 7.90 | 2.50 | 800 (320) | 1.03 | 0.78 | 102.9 | 69.1 | 176 (0.08) |
| prefix cache 0.39 GiB, snapshots at the end of prompts only | 6.78 | 1.00 | 320 (320) | 0.39 | 0.79 | 104.0 | 68.3 | 178 (0.09) |
| MLX's cache 0.39 GiB, the new defaults otherwise (final build) | 6.88 | 1.00 | 320 (320) | 0.79 | 0.39 | 103.0 | 67.6 | 178 (0.08) |
| MLX's cache 0.39 GiB, prefix cache 0.39 GiB, snapshots at the end of prompts only (final build) | 6.48 | 1.00 | 320 (320) | 0.39 | 0.39 | 104.2 | 68.2 | 178 (0.09) |

Limiting MLX's cache to 0.78 GiB took 1.42 GiB off the peak and cost nothing measured. The
smaller prefix cache is what makes the pool fit the running requests: what is kept for later
requests is mostly snapshots (50 MiB each), so few blocks are kept from earlier workloads, and at
the peak the pool was the 320 blocks the running requests held. With snapshots at the end of
prompts only, more of the share went to blocks, and the pool was a quarter larger than the run's
tokens again. Workload 4 found its conversation's prefix with every setting.

The new defaults against the build before them, the same session:

| Measure | before (run 1, run 2) | after, run 1 | after, run 2 |
|---|---:|---:|---:|
| 3. peak footprint at 8 clients, GiB | 10.42, 10.42 | 7.16 | 7.14 |
| 3. KV pool / bytes of the run's tokens | 2.50, 2.50 | 1.00 | 1.00 |
| 3. largest held in the budget, GiB | 8.42, 8.42 | 6.57 | 6.57 |
| 3. largest bytes of snapshots, GiB | 2.16, 2.16 | 0.79 | 0.79 |
| 3. largest of MLX's cache of free buffers, GiB | 2.64, 2.64 | 0.78 | 0.78 |
| 3. 8 clients, output tok/s (median) | 101.4, 101.7 | 104.0 | 103.2 |
| 3. 8 clients, time per output token, ms (p95) | 68.6, 68.7 | 67.1 | 67.5 |
| 3. 4 clients, output tok/s (median) | 69.6, 69.0 | 71.3 | 71.1 |
| 4. turn 4 time to first token, ms (median) | 176, 176 | 178 | 178 |
| 4. turn 4 / cold (median) | 0.08, 0.08 | 0.08 | 0.08 |
| 1. decode, tok/s (median) | 30.5, 30.3 | 30.3 | 30.3 |
| 1. prefill of 4096 tokens, tok/s (median) | 1153, 1100 | 1098 | 1087 |
| 2. time to first token of the short request, ms (p95) | 767, 917 | 872 | 896 |

The peak is 0.69 × what it was, 0.59 × mlx-lm's, and the KV clause holds: the pool is the running
requests' blocks and nothing else. Throughput at 8 clients is back to where it was with MLX's CPU
backend (102.4 to 103.1). The correctness gate gives the same answers as before
([`memory/second/gate.json`](bench/memory/second/gate.json)), and the greedy answers of the size
section are the same bytes. What it costs: 0.78 GiB kept for later requests holds at most 16
snapshots of this model's state, so a server with many conversations open keeps fewer of them
than with 3.1 GiB; `--prefix-cache` sets more.

Files: run 1 is [`serve.json`](bench/serve.json); the rest is in
[`memory/second/`](bench/memory/second/).

```sh
mlx-rt-serve --model <dir> --port <port>                                     # the new defaults
mlx-rt-serve --model <dir> --port <port> --prefix-cache 3.1 --mlx-cache off  # as before, on this machine
```

## The deployment target

The first run of serve was built with the deployment target `mlx-rt-sys` then fixed for MLX, macOS 14.0
([`bench/target-14.0/serve.json`](bench/target-14.0/serve.json)): prefill of 4096 tokens at 304
tok/s against mlx-lm's 950. MLX builds its kernels for the GPU's neural accelerators (M5 and
later) only for a target of 26.2 or later, and mlx-lm's wheels and mlx-swift have them. With
`MACOSX_DEPLOYMENT_TARGET=26.2` (honored by `mlx-rt-sys` since then), the same source reads the
prompt at 1155 tok/s. Decoding, limited by memory bandwidth, did not change (30.6 and 30.7 tok/s).

| Measure (serve) | target 14.0 | target 26.2 |
|---|---:|---:|
| 1. prefill of 4096 tokens, tok/s | 304 | 1155 |
| 2. time to first token of the short request, ms (p95) | 1396 | 809 |
| 3. 8 clients, output tok/s | 48.7 | 102.6 |
| 3. 8 clients, time per output token, ms (p95) | 139.7 | 67.4 |
| 4. the same prompt cold, ms | 7944 | 2130 |

## Size: without MLX's CPU backend

The first run's serve was 22,997,376 bytes, 0.74 × the Swift server's 31,011,938. Its linker map
shows that most of the bytes are MLX's CPU backend, which serve never computes with: every
operation of the model runs on the GPU, and MLX reads a safetensors file on a CPU stream without
a kernel. The backend's kernels for every element type are the largest objects (`binary.cpp.o`
4.28 MB, `indexing.cpp.o` 3.32 MB, `copy.cpp.o` 1.07 MB).

`mlx-rt-sys` and `mlx-rt` have a `cpu` feature now, on by default, so the library's default build
keeps the backend; without it MLX is built with `MLX_BUILD_CPU=OFF`. `examples/serve` is built
without it (`--features cpu` puts it back). The same source and toolchain (Xcode 26.5, Rust
1.97.1, the `size` profile), with the backend and without, from their linker maps
(`cargo rustc --profile size -p serve [--features cpu] --bin mlx-rt-serve -- -C
link-arg=-Wl,-map,<file>`):

| Part of the executable, bytes | with the CPU backend | without |
|---|---:|---:|
| C++ of the core (MLX, mlx-c, the runtime layer) | 14,268,690 | 3,661,582 |
| MLX's shader library, embedded | 3,802,792 | 3,802,792 |
| Rust (serve, mlx-rt, tokenizers, minijinja, the HTTP server) | 3,709,162 | 3,709,474 |
| Oniguruma (the tokenizer's regular expressions) | 472,280 | 472,280 |
| system stubs, load commands, alignment | 448,004 | 286,816 |
| **executable** | **22,700,928** | **11,932,944** |
| against the Swift server's 31,011,938 | 0.73 × | 0.38 × |
| against mlx-lm's environment, 398,256,009 | 0.057 × | 0.030 × |

The build with the library's default features (the Core ML bridge in as well, as serve was built
before, at 5fd7fe6) is 22,700,928 bytes too: serve does not call the bridge, so the linker leaves
it out.

What the build without the backend gives up, in general (the crate documentation of `mlx-rt` has
the list): MLX has no CPU kernels and no default CPU stream, so an operation on a CPU stream,
which only a program calling `mlx-rt-sys` directly can ask for, is an error; and the Core ML
bridge cannot convert an input to float64 (an input declared Float64 given as another type, or a
float64 array that is not row-contiguous). Reading safetensors files still works, on a CPU stream
the library makes per thread. What MLX computes only on the CPU (float64 arithmetic, SVD) is an
error in `mlx-rt` with the backend too, since it computes on the GPU. serve uses none of what is
lost:

- the correctness gate (`bench.py gate`, 32 greedy tokens of chat answers to three prompts) gives
  the same answers with and without the backend, and the same as serve's in the first run
  ([`bench/size/gate.json`](bench/size/gate.json)): one of three differs from mlx-lm's at the
  token whose two best scores are one bfloat16 step apart, as before;
- 96 greedy tokens to four other prompts, and the first again from the prefix cache, are the same
  bytes with and without it;
- the benchmark on the same machine (Apple M6 32 GB), in one session, both built with the `size`
  profile: four runs with the backend (5fd7fe6) and two without
  ([`bench/size/`](bench/size/)).

| Measure (serve) | with, run 1 | run 2 | run 3 | run 4 | without, run 1 | run 2 |
|---|---:|---:|---:|---:|---:|---:|
| 1. decode, tok/s (median) | 30.8 | 30.3 | 30.3 | 30.3 | 30.5 | 30.3 |
| 1. prefill of 4096 tokens, tok/s (median) | 1152 | 1095 | 1094 | 1093 | 1153 | 1100 |
| 2. time to first token of the short request, ms (p95) | 798 | 910 | 926 | 929 | 767 | 917 |
| 3. 4 clients, output tok/s (median) | 70.3 | 69.3 | 69.2 | 69.2 | 69.6 | 69.0 |
| 3. 8 clients, output tok/s (median) | 103.1 | 103.1 | 102.7 | 102.4 | 101.4 | 101.7 |
| 3. 8 clients, time per output token, ms (p95) | 67.6 | 67.6 | 67.9 | 68.2 | 68.6 | 68.7 |
| 3. peak footprint at 8 clients, GiB | 10.42 | 10.42 | 10.42 | 10.41 | 10.42 | 10.42 |
| 4. turn 4 time to first token, ms (median) | 176 | 176 | 176 | 176 | 176 | 176 |
| 4. turn 4 / cold (median) | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 |
| start-up to the first token, s | 0.62 | 0.68 | 0.67 | 0.66 | 0.65 | 0.65 |

Every line is within the spread of the runs but the two at 8 clients: there the build without
the backend read 101.4 and 101.7 tok/s against 102.4 to 103.1 (1.2 % less on average), and 68.6
and 68.7 ms of time per output token against 67.6 to 68.2. What causes it is not found: the model computes the
same, on the GPU, in both builds. It is what the size costs, as measured.

```sh
MACOSX_DEPLOYMENT_TARGET=26.2 cargo build --profile size -p serve                  # without MLX's CPU backend
MACOSX_DEPLOYMENT_TARGET=26.2 cargo build --profile size -p serve --features cpu   # with it
py/bin/python tools/bench/bench.py gate --model <dir> --out res-gate \
   --server cpu --command 'cpu=<with> --model {model} --port {port}' \
   --server nocpu --command 'nocpu=<without> --model {model} --port {port}'
```

## Decode: a step sent ahead copied the KV pools

serve decoded at 0.95 to 0.97 × the Swift server's speed in the runs above. Where the time of a
token went, measured on the same machine:

- Not in the forward pass. `decode_parts` (one decoding step of one sequence at 576 positions,
  built, evaluated and waited for, 100 times): the example's engine 31.8 ms a step, the batched
  pass over a paged cache 32.0 ms; the host builds either in 0.2 ms.
- In the batcher. `serve_bench` without HTTP: one request through the batcher decoded at
  30.0 tok/s, the example's engine at 31.5 tok/s. HTTP added nothing: serve read
  30.3 to 30.7 tok/s.

The batcher decodes one step ahead: it sends step n + 1 to the GPU, built on the tokens step n is
still computing, before it reads those tokens. It handed the attention pools to that evaluation
with the tokens. An evaluation in MLX ends with one operation that takes everything it was given
as its inputs, and a command buffer keeps the buffers of its operations' inputs until it has run:
the pools stayed held until step n had run to its end. Step n + 1 is built and sent meanwhile
(MLX lets ten command buffers wait for the GPU, so most of a step is sent while the last one
runs), and it writes its keys and values into each pool with a scatter, which writes in place
only into an array that nothing else holds. It found the pools held and copied each one whole.
The copy grows with the pools, not with what is in them, and serve starts with pools of 256
blocks.

`decode_parts --pool <blocks>` now measures steps sent ahead the way the batcher sends them:

| Pool, blocks | engine, waited for | engine, sent ahead | batched, waited for | batched, sent ahead with the pools (before) | without them (after) |
|---|---:|---:|---:|---:|---:|
| 33 (what the steps need) | 31.76 ms | 31.31 ms | 31.98 ms | 31.75 ms | 31.66 ms |
| 256 (serve's pools at the start) | 31.80 ms | 31.35 ms | 31.97 ms | 32.63 ms | 31.69 ms |
| 1024 | 32.13 ms | 31.42 ms | 32.24 ms | 35.48 ms | 32.04 ms |
| 256, the build of this change, in the session below | 31.79 ms | 31.56 ms | 31.95 ms | 32.79 ms | 31.77 ms |

The first three rows are from an earlier build of the same day with the same code on these paths
([`decode/decode_parts-earlier-build.txt`](bench/decode/decode_parts-earlier-build.txt); its
rows of compiled layers are the experiment below). Waited for, the step does not depend on the
pools' size; sent ahead with the pools, it takes 0.8 ms more at 256 blocks and 3.2 ms more at
1024; sent ahead without them, it is within 0.1 ms of the small pools at 256 blocks.

What changed: a step sent ahead is evaluated by its tokens and the recurrent state only
(`PagedCache::state_arrays`). The pools are computed with the tokens anyway: every attention layer
reads the pool it has just written.

Workload 1 in one session, serve at main (2051f2e) and with the change, and the Swift server,
alternated, two runs each:

| Measure | main, run 1 | run 2 | with the change, run 1 | run 2 | swift, run 1 | run 2 |
|---|---:|---:|---:|---:|---:|---:|
| 1. decode, tok/s (median) | 30.4 | 30.3 | 31.3 | 31.2 | 31.6 | 31.4 |
| 1. decode, against swift's run of the same round | 0.96 × | 0.97 × | 0.99 × | 0.99 × | – | – |
| 1. prefill of 4096 tokens, tok/s (median) | 1154 | 1074 | 1122 | 1069 | 1092 | 1056 |

Decode is 0.99 × the Swift server's (main 0.96 and 0.97 × in the same session): met. Prefill
moves with the round, for all three servers alike (the change is in decoding steps only). The
correctness gate gives the same answers as main's, and the same one of three differs from
mlx-lm's at the token whose two best scores are one bfloat16 step apart
([`decode/gate.json`](bench/decode/gate.json)).

Tried and not kept: compiling each layer's decoding step with MLX's compile (as mlx-swift-lm does
for its Qwen3.5 layers), the paged attention left outside. At most 0.1 ms a step (31.86 against
31.98 ms waited for, 31.65 against 31.66 sent ahead) and the same decode speed in serve (31.27
and 31.21 tok/s against 31.25 and 31.27 without it, in an earlier session of the same day): not
worth its code.

Files: [`decode/`](bench/decode/).

```sh
decode_parts <dir> --pool 256    # cargo build --profile size -p qwen35 --bin decode_parts
serve_bench <dir> throughput
```

## 8 clients: prompts that arrive together, read together

Workload 3 sends eight prompts of 1024 tokens at once and asks each for 256 tokens. Its line has
two clauses, measured apart below: tokens per second against mlx-lm (≥ 1.15 ×), and the 95th
percentile of the time per output token (≤ 1.0 ×).

**Time per output token.** serve read the prompts of a step shortest rest first, each with all
the tokens it could take. Of eight prompts that arrive together, the first was read whole in
the first steps and decoded while the other seven were read beside it, in steps of about 300 ms;
the second likewise, and so on. A request's time per output token counted the reading of every
prompt behind it. In the runs at main below, the 40 streams at 8 clients spread from 45.4 ms
(the last prompt read, which decodes with nothing else to read) to 67.0 ms (the first), eight
levels, one per place in the order. mlx-lm reads the eight as one batch before any of them
decodes: 45.6 to 47.3 ms.

The change: a step's prompt tokens are shared evenly among the prompts waiting at one priority
(`PromptShare::Even`, now the default; `--prompt-share shortest` for the former order). A prompt
whose rest is at most twice its share is read to its end at once, and what it does not take goes
to the others, so a short request is not held behind long ones (workload 2's probe). Prompts that
arrive together are read together, finish together and decode together.

**Tokens per second.** Read evenly, eight prompts are eight short pieces in every step, and the
gated delta layers ran each piece on its own: eight calls of the layer's convolution and
recurrence where one batch does. With the even share alone, the 8 clients' rate fell from 106.7
to 101.3 tok/s: the decoding that went along with the reading is gone, and the reading took
longer. The Qwen3.5 example now runs the prompt pieces of one length that follow each other in a
step as one batch in those layers. With both, the eight prompts are read sooner than shortest
first read its last one, and the rate rises.

One session, the same machine, workloads 2 to 4, five runs each; main (2051f2e), main with the
change of [Decode](#decode-a-step-sent-ahead-copied-the-kv-pools) (the base of this one), the even
share alone, the even share with the pieces batched (this change), and mlx-lm:

| Measure | main | decode change | even share | even share, batched | mlx-lm |
|---|---:|---:|---:|---:|---:|
| 2. time to first token of the short request, ms (median) | 788 | 713 | 753 | 806 | 712 |
| 2. time to first token of the short request, ms (p95) | 900 | 827 | 847 | 888 | 25033 |
| 3. 4 clients, output tok/s (median) | 70.6 | 73.3 | 73.1 | 73.1 | 67.3 |
| 3. 4 clients, time per output token, ms (p95) | 50.1 | 47.7 | 41.3 | 41.6 | 41.4 |
| 3. 8 clients, output tok/s (median) | 104.6 | 106.7 | 101.3 | 107.5 | 93.0 |
| 3. 8 clients, time per output token, ms (median) | 56.3 | 55.0 | 45.4 | 45.4 | 46.7 |
| 3. 8 clients, time per output token, ms (p95) | 66.5 | 65.3 | 51.3 | 51.2 | 47.2 |
| 3. peak footprint at 8 clients, GiB | 7.13 | 7.15 | 7.06 | 7.04 | 12.44 |
| 4. turn 4 time to first token, ms (median) | 177 | 177 | 177 | 177 | 160 |

Each clause against mlx-lm in the same session:

| Clause | main | decode change | this change |
|---|---:|---:|---:|
| 8 clients, tok/s (≥ 1.15 ×) | 1.12 × | 1.15 × (1.147) | 1.16 × (1.156) |
| 8 clients, time per output token, p95 (≤ 1.0 ×) | 1.41 × | 1.38 × | 1.08 × |

Tokens per second at 8 clients is met with this change, by a small margin (the five runs read
105.7 to 108.1 tok/s). The time per output token is down from 65.3 to 51.2 ms at the 95th
percentile and is still missed: 35 of the 40 streams took 45.4 to 46.2 ms, below mlx-lm's 45.6
to 47.3, and one stream of each run took 47.8 to 51.9 ms. That one is the request that reached
the batcher first: the batcher starts a step as soon as a request comes, so the first request's
first piece is read before the other seven arrive; it stays a piece ahead, finishes reading a
step or two before them and decodes in the steps that finish theirs. At 4 clients the time per
output token is 1.00 × mlx-lm's (41.6 against 41.4 ms).

**The request that comes first.** Waiting a moment for the requests that arrive with the first
would cost that moment to every request that comes alone (workload 4's turns, workload 2's short
request). Instead, prompts at one priority submitted within 20 ms of each other
(`BatcherOptions::together`, `--together-ms`), and at most two steps' tokens apart, are read at
one pace: in every step each takes the same part of its rest, the number of steps set from their
rests and their part of the step's budget, so they finish reading in the same step and start
decoding together. The first request still has its first piece read alone; it is then read more
slowly than the others until they finish together. A request that comes alone is read as before.

A later session, the same machine, workload 3 five runs each: the same build with
`--together-ms 20` (the default) and `--together-ms 0` (as before) in turn, and mlx-lm:

| Measure | at one pace, two runs | as before, two runs | mlx-lm |
|---|---:|---:|---:|
| 3. 4 clients, output tok/s (median) | 73.1, 70.6 | 70.5, 54.1 \* | 65.3 |
| 3. 4 clients, time per output token, ms (p95) | 40.6, 42.3 | 44.8, 62.7 \* | 43.0 |
| 3. 8 clients, output tok/s (median) | 103.5, 100.5 | 104.0, 103.6 | 92.8 |
| 3. 8 clients, time per output token, ms (median) | 46.2, 46.6 | 46.5, 46.7 | 47.8 |
| 3. 8 clients, time per output token, ms (p95) | 46.9, 46.8 | 51.6, 70.2 \* | 47.9 |
| 3. 8 clients, the slowest stream of a run, ms | 46.1 to 46.9 | 49.3 to 52.2 \* | 47.8 to 47.9 |
| 3. peak footprint at 8 clients, GiB | 6.78, 7.04 | 7.04, 7.13 | 12.43 |

\* The second run as before was slowed by a file copy to the machine during its last three runs
at 4 clients (48.7 to 54.1 tok/s, the first two 73.2 and 71.3) and its first run at 8 clients
(70.1 tok/s, every stream above 69 ms); its other runs at 8 clients read as the first run's.

With the pacing every stream of a run takes the same time per output token, to 0.1 ms: the
95th percentile is 46.9 and 46.8 ms against mlx-lm's 47.9, 0.98 ×, met (as before 51.6 ms,
1.08 ×, the slowest stream of each run 49.3 to 52.2 ms). Workload 2's short request, which comes
alone, is read at once: 538 ms at the median and 796 ms at the 95th percentile in a run with the
pacing.

Tokens per second at 8 clients is short of 1.15 × in this session with either setting: 1.12 ×
and 1.08 × at one pace, 1.12 × as before. The same code as before read 107.5 tok/s in the
session above and 104.0 and 103.6 in this one, with mlx-lm at 93.0 and 92.8: the threshold lies
between the two sessions, and what moved serve's rate between them is not found.

**The pacing on a second machine.** Apple M3 Ultra 256 GB (macOS 26.4.1; the same binary, model
files, harness and mlx-lm 0.32.2), one session with no other GPU work on the machine, workload 3,
five runs each, in this order: `--together-ms 20`, `--together-ms 0`, mlx-lm; one run of each
setting, not alternated:

| Measure | at one pace | as before | mlx-lm |
|---|---:|---:|---:|
| 3. 4 clients, output tok/s (median) | 127.7 | 131.5 | 133.6 |
| 3. 4 clients, time per output token, ms (p95) | 14.6 | 16.5 | 16.9 |
| 3. 8 clients, output tok/s (median) | 165.5 | 170.7 | 175.3 |
| 3. 8 clients, time per output token, ms (median) | 16.0 | 16.1 | 18.8 |
| 3. 8 clients, time per output token, ms (p95) | 16.1 | 19.9 | 19.4 |
| 3. 8 clients, the slowest stream of a run, ms | 16.0 to 16.1 | 19.6 to 24.0 | 18.7 to 19.4 |
| 3. peak footprint at 8 clients, GiB | 7.57 | 7.89 | 13.94 |

There too every stream of a run takes the same time per output token with the pacing, to 0.1 ms:
16.1 ms at the 95th percentile against mlx-lm's 19.4, 0.83 ×, met; as
before one stream of each run took 19.6 to 24.0 ms, and the 95th percentile was 19.9 ms, 1.03 ×.
The pacing cost tokens per second in this session: 165.5 against 170.7 tok/s at 8 clients (0.94 ×
and 0.97 × mlx-lm's) and 127.7 against 131.5 at 4 clients (0.96 × and 0.98 ×), 3 % each; on the
first machine the two settings read the same within their runs. The two settings ran once each,
one after the other, so the 3 % is one comparison, and where it goes is not measured. Both
throughput clauses are missed on this machine with either setting.

Without HTTP (`serve_bench`, the same kind of prompts through the batcher alone):

| Requests | main | decode change | even share | even share, batched |
|---|---|---|---|---|
| 8: first token (median, largest) | 2651, 3928 ms | 2668, 3951 ms | 4458, 4458 ms | 3571, 3571 ms |
| 8: generated tok/s | 105.7 | 107.2 | 100.0 | 110.4 |
| 16: first token (median, largest) | 5010, 8688 ms | 5031, 8718 ms | 10280, 10374 ms | 7556, 7648 ms |
| 16: generated tok/s | 132.7 | 134.0 | 120.2 | 143.1 |

What the even share costs: of prompts that arrive together, the median first token comes later
(each comes when the last one's does), 2.7 against 3.6 s at 8 requests and 5.0 against 7.6 s at
16; the largest comes sooner. Workload 2's short request is still read at once (888 ms at the 95th
percentile, 827 to 900 ms in the other runs of serve).

The correctness gate sends one request at a time, which this change does not touch. The batcher's
tests check the even share and the order it replaces, and the Qwen3.5 example's batched tests
check that every request gets the tokens it gets alone, with prompts read together in pieces of
one length.

Files: [`clients-8/`](bench/clients-8/); the second machine's in [`m3-ultra/`](bench/m3-ultra/)
(`pacing-20.json`, `pacing-0.json`, `pacing-mlx-lm.json`).

```sh
mlx-rt-serve --model <dir> --port <port>                          # the even share (the default)
mlx-rt-serve --model <dir> --port <port> --prompt-share shortest  # the shortest rest first
mlx-rt-serve --model <dir> --port <port> --together-ms 0          # prompts submitted together not paced
serve_bench <dir> throughput    # cargo build --profile size -p qwen35 --bin serve_bench
```

## Prefill: the size of the pieces a prompt is read in

On the second machine (Apple M3 Ultra 256 GB, no neural accelerators in its GPU; macOS 26.4.1,
the same model files, harness and versions as on the first) serve read workload 1's prompt of
4096 tokens at 1043 tok/s where mlx-lm read 1179: 0.88 ×, against a threshold of 0.98 ×.

**Where the time goes.** `prefill_parts` (the Qwen3.5 example) reads the same prompt along the
example's own paths and times the layers; `prefill_parts.py` does the same in mlx-lm. On the M3
Ultra, median of three runs ([`parts-mlx-rt.txt`](bench/prefill/m3-ultra/parts-mlx-rt.txt),
[`parts-mlx-lm.txt`](bench/prefill/m3-ultra/parts-mlx-lm.txt)):

| 8192 tokens read in pieces of | 2048 | 512 | 256 |
|---|---:|---:|---:|
| mlx-lm, tok/s | 1200 | 1156 | 1083 |
| the example's engine (one sequence, no batcher), tok/s | 1194 | 1156 | 1085 |
| the batched path, evaluated once per piece, tok/s | 1194 | 1155 | 1085 |
| the batched path, evaluated at every layer (serve's yield points), tok/s | 1181 | 1122 | 1039 |
| the batched path, sent to the GPU at every layer and not waited for, tok/s | 1194 | 1155 | 1099 |
| the last piece, mlx-lm: 24 recurrent mixers + 8 attention mixers + 32 MLPs, ms | 434 + 268 + 1155 | 120 + 78 + 302 | 69 + 47 + 161 |
| the last piece, the batched path, ms | 437 + 269 + 1149 | 124 + 76 + 304 | 70 + 42 + 161 |

Piece for piece the two libraries read at the same rate, layer by layer: nothing in the gated
delta layers, the attention or the MLPs is slower. What differs is the size of the pieces. mlx-lm
reads 2048 tokens at a time. serve's batcher aims a step at 300 ms, about 330 tokens here, and
ended a piece at every snapshot of the state (every 512 positions), and each layer boundary of a
piece is a yield point that evaluated what was built. One request through the batcher alone, 8192
tokens: 1002 tok/s with the defaults, 1157 with steps of 1000 ms and snapshots at the prompt's end
only, 1185 in pieces of 2048. The same through serve, workload 1 in two rounds with mlx-lm in
turn ([`settings-*.json`](bench/prefill/m3-ultra/)): 1043 and 1042 tok/s with the defaults, 1090
and 1090 with `--snapshot-every off`, 1101 and 1100 with `--step-ms 1000`, 1162 and 1162 with
both, mlx-lm 1178 and 1179.

Shorter pieces are not slower everywhere. On the first machine (Apple M6 32 GB) both libraries
read fastest in pieces of about 512 tokens: of 8192 tokens mlx-lm reads 1012 tok/s in pieces of
2048 and 1095 in pieces of 512, the example's engine 1065 in pieces of 2048 and 1121 in pieces
of 1024; of a 2048-token prompt the engine reads 1004 in one piece, 1088 in pieces of 1024, 1152
in pieces of 512 and 1149 in pieces of 256
([`m6/parts-mlx-rt.txt`](bench/prefill/m6/parts-mlx-rt.txt),
[`m6/parts-mlx-lm.txt`](bench/prefill/m6/parts-mlx-lm.txt)). The whole-prompt rows of the first
file are those read at full power with nothing else on the machine; its layer rows and the
batcher's are from an earlier session, during whose first minutes another session copied a file
to the machine over the network. There the 32 MLPs take 1246 ms for a piece of 2048 tokens and
284 ms for one of 512, 10 % more per token; on the M3 Ultra 1149 and 304 ms, 5 % less.

**What changed.**

- *Snapshots inside a piece.* A model that gives its state at positions inside a piece
  (`BatchModel::state_at_marks`, `Batch::marks`, `CacheView::set_state_at`) is asked for it
  there, and the batcher no longer ends a piece at a snapshot. The Qwen3.5 example runs the
  gated delta recurrence from one mark to the next and gives the memory and the convolution's
  window at each; everything else is computed over the whole piece.
- *Longer steps for a prompt read alone* (`BatcherOptions::alone`, off by default in the
  library; `--alone-step-ms`, 1000 by default in serve, 0 for none). While one request is all
  the batcher has and it is reading its prompt, nobody decodes beside it, and the length of a
  step is only what a request that comes during it waits before its own prompt is looked at. A
  request's first piece is a step of the usual size all the same: of requests that arrive
  together the first is alone for a moment, and a long first piece would put it too far ahead to
  be read at the others' pace (see
  [8 clients](#8-clients-prompts-that-arrive-together-read-together)).
- *Yield points send ahead.* A yield point evaluated what the step had built up to it. It now
  sends that to the GPU without waiting, and waits for what the yield point before it sent, so
  the host builds the next layer while the GPU computes this one; when a more urgent task is
  waiting it evaluates all of it before letting the task in, as before.

**Second machine, measured.** Builds: the base (the head of the change of
[8 clients](#8-clients-prompts-that-arrive-together-read-together)); snapshots inside a piece
(`--alone-step-ms 0`); with lone steps of 1000 ms; with yield points sending ahead as well. None
of them has the first-piece rule yet: see below. One session, workload 1, five runs, two rounds
with the servers in turn ([`w1-*.json`](bench/prefill/m3-ultra/)):

| Measure | base | snapshots inside | + lone steps | + sent ahead | mlx-lm |
|---|---:|---:|---:|---:|---:|
| 1. prefill of 4096 tokens, tok/s (median), two rounds | 1043, 1043 | 1090, 1090 | 1169, 1168 | 1195, 1195 | 1179, 1179 |
| against mlx-lm | 0.88 × | 0.92 × | 0.99 × | 1.01 × | |
| 1. decode, tok/s (median) | 110.6, 110.7 | 110.6, 110.5 | 110.6, 110.6 | 110.5, 110.6 | 98.0, 97.9 |

The five runs of a round lie within 9 tok/s of their median for every serve build (mlx-lm 1171
to 1184). Workloads 2 to 4 in the session before it, five runs, two rounds in turn
([`w234-*.json`](bench/prefill/m3-ultra/), [`w3-mlx-lm-*.json`](bench/prefill/m3-ultra/)):

| Measure | base | + lone steps | + sent ahead | mlx-lm |
|---|---:|---:|---:|---:|
| 2. time to first token of the short request, ms (median) | 797, 802 | 528, 528 | 509, 490 | |
| 2. time to first token of the short request, ms (p95) | 945, 965 | 574, 572 | 522, 615 | |
| 2. time to first token of the long requests, s (median) | 27.0, 26.9 | 26.1, 26.1 | 24.7, 24.6 | |
| 3. 4 clients, output tok/s (median) | 128.0, 127.9 | 129.1, 129.2 | 132.3, 132.5 | 133.4, 133.5 |
| 3. 4 clients, time per output token, ms (p95) | 14.8, 14.8 | **27.0, 27.0** | **26.3, 26.3** | 16.9, 16.9 |
| 3. 8 clients, output tok/s (median) | 164.3, 165.9 | 163.1, 163.1 | 168.9, 168.9 | 175.8, 178.2 |
| 3. 8 clients, time per output token, ms (median) | 16.0, 16.0 | 16.1, 16.0 | 16.0, 16.0 | 18.8, 18.7 |
| 3. 8 clients, time per output token, ms (p95) | 16.0, 16.0 | **43.9, 43.9** | **42.3, 42.3** | 20.6, 18.7 |
| 3. peak footprint at 8 clients, GiB | 9.27, 9.26 | 10.28, 10.28 | 9.92, 10.41 | 14.09, 12.84 |
| 4. turn 4 time to first token, ms (median) | 167, 168 | 175, 175 | 161, 162 | |
| 4. cold time to first token, ms (median) | 2354, 2348 | 2157, 2158 | 2089, 2088 | |

The time per output token at the 95th percentile rose from 16.0 to 42.3 ms at 8 clients, with
the median unchanged: one stream of each run. The first of the eight requests is alone when its
first step is planned, so that step was a lone step and read its whole prompt of 1024 tokens;
the others came too far behind to be read at its pace, and it decoded while they were read. That
is what the first-piece rule above is for, added after these runs. The M3 Ultra has not run the
build with the rule: its workloads 2 to 4 are to be repeated, and until then the bold figures
stand for the build before it. MLX's cache of free buffers grew from 0.78 to 1.32 GiB with the
longer pieces (its limit on this machine is 7.0 GiB), which is the rise of the peak.

**First machine, measured.** Apple M6 32 GB at full power, each session one hold of the machine
with nothing else on its GPU; the base there is the 8 clients change before its pacing commit,
and "first piece" is this change with the rule. Workload 1, five runs, prefill of 4096 tokens,
tok/s (median) ([`m6/w1-*.json`](bench/prefill/m6/)):

| Round | base | snapshots inside | + lone steps | + sent ahead | first piece | lone steps of 500 ms | mlx-lm |
|---|---:|---:|---:|---:|---:|---:|---:|
| a1 | 1155 | 1192 | 1152 | 1159 | | 1185 | 975 |
| a2 | 1091 | 1110 | 1092 | 1113 | | 1129 | 962 |
| b | 1154 | 1179 | | 1110 | 1104 | 1117 | |

Snapshots inside a piece read 2 to 3 % more than the base in every round. Lone steps of 1000 ms,
about 1100 tokens a piece here, give that back and more: level with the base in rounds a1 and
a2, 4 % under it in round b, as the pieces of 1024 tokens of the profile are slower than those
of 512. The column of 500 ms is the build with yield points sending ahead in rounds a1 and a2
and the one with the rule in round b.

The rounds are given apart and not averaged, because in many arms the five runs fall from the
first to the last: in a2 every arm (the base 1153 to 1069), in b every arm but the base (the
base 1155 to 1152, first piece 1180 to 1088), in a1 the two arms with yield points sending ahead
(1173 to 1139, and 1236 to 1155 at 500 ms) while the other three are steady within 8 tok/s. The
cause is not found. During round a1, after its base arm, another session copied about 2 MB to
the machine over the network; the fall is there in the later rounds too, so it is not put down
to the copy. The decode of one arm of a2 (lone steps) was disturbed, 24.3 tok/s; decode is 31.0
to 31.7 tok/s in every other arm.

Workloads 2 to 4, five runs, two rounds in turn, and workload 3 of the build before the rule
once ([`m6/w234-*.json`](bench/prefill/m6/), [`m6/w3-sent.json`](bench/prefill/m6/w3-sent.json)):

| Measure | base | first piece | before the rule |
|---|---:|---:|---:|
| 2. time to first token of the short request, ms (median) | 755, 764 | 289, 477 | |
| 2. time to first token of the short request, ms (p95) | 892, 859 | 601, 570 | |
| 2. time to first token of the long requests, s (median) | 27.3, 26.9 | 25.3, 25.5 | |
| 3. 4 clients, output tok/s (median) | 73.6, 73.5 | 74.2, 74.1 | 72.9 |
| 3. 4 clients, time per output token, ms (p95) | 41.2, 41.3 | 40.7, 40.8 | 50.3 |
| 3. 8 clients, output tok/s (median) | 108.6, 107.9 | 108.7, 108.4 | 104.1 |
| 3. 8 clients, time per output token, ms (p95) | 50.9, 51.0 | 45.4, 45.6 | 69.1 |
| 3. peak footprint at 8 clients, GiB | 7.04, 7.04 | 7.04, 7.04 | 7.06 |
| 4. turn 4 time to first token, ms (median) | 177, 178 | 154, 154 | |
| 4. cold time to first token, ms (median) | 2102, 2108 | 2139, 2147 | |

With the rule the eight streams take the same time per output token again (45.4 and 45.6 ms at
the 95th percentile, as the pacing gives without lone steps; the base here has no pacing yet,
which is its 51 ms); without it, 69.1 ms. Turn 4's first token comes after 154 ms against 177. The
cold prompt of workload 4 is 2 % slower, the lone steps' cost on this machine.

Earlier the same day the machine was in Low Power Mode (about 1.6 times slower; not comparable
with anything else here), and workload 1 ran in two rounds in turn
([`m6/low-power-w1-*.json`](bench/prefill/m6/)): base 578 and 576 tok/s, snapshots inside 579
and 581, with lone steps 614 and 614, with yield points sending ahead 618 and 616. A step of
300 ms is about 175 tokens there and one of 1000 ms about 600, near the size the machine reads
fastest.

**The default.** Lone steps of 1000 ms are worth 7 % on the M3 Ultra, where they bring prefill
from 0.92 × to 1.01 × of mlx-lm's with the yield points, and cost 0 to 4 % against the base on
the M6 at full power, where prefill stays 1.13 × to 1.19 × of mlx-lm's of the same rounds. serve
keeps them on. A time is the wrong measure for the first machine, which wants pieces of about
512 tokens whatever they take: see the open questions.

**Correctness.** The gate gives the same answers as before on both machines: on the M3 Ultra two
of three equal to mlx-lm's and the third differing at its 10th token, as the base's there, for
the builds with lone steps and with yield points sending ahead
([`m3-ultra/gate-lone.json`](bench/prefill/m3-ultra/gate-lone.json),
[`gate-sent.json`](bench/prefill/m3-ultra/gate-sent.json)); on the M6 the same answers as
[`bench/gate.json`](bench/gate.json) for the build with the first-piece rule
([`m6/gate.json`](bench/prefill/m6/gate.json)). The batcher's tests check the snapshots inside a
piece and that a prefix resumes at one, the lone steps, and that requests submitted together
still finish together with lone steps on; the Qwen3.5 example's tests check that snapshots
inside a piece resume like those at its end and that a prompt read with yield points gives the
bits it gives without. All of them pass on the M3 Ultra. On the M6, nine of the batcher's twenty
tests gave tokens off by one or two with the test model that sums in float32, among them tests
this change does not reach; they were not run on the base there in this work.

```sh
mlx-rt-serve --model <dir> --port <port>                      # lone steps of 1000 ms (the default)
mlx-rt-serve --model <dir> --port <port> --alone-step-ms 0    # a prompt alone read in steps of --step-ms
prefill_parts <dir> --tokens 2048,8192 --chunks 2048,512,256 --runs 3   # cargo build --profile size -p qwen35 --bin prefill_parts
python examples/qwen35/tools/prefill_parts.py <dir> --tokens 2048,8192 --chunks 2048,512,256 --runs 3
```

## Open questions

- The size of a lone step by machine: the M3 Ultra reads fastest in pieces of 2048 tokens, the M6
  in pieces of about 512, and a step of 1000 ms is 1100 tokens on both. A size found from the
  rates the batcher measures, in place of a time, is not tried; nor are lone steps of 500 ms on
  the M3 Ultra (on the M6 they read as with none). Why the M6 reads long pieces slower, in
  mlx-lm too, is not looked into.
- Workloads 2 to 4 on the M3 Ultra with the first-piece rule, and why workload 1's prefill
  drifts within a round on the M6 in some rounds.
- Tokens per second at 8 clients between sessions: the same code read 107.5 tok/s in one session
  and 104.0 in another, mlx-lm 93.0 and 92.8; the threshold, 1.15 ×, lies between them.
- The prefix cache's default share (a 32nd of the budget now): workload 4 does not see the
  difference from an eighth; what it costs a server with many conversations open is not measured.
  And whether to count the snapshots of a hybrid model apart from its blocks.
- Why serve without MLX's CPU backend reads 1.2 % less at 8 clients with MLX's cache not limited
  (above; with the limit of the second memory pass it reads as with the backend), when nothing it
  computes moves between the CPU and the GPU.
- The Max or Ultra machine, and the Gemma 4 workload.
