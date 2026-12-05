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
And MLX's cache of free buffers is limited to what the batcher's steps take instead of a 32nd of
the budget: the peak at 8 clients is 6.49 to 6.56 GiB in four runs of workload 3
([third memory pass](#peak-memory-third-pass-mlxs-cache-sized-by-the-steps-snapshots-bounded-keys-and-values-in-8-bits)).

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
| Peak memory | ≤ 1.0 ×, and the KV cache within 10 % of the bytes of its tokens | 7.16 GiB (second run 7.14) against 12.16 (mlx-lm; 12.44 in its second session): 0.59 ×, met; against 5.96 (swift, one request at a time): 1.20 ×, missed. With MLX's cache sized by the steps, the default since the [third pass](#peak-memory-third-pass-mlxs-cache-sized-by-the-steps-snapshots-bounded-keys-and-values-in-8-bits): 6.49 to 6.56 GiB in four runs of workload 3, 1.09 to 1.10 × (its base 6.55 to 7.04 in the same session), still missed; with `--snapshot-cache 0.1`, not a default, 5.85 to 5.93 GiB, 0.98 to 0.99 ×. Pool: 1.00 × the bytes of the run's tokens, all of its blocks held by the running requests, met | missed against swift only, with the defaults |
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
  server needs for one. Since then MLX's cache is sized by what the steps take (6.49 to 6.56 GiB
  with the defaults, 1.09 to 1.10 ×), and with two snapshots kept instead of fifteen
  (`--snapshot-cache 0.1`) the peak is 5.85 to 5.93 GiB, 0.98 to 0.99 ×: see the
  [third pass](#peak-memory-third-pass-mlxs-cache-sized-by-the-steps-snapshots-bounded-keys-and-values-in-8-bits).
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

## Peak memory, third pass: MLX's cache sized by the steps, snapshots bounded, keys and values in 8 bits

With prompts read together, serve peaked at 6.55 to 7.04 GiB at 8 clients on the Apple M6 32 GB
(five runs of the base, 070daa7, in this session), 1.10 to 1.18 × the Swift server's 5.96 GiB.
Where it went, from the server's counters (`GET /v1/stats`, sampled by the harness), MLX's peak
of active memory, which the server now reports, and a log of every step from a build made for it
(not kept):

- the weights, 4.69 GiB;
- the pools, 0.71 GiB: the eight sequences' 320 blocks of keys and values (0.31 GiB) and their
  eight state slots (0.39 GiB). The budget counted the state of all 16 slots (1.10 GiB);
- snapshots of the state, 0.74 to 0.79 GiB: two for each prompt of 1,024 tokens (at its 16th
  block and at its end), 50 MiB each, kept for later requests within the prefix cache's
  0.78 GiB. A snapshot of a running request was never given back, whatever the limit;
- what a step takes beyond what was active before it and after it: up to 0.26 GiB, 269 to 424 KiB
  per token of a prompt step as the batcher measured it from run to run;
- MLX's cache of free buffers: about 55 MiB while decoding, but up to its limit, 0.78 GiB, when
  the requests finished: the buffers of the batch's state before they finished, of shapes no
  step runs again;
- 0.16 GiB outside MLX's arrays (the footprint less MLX's active memory and cache).

The footprint peaked when the requests of a run finished, at about 6.3 GiB of MLX's arrays and
up to 0.78 GiB of its cache; how high each run's peak reads depends on whether a sample of the
harness (every 50 ms) falls in that moment.

What changed (`BatcherOptions` and `examples/serve`):

1. **MLX's cache sized by the steps** (`fit_mlx_cache`; `--mlx-cache steps`, now serve's
   default): the batcher measures each step by MLX's peak, which it starts again before the
   step: what the step took beyond what was active before it or after it, whichever was more (so
   a pool grown by the step, or the snapshots it keeps, do not count). MLX's cache limit is set
   to the most any step has taken (`BatchStats::step_bytes`), rounded up to 16 MiB; until a step
   has run it is a 32nd of the budget as before. A decoding step reuses the buffers of the one
   before it, a prompt step, evaluated layer by layer, those of the layer before; buffers of
   shapes no longer run are given back instead of kept. `--mlx-cache <GiB>` still sets a fixed
   limit. Answers do not change.
2. **Snapshots counted and bounded**: the pools' bytes count the state slots that hold a state,
   not all of them; the snapshots of running requests count against the prefix cache's limit and
   the budget like those of finished ones, the least recently made or used going first (their
   blocks stay), and before any request is preempted; `snapshot_limit` (`--snapshot-cache <GiB>`,
   off by default) bounds the snapshots alone. A step takes no more snapshots than the limit
   holds, and under one snapshot's bytes (`--snapshot-cache 0`) none at all. Answers do not
   change; what is kept for later requests does.
3. **Keys and values in 8 bits** (`kv_quantization`; `--kv-bits 8`, `--kv-group-size 32|64|128`,
   off by default): the pools hold MLX's affine quantization of each key and value along the
   head's features, a scale and a bias per group of 64, as mlx-lm's `QuantizedKVCache` keeps them:
   0.53 × the bytes of bfloat16. A step quantizes what it writes; decoding reads the packed blocks
   in the paged kernel, which unpacks each as it reads it (`paged_attention_kv`); a prompt step
   unpacks the blocks it gathers. Answers change: see the gate below.
4. **Prompt steps cut to the budget's room** (`fit_steps`, on by default with a budget;
   `--fit-steps off`): a step that reads prompts reads no more tokens than the room left under the
   budget's limit holds, at the bytes per token of the largest prompt step measured
   (`BatchStats::prompt_token_bytes`), at least 16. While the budget has room it changes nothing.
5. The server reports MLX's peak since `POST /v1/stats/reset-peak`, and what the batcher measured
   of its steps; the harness resets the peak when it starts sampling a run and records it
   (`max_mlx_peak_bytes`).

**First machine.** Apple M6 32 GB, one session. Each run is a server started for it and
workload 3 alone, three runs at each client count; the settings were run in rounds, in an order
that changed from round to round, so that each setting has the base of its round beside it. The
Swift server was not run again: its 5.96 GiB is the figure of the table at the top. Builds: the
base 070daa7; the final build abf9704; earlier builds of this change with the same code on the
paths a row uses (71ab712, where `--mlx-cache steps` was not yet the default, and for the first
row after the base also 38e677b and c479437). One value per run, in the order of the rounds;
tok/s and time per output token are each run's median and 95th percentile.

| Settings (runs) | peak, GiB | × swift | MLX's peak, GiB | held in the budget, GiB | pools, GiB | snapshots, GiB | MLX's cache, GiB | 8 clients, tok/s | time per output token, ms (p95) | 4 clients, tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base (5) | 6.63, 7.04, 6.55, 6.78, 6.78 | 1.10 to 1.18 | – | 6.57 | 1.10 | 0.79 | 0.78 to 0.79 | 104.3, 100.9, 102.6, 102.8, 104.4 | 45.3 to 46.2 | 72.2 to 73.3 |
| slots and snapshots counted as above, MLX's cache at a 32nd as before (5) | 6.73, 6.98, 6.73, 6.73, 6.99 | 1.13 to 1.17 | 6.33 to 6.38 | 6.13 | 0.71 | 0.74 | 0.78 | 102.4, 100.9, 104.2, 106.1, 100.7 | 45.2 to 46.9 | 71.2 to 74.3 |
| **and MLX's cache sized by the steps: the new defaults** (3) | 6.54, 6.49, 6.54 | 1.09 to 1.10 | 6.33 to 6.34 | 6.13 | 0.71 | 0.74 | 0.20 to 0.25 | 102.7, 101.9, 102.6 | 46.1 to 46.3 | 72.5 to 73.2 |
| the new defaults, `--snapshot-cache 0.1` (3) | 5.93, 5.85, 5.85 | 0.98 to 0.99 | 5.66 to 5.71 | 5.50 | 0.71 | 0.10 | 0.13 to 0.16 | 100.9, 102.5, 101.0 | 46.1 to 46.2 | 71.9 to 72.7 |
| the new defaults, `--snapshot-cache 0` (2) | 5.75, 5.75 | 0.96 | 5.56 | 5.40 | 0.71 | 0 | 0.13 | 103.4, 103.7 | 45.9 to 46.0 | 73.9 to 74.0 |
| the new defaults, `--snapshot-cache 0.1 --kv-bits 8` (2) | 5.71, 5.71 | 0.96 | 5.51 | 5.35 | 0.56 | 0.10 | 0.15 | 102.5, 103.8 | 45.8 to 46.0 | 72.3 to 73.9 |

Each option alone, on the first build of this change (38e677b), MLX's cache at a 32nd, two
runs each: `--snapshot-cache 0.1` 6.07 and 6.07 GiB (MLX's cache 0.58 to 0.61 GiB; 103.6 and
101.1 tok/s at 8 clients); `--kv-bits 8` 6.49 and 6.46 GiB (the pools 0.56 GiB against 0.71;
102.1 and 101.3 tok/s, 46.7 and 47.0 ms).

The last round ran with the machine in Low Power Mode, where every rate is about 0.57 × those
above; peaks are not affected, and its rates compare with each other only. The rates of single
runs there fall on two levels (57.4 to 57.8 and 59.2 to 59.8 tok/s) in every setting, the base
included, so a median of three says which level came twice:

| Settings, Low Power Mode (runs) | peak, GiB | MLX's peak, GiB | 8 clients, tok/s (the three runs) | time per output token, ms (p95) | 4 clients, tok/s |
|---|---:|---:|---:|---:|---:|
| base (1) | 6.79 | – | 57.5, 59.8, 59.7 | 72.6 | 42.1 |
| the new defaults (1) | 6.56 | 6.34 | 57.7, 59.6, 57.4 | 72.6 | 41.9 |
| the new defaults, `--snapshot-cache 0.1` (1) | 5.90 | 5.66 | 57.4, 59.7, 59.6 | 72.9 | 42.0 |
| the new defaults, `--snapshot-cache 0.1 --kv-bits 8` (2) | 5.71, 5.71 | 5.51 | 57.8, 59.7, 59.7; 57.8, 57.8, 57.6 | 72.1, 71.9 | 42.0, 42.1 |

What the rows say:

- Counting the slots and the snapshots rightly changes what the budget holds (6.13 GiB against
  6.57), not the peak: the snapshots were within the prefix cache's limit already.
- MLX's cache sized by the steps takes the peak to 6.49 to 6.56 GiB in four runs, from 6.55 to
  7.04 in six of the base: 0.24 GiB at the median, and the runs no longer differ by what the
  cache happened to hold when the requests finished. Rates at 8 clients read 101.9 to 102.7
  tok/s against the base's 100.9 to 104.4, the time per output token and the rate at 4 clients
  the same: no difference outside the spread of the base's own runs, which is about 3 %. A
  first version sized the cache by the decoding steps alone (38e677b, about 50 MiB): the same
  peak (6.49 GiB twice) and 101.9 and 98.7 tok/s against the base's 104.3 and 100.9 in the same
  rounds; it was not kept.
- Under 1.0 × the Swift server's needs fewer snapshots. With `--snapshot-cache 0.1` (two
  snapshots of this model) the peak is 5.85 to 5.93 GiB in four runs, 0.98 to 0.99 ×; with none,
  5.75 GiB; with two and the keys and values in 8 bits, 5.71 GiB in four runs, 0.96 ×. The
  rates with `--snapshot-cache 0.1` were 100.9, 102.5 and 101.0 tok/s against the base's 102.6,
  102.8 and 104.4 in the same rounds (0 to 3 % under, the size of the spread), and level with
  the base in Low Power Mode.
- The margin under the Swift server's figure is 0.03 to 0.11 GiB, and that figure is from an
  earlier session.

Workloads 1, 2 and 4, one run of three each, on 71ab712 beside the base:

| Measure | base | counted, cache at a 32nd | `--mlx-cache steps` (the new defaults) | and `--snapshot-cache 0.1` | `--kv-bits 8` |
|---|---:|---:|---:|---:|---:|
| 1. decode, tok/s (median) | 31.5 | 31.5 | 31.5 | 31.5 | 31.5 |
| 1. prefill of 4096 tokens, tok/s (median) | 1095 | 1107 | 1142 | 1121 | 1110 |
| 2. time to first token of the short request, ms (median) | 798 | 761 | 799 | 758 | 783 |
| 2. time to first token of the short request, ms (p95) | 889 | 930 | 891 | 858 | 919 |
| 4. turn 4 time to first token, ms (median) | 177 | 176 | 176 | 175 | 179 |
| 4. turn 4 / cold (median) | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 |

Workload 4 is one conversation, and finds its prefix with two snapshots kept, and with the
blocks packed in 8 bits.

**Prompt steps cut to the budget's room** was run with budgets just above what the run holds
(5.50 GiB with `--snapshot-cache 0.1`). With `--memory-budget 5.6`: 5.85 and 5.92 GiB with it, 5.91 and
5.85 with `--fit-steps off`, and no step cut in the pair where the cuts were counted. With 5.55, 111 steps were cut in one
run, which peaked at 5.85 GiB and read 100.9 tok/s at 8 clients, as without a tight budget; in
a pair in Low Power Mode no step was cut and both read the same (5.85 GiB; 59.2 tok/s with it,
59.5 without). Where it acted it cost nothing measured; that it lowers a peak is not shown,
since the budget's total stayed under the limit in every run, with it and without. One more run
without it at 5.55 overlapped another measurement on the machine and is left out.

**Second machine.** Apple M3 Ultra 256 GB, macOS 26.4.1, the same model files and harness; the
base 070daa7 and 71ab712; two rounds of workload 3 alone on a server started for each run, the
second in the reverse order. serve's shares of the budget are 7.0 GiB each there (a 32nd of
222.7 GiB), which a run of this length does not fill: what a server holds there after a longer
time is not what this table shows. In the second round other work on the machine slowed several
runs (single runs at 8 clients of 93.5 to 150 tok/s beside 160 to 166): its peaks are given and
its rates are not (they are in the files).

| Settings | peak, GiB (two rounds) | MLX's peak, GiB | snapshots, GiB | MLX's cache, GiB | 8 clients, tok/s (first round) | time per output token, ms (p95) | 4 clients, tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 7.10, 7.52 | – | 0.98 | 0.75, 1.28 | 164.7 | 15.9 | 126.2 |
| slots and snapshots counted, MLX's cache at a 32nd | 7.12, 7.14 | 6.52 | 0.98 | 0.75 | 164.1 | 16.0 | 127.1 |
| `--mlx-cache steps` (the new defaults) | 7.01, 7.19 | 6.52 | 0.98 | 0.18 | 162.3 | 16.0 | 126.6 |
| `--snapshot-cache 0.1`, MLX's cache at a 32nd | 6.75, 6.75 | 5.76 | 0.10 | 1.13 | 160.6 | 16.9 | 127.1 |
| `--kv-bits 8`, MLX's cache at a 32nd | 6.93, 7.03 | 6.40 | 0.98, 0.93 | 0.79 | 152.2 | 20.3 | 128.5 |
| `--mlx-cache steps --snapshot-cache 0.1` | 6.15, 6.30 | 5.76, 5.75 | 0.10 | 0.13 | 161.6 | 16.4 | 124.1 |
| `--mlx-cache steps --snapshot-cache 0.1 --kv-bits 8` | 6.03, 6.20 | 5.67, 5.57 | 0.10 | 0.15 | 159.4 | 16.5 | 127.5 |

On this machine the cache sized by the steps alone does not show clearly in the peak (7.01 and
7.19 GiB against the base's 7.10 and 7.52, and 7.12 and 7.14 with the cache at a 32nd); why was
not looked into. With two snapshots it does: 6.15 and 6.30 GiB against 6.75 with the cache at a 32nd. The 8-bit keys and values
read 152.2 tok/s and 20.3 ms against the base's 164.7 and 15.9 in the one usable round with the
cache at a 32nd, and 159.4 and 16.5 against 161.6 and 16.4 with the cache sized by the steps:
what they cost on this machine is between 1 and 8 % at 8 clients, not settled by one round. On
the first machine they cost nothing measured. The final build (abf9704, which only makes
`--mlx-cache steps` the default) was not run on this machine, and a repeat of these rounds was
not run.

**Correctness gate.** The answers of the final build with its defaults, on the first machine,
are the same bytes as serve's in [`bench/gate.json`](bench/gate.json): two of three equal
mlx-lm's, the third differing at the token whose two best scores are one bfloat16 step apart.
With `--kv-bits 8` answers change, as they do in mlx-lm: against mlx-lm's server with the same
quantization (`--kv-bits 8 --kv-group-size 64 --quantized-kv-start 0`), on the first machine all
three answers are equal ([`m6-gate.json`](bench/memory/third/m6-gate.json); two of the three are
no longer the bfloat16 answers, in both servers alike). On the second machine (71ab712) two of
three are equal, and the third differs at its 10th token ("A" against mlx-lm's "To"), the
position and the two candidates of the bfloat16 tie; mlx-lm's scores with the 8-bit cache were
not read there, so whether that is the same tie is not shown
([`m3-ultra-gate-kv8.json`](bench/memory/third/m3-ultra-gate-kv8.json), and
[`m3-ultra-gate.json`](bench/memory/third/m3-ultra-gate.json) for bfloat16 on that machine: two
of three, the same position). The option stays off by default.

The library's tests cover the packed blocks (read and written whole, the paged kernel over
packed keys against attention over contiguous ones, attention over packed keys and values) and
the snapshots of running requests under both limits; they pass on the Apple M3 Ultra. On the
Apple M6 4 tests of `paged` and 7 of `batcher` fail at the base already, in three runs each (the
`paged` ones are float32 attention off by about 0.002 from its reference; the `batcher` ones
get other tokens from the toy model); the head fails the same ones and, by the same
difference, the new test of attention over packed keys and values.

Size: serve's executable is 12,032,240 bytes at the final build, from 11,932,976 at the base
with the same toolchain (the packed kernel and the options): 0.39 × the Swift server's, from
0.38 ×.

Whether 1.0 × the Swift server's is reachable at 8 clients: with the defaults, no: 6.49 to
6.56 GiB, 1.09 to 1.10 ×, from 1.10 to 1.18 ×. The weights, eight sequences' keys, values and
state, and a step's buffers are 5.56 GiB of MLX's arrays and 5.75 GiB of footprint with nothing
kept for later requests, 0.96 ×. With `--snapshot-cache 0.1` it is 0.98 to 0.99 ×, by a margin
smaller than the base's run-to-run spread. What that costs: two snapshots of the state are kept
instead of fifteen, so of several conversations open at once only the two used last resume from
where they stopped; another one whose blocks are still cached is read again from its start or
from the last snapshot left, and that was not measured (workload 4 holds one conversation).
With keys and values in 8 bits the pools are 0.15 GiB smaller for these 10,240 tokens, and the
answers are those of mlx-lm with the same quantization, not those of bfloat16.

Files: [`memory/third/`](bench/memory/third/). `m6-r<round>-<setting>.json` and
`m3-ultra-m<round>-<setting>.json`, each with its command and build: `base`; `def`, `def8`,
`def9` (counted, the cache at a 32nd); `steps`, `steps9`, `fin` (the cache sized by the steps;
`steps` of rounds 1 and 2 is the version by decoding steps); `snap`, `kv8` (one option, the
cache at a 32nd); `fit`, `fit9`, `fin01` (`--snapshot-cache 0.1`), `none9` (`0`); `fit8`,
`fit89`, `fin018` (with `--kv-bits 8`); `tighton`, `tightoff`, `tight55on`, `tight55off` (the
budgets of 5.6 and 5.55 GiB); round 5 is workloads 1, 2 and 4. The rows of rounds 1 and 2 with
`--mlx-cache steps` (38e677b) are not in the tables above but for the two sentences that name
that build.

```sh
mlx-rt-serve --model <dir> --port <port>                                    # the new defaults
mlx-rt-serve --model <dir> --port <port> --mlx-cache 0.78                   # MLX's cache as before, on the first machine
mlx-rt-serve --model <dir> --port <port> --snapshot-cache 0.1               # two snapshots of this model's state
mlx-rt-serve --model <dir> --port <port> --snapshot-cache 0.1 --kv-bits 8   # and keys and values in 8 bits
python -m mlx_lm server --model <dir> --port <port> --kv-bits 8 --kv-group-size 64 --quantized-kv-start 0   # the gate's reference for 8 bits
```

## Open questions

- Tokens per second at 8 clients between sessions: the same code read 107.5 tok/s in one session
  and 104.0 in another, mlx-lm 93.0 and 92.8; the threshold, 1.15 ×, lies between them.
- The prefix cache's default share (a 32nd of the budget now): workload 4 does not see the
  difference from an eighth; what it costs a server with many conversations open is not measured.
  The snapshots of a hybrid model can now be bounded apart from its blocks (`--snapshot-cache`);
  what a small bound costs with several conversations open is not measured either.
- The third memory pass on the second machine: one usable round. What keys and values in 8 bits
  cost there at 8 clients (1 to 8 % in that round), why the cache sized by the steps does not
  show in the peak there, and mlx-lm's scores with the 8-bit cache at the token where serve's
  answer differs on that machine.
- Prompt steps cut to the budget's room (`fit_steps`): not yet run with a budget the requests
  go over, so what it saves is not shown.
- Why serve without MLX's CPU backend reads 1.2 % less at 8 clients with MLX's cache not limited
  (above; with the limit of the second memory pass it reads as with the backend), when nothing it
  computes moves between the CPU and the GPU.
- The Max or Ultra machine, and the Gemma 4 workload.
