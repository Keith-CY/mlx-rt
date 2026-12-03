# Benchmarks: an OpenAI-compatible server on mlx-rt against mlx-lm and mlx-swift

Milestone 11 of [design.md](design.md): `examples/serve` (an OpenAI-compatible local server on the
batcher of milestone 9) against the server of mlx-lm and a server over mlx-swift-lm, on the same
model files, machine and prompts. The thresholds were fixed in the design before the first run.
Every line is published, the missed ones too. The raw results are in [`bench/`](bench/), one JSON
file per server, with every run's values.

## Setup

- Machine: Apple M6 32 GB (a base chip), macOS 27.0.1, Xcode 27.2. Other users' programs were
  running on it (a desktop session), so small differences are within noise.
- Model: `mlx-community/Qwen3.5-9B-4bit` from Hugging Face (public; 4-bit affine, group size 64),
  the same directory for all three servers.
- Servers, each with its documented settings for concurrency, nothing tuned:

  | Server | Version | Command |
  |---|---|---|
  | serve | mlx-rt 6bdd975 (MLX 0.32.5), Rust 1.100.1, built with `MACOSX_DEPLOYMENT_TARGET=26.2` (see below) | `mlx-rt-serve --model <dir> --port <port>` |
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
MACOSX_DEPLOYMENT_TARGET=26.2 cargo build --release -p serve
MACOSX_DEPLOYMENT_TARGET=26.2 cargo build --profile size -p serve     # for the size line
python -m venv py && py/bin/pip install mlx-lm==0.32.2 tokenizers
# xcodebuild, not swift build: MLX's shaders are compiled into the bundle beside the executable
(cd tools/bench/swift-server && xcodebuild -scheme swift-server -destination platform=macOS \
   -configuration Release -derivedDataPath <dd> -skipMacroValidation build)

# correctness gate, then the runs
py/bin/python tools/bench/bench.py gate --model <dir> --out res-gate --server mlx-lm --server serve
py/bin/python tools/bench/bench.py run --server serve  --model <dir> --out res --runs 5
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
| 1. decode, tok/s (median) | 30.5 | 30.7 | 31.7 |
| 1. prefill of 4096 tokens, tok/s (median) | 950 | 1155 | 1098 |
| 2. time to first token of the short request, ms (median) | 711 | 656 | 29300 |
| 2. time to first token of the short request, ms (p95) | 24489 | 809 | 30129 |
| 3. 4 clients, output tok/s (median) | 68.3 | 70.2 | 28.3 |
| 3. 4 clients, time per output token, ms (p95) | 41.0 | 49.8 | 31.8 |
| 3. 8 clients, output tok/s (median) | 91.5 | 102.6 | 28.2 |
| 3. 8 clients, time per output token, ms (p95) | 45.7 | 67.4 | 32.1 |
| 3. peak footprint at 8 clients, GiB | 12.16 | 23.07 | 5.96 |
| 4. turn 4 time to first token, ms (median) | 158 | 176 | 2400 |
| 4. the same prompt cold, ms (median) | 2490 | 2130 | 2396 |
| 4. turn 4 / cold (median) | 0.06 | 0.08 | 1.00 |
| start-up to `/v1/models`, s | 0.60 | 0.56 | 0.37 |
| start-up to the first token, s | 1.83 | 0.62 | 0.85 |
| size of what is shipped, MB | 398.3 | 23.0 | 31.0 |

mlx-lm's server reset or broke some connections during workload 3 (`BrokenPipeError`,
`ConnectionResetError`, `OSError 22`, recorded in its JSON file); its throughput there counts the
tokens that arrived.

Size: serve is the executable built with the `size` profile (22,997,376 bytes; it needs no other
file and links only system libraries); swift is the `swift-server` executable (26,270,672 bytes)
plus the resource bundles beside it (4,741,266 bytes, mostly MLX's shader library); mlx-lm is the
Python environment it was installed into (398,256,009 bytes in its files, Python itself not
counted).

## Against the thresholds

Each line against the better of the other two servers, as the design defines winning.

| Measure | Threshold | Measured | |
|---|---|---|---|
| Single-stream decode | ≥ 0.98 × | 30.7 against 31.7 (swift): 0.97 × | missed |
| Single-stream prefill | ≥ 0.98 × | 1155 against 1098 (swift): 1.05 × | met |
| Time to first token under concurrency, p95 | ≤ 0.5 × and under 1 s | 809 ms against 24489 ms (mlx-lm): 0.03 × | met |
| Throughput at 4 clients | ≥ 1.0 × | 70.2 against 68.3 (mlx-lm): 1.03 × | met |
| Throughput at 8 clients | ≥ 1.15 ×, time per output token ≤ 1.0 × | 102.6 against 91.5: 1.12 ×; 67.4 ms against 45.7 ms: 1.47 × | missed |
| Prefix reuse | turn 4 ≤ 0.2 × its cold time, and no slower than the others | 0.08 ×; 176 ms against 158 ms (mlx-lm) | half met: the ratio, not the absolute time |
| Vision (Gemma 4) | time to first token ≤ 1.0 × | not measured | missed |
| Peak memory | ≤ 1.0 ×, and the KV cache within 10 % of the bytes of its tokens | 23.07 GiB against 5.96 (swift) and 12.16 (mlx-lm); pool 3.2 × the bytes of the run's tokens | missed |
| Size | ≤ 0.5 × the Swift server's, ≤ 0.1 × mlx-lm's environment | 0.74 × and 0.058 × | half met |
| Start-up to first token | ≤ 0.5 × mlx-lm's, ≤ 1.0 × the Swift server's | 0.34 × and 0.73 × | met |

And on one machine only: the design asks for a base or Pro chip and a Max or Ultra chip. These are
the base-chip results; the other machine is still to be run.

What the misses come from, as far as measured:

- **Decode against swift** (0.97 ×): both run MLX's kernels; the Swift server ran one request at a
  time with nothing else to schedule, while serve's decode step goes through the batcher (paged
  attention, a step plan per token). mlx-lm and serve are equal (30.5 and 30.7).
- **8 clients**: serve reads new prompts in the same forward pass as the decoding sequences, with
  chunks sized for 300 ms; a decoding sequence waits for the chunk, which is the likely cause of
  the higher 95th percentile of time per output token (not yet measured in isolation).
- **Peak memory**: with no memory budget set, the batcher keeps every finished request's blocks
  as a cached prefix, and for this hybrid model a 50 MiB snapshot of the recurrent state every 512
  positions and at the end of every prompt. At the end of workload 3 the KV pool had 1024 blocks:
  320 held by running requests (exactly their tokens) and 704 cached from earlier ones. The
  snapshots of earlier workloads (8192-token prompts in workload 2) and MLX's cache of free
  buffers make up most of the rest. `BatcherOptions::budget` bounds this; the example does not
  set one yet.
- **Size**: MLX's code and shader library alone are about 16.5 MB (milestone 10); half the Swift
  server's 31 MB is 15.5 MB.
- **Vision**: the Gemma 4 model of the design (mixture of experts with a vision encoder) is not
  implemented yet, so workload 5 was not run.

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

## Open questions

- Whether a default memory budget for the server (a share of the machine's working set) should
  be the example's default, which would decide the peak-memory line.
- Whether decoding sequences should wait for at most a shorter prompt chunk when many are
  decoding (a smaller time target under load), trading prompt throughput for time per token.
- The Max or Ultra machine, and the Gemma 4 workload.
