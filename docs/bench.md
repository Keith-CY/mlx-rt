# Benchmarks: an OpenAI-compatible server on MLX RT against mlx-lm and mlx-swift

Milestone 11 of [design.md](design.md): `examples/serve` (an OpenAI-compatible local server on the
batcher of milestone 9) against the server of mlx-lm and a server over mlx-swift-lm, on the same
model files, machine and prompts. The thresholds were fixed in the design before the first run.
Every line is published, the missed ones too. The raw results are in [`bench/`](bench/), one JSON
file per server, with every run's values. serve's column is its run as it was built and set up
after the second memory pass:
without MLX's CPU backend ([below](#size-without-mlxs-cpu-backend)) and with the memory defaults
of the [second pass](#peak-memory-second-pass-what-is-kept-and-mlxs-cache), in a later session on
the same machine as the other two; the runs of the memory sections are in
[`bench/memory/`](bench/memory/). That column is older than the changes of the sections after it;
main with all of them, measured in one session at full power, is in
[Main, measured again at full power](#main-measured-again-at-full-power).

The same server as one engine under a third-party benchmark, SiliconBench, beside mlx-lm's server
(what it needed, the answers compared, the numbers): [bench-siliconbench.md](bench-siliconbench.md).

Each release's figures, measured by one script (`tools/bench/release_numbers.py`) on each machine
with the settings a user is most likely to change beside the defaults, and what moved since the
release before: [numbers.md](numbers.md). This file stays the record of the sessions before it,
of what is measured between releases, and of the method.

## Setup

- Machine: Apple M6 32 GB (a base chip), macOS 27.0.1, Xcode 27.2. Other users' programs were
  running on it (a desktop session), so small differences are within noise.
- Model: `mlx-community/Qwen3.5-9B-4bit` from Hugging Face (public; 4-bit affine, group size 64),
  the same directory for all three servers.
- Servers, each with its documented settings for concurrency, nothing tuned:

  | Server | Version | Command |
  |---|---|---|
  | serve | MLX RT 5fd7fe6 with the size and memory changes below (MLX 0.32.5), the `size` profile without MLX's CPU backend, Xcode 26.5, Rust 1.97.1, `MACOSX_DEPLOYMENT_TARGET=26.2` (see below); earlier runs 53e44e6, Xcode 27.2, Rust 1.100.1 | `mlx-rt-serve --model <dir> --port <port>` (its defaults on this machine: memory budget 25.0 GiB, prefix cache and MLX's cache 0.78 GiB each; earlier runs 3.1 GiB of prefix cache and MLX's cache not limited) |
  | mlx-lm | mlx-lm 0.32.2, mlx 0.32.5, Python 3.12.16 | `python -m mlx_lm server --model <dir> --port <port> --decode-concurrency 32 --prompt-concurrency 8` |
  | swift | mlx-swift-lm 3.33.0, mlx-swift 0.33.0, swift-transformers 1.4.0 | `swift-server --model <dir> --port <port>` (`tools/bench/swift-server`, Release build with Xcode) |

  mlx-swift-lm 3.33.0 has no batched generation: `tools/bench/swift-server` runs one request at a
  time and queues the others. Its lines under concurrency measure that, not a weakness of MLX.

  These are the versions of the first sessions. Measured again on 2026-12-09 with the latest
  release of each
  ([The other servers at their latest releases](#the-other-servers-at-their-latest-releases)):

  | Server | Version on 2026-12-09 |
  |---|---|
  | serve | MLX RT e69110b (main; MLX 0.32.5 at its pinned commit cfc675e with the patches of `patches/`), the `size` profile without MLX's CPU backend, `MACOSX_DEPLOYMENT_TARGET=26.2`, Xcode 26.5, Rust 1.97.1; the same executable on both machines |
  | mlx-lm | mlx-lm 0.32.2, mlx 0.32.5 (no newer release of either), Python 3.12, in a new environment |
  | swift | mlx-swift-lm 3.33.0 (no newer release), mlx-swift 0.33.1, swift-transformers 1.4.0, swift-huggingface 1.0.2, each pinned exactly in `tools/bench/swift-server/Package.swift`; built on each machine with its Xcode (27.2 and 26.5) |
  | mlx-vlm (workload 5) | mlx-vlm 0.8.4, mlx 0.32.5, in a new environment |

  mlx-swift 0.33.0 vendored MLX 0.32.4 and 0.33.1 vendors 0.32.5: before it the Swift server ran
  an older MLX than the other two. mlx-swift-lm still has no batched generation, released or on
  its main branch, so the Swift server still runs one request at a time.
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
python -m venv py && py/bin/pip install mlx-lm==0.32.2 'tokenizers<1'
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

On 2026-12-09, with the other servers at their latest releases, serve at e69110b gives the
answers it gave before on each machine
([`latest-releases/m6/round-1/gate.json`](bench/latest-releases/m6/round-1/gate.json)): here two
equal mlx-lm's, and the answer to the prompt that asks for a poem parts at its 10th token ("A"
where mlx-lm has "To", −0.875 and −0.75 in mlx-lm's log probabilities, one bfloat16 step apart);
on the Apple M3 Ultra 256 GB the same answer parts the other way ("To" where mlx-lm has "A",
both −0.75: a tie). The prompts' token counts are equal. The gate passes under milestone 4's
rule on both machines.

## Results

Measured again on 2026-12-26, after MLX RT 0.3.3 was released, with the other servers at their
latest releases: mlx-lm 0.32.2 with mlx 0.33.0, the Swift server on mlx-swift-lm 3.33.0 and
mlx-swift 0.33.1 (no newer release of any of the three but mlx), serve at 0.3.3. The three
servers in turns in one session on this machine, two rounds, the second in the reverse order;
each cell is the two rounds' medians. The session, the ratios, the second machine, SiliconBench
and the README's animations are in
[MLX RT 0.3.3 against the latest releases](#mlx-rt-033-against-the-latest-releases); the
session of 2026-12-09 (serve at e69110b, mlx 0.32.5) and workload 5 in
[The other servers at their latest releases](#the-other-servers-at-their-latest-releases).

| Measure | mlx-lm | serve | swift |
|---|---:|---:|---:|
| 1. decode, tok/s (median) | 28.9, 29.0 | 30.1, 30.0 | 29.9, 29.9 |
| 1. prefill of 4096 tokens, tok/s (median) | 900, 904 | 1120, 1082 | 1040, 1062 |
| 2. time to first token of the short request, ms (median) | 645, 699 | 354, 517 | 29701, 29682 |
| 2. time to first token of the short request, ms (p95) | 30573, 27053 | 676, 630 | 30783, 30856 |
| 3. 4 clients, output tok/s (median) | 63.1, 63.6 | 70.9, 72.2 | 26.9, 26.8 |
| 3. 4 clients, time per output token, ms (p95) | 43.9, 43.4 | 43.1, 42.0 | 33.7, 33.8 |
| 3. 8 clients, output tok/s (median) | 89.6, 90.5 | 102.7, 106.9 | 26.8, 26.8 |
| 3. 8 clients, time per output token, ms (p95) | 49.1, 48.5 | 48.1, 46.9 | 33.9, 34.0 |
| 3. peak footprint at 8 clients, GiB | 12.29, 12.29 | 6.66, 6.72 | 5.79, 5.79 |
| 4. turn 4 time to first token, ms (median) | 165.8, 165.1 | 126.6, 126.4 | 2469, 2475 |
| 4. the same prompt cold, ms (median) | 2690, 2670 | 2241, 2169 | 2458, 2476 |
| 4. turn 4 / cold (median) | 0.06, 0.06 | 0.06, 0.06 | 1.00, 1.00 |
| start-up to `/v1/models`, s | 0.55, 0.51 | 0.41, 0.79 | 2.14, 0.29 |
| start-up to the first token, s | 1.42, 1.29 | 0.48, 0.86 | 4.30, 0.35 |
| size of what is shipped, MB | 505.1 | 14.2 | 34.4 |

The first session's table, with the versions of the first table in [Setup](#setup) (the Swift
server on mlx-swift 0.33.0, serve 5fd7fe6); the paragraphs after it are about it and about the
changes to serve since:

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

serve's column above is from before all of these. Main with them, in one later session at full
power in which mlx-lm ran workload 1 only and the Swift server workload 3 only: decode 31.9 tok/s,
prefill 1194 tok/s, the short request's first token after 447 ms at the median and 688 ms at the
95th percentile, 75.0 tok/s at 4 clients, 107.2 tok/s at 8 clients with a time per output token of
45.2 ms at the 95th percentile, turn 4 after 133.4 ms (0.065 × its cold time), and a peak at 8
clients of 6.86 and 6.91 GiB with the third memory pass, against the Swift server's 5.98 and 5.96
in that session. The other two columns were not measured again, so the table is left as it was
and these figures are not set beside them: see
[Main, measured again at full power](#main-measured-again-at-full-power).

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

## Vision: Gemma 4 with an image (workload 5)

- Model: `mlx-community/gemma-4-26b-a4b-it-4bit` at revision
  `0d77464eeb233a2da68ebf9d7dc4edaac7db956d` (public): Gemma 4 26B-A4B, in each of its 30 layers a
  mixture of 128 experts (8 per token) beside a dense MLP, 4-bit affine with group size 64 (the
  routers 8-bit), and its vision tower in bfloat16. 15.3 GB of weights, so it fits the 32 GB
  machine with room for the cache; no smaller checkpoint was needed. The same directory for all
  three servers.
- Servers: serve as above (with the Gemma 4 model of `examples/gemma4`); mlx-vlm's server
  (mlx-vlm 0.8.3, mlx 0.32.5, `python -m mlx_vlm.server --model <dir> --port <port>`); the Swift
  server with mlx-swift-lm 3.33.0's `MLXVLM`, which it uses when the model's configuration has a
  vision part (one request at a time, as before).
- Workload 5: one PNG of 640×480 drawn by `bench.py` (a gradient with rectangles and discs, a
  seed per run) and a 64-token question from the word list, 128 tokens asked for, greedy, thinking
  off (`chat_template_kwargs`). The processor resizes the picture to 672×912: 266 soft tokens,
  344 prompt tokens in all, the same count in all three servers. One warm-up, 5 runs.
- The model ends its answer before 128 tokens in every server (41 to 48 tokens): it answers the
  word-list question in a few sentences. Decode speed is over the tokens that came, from the
  second to the last.

Correctness gate: greedy chat answers of 32 tokens to three image prompts (`GATE_IMAGES` in
`bench.py`), against mlx-vlm's server ([`bench/vision/gate.json`](bench/vision/gate.json)).
Two of the three answers are equal. The first parts at its third token (" features" where
mlx-vlm has " is"), where mlx-vlm's own log probabilities for the two are both −0.75: equal
scores, a tie within milestone 4's rule for bfloat16 rounding. The prompts have the same token
counts in both (288, 290 and 294). The gate passes under milestone 4's rule; it does not pass bit
for bit. To tell a tie from a difference the gate asks the first server for its five best tokens
at every step (mlx-vlm's server returns them when started with `--top-logprobs-k 5`).

The text model alone is checked against mlx-lm 0.32.2 on the same checkpoint
(`gemma4 --model <dir> --check examples/gemma4/reference/gemma4-26b-a4b-it-4bit.json`, three chat
prompts, thinking on as mlx-lm renders them): all three pass. Prompt ids and first tokens equal;
the 20 highest scores within 0.125, 0.039 and 0.016 (two bfloat16 steps are allowed; mlx-lm's own scores move by up to
1.47, 1.82 and 0.70 when it reads the same prompts a token at a time, 4 at a time or in a batch of
two); the English
continuation equal for 32 tokens, the other two equal until a tie (the Chinese one at its third
token, the list at its eighth, where the reference's scores for the two tokens are one bfloat16
step apart: 24.625 and 24.5, 27.5 and 27.375).

| Measure | mlx-vlm | serve | swift |
|---|---:|---:|---:|
| 5. time to first token, ms (median) | 807 | 825 | 710 |
| 5. time to first token, ms (p95) | 808 | 830 | 714 |
| 5. decode after the image, tok/s (median) | 58.8 | 50.0 | 56.2 |
| start-up to `/v1/models`, s | 0.77 | 3.90 | 2.83 |
| start-up to the first token, s | 4.06 | 4.09 | 4.79 |
| size of what is shipped, MB | 793.1 | 12.5 | 58.9 |

The raw results are in [`bench/vision/`](bench/vision/). Time to first token: 825 ms against the
Swift server's 710, 1.16 times: missed (1.02 times mlx-vlm's); where the time goes, and what
changed, is the next section. serve's decode is also behind on this model (50.0 tok/s against
58.8 and 56.2, where on Qwen3.5 it is within 5 %). mlx-vlm's server answers `/v1/models` while it
is still loading the model (with 503 for completions); serve loads first and then listens.

### Where the time to first token goes: the tower's attention

The parts, measured on the same machine with probes that are not in the repository (serve's
model and tower on the batcher's worker; mlx-vlm's model in Python), medians, the first run left
out:

| Part, ms | mlx-vlm | serve |
|---|---:|---:|
| the picture on the CPU (decoding, resizing, the processor's arithmetic) | 4.8 | 9.2 |
| the tower alone, evaluated | 512 | 493 |
| the prompt with the image's embeddings ready | 300 | 261 |
| the tower and the prompt in one evaluation, as both servers do it | 797 | 758 |

And through the three servers, a request with the picture and the 64-token question against a
text prompt of the same 344 tokens (7 requests each, the first left out):

| Time to first token, ms | mlx-vlm | serve | swift |
|---|---:|---:|---:|
| picture and question | 808 | 774 | 703 |
| text of the same length | 277 | 303 | 288 |
| the difference: what the picture costs | 531 | 471 | 415 |

The picture costs serve 56 ms more than it costs the Swift server, and text of the same length
15 ms more; the CPU's part is small in all. The tower is 27 layers over 2,394 patches (672×912
in patches of 16) with 16 heads of 72. Its stages in serve, each evaluated on its own and summed
over the layers, in ms a picture: attention 190; the MLP's gate, up and GELU 118, its down, norm
and add 46; the norms of queries, keys and values 66; the 2D rotation 42; the input norm with
the three projections 35; the output projection, norm and add 20; transposing and padding 14
(530 in all; 490 as one evaluation).

Attention is the largest stage, and it ran on the slower of MLX's two kernels for it. mlx-vlm
pads the heads from 72 to 80 with zeros and passes an additive mask of zeros, and serve's tower
did the same to give the same numbers. MLX 0.32.5 has a full-attention kernel for GPUs with
neural accelerators (Apple M5 and later); heads of 72 or 80 reach it, padded to 96 inside MLX,
only when the attention has no mask, is not causal and has at least 512 queries and keys. A
mask, even of zeros, keeps it on the ordinary kernel. serve's tower now gives the heads to MLX
as they are, with no mask: every patch sees every other, which is what the mask of zeros said.

That the kernel is the cause, and how much of it: MLX reads `MLX_SDPA_PAD_HEAD_DIM` at every
call (1 pads heads of 72 and 80 to 96 for that kernel whatever the mask, 0 never does). Workload
5's time to first token in one session, 5 runs each, medians (the machine in Low Power Mode, see
below):

| serve | `MLX_SDPA_PAD_HEAD_DIM` | ms |
|---|---|---:|
| before: heads padded to 80, a mask of zeros | not set (MLX's choice: the ordinary kernel) | 1336 |
| before | 1 (the kernel for the neural accelerators) | 1234 |
| with the change: heads of 72, no mask | 0 (the ordinary kernel) | 1295 |
| with the change | not set (MLX's choice: the kernel for the neural accelerators) | 1182, 1187 |

Of the 152 ms the change saves, about 110 are the kernel and 40 the mask and the padding themselves
(the ordinary kernel adds the mask to every score, and three arrays are padded in each layer).

Workload 5 in one session, serve before the change (2152a11) and with it (6d1c9ff), the Swift
server and mlx-vlm alternated, two rounds of 5 runs. The machine was in Low Power Mode in this
session: every server is about 1.6 times slower than in the table above, so these numbers
compare with each other and not with that table.

| Measure | serve before, round 1 | round 2 | with the change, round 1 | round 2 | swift | | mlx-vlm | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5. time to first token, ms (median) | 1337 | 1345 | 1185 | 1187 | 1207 | 1200 | 1315 | 1304 |
| 5. time to first token, ms (p95) | 1344 | 1351 | 1229 | 1191 | 1213 | 1216 | 1365 | 1309 |
| against swift's run of the same round | 1.11 × | 1.12 × | 0.98 × | 0.99 × | – | – | 1.09 × | 1.09 × |
| 5. decode after the image, tok/s (median) | 31.8 | 31.8 | 31.7 | 31.8 | 34.4 | 34.5 | 35.8 | 35.8 |

Time to first token is 0.98 and 0.99 times the Swift server's where it was 1.11 and 1.12 times
in the same session: 152 and 159 ms less. The line is met in this session, by a small margin
and in Low Power Mode; at full power the two are level
([below](#workload-5-at-full-power-with-both-changes)). Decode does not move.

The gate with the change ([`bench/vision/tower/gate.json`](bench/vision/tower/gate.json)): the
tower's embeddings are now the same sums in another kernel's order, and all three answers part
from mlx-vlm's, each at a tie. The first as before (third token, both −0.75); the second at its
fourth token (" several" where mlx-vlm has " the", both −0.75 in mlx-vlm's own log
probabilities); the third at its 18th token, a digit of a coordinate ("6" where mlx-vlm has
"8"), where mlx-vlm's log probabilities are −1.5 and −1.625, one bfloat16 step apart. The gate
passes under milestone 4's rule, with no answer equal to the end where two were before; the
prompts' token counts are equal as before.

Tried on the tower and not kept (the tower alone, 487 to 491 ms as it was): MLX's compiled
function around the RMS norms, 468 to 471 ms but its output differs from the plain one by up to
1.84 in the embeddings; around the rotation, 483 ms. What the exact arithmetic costs, for
reference: the rotation 38 ms, the norms computed in float32 as mlx-vlm computes them 51 ms.

Files: [`bench/vision/tower/`](bench/vision/tower/).

Size: serve with Gemma 4 added is 12,496,384 bytes (the `size` profile without MLX's CPU
backend, from 11,932,944 with Qwen3.5 alone). The Swift server with `MLXVLM` linked is
54,130,016 bytes plus its resource bundles (4,720,637 bytes); mlx-vlm's is the Python
environment it was installed into (793,133,290 bytes in its files, with transformers, SciPy and
OpenCV, which it requires). Against the thresholds of the size line: 0.21 times the Swift
server's, 0.016 times mlx-vlm's environment.

Commands, with the servers built as above:

```sh
python -m venv py && py/bin/pip install mlx-vlm==0.8.3 'tokenizers<1'
py/bin/python tools/bench/bench.py gate --images --model <dir> --out res-gate --server mlx-vlm --server serve \
   --command 'mlx-vlm={python} -m mlx_vlm.server --model {model} --port {port} --top-logprobs-k 5' \
   --command 'serve=target/size/mlx-rt-serve --model {model} --port {port}'
py/bin/python tools/bench/bench.py run --server serve --model <dir> --out res5 --workloads 5 --runs 5 \
   --command 'target/size/mlx-rt-serve --model {model} --port {port}'
py/bin/python tools/bench/bench.py run --server mlx-vlm --model <dir> --out res5 --workloads 5 --runs 5
py/bin/python tools/bench/bench.py run --server swift --model <dir> --out res5 --workloads 5 --runs 5 \
   --command '<dd>/Build/Products/Release/swift-server --model {model} --port {port}'
py/bin/python tools/bench/bench.py table res5
```

### Workload 5 at full power, with both changes

The session above again with the machine at full power: serve before either change (2152a11),
with the tower's change alone (6d1c9ff), with the decode change alone
([below](#the-same-copies-on-gemma-4)), with both (05f6d98), the Swift server and mlx-vlm, in
that order, two rounds of 5 runs.

| Measure | Round | serve before | the tower's change | the decode change | both | swift | mlx-vlm |
|---|---|---:|---:|---:|---:|---:|---:|
| 5. time to first token, ms (median) | 1 | 821.7 | 699.9 | 825.5 | 701.5 | 704.2 | 810.1 |
| | 2 | 822.9 | 702.4 | 827.3 | 706.3 | 705.8 | 811.4 |
| 5. time to first token, ms (p95) | 1 | 826.9 | 701.2 | 827.5 | 703.8 | 704.9 | 813.8 |
| | 2 | 825.3 | 706.6 | 828.1 | 707.8 | 707.1 | 812.1 |
| against swift's run of the same round | 1 | 1.167 × | 0.994 × | 1.172 × | 0.996 × | – | 1.150 × |
| | 2 | 1.166 × | 0.995 × | 1.172 × | 1.001 × | – | 1.150 × |
| 5. decode after the image, tok/s (median) | 1 | 49.6 | 49.7 | 57.8 | 57.9 | 56.1 | 58.2 |
| | 2 | 49.6 | 49.5 | 57.0 | 57.0 | 55.9 | 57.9 |
| against mlx-vlm's run of the same round | 1 | 0.851 × | 0.853 × | 0.992 × | 0.993 × | 0.963 × | – |
| | 2 | 0.857 × | 0.854 × | 0.984 × | 0.985 × | 0.966 × | – |

Time to first token with both changes is 701.5 ms against the Swift server's 704.2 and 706.3
against 705.8: 0.996 and 1.001 times. The threshold is 1.0: met in the first round by 2.7 ms,
missed in the second by 0.5 ms. At full power serve is level with the Swift server and not
ahead of it: the ten runs of each lie in the same range (699.3 to 708.0 ms and 700.7 to 707.3). The 1 to 2 % of the Low Power Mode session is not there, and what is left is
smaller than the 1.6 and 3.9 ms by which the two builds with the same tower differ in a round.
The change does what it did: 120 ms less than before, from 1.17 times the Swift server's (1.16
in the first session).

Decode after the image with both changes is 57.9 and 57.0 tok/s against mlx-vlm's 58.2 and
57.9: 0.99 and 0.98 times, from 0.85 and 0.86, and ahead of the Swift server's 56.1 and 55.9.

The image gate in this session ([`bench/vision/full-power/gate.json`](bench/vision/full-power/gate.json))
gives the answers of the sessions above: before the tower's change (with the decode change or
without it) two answers equal mlx-vlm's and the first parts at its third token; with the
tower's change (alone or with the decode change) all three part, at the same tokens and the
same ties (−0.75 and −0.75 twice, −1.5 and −1.625). It passes under milestone 4's rule.

Files: [`bench/vision/full-power/`](bench/vision/full-power/).

### Workload 5 on a second machine

Apple M3 Ultra 256 GB (macOS 26.4.1), the same binaries, checkpoint and harness: serve before
either change, with the tower's change alone, with the decode change alone, and the Swift
server, in that order, two rounds of 5 runs. Not measured there: the build with both changes,
and mlx-vlm. mlx-vlm's server answered every request with an error in the Python environment
made on that machine (fastapi 0.165.1 beside opentelemetry-api 1.46.0; the first machine's
environment has 1.45.3), so there is no mlx-vlm column, and the image gate, which compares
with mlx-vlm, was not run on this machine.

| Measure | Round | serve before | the tower's change | the decode change | swift |
|---|---|---:|---:|---:|---:|
| 5. time to first token, ms (median) | 1 | 533.6 | 523.9 | 531.8 | 498.3 |
| | 2 | 532.6 | 569.6 | 571.1 | 537.9 |
| 5. time to first token, ms (p95) | 1 | 537.8 | 524.5 | 535.4 | 501.9 |
| | 2 | 533.0 | 569.9 | 589.1 | 540.9 |
| against swift's run of the same round | 1 | 1.071 × | 1.051 × | 1.067 × | – |
| | 2 | – | 1.059 × | 1.062 × | – |
| 5. decode after the image, tok/s (median) | 1 | 101.5 | 101.2 | 110.7 | 116.9 |
| | 2 | 101.2 | 91.2 | 93.3 | 96.1 |
| against swift's run of the same round | 1 | 0.868 × | 0.865 × | 0.947 × | – |
| | 2 | – | 0.949 × | 0.971 × | – |

Something else slowed the machine in the second round, from the second run of the build with
the tower's change (523.2 ms, then 565 to 570) to the last run of the Swift server (537 to 541,
then 510.4): every server in between is 7 to 9 % slower and its runs spread (decode 87 to 106
tok/s). The first round, and the second round's first server, are the undisturbed numbers.

Time to first token is 1.05 times the Swift server's with the tower's change (523.9 ms against
498.3), from 1.07: missed on this machine. The M3 Ultra's GPU has no neural accelerators, so
MLX's kernel for them is not used and the change saves only the mask and the padding, 10 ms;
26 ms remain. Decode after the image with the decode change is 110.7 tok/s against the Swift
server's 116.9, 0.95 times, from 0.87: behind the Swift server here, where on the first
machine it is ahead.

In a later session mlx-vlm's server started on this machine (in an environment with
opentelemetry-api 1.45.3) and the image gate ran, main giving mlx-vlm's three answers; workload
5 ran on main and on the build before the tower's norms, without the Swift server and without
mlx-vlm: [Gemma 4 on the second machine](#gemma-4-on-the-second-machine).

Files: [`bench/vision/second-machine/`](bench/vision/second-machine/).

Workload 5 with mlx-vlm 0.8.4 and the Swift server on mlx-swift 0.33.1, on both machines, with
main at e69110b: [The other servers at their latest releases](#the-other-servers-at-their-latest-releases).

### The tower's norms of queries, keys and values

In each of the tower's 27 layers the queries, keys and values are normalized head by head
(`[1, 2394, 16, 72]` for the picture of workload 5): 81 norms a picture, the 66 ms of the stages
above. mlx-vlm computes them in float32 from element-wise operations (a cast, a square, a mean,
an addition, a reciprocal root, one or two products and a cast back), and serve's tower did the
same: 8 or 9 kernels a norm. MLX's RMS norm kernel sums in float32 too; given the float32 cast of
its input it does the same arithmetic in one kernel, with the squares summed in another order.
One norm on the Apple M6 32 GB at full power (MLX's Python package 0.32.5, the median of 5
rounds of 12 calls, the arms in turns; [`norm-op.jsonl`](bench/vision/tower-norms/norm-op.jsonl)):

| The norm of `[1, 2394, 16, 72]` in bfloat16 | ms | elements that differ from the first |
|---|---:|---|
| element-wise in float32, as before | 0.82 | – |
| MLX's kernel on the float32 cast, cast back: the change | 0.42 | 5 of 2,757,888, by one bfloat16 step |
| MLX's kernel on the bfloat16 input (not taken) | 0.21 | 721,591 of 2,757,888, by one step |

The tower now takes the second line. Workload 5 in one session at full power (`pmset`:
`lowpowermode 0`), serve before the change (05f6d98) and with it and the Swift server in turns,
the second round in the reverse order, 5 runs each:

| Measure | serve before, round 1 | round 2 | with the change, round 1 | round 2 | swift | |
|---|---:|---:|---:|---:|---:|---:|
| 5. time to first token, ms (median) | 700.6 | 699.6 | 672.3 | 671.1 | 703.6 | 704.9 |
| 5. time to first token, ms (p95) | 703.1 | 701.6 | 674.0 | 672.1 | 704.9 | 708.9 |
| against swift's run of the same round | 0.996 × | 0.992 × | 0.956 × | 0.952 × | – | – |
| 5. decode after the image, tok/s (median) | 57.96 | 57.96 | 57.95 | 57.97 | 56.78 | 56.59 |

28 ms less in both rounds (4.0 %), where 81 norms at 0.40 ms less each would be 32. Time to first
token is 0.956 and 0.952 times the Swift server's in this session, from 0.996 and 0.992: the line
is met by 31 and 34 ms where it was met by 3 and 5. Decode does not move. mlx-vlm was not run in this
session. On the Apple M3 Ultra 256 GB, measured since, the change gains nothing: 520.3 and
520.6 ms against 520.8 and 520.9 before it
([Gemma 4 on the second machine](#gemma-4-on-the-second-machine)).

The gate in the same session ([`bench/vision/tower-norms/gate.json`](bench/vision/tower-norms/gate.json)),
serve before the change and with it against mlx-vlm: before, all three answers part from
mlx-vlm's at the ties described above. With the change the second and the third answer are equal
to mlx-vlm's to the end again, and the first parts at its third token (" features" where mlx-vlm
has " is", both −0.75 in mlx-vlm's own log probabilities), as it did before the attention changed.
The embeddings still differ from mlx-vlm's by rounding (the attention's kernel, and now the order
of the norms' sums), so which side of a tie an answer takes is not a property to rely on. The gate
passes under milestone 4's rule; the prompts' token counts are equal (288, 290 and 294).

Files: [`bench/vision/tower-norms/`](bench/vision/tower-norms/).

## Against the thresholds

Each line against the better of the other two servers, as the design defines winning. Each line
starts with the session of 2026-12-09, in which the other servers ran at their latest releases
(the Swift server on mlx-swift-lm 3.33.0 and mlx-swift 0.33.1, mlx-lm 0.32.2 with mlx 0.32.5,
mlx-vlm 0.8.4) beside serve at e69110b, two rounds with ratios taken within a round:
[The other servers at their latest releases](#the-other-servers-at-their-latest-releases). What
follows "Before" is from the earlier sessions: the Swift server on mlx-swift 0.33.0, mlx-vlm
0.8.3, and the builds of serve named in each.

The session of 2026-12-26, serve at 0.3.3 and mlx-lm on mlx 0.33.0, every line on both machines
but vision: [Against the thresholds at 0.3.3](#against-the-thresholds-at-033). Two verdicts
changed there: start-up against the Swift server is missed in four starts of six (met in five of
six before), and the M6's KV pool is 1.25 × the run's tokens (1.00 × and 1.05 ×). 8 clients' tokens
a second on the M3 Ultra is still missed and further from the line, 0.98 × mlx-lm's (1.00 ×).

Since 2026-12-27 the peak memory line is held to the peak without what the prefix cache keeps,
given beside it, and its KV clause to the tokens the pool holds, those of the running requests
and those kept: [The memory thresholds with the prefix cache apart](#the-memory-thresholds-with-the-prefix-cache-apart).
On the M3 Ultra that is 1.05 × the Swift server's peak and 1.11 × the tokens held, both still
missed, from 2.16 × and 7.75 × the run's tokens; with the pools grown by an eighth for cached
blocks ([below](#the-pools-grown-for-cached-blocks-by-an-eighth)) 1.02 to 1.04 × and 1.07 ×, the
KV clause met.

| Measure | Threshold | Measured | |
|---|---|---|---|
| Single-stream decode | ≥ 0.98 × | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 30.9 and 31.1 against the Swift server's 31.0 and 31.0, 1.00 × in both rounds (mlx-lm 30.1 and 30.3). Before, against mlx-swift 0.33.0: 31.3 and 31.2 against 31.6 and 31.4 (swift) in one session: 0.99 × in both rounds, with the change of [Decode](#decode-a-step-sent-ahead-copied-the-kv-pools) (main in the same session 0.96 × and 0.97 ×; the run in the table above 30.3 against 31.7, 0.95 ×). Main in the [later session at full power](#main-measured-again-at-full-power): 31.9, and 31.5 and 31.5 against mlx-lm's 30.5 and 30.4 in one hold; the Swift server was not run on workload 1 there | 2026-12-09: met. Before: met |
| Single-stream prefill | ≥ 0.98 × | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 1146 and 1118 against the Swift server's 1053 and 1040, 1.09 × and 1.08 × (mlx-lm 950 and 948). Before, against mlx-swift 0.33.0: 1098 against 1098 (swift): 1.00 × (second run 1087: 0.99 ×; earlier runs 1049 and 1154: 0.96 × and 1.05 ×). Main in the [later session at full power](#main-measured-again-at-full-power): 1194 in one hold; 1113 and 1097 against mlx-lm's 944 and 940 in another, 1.18 × and 1.17 ×; the Swift server, the better of the two above, was not run on workload 1 there | 2026-12-09: met. Before: met in both runs of this session |
| Time to first token under concurrency, p95 | ≤ 0.5 × and under 1 s | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 604 and 588 ms against mlx-lm's 25350 and 24885 ms, 0.024 × (the Swift server 30650 and 30838). Before: 872 ms against 24489 ms (mlx-lm): 0.04 ×. Main in the [later session at full power](#main-measured-again-at-full-power): 688 ms (447 at the median); mlx-lm was not run on workload 2 there | 2026-12-09: met. Before: met |
| Throughput at 4 clients | ≥ 1.0 × | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 71.9 and 73.4 against mlx-lm's 65.0 and 65.8, 1.11 × and 1.12 ×. Before: 71.3 against 68.3 (mlx-lm): 1.04 ×. Main in the [later session at full power](#main-measured-again-at-full-power): 75.0, 75.0, 71.9, 73.5 and 71.9 in five runs of workload 3; mlx-lm was not run on workload 3 there (65.3 to 68.3 in the sessions above) | 2026-12-09: met. Before: met |
| Throughput at 8 clients | ≥ 1.15 ×, time per output token ≤ 1.0 × | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 105.6 and 108.1 tok/s against mlx-lm's 92.0 and 93.0, 1.148 × and 1.162 ×; time per output token at the 95th percentile 47.3 and 45.9 ms against 47.9 and 47.2, 0.99 × and 0.97 ×. Before: Time per output token at the 95th percentile: 46.9 and 46.8 ms against 47.9 ms (mlx-lm) in one session, 0.98 ×, with [prompts submitted together read at one pace](#8-clients-prompts-that-arrive-together-read-together) (51.6 ms without it, 1.08 ×; main 66.5 ms in an earlier session, 1.41 ×; the run in the table above 67.1 against 45.7 ms, 1.47 ×). Tokens per second: 107.5 against 93.0 in one session, 1.16 ×, with prompts read together; in the later session 103.5 and 100.5 against 92.8, 1.12 × and 1.08 × (104.0 and 103.6 without the pacing, 1.12 ×; main in the first session 104.6, 1.12 ×; the run above 104.0 against 91.5, 1.14 ×). Main in the [later session at full power](#main-measured-again-at-full-power), five runs of workload 3: 107.2, 107.0, 104.3, 103.0 and 104.3 tok/s, and 45.2, 45.4, 45.8, 46.5 and 45.6 ms at the 95th percentile; mlx-lm was not run on workload 3 there (91.5 to 94.6 tok/s and 45.7 to 47.9 ms in the sessions above), so neither clause is decided again | 2026-12-09: time per output token met; tokens per second missed in the first round (1.148 ×), met in the second. Before: time per output token met; tokens per second met in one session, missed in the next |
| Prefix reuse | turn 4 ≤ 0.2 × its cold time, and no slower than the others | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 0.058 × and 0.057 × its cold time; 123.4 and 122.9 ms against mlx-lm's 159.5 and 159.4, 0.77 ×. Before: 0.06 × and 133.4 ms against 159.7 ms (mlx-lm) in one session, 0.84 ×, with [the next turn resumed after the answer](#prefix-reuse-where-the-next-turn-resumes) (main in the same session 0.08 × and 178.8 ms, 1.12 ×; the run in the table above 0.08 × and 178 against 158 ms). Main in the [later session at full power](#main-measured-again-at-full-power): 133.4, 132.5 and 132.1 ms in three runs, 0.065 ×, 0.060 × and 0.061 ×; mlx-lm was not run on workload 4 there | 2026-12-09: met. Before: met |
| Vision (Gemma 4) | time to first token ≤ 1.0 × | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 662.6 and 671.5 ms against the Swift server on mlx-swift 0.33.1 (695.0 and 695.1) and mlx-vlm 0.8.4 (809.8 and 814.9): 0.953 × and 0.966 ×; the Swift server on mlx-swift 0.33.0 in the same hold 710.1 and 710.9 ms. Before: 825 ms against 710 ms (swift): 1.16 × (1.02 × mlx-vlm's 807). With the tower's attention on MLX's kernel for the neural accelerators, in a later session with the machine in Low Power Mode: 1185 ms against 1207 (swift) and 1187 against 1200, 0.98 × and 0.99 × (before the change in that session 1.11 × and 1.12 ×). At full power with that and the decode change: 701.5 ms against 704.2 (swift) and 706.3 against 705.8, 0.996 × and 1.001 × (before the changes in that session 1.17 ×). On the Apple M3 Ultra 256 GB, with the tower's change: 523.9 ms against 498.3, 1.05 ×. With [the tower's norms on MLX's RMS norm kernel](#the-towers-norms-of-queries-keys-and-values) as well, at full power: 672.3 ms against 703.6 (swift) and 671.1 against 704.9, 0.956 × and 0.952 ×; on the second machine the norms' change does not move it, 520.3 and 520.6 ms against 520.8 and 520.9 before it in [one later session](#gemma-4-on-the-second-machine), in which the Swift server did not run | 2026-12-09: met (on the second machine as well). Before: met at full power with the norms' change; missed on the second machine in its one session with the Swift server |
| Peak memory | ≤ 1.0 × without what the prefix cache keeps, given beside it; the KV pool within 10 % of the bytes of the tokens it holds, running and kept (until 2026-12-27: ≤ 1.0 × with it, and within 10 % of the run's tokens) | **[2026-12-27](#the-memory-thresholds-with-the-prefix-cache-apart)**: the peak without what the prefix cache keeps not measured on this machine; the pool of the 0.3.3 session, 400 blocks all holding tokens, is 1.00 × the tokens it holds. **[2026-12-10](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences)**, the fourth pass: 6.68 to 6.83 GiB in servers that ran workloads 1 and 2 first, and 6.56 to 6.68 GiB in servers that ran workload 3 alone, against main's 7.16 to 7.40 and 7.09 to 7.29 in the same holds (the kernel's maximum of each run): 1.15 to 1.18 × and 1.13 to 1.16 × the Swift server's 5.77 and 5.79, still missed. Without the snapshots that the prefix cache keeps for later requests, what holding the eight sequences takes is 5.94 GiB, 1.03 ×. Before, **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 7.33 and 7.38 GiB against the Swift server's 5.77 and 5.79, 1.27 ×, missed, in servers that ran workloads 1 and 2 before workload 3 (MLX's cache, sized by the largest step, 0.90 and 0.92 GiB); 0.60 × mlx-lm's 12.28. Pool: 1.00 × and 1.05 × the bytes of the run's tokens. Before, against mlx-swift 0.33.0: 7.16 GiB (second run 7.14) against 12.16 (mlx-lm; 12.44 in its second session): 0.59 ×, met; against 5.96 (swift, one request at a time): 1.20 ×, missed. With MLX's cache sized by the steps, the default since the [third pass](#peak-memory-third-pass-mlxs-cache-sized-by-the-steps-snapshots-bounded-keys-and-values-in-8-bits): 6.49 to 6.56 GiB in four runs of workload 3, 1.09 to 1.10 × (its base 6.55 to 7.04 in the same session), still missed; with `--snapshot-cache 0.1`, not a default, 5.85 to 5.93 GiB, 0.98 to 0.99 ×. Pool: 1.00 × the bytes of the run's tokens, all of its blocks held by the running requests, met. With the snapshots of generated tokens of [Prefix reuse](#prefix-reuse-where-the-next-turn-resumes): 7.54 GiB, 0.61 × and 1.26 × (without the third pass's changes). The two together, as main is now, in the [later session at full power](#main-measured-again-at-full-power), two rounds against the Swift server's 5.98 and 5.96 GiB in the same rounds: 6.86 and 6.91 GiB with the defaults, 1.15 × and 1.16 × (main before the third pass 7.33 and 7.30, 1.23 × and 1.22 ×), still missed; 6.24 and 6.31 GiB with `--snapshot-cache 0.1`, 1.04 × and 1.06 ×, no longer under; 5.75 and 5.74 GiB with `--snapshot-cache 0`, 0.96 ×, with no prefix resumed at all. The third pass's 1.09 to 1.10 × and 0.98 to 0.99 × were on a base without the snapshots of generated tokens. Pool: 1.00 × the bytes of the run's tokens in every run. mlx-lm was not run on workload 3 there | 2026-12-27: the KV clause met (1.00 ×); the peak without what is kept not measured. 2026-12-10: missed against swift (1.13 to 1.18 ×). 2026-12-09: missed against swift (1.27 ×); the KV clause met. Before: missed against swift only, with the defaults |
| Size | ≤ 0.5 × the Swift server's, ≤ 0.1 × mlx-lm's environment | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: serve with Gemma 4 (e69110b), 12.7 MB, against the Swift server on mlx-swift 0.33.1 built with Xcode 27.2 (34.4 MB with its resource bundles) and mlx-lm's new environment (498.9 MB): 0.37 × and 0.026 ×; built with Xcode 26.5 the Swift server is 60.2 MB (0.21 ×). Before: without MLX's CPU backend, as serve is built: 11.9 MB, 0.38 × and 0.030 ×; with it (the library's default features): 22.7 MB, 0.73 × and 0.057 × (the first run's build 0.74 × and 0.058 ×) | 2026-12-09: met. Before: met without the CPU backend; with it, half met |
| Start-up to first token | ≤ 0.5 × mlx-lm's, ≤ 1.0 × the Swift server's | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: one start a run in four rounds, serve 0.34, 0.84, 0.33 and 0.30 s against mlx-lm's 1.42, 1.21, 1.28 and 1.25 s: 0.24 ×, 0.69 ×, 0.26 × and 0.24 ×; against the Swift server's 4.04 s (its first start after the build), 0.32, 0.33 and 0.33 s: 0.08 ×, 2.58 ×, 0.997 × and 0.92 × ([Start-up with the latest releases](#start-up-with-the-latest-releases)). Before: 0.35 × and 0.77 ×. In the [later session at full power](#main-measured-again-at-full-power), one start each: main 0.62 and 0.66 s against mlx-lm's 1.27 and 1.28 s in one hold, 0.49 × and 0.52 ×; 0.64 and 0.66 s against the Swift server's 0.36 and 0.34 s, 1.75 × and 1.96 × | 2026-12-09: met in three rounds of four; missed against both in the second, where serve took 0.84 s. Before: met in the first session; in the later one at the threshold against mlx-lm and missed against swift |

The design asks for a base or Pro chip and a Max or Ultra chip. These are the base chip's results;
the Max or Ultra chip's are in [Second machine](#second-machine-apple-m3-ultra-256-gb).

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
- **Prefix reuse in absolute time** (178 against 158 ms in the run above; met since): the fourth
  turn resumed at the third prompt's last snapshot of the state, before the answer, and read the
  rest in two passes, the batcher ending a piece at the snapshot it keeps inside it. A snapshot is
  now kept inside a piece, and at the end of each block of generated tokens, so the turn resumes
  after the answer and reads 100 tokens in one pass, at the cost of one snapshot of the state per
  decoding sequence (0.50 GiB more at the peak at 8 clients). See
  [Prefix reuse](#prefix-reuse-where-the-next-turn-resumes).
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
  Those figures are from before each decoding sequence kept a snapshot of its own. On main, which
  has both: 6.86 and 6.91 GiB with the defaults, 1.15 × and 1.16 × the Swift server's 5.98 and
  5.96 in the same rounds, and 6.24 and 6.31 GiB with `--snapshot-cache 0.1`, 1.04 × and 1.06 ×;
  only `--snapshot-cache 0` is under it (5.75 and 5.74 GiB, 0.96 ×), and then no turn resumes a
  prefix ([Main, measured again at full power](#main-measured-again-at-full-power)).
  One request at a time, as the Swift server reads them, serve peaks at
  5.82 GiB, 0.98 × ([one request at a time](#peak-memory-against-the-swift-server-one-request-at-a-time)).
- **Vision** (1.16 ×): the tower's attention ran on the slower of MLX's two kernels for it,
  because of a mask of zeros; see
  [where the time to first token goes](#where-the-time-to-first-token-goes-the-towers-attention).
  serve's decode on the same model is also behind (0.85 × mlx-vlm's), which is the cost of its
  decoding step and not the picture's.
- **Start-up against swift** (1.75 × and 1.96 × in the later session, 0.77 × in the first): serve's
  own start did not move (0.65 s to the first token in the table at the top, 0.60 to 0.66 s in the
  later session). The Swift server's 0.85 s is the first session's one start; its starts in the
  files of the sessions since took 0.31 to 0.38 s. What serve's 0.6 s is made of is not measured.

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
| Rust (serve, MLX RT, tokenizers, minijinja, the HTTP server) | 3,709,162 | 3,709,474 |
| Oniguruma (the tokenizer's regular expressions) | 472,280 | 472,280 |
| system stubs, load commands, alignment | 448,004 | 286,816 |
| **executable** | **22,700,928** | **11,932,944** |
| against the Swift server's 31,011,938 | 0.73 × | 0.38 × |
| against mlx-lm's environment, 398,256,009 | 0.057 × | 0.030 × |

Since then the `tokenizers` crate went from 0.22 to 1.0 (#109): Oniguruma is gone, and `fancy-regex` matches the
patterns with a look-ahead in its place. Built the same way before and after on one machine (Rust 1.97.1), the
executable went from 13,655,216 to 13,322,000 bytes.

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
and 68.7 ms of time per output token against 67.6 to 68.2. Measured again with the builds
alternating run by run, they read the same: the gap was the order of the runs
([Without MLX's CPU backend, again](#without-mlxs-cpu-backend-again-no-gap-when-the-builds-alternate)).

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

### The same copies on Gemma 4

serve decoded Gemma 4 after an image at 50.0 tok/s where mlx-vlm's server read 58.8 and the Swift
server 56.2 ([Vision](#vision-gemma-4-with-an-image-workload-5)): 0.85 ×, a larger gap than on
Qwen3.5. Measured apart on the same machine, with a probe that is not in the repository (the
batcher on the checkpoint with switches for parts of the step, and the same parts of mlx-vlm's
model in Python), one sequence after the prompt with the image:

| A decoding step, ms a token | mlx-vlm 0.8.3 | serve's model in the batcher |
|---|---:|---:|
| whole, sent ahead | 17.27 | 20.16 |
| whole, waited for | 18.18 | – |
| without attention (the queries only: no keys, values or cache) | 15.22 | 15.32 |
| without the layers (embedding, final norm, the scores) | 2.83 | 2.83 |

Everything but attention costs the two the same; attention costs 2.1 ms in mlx-vlm and 4.8 ms
here. The kernel is not it: the 30 layers' paged attention at 470 positions takes 1.03 ms in
all, MLX's own kernel on contiguous keys 1.05 ms. The rest is the cache: every step writes one
token's keys and values into 60 pools (the keys and the values of 30 layers), and a step sent
ahead found them held by the step before and copied each whole, as above.

The parts of the batcher's step with the writes and the kernel switched off, in a later session
in which the machine was in Low Power Mode (every server about 1.6 times slower than in the
tables above, so these compare with each other only):

| The batcher's step on Gemma 4, ms a token | sent ahead (as serve does) | waited for |
|---|---:|---:|
| whole | 31.76 (again 31.23) | 28.54 |
| without the cache's writes | 27.36 | 26.43 |
| without the attention kernel | 27.10 | – |
| without both | 24.87 | – |
| without attention | 24.90 | – |

Sent ahead, the writes cost 4.4 ms of the step; waited for, 2.1 ms, and the whole step is 3.2 ms
shorter than sent ahead: the copies. With the pools left out of the evaluation of a step sent
ahead (the change above; nothing in the Gemma 4 example changes), workload 5 in that session,
serve before (2152a11) and with the change, the Swift server and mlx-vlm alternated, two rounds
of 5 runs:

| Measure | serve before, round 1 | round 2 | with the change, round 1 | round 2 | swift | | mlx-vlm | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5. decode after the image, tok/s (median) | 31.8 | 31.8 | 35.7 | 35.6 | 34.4 | 34.5 | 35.8 | 35.8 |
| against mlx-vlm's run of the same round | 0.89 × | 0.89 × | 1.00 × | 0.99 × | 0.96 × | 0.96 × | – | – |
| 5. time to first token, ms (median) | 1337 | 1345 | 1347 | 1339 | 1207 | 1200 | 1315 | 1304 |

Decode after an image is level with mlx-vlm's (0.997 and 0.995 ×) and ahead of the Swift
server's; time to first token does not move (no step is sent ahead before the first token). The
image gate gives the same three answers as before the change
([`decode/gemma4/gate.json`](bench/decode/gemma4/gate.json)). The absolute numbers are those of
Low Power Mode and are not the table of the Vision section, and the ratio before the change
(0.89 ×) is not the 0.85 × measured at full power. The session repeated at full power
([above](#workload-5-at-full-power-with-both-changes)): 57.8 and 57.0 tok/s against mlx-vlm's
58.2 and 57.9, 0.99 and 0.98 times, from 0.85 and 0.86 before the change in that session, and
ahead of the Swift server's 56.1 and 55.9. On the Apple M3 Ultra 256 GB
([above](#workload-5-on-a-second-machine)) 110.7 tok/s against the Swift server's 116.9, 0.95
times, from 0.87; mlx-vlm was not measured there.

Files: [`decode/gemma4/`](bench/decode/gemma4/).

## Decode step: fewer GPU operations a step

After the change above serve decoded at 0.99 × the Swift server's speed on the Apple M6 32 GB, and
at 0.94 × on an Apple M3 Ultra 256 GB (110.5 against 117.3 tok/s; macOS 26.4.1, the same model,
harness and build settings). The faster the GPU, the more of a decoding step is the fixed cost of
each of its operations, and the batched step had more of them than it needed.

What a step is made of, on the M6 (`decode_parts --whole`, one sequence at 576 positions, 100
steps; [`decode-step/m6/`](bench/decode-step/m6/)):

- The batched step is 1237 MLX operations where the engine's is 1115
  ([`census.txt`](bench/decode-step/m6/census.txt), counted from MLX's printed graph with a
  temporary patch that is not in the repository). The difference is the pooled state: two casts in
  every gated delta layer for a convolution state kept in float32, the reshapes and scatters of the
  paged cache, and the attention kernel in two parts.
- Sent ahead, as the batcher decodes, the batched step took 32.12 ms against the engine's 31.60.
  With the gated delta layers on the engine's state it took 31.54 ms; with the attention layers
  on the engine's cache 32.13 ms. On this machine the whole difference is in the gated delta
  layers ([`whole-1.txt`](bench/decode-step/m6/whole-1.txt)).
- The host is not the limit: with a step as one command buffer (`--split`), building takes
  0.4 ms and encoding 1.1 ms of a 33.6 ms step, as for the engine (0.3 and 1.0 ms) and for
  mlx-lm (0.5 and 1.0 ms; `tools/bench/mlxlm_step.py`).
- mlx-lm's own step at the same position: 31.84 ms sent ahead for one sequence, 45.32 ms for
  eight, where the batched step took 45.14 ms.

The same on the M3 Ultra ([`decode-step/m3-ultra/`](bench/decode-step/m3-ultra/)), where the
operations are the same 1237 and 1115 and a step is a quarter as long:

- Sent ahead, the batched step took 9.12 ms against the engine's 7.83. With the gated delta layers
  on the engine's state it took 7.79 ms; with the attention layers on the engine's cache 8.85 ms
  ([`whole-1.txt`](bench/decode-step/m3-ultra/whole-1.txt)). The difference is again the gated
  delta layers', and it is 1.3 ms of 9.1 where the M6's was 0.5 of 32.1.
- With a step as one command buffer, building takes 0.5 ms and encoding 1.8 ms of a 12.0 ms step,
  as for the engine (0.4 and 1.6 ms) and for mlx-lm (0.7 and 1.6 ms).
- mlx-lm's own step: 8.16 ms sent ahead for one sequence, 13.41 ms for eight, where the batched
  step took 15.47 ms.

Three changes, each computing bit for bit what was computed before:

- **One kernel for a decoding step of the gated delta layers' convolution**
  (`examples/qwen35/src/conv_step.rs`). A step concatenated the kept inputs with the new one,
  convolved, applied SiLU, sliced and copied what to keep, and in the batched path cast the state
  from float32 and back: seven operations a layer, 24 layers. One Metal kernel now does the same
  arithmetic in the same order and element types (the products summed in float32 from the oldest
  position, as MLX's depthwise convolution does; the sigmoid as MLX's) and writes the next state
  in the type it found. A test compares its bits with the operations'.
- **Fewer query heads per threadgroup in the paged attention when few sequences decode**
  (`crates/mlx-rt/src/serve/paged.rs`). The kernel served all the query heads of one key head from
  one threadgroup, reading each key once: for one sequence of this model, 4 threadgroups a
  partition. It now narrows the groups until there are 64 threadgroups, and passes no array of
  zeros for sinks it does not have. The partitions are counted as before, so the result has the
  same bits whatever the grouping, which the tests check.
- **Two multiplications folded away** (`examples/qwen35/src/model.rs`): the scales of the gated
  delta layers' normalized queries and keys are the normalization's weight, and the attention's
  output times the sigmoid of its gate is one compiled kernel. 56 operations fewer a step.

One sequence, sent ahead as the batcher sends it, each build twice in alternation
([`variants.txt`](bench/decode-step/m6/variants.txt)):

| Apple M6 32 GB, ms a step | before | the convolution kernel alone | the attention grouping alone | both | all three |
|---|---:|---:|---:|---:|---:|
| batched, one sequence | 31.98, 31.82 | 31.44, 31.37 | 31.69, 31.70 | 31.32, 31.44 | 31.30, 31.48 (before, in that session: 31.86, 32.00) |
| the engine, sent ahead | 31.76, 31.64 | 31.45, 31.45 | 31.50, 31.52 | 31.40, 31.43 | 31.42, 31.43 (31.60, 31.55) |
| batched, eight sequences | 43.70 | – | – | 43.09 | 43.47 (44.26) |

| Apple M3 Ultra 256 GB, ms a step | before | the convolution kernel alone | the attention grouping alone | both | all three |
|---|---:|---:|---:|---:|---:|
| batched, one sequence | 9.12, 9.08 | 7.75, 7.92 | 8.86, 8.80 | 7.50, 7.60 | 7.67, 7.46 |
| the engine, sent ahead | 7.81, 7.73 | 7.39, 7.47 | 7.83, 7.81 | 7.34, 7.35 | 7.33, 7.28 |
| batched, eight sequences | 16.51, 15.48 | – | – | – | 12.83, 12.88 |

On the M3 Ultra ([`variants.txt`](bench/decode-step/m3-ultra/variants.txt): six builds in one
session, the second round in reverse order) the batched step of one sequence goes from 9.1 ms to
7.5 to 7.7 ms, 0.2 to 0.3 ms from the engine's, which the convolution kernel takes from 7.8 to
7.4 ms; mlx-lm's is 8.16 ms. Eight sequences go from 15.5 to 16.5 ms to 12.8 to 12.9 ms; mlx-lm's
step is 13.41 ms. The convolution kernel is most of it. The folded multiplications do not show at
this level: all three and the first two are within the 0.2 ms the two runs of one build differ
by. The machine is shared, and single rows of single runs in these files are off by more: the two
hybrid steps in the first run of the build with the projections joined, the engine's rows in
[`parts-after.txt`](bench/decode-step/m3-ultra/parts-after.txt), and the first run of eight
sequences before (21.29 ms sent with the pools, and probably the 16.51 ms of the table).

The M6 was at full power for its step profile, the table above, workload 1 and the gate below, and
in Low Power Mode for workloads 3 and 4, as said there.

Workload 1, serve before (eb7c1cc: the change above with the measuring tool) and after, and the
Swift server, alternated in one session on each machine, the second round in reverse order, 5
runs each:

| 1. decode, tok/s (median) | before, round 1 | round 2 | after, round 1 | round 2 | swift, round 1 | round 2 |
|---|---:|---:|---:|---:|---:|---:|
| Apple M3 Ultra 256 GB | 110.5 | 99.4 (runs 110.3, 111.1, 99.4, 83.2, 82.6: disturbed) | 117.5 | 117.8 | 117.3 | 117.5 |
| against swift's run of the same round | 0.94 × | – | 1.00 × | 1.00 × | – | – |
| Apple M6 32 GB | 31.47 | 31.38 | 31.72 | 31.71 | 31.77 | 31.77 |
| against swift's run of the same round | 0.99 × | 0.99 × | 1.00 × | 1.00 × | – | – |

The runs of one build are within 0.3 tok/s of each other on the M3 Ultra (but for the disturbed
round) and within 0.2 on the M6. Prefill did not move (M3 Ultra 1042 and 1042 before, 1043 and
1048 after; M6 1102 and 1060 before, 1126 and 1083 after).

Workloads 3 and 4 on the M3 Ultra, two rounds each, alternated:

| Apple M3 Ultra 256 GB | before, round 1 | round 2 | after, round 1 | round 2 |
|---|---:|---:|---:|---:|
| 3. 4 clients, output tok/s (median) | 132.1 | 132.4 | 134.0 | 133.6 |
| 3. 4 clients, time per output token, ms (p95) | 23.1 | 23.0 | 22.6 | 22.7 |
| 3. 8 clients, output tok/s (median) | 165.9 | 166.0 | 167.2 | 167.1 |
| 3. 8 clients, time per output token, ms (p95) | 39.9 | 40.0 | 39.7 | 39.7 |
| 4. turn 4, time to first token, ms (median) | 179 | 178 | 169 | 169 |
| 4. the same prompt cold, ms (median) | 2358 | 2357 | 2357 | 2356 |

On the M6 workloads 3 and 4 ran while the machine was in Low Power Mode, which slows it by about
1.6 ×: their absolute numbers are not results. Before and after in that one session, two rounds
each, alternated: output at 4 clients 1.00 × and 0.99 ×, at 8 clients 1.00 × and 1.00 ×, turn 4's
time to first token 1.00 × and 1.03 ×: not worse within the rounds' spread.

Correctness gate ([`m6/gate.json`](bench/decode-step/m6/gate.json),
[`m3-ultra/gate.json`](bench/decode-step/m3-ultra/gate.json)): on the M6 the same answers as
serve before the change. On the M3 Ultra the scores themselves were compared on the model, before
and after: 12 greedy steps after each of five prompts of 1 to 700 tokens hash to the same bits,
the engine's scores and the batcher's
([`m3-ultra/bits.txt`](bench/decode-step/m3-ultra/bits.txt)). On both machines one answer of
three differs from mlx-lm's server at its 10th token, where mlx-lm's two best scores are one
bfloat16 step apart: read on the M3 Ultra, "To" at 22.75 and "A" at 22.625
([`m3-ultra/tie.txt`](bench/decode-step/m3-ultra/tie.txt)). On the M6 serve reads "A" and
mlx-lm's server "To"; on the M3 Ultra the other way round, and mlx-lm run step by step there
reads "To" as serve does, and the same 32 tokens for each of the three prompts.

Tests on the M3 Ultra at this change: the paged cache's 7, the convolution kernel's, the batch's
5 and the layers' 10 pass.

Tried and not kept here: joining the projections that read the same input (the attention's
query, key and value; the gated delta layers' four; the MLP's gate and up) into one quantized
matrix product each at load time, about 120 operations fewer a step. On the M3 Ultra it adds to the
three changes: decode 119.2 and 118.8 tok/s (1.02 × and 1.01 × the Swift server's), 4 clients
136.7 and 136.8 tok/s, 8 clients 171.5 and 171.8, turn 4 164 ms, the cold prompt 2301 ms; on the
M6 decode 31.90 and 31.90 tok/s (at full power); a step on the M3 Ultra 7.33 and 7.28 ms for one
sequence, 12.44 and 12.45 ms for eight. But it does not compute the same bits (the hashes in
`bits.txt` differ): on the M3 Ultra the gate's second answer takes "A" at the 10th token, the
other side of the tie above, follows mlx-lm's server from there and leaves it near the end ("and
takes" for "from day"), which is the answer serve gives on the M6 with and without this change.
Whether that later token is another tie has not been read from the scores: mlx-lm run step by
step takes "To" at the 10th token on this machine and does not reach it. So it is left out.

Not measured: mlx-lm's scores at that later token (its step run along the server's tokens would
give them), and workloads 3 and 4 on the M6 at full power.

Files: [`decode-step/`](bench/decode-step/).

```sh
decode_parts <dir> --whole --pool 256 [--sequences 8] [--split]
py/bin/python tools/bench/mlxlm_step.py <dir> [--sequences 8]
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

- *Snapshots inside a piece.* A model that keeps its state at positions inside a piece
  (`BatchModel::keeps_state_inside`, `Span::keep`, `CacheView::keep_state`) is asked for it
  there, and the batcher no longer ends a piece at a snapshot. The Qwen3.5 example runs the
  gated delta recurrence in parts that end at those positions and keeps the memory and the
  convolution's window at each; everything else is computed over the whole piece. This is the
  first change of [Prefix reuse](#prefix-reuse-where-the-next-turn-resumes), and the code is
  that one's. The builds of the first tables below had it in a version of their own, the same
  recurrence in parts, in which a span with snapshots inside it was read as a batch of its own;
  the code as it is now is the one measured
  [with the first-piece rule](#prefill-with-the-first-piece-rule-on-the-second-machine).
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
of them has the first-piece rule yet: the build with it is measured
[further down](#prefill-with-the-first-piece-rule-on-the-second-machine). One session, workload 1, five runs, two rounds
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
is what the first-piece rule above is for, added after these runs; with it the bold figures are
gone ([below](#prefill-with-the-first-piece-rule-on-the-second-machine)). MLX's cache of free buffers grew from 0.78 to 1.32 GiB with the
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
from 0.92 × to 1.01 × of mlx-lm's with the yield points (3.5 %, from 0.97 × to 1.00 ×, in the
build [with the first-piece rule](#prefill-with-the-first-piece-rule-on-the-second-machine)),
and cost 0 to 4 % against the base on the M6 at full power, where prefill stays 1.13 × to
1.19 × of mlx-lm's of the same rounds. serve keeps them on. A time is the wrong measure for the first machine, which wants pieces of about
512 tokens whatever they take: see the open questions.

**Correctness.** The gate gives the same answers as before on both machines: on the M3 Ultra two
of three equal to mlx-lm's and the third differing at its 10th token, as the base's there, for
the builds with lone steps and with yield points sending ahead
([`m3-ultra/gate-lone.json`](bench/prefill/m3-ultra/gate-lone.json),
[`gate-sent.json`](bench/prefill/m3-ultra/gate-sent.json)), and for the build with the
first-piece rule in the [later session](#prefill-with-the-first-piece-rule-on-the-second-machine);
on the M6 the same answers as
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

### Prefill with the first-piece rule, on the second machine

The build with the rule, measured on the Apple M3 Ultra 256 GB in a later session: this change
at 1bb3bea, which has main at 610a3d3 merged into it and so main's snapshots inside a piece,
against main at 610a3d3, the same build with `--alone-step-ms 0`, and mlx-lm. Five runs, two
rounds, the servers in turn and in the opposite order in the second round; workload 1 in one
hold of the machine's GPU, workloads 3 and 4 a round a hold
([`rule-*.json`](bench/prefill/m3-ultra/)):

| Measure | main | this change | `--alone-step-ms 0` | mlx-lm |
|---|---:|---:|---:|---:|
| 1. prefill of 4096 tokens, tok/s (median), two rounds | 1093, 1091 | 1179, 1181 | 1140, 1141 | 1176, 1176 |
| against mlx-lm | 0.93 × | 1.00 × | 0.97 × | |
| 1. decode, tok/s (median) | 117.7, 117.5 | 117.6, 117.3 | 117.5, 117.5 | 96.5, 96.6 |
| 3. 4 clients, output tok/s (median) | 131.0, 131.0 | 138.0, 138.0 | 138.1, 138.1 | 133.3, 133.2 |
| 3. 4 clients, time per output token, ms (p95) | 14.2, 14.2 | 14.3, 14.2 | 14.2, 14.2 | 16.9, 16.9 |
| 3. 8 clients, output tok/s (median) | 168.6, 168.6 | 178.0, 177.9 | 177.9, 178.0 | 177.8, 177.6 |
| 3. 8 clients, time per output token, ms (median) | 15.6, 15.6 | 15.7, 15.7 | 15.7, 15.7 | 18.8, 18.8 |
| 3. 8 clients, time per output token, ms (p95) | 15.7, 15.7 | 15.7, 15.7 | 15.7, 15.7 | 18.8, 18.8 |
| 3. peak footprint at 8 clients, GiB | 8.26, 8.26 | 8.39, 8.29 | 8.36, 8.29 | 12.84, 12.90 |
| 4. turn 4 time to first token, ms (median) | 155.9, 156.6 | 136.7, 137.0 | 136.5, 136.9 | 126.0, 125.9 |
| 4. cold time to first token, ms (median) | 2248, 2249 | 2071, 2071 | 2154, 2154 | 2093, 2094 |

The five runs of a round: main 1086 to 1094 tok/s, this change 1176 to 1192, without lone steps
1138 to 1142, mlx-lm 1169 to 1182. Prefill is level with mlx-lm's, 8 % over main's; without the
lone steps it is 4 % over main's, about half of the gain, which is the yield points sending
ahead (main has the snapshots inside a piece already). With the rule the eight streams of a run
take the same time per output token as on main, 15.7 ms at the 95th percentile, where the build
before the rule read 42.3 ms; at 4 clients 14.2 and 14.3 ms against 14.2. Tokens per second are
5 % over main's at 4 clients and 6 % at 8, with or without lone steps: 1.04 × mlx-lm's at 4
clients, and level with it at 8 (178.0 and 177.9 against 177.8 and 177.6), where the threshold
is 1.15 ×. Turn 4's first token comes after 137 ms against main's 156 (mlx-lm 126), again with
or without lone steps; the cold prompt of workload 4 is read 8 % sooner with them and 4 %
without. Workload 2 was not run in this session. Main's later changes (the third memory pass
among them) were merged into this one after it; that head passes the batcher's, the paged
cache's and serve's tests on this machine and was not measured on it again. It was measured on
the first machine, [below](#the-head-after-mains-third-memory-pass-on-the-first-machine).

The gate on this machine, for the build and for it with `--alone-step-ms 0`
([`rule-gate.json`](bench/prefill/m3-ultra/rule-gate.json),
[`rule-gate-alone-0.json`](bench/prefill/m3-ultra/rule-gate-alone-0.json)): the three answers
are, character for character, those main gave in the same session, two of them mlx-lm's and
one parting from it at its 10th token as before.

### The head after main's third memory pass, on the first machine

This change with main at 65524c6 merged into it (e22ec58) against main at 65524c6, on the Apple
M6 32 GB at full power: with the third memory pass MLX's cache is sized by the largest step, and
a lone step is a larger step. Three holds of the machine in one session, five runs an arm, the
two builds in turn and in the opposite order in the second round. In the first two holds each
server ran workload 1, then workload 3, then workload 4, so that workload 3 came after a prompt
read in lone steps; in the third it ran workload 3 only
([`m6/merged-*.json`](bench/prefill/m6/)):

| Measure | main | this change |
|---|---:|---:|
| 1. prefill of 4096 tokens, tok/s (median), two rounds | 1190, 1084 | 1117, 1118 |
| 1. prefill, the first run and the fifth | 1190, 1192; 1163, 1069 | 1188, 1112; 1185, 1104 |
| 1. decode, tok/s (median) | 31.8, 31.2 | 31.4, 31.4 |
| 3 after 1. 8 clients, output tok/s (median) | 109.2, 102.9 | 105.7, 105.3 |
| 3 after 1. 8 clients, time per output token, ms (p95) | 46.0, 46.6 | 46.1, 46.1 |
| 3 after 1. peak footprint at 8 clients, GiB | 7.10, 6.86 | 7.12, 6.86 |
| 3 after 1. the largest step, GiB | 0.69, 0.60 | 0.89, 0.89 |
| 3 after 1. MLX's cache at the most, GiB | 0.70, 0.62 | 0.91, 0.90 |
| 3 after 1. MLX's peak, GiB | 6.82, 6.69 | 6.75, 6.75 |
| 3 alone. 8 clients, output tok/s (median) | 101.0, 103.2 | 103.1, 103.9 |
| 3 alone. 8 clients, time per output token, ms (p95) | 47.7, 46.5 | 47.3, 46.8 |
| 3 alone. peak footprint at 8 clients, GiB | 6.93, 6.89 | 6.99, 7.10 |
| 3 alone. the largest step, GiB | 0.60, 0.60 | 0.72, 0.72 |
| 3 alone. MLX's cache at the most, GiB | 0.62, 0.62 | 0.72, 0.72 |
| 3 alone. MLX's peak, GiB | 6.69, 6.69 | 6.75, 6.75 |
| 4. turn 4 time to first token, ms (median) | 132.7, 133.1 | 123.3, 123.1 |
| 4. cold time to first token, ms (median) | 2081, 2187 | 2169, 2161 |

The largest step is larger with this change: 0.89 GiB against 0.60 to 0.69 once a prompt has
been read in lone steps, 0.72 against 0.60 in a server that ran workload 3 only, and MLX's
cache, sized by it, holds 0.10 to 0.28 GiB more at the most. The peak footprint at 8 clients
does not follow it after workload 1 (7.12 and 6.86 GiB against 7.10 and 6.86), and in the
server with workload 3 only it read 0.06 and 0.21 GiB over main's (6.99 and 7.10 against 6.93
and 6.89), inside the 6.86 to 7.10 GiB main itself read in its four arms of this session. The
pools, the snapshots and what the budget held are the same in all eight arms. After workload
4's conversation alone, two conversations a server
([`merged-resume-*.json`](bench/prefill/m6/)), the largest step was 0.88 GiB against 0.38 and
MLX's peak 6.56 GiB against 6.06: a server that reads long prompts one at a time takes about
half a GiB more at the most with this change than without. How much of that is the lone
steps and how much the yield points sending ahead (the step is larger in the server that ran
workload 3 only, too) was not separated: `--alone-step-ms 0` was not run in this session.

Tokens per second at 8 clients, 105.7, 105.3, 103.1 and 103.9 against main's 109.2, 102.9,
101.0 and 103.2, and the time per output token at the 95th percentile, 46.1 to 47.3 ms against
46.0 to 47.7, are inside main's spread. Workload 1's prefill fell from the first run to the
fifth in both of this change's rounds and in main's second, as in the sessions above, and
main's first round held 1190; the medians do not order the two builds. Turn 4's first token
comes after 123 ms against 133, with 2336 of its 2436 tokens found cached by both. The gate's
three answers are main's of the same session
([`merged-gate.json`](bench/prefill/m6/merged-gate.json),
[`merged-gate-main.json`](bench/prefill/m6/merged-gate-main.json)).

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

**With the snapshots of generated tokens.** The base of this pass (070daa7) did not have the
snapshots of generated tokens of [Prefix reuse](#prefix-reuse-where-the-next-turn-resumes); main
has both. Measured together in a later session at full power, two rounds of five runs with the
Swift server run again in each (5.98 and 5.96 GiB): 6.86 and 6.91 GiB with the defaults, 1.15 ×
and 1.16 ×, where this pass read 6.49 to 6.56 GiB and 1.09 to 1.10 ×; 6.24 and 6.31 GiB with
`--snapshot-cache 0.1`, 1.04 × and 1.06 ×, where it read 5.85 to 5.93 GiB and 0.98 to 0.99 ×;
5.75 and 5.74 GiB with `--snapshot-cache 0`, 0.96 ×, as here. So on main the answer to the
question above is: under 1.0 × only with no snapshots at all, and then no turn resumes a prefix
(workload 4's fourth turn takes its cold time). The table and the counters are in
[Main, measured again at full power](#main-measured-again-at-full-power).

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

## Prefix reuse: where the next turn resumes

Workload 4 is one conversation of four turns; the fourth prompt, 2436 tokens, is the third turn's
prompt, its answer (32 tokens) and a new user turn. Its line: turn 4's first token within 0.2 × of
its cold time, and no later than the others' (mlx-lm 158 to 160 ms on this machine; the Swift
server keeps no prefix).

A model with state (Qwen3.5's gated delta layers) can resume a prefix only where the batcher kept
a snapshot of that state: every 16 blocks of a prompt and at its last full block. Timed inside
serve (a build that prints the times, one run of workload 4): at main turn 4 resumed at 2304, the
end of the third prompt's last full block, and read the other 132 tokens in two passes, 128 and 4,
because the batcher ended a piece at every point where it keeps a snapshot (here 2432, the end of
the fourth prompt's last full block); the passes took 116 and 42 ms, and its first token came
166 ms after the request.

Two changes:

- **A snapshot inside a piece** (`BatchModel::keeps_state_inside`, `Span::keep`,
  `CacheView::keep_state`, `PagedCache::take_kept`): a model that can keep its state at positions
  inside a piece is given them, and the batcher no longer ends a piece there. The Qwen3.5 example
  runs the gated delta recurrence in parts at those positions and keeps its state and the
  convolution's window at each. Turn 4 is read in one pass of 132 tokens; its first token comes
  153 ms after the request. A pass costs about 42 ms however short (one of 4 tokens near that
  position took 42 ms, one of 27 took 53), and its time rises in steps at multiples of 32
  tokens: passes of 114, 123 and 128 tokens there took 117, 119 and 121 ms, one of 132 took 143.
  One pass saves the second one's 42 ms, of which the 4 tokens past 128 take back 22.
- **Snapshots of generated tokens**: where a decoding sequence's next token ends a block, the
  batcher keeps a snapshot of its state there (in a step sent ahead too, read with its tokens),
  in place of the one the sequence kept before in its generated tokens. Turn 4 resumes at 2336,
  after the answer's last full block, and reads 100 tokens in one pass of 113 ms; its first token
  comes 122 ms after the request.

One session, the same machine, workloads 1 and 4, five runs each; main (2051f2e), the first change
alone on main, the first change alone on the base of this one ([8 clients](#8-clients-prompts-that-arrive-together-read-together)
before the pacing), both changes on that base, and mlx-lm:

| Measure | main | first change, on main | first change | both | mlx-lm |
|---|---:|---:|---:|---:|---:|
| 4. turn 4 time to first token, ms (median) | 178.8, 178.7 | 164.7 \* | 165.4 \* | 133.4, 133.7 † \* | 159.7 |
| 4. turn 4 / cold (median) | 0.080, 0.081 | 0.077 | 0.075 | 0.062, 0.061 | 0.062 |
| 4. where turn 4 resumes; the passes that read the rest | 2304; 128, 4 | 2304; 132 | 2304; 132 | 2336; 100 | |
| 1. decode, tok/s (median) | 30.0, 30.4 | 30.4 | 31.3 | 31.4 | |
| 1. prefill of 4096 tokens, tok/s (median) | 1040, 1065 | 1090 | 1088 | 1096 | |

\* A second run of each was slowed by a file copy to the machine: turn 4 279.6 ms (the first
change on main), 202.1 (the first change) and 186.7 (both). † The build that prints the times.

At 8 clients the snapshots of generated tokens cost memory, not time. Workload 3 later in the
same session, the first change alone and both changes in turn (a third run of the first change at
the end):

| Measure | first change | both |
|---|---:|---:|
| 3. 8 clients, output tok/s (median) | 103.3, 106.2, 102.3 | 108.0, 106.0 |
| 3. 8 clients, time per output token, ms (p95) | 54.0, 52.7, 51.5 | 50.4, 53.1 |
| 3. 4 clients, output tok/s (median) | 72.2, 74.2, 70.7 | 74.1, 73.6 |
| 3. peak footprint at 8 clients, GiB | 7.04, 7.04, 7.04 | 7.54, 7.53 |
| 3. largest bytes of snapshots, GiB | 0.79, 0.79, 0.79 | 1.18, 1.18 |

Every decoding sequence holds one snapshot of its state (50 MiB with this model), at the end of
its last block of generated tokens: at 8 clients 0.39 GiB more of snapshots, and a peak 0.50 GiB
higher, 7.54 GiB (0.61 × mlx-lm's 12.43 GiB in that session; 1.26 × the Swift server's 5.96, which
reads one request at a time). These builds have the even share but not the pacing of
[8 clients](#8-clients-prompts-that-arrive-together-read-together), hence the time per output
token.

Turn 4 now comes 0.84 × as soon as mlx-lm's (133.4 against 159.7 ms) and at 0.06 × its cold time:
the line is met on this machine. What is left of turn 4 is the pass of 100 tokens; the template
and the new user turn are not known before the request.

**On a second machine.** Apple M3 Ultra 256 GB (macOS 26.4.1; the same binaries, model files,
harness and mlx-lm 0.32.2), one session with no other GPU work on the machine, five runs each:
mlx-lm's workload 4, then workloads 1 and 4 of main (2051f2e) and of both changes in turn, twice:

| Measure | main | both | mlx-lm |
|---|---:|---:|---:|
| 4. turn 4 time to first token, ms (median) | 179.3, 178.6 | 156.8, 157.3 | 125.9 |
| 4. the same prompt cold, ms (median) | 2356, 2358 | 2264, 2261 | 2092 |
| 4. turn 4 / cold (median) | 0.076, 0.076 | 0.069, 0.070 | 0.060 |
| 1. decode, tok/s (median) | 106.9, 107.0 | 110.6, 110.4 | |
| 1. prefill of 4096 tokens, tok/s (median) | 1043, 1043 | 1088, 1089 | |

Turn 4 comes 0.88 × as soon as main's there (157 against 179 ms) and at 0.07 × its cold time, and
is still 1.25 × mlx-lm's: the ratio is met on that machine, "no slower than the others" is not.
The first change alone had been slower than main there (186.6 and 187.2 ms against 180.1 and
175.0 in an earlier session). Timed inside serve (the build that prints the times, five
conversations; turn 4 157.2 ms at the median from the client): turn 4 resumes at 2336 and reads
100 tokens in one pass of 152 to 155 ms; turns 2 and 3 resume after their answers too and read 82
and 91 tokens in one pass of 117 to 125 and 120 to 123 ms. A pass of 100 tokens took 113 ms on the
first machine, which decodes 3.5 times more slowly: a short pass is slower on the second machine,
and the pass of 100 tokens takes about 32 ms longer there than the one of 91, across a multiple
of 32 as on the first machine. What a pass's time is
made of on that machine is not measured. The build with both changes has the base's
[decode change](#decode-a-step-sent-ahead-copied-the-kv-pools), hence its decode rate. The
correctness gate with both changes gives the same answers as main's on that machine: two of three
equal to mlx-lm's, the third differing at its 10th token, as main's does there.

The correctness gate sends one request at a time, which resumes no prefix: with both changes it
gives the same answers as main ([`prefix/gate.json`](bench/prefix/gate.json)). The batcher's
tests check that a prefix resumes at a snapshot kept inside a piece, with steps sent ahead and
without, and that the next turn resumes after the answer it continues; the Qwen3.5 example's
batched tests check that prompts read with snapshots kept inside a chunk give the tokens they
give alone, and that prefixes resume at those snapshots with the same tokens.

Files: [`prefix/`](bench/prefix/); the second machine's in [`m3-ultra/`](bench/m3-ultra/)
(`prefix-main-*.json`, `prefix-both-*.json`, `prefix-both-timed.json`, `prefix-gate.json`, and
mlx-lm's workload 4 in `pacing-mlx-lm.json`).

## Second machine: Apple M3 Ultra 256 GB

The design asks for a base or Pro chip and a Max or Ultra chip. The second machine: Apple M3
Ultra 256 GB (no neural accelerators in its GPU), macOS 26.4.1, Xcode 26.5, Rust 1.97.1; the same
model files, the same harness and versions as on the first machine (mlx-lm 0.32.2 with mlx 0.32.5,
Python 3.12; the Swift server built with Xcode 26.5); serve at main (2051f2e), the `size` profile
without MLX's CPU backend, built there with `MACOSX_DEPLOYMENT_TARGET=26.2`. No other GPU work
ran on the machine during the runs. serve's defaults scale with the machine: a memory budget of
222.7 GiB, and a 32nd of it, 7.0 GiB, for the prefix cache and for MLX's cache each.

Correctness gate ([`m3-ultra/gate.json`](bench/m3-ultra/gate.json)): two of three answers equal
to mlx-lm's; in the second (the prompt that asks for a poem; the file's `answers` are in the
order of `GATE_PROMPTS`), serve's 10th token is "To" where mlx-lm's is "A", the token and the
two candidates of the first machine, where mlx-lm's scores for them are one bfloat16 step apart.
The scores were not read again on this machine.

| Measure | mlx-lm | serve | swift |
|---|---:|---:|---:|
| 1. decode, tok/s (median) | 98.2 | 107.1 | 117.9 |
| 1. prefill of 4096 tokens, tok/s (median) | 1178 | 1036 | 1149 |
| 2. time to first token of the short request, ms (median) | 9467 | 652 | 15697 |
| 2. time to first token of the short request, ms (p95) | 19844 | 791 | 22725 |
| 3. 4 clients, output tok/s (median) | 131.7 | 129.5 | 82.6 |
| 3. 4 clients, time per output token, ms (p95) | 17.2 | 23.6 | 12.1 |
| 3. 8 clients, output tok/s (median) | 176.5 | 164.9 | 83.1 |
| 3. 8 clients, time per output token, ms (median) | 19.1 | 29.2 | 8.5 |
| 3. 8 clients, time per output token, ms (p95) | 19.2 | 40.2 | 9.5 |
| 3. peak footprint at 8 clients, GiB | 14.04 | 10.83 | 6.21 |
| 4. turn 4 time to first token, ms (median) | 126 | 167 | 2213 |
| 4. turn 4 / cold (median) | 0.06 | 0.07 | 1.00 |
| start-up to the first token, s | 1.58 | 0.72 | 3.54 |

serve's column is from before the changes of the sections above (the decoding step, the even
share and the pacing, the snapshots inside a piece and of generated tokens, the third memory
pass). Main with them, measured on this machine in one session on 2026-12-06 with mlx-lm beside
it: decode 117.5 tok/s, prefill 1092 tok/s, the short request's first token after 532 ms at the
median and 595 ms at the 95th percentile, 130.7 tok/s at 4 clients, 168.6 tok/s at 8 clients with
a time per output token of 15.7 ms at the 95th percentile, turn 4 after 158.5 and 157.1 ms (0.070
× its cold time), and a peak at 8 clients of 7.72 GiB when the server ran workload 3 only. The
Swift server did not run in that session, so its column was not measured again and the table is
left as it was: see [Second machine, measured again](#second-machine-measured-again). All three
servers ran on this machine again on 2026-12-09, the other two at their latest releases:
[The other servers at their latest releases](#the-other-servers-at-their-latest-releases).

Against the thresholds, each line against the better of the other two (time per output token
against mlx-lm's, which batches, as on the first machine); size is the same executable. The
Swift server ran on this machine in the table's session and in those of
[Decode step](#decode-step-fewer-gpu-operations-a-step) and
[Workload 5 on a second machine](#workload-5-on-a-second-machine); it did not run in the later
session, whose figures below are against mlx-lm: where the Swift server is the better of the
other two, that session does not decide the line. Each line starts with the session of
2026-12-09 on this machine, all three servers in turns and the other two at their latest
releases ([The other servers at their latest releases](#the-other-servers-at-their-latest-releases));
"Before" is the earlier sessions'.

| Measure | Threshold | Measured | |
|---|---|---|---|
| Single-stream decode | ≥ 0.98 × | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 118.0 and 117.1 against the Swift server's 114.0 and 113.9, 1.04 × and 1.03 × (mlx-lm 95.9 and 97.4). Before, against mlx-swift 0.33.0: 107.1 against 117.9 (swift): 0.91 ×; with the [decode change](#decode-a-step-sent-ahead-copied-the-kv-pools) 110.7: 0.94 ×; with the [decode step's](#decode-step-fewer-gpu-operations-a-step) 117.5 and 117.8 against 117.3 and 117.5 (swift) in one session: 1.00 × in both rounds. Main in the [later session](#second-machine-measured-again): 117.5 and 117.5 against mlx-lm's 97.9 and 97.8 in one hold, 1.20 ×; the Swift server was not run there | 2026-12-09: met. Before: missed in the table's run; met with the decode step's change in its session |
| Single-stream prefill | ≥ 0.98 × | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 1179 and 1179 against mlx-lm's 1178 and 1178, 1.00 × (the Swift server 1156 and 1157). Before: 1036 against 1178 (mlx-lm): 0.88 ×; with the [longer pieces](#prefill-with-the-first-piece-rule-on-the-second-machine) in a later session 1179 and 1181 against 1176 and 1176 (mlx-lm): 1.00 × in both rounds (the Swift server, 1149 above, was not run there) | 2026-12-09: met. Before: missed in the table's run; met with the longer pieces |
| Time to first token under concurrency, p95 | ≤ 0.5 × and under 1 s | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 683 and 605 ms against 19017 (swift) and 19763 ms (mlx-lm), the better of the two in each round, 0.036 × and 0.031 ×. Before: 791 ms against 19844 ms (mlx-lm): 0.04 ×. Main in the [later session](#second-machine-measured-again): 595 ms (532 at the median); mlx-lm was not run on workload 2 there | 2026-12-09: met. Before: met |
| Throughput at 4 clients | ≥ 1.0 × | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 136.3 and 136.2 against mlx-lm's 132.9 and 133.0, 1.03 × and 1.02 ×. Before: 129.5 against 131.7 (mlx-lm): 0.98 ×. In the [later session](#second-machine-measured-again), two rounds beside mlx-lm's 133.3 and 133.2: main before the first-piece rule 131.0 and 131.0, 0.98 ×; with the [rule](#prefill-with-the-first-piece-rule-on-the-second-machine), merged since, 138.0 and 138.0, 1.04 × | 2026-12-09: met. Before: missed in the table's run and on main before the rule; met with the rule |
| Throughput at 8 clients | ≥ 1.15 ×, time per output token ≤ 1.0 × | **[2026-12-27](#decoding-steps-at-8-clients-mlxs-cache-and-the-snapshots)**, main at 618029b with the snapshots' buffers kept in MLX's cache: 176.6 and 176.5 tok/s (main 176.0 and 175.8), 0.99 × mlx-lm's 177.3 and 178.2 of the 0.3.3 session. **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 177.4 and 178.0 tok/s against mlx-lm's 177.7 and 177.6, 1.00 ×; time per output token at the 95th percentile 16.0 and 15.8 ms against 20.7 and 18.9, 0.77 × and 0.84 ×. Before: 164.9 against 176.5: 0.93 ×; 40.2 ms against 19.2 ms: 2.09 ×. In the [later session](#second-machine-measured-again), two rounds beside mlx-lm's 177.8 and 177.6 tok/s and 18.8 ms: main before the first-piece rule 168.6 and 168.6 tok/s, 0.95 ×, and 15.7 ms at the 95th percentile, 0.83 ×; with the [rule](#prefill-with-the-first-piece-rule-on-the-second-machine), merged since, 178.0 and 177.9 tok/s, 1.00 ×, and 15.7 ms | 2026-12-09: time per output token met, tokens per second missed. Before: missed in the table's run; in the later session time per output token met, tokens per second missed |
| Prefix reuse | turn 4 ≤ 0.2 × its cold time, and no slower than the others | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 0.066 × and 0.065 × its cold time; 137.3 and 134.6 ms against mlx-lm's 125.5 and 125.6, 1.09 × and 1.07 ×. Before: 0.07 ×; 167 ms against 126 ms (mlx-lm). Main in the [later session](#second-machine-measured-again): 0.070 ×; 158.5 and 157.1 ms against mlx-lm's 126.2 and 126.4 in one hold, 1.26 × and 1.24 ×; with the [first-piece rule's](#prefill-with-the-first-piece-rule-on-the-second-machine) yield points, merged since, 136.7 and 137.0 against 126.0 and 125.9 in that session, 1.09 × | 2026-12-09: half met, the ratio and not the absolute time. Before: the same |
| Peak memory | ≤ 1.0 × without what the prefix cache keeps, given beside it; the KV pool within 10 % of the bytes of the tokens it holds, running and kept (until 2026-12-27: ≤ 1.0 × with it, and within 10 % of the run's tokens) | **[2026-12-27](#the-pools-grown-for-cached-blocks-by-an-eighth)**, main at f2ac2ad with the pools grown by an eighth for cached blocks: 6.33 to 6.43 GiB without what the prefix cache keeps in three runs (6.96 GiB kept; main 6.36 to 6.55 in the same holds), 1.02 to 1.04 × the Swift server's 6.19 and 6.18 of the 0.3.3 session; the pool 2,384 blocks for 2,226 holding tokens, 1.07 ×. Before it, [main at 696e2b7](#the-memory-thresholds-with-the-prefix-cache-apart): 6.52 GiB without what the prefix cache keeps in both runs (6.96 GiB kept, the limit; 13.47 and 13.50 with it), 1.05 × the Swift server's 6.19 and 6.18 of the 0.3.3 session; the pool 2,480 blocks for 2,226 holding tokens, 1.11 ×. **[2026-12-10](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences)**, the fourth pass's changes (main not run in that hold): 9.46 to 9.65 GiB at the default prefix cache, a 32nd of the budget (7.0 GiB), 1.53 to 1.56 × the Swift server's 6.19 and 6.18 of 2026-12-09, the pool 2.5 × the run's tokens; 7.87 to 7.99 GiB with `--prefix-cache 2`, 1.27 to 1.29 ×, the pool 1.4 ×, the same rates. Before, **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 10.17 and 10.14 GiB against the Swift server's 6.19 and 6.18, 1.64 ×; 0.79 × mlx-lm's 12.85. Pool: 2.50 × the bytes of the run's tokens (800 blocks, 320 held by the running requests) in servers that ran workloads 1 and 2 first. Before, against mlx-swift 0.33.0: 10.83 GiB against 14.04 (mlx-lm): 0.77 ×; against 6.21 (swift, one request at a time): 1.75 ×. Pool: 2.50 × the bytes of the run's tokens (800 blocks, 320 held by the running requests). Main in the [later session](#second-machine-measured-again), a server that ran workload 3 only: 7.72 and 7.72 GiB in two rounds, 0.60 × mlx-lm's 12.84 and 12.90 of that session; the Swift server was not run there. Pool: 1.00 × in those runs; in the server that had run workloads 1 and 2 first, 2.50 × again (800 blocks, 320 held) and a peak of 9.97 GiB | 2026-12-27: missed against swift (1.02 to 1.04 × without what is kept), the KV clause met (1.07 ×; 1.11 × before the eighth). 2026-12-10: missed against swift (1.53 to 1.56 ×; 1.27 to 1.29 × with `--prefix-cache 2`), and the KV clause missed (2.5 ×; 1.4 ×). 2026-12-09: missed against swift, and the KV clause missed in a server that ran other workloads first. Before: missed against swift in the table's run; the KV clause as now |
| Vision (Gemma 4) | time to first token ≤ 1.0 × | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 497.4, 497.3, 496.5 and 497.6 ms in four rounds against the better of mlx-vlm 0.8.4 (506.6, 507.2, 506.3) and the Swift server on mlx-swift 0.33.1 (501.4 in the fourth), 0.98 × to 0.99 ×; against the Swift server on mlx-swift 0.33.0 in the same holds, 497.4 to 498.0 ms, 1.00 ×. Before: 523.9 ms against the Swift server's 498.3 (mlx-swift 0.33.0), 1.05 ×, with the tower's change alone ([Workload 5 on a second machine](#workload-5-on-a-second-machine)) | 2026-12-09: met against the latest releases; level with the Swift server on mlx-swift 0.33.0. Before: missed |
| Size | ≤ 0.5 × the Swift server's, ≤ 0.1 × mlx-lm's environment | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: the same executable as on the first machine, 12.7 MB, against the Swift server on mlx-swift 0.33.1 built here with Xcode 26.5 (54,713,520 bytes and 5,494,637 of resource bundles: 60.2 MB) and mlx-lm's environment (498,427,760 bytes): 0.21 × and 0.026 × | 2026-12-09: met |
| Start-up to first token | ≤ 0.5 × mlx-lm's, ≤ 1.0 × the Swift server's | **[2026-12-09](#the-other-servers-at-their-latest-releases)**: 0.32 and 0.34 s against mlx-lm's 1.76 and 1.55, 0.18 × and 0.22 ×; against the Swift server's 4.07 s (its first start after the build) and 0.38 s, 0.08 × and 0.88 × (its later starts on Qwen3.5 in the session 0.38 to 0.41 s). Before: 0.45 × and 0.20 ×. Main in the [later session](#second-machine-measured-again), one start a run in one hold: 0.77, 0.77, 0.77 and 0.79 s against mlx-lm's 1.59, 1.62, 1.60 and 1.58 s, 0.48 to 0.50 ×; the Swift server was not run there | 2026-12-09: met. Before: met in the table's run; in the later session at the threshold against mlx-lm |

What each miss comes from, measured on this machine (runs after the table's, the same machine and
model; files in [`m3-ultra/`](bench/m3-ultra/)):

- **Decode** (0.94 × with the decode change): the step's GPU time. `decode_parts` (the Qwen3.5
  example's tool, a context of 576 positions, 100 steps each) on this machine: a step of one
  sequence through the batcher, sent ahead, took 9.56 ms; the model's own single-sequence path
  (contiguous keys and values, its state in plain arrays, as the Swift server runs it), sent ahead,
  7.72 ms. serve decoded at 9.03 ms a token, the Swift server at 8.48. The difference is in the
  batched path's kernels: the 8 attention mixers 2.90 against 1.83 ms (the paged attention kernel
  0.80 against MLX's fused attention 0.39 over the same keys), the 24 recurrent mixers 6.26
  against 5.63 ms (the state read from and written to a pool slot: 0.90 against 0.78 ms). On the
  first machine the same step is about three times longer and these kernels a smaller part of
  it. Not changed here
  ([`m3-ultra/decode_parts.txt`](bench/m3-ultra/decode_parts.txt)).
- **Prefill** (0.88 ×): on the first machine serve's prefill is 1.00 × the Swift server's and
  1.05 × mlx-lm's; on this one 0.90 × the Swift server's and 0.88 × mlx-lm's. Analysed in
  [Prefill](#prefill-the-size-of-the-pieces-a-prompt-is-read-in): piece for piece the two read
  at the same rate, and serve's pieces were shorter. With longer steps for a prompt read alone
  and yield points that send ahead, 1195 against 1179 tok/s, 1.01 ×, in a build before the
  first-piece rule; [with the rule](#prefill-with-the-first-piece-rule-on-the-second-machine), in a later
  session, 1179 and 1181 against 1176 and 1176 tok/s, 1.00 ×, met (main in that session 1093
  and 1091, 0.93 ×).
- **4 and 8 clients** (0.98 × and 0.93 ×, time per output token 2.09 ×): as on the first machine,
  the eight streams of a run took eight levels of time per output token, 16.4 ms (the last prompt
  read, decoding with nothing else to read) to 40.2 ms (the first). With the
  [even share](#8-clients-prompts-that-arrive-together-read-together) (on the build with the
  first change of [Prefix reuse](#prefix-reuse-where-the-next-turn-resumes) on top; mlx-lm in the
  same session): 4 clients 133.8 against 133.4 tok/s, 1.00 ×, met; 8 clients 20.3 against 20.7 ms at
  the 95th percentile of time per output token, 0.98 ×, met; 8 clients 170.6 against 176.2 tok/s,
  0.97 ×, still missed. What is left at 8 clients is reading the prompts: serve decodes the eight
  faster than mlx-lm (16.1 ms a token at the median against 18.8), and a round of eight takes
  2048 / 170.6 = 12.0 s against 11.6, of which decoding is 255 × 16.1 ms = 4.1 s against 4.8: the
  rest, 7.9 s against 6.8, is the 8,192 prompt tokens, 1037 tok/s against 1205, the two servers'
  prefill rates (1036 and 1178 in workload 1). See **Prefill**. With the
  [pacing](#8-clients-prompts-that-arrive-together-read-together) in a later session every stream
  of a run takes the same time per output token, 16.1 ms at the 95th percentile against mlx-lm's
  19.4, 0.83 ×, met (19.9 ms, 1.03 ×, with the even share alone in that session), at 3 % fewer
  tokens per second in the one comparison made: 127.7 against 131.5 tok/s at 4 clients (0.96 ×
  and 0.98 × mlx-lm's 133.6) and 165.5 against 170.7 at 8 (0.94 × and 0.97 × mlx-lm's 175.3).
  With the [longer pieces](#prefill-with-the-first-piece-rule-on-the-second-machine) in a
  later session, two rounds: 138.0 and 138.0 tok/s at 4 clients against mlx-lm's 133.3 and
  133.2, 1.04 ×, met (main 131.0, 0.98 ×); 178.0 and 177.9 at 8 against 177.8 and 177.6,
  1.00 ×, where the threshold is 1.15 ×, still missed (main 168.6, 0.95 ×); time per output
  token at the 95th percentile 15.7 ms against 18.8, 0.84 ×, met, as main's.
- **Prefix reuse** (167 ms against 126): as on the first machine, turn 4 resumes before the answer
  and reads 132 tokens in two passes. With the first change of
  [Prefix reuse](#prefix-reuse-where-the-next-turn-resumes) alone, one pass of 132 tokens, it was
  slower here: 186.6 and 187.2 ms against main's 180.1 and 175.0 in one session (mlx-lm 125.7).
  With both changes, in a later session: 156.8 and 157.3 ms against main's 179.3 and 178.6,
  0.88 ×, and mlx-lm's 125.9, 1.25 ×, still missed in absolute time (0.07 × its cold time). Timed
  inside serve, turn 4 resumes after the answer and reads 100 tokens in one pass of 152 to 155 ms
  (113 ms on the first machine); the passes of 82 and 91 tokens of turns 2 and 3 took 117 to 125
  and 120 to 123 ms. What is left is the time of one short pass, not analysed on this machine.
  With yield points that send ahead ([Prefill](#prefill-with-the-first-piece-rule-on-the-second-machine)),
  in a later session: 136.7 and 137.0 ms against main's 155.9 and 156.6 and mlx-lm's 126.0 and
  125.9, 1.09 ×, still missed in absolute time (0.07 × its cold time).
- **Peak memory and the KV clause** (1.75 × the Swift server's; the pool 2.50 × the run's tokens):
  serve's defaults are shares of the memory budget, and a 32nd of 222.7 GiB is 7.0 GiB for the
  prefix cache and as much for MLX's cache. At the peak the budget held 8.42 GiB: the weights, a
  pool of 800 blocks of which the running requests held 320 (the other 480 kept from earlier
  workloads), and 2.16 GiB of snapshots; MLX's cache reached 2.79 GiB. The first machine's
  second memory pass found the same with an eighth of 25 GiB, and a 32nd brought its pool to the
  running requests' blocks. With the even share the peak is 9.26 GiB (MLX's cache 1.23 GiB, the
  rest the same). Not changed here.

Files: [`m3-ultra/`](bench/m3-ultra/): the table's runs (`mlx-lm.json`, `serve.json`,
`swift.json`, `serve-decode.json`, `gate.json`), the clients and prefix runs after them,
`decode_parts.txt`, and the later session's pacing and prefix runs (`pacing-*.json`,
`prefix-*.json`).

## Peak memory against the Swift server: one request at a time

The Swift server reads one request at a time, and at 8 clients its peak (5.96 GiB) is the weights
and one sequence. serve with the [decode change](#decode-a-step-sent-ahead-copied-the-kv-pools),
one session on the same machine, workload 3, five runs each, the largest of each part over the
run as serve counts them:

| Settings | peak, GiB | held in the budget, GiB | the KV and state pool, GiB | snapshots, GiB | MLX's arrays, GiB | MLX's cache, GiB | 8 clients, tok/s | time per output token, ms (p95) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| the defaults | 7.14 | 6.58 | 1.10 | 0.79 | 6.34 | 0.79 | 100.7 | 68.9 |
| MLX's cache 0.39 GiB | 6.86 | 6.58 | 1.10 | 0.79 | 6.34 | 0.39 | 101.2 | 68.4 |
| MLX's cache 0.2 GiB | 6.67 | 6.58 | 1.10 | 0.79 | 6.34 | 0.21 | 102.1 | 67.7 |
| MLX's cache 0.39 GiB, prefix cache 0.2 GiB, snapshots at the end of prompts only | 6.47 | 6.18 | 1.10 | 0.39 | 5.95 | 0.39 | 101.0 | 69.6 |
| one request at a time (`--max-sequences 1`) | 5.82 | 5.58 | 0.30 | 0.59 | 5.60 | 0.12 | 27.4 | 33.2 |

One request at a time, as the Swift server reads them, serve peaks at 5.82 GiB, 0.98 × the Swift
server's: what is over it at 8 clients is the eight sequences read at once, their keys, values and
state (a pool of 1.10 GiB against 0.30 for one), the snapshots of the prompts being read, the
step's buffers for eight, and MLX's cache of the buffers they free. Limiting what is kept takes
the peak to 6.47 GiB, 1.09 ×, at the same rate; below that the pool and the step for eight
sequences are left. Not done here: keys and values in fewer bits, MLX's cache limited to what
the largest step frees, smaller prompt pieces at 8 clients. A first run of the last setting was
slowed by a file copy to the machine (74.4 tok/s; its peak 6.46 GiB) and is left out.

Files: [`memory/third/`](bench/memory/third/).

## Without MLX's CPU backend, again: no gap when the builds alternate

[Size](#size-without-mlxs-cpu-backend) measured the build without MLX's CPU backend 1.2 % slower
at 8 clients: 101.4 and 101.7 tok/s against 102.4 to 103.1, with MLX's cache not limited, in four
runs with the backend followed by two without. Measured again at main (2051f2e), the two builds of
the same source and toolchain alternating run by run in one session on the same machine, workload
3 alone, five runs each, in the order of the table:

| MLX's cache | Build | 8 clients, tok/s (median) | time per output token, ms (p95) | 4 clients, tok/s (median) | peak, GiB |
|---|---|---:|---:|---:|---:|
| 0.78 GiB (the default) | with the backend | 101.4 | 68.6 | 70.6 | 7.13 |
| 0.78 GiB | without | 100.9 | 68.7 | 70.2 | 7.13 |
| 0.78 GiB | with | 98.0 | 71.3 | 68.0 | 7.13 |
| 0.78 GiB | without | 101.4 | 68.6 | 70.4 | 7.12 |
| 0.78 GiB | with | 100.8 | 68.7 | 70.1 | 7.13 |
| 0.78 GiB | without | 100.4 | 69.1 | 70.1 | 7.12 |
| not limited (`--mlx-cache off`) | with | 100.9 | 68.7 | 69.7 | 8.50 |
| not limited | without | 101.2 | 68.5 | 70.5 | 8.49 |
| not limited | with | 98.6 | 70.4 | 67.6 | 8.50 |
| not limited | without, slowed \* | 71.4 | 98.7 | 48.6 | 8.50 |
| not limited | without, again | 100.7 | 68.9 | 69.6 | 8.50 |
| not limited | with, slowed \* | 82.9 | 85.1 | 65.1 | 8.50 |
| not limited | without | 100.1 | 69.3 | 70.1 | 8.50 |

\* Slowed by a file copy to the machine during the run: their streams took up to 101 and 87 ms
per token, the others' at most 73. Left out below.

At the default limit of MLX's cache the builds read the same: without the backend 100.9, 101.4 and
100.4 tok/s, with it 101.4, 98.0 and 100.8. With MLX's cache not limited, as when the gap was
seen: without the backend 101.2, 100.7 and 100.1, with it 100.9 and 98.6. The runs of one build
differ by more than the gap that was reported (98.0 to 101.4 with the backend), and the earlier
runs took the builds in blocks, one after the other: the difference was the order of the runs,
not the backend. Leaving the CPU backend out costs nothing measured.

Files: [`cpu-backend/`](bench/cpu-backend/).

```sh
MACOSX_DEPLOYMENT_TARGET=26.2 cargo build --profile size -p serve                  # without
MACOSX_DEPLOYMENT_TARGET=26.2 cargo build --profile size -p serve --features cpu   # with
```

## Main, measured again at full power

The serve column of [Results](#results) is a run from before the changes of the sections after
it: the decoding step, the even share and the pacing, the snapshots inside a piece and of
generated tokens, the third memory pass. This section is main with them, in one session on the
Apple M6 32 GB (macOS 27.0.1) at full power: `pmset` read `lowpowermode 0` at the start and at
the end of every hold of the machine ([`holds.txt`](bench/remeasure/holds.txt)). The builds:

- main at 610a3d3, which has all of the above but the third memory pass and the
  [tower's norms](#the-towers-norms-of-queries-keys-and-values);
- those two as the heads of their branches with that main merged in (a11fe3b and 7cc4ca0). Both
  are merged since, so the first is what main is now for Qwen3.5 and the second for Gemma 4.

mlx-lm ran workload 1 only, and the Swift server workload 3 only (once in each round of the
memory runs, for its peak). mlx-vlm did not run. Every other figure of the other servers in this
document is from an earlier session, and no ratio is taken across sessions here. Five runs each,
one warm-up, as in [Setup](#setup).

### Main, Qwen3.5

One hold of the machine: the gate, workload 4, then workloads 1 to 3.

| Measure | serve, main (610a3d3) |
|---|---:|
| 1. decode, tok/s (median; the five runs) | 31.9 (31.8 to 32.0) |
| 1. prefill of 4096 tokens, tok/s (median; the five runs) | 1194 (1193 to 1194) |
| 2. time to first token of the short request, ms (median) | 447 |
| 2. time to first token of the short request, ms (p95) | 688 |
| 3. 4 clients, output tok/s (median) | 75.0 |
| 3. 4 clients, time per output token, ms (p95) | 39.8 |
| 3. 8 clients, output tok/s (median) | 107.2 |
| 3. 8 clients, time per output token, ms (median) | 45.2 |
| 3. 8 clients, time per output token, ms (p95) | 45.2 |
| 3. peak footprint at 8 clients, GiB | 7.55 |
| 3. KV pool / bytes of the run's tokens | 1.00 |
| 4. turn 4 time to first token, ms (median) | 133.4 |
| 4. the same prompt cold, ms (median) | 2045 |
| 4. turn 4 / cold (median) | 0.065 |
| start-up to `/v1/models`, s | 0.57 |
| start-up to the first token, s | 0.63 |

The correctness gate ([`gate-main.json`](bench/remeasure/gate-main.json)): serve's three answers
are the same bytes as in [`bench/prefix/gate.json`](bench/prefix/gate.json); two equal mlx-lm's
in this session and the third parts at its 10th token, as before. Turn 4 resumes at 2336 of its
2436 tokens, turns 2 and 3 at 2144 of 2226 and 2240 of 2331, read from the usage figures
(`cached_tokens`) of two conversations ([`resume-main.json`](bench/remeasure/resume-main.json),
made by [`resume.py`](bench/remeasure/resume.py)).

Main ran workload 3 four more times in the session, and workload 4 twice more: in the two rounds
of the memory runs below, and in two later holds (in those, and in the hold of workload 1 below,
a build that is not on main ran between the runs given here and is left out):

| Run of main | 8 clients, tok/s (median) | time per output token, ms (p95) | 4 clients, tok/s (median) | peak, GiB | turn 4, ms (/ cold) |
|---|---:|---:|---:|---:|---:|
| the hold above | 107.2 | 45.2 | 75.0 | 7.55 | 133.4 (0.065) |
| memory runs, round 1 (first in its hold) | 107.0 | 45.4 | 75.0 | 7.33 | – |
| memory runs, round 2 (last in its hold) | 104.3 | 45.8 | 71.9 | 7.30 | – |
| a later hold (first in it) | 103.0 | 46.5 | 73.5 | 7.54 | 132.5 (0.060) |
| a later hold (last in it) | 104.3 | 45.6 | 71.9 | 7.30 | 132.1 (0.061) |

The rate at 8 clients reads 103.0 to 107.2 tok/s within the session, the spread that the two
sessions of [8 clients](#8-clients-prompts-that-arrive-together-read-together) had between them
(107.5, then 104.0 and 103.6); with the pacing every stream of a run takes the same time per
output token here too (45.0 to 45.2 ms in the 40 streams of the hold above). mlx-lm did not run
workload 3 in this session, so the clause of 1.15 × is not decided again.

The peak takes one of two values: 7.30 to 7.33 GiB in three runs, 7.54 and 7.55 in two. The
server's counters are the same in all five: pools 1.10 GiB, snapshots 1.18 GiB, 6.97 GiB held in
the budget, MLX's active memory 7.10 to 7.11 GiB at its largest, MLX's cache 0.78 to 0.79 GiB.
What the other 0.24 GiB of the footprint is, and why two runs have it, is not found.

### Peak memory with the third pass on main

Workload 3 alone on a server started for each run, two rounds, the second in the reverse order
with main last; the Swift server once at the end of each round (one run at each client count).
Main is 610a3d3, the other three rows a11fe3b.

| Settings | peak, GiB (two rounds) | × swift of the same round | MLX's peak, GiB | held in the budget, GiB | snapshots, GiB | largest step, GiB | MLX's cache, GiB | 8 clients, tok/s | time per output token, ms (p95) | 4 clients, tok/s | turn 4, ms (/ cold) | turn 4 resumes at |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| main before the third pass | 7.33, 7.30 | 1.23, 1.22 | – | 6.97 | 1.18 | – | 0.79 | 107.0, 104.3 | 45.4, 45.8 | 75.0, 71.9 | 133.4 (0.065) | 2336 |
| **with the third pass: the defaults of main now** | 6.86, 6.91 | 1.15, 1.16 | 6.69 | 6.13 | 0.74 | 0.60 | 0.62 | 104.9, 104.0 | 45.9, 45.9 | 72.2, 71.5 | 133.1 (0.062) | 2336 |
| and `--snapshot-cache 0.1` | 6.24, 6.31 | 1.04, 1.06 | 6.05 | 5.50 | 0.10 | 0.55 | 0.56 | 104.2, 103.7 | 45.9, 46.1 | 72.5, 71.0 | 133.2 (0.061) | 2336 |
| and `--snapshot-cache 0` | 5.75, 5.74 | 0.96, 0.96 | 5.56 | 5.40 | 0 | 0.12 | 0.13 | 103.5, 103.0 | 46.0, 46.2 | 71.5, 73.6 | 2280 (1.01) | nowhere |
| swift (one request at a time) | 5.98, 5.96 | – | – | – | – | – | – | 28.0, 27.9 | 32.2, 32.3 | 28.2, 27.9 | – | – |

Turn 4 is workload 4 in a hold between the two rounds (main's is the hold of the table above),
and where it resumes is from the usage figures as above
(`resume-third*.json`).

- With the defaults the peak is 6.86 and 6.91 GiB, 1.15 × and 1.16 × the Swift server's, from
  main's 7.33 and 7.30 before the pass (1.23 × and 1.22 ×). The
  [third pass](#peak-memory-third-pass-mlxs-cache-sized-by-the-steps-snapshots-bounded-keys-and-values-in-8-bits)
  read 6.49 to 6.56 GiB and 1.09 to 1.10 × on its base, which did not keep snapshots of
  generated tokens. The line is still missed against the Swift server.
- With `--snapshot-cache 0.1` it is 6.24 and 6.31 GiB, 1.04 × and 1.06 ×: not under the Swift
  server's, where the third pass read 5.85 to 5.93 GiB and 0.98 to 0.99 ×.
- With `--snapshot-cache 0` it is 5.75 and 5.74 GiB, 0.96 ×, as in the third pass. That setting
  keeps no snapshot of the state, so no prefix resumes: every turn of workload 4 reports 0
  cached tokens, and turn 4 takes 2280 ms, its cold time (2266 ms). With the defaults and with
  0.1 the turns resume as on main, turn 4 at 2336 after 133 ms.
- What differs from the third pass's runs is the step, not what is kept: snapshots are 0.74 and
  0.10 GiB as there (the limits bound them), but the largest step the batcher measured is 0.60
  and 0.55 GiB where the third pass's files have 0.20 to 0.25 and 0.10 to 0.12, and MLX's cache,
  sized by it, reached 0.62 and 0.56 GiB where it was 0.20 to 0.25 and 0.13 to 0.16. With no
  snapshots the step is 0.12 GiB. Why a step measures larger with the snapshots of generated tokens was not looked
  into.
- Rates: in round 1, where main ran first, the three settings read 2.0 to 3.3 % under main at
  8 clients (104.9, 104.2 and 103.5 against 107.0 tok/s); in round 2, where main ran last, 0.2
  to 1.3 % under (104.0, 103.7 and 103.0 against 104.3). The time per output token is 45.9 to
  46.2 ms at the 95th percentile against main's 45.4 and 45.8. Main's own runs differ by more
  in this session (the table of the section above).
- The first start of a11fe3b in the session took 1.71 s to its first token, the weights' file
  cache apart (the other starts of that build 0.62 to 0.66 s).

The correctness gate at a11fe3b: with the defaults the same three answers as main's
([`gate-third.json`](bench/remeasure/gate-third.json)); with `--kv-bits 8` against mlx-lm's
server with the same quantization (`--kv-bits 8 --kv-group-size 64 --quantized-kv-start 0`),
three of three equal ([`gate-third-kv8.json`](bench/remeasure/gate-third-kv8.json)), as in the
third pass.

### Workload 1 beside mlx-lm

One hold, main and mlx-lm in turn, the second round in the reverse order (main, mlx-lm, mlx-lm,
main; the Swift server did not run):

| Measure | main, round 1 | round 2 | mlx-lm, round 1 | round 2 |
|---|---:|---:|---:|---:|
| 1. decode, tok/s (median) | 31.5 | 31.5 | 30.5 | 30.4 |
| 1. prefill of 4096 tokens, tok/s (median) | 1113 | 1097 | 944 | 940 |
| 1. prefill, the first run and the fifth | 1189, 1087 | 1177, 1079 | 965, 927 | 960, 922 |
| 1. prefill against mlx-lm's of the same round | 1.18 × | 1.17 × | – | – |

In this hold the prefill rate fell from the first run of every server to its fifth, by 8.6 % and
8.4 % for main and by 4.0 % for mlx-lm in both rounds, each server started anew; in the hold of
the first table main read 1193 to 1194 in all five. So these medians compare within a round
only, and the 1194 of the first table is not to be set beside mlx-lm's 944. What makes a server's
prefill fall over five runs in one hold and not in another is not found. The line itself is
against the better of the two other servers, which was the Swift server in the table at the top;
it did not run workload 1 here.

### Start-up

Each run of the harness starts its server once. To the first token, in this session: main 0.60
to 0.66 s in eight starts; mlx-lm 1.27 and 1.28 s, beside main's 0.62 and 0.66 s in the same hold,
0.49 × and 0.52 ×; the Swift server 0.36 and 0.34 s, beside main's 0.64 s in the round before it
and 0.66 s in the run before it, 1.75 × and 1.96 ×. The line asks for at most 0.5 × mlx-lm's
and at most 1.0 × the Swift server's: at the threshold against mlx-lm, missed against the Swift
server, where the table at the top has 0.35 × and 0.77 ×. serve's start is where it was (0.65 s
there); mlx-lm's was 1.83 s there and the Swift server's 0.85 s, and in the files of the
sessions between, mlx-lm's starts took 1.21 to 2.45 s and the Swift server's 0.31 to 0.38 s.

### Gemma 4

One hold. The text model's check against mlx-lm's reference passes with the figures of
[Vision](#vision-gemma-4-with-an-image-workload-5)
([`gemma4-check.txt`](bench/remeasure/gemma4-check.txt)). The image gate against mlx-vlm
([`gemma4-gate.json`](bench/remeasure/gemma4-gate.json)): main's answers (610a3d3) are the same
bytes as serve's in [`bench/vision/tower/gate.json`](bench/vision/tower/gate.json), all three
parting from mlx-vlm's at the ties described there; with the tower's norms (7cc4ca0) the second
and the third are equal to mlx-vlm's and the first parts at its third token at a tie (both
−0.75), the same bytes as serve's in
[`bench/vision/tower-norms/gate.json`](bench/vision/tower-norms/gate.json).

Workload 5, main and the tower's norms in turn, in the order of the table:

| Measure | main, round 1 | with the norms, round 1 | with the norms, round 2 | main, round 2 |
|---|---:|---:|---:|---:|
| 5. time to first token, ms (median) | 700.7 | 671.5 | 673.7 | 699.8 |
| 5. time to first token, ms (p95) | 702.3 | 673.5 | 676.0 | 704.7 |
| against main's run of the same round | – | 0.958 × | 0.963 × | – |
| 5. decode after the image, tok/s (median) | 58.02 | 57.96 | 57.95 | 57.89 |

29 and 26 ms less, as in the session of
[the tower's norms](#the-towers-norms-of-queries-keys-and-values) (700.6 and 699.6 to 672.3 and
671.1 ms). Decode does not move. Neither the Swift server nor mlx-vlm ran in this session, so
the Vision line is not read from it.

Files: [`bench/remeasure/`](bench/remeasure/). `main-*.json` are the first hold;
`memory-round-<n>-<setting>.json` the memory runs (`third` is a11fe3b); `workload-4-third*.json`
and `resume-*.json` workload 4 and where its turns resume; `workload-1-round-<n>-*.json` and
`workloads-3-4-round-<n>-main.json` the later holds; `gemma4-*` the last. The `parted` entry of
the three text gates does not locate the difference: mlx-lm's server returns its tokens in the
vocabulary's spelling, which the harness does not find in the answer's text.

## Second machine, measured again

The serve column of [Second machine](#second-machine-apple-m3-ultra-256-gb) is a run of 2051f2e,
from before the decoding step, the even share and the pacing, the snapshots inside a piece and
of generated tokens, the third memory pass and the tower's norms. This section is main with
them on the Apple M3 Ultra 256 GB (macOS 26.4.1), in one session on 2026-12-06, in holds of the
machine's GPU between 18:09 and 20:58 ([`holds.txt`](bench/remeasure/m3-ultra/holds.txt)). Other
users' programs ran on the machine throughout: its load averages read 2.5 to 5.4 between the
runs. The builds, each with the `size` profile and `MACOSX_DEPLOYMENT_TARGET=26.2`:

- main as it was that day (65524c6), which has all of the above;
- main at 610a3d3, which has all of them but the third memory pass and the
  [tower's norms](#the-towers-norms-of-queries-keys-and-values). It is the "main" of
  [Prefill with the first-piece rule, on the second machine](#prefill-with-the-first-piece-rule-on-the-second-machine),
  whose runs are three holds of this session, and "before the norms" below;
- for the memory runs, a build of main from before the third memory pass.

The first-piece rule was merged after this session. It was measured in it on 610a3d3, so main as
it is now, with the rule and the third memory pass together, is not measured on this machine.

mlx-lm (0.32.2 with mlx 0.32.5) ran workloads 1, 3 and 4, not 2. The Swift server did not run in
this session, and mlx-vlm ran for the image gate only: nothing here is against the Swift server,
and every figure of it for this machine in this document is from an earlier session. Five runs
each, one warm-up, as in [Setup](#setup).

### Qwen3.5 on main, beside mlx-lm

One hold: the gate; main on workloads 1 to 3 in one server; then, a server a run, mlx-lm on
workload 1, main, mlx-lm, mlx-lm and main on workload 4, and mlx-lm and main on workload 1. Main's
first round of workload 1 is the one in the server of workloads 1 to 3.

| Measure | serve, main (65524c6) | mlx-lm | |
|---|---:|---:|---:|
| 1. decode, tok/s (median), two rounds | 117.5, 117.5 | 97.9, 97.8 | 1.20 × |
| 1. prefill of 4096 tokens, tok/s (median), two rounds | 1092, 1093 | 1177, 1176 | 0.93 × |
| 2. time to first token of the short request, ms (median) | 532 | – | |
| 2. time to first token of the short request, ms (p95) | 595 | – | |
| 3. 4 clients, output tok/s (median) | 130.7 | – | |
| 3. 4 clients, time per output token, ms (p95) | 14.3 | – | |
| 3. 8 clients, output tok/s (median) | 168.6 | – | |
| 3. 8 clients, time per output token, ms (median) | 15.7 | – | |
| 3. 8 clients, time per output token, ms (p95) | 15.7 | – | |
| 3. peak footprint at 8 clients, after workloads 1 and 2 in the same server, GiB | 9.97 | – | |
| 3. KV pool / bytes of the run's tokens, in that server | 2.50 | – | |
| 4. turn 4 time to first token, ms (median), two rounds | 158.5, 157.1 | 126.2, 126.4 | 1.26 ×, 1.24 × |
| 4. the same prompt cold, ms (median) | 2250, 2252 | 2094, 2094 | |
| 4. turn 4 / cold (median) | 0.070, 0.070 | 0.060, 0.060 | |
| start-up to `/v1/models`, s | 0.75 | 0.67 | |
| start-up to the first token, s | 0.77 | 1.59 | |

The five runs of a round: decode 117.5 to 117.6 tok/s and prefill 1085 to 1095 for main, 97.4 to
98.2 and 1167 to 1183 for mlx-lm.

mlx-lm ran workload 3 in two later holds of the session, beside 610a3d3 and the build with the
first-piece rule; those runs are in the table of
[Prefill with the first-piece rule, on the second machine](#prefill-with-the-first-piece-rule-on-the-second-machine).
There 610a3d3 reads 131.0 and 131.0 tok/s at 4 clients against mlx-lm's 133.3 and 133.2, 0.98 ×,
and 168.6 and 168.6 at 8 against 177.8 and 177.6, 0.95 ×, with a time per output token of 15.66
and 15.69 ms at the 95th percentile against 18.84 and 18.84, 0.83 ×: the clause on the time per
output token is met and the 1.15 × is not. Main's 130.7 and 168.6 tok/s and 15.67 ms in this
hold are within 0.3 % of 610a3d3's. Every stream of a run takes the same time per output token:
15.62 to 15.67 ms in the 40 streams at 8 clients.

Decode is 1.20 × mlx-lm's, where the old table's serve read 107.1 against 98.2. Prefill is still
0.93 × on a main without the first-piece rule; with the rule it was 1.00 × in this session.

Turn 4's first token comes after 158.5 and 157.1 ms against mlx-lm's 126.2 and 126.4: 1.26 × and
1.24 ×, the 1.25 × of [Prefix reuse](#prefix-reuse-where-the-next-turn-resumes) on this machine,
not moved by the third memory pass. Turn 4 resumes at 2336 of its 2436 tokens, turns 2 and 3 at
2144 of 2226 and 2240 of 2331 ([`resume-main.json`](bench/remeasure/m3-ultra/resume-main.json),
made by [`resume.py`](bench/remeasure/resume.py)): in those two conversations turns 2 and 3,
which read 82 and 91 tokens, had their first token after 126.4 to 128.4 ms, and turn 4, which
reads 100, after 156.4 and 158.1. The step between them is MLX's tile of 32 rows
([kernel-paths.md](kernel-paths.md), "A short pass"). With the first-piece rule's yield points
turn 4 took 136.7 and 137.0 ms in this session, 1.09 ×.

In the server that had run workloads 1 and 2 before workload 3 the pool kept their blocks: 800
blocks of which the running requests held 320, 2.50 × the bytes of the run's tokens, with 3.14
GiB of snapshots, 9.01 GiB held in the budget and a peak of 9.97 GiB. On this machine the budget
is 222.7 GiB and the shares of it that bound what is kept are not reached in a run of this
length, as in the old table (10.83 GiB and 2.50 ×). A server that runs workload 3 only is in the
next table.

The correctness gate ([`gate-main.json`](bench/remeasure/m3-ultra/gate-main.json)): serve's
three answers are the same bytes as in [`bench/m3-ultra/gate.json`](bench/m3-ultra/gate.json);
the first and the third equal mlx-lm's, and the second parts at its 10th token ("To" where
mlx-lm has "A"), as before.

### Peak memory on the second machine, with the third pass

Workload 3 alone on a server started for each run, two rounds, the second in the reverse order;
then workload 4 with each setting in the first round's hold. The first row is the build from
before the third memory pass, the others main (65524c6).

| Settings | peak, GiB (two rounds) | MLX's peak, GiB | held in the budget, GiB | the KV and state pool, GiB | snapshots, GiB | largest step, GiB | MLX's cache, GiB | 8 clients, tok/s | time per output token, ms (p95) | 4 clients, tok/s | turn 4, ms (/ cold) | turn 4 resumes at |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| before the third pass | 7.75, 8.36 | – | 7.11 | 1.10 | 1.32 | – | 1.12 | 168.6, 167.7 | 15.7, 15.7 | 131.0, 130.9 | 157.6 (0.070) | 2336 |
| **main: the defaults** | 7.72, 7.72 | 7.29 | 6.72 | 0.71 | 1.32 | 0.41 | 0.42 | 168.6, 168.6 | 15.7, 15.7 | 130.9, 131.0 | 157.6 (0.070) | 2336 |
| and `--snapshot-cache 0.1` | 6.65, 6.53 | 6.03 | 5.50 | 0.71 | 0.10 | 0.59, 0.54 | 0.60, 0.56 | 169.2, 169.2 | 15.6, 15.6 | 131.1, 131.1 | 155.5 (0.069) | 2336 |
| and `--snapshot-cache 0` | 6.03, 6.01 | 5.58 | 5.40 | 0.71 | 0 | 0.12 | 0.13 | 168.5, 168.5 | 15.6, 15.6 | 131.6, 131.6 | 2234 (1.01) | nowhere |

- With the defaults main peaks at 7.72 GiB in both rounds, 0.60 × mlx-lm's 12.84 and 12.90 GiB
  of the session's other holds. The Swift server's peak was not measured in this session (6.21
  GiB in the old table's), so the line against it is not read here.
- Against the build before the pass: the pool is 0.71 GiB where it was 1.10, and MLX's cache
  0.42 GiB where it was 1.12; the snapshots are 1.32 GiB in both (on the first machine the pass
  took them from 1.18 to 0.74 GiB; here its bound on them is not reached). The peak before the
  pass read 7.75 GiB in one round and 8.36 in the other with the same pool, snapshots and budget
  (MLX's active memory 6.90 and 7.25 GiB at its largest), and 610a3d3 read 8.26 in both of its
  runs of workload 3: the footprint of that build moves by 0.6 GiB between runs, so what the
  pass saves at the peak on this machine is between 0.03 and 0.64 GiB.
- With `--snapshot-cache 0.1` the peak is 6.65 and 6.53 GiB, and with `--snapshot-cache 0` 6.03
  and 6.01. The second keeps no snapshot, so no prefix resumes: every turn of workload 4 reports
  0 cached tokens and turn 4 takes 2234 ms, its cold time (2206 ms). With the defaults and with
  0.1 the turns resume as above, turn 4 at 2336.
- The pool is 1.00 × the bytes of the run's tokens in all eight runs (320 blocks, all held by
  the running requests).
- The rates do not differ between the settings: 167.7 to 169.2 tok/s at 8 clients, 15.6 to 15.7
  ms a token at the 95th percentile, 130.9 to 131.6 tok/s at 4 clients.

Start-up to the first token, one start a run: main 0.74 to 0.83 s in its thirteen starts of the
Qwen3.5 hold and the two memory holds; mlx-lm 1.58 to 1.62 s in its four starts of the Qwen3.5
hold, beside main's 0.77 to 0.79 s there: 0.48 to 0.50 ×, at the threshold of 0.5 ×. The old table has
0.72 s against 1.58, 0.45 ×.

### Gemma 4 on the second machine

One hold, and a short one after it. mlx-vlm 0.8.3 in an environment with opentelemetry-api
1.45.3 ([`gemma4-mlx-vlm-environment.txt`](bench/remeasure/m3-ultra/gemma4-mlx-vlm-environment.txt)),
in which its server starts on this machine.

**The text model's check fails on this machine.**
`gemma4 --model <dir> --check examples/gemma4/reference/gemma4-26b-a4b-it-4bit.json`, which
passes on the first machine with the 20 highest scores within 0.125, 0.039 and 0.016, reads
here 0.625, 1.070 and 0.523, where 0.25 is allowed: all three prompts fail, on main, on 610a3d3
and on main again in the next hold, with the same figures
([`gemma4-check.txt`](bench/remeasure/m3-ultra/gemma4-check.txt),
`gemma4-check-before-norms.txt`, `gemma4-check-again.txt`). The prompts' token ids and the first
tokens are equal, and the English and the list continuations equal the reference's for all 32
tokens.

The reference is mlx-lm's scores on the machine it was made on. Made again on this machine with
the same tool and versions (`examples/gemma4/tools/reference.py`, mlx-lm 0.32.2, mlx 0.32.5;
[`gemma4-reference-this-machine.json`](bench/remeasure/m3-ultra/gemma4-reference-this-machine.json)),
mlx-lm continues the three prompts with the same 32 tokens as in the committed file, and its 20
highest scores after the prompt differ from the committed ones by up to 0.41, 1.06 and 0.52
(over the 19, 18 and 19 tokens the two lists share): more than the check allows. Against the
reference made here ([`gemma4-check-own-reference.txt`](bench/remeasure/m3-ultra/gemma4-check-own-reference.txt),
`gemma4-check-before-norms-own-reference.txt`):

| Prompt | committed reference: 20 highest scores within | reference made on this machine | mlx-lm's own spread on this machine |
|---|---:|---:|---:|
| chinese | 0.625 | 0.531 | 0.656 |
| english | 1.070 | 0.039 | 1.250 |
| list | 0.523 | 0.031 | 0.672 |

The English and the list prompt pass. The Chinese one does not: 0.53 against the 0.25 allowed,
on both builds. Its continuation agrees with the reference's for 2 tokens and parts at a tie
(the reference's scores for the two tokens are 24.625 and 24.5, one bfloat16 step apart; the
example's are 24.625 and 24.625), as on the first machine. mlx-lm's own scores for that prompt
move by 0.53, 0.44 and 0.66 on this machine when it reads the prompt a token at a time, 4 at a
time or in a batch of two, so 0.53 is inside what mlx-lm differs from itself by; why this prompt
is over the check's limit here and 0.125 on the first machine is not found. The check as it is
committed says nothing about a build on a machine other than the one its reference was made on.

**The image gate ran** ([`gemma4-gate.json`](bench/remeasure/m3-ultra/gemma4-gate.json)): main's
three answers are equal to mlx-vlm's to the end, with the same prompt token counts (288, 290 and
294). On the first machine main's second and third are equal and the first parts at a tie. Of
610a3d3, before the tower's norms, the first two are equal and the third reads "There is only 1
disc" where mlx-vlm's reads "There is 1 disc". The harness's entry does not tell whether that is a tie:
the two texts share "There is ", and the entry is for mlx-vlm's token after it ("1" at 0.0, the
next best at −14.0), not for the token at which the two part. That build is not main.

**The tower's norms gain nothing here.** Workload 5, main and 610a3d3 (main before the tower's
norms) in turn, in the order of the table:

| Measure | main, round 1 | before the norms, round 1 | before the norms, round 2 | main, round 2 |
|---|---:|---:|---:|---:|
| 5. time to first token, ms (median) | 520.3 | 520.8 | 520.9 | 520.6 |
| 5. time to first token, ms (p95) | 522.0 | 522.9 | 521.3 | 521.5 |
| 5. decode after the image, tok/s (median) | 112.1 | 112.3 | 112.0 | 112.2 |

0.5 and 0.3 ms less, inside the range of either build's runs (519.2 to 522.4 ms and 519.6 to
522.9), where the first machine gains 28 ms. One norm on this GPU takes 0.38 ms element-wise and
0.30 ms through MLX's kernel on the float32 cast, against 0.82 and 0.42 on the first machine
([`m3-ultra-ops.jsonl`](bench/kernel-paths/m3-ultra-ops.jsonl); 13 of 2,757,888 elements
differ): 81 norms at 0.07 ms less each would be 6 ms, and the request does not show them. The
model ends its answer after 41 to 48 tokens, as on the first machine. Neither the Swift server
nor mlx-vlm ran workload 5 in this session, so the Vision line is not read from it: against the
Swift server this machine has the one session of
[Workload 5 on a second machine](#workload-5-on-a-second-machine), 523.9 ms against 498.3 with
the tower's change alone.

**The toy text tests.** `float32_matches_mlx_lm`, `bfloat16_matches_mlx_lm` and
`a_prompt_in_pieces_matches_mlx_lm` of `examples/gemma4/tests/text.rs` fail on this machine in
most runs: in ten runs of the test binary, 10, 8 and 8 times
([`gemma4-toy-tests.txt`](bench/remeasure/m3-ultra/gemma4-toy-tests.txt)), by 2.1 to 4.4 where
0.0001 and 0.5 are allowed, and by a different amount from run to run. The third token of the
tests' prompt is 2364, and the toy model's vocabulary is 256 (`tiny_reference.py`). With the
references made again by that tool for a prompt with 236 in its place, ten runs on one thread:
the float32 test and the prompt in pieces pass ten times, and the bfloat16 test fails ten times
by 0.609 where 0.5 is allowed
([`gemma4-toy-tests-in-range-prompt.txt`](bench/remeasure/m3-ultra/gemma4-toy-tests-in-range-prompt.txt));
with the committed references in the same hold all ten runs fail again
(`gemma4-toy-tests-committed-prompt.txt`). So the failures that vary go with the token outside
the vocabulary. What an embedding row past the table's end reads on each GPU was not
established (read directly in MLX's Python package it was zeros on the CPU and on the GPU,
[`gemma4-toy-out-of-range-row.txt`](bench/remeasure/m3-ultra/gemma4-toy-out-of-range-row.txt)),
the regenerated references are not committed, and the bfloat16 test's 0.609 is left.

Since then the prompt and the references are corrected on main, and the bfloat16 allowance is 1.0:
on the Apple M6 32 GB mlx-lm's own bfloat16 scores on the GPU and on the CPU, where the reference
is made, differ by 0.64, and the Rust model is 0.18 from mlx-lm on the same GPU. The corrected
tests have not been run on this machine.

Files: [`bench/remeasure/m3-ultra/`](bench/remeasure/m3-ultra/). `gate-main.json` and
`main-workloads-1-2-3.json` are the first of the Qwen3.5 hold, `workload-1-round-<n>-*.json` and
`workload-4-round-<n>-*.json` the rest of it; `memory-round-<n>-<setting>.json` the memory runs
(`before-third` is the build from before the third pass), `workload-4-<setting>.json` and
`resume-*.json` workload 4 and where its turns resume; `gemma4-*` the last two holds. The files'
`command` names each build's executable (`serve-main`; `serve-b610` for 610a3d3; `serve-pre51`
for the build from before the third pass) and their `version` field is empty: 65524c6 is what
main was on the day of the session. The runs of 610a3d3 and of the first-piece rule are in
[`bench/prefill/m3-ultra/`](bench/prefill/m3-ultra/) (`rule-*.json`). As on the first machine,
the `parted` entry of the text gate does not locate the difference.

## The disk tier: prefixes that left memory come back from files

`examples/serve --disk-cache <directory>` (off by default) writes the named blocks and snapshots
that leave memory to files and reads them back when a later prompt starts with them. Before this
change the tier was in the library and not in `serve`; a build of main with it switched on
restored at most as many blocks as the pools held idle (nothing at 16,384 tokens with
`--snapshot-every off`, 256 of 512 blocks with the default snapshots, slower than reading the
prompt), read every snapshot of the prefix, and wrote nothing when the cache limit trimmed a
prefix.

Apple M6 32 GB, Qwen3.5-9B-4bit, the `size` profile, one request at a time, 16 tokens generated,
three repetitions of each size (ranges). To make everything leave memory `--prefix-cache 0.0005`
is given, so the prefix is evicted as soon as the request ends; "cold" is after the files were
dropped from the system's file cache (none of their pages resident before the request), "after a
restart" a new server on the same directory. Time to the first token, ms:

| Prompt, tokens | read in full | in memory | files, cold | files, in the file cache | after a restart, cold | after a restart, in the file cache |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 845–856 | 49–52 | 98–103 | 81–83 | 110–117 | 82 |
| 4096 | 3457–3687 | 56–58 | 185–186 | 129–135 | 193–194 | 130 |
| 8192 | 7223–7655 | 66–68 | 287–294 | 194–202 | 298–308 | 194 |
| 16384 | 15667–16002 | 85–87 | 462–475 | 343–356 | 540–543 | 340–342 |

With `--snapshot-every off`:

| Prompt, tokens | read in full | in memory | files, cold | files, in the file cache | after a restart, cold | after a restart, in the file cache |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 843–845 | 50–52 | 100–103 | 82–83 | 112–114 | 82 |
| 4096 | 3446–3506 | 57–59 | 182–186 | 129–131 | 191–199 | 130–131 |
| 8192 | 7189–7296 | 66 | 280–286 | 193–198 | 288–298 | 194 |
| 16384 | 15423–15516 | 85–86 | 457–459 | 340–355 | 518–529 | 340–342 |

Every restore reported all the prompt's whole blocks but the last as cached (992, 4064, 8160 and
16,352 tokens) and gave the same 16 tokens as the server without the option. A restore reads the
blocks and one snapshot: 81, 177, 306 and 562 MiB at the four sizes, of 133, 530, 1060 and
2121 MiB in the files with the default snapshots (32 to 512 block files, 2 to 32 snapshot
files). That is 0.8 to 1.2 GiB/s through the restore when cold, where reading the same files
plainly gave 3.6 to 5.4 GiB/s cold; the rest of a restore's time is not taken apart. The earlier
build of main with the tier switched on read 119–129, 345–348 and 656–665 ms cold at 1024, 4096
and 8192 tokens with the default snapshots (another session, same machine and model).

Writing: the files were complete 0.05 to 0.37 s after the answer. The batcher's worker spent 2.8,
8.7–9.7, 18.5–19.0 and 37.5–37.8 ms in all handing a prompt's blocks to the tier's thread at the
four sizes, 2.0, 4.8, 7.8 and 13.6 ms at the most in one step; nothing was dropped unwritten. With the option on and the prefix cache this
small, reading the prompt in full took 0 to 4 % longer than without the option in the same
repetition (7541–7878 ms against 7223–7655 at 8192 tokens).

A prefix trimmed by the cache limit (default options but `--prefix-cache 0.02`): a prompt of
4096 tokens, the same again, five other prompts of 4096 tokens, then the first again. Three
repetitions, ms:

| | first | again | five others | the first again | cached tokens |
|---|---:|---:|---:|---:|---:|
| main (9b9a083) | 3455–3619 | 57–59 | 3504–3736 | 3621–3684 | 0 |
| this change, option off | 3586–3617 | 58–59 | 3661–3719 | 3660–3700 | 0 |
| this change, `--disk-cache` | 3598–3646 | 59 | 3681–3770 | 296–309 | 4064 |

With the option 573 blocks and 36 snapshots were written (609 files, 2.33 GiB), none dropped;
the worker spent 58.3–58.8 ms on it over the seven requests, 4.2–4.4 ms at the most in one step.
The first prompt again took longer than the restores of the same size in the table above
(129–186 ms), with other prompts' blocks in memory here; where the difference goes is not looked
into.

Workload 3, three runs of three each, the builds alternating:

| | 4 clients, tok/s | 8 clients, tok/s | time per output token at 8, ms (p95) | peak footprint at 8 clients, GiB |
|---|---:|---:|---:|---:|
| main (9b9a083) | 72.1–73.9 | 105.0–108.2 | 45.7–46.5 | 6.86–7.31 |
| this change, option off | 72.1–73.1 | 105.0–106.3 | 45.8–46.6 | 7.09–7.10 |
| this change, `--disk-cache` | 71.8–72.4 | 104.0–104.2 | 46.5–46.8 | 7.02–7.20 |

With the option the workload left 1660 or 1661 files, 7.3 GiB, in the directory: its prompts are
written as they leave memory, and 8 clients gave 1 to 2 % fewer tokens a second. The text gate
gave the same answers on main, without the option, with it, with a directory being filled and
with one read back.

Not measured: a prompt that arrives while its prefix is still on its way to the files (it misses
and is read in full), several restores at once, a directory at its size limit, and a disk slower
than this machine's.

## The disk tier: a long prompt that leaves memory all at once

With `--prefix-cache 0` (nothing kept in memory for later requests) and the disk tier, all of a
prompt's blocks leave memory when its request ends. At most `spill_limit` (1 GiB) is on its way
to the tier at once. Of the rest, the heads of prefixes are written first. Before this change,
the batcher dropped what did not fit, unwritten. Now it keeps it in memory, up to another
`spill_limit`: the blocks held as a running sequence's are, the snapshots apart from the others.
It sends them while the batcher is idle, as the writes before them are done.

Setup: Apple M3 Ultra 256 GB, Qwen4-35B-A3B (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`), and
`examples/serve --exact-resume on --alone-step-ms 0 --prefix-cache 0 --disk-cache <directory>
--disk-cache-limit 64`. The runs, all synthetic text with 8 tokens out:

1. a prompt of 2,000 tokens;
2. a prompt of 65,566 tokens, read cold;
3. four times, a second apart: a prompt of 2,030 tokens ("next" the first time), then the long
   prompt's first 65,536 tokens with another ending ("again").

Main is 89c1781; the change is on it. Three runs of each, alternating, in one hold of the GPU,
and a fourth of each with the server's counters read every 50 ms.

When the blocks were dropped, from those counters, on main:

- none while the long prompt was read. Its snapshots on the way, 66 MB each, went to the files
  as it was read;
- in the step after the prompt ended, 1,444 of its 2,048 blocks were sent (1,024 MiB), and 604
  were dropped, with 3 or 4 snapshots;
- those writes were done 1.2 s later.

With the change, the 604 blocks and 4 snapshots (0.71 GB) wait in memory. The next request was
sent at once and read in 1.1 s; what waited went in the idle step after it ended and was written
1.7 s after the long prompt ended, before the prefix was asked for again.

| | cold, s | first again: cached tokens | first again, s | later agains, s | next request, s | dropped |
|---|---:|---:|---:|---:|---:|---:|
| main | 37.403–37.409 | 46,080 | 12.083–12.518 | 0.875–0.948 | 1.064–1.066 | 604 blocks, 4 snapshots |
| this change | 37.325–37.406 | 65,536 | 0.932–0.986 | 0.909–0.954 | 1.063–1.066 | 3 or 4 snapshots |

The fourth runs: first again 12.046 s (46,080 cached) on main, 0.958 s (65,536) with the change;
the next request 1.067 and 1.063 s. The peaks were the same, reached while the long prompt is
read: MLX peak 21.79 GB in both, resident 20.39 and 20.46 GB at the most, the pools 1.97 GB.
The answers were the same in all 40 requests of each.

The snapshots dropped with the change are the next request's: the limit took them while its
read had no room on the way to the files, and its blocks were written without them when it
ended. Main drops the same ones at once.

The later agains read the whole prefix from the files on both, with nothing waiting: medians
0.929 s with the change and 0.913 on main, the ranges overlapping; the pools were 0.19 GB before
each and grew to 1.97 GB for it on both. With the change at an earlier commit, against main at
8a36628 (before the idle reads were on by default), they took 0.990–1.065 s against
0.971–1.052 (medians 1.035 and 1.032).

The next request with 256 tokens out, the server timing its steps, two runs of each: first
token 1.064 and 1.074 s against 1.064 and 1.068, all 256 tokens 2.763 and 2.840 s against 2.763
and 2.776. Its trims took 0.18 and 0.39 ms in all, against 0.21 and 2.01 ms on main. The slower
run with the change was slower in all its requests, also the later ones that nothing waited
beside (2.910, 2.437 and 2.080 s against 2.884, 2.421 and 2.022).

A prompt of 16,384 tokens leaves 380 MB, within the limit, and nothing waits. With a prefix of
16,400 tokens, 16 past a block's end, and endings of 60 tokens (two runs of each): first again
0.429 and 0.473 s against 0.471 and 0.456, later agains 0.369–0.430 against 0.362–0.419, the
next request 0.330–0.332 against 0.331–0.334. With the change at the earlier commit against main
at 8a36628, the prompt of 16,384 tokens (one run of each, four agains) took 0.382–0.469 s against
0.406–0.424, and the prefix of 16,400 (three runs of each) 0.439–0.463 for the first again against
0.425–0.464, 0.440–0.542 for the later ones against 0.446–0.519. All restored the whole prefix,
with the same answers.

The workload of "Snapshots on the way through a prompt, under a small prefix cache" below, with
the disk tier, 0.5 GiB in memory and the server started again for a ninth turn of each
conversation; the change at the earlier commit against main at 8a36628 (nothing waited in these
runs, as main dropped nothing), six runs of each, alternating, in two holds:

| | wall, s | first tokens, s | after the restart, s |
|---|---:|---:|---:|
| main | 40.830 [40.723..41.340] | 18.211 [18.142..18.725] | 8.176 [8.163..8.202] |
| this change | 40.685 [40.671..41.951] | 18.095 [18.079..18.958] | 8.185 [8.136..8.223] |

The same 657 blocks and 90 snapshots were written in every run, none dropped, and the answers
were the same. The slowest run with the change was the first of its hold.

Other designs, measured with the same 64k run (one to three runs each):

- the step that ends the request waits until the tier has room for everything: all restored,
  but a step of 622 ms, and the next request's first token at 1.688 s;
- what waits cached again in its place and sent as writes are done: it was gathered and sent
  during the next request's read, 1.091–1.111 s;
- the same, sent only while idle: every trim of the next request evicted the blocks that wait
  and cached them again, 0.26 to 7.7 ms a trim where main took 0.03 ms or less but one of
  1.9 ms, and the next request took 1.088–1.091 s;
- the blocks held as a sequence's but the snapshots with the others: every trim dropped the
  snapshots that wait and kept them again, 0.01 to 0.11 ms, and with 256 tokens out the next
  request took 2.816 s against 2.780 (one run).

Not measured: writing the blocks earlier, while the prompt is read (with a positive prefix cache
it writes blocks that may never leave memory), a prompt longer than twice `spill_limit` (its end
is still dropped), a disk slower than this machine's, and a memory budget that takes what waits.

## Keys and values in 4 bits

`--kv-bits 4` packs the keys and values of the batcher's cache in 4 bits where `--kv-bits 8`
packs them in 8 (the [third memory pass](#peak-memory-third-pass-mlxs-cache-sized-by-the-steps-snapshots-bounded-keys-and-values-in-8-bits)):
MLX's affine quantization along a head's features, 16 levels for each group of 64 features of
each position, as mlx-lm's `--kv-bits 4` packs them; `--key-bits 8` with it keeps the keys in 8
bits and the values in 4. Off by default. The design, its sources and what is promised are in
[design.md](design.md), 9b. Per position Qwen3.5-9B's eight attention layers hold 32,768 bytes
of keys and values in bfloat16, 17,408 in 8 bits, 9,216 in 4 and 13,312 with the keys in 8 and
the values in 4.

Apple M3 Ultra 256 GB, macOS 26.4.1, one session on 2026-12-09 between 16:00 and 16:31 in
holds of the machine's GPU ([`holds.txt`](bench/kv-4-bits/holds.txt)); 1b7a6c5 built with the
`size` profile and `MACOSX_DEPLOYMENT_TARGET=26.2`, mlx-lm 0.32.2 with mlx 0.32.5, the model
files and the harness of [Setup](#setup). Other users' programs ran on the machine throughout,
more than in the earlier sessions: its load averages read 8.6 to 26.6 between the runs.

**Correctness gate: 4 bits do not pass it.** Greedy answers of 32 tokens to the three prompts,
each server started for it. Where an answer leaves the reference's is the number of the first
token that differs, from 1, counted with the model's tokenizer.

| Server | against mlx-lm in bfloat16 | against mlx-lm with the same `--kv-bits` |
|---|---|---|
| serve, bfloat16 | 2 of 3; prompt 2 at token 10 ("A", serve "To") | – |
| serve, `--kv-bits 8` | 2 of 3; prompt 2 at token 29 | 2 of 3; prompt 2 at token 10 ("To", serve "A") |
| serve, `--kv-bits 4` | **0 of 3**; at tokens 20, 10 and 11 | **1 of 3**; prompt 2 at token 21, prompt 3 at token 11 |
| serve, `--kv-bits 4 --key-bits 8` | **0 of 3**; at tokens 20, 2 and 11 | 1 of 3 against mlx-lm's 4 bits; prompt 2 at token 2, prompt 3 at token 11 |
| serve, `--kv-bits 4 --kv-group-size 32` | – | 1 of 3 against mlx-lm's 4 bits in groups of 64; prompt 2 at token 27, prompt 3 at token 11 |
| mlx-lm, `--kv-bits 8` | 2 of 3; prompt 2 at token 10 | – |
| mlx-lm, `--kv-bits 4` | 1 of 3; prompt 1 at token 20, prompt 2 at token 10 | – |

The gate ran twice, half an hour apart, and every server gave the same answers both times.
Where an answer leaves its reference's, the reference's own scores of the two tokens
([`gate-bf16.json`](bench/kv-4-bits/gate-bf16.json), [`gate-kv8.json`](bench/kv-4-bits/gate-kv8.json),
[`gate-kv4.json`](bench/kv-4-bits/gate-kv4.json); a step of bfloat16 is 0.125 at these scores):

| Where | the reference's token and the other | apart by |
|---|---|---:|
| prompt 2, token 10, in bfloat16 and 8 bits against mlx-lm in bfloat16 | "A", "To" | 0.0 |
| prompt 2, token 10, serve in 8 bits against mlx-lm in 8 bits | "To", "A" | 0.125 |
| prompt 2, token 29, serve in 8 bits against mlx-lm in bfloat16 | " from", " and" | 0.125 |
| prompt 1, token 20, 4 bits (serve, mlx-lm) against mlx-lm in bfloat16 | " it", " the" | 0.25 |
| prompt 3, token 11, serve in 4 bits against mlx-lm in bfloat16 | "$,", "$" | 0.125 |
| prompt 2, token 2, serve with keys in 8 bits and values in 4 against mlx-lm in bfloat16 | " tide", " horizon" | 0.25 |
| prompt 2, token 21, serve in 4 bits against mlx-lm in 4 bits | " deep", " endless" | 0.125 |
| prompt 3, token 11, serve in 4 bits against mlx-lm in 4 bits | "$,", "$" | 0.375 |
| prompt 2, token 27, serve in 4 bits in groups of 32 against mlx-lm in 4 bits | " sigh", " song" | 0.125 |

Every one of them is a place where the reference's two best tokens are close: none is further
apart than three steps of bfloat16. Milestone 4's rule takes one step as a tie. By it the gate
passes in bfloat16 and in 8 bits, as before, and fails in 4 bits by one prompt either way:
against mlx-lm in bfloat16 by the first (two steps), against mlx-lm in 4 bits by the third
(three steps).

What the table says:

- In bfloat16 and in 8 bits the one difference is at the 10th token of the second prompt, the
  two candidates of [the gate's](#correctness-gate) bfloat16 tie ("To" and "A"), and it falls
  either way: in this session mlx-lm in bfloat16 wrote "A" and serve "To", the reverse of the
  earlier sessions on this machine, and with 8 bits each server wrote what the other wrote in
  bfloat16.
- In 4 bits the answers are other answers. Against mlx-lm in bfloat16 serve differs in all
  three prompts, at tokens 20 ("Here is how the process works" for "Here is how it works"), 10
  and 11 ("step by step" put in after "$17 \times 23$"); mlx-lm's own 4 bits differ from its
  bfloat16 in two, at tokens 20 and 10, with the same words in the first. Against mlx-lm's 4
  bits serve agrees in the first prompt and differs in the other two. The answers stay fluent
  and on the question in every case; they are not the model's answers with a plain cache.
- Keeping the keys in 8 bits does not bring the answers back: the second prompt leaves at its
  second token ("The horizon" for "The tide"; mlx-lm's bfloat16 scores of the two are 0.25
  apart there), the other two differ where plain 4 bits do. Groups of 32 do not either.
- serve and mlx-lm do not read a prompt the same way with a packed cache, which is one reason
  their 4-bit answers differ. mlx-lm's generation starts from a plain cache and packs it after
  the first forward pass that leaves `--quantized-kv-start` positions in it
  (`maybe_quantize_kv_cache` in `generate.py`, called after every piece of a prompt): with
  `--quantized-kv-start 0` the first piece of a prompt read from an empty cache (up to 2,048
  tokens; all but the last token of these prompts) attends over its own plain keys and values,
  and every pass after it, the one that gives the first token of the answer included, reads
  packed ones, its own piece's too (`QuantizedKVCache.update_and_fetch` packs a piece before
  it returns the cache). serve packs what a step writes before the step reads it, so every
  token reads rounded keys and values, those of its own piece included, and what a sequence
  gets does not depend on how its prompt was cut into pieces. In 8 bits the gate does not show
  the difference; in 4 it may be what it shows, and that was not separated from the other
  differences between the two (the pieces a prompt is read in, the kernels). (This said at
  first that every piece of a prompt reads itself plain in mlx-lm and that the answer's first
  token comes from such a pass; only the first piece does. Read through a packed cache in the
  same pieces, the two engines lose the same: [the next section](#keys-and-values-in-4-and-8-bits-quality).)

**Rates and peak memory.** Workloads 1 and 3 on a server started for each setting, five runs
each, two rounds, the second in the reverse order. One value per round.

| Setting | 1. decode, tok/s (median) | 1. time per token, ms | 1. prefill of 4096 tokens, tok/s | 3. 8 clients, tok/s (median) | 3. 8 clients, time per output token, ms (median; p95) | 3. 4 clients, tok/s | keys and values of the 10,240 positions, GiB | the KV and state pool, GiB | held in the budget, GiB | MLX's peak, GiB | peak footprint at 8 clients, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bfloat16 (the default) | 115.4, 116.9 | 8.67, 8.55 | 1179, 1179 | 177.2, 176.8 | 15.71, 15.70; 15.78, 15.85 | 137.3, 137.9 | 0.313 | 0.705 | 6.72 | 7.29, 7.29 | 8.05, 8.04 |
| `--kv-bits 8` | 115.8, 114.8 | 8.63, 8.71 | 1178, 1180 | 175.6, 176.9 | 15.92, 15.83; 16.10, 15.86 | 136.7, 136.9 | 0.166 | 0.559 | 6.58 | 7.18, 7.18 | 8.01, 7.92 |
| `--kv-bits 4` | 114.3, 116.9 | 8.75, 8.56 | 1175, 1181 | 176.2, 176.9 | 15.81, 15.84; 16.03, 15.87 | 137.2, 137.7 | 0.088 | 0.480 | 6.50 | 7.10, 7.10 | 7.83, 7.88 |
| `--kv-bits 4 --key-bits 8` | 116.0, 114.5 | 8.62, 8.74 | 1178, 1178 | 175.9, 176.7 | 15.89, 15.86; 16.33, 16.08 | 137.3, 136.9 | 0.127 | 0.520 | 6.54 | 7.14, 7.14 | 7.58, 7.58 |

- Decoding costs the same in all four: 114.3 to 116.9 tok/s for one stream, with each setting
  at both ends of that range in one round or the other, and 175.6 to 177.2 tok/s at 8 clients.
  The time per output token at 8 clients reads 0.1 to 0.2 ms more at the median with a packed
  cache than without (15.81 to 15.92 ms against 15.70 and 15.71), and at the 95th percentile
  0.3 to 0.5 ms more in the first round and 0.0 to 0.2 in the second: about 1 % at the median,
  the same for 8 bits and for 4, and smaller than what the rounds differ by at the 95th
  percentile. The 8-bit cache, which one earlier round on this machine read 1 to 8 % slower at
  8 clients, is at that 1 % here.
- The keys and values of the run's 10,240 positions take 0.313 GiB in bfloat16, 0.166 in 8
  bits and 0.088 in 4: 0.53 and 0.28 of bfloat16, as the bytes per position say. That is
  0.08 GiB less than 8 bits in a run whose server holds 6.5 GiB, most of it the weights
  (4.69 GiB), the snapshots (1.32 GiB) and the state of the eight sequences (0.39 GiB), none
  of which the option touches. MLX's peak follows: 7.29, 7.18 and 7.10 GiB.
- The peak footprint reads 8.05 and 8.04 GiB in bfloat16, 8.01 and 7.92 in 8 bits, 7.83 and
  7.88 in 4, and 7.58 twice with the keys in 8 bits and the values in 4, which holds more than
  plain 4 bits does. The footprint of this server takes one of two values a quarter of a GiB
  apart with the same arrays ([Open questions](#open-questions)); the order of the last two
  rows is that, not the option. What the option saves at the peak of this workload is what the
  pool says, 0.15 GiB in 8 bits and 0.22 in 4.
- Where 4 bits would count is a long context: 100,000 positions of this model are 3.05 GiB of
  keys and values in bfloat16, 1.62 in 8 bits and 0.86 in 4. No workload of this harness holds
  such a context, and none was run.
- In every run of workload 3 one stream ended before its 256 tokens, as in the earlier
  sessions: at 221 tokens in bfloat16 and in 8 bits, at 210 in 4 bits, at 192 with the keys in
  8 bits and the values in 4 (the notes of the files).

**The kernel alone.** `paged_bench --quick`, one attention layer's decode step in bfloat16 in
blocks of 32, in the gate's hold with the machine's load average at 25
([`paged_bench.txt`](bench/kv-4-bits/paged_bench.txt)). Over 16 query heads and 4 key heads
of 256 features, 4 bits read 0.93 to 1.05 times the time of 8 bits in ten of eleven shapes
and 1.14 in one (4 sequences of 2048 positions); against the plain blocks the packed ones
read 0.95 to 1.19 times, and 1.27 to 1.40 times for one and four sequences of 512 positions
(0.043 ms plain, 0.060 in 8 bits and 0.056 in 4 for one). Over 32 and 8 heads of 128
features, where a lane's four features are half a word in 4 bits, 4 bits read 0.93 to 1.08
times 8 bits, but 1.25 for one sequence of 512 positions (0.040 ms against 0.032); against
plain, 0.89 to 1.22 from 2048 positions on. A decode step of the whole model shows none of
it (the table above).

Tests: the 61 tests of `paged`, `selected`, `batcher`, `disk` and `selected_batcher` pass on
this machine, those of the 4-bit blocks among them.

What this says: 4 bits cost nothing in speed and save what the arithmetic says, and the answers
of this model change in every prompt of the gate, in mlx-lm as well as here. The option is
there for a caller who has measured that its own task bears it; it stays off, and nothing in
`examples/serve` chooses it.

Files: [`kv-4-bits/`](bench/kv-4-bits/). `round-<round>-<setting>.json` (`bf16`, `kv8`, `kv4`,
`k8v4`), each with its command; `gate-bf16.json` (every server against mlx-lm in bfloat16),
`gate-kv8.json` and `gate-kv4.json` (against mlx-lm with those bits), from the gate's second run,
whose report has the scores at the right tokens (the harness named them wrongly until this
change); `first-gate-*.json`, the first run, the same answers; `paged_bench.txt`; `holds.txt`.

```sh
mlx-rt-serve --model <dir> --port <port> --kv-bits 4                # keys and values in 4 bits, groups of 64
mlx-rt-serve --model <dir> --port <port> --kv-bits 4 --key-bits 8   # the keys in 8 bits
python -m mlx_lm server --model <dir> --port <port> --kv-bits 4 --kv-group-size 64 --quantized-kv-start 0   # the gate's reference for 4 bits
```

## Keys and values in 4 and 8 bits: quality

What [`--kv-bits`](#keys-and-values-in-4-bits) costs in the model's predictions, measured as
perplexity on a public text: the keys and values plain and packed, in MLX RT and in mlx-lm, each
against its own plain cache, with the packed cache read the way serve reads it. The gate of that
section compared 32 greedy tokens of three prompts; this scores every token of the first 131,072
tokens of WikiText-2's test text, at windows of 2,048, 8,192 and 32,768 tokens.

Apple M3 Ultra 256 GB, macOS 26.4.1, 2026-12-11 between 07:00 and 08:56 in holds of the
machine's GPU, one engine at a time; other users' programs ran on the machine, at load averages
of 0.8 to 2.9 at the runs' starts and ends. MLX RT's `--bin perplexity` of `examples/qwen35`
built with `--release` on the prebuilt core of main (MLX 0.32.5 at cfc675e with `patches/`), at
2979428 (the windows of 2,048 tokens at 386e828, which scores the same way and writes no
divergence files); mlx-lm 0.32.2 with mlx 0.32.5, Python 3.14; `mlx-community/Qwen3.5-9B-4bit`,
the model directory of [Setup](#setup).

**MLX RT's 4 bits lose what mlx-lm's lose.** Over the same tokens, the rise of the mean loss with
4 bits is larger in MLX RT than in mlx-lm by 0.000009 nats a token at windows of 2,048 (standard
error 0.000014), 0.000007 at 8,192 (0.000013) and 0.000001 at 32,768 (0.000003): about
0.001 % of perplexity, less than one standard error each time, and under 0.2 % of the rise that
4 bits cause. In 8 bits the difference is 0.000019 (0.000014), 0.000001 (0.000010) and 0.000002
(0.000003). With the plain cache the two engines give every token the same loss within 1e-6
nats (the same perplexity to six decimals). The packed losses of single tokens differ between the
engines by up to 1.5 nats, by 0.0002 nats or less on average: the same packed numbers read by
different kernels (MLX's `dequantize` and fused attention here, `mx.quantized_matmul` in mlx-lm),
which round differently in bfloat16, at the tokens where the model is torn between two answers.

Perplexity, and against the plain cache of the same engine: the change of perplexity, and of the
mean loss in nats per token, with its standard error over tokens and, in brackets, over windows
(64, 16 and 4 of them; neighbouring tokens are not independent, so the first understates the
uncertainty, and the second rests on few windows at the longer lengths). The last column is the
change in MLX RT less the change in mlx-lm, token by token.

| Window | Setting | Tokens scored | MLX RT | against plain | mlx-lm | against plain | MLX RT's change less mlx-lm's, nats |
|---:|---|---:|---:|---|---:|---|---:|
| 2048 | plain | 131008 | 8.7908 | – | 8.7908 | – | – |
| 2048 | kv8-g64 | 131008 | 8.8011 | +0.117 %; +0.00117 ± 0.00032 (0.00040) | 8.8009 | +0.115 %; +0.00115 ± 0.00032 (0.00040) | +0.000019 ± 0.000014 (0.000016) |
| 2048 | kv4-g64 | 131008 | 8.8433 | +0.598 %; +0.00596 ± 0.00080 (0.00117) | 8.8433 | +0.597 %; +0.00595 ± 0.00080 (0.00117) | +0.000009 ± 0.000014 (0.000015) |
| 2048 | k8v4-g64 | 131008 | 8.8232 | +0.369 %; +0.00369 ± 0.00058 (0.00086) | – | – | – |
| 2048 | kv4-g32 | 131008 | 8.8254 | +0.394 %; +0.00393 ± 0.00068 (0.00112) | – | – | – |
| 2048 | kv4-g128 | 131008 | 8.8095 | +0.214 %; +0.00213 ± 0.00085 (0.00173) | – | – | – |
| 8192 | plain | 131056 | 8.3636 | – | 8.3636 | – | – |
| 8192 | kv8-g64 | 131056 | 8.3692 | +0.066 %; +0.00066 ± 0.00035 (0.00042) | 8.3692 | +0.066 %; +0.00066 ± 0.00035 (0.00042) | +0.000001 ± 0.000010 (0.000009) |
| 8192 | kv4-g64 | 131056 | 8.3945 | +0.370 %; +0.00369 ± 0.00105 (0.00240) | 8.3945 | +0.369 %; +0.00368 ± 0.00105 (0.00240) | +0.000007 ± 0.000013 (0.000011) |
| 8192 | k8v4-g64 | 131056 | 8.3776 | +0.167 %; +0.00167 ± 0.00074 (0.00160) | – | – | – |
| 32768 | plain | 131068 | 7.9027 | – | 7.9027 | – | – |
| 32768 | kv8-g64 | 131068 | 7.9064 | +0.047 %; +0.00047 ± 0.00040 (0.00114) | 7.9064 | +0.047 %; +0.00047 ± 0.00040 (0.00114) | +0.000002 ± 0.000003 (0.000002) |
| 32768 | kv4-g64 | 131068 | 7.8698 | -0.416 %; -0.00417 ± 0.00103 (0.00465) | 7.8698 | -0.416 %; -0.00417 ± 0.00103 (0.00465) | +0.000001 ± 0.000003 (0.000002) |
| 32768 | k8v4-g64 | 131068 | 7.8964 | -0.080 %; -0.00080 ± 0.00068 (0.00128) | – | – | – |

The next token's distribution with a packed cache against the plain cache's of the same engine,
token by token: the Kullback-Leibler divergence `sum(p_plain * (log p_plain - log p_packed))` in
nats, and how often the most likely token is the same.

| Window | Setting | MLX RT: mean KL | median | 99th percentile | same top token | mlx-lm: mean KL | median | 99th percentile | same top token |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | kv8-g64 | 0.00259 | 0.00048 | 0.0064 | 98.62 % | 0.00261 | 0.00048 | 0.0064 | 98.62 % |
| 2048 | kv4-g64 | 0.02008 | 0.00393 | 0.0853 | 95.68 % | 0.02008 | 0.00393 | 0.0853 | 95.68 % |
| 2048 | k8v4-g64 | 0.00971 | 0.00234 | 0.0353 | 96.87 % | – | – | – | – |
| 2048 | kv4-g32 | 0.01645 | 0.00291 | 0.0636 | 96.34 % | – | – | – | – |
| 2048 | kv4-g128 | 0.02405 | 0.00526 | 0.1177 | 95.11 % | – | – | – | – |
| 8192 | kv8-g64 | 0.00399 | 0.00045 | 0.0088 | 98.61 % | 0.00399 | 0.00045 | 0.0088 | 98.61 % |
| 8192 | kv4-g64 | 0.02929 | 0.00370 | 0.1391 | 95.72 % | 0.02929 | 0.00370 | 0.1391 | 95.72 % |
| 8192 | k8v4-g64 | 0.01407 | 0.00216 | 0.0467 | 96.94 % | – | – | – | – |
| 32768 | kv8-g64 | 0.00429 | 0.00044 | 0.0072 | 98.63 % | 0.00429 | 0.00044 | 0.0072 | 98.63 % |
| 32768 | kv4-g64 | 0.02862 | 0.00342 | 0.0970 | 95.95 % | 0.02862 | 0.00342 | 0.0970 | 95.95 % |
| 32768 | k8v4-g64 | 0.01239 | 0.00202 | 0.0334 | 97.16 % | – | – | – | – |

What the tables say:

- **4 bits** move the next token's distribution by 0.020 nats of KL on average at windows of
  2,048, 0.029 at 8,192 and 0.029 at 32,768, with a median a fifth to an eighth of the mean,
  and change the most likely token at 4.0 to 4.3 % of the positions. Perplexity rises by 0.60 %
  at windows of 2,048 (five standard errors over windows) and 0.37 % at 8,192 (1.5); at 32,768
  it falls, by 0.42 % in both engines, within one standard error of no change: four windows of
  one text do not resolve a change of this size.
- **8 bits** move it by 0.0026 to 0.0043 nats, change the most likely token at 1.4 % of the
  positions, and raise perplexity by 0.12 %, 0.07 % and 0.05 % in both engines, each within
  three standard errors over windows of none.
- **Keys in 8 bits and values in 4** (MLX RT only; mlx-lm has no such setting) are halfway:
  0.010, 0.014 and 0.012 nats, the most likely token changed at 2.8 to 3.1 %, perplexity
  +0.37 %, +0.17 % and -0.08 %.
- **Groups of 32, 64 and 128 features** in 4 bits, at windows of 2,048: the divergence grows with
  the group, 0.016, 0.020 and 0.024 nats, the same top token at 96.3, 95.7 and 95.1 %. Their
  perplexities are not in that order (+0.39 %, +0.60 %, +0.21 %): groups of 128 score
  0.0038 ± 0.0015 nats a token below groups of 64 (over windows) while moving the distribution
  further. Perplexity counts only the text's own token, and a change can lower it on one text by
  chance; the divergence counts how far the whole distribution moved.
- The divergence grows with the context from 2,048 to 8,192 positions (0.020 to 0.029 in 4 bits,
  0.0026 to 0.0040 in 8) and stays there at 32,768 (0.029 and 0.0043).

The tail: tokens whose loss moved by more than 5 nats, their part of the change of the mean loss,
the change without them, and the share of the mean KL in the 0.1 % of tokens with the largest
(the divergence files of the windows of 2,048 tokens in MLX RT were not written):

| Window | Setting | Engine | tokens moved by > 5 nats | their part of the loss's change | change of the mean loss without them, nats | share of the mean KL in the top 0.1 % |
|---:|---|---|---:|---:|---:|---:|
| 2048 | kv8-g64 | MLX RT | 10 | 0.46 | +0.00064 ± 0.00022 | – |
| 2048 | kv8-g64 | mlx-lm | 10 | 0.46 | +0.00062 ± 0.00022 | 0.62 |
| 2048 | kv4-g64 | MLX RT | 73 | 0.01 | +0.00591 ± 0.00055 | – |
| 2048 | kv4-g64 | mlx-lm | 73 | 0.01 | +0.00590 ± 0.00055 | 0.46 |
| 2048 | k8v4-g64 | MLX RT | 43 | 0.08 | +0.00341 ± 0.00040 | – |
| 2048 | kv4-g32 | MLX RT | 61 | 0.19 | +0.00320 ± 0.00050 | – |
| 2048 | kv4-g128 | MLX RT | 84 | -0.21 | +0.00259 ± 0.00059 | – |
| 8192 | kv8-g64 | MLX RT | 15 | 0.07 | +0.00061 ± 0.00028 | 0.68 |
| 8192 | kv8-g64 | mlx-lm | 15 | 0.07 | +0.00061 ± 0.00028 | 0.68 |
| 8192 | kv4-g64 | MLX RT | 150 | -0.34 | +0.00496 ± 0.00063 | 0.42 |
| 8192 | kv4-g64 | mlx-lm | 149 | -0.35 | +0.00499 ± 0.00063 | 0.42 |
| 8192 | k8v4-g64 | MLX RT | 63 | 0.06 | +0.00157 ± 0.00047 | 0.56 |
| 32768 | kv8-g64 | MLX RT | 20 | -0.20 | +0.00057 ± 0.00027 | 0.71 |
| 32768 | kv8-g64 | mlx-lm | 20 | -0.20 | +0.00057 ± 0.00028 | 0.71 |
| 32768 | kv4-g64 | MLX RT | 129 | 0.42 | -0.00243 ± 0.00059 | 0.48 |
| 32768 | kv4-g64 | mlx-lm | 129 | 0.42 | -0.00244 ± 0.00059 | 0.48 |
| 32768 | k8v4-g64 | MLX RT | 56 | 0.27 | -0.00058 ± 0.00044 | 0.59 |

- Most of the divergence is in a few tokens: the 0.1 % with the largest hold 42 to 71 % of it.
  The losses of a few tokens jump by more than 5 nats, up or down, the same tokens in both
  engines: at windows of 2,048, 10 of 131,008 in 8 bits (8 up, 2 down) and 73 in 4 bits (37 up,
  36 down); at 8,192, 15 and 150 (149 in mlx-lm). Eight of them were looked at
  (`positions-w2048.json`): at each, one setting makes a near-certain prediction that does not
  fit the text and another does not. "Nakt" is followed by "ong" with a probability of 1.000
  plain and in 4 bits, and by " in" in 8 bits (a loss of 11.6); after "Take Me" the plain cache
  and 8 bits give " Du" 0.98 and 0.997, and 4 bits give the text's " Home" 0.997. Such predictions are there with the plain cache too (201 tokens lose more
  than 15 nats plain, in both engines alike), and packing moves where they fall; why the model
  makes them was not looked into. In 8 bits at windows of 2,048 those ten tokens are 46 % of the
  rise of the mean loss; without them it is +0.00064 nats.

The scoring itself, against two other ways of reading the same text:

| Window | MLX RT | mlx-lm | `mlx_lm.perplexity.eval_ppl`, one pass | token losses apart, plain: largest | in 8 bits | in 4 bits |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 8.790761 | 8.790761 | 8.794516 | 4.8e-07 (mean 3e-10) | 1.2 (mean 0.0002) | 1 (mean 0.0002) |
| 8192 | 8.363629 | 8.363629 | – | 9.5e-07 (mean 3e-10) | 0.99 (mean 5e-05) | 1.5 (mean 5e-05) |
| 32768 | 7.902675 | 7.902675 | – | 9.5e-07 (mean 3e-10) | 0.18 (mean 1e-05) | 0.17 (mean 1e-05) |

MLX RT, one token per step (the paged decode kernel) against pieces of 512, over the first two
windows of 2,048 tokens:

| Setting | Tokens | perplexity, one per step | in pieces of 512 | mean loss, one per step less pieces, nats | token losses apart: largest | mean |
|---|---:|---:|---:|---:|---:|---:|
| plain | 4094 | 8.4445 | 8.4259 | +0.0022 ± 0.0012 | 3.867 | 0.02441 |
| kv8-g64 | 4094 | 8.4432 | 8.4160 | +0.0032 ± 0.0013 | 4.118 | 0.02701 |
| kv4-g64 | 4094 | 8.4118 | 8.4177 | -0.0007 ± 0.0014 | 1.232 | 0.04789 |

- With the plain cache, mlx-lm's own `mlx_lm.perplexity.eval_ppl` (one pass per window, no
  cache, batch size 1) gives 8.794516 for the windows of 2,048 tokens, 0.04 % above the 8.790761
  of reading them in pieces through the cache, in both engines.
- One token per step, MLX RT reads the cache with the paged decode kernel instead of gathering
  the blocks; over the first two windows of 2,048 tokens that moves a token's loss by 0.024 nats
  on average with the plain cache, about as much as 8 bits move it (0.024), and the mean loss by
  0.0022 ± 0.0012 nats. Over the same packed numbers the two ways differ by 0.027 nats a token
  in 8 bits and 0.048 in 4. The order of the arithmetic in bfloat16 moves single tokens as much
  as 8-bit rounding does; the averages above are what separates the settings.

**How it was measured.**

- The text: WikiText-2 (Merity et al., arXiv:1609.07843), raw, test split, as the Hugging Face
  dataset `Salesforce/wikitext` publishes it (`wikitext-2-raw-v1/test-00000-of-00001.parquet`,
  revision b08601e, SHA-256 5f1bea06…), read as data: its 4,358 rows in order as one text, an
  empty row as a blank line, so that its articles follow one another (1,287,089 characters).
  Tokenized once with the model's tokenizer as mlx-lm loads it (`mlx_lm.utils.load_tokenizer`),
  without special tokens: 297,054 tokens. Both engines read the same token ids
  (`examples/qwen35/tools/perplexity_text.py`).
- The windows: the first 131,072 tokens cut into 64 windows of 2,048, 16 of 8,192 and 4 of 32,768
  tokens, one after the other, the same text at the three lengths; a window of 32,768 tokens holds
  several articles, one after the other. Each window starts from an empty cache, and its tokens
  after the first are scored: 131,008, 131,056 and 131,068 tokens.
- A token's loss is `logsumexp(logits) - logits[token]` over the logits in float32, as
  `mlx_lm/perplexity.py` computes it (`nn.losses.cross_entropy` on float32 logits); the
  perplexity is the exponential of the mean loss.
- Read through the cache, in pieces: each window's tokens go through the model in pieces of 512
  (the last of a window 511), one forward pass per piece over the engine's cache, and every
  position of a piece is scored. That is how a server reads a long prompt, and it puts most of
  what a query reads in the cache, written by earlier pieces. A piece's own keys and values are
  read as the cache stores them too, in both engines:
  - MLX RT, `--bin perplexity` of `examples/qwen35` (`qwen35::score`): the batched pass the
    batcher runs, over a `PagedCache` made as the batcher makes one (blocks of 32 positions, the
    layers the model declares, `with_quantizations` as `--kv-bits`, `--key-bits` and
    `--kv-group-size` set it). `CacheView::attend` writes a step's keys and values into the pools
    first (packed: `quantize`, then a scatter per array), and a prompt piece then reads its
    blocks gathered and unpacked with `dequantize`, its own positions among them, with MLX's
    fused attention.
  - mlx-lm 0.32.2, `examples/qwen35/tools/perplexity_mlx_lm.py`: `model(x, cache=cache)` per
    piece, the attention layers' `KVCache` replaced by `QuantizedKVCache(group_size=64, bits)`
    before the first token. `QuantizedKVCache.update_and_fetch` (`mlx_lm/models/cache.py`) packs
    the piece's keys and values with `mx.quantize` and returns the packed arrays with the piece
    in them, which `quantized_scaled_dot_product_attention` (`mlx_lm/models/base.py`) reads with
    two `mx.quantized_matmul`.

  So every read of attention is of rounded keys and values in both: no part of a query's context
  is read unrounded, and the size of the pieces changes the order of the arithmetic, not what is
  rounded. mlx-lm's own generation does it otherwise: `generate_step` starts from a plain cache
  and replaces it after the first forward pass that leaves `--quantized-kv-start` positions in it
  (`maybe_quantize_kv_cache`), so the first piece of a prompt, up to 2,048 tokens, reads itself
  plain, and what comes after reads packed keys and values. The gate's mlx-lm reference ran that
  way; this measurement does not.
- For each packed setting, token by token against the same engine's plain cache: the divergence
  of the next token's distribution and whether its most likely token is the same. Each engine
  reads all its settings over a window in one process, piece by piece in turn.
- Only the eight attention layers of Qwen3.5-9B's 32 keep keys and values (every fourth layer:
  4 key heads of 256 features, so four groups of 64, each with a scale and a bias, per head and
  position). The 24 gated delta layers keep a state per sequence in float32 instead, which
  `--kv-bits` does not touch.
- The settings: MLX RT plain (bfloat16, the default), `--kv-bits 8`, `--kv-bits 4` and
  `--kv-bits 4 --key-bits 8`, in groups of 64, and at windows of 2,048 `--kv-bits 4` in groups of
  32 and of 128 as well; mlx-lm plain and `QuantizedKVCache` with `bits` 8 and 4 in groups of 64.
- mlx-lm ships a perplexity script, `mlx_lm.perplexity`: one forward pass per sequence without a
  cache (`eval_ppl`), on data it samples through Hugging Face `datasets`. Without a cache it
  cannot measure a packed one; its `eval_ppl` was run unchanged on the windows of 2,048 tokens
  with the plain model, as a check of the scoring through the cache.
- The scoring path is tested against mlx-lm's on the repository's small model
  (`examples/qwen35/tests/perplexity.rs`, the reference from `tools/loss_reference.py`): read
  through the cache in pieces, the losses agree within 1e-4 of the largest loss in float32 plain,
  5e-2 in bfloat16 and 1e-3 packed in 8 and 4 bits; a packed run must also be ten times closer to
  mlx-lm's packed losses than those are to its plain ones, so that a run that did not pack would
  fail. On the M3 Ultra they agree within 1e-6 in every setting.

What this says: on this text the rounding of 4 bits costs Qwen3.5-9B about 0.6 % of perplexity
at windows of 2,048 tokens, less or not measurably at longer ones, and moves its next-token
distribution by 0.02 to 0.03 nats with the most likely token changed at one position in 25; 8
bits cost a fifth of that in perplexity and about an eighth in divergence. MLX RT's packed cache,
read the way serve reads it, costs what mlx-lm's costs read the same way, to within 2e-5 nats a
token. That the gate's answers changed in 4 bits fits: with the most likely token changed at one
position in 25, three answers of 32 tokens in four would change somewhere (fewer if the model's
own answers hold fewer close calls than this text does). What this does not measure:
any task but predicting this text, other models, mlx-lm's generation with its plain first piece,
and contexts longer than 32,768 tokens.

Files: [`kv-4-bits/quality/`](bench/kv-4-bits/quality/): `mlx-rt-w<window>.jsonl` and
`mlx-lm-w<window>.jsonl`, a header, then a line per window and setting (the sum of its tokens'
losses and divergences, how many kept the top token), then a summary per setting;
`mlx-rt-w2048-piece1.jsonl`, one token per step over the first two windows; `positions-w2048.json`,
the five most likely tokens at the tokens named above (`tools/perplexity_positions.py`);
`summary.json` and `tables.md`, from `tools/perplexity_report.py`. The losses and divergences of
every token (`--losses`, 0.5 MB per setting and window) are not in the repository; the commands
below write them again.

```sh
python3 examples/qwen35/tools/perplexity_text.py text test-00000-of-00001.parquet wikitext-2-raw-test.txt
python3 examples/qwen35/tools/perplexity_text.py tokens wikitext-2-raw-test.txt <model dir> wikitext-2-raw-test.u32
cargo run --release -p qwen35 --bin perplexity -- <model dir> --tokens wikitext-2-raw-test.u32 --limit 131072 \
    --window 2048 --piece 512 --kv plain,8,4,8/4 --out mlx-rt-w2048.jsonl --losses mlx-rt-w2048
python3 examples/qwen35/tools/perplexity_mlx_lm.py <model dir> --tokens wikitext-2-raw-test.u32 --limit 131072 \
    --window 2048 --piece 512 --kv plain,8,4 --out mlx-lm-w2048.jsonl --losses mlx-lm-w2048
python3 examples/qwen35/tools/perplexity_report.py <directory of the results>
```

## The other servers at their latest releases

The other columns of [Results](#results) and of [Second machine](#second-machine-apple-m3-ultra-256-gb)
are runs of mlx-swift-lm 3.33.0 on mlx-swift 0.33.0, mlx-lm 0.32.2 and mlx-vlm 0.8.3, and most of
the sections since measured serve alone or beside one of them. This section is all three servers
again in one session a machine, on 2026-12-09, with the other two at the latest release of
everything they are made of, and serve at main.

### What was released, and what it could move

The latest releases on 2026-12-09, from each project's releases and tags on GitHub and from PyPI:

| | measured until now | latest release | |
|---|---|---|---|
| mlx-swift-lm | 3.33.0 | 3.33.0 (2026-11-17) | no newer release |
| mlx-swift | 0.33.0 | 0.33.1 (2026-12-07) | vendors MLX 0.32.5 (cfc675e) and mlx-c 663004b, where 0.33.0 vendored MLX 0.32.4 (36969c0) and mlx-c 0.8.0 |
| swift-transformers | 1.4.0 | 1.4.0 (2026-11-02) | no newer release |
| swift-huggingface | not pinned (`from: "0.9.0"`) | 1.0.2 (2026-12-08) | the server loads a directory and downloads nothing |
| mlx-lm | 0.32.2 | 0.32.2 (2026-10-16) | no newer release |
| mlx (Python) | 0.32.5 | 0.32.5 (2026-11-25) | no newer release |
| mlx-vlm | 0.8.3 | 0.8.4 (2026-12-07) | |

So of the three servers only the Swift one runs other code than before, and what changed under
it is MLX: until mlx-swift 0.33.1 the Swift server ran MLX 0.32.4 while serve and mlx-lm ran
0.32.5. The comparison of the earlier sections was between two versions of MLX as well as
between three servers; from here all three run MLX 0.32.5 (serve its pinned commit cfc675e with
the three patches of `patches/`, mlx-lm and mlx-vlm the wheel, the Swift server mlx-swift's
copy).

What is in those releases that could move a line here:

- **MLX 0.32.4 to 0.32.5, now under the Swift server** (mlx-swift 0.33.1's release notes name the
  range). For the 4-bit affine products that are most of a Qwen3.5 or Gemma 4 step: staged
  `affine_qmm_t_nax` kernels with split-k (#4682) and `affine_qmv_nax` (#4781) for GPUs with
  neural accelerators, which is prefill and decode on the M6; `qmv_mma` for 3 to 16 rows (#4712,
  #4787) and its use on the M3 Ultra (#4827), wider `qmv_wide` row tiles (#4728). For Qwen3.5's
  recurrent layers: `g` and `beta` kept in float32 in `gated_delta_update` (#4760) and a fix of
  its 4D gate indexing (#4791). For attention: sliding window attention (#4734, which Gemma 4's
  local layers can use), a fused kernel for causal heads of 256 with 512 to 1023 queries
  (#4893), split kernels for a few rows (#4723). Any of these can move the Swift server's decode
  and prefill in either direction on either machine; none changes what serve or mlx-lm run.
- **mlx-swift 0.33.1 itself**: bfloat16 scalars made without an `AsType` node in the graph
  (#534), which removes a node from every operation that mixes a Swift scalar with a bfloat16
  array; an optional weight for `rmsNorm` (#524); the `JACCL` package trait, on by default, left
  on here. Its default features were not changed for the benchmark.
- **mlx-vlm 0.8.3 to 0.8.4**: seven commits. Attention sinks with a quantized KV cache
  (Inkling 2), Gemma 3 and 3n's start token, a MiniCPM router's biases, an embedding model's
  processor, memory profiling of list-backed quantized caches, wired memory for distributed
  workers. Nothing in Gemma 4's path or in the server's generation loop but an import; no line
  here is expected to move from it.
- **mlx-swift-lm has no batched generation**, in 3.33.0 or on its main branch: there is no
  generation call that takes more than one prompt (`generate` and `ChatSession` take one input),
  so `tools/bench/swift-server` still runs one request at a time and queues the others, and its
  lines under concurrency measure that. Its `main.swift` is unchanged.

Not released, and not measured here (each project's main branch since its last release, read
on 2026-12-09):

- mlx-swift-lm, 64 commits since 3.33.0. Two are marked "Batching" (#772, #773: masks, rotary
  positions and attention scaling per row of a batch in the models), which is groundwork and not
  a call to generate for several requests. For decode: the KV cache's state settled every 256
  steps instead of every step (#851), SwiGLU as one compiled kernel in the Llama and Qwen3 MLPs
  and then in the other models (#854, #863). For Gemma 4: a compiled GeGLU, a fused top-k for
  the router and a direct reduction in prefill for the mixture of experts (#865), and the image's
  attention both ways on a warm cache (#813). For prefix reuse, in `ChatSession` and not in
  `generate`, which the benchmark's server calls: a checkpoint before the reply (#716), at the
  end of the system segment (#845), and the cache kept for text turns after an image (#827,
  #873).
- MLX, 87 commits since 0.32.5 (its main is 0.33.0 in development): an int8 path for affine
  `quantized_matmul` on the neural accelerators (#4802), a faster `gated_delta_fused_nax` kernel
  (#5074), 32×32 tiles in the GEMM for few rows (#4961), fusion in the compiler (#4953), a
  `state_at` output of `gated_delta_update` (#4922), smaller tiles for the vector attention
  kernel with heads over 256 (#4941). These would reach all three servers, serve when its pin
  moves.
- mlx-swift, one commit since 0.33.1 (a fix of `compile` with a state array, #536).
- mlx-lm, 26 commits since 0.32.2: a rewritten server ("Server V2", #2040) and an Anthropic
  API (#2066), `/v1/models` answering after the cache scan (#1965), log probabilities read only
  when asked for (#1950). The server is what workloads 2 to 4 measure, so these could move
  mlx-lm's lines when released.
- mlx-vlm, one commit since 0.8.4 (speaker identities in diarization); swift-transformers, one
  (a README entry).

### How it was measured

The method of [Setup](#setup) and [Vision](#vision-gemma-4-with-an-image-workload-5): the same
harness, prompts, commands and model files (`mlx-community/Qwen3.5-9B-4bit`; for workload 5
`mlx-community/gemma-4-26b-a4b-it-4bit` at revision `0d77464eeb233a2da68ebf9d7dc4edaac7db956d`,
each shard checked against its SHA-256 on the Hub). serve is one executable for both machines:
e69110b (main), the `size` profile without MLX's CPU backend, `MACOSX_DEPLOYMENT_TARGET=26.2`,
Xcode 26.5, Rust 1.97.1, 12,744,656 bytes with Gemma 4 in it. The Swift server is built on each
machine from `tools/bench/swift-server` with that machine's Xcode. mlx-lm and mlx-vlm are
installed into new environments, the same packages on both machines
([`environment/`](bench/latest-releases/m3-ultra/environment/)).

On each machine, in one session: the correctness gate; two rounds of workloads 1 to 4, each
server started once a round and running the four workloads, in the order serve, mlx-lm, the
Swift server and the reverse in the second round; then the image gate and rounds of workload 5
(two on the M6, four on the M3 Ultra), the same way with mlx-vlm in mlx-lm's place. Five runs each, one warm-up. The ratios
are serve's against the better of the other two in the same round, and for time per output
token against mlx-lm's, the other server that batches. `pmset` read `lowpowermode 0` at the
start and the end of every hold of a machine (`holds.txt` of each machine).

- **Apple M6 32 GB** (macOS 27.0.1, Xcode 27.2): workloads 1 to 4 in four holds from 21:00 to
  22:05, machine time ([`m6/holds.txt`](bench/latest-releases/m6/holds.txt)); the image gate,
  workload 5, the Swift server's two builds and two rounds of starts in one hold from 23:05 to
  23:13. The desktop session's programs ran as in the earlier sessions (load averages 1.8 to 2.7
  at the starts and ends of the holds, apart from 9.6 at the start of the first); this session's
  download of the Gemma 4 checkpoint was stopped for the length of each hold of workloads 1 to 4
  and had ended before the last. At the start of the last hold another user's model server was
  running (15 % of the memory); it had ended by the end of the hold, and the two rounds of
  workload 5 read alike.
- **Apple M3 Ultra 256 GB** (macOS 26.4.1, Xcode 26.5): workloads 1 to 4 in two holds, 21:44 to
  22:02 and 22:43 to 23:01 ([`m3-ultra/holds.txt`](bench/latest-releases/m3-ultra/holds.txt));
  the image gate, two rounds of workload 5 and the Swift server's two builds in a hold from
  23:21 to 23:25, two more rounds of workload 5 and of the build on mlx-swift 0.33.0 from 23:54
  to 23:55. Other users' programs ran on the machine, as in the earlier sessions: in the first
  hold of workload 5 a virtual machine took 3 to 8 of the CPU's cores and drew its display on
  the GPU, in the second less than one.

Every run completed, and none is left out.

### Workloads 1 to 4, Apple M6 32 GB

Each cell is the two rounds' medians; mlx-lm 0.32.2 with mlx 0.32.5, the Swift server on
mlx-swift-lm 3.33.0 and mlx-swift 0.33.1, serve e69110b.

| Measure | mlx-lm | serve | swift | serve against the better of the other two |
|---|---:|---:|---:|---|
| 1. decode, tok/s (median) | 30.1, 30.3 | 30.9, 31.1 | 31.0, 31.0 | 0.996 ×, 1.002 × (swift) |
| 1. prefill of 4096 tokens, tok/s (median) | 950, 948 | 1146, 1118 | 1053, 1040 | 1.088 ×, 1.075 × (swift) |
| 2. time to first token of the short request, ms (median) | 678, 651 | 505, 510 | 29597, 29776 | 0.745 ×, 0.783 × (mlx-lm) |
| 2. time to first token of the short request, ms (p95) | 25350, 24885 | 604, 588 | 30650, 30838 | 0.024 ×, 0.024 × (mlx-lm) |
| 3. 4 clients, output tok/s (median) | 65.0, 65.8 | 71.9, 73.4 | 27.8, 27.7 | 1.106 ×, 1.116 × (mlx-lm) |
| 3. 4 clients, time per output token, ms (p95) | 42.8, 42.1 | 42.4, 41.1 | 32.5, 32.5 | 0.990 ×, 0.977 × (mlx-lm) |
| 3. 8 clients, output tok/s (median) | 92.0, 93.0 | 105.6, 108.1 | 27.4, 27.4 | 1.148 ×, 1.162 × (mlx-lm) |
| 3. 8 clients, time per output token, ms (p95) | 47.9, 47.2 | 47.3, 45.9 | 33.0, 33.1 | 0.987 ×, 0.972 × (mlx-lm) |
| 3. peak footprint at 8 clients, GiB | 12.28, 12.28 | 7.33, 7.38 | 5.77, 5.79 | 1.270 ×, 1.274 × (swift) |
| 3. KV pool / bytes of the run's tokens | – | 1.00, 1.05 | – | |
| 4. turn 4 time to first token, ms (median) | 159.5, 159.4 | 123.4, 122.9 | 2525, 2550 | 0.774 ×, 0.771 × (mlx-lm) |
| 4. the same prompt cold, ms (median) | 2562, 2561 | 2141, 2165 | 2527, 2547 | |
| 4. turn 4 / cold (median) | 0.062, 0.062 | 0.058, 0.057 | 1.003, 1.002 | |
| start-up to `/v1/models`, s | 0.51, 0.49 | 0.26, 0.77 | 1.97, 0.26 | |
| start-up to the first token, s | 1.42, 1.21 | 0.34, 0.84 | 4.04, 0.32 | |

- Decode is level with the Swift server's (1.00 × in both rounds), prefill 1.09 × and 1.08 × it.
- At 8 clients serve reads 1.148 × mlx-lm's tokens per second in the first round and 1.162 × in
  the second: the line of 1.15 × falls between the two rounds, as it fell between two sessions
  before ([8 clients](#8-clients-prompts-that-arrive-together-read-together)). Its time per
  output token is 0.99 × and 0.97 × mlx-lm's at the 95th percentile, every stream of a run at
  the same pace.
- The peak at 8 clients is 7.33 and 7.38 GiB, 1.27 × the Swift server's 5.77 and 5.79. In these
  runs workload 3 follows workloads 1 and 2 in the same server: the largest step the batcher
  measured is 0.89 and 0.90 GiB, where the fresh servers of
  [Peak memory with the third pass on main](#peak-memory-with-the-third-pass-on-main) read 0.60,
  and MLX's cache, sized by it, reached 0.90 and 0.92 GiB, where it reached 0.62 there; the pool
  (0.71 GiB), the snapshots (0.74) and what the budget held (6.13 and 6.15) are what they were
  there. The pool is 1.00 × and 1.05 × the bytes of the run's tokens (320 and 336 blocks, 320
  held by the running requests), within the 10 % of the line.
- One stream of the Swift server's workload 3 ends at 98 tokens in both rounds (the model's end
  token); its rates count the tokens that arrived. serve's and mlx-lm's streams all ran to 256.

### Workloads 1 to 4, Apple M3 Ultra 256 GB

The same versions.

| Measure | mlx-lm | serve | swift | serve against the better of the other two |
|---|---:|---:|---:|---|
| 1. decode, tok/s (median) | 95.9, 97.4 | 118.0, 117.1 | 114.0, 113.9 | 1.036 ×, 1.028 × (swift) |
| 1. prefill of 4096 tokens, tok/s (median) | 1178, 1178 | 1179, 1179 | 1156, 1157 | 1.001 ×, 1.001 × (mlx-lm) |
| 2. time to first token of the short request, ms (median) | 9459, 9449 | 504, 504 | 15678, 15678 | 0.053 ×, 0.053 × (mlx-lm) |
| 2. time to first token of the short request, ms (p95) | 19772, 19763 | 683, 605 | 19017, 22675 | 0.036 × (swift), 0.031 × (mlx-lm) |
| 3. 4 clients, output tok/s (median) | 132.9, 133.0 | 136.3, 136.2 | 81.4, 81.3 | 1.026 ×, 1.024 × (mlx-lm) |
| 3. 4 clients, time per output token, ms (p95) | 18.8, 17.0 | 14.6, 14.6 | 8.8, 8.8 | 0.776 ×, 0.858 × (mlx-lm) |
| 3. 8 clients, output tok/s (median) | 177.7, 177.6 | 177.4, 178.0 | 81.4, 81.4 | 0.999 ×, 1.002 × (mlx-lm) |
| 3. 8 clients, time per output token, ms (p95) | 20.7, 18.9 | 16.0, 15.8 | 8.8, 8.8 | 0.772 ×, 0.835 × (mlx-lm) |
| 3. peak footprint at 8 clients, GiB | 12.85, 12.85 | 10.17, 10.14 | 6.19, 6.18 | 1.644 ×, 1.642 × (swift) |
| 3. KV pool / bytes of the run's tokens | – | 2.50, 2.50 | – | |
| 4. turn 4 time to first token, ms (median) | 125.5, 125.6 | 137.3, 134.6 | 2197, 2196 | 1.094 ×, 1.072 × (mlx-lm) |
| 4. the same prompt cold, ms (median) | 2090, 2090 | 2073, 2071 | 2197, 2196 | |
| 4. turn 4 / cold (median) | 0.060, 0.060 | 0.066, 0.065 | 1.000, 1.000 | |
| start-up to `/v1/models`, s | 0.76, 0.72 | 0.27, 0.29 | 1.28, 0.34 | |
| start-up to the first token, s | 1.76, 1.55 | 0.32, 0.34 | 4.07, 0.38 | |

- Decode is 1.04 × and 1.03 × the Swift server's, prefill 1.00 × mlx-lm's, the better of the
  two there (the Swift server 1156 and 1157).
- At 8 clients serve reads 1.00 × mlx-lm's tokens per second, where the line asks for 1.15 ×,
  and 0.77 × and 0.84 × its time per output token at the 95th percentile.
- Turn 4's first token comes after 137.3 and 134.6 ms against mlx-lm's 125.5 and 125.6, 1.09 ×
  and 1.07 ×, at 0.066 and 0.065 of its cold time.
- The peak at 8 clients is 10.17 and 10.14 GiB, 1.64 × the Swift server's and 0.79 × mlx-lm's.
  The pool is 2.50 × the bytes of the run's tokens: 800 blocks, of which the running requests
  hold 320 and the rest are kept from workloads 1 and 2, with 3.14 GiB of snapshots and 9.01
  GiB held in the budget, as in the server of
  [Second machine, measured again](#second-machine-measured-again) that ran workloads 1 and 2
  first (9.97 GiB, 2.50 ×). On this machine the budget is 222.7 GiB, and the shares of it that
  bound what is kept are not reached in a run of this length.
- In all three servers one stream of workload 3 ends at 220 or 221 tokens (the model's end
  token).

### Workload 5

Gemma 4 26B-A4B with an image, as in [Vision](#vision-gemma-4-with-an-image-workload-5): the
image gate against mlx-vlm 0.8.4, then rounds of workload 5 with serve, mlx-vlm and the Swift
server (`MLXVLM` of mlx-swift-lm 3.33.0 on mlx-swift 0.33.1), every other round in the reverse
order. Each cell holds the rounds in order. The model ends its answer after 41 to 48 tokens in
every server, as before; decode is over the tokens that came.

**Apple M6 32 GB.** The image gate
([`m6/vision/gate.json`](bench/latest-releases/m6/vision/gate.json)): the second and the third
answers are equal to mlx-vlm's to the end and the first parts at its third token (" features"
where mlx-vlm has " is", both −0.75 in mlx-vlm's log probabilities: a tie), the answers of
[the tower's norms](#the-towers-norms-of-queries-keys-and-values) against mlx-vlm 0.8.3; the
prompt token counts are equal (288, 290 and 294). Both rounds in one hold.

| Measure | mlx-vlm | serve | swift | serve against the better of the other two |
|---|---:|---:|---:|---|
| 5. time to first token, ms (median) | 809.8, 814.9 | 662.6, 671.5 | 695.0, 695.1 | 0.953 ×, 0.966 × (swift) |
| 5. time to first token, ms (p95) | 812.6, 815.8 | 664.9, 675.7 | 697.0, 698.7 | |
| 5. decode after the image, tok/s (median) | 57.8, 57.6 | 57.0, 56.8 | 55.6, 55.5 | 0.985 ×, 0.985 × (mlx-vlm) |
| start-up to `/v1/models`, s | 0.75, 0.84 | 1.46, 1.23 | 1.49, 1.40 | |
| start-up to the first token, s | 3.53, 3.22 | 1.78, 1.58 | 2.86, 1.67 | |

- Time to first token is 0.953 × and 0.966 × the Swift server's: met, as in the session of
  [the tower's norms](#the-towers-norms-of-queries-keys-and-values) (0.956 × and 0.952 ×
  against mlx-swift 0.33.0). serve reads 662.6 and 671.5 ms there where it read 671.1 to 673.7
  before, the Swift server 695.0 and 695.1 where it read 703.6 and 704.9 on 0.33.0, mlx-vlm
  809.8 and 814.9 where 0.8.3 read 810.1 and 811.4.
- Decode after the image is 0.985 × mlx-vlm's and ahead of the Swift server's.
- The starts of this hold, 15.3 GB of weights on a machine of 32 GB, took 1.2 to 1.5 s to
  `/v1/models` for serve and the Swift server, where the M3 Ultra's took 0.49 to 0.76 s;
  whether the weights were still in the file cache was not checked. The start-up line is
  Qwen3.5's ([below](#start-up-with-the-latest-releases)).

**Apple M3 Ultra 256 GB.** The image gate
([`m3-ultra/vision/gate.json`](bench/latest-releases/m3-ultra/vision/gate.json)): serve's three
answers are equal to mlx-vlm's to the end, with the same prompt token counts (288, 290 and 294),
as main's were against mlx-vlm 0.8.3 in [Gemma 4 on the second machine](#gemma-4-on-the-second-machine).
Rounds 1 and 2 ran in the hold in which another user's virtual machine took 3 to 8 of the CPU's
cores; rounds 3 and 4 in a second hold half an hour later, when it took less than one.

| Measure | mlx-vlm | serve | swift | serve against the better of the other two |
|---|---:|---:|---:|---|
| 5. time to first token, ms (median) | 506.6, 507.2, 506.3, 504.9 | 497.4, 497.3, 496.5, 497.6 | 521.5, 519.4, 509.8, 501.4 | 0.982 ×, 0.981 ×, 0.981 × (mlx-vlm), 0.992 × (swift) |
| 5. time to first token, ms (p95) | 508.3, 512.9, 554.1, 505.8 | 498.7, 498.3, 498.1, 498.1 | 523.9, 521.5, 522.4, 518.2 | |
| 5. decode after the image, tok/s (median) | 119.0, 118.6, 118.9, 119.3 | 112.2, 112.0, 112.3, 112.3 | 78.2, 71.3, 76.2, 75.7 | 0.943 ×, 0.944 ×, 0.944 ×, 0.941 × (mlx-vlm) |
| start-up to `/v1/models`, s | 1.07, 0.92, 1.17, 0.90 | 0.51, 0.49, 0.55, 0.52 | 0.76, 0.64, 0.70, 0.67 | |
| start-up to the first token, s | 3.26, 2.96, 3.56, 2.80 | 0.67, 0.64, 0.70, 0.66 | 2.12, 0.76, 0.83, 0.79 | |

- Time to first token is 0.98 × the better of the other two in three rounds and 0.99 × in the
  fourth: the line is met on this machine, where in the earlier sessions it was missed (523.9 ms
  against the Swift server's 498.3 on mlx-swift 0.33.0, with the tower's change alone). serve
  reads 496.5 to 497.6 ms in the four rounds, where main read 520.3 and 520.6 on 2026-12-06
  (65524c6); main has moved since, and what made the 23 ms was not measured apart.
- Against the Swift server on mlx-swift 0.33.0, run in the same two holds
  ([below](#the-swift-server-on-mlx-swift-0330-and-0331)): 497.4 to 498.0 ms, level with serve
  (1.00 ×). The line is met against the latest release, not against the one before it.
- Decode after the image is 0.94 × mlx-vlm's. The Swift server on mlx-swift 0.33.1 decodes at 71
  to 78 tok/s, two thirds of its rate on 0.33.0 (117.3 to 117.8 in the same holds).
- The first start of the Swift server in the session took 2.12 s to its first token, the later
  ones 0.76 to 0.83 s.

### The Swift server on mlx-swift 0.33.0 and 0.33.1

What of the Swift server's change is mlx-swift's: the server built from the same sources with
mlx-swift pinned at 0.33.0 instead of 0.33.1 (every other package at the same version,
[`swift-mlx-swift-0.33.0-Package.resolved`](bench/latest-releases/m3-ultra/environment/swift-mlx-swift-0.33.0-Package.resolved)),
the two builds alternated in the same holds as workload 5 (0.33.1, 0.33.0, 0.33.0, 0.33.1 after
the rounds of the three servers; in the second hold 0.33.0 twice between the rounds).

**Apple M3 Ultra 256 GB** (Xcode 26.5):

| Measure | mlx-swift 0.33.0 | mlx-swift 0.33.1 | 0.33.1 against 0.33.0 |
|---|---:|---:|---|
| 5. time to first token, ms (median) | 498.0, 497.6, 497.9, 497.4 | 522.0, 502.6 (and 521.5, 519.4, 509.8, 501.4 in the rounds above) | 1.01 to 1.05 × |
| 5. decode after the image, tok/s (median) | 117.7, 117.3, 117.6, 117.8 | 75.7, 76.3 (and 78.2, 71.3, 76.2, 75.7) | 0.61 to 0.66 × |
| 1. decode, tok/s (median) | 113.9, 113.8 | 114.1, 112.3 | 1.00 ×, 0.99 × |
| 1. prefill of 4096 tokens, tok/s (median) | 1169, 1167 | 1157, 1157 | 0.99 × |

- On Qwen3.5 the two releases decode at the same rate and 0.33.1 prefills 1 % slower. On
  Gemma 4 with an image 0.33.1 is a third slower to decode: 66.6 to 79.3 tok/s in its 30 runs,
  114.1 to 118.2 in 0.33.0's 20; and 1 to 5 % slower to its first token: the rate falls between
  two patch releases of mlx-swift. Python's mlx 0.32.5 under mlx-vlm and serve's MLX 0.32.5 (its
  pinned commit with the patches of `patches/`) decode the same model on this machine at 119 and
  112 tok/s, so it is not MLX 0.32.5's kernels alone. Where in mlx-swift 0.33.1, or in
  mlx-swift-lm's Gemma 4 on it, the rate goes was not looked into.
- On Qwen3.5 the Swift server reads 112.3 to 114.1 tok/s with either release here, where the
  earlier sessions on this machine read 117.3 to 117.9 with 0.33.0: the 3 % is not mlx-swift's
  0.33.1. The earlier builds took swift-transformers and swift-huggingface at whatever version
  their ranges allowed then, and their `Package.resolved` was not kept, so whether it is those
  packages or the machine is not established.
- The first start of each build in the session took 4.03 s (0.33.0) and 4.07 s (0.33.1) to its
  first token, and 2.15 s for 0.33.0's first start on Qwen3.5 after it; the later starts 0.38
  to 0.86 s.

**Apple M6 32 GB** (Xcode 27.2; the same `Package.resolved` for each build as on the M3 Ultra),
after the rounds of workload 5 in the same hold, in the order 0.33.1, 0.33.0, 0.33.0, 0.33.1 for
workload 5 and then for workload 1:

| Measure | mlx-swift 0.33.0 | mlx-swift 0.33.1 | 0.33.1 against 0.33.0 |
|---|---:|---:|---|
| 5. time to first token, ms (median) | 710.1, 710.9 | 703.3, 706.1 (and 695.0, 695.1 in the rounds above) | 0.99 × |
| 5. decode after the image, tok/s (median) | 55.6, 55.4 | 54.9, 54.9 (and 55.6, 55.5) | 0.99 × |
| 1. decode, tok/s (median) | 30.7, 30.7 | 30.5, 30.8 (and 31.0, 31.0 in the rounds of workloads 1 to 4) | 1.00 × |
| 1. prefill of 4096 tokens, tok/s (median) | 991, 999 | 955, 976 (and 1053, 1040) | 0.96 ×, 0.98 × |

- On this machine mlx-swift 0.33.1 does not slow Gemma 4 down: decode after the image is 0.99 ×
  0.33.0's, and the first token comes 1 % sooner. The third lost on the M3 Ultra is that
  machine's (an M3-generation GPU, macOS 26.4.1, a build with Xcode 26.5), not the release's on
  every Mac.
- Qwen3.5 decodes at the same rate on both releases. Prefill reads 0.96 × and 0.98 × with 0.33.1
  in this hold, and lower for both builds than in the rounds of workloads 1 to 4 an hour before
  (1053 and 1040); the five runs of each build overlap (946 to 1047 tok/s against 976 to 1067).
- The first start of the 0.33.0 build took 4.98 s to its first token on Gemma 4 and 1.73 s on
  Qwen3.5.
- In some of the Swift server's runs of workload 1, with either release, the first of the five
  decode runs reads far above the rest (173 to 176 tok/s on the M6 where the rest read 30.4 to
  31.0, 650 on the M3 Ultra where they read 113 to 114), its 256 tokens arriving bunched; the
  files of the earlier sessions have the same (177.8 to 180.6 on the M6). The medians are over
  the five runs and do not move with it.

### Start-up with the latest releases

Each run of the harness starts its server once, so each round of workloads 1 to 4 has one start
of each server on Qwen3.5. Because serve's start in the M6's second round took 0.84 s, two more
rounds of starts alone followed there (the harness's smoke workload, in the hold of workload 5,
the second round in the reverse order). To the first token, s:

| Machine, round | serve | mlx-lm | swift | serve against mlx-lm | against swift |
|---|---:|---:|---:|---:|---:|
| Apple M6 32 GB, 1 | 0.34 | 1.42 | 4.04 | 0.24 × | 0.08 × |
| 2 | 0.84 | 1.21 | 0.32 | 0.69 × | 2.58 × |
| 3 (starts alone) | 0.33 | 1.28 | 0.33 | 0.26 × | 0.997 × |
| 4 (starts alone) | 0.30 | 1.25 | 0.33 | 0.24 × | 0.92 × |
| Apple M3 Ultra 256 GB, 1 | 0.32 | 1.76 | 4.07 | 0.18 × | 0.08 × |
| 2 | 0.34 | 1.55 | 0.38 | 0.22 × | 0.88 × |

- The line asks for at most 0.5 × mlx-lm's and at most 1.0 × the Swift server's. On the M3 Ultra
  it is met in both rounds. On the M6 it is met in rounds 1, 3 and 4 (at the line against the
  Swift server in round 3) and missed against both in round 2, where serve took 0.77 s to
  `/v1/models` against 0.24 to 0.26 s in the other three; what held it is not known.
- A new Swift build's first start is slow: 4.04 and 4.07 s on Qwen3.5 for the build on
  mlx-swift 0.33.1, 4.98 and 4.03 s on Gemma 4 for the one on 0.33.0 (and that one's first start
  on Qwen3.5 after it 1.73 and 2.15 s). Its other starts on Qwen3.5 took 0.32 to 0.41 s, and one
  0.91 s on the M6. The comparisons of round 1 against the Swift server are with its first start.
- serve starts in 0.30 to 0.34 s on both machines (apart from round 2 on the M6), where main
  took 0.60 to 0.66 s on the M6 and 0.77 to 0.79 s on the M3 Ultra in the earlier sessions
  ([Start-up](#start-up), [Qwen3.5 on main, beside mlx-lm](#qwen35-on-main-beside-mlx-lm)).
  mlx-lm 0.32.2's starts read 1.21 to 1.76 s, about what they read in the earlier sessions
  (1.21 to 2.45 s on the M6, 1.58 to 1.62 s on the M3 Ultra).

### Against the thresholds, with the latest releases

Each line of the design against the better of the other two in the same round (time per output
token against mlx-lm's), every round's figure: two rounds, four of workload 5 on the M3 Ultra,
four of start-up on the M6. The full lines, with the earlier sessions' figures, are in
[Against the thresholds](#against-the-thresholds) and in
[the second machine's](#second-machine-apple-m3-ultra-256-gb).

**Apple M6 32 GB**

| Measure | serve | the better of the other two | ratio | threshold | |
|---|---|---|---|---|---|
| Correctness gate | two of three answers equal, the third parts at one bfloat16 step | mlx-lm 0.32.2 | | milestone 4's rule | met |
| Image gate | two of three equal, the first parts at a tie | mlx-vlm 0.8.4 | | milestone 4's rule | met |
| Decode, tok/s | 30.9, 31.1 | swift 31.0, 31.0 | 1.00 ×, 1.00 × | ≥ 0.98 × | met |
| Prefill, tok/s | 1146, 1118 | swift 1053, 1040 | 1.09 ×, 1.08 × | ≥ 0.98 × | met |
| Time to first token under concurrency, p95, ms | 604, 588 | mlx-lm 25350, 24885 | 0.024 ×, 0.024 × | ≤ 0.5 ×, under 1 s | met |
| 4 clients, tok/s | 71.9, 73.4 | mlx-lm 65.0, 65.8 | 1.11 ×, 1.12 × | ≥ 1.0 × | met |
| 8 clients, tok/s | 105.6, 108.1 | mlx-lm 92.0, 93.0 | 1.148 ×, 1.162 × | ≥ 1.15 × | missed in round 1, met in round 2 |
| 8 clients, time per output token, p95, ms | 47.3, 45.9 | mlx-lm 47.9, 47.2 | 0.99 ×, 0.97 × | ≤ 1.0 × | met |
| Turn 4, ms (/ its cold time) | 123.4, 122.9 (0.058, 0.057) | mlx-lm 159.5, 159.4 | 0.77 ×, 0.77 × | ≤ 0.2 of cold; ≤ 1.0 × | met |
| Vision, time to first token, ms | 662.6, 671.5 | swift 695.0, 695.1 | 0.953 ×, 0.966 × | ≤ 1.0 × | met |
| Peak at 8 clients, GiB | 7.33, 7.38 | swift 5.77, 5.79 | 1.27 ×, 1.27 × | ≤ 1.0 × | missed |
| KV pool / the run's tokens | 1.00, 1.05 | | | within 10 % | met |
| Size, MB | 12.7 | swift 34.4; mlx-lm's environment 498.9 | 0.37 ×; 0.026 × | ≤ 0.5 ×; ≤ 0.1 × | met |
| Start-up to the first token, s | 0.34, 0.84, 0.33, 0.30 | mlx-lm 1.42, 1.21, 1.28, 1.25; swift 4.04, 0.32, 0.33, 0.33 | 0.24 ×, 0.69 ×, 0.26 ×, 0.24 ×; 0.08 ×, 2.58 ×, 0.997 ×, 0.92 × | ≤ 0.5 ×; ≤ 1.0 × | met in rounds 1, 3 and 4; missed in round 2 |

**Apple M3 Ultra 256 GB**

| Measure | serve | the better of the other two | ratio | threshold | |
|---|---|---|---|---|---|
| Correctness gate | two of three answers equal, the third parts at a tie | mlx-lm 0.32.2 | | milestone 4's rule | met |
| Image gate | three of three equal | mlx-vlm 0.8.4 | | milestone 4's rule | met |
| Decode, tok/s | 118.0, 117.1 | swift 114.0, 113.9 | 1.04 ×, 1.03 × | ≥ 0.98 × | met |
| Prefill, tok/s | 1179, 1179 | mlx-lm 1178, 1178 | 1.00 ×, 1.00 × | ≥ 0.98 × | met |
| Time to first token under concurrency, p95, ms | 683, 605 | swift 19017; mlx-lm 19763 | 0.036 ×, 0.031 × | ≤ 0.5 ×, under 1 s | met |
| 4 clients, tok/s | 136.3, 136.2 | mlx-lm 132.9, 133.0 | 1.03 ×, 1.02 × | ≥ 1.0 × | met |
| 8 clients, tok/s | 177.4, 178.0 | mlx-lm 177.7, 177.6 | 1.00 ×, 1.00 × | ≥ 1.15 × | missed |
| 8 clients, time per output token, p95, ms | 16.0, 15.8 | mlx-lm 20.7, 18.9 | 0.77 ×, 0.84 × | ≤ 1.0 × | met |
| Turn 4, ms (/ its cold time) | 137.3, 134.6 (0.066, 0.065) | mlx-lm 125.5, 125.6 | 1.09 ×, 1.07 × | ≤ 0.2 of cold; ≤ 1.0 × | half: the share of cold met, slower than mlx-lm |
| Vision, time to first token, ms | 497.4, 497.3, 496.5, 497.6 | mlx-vlm 506.6, 507.2, 506.3; swift 501.4 | 0.98 ×, 0.98 ×, 0.98 ×, 0.99 × | ≤ 1.0 × | met (1.00 × against swift on mlx-swift 0.33.0) |
| Peak at 8 clients, GiB | 10.17, 10.14 | swift 6.19, 6.18 | 1.64 ×, 1.64 × | ≤ 1.0 × | missed |
| KV pool / the run's tokens | 2.50, 2.50 | | | within 10 % | missed (a server that ran workloads 1 and 2 first) |
| Size, MB | 12.7 | swift 60.2; mlx-lm's environment 498.4 | 0.21 ×; 0.026 × | ≤ 0.5 ×; ≤ 0.1 × | met |
| Start-up to the first token, s | 0.32, 0.34 | mlx-lm 1.76, 1.55; swift 4.07, 0.38 | 0.18 ×, 0.22 ×; 0.08 ×, 0.88 × | ≤ 0.5 ×; ≤ 1.0 × | met |

### What moved since the earlier sessions

Each figure beside the earlier sessions' on the same machine. Those are other sessions, so a
few percent either way can be the session's; where the two releases of the Swift server ran in
the same hold, that comparison is the one to read.

- **The Swift server, mlx-swift 0.33.0 to 0.33.1.** On the M3 Ultra, Gemma 4 with an image
  decodes at 71 to 78 tok/s, where it decoded at 116.9 in the earlier session's first round and
  at 117.3 to 117.8 on 0.33.0 in the same holds, and its first token comes 1 to 5 % later (501
  to 522 ms, against 497.4 to 498.0 on 0.33.0 in the same holds and 498.3 before). On the M6
  neither moves with the release (0.99 × in one hold). This is the one change of a release that
  moves a line: on the M3 Ultra the Vision line is met against the Swift server on 0.33.1 and
  mlx-vlm 0.8.4, and serve is level with the Swift server on 0.33.0. On Qwen3.5 the Swift server
  decodes 2 to 3 % below the earlier sessions on both machines (31.0 tok/s on the M6 where it
  read 31.4 to 31.8, 113.9 and 114.0 on the M3 Ultra where 117.3 to 117.9), and 0.33.0 does the
  same in the same holds, so it is not the release. Its peak at 8 clients is 5.77 and 5.79 GiB
  on the M6 where it was 5.96 to 5.98, and 6.19 and 6.18 on the M3 Ultra where 6.21; 0.33.0 did
  not run workload 3 here, so whether the 0.2 GiB on the M6 is the release is not known. What it
  ships is 34.4 MB on the M6 where it was 31.0, its shader bundle 5.47 MB where 4.70.
- **mlx-lm, the same release (0.32.2 with mlx 0.32.5) in a new environment**, reads what it read
  before within a few percent: on the M6 decode 30.1 and 30.3 tok/s (30.5), prefill 950 and 948
  (950), 92.0 and 93.0 tok/s at 8 clients (91.5, and 93.0 in a later session), turn 4 after
  159.5 ms (158), a peak of 12.28 GiB (12.16 and 12.44); on the M3 Ultra decode 95.9 and 97.4
  (97.8 to 98.2), prefill 1178 (1176 to 1178), 177.7 and 177.6 tok/s at 8 clients (176.5), turn
  4 after 125.5 ms (126), a peak of 12.85 GiB (14.04 in the table's session, 12.84 and 12.90 in
  the later one). Its environment is 498.9 MB where it was 398.3, with its dependencies at their
  current releases; the old environment's list was not kept, so what grew is not broken down.
- **mlx-vlm 0.8.3 to 0.8.4** moves nothing on the M6: Gemma 4's first token after 809.8 and
  814.9 ms (810.1 and 811.4), decode 57.8 and 57.6 tok/s (58.2 and 57.9). On the M3 Ultra its
  server answers in a new environment (fastapi 0.166.0, opentelemetry-api 1.46.1), so workload 5
  has an mlx-vlm column there for the first time: 504.9 to 507.2 ms, 118.6 to 119.3 tok/s.
- **serve, main at e69110b** where the earlier sessions measured older builds (not a version of
  the comparison, but in every ratio). On the M3 Ultra prefill reads 1179 tok/s (1092 and 1093
  on 65524c6), 177.4 and 178.0 tok/s at 8 clients (168.6), turn 4 after 137.3 and 134.6 ms
  (158.5 and 157.1), Gemma 4's first token after 496.5 to 497.6 ms (520.3 and 520.6). On the M6
  turn 4 after 123.4 and 122.9 ms (133.4), Gemma 4's first token after 662.6 and 671.5 ms (671.1
  to 673.7), decode 30.9 and 31.1 tok/s (31.9) and prefill 1146 and 1118 (1194), lower in this
  session as the other two servers' are. It starts in 0.30 to 0.34 s on both machines (apart
  from one start of 0.84 s on the M6), where it took 0.60 to 0.79 s. Its peak at 8 clients on
  the M6, 7.33 and 7.38 GiB, is above main's 6.86 and 6.91 in a server that ran workload 3 only,
  because workload 3 ran here after workloads 1 and 2
  ([above](#workloads-1-to-4-apple-m6-32-gb)); on the M3 Ultra, 10.17 and 10.14 GiB, it is below
  the table's 10.83 in a server that ran workloads 1 and 2 first as here.
- **The lines whose verdict changed.** The M3 Ultra's Vision line, from missed (1.05 ×) to met
  against the latest releases (0.98 to 0.99 ×). The M6's start-up against the Swift server, from
  missed (1.75 × and 1.96 ×) to met in three rounds of four. On the M3 Ultra decode, prefill and
  4 clients, missed in the table's run, are met, as they were with main's changes in the
  sessions since. The M6's peak memory is missed by more (1.27 × where 1.15 × and 1.16 ×), for
  the two reasons above. Tokens per second at 8 clients on the M6 is on the line again, 1.148 ×
  and 1.162 × in two rounds, as it was between two sessions before.

### Files

[`bench/latest-releases/`](bench/latest-releases/), a directory a machine: `round-1/` and
`round-2/` (workloads 1 to 4, one file a server; the correctness gate in `round-1/gate.json`),
`vision/gate.json` and `vision/round-<n>/` (workload 5), `mlx-swift-0.33.0/` and
`mlx-swift-0.33.1/` (the Swift server's two builds, `workload-<w>-round-<n>/`), on the M6
`start-up-round-3/` and `start-up-round-4/` (starts alone), `holds.txt` (when each run ran, with
`pmset` and the load averages at the start and the end of each hold) and `environment/` (the
Python packages, the Swift packages' `Package.resolved`, the toolchains). serve's files name its
executable `bin/mlx-rt-serve`; their `version` field reads 1d7ba43 on the M6 (the commit of this
branch that pins the Swift server's packages, over serve's sources at e69110b) and is empty on
the M3 Ultra (built from an export without git history): both are the same executable of e69110b
(SHA-256 `8080535b1a8a17ac96c7d2d77254b11adbe7fbeb4d480c285a6cc959774011f6`).

## MLX RT 0.3.3 against the latest releases

On 2026-12-26, after MLX RT 0.3.3 was released: the three servers again, one session a machine,
the other two at the latest release of everything they are made of, and serve at the release
(`7057619`), measured the way of [The other servers at their latest
releases](#the-other-servers-at-their-latest-releases). These are the numbers of the README's
first screen and of its animations.

### What was released since 2026-12-09

From PyPI and each project's releases on GitHub, on 2026-12-26:

| | 2026-12-09 | 2026-12-26 | |
|---|---|---|---|
| MLX RT (serve) | e69110b, main; MLX 0.32.5 at cfc675e with the patches of `patches/` | 0.3.3 (`7057619`); MLX 0.33.0 at e3bfb83 and mlx-c 0.8.0 with the patches of `patches/` | |
| mlx-lm | 0.32.2 | 0.32.2 | no newer release |
| mlx (Python) | 0.32.5 | 0.33.0 (2026-12-18) | what mlx-lm 0.32.2 installs now |
| mlx-swift-lm | 3.33.0 | 3.33.0 | no newer release |
| mlx-swift | 0.33.1 | 0.33.1 | no newer release; vendors MLX 0.32.5 |
| swift-transformers | 1.4.0 | 1.4.0 | no newer release |
| swift-huggingface | 1.0.2 | 1.0.2 | no newer release |

So serve and mlx-lm now run MLX 0.33.0 and the Swift server still runs MLX 0.32.5, mlx-swift's
copy. Of the packages the Swift server's resolve took at their latest versions, two moved:
swift-asn1 1.7.6 to 1.8.1 and swift-collections 1.7.7 to 1.7.8
([`environment/`](bench/release-0.3.3/m6/environment/)). mlx-lm's new environments have
transformers 5.27.1 and tokenizers 0.23.3.

### How 0.3.3 was measured

The method of [Setup](#setup): the same harness, prompts, commands and model files
(`mlx-community/Qwen3.5-9B-4bit` at revision `8b2b98c`, and for the Qwen4 animation
`mlx-community/Qwen4-35B-A3B-oQ3e-mtp` at `ef6dc3d`, every shard checked against its SHA-256 on the
Hub). serve is one executable for both machines: 0.3.3 (`7057619`), the `size` profile without
MLX's CPU backend, `MACOSX_DEPLOYMENT_TARGET=26.2`, Xcode 26.5, Rust 1.97.1, 14,182,224 bytes
(SHA-256 `957a193aa20248d27b4e14bc8350ede537db2150ffc67d67c09012b729eb1460`). The Swift server is
built on each machine from `tools/bench/swift-server` with that machine's Xcode (27.2 and 26.5).
mlx-lm is installed into a new environment on each machine (Python 3.12.16 and 3.14.7), and for
SiliconBench into another beside it with aiohttp.

On each machine, in one session: the correctness gate; two rounds of workloads 1 to 4, each
server started once a round and running the four workloads, in the order serve, mlx-lm, the
Swift server and the reverse in the second round; on the M6 two more rounds of starts alone (the
harness's smoke workload), as on 2026-12-09; then the recordings of the README's animations
(`tools/readme-media/record.py`); on the M3 Ultra the Qwen4 recording and SiliconBench. Five runs
each, one warm-up. Each run of a server held a lock of the machine for itself; `pmset` read
`lowpowermode 0` at the start and the end of every hold (`holds.txt` of each machine). Workload 5
(Gemma 4 with an image) was not measured again: no line of the README rests on it.

The commands, with `<dir>` the model's directory and `<swift-server>` the Swift server's
executable:

```sh
python tools/bench/bench.py gate --model <dir> --out round-1 --server mlx-lm --server serve \
  --command 'serve=mlx-rt-serve --model {model} --port {port}'
python tools/bench/bench.py run --server serve --model <dir> --out round-1 --runs 5 \
  --command 'mlx-rt-serve --model {model} --port {port}'
python tools/bench/bench.py run --server mlx-lm --model <dir> --out round-1 --runs 5
python tools/bench/bench.py run --server swift --model <dir> --out round-1 --runs 5 \
  --command '<swift-server> --model {model} --port {port}'
# the starts alone (M6), and the two executables in turns (M3 Ultra)
python tools/bench/bench.py run --server serve --model <dir> --out start-up-round-3 --runs 5 \
  --workloads smoke --command 'mlx-rt-serve --model {model} --port {port}'
# the animations: record.py short for each server, quickstart, chat (Qwen4)
python tools/readme-media/record.py short --server mlx-rt --model <dir> \
  --command 'mlx-rt-serve --model {model} --port {port}' --out short-mlx-rt-m6.json
python tools/readme-media/record.py quickstart --model <dir> --runs 5 --port 8080 \
  --body '{"chat_template_kwargs": {"enable_thinking": false}}' --command 'mlx-rt-serve --model {model}'
python tools/readme-media/record.py chat --model <qwen4-dir> --runs 5 \
  --body '{"chat_template_kwargs": {"enable_thinking": false}}' --command 'mlx-rt-serve --model {model} --port {port}'
```

SiliconBench's commands are below, under [SiliconBench at 0.3.3](#siliconbench-at-033).

- **Apple M6 32 GB** (macOS 27.0.1, Xcode 27.2): the gate and workloads 1 to 4 from 13:17 to
  14:24, machine time, the starts alone to 14:27, the recordings to 14:57. The desktop session's
  programs ran as in the earlier sessions (load averages 2.2 to 3.9 at the starts and ends of
  the holds).
- **Apple M3 Ultra 256 GB** (macOS 26.4.1, Xcode 26.5): the gate and workloads 1 to 4 from 14:27
  to 15:11, each run a hold of at most ten minutes of a lock other users share; then the
  recordings, the Qwen4 recording and SiliconBench to 16:37, and the second recordings of the
  short request (below) and the start-up comparison to 17:01. Other users' programs ran on the
  machine (load averages 1.6 to 3.1 at the starts and ends of the holds, and 5.7 at the end of
  the first recording of MLX RT's short request, during which a build of this session ran).

### The correctness gate at 0.3.3

Greedy chat answers of 32 tokens to the three prompts of [Correctness gate](#correctness-gate),
serve against mlx-lm's server, on each machine ([`m6/round-1/gate.json`](bench/release-0.3.3/m6/round-1/gate.json),
[`m3-ultra/round-1/gate.json`](bench/release-0.3.3/m3-ultra/round-1/gate.json)): what they were on
2026-12-09. Two answers equal mlx-lm's on both machines; the answer to the prompt that asks for a
poem parts at its 10th token, on the Apple M6 32 GB "A" where mlx-lm has "To" (−0.875 and −0.75
in mlx-lm's log probabilities, one bfloat16 step apart), on the Apple M3 Ultra 256 GB "To" where
mlx-lm has "A" (both −0.75: a tie). The prompts' token counts are equal (18, 20 and 27). The gate
passes under milestone 4's rule on both machines, now with both servers on MLX 0.33.0.

### Workloads 1 to 4 at 0.3.3, Apple M6 32 GB

Each cell is the two rounds' figures; mlx-lm 0.32.2 with mlx 0.33.0, the Swift server on
mlx-swift-lm 3.33.0 and mlx-swift 0.33.1, serve 0.3.3.

| Measure | mlx-lm | serve | swift | serve against the better of the other two |
|---|---:|---:|---:|---|
| 1. decode, tok/s (median) | 28.9, 29.0 | 30.1, 30.0 | 29.9, 29.9 | 1.007 ×, 1.005 × (swift) |
| 1. prefill of 4096 tokens, tok/s (median) | 900, 904 | 1120, 1082 | 1040, 1062 | 1.077 ×, 1.019 × (swift) |
| 2. time to first token of the short request, ms (median) | 645, 699 | 354, 517 | 29701, 29682 | 0.549 ×, 0.741 × (mlx-lm) |
| 2. time to first token of the short request, ms (p95) | 30573, 27053 | 676, 630 | 30783, 30856 | 0.022 ×, 0.023 × (mlx-lm) |
| 3. 4 clients, output tok/s (median) | 63.1, 63.6 | 70.9, 72.2 | 26.9, 26.8 | 1.123 ×, 1.135 × (mlx-lm) |
| 3. 4 clients, time per output token, ms (p95) | 43.9, 43.4 | 43.1, 42.0 | 33.7, 33.8 | 0.981 ×, 0.970 × (mlx-lm) |
| 3. 8 clients, output tok/s (median) | 89.6, 90.5 | 102.7, 106.9 | 26.8, 26.8 | 1.146 ×, 1.182 × (mlx-lm) |
| 3. 8 clients, time per output token, ms (p95) | 49.1, 48.5 | 48.1, 46.9 | 33.9, 34.0 | 0.981 ×, 0.966 × (mlx-lm) |
| 3. peak footprint at 8 clients, GiB | 12.29, 12.29 | 6.66, 6.72 | 5.79, 5.79 | 1.150 ×, 1.160 × (swift) |
| 3. KV pool / bytes of the run's tokens | – | 1.25, 1.25 | – |  |
| 4. turn 4 time to first token, ms (median) | 165.8, 165.1 | 126.6, 126.4 | 2469.2, 2474.8 | 0.763 ×, 0.766 × (mlx-lm) |
| 4. the same prompt cold, ms (median) | 2690, 2670 | 2241, 2169 | 2458, 2476 |  |
| 4. turn 4 / cold (median) | 0.062, 0.062 | 0.056, 0.058 | 1.001, 1.002 |  |
| start-up to `/v1/models`, s | 0.55, 0.51 | 0.41, 0.79 | 2.14, 0.29 |  |
| start-up to the first token, s | 1.42, 1.29 | 0.48, 0.86 | 4.30, 0.35 |  |

- The short request's first token comes after 676 and 630 ms at the 95th percentile, 0.022 × and
  0.023 × mlx-lm's 30.6 and 27.1 s; the Swift server's 30.8 and 30.9 s.
- At 8 clients serve reads 1.146 × mlx-lm's tokens per second in the first round and 1.182 × in
  the second: the line of 1.15 × falls between the two rounds again, as on 2026-12-09 (1.148 ×,
  1.162 ×). All three servers read 1 to 4 % less than on 2026-12-09 in workloads 1 and 3 (serve
  102.7 and 106.9 tok/s at 8 clients where 105.6 and 108.1; mlx-lm 89.6 and 90.5 where 92.0 and
  93.0; the Swift server 26.8 where 27.4; decode 30.0 to 30.1, 28.9 to 29.0 and 29.9 where 30.9
  to 31.1, 30.1 to 30.3 and 31.0), so part of it is the session's.
- The peak at 8 clients is 6.66 and 6.72 GiB, 1.15 × and 1.16 × the Swift server's 5.79, where
  it was 7.33 and 7.38 (1.27 ×): the [fourth memory pass](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences)
  is in 0.3.3. MLX's cache reached 0.47 and 0.35 GiB where it reached 0.90 and 0.92; the
  snapshots are what they were (0.74 GiB) and the budget held 6.21 GiB where it held 6.13 and
  6.15. The pool is
  1.25 × the bytes of the run's tokens (400 blocks, 320 held by the running requests and 80
  kept from workloads 1 and 2), where it was 1.00 × and 1.05 ×: over the 10 % of the line.
- Turn 4's first token comes after 126.6 and 126.4 ms, 0.76 × mlx-lm's 165.8 and 165.1.
- One stream of the Swift server's workload 3 ends at 98 tokens in both rounds (the model's end
  token), as before; serve's and mlx-lm's streams all ran to 256.

### Workloads 1 to 4 at 0.3.3, Apple M3 Ultra 256 GB

The same versions.

| Measure | mlx-lm | serve | swift | serve against the better of the other two |
|---|---:|---:|---:|---|
| 1. decode, tok/s (median) | 98.3, 98.4 | 117.4, 117.2 | 113.5, 113.5 | 1.035 ×, 1.033 × (swift) |
| 1. prefill of 4096 tokens, tok/s (median) | 1162, 1165 | 1177, 1175 | 1160, 1159 | 1.014 ×, 1.009 × (mlx-lm) |
| 2. time to first token of the short request, ms (median) | 9606, 9598 | 534, 383 | 15685, 15685 | 0.056 ×, 0.040 × (mlx-lm) |
| 2. time to first token of the short request, ms (p95) | 20160, 20120 | 616, 656 | 19002, 19004 | 0.032 ×, 0.035 × (swift) |
| 3. 4 clients, output tok/s (median) | 133.3, 133.4 | 136.8, 136.9 | 80.9, 81.0 | 1.026 ×, 1.026 × (mlx-lm) |
| 3. 4 clients, time per output token, ms (p95) | 16.8, 16.8 | 14.8, 14.8 | 8.9, 8.9 | 0.879 ×, 0.881 × (mlx-lm) |
| 3. 8 clients, output tok/s (median) | 177.3, 178.2 | 174.0, 173.9 | 81.0, 81.0 | 0.981 ×, 0.976 × (mlx-lm) |
| 3. 8 clients, time per output token, ms (p95) | 18.7, 18.6 | 16.1, 16.0 | 8.9, 8.9 | 0.861 ×, 0.859 × (mlx-lm) |
| 3. peak footprint at 8 clients, GiB | 14.26, 13.94 | 13.38, 13.38 | 6.19, 6.18 | 2.163 ×, 2.166 × (swift) |
| 3. KV pool / bytes of the run's tokens | – | 7.75, 7.75 | – |  |
| 4. turn 4 time to first token, ms (median) | 125.5, 125.5 | 134.7, 134.4 | 2196.6, 2197.4 | 1.073 ×, 1.071 × (mlx-lm) |
| 4. the same prompt cold, ms (median) | 2107, 2106 | 2080, 2082 | 2197, 2197 |  |
| 4. turn 4 / cold (median) | 0.060, 0.060 | 0.065, 0.065 | 1.000, 1.000 |  |
| start-up to `/v1/models`, s | 0.66, 0.65 | 0.43, 0.45 | 1.22, 0.37 |  |
| start-up to the first token, s | 1.61, 1.60 | 0.48, 0.50 | 3.95, 0.42 |  |

- Decode is 1.035 × and 1.033 × the Swift server's (117.4 and 117.2 tok/s against 113.5), and
  1.19 × mlx-lm's 98.3 and 98.4; prefill 1.01 × mlx-lm's, the better of the other two.
- At 8 clients serve reads 174.0 and 173.9 tok/s against mlx-lm's 177.3 and 178.2: 0.981 × and
  0.976 ×, where on 2026-12-09 it read 177.4 and 178.0, level with mlx-lm (1.00 ×). Its time per
  output token at the 95th percentile is 0.86 × mlx-lm's.
- Turn 4's first token comes after 134.7 and 134.4 ms against mlx-lm's 125.5 and 125.5, 1.07 ×,
  at 0.065 of its cold time, as on 2026-12-09 (137.3 and 134.6 against 125.5 and 125.6).
- The peak at 8 clients is 13.38 GiB in both rounds, 2.16 × the Swift server's 6.19 and 0.94 ×
  and 0.96 × mlx-lm's 14.26 and 13.94, where it was 10.17 and 10.14. Workload 3 runs after
  workloads 1 and 2 in the same server, and on this machine 0.3.3 keeps more of them
  ([The prefix cache's share on a large machine](#the-prefix-caches-share-on-a-large-machine)):
  the pool is 2,480 blocks, 7.75 × the bytes of the run's tokens, of which the running requests
  hold 320 and 2,226 are held or kept, with 5.15 GiB of snapshots and 12.66 GiB held in the
  budget of 222.7 GiB, where it was 800 blocks, 3.14 GiB and 9.01 GiB.
- In all three servers one stream of workload 3 ends at 220 or 221 tokens (the model's end
  token), as before.

### Start-up at 0.3.3

Each run of the harness starts its server once, so each round of workloads 1 to 4 has one start
of each server; on the M6 two more rounds of starts alone followed, as on 2026-12-09. To the
first token, s:

| Machine, round | serve | mlx-lm | swift | serve against mlx-lm | against swift |
|---|---:|---:|---:|---:|---:|
| Apple M6 32 GB, 1 | 0.48 | 1.42 | 4.30 | 0.34 × | 0.11 × |
| 2 | 0.86 | 1.29 | 0.35 | 0.67 × | 2.42 × |
| 3 (starts alone) | 0.45 | 1.26 | 0.39 | 0.35 × | 1.15 × |
| 4 (starts alone) | 0.45 | 1.27 | 0.36 | 0.35 × | 1.25 × |
| Apple M3 Ultra 256 GB, 1 | 0.48 | 1.61 | 3.95 | 0.30 × | 0.12 × |
| 2 | 0.50 | 1.60 | 0.42 | 0.31 × | 1.20 × |

- The line asks for at most 0.5 × mlx-lm's and at most 1.0 × the Swift server's. Against mlx-lm
  it is met in five starts of six and missed in the M6's second round (0.67 ×), as on
  2026-12-09 (0.69 ×): there, as then, serve started right after mlx-lm's run, and took 0.79 s to
  `/v1/models` against 0.38 to 0.45 s in the other five. Against the Swift server it is met only
  against a new build's first start (4.30 and 3.95 s) and missed in the other four (1.15 × to
  2.42 ×), where on 2026-12-09 it was met in five of six.
- serve takes 0.45 to 0.50 s to its first token (apart from the 0.86 s), where e69110b took 0.30
  to 0.34 s: 0.38 to 0.45 s to `/v1/models` where 0.24 to 0.29. On the M3 Ultra the two
  executables were then started in turns, three times each, with `bench.py --workloads smoke` in
  one hold: e69110b
  gave its first token after 1.97 s (its first start after it was built), 0.32 and 0.32 s, and
  0.3.3 after 0.48, 0.50 and 0.51 s ([`start-up-ab/`](bench/release-0.3.3/m3-ultra/start-up-ab/)),
  so the difference is the executable's, not the session's. With the times of the lines they
  print, three starts each: 0.3.3 prints the checkpoint's sizes 0.02 s after the launch and
  listens after 0.43 to 0.44 s, e69110b listens after 0.26 to 0.27 s; the 0.17 s is after the
  checkpoint's headers are read and before the port is bound.
- That 0.17 s is the tokenizer's file, read with tokenizers 1.0 since #110 (0.22 before). With
  times printed at each step of the start by a build that is not in the repository, three starts
  each after the first: the weights are loaded in 0.21 to 0.22 s in both executables, while
  `tokenizer.json` is read on its own thread in 0.25 s by e69110b and in 0.41 to 0.42 s by 0.3.3;
  the start waits for the slower of the two, and nothing after them moved (under 1 ms to the port
  in both) ([`phases.json`](bench/release-0.3.3/m3-ultra/start-up-ab/phases.json), where `old` is
  e69110b and `new` 0.3.3). #110's parent
  gives its first token after 0.35 to 0.38 s, #110 after 0.51 to 0.53 s
  ([`bisect-110.json`](bench/release-0.3.3/m3-ultra/start-up-ab/bisect-110.json)). Read alone,
  the file takes 181 to 187 ms with 0.22 and 355 ms with 1.0: 1.0 converts this checkpoint's
  file, in the format of 0.x, to its own format on each read (about 120 ms), then builds its BPE
  tables up front (about 230 ms). The same version encodes the same texts into the same ids 70 to
  90 times faster (a 400 KB text, 156,979 ids: 0.93 ms against 77.9 ms at the median), so the
  change stays: it costs a start 0.16 s once and saves every prompt its share.
- The Swift server's starts other than a new build's first take 0.35 to 0.42 s, mlx-lm's 1.26 to
  1.61 s, about what they took on 2026-12-09 (0.32 to 0.38 s and 1.21 to 1.76 s).

### Size at 0.3.3

What is shipped, as in [Results](#results):

| | serve | mlx-lm's environment | the Swift server |
|---|---:|---:|---:|
| Apple M6 32 GB | 14,182,224 bytes (14.2 MB) | 505,105,643 (505.1 MB) | 28,873,248 and 5,516,482 of resource bundles (34.4 MB) |
| Apple M3 Ultra 256 GB | the same executable | 515,080,579 (515.1 MB) | 54,727,840 and 5,494,637 of resource bundles (60.2 MB) |

On the M6 serve is 0.41 × the Swift server's 34.4 MB (0.37 × before) and 0.028 × mlx-lm's
environment (0.026 ×): both lines of [Against the thresholds](#against-the-thresholds) are met. It
is 1.4 MB larger than e69110b's 12.7 MB: 0.3.3's serve has Qwen4 in it beside Qwen3.5 and Gemma 4,
and MLX 0.33.0; how the 1.4 MB divides between them was not looked into. mlx-lm's environments are
505.1 and 515.1 MB where they were 498.9 and 498.4, with mlx 0.33.0 and the dependencies at their
current releases (the packages are in `environment/`).

### Qwen4, one stream, at 0.3.3

`record.py chat` as for the README's Qwen4 animation: one server with its defaults, a warm-up
request, then the same request five times (greedy, thinking off, at most 300 tokens),
`mlx-community/Qwen4-35B-A3B-oQ3e-mtp` at `ef6dc3d`
([`m3-ultra/chat-m3-ultra.json`](bench/release-0.3.3/m3-ultra/chat-m3-ultra.json)):

| | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
|---|---|---|---|---|---|
| first token, s | 0.621 | 0.067 | 0.073 | 0.080 | 0.078 |
| the last piece, s | 1.865 | 1.264 | 1.269 | 1.277 | 1.277 |
| pieces (tokens the server counts) | 167 (177) | 164 (171) | 164 (171) | 164 (171) | 164 (171) |
| pieces a second (tokens) | 89.5 (94.9) | 129.7 (135.3) | 129.2 (134.8) | 128.4 (133.9) | 128.5 (133.9) |

Runs 2 to 5 read 128 to 130 pieces a second, where 4869fbc, the build of the README's
animation, read 114 (`tools/readme-media/README.md`), with the same answer text; the first token
comes after 67 to 80 ms where it came after 148 to 151. The peak footprint of the process after
the runs is 19.40 GB (19.31 before). The first run's first token took 0.621 s; what it waited for
was not looked into. The M6 was not measured again: its free disk would not hold the checkpoint
beside the rest, so the README's Qwen4 animation and its sentence stay those of 4869fbc on both
machines.

### The README's animations at 0.3.3

`tools/readme-media/record.py` as [its README](../tools/readme-media/README.md) gives it, after
the rounds on each machine; the recordings drawn are in `tools/readme-media/recordings/`, with
every run's times in that README.

- **The short request** (workload 2's load, three runs a server, the first short request of each
  run): on the Apple M6 32 GB MLX RT's first token came after 0.447, 0.638 and 0.598 s, mlx-lm's
  after 25.884, 26.969 and 26.906 s and the Swift server's after 26.192, 26.248 and 26.116 s; on
  the Apple M3 Ultra 256 GB after 0.691, 0.540 and 0.377 s, 21.267, 18.309 and 18.313 s, and
  21.609, 21.576 and 21.623 s. The runs drawn, the median of each: 0.60, 26.91 and 26.19 s on
  the M6; 0.54, 18.31 and 21.61 s on the M3 Ultra (0.58, 26.66, 26.34 and 0.39, 18.13, 21.66
  before). `render.py` now plays the waits 16 times faster where it played them 8 times faster:
  it takes the smallest speed that keeps the animation under 15 s.
- On the M3 Ultra MLX RT was recorded twice: a build of this session ran on the machine during
  the first recording (0.363, 0.554 and 0.605 s, kept as
  [`short-mlx-rt-m3-ultra-first.json`](bench/release-0.3.3/m3-ultra/short-mlx-rt-m3-ultra-first.json)),
  and the second is drawn. The Swift server's three runs there were recorded one a hold, a new
  server for each, because the three take longer than a hold of the shared lock: each of their
  short requests waits 15.6 s or more, ten to a run.
- **The quick start** (five starts a machine): the server listens after 0.39 s on the M6 and
  0.46 s on the M3 Ultra, the first token comes after 0.075 and 0.069 s, and 64 tokens take
  2.16 and 0.60 s (0.40, 0.09, 2.18 and 0.44, 0.07, 0.60 before).

### SiliconBench at 0.3.3

The parts of [bench-siliconbench.md](bench-siliconbench.md) that the README cites, again: the
prompts token for token, the answers at concurrency 1 against mlx-lm's, and the levels chat 1,
agent 1 and agent 16, serve and mlx-lm's server in turns with a fresh server each level, one run
a level, each level a hold. `scripts/benchmark.py` of SiliconBench `58cc538`, unmodified, with
aiohttp 3.14.5, given the split's prompt file (the files it pins on the Hub, `3e9fa20`, the same
SHA-256 as before) with `--prompts`; mlx-lm 0.32.2 with mlx 0.33.0 and transformers 5.27.1 on
Python 3.14.7, started as the benchmark's `serve_mlx_lm.sh` starts it; serve with its defaults.
The commands are those of [bench-siliconbench.md](bench-siliconbench.md#setup).

- **The prompts**: `template_reference.py compare` against the running server: 200 of 200
  requests equal token for token, 561,167 prompt tokens, as before
  ([`template_comparison.json`](bench/release-0.3.3/m3-ultra/siliconbench/template_comparison.json)).
- **The answers, chat at 1**: 64 of 100 identical to mlx-lm's server's, as before; the others
  part at their 3rd to 188th token (median 47; 3 to 220, median 50 before). Of the 36, mlx-lm's
  scores of the two tokens at the parting place are equal in 19, one bfloat16 step apart (0.125)
  in 16 and two steps apart in one (14, 21 and one before); the one is the same as before,
  `p062_long_out256` at its 128th token, " Second" 18.375 against " Race" 18.625. In all 36 the
  two tokens are mlx-lm's two best (35 of 36 before).
- **The answers, agent at 1**, tool calls taken out of both sides: mlx-lm's server sends text
  for 48 requests, as before. 32 of the 48 identical (28 before); of the 16 others mlx-lm's
  scores are equal in 4 and one step apart in 12, and the two tokens are mlx-lm's two best in
  all 16 (of 20 before: 7 equal, 13 one step, 18 with mlx-lm's two best). For the 52 requests
  mlx-lm's server sent no text for, against mlx-lm's own greedy answers
  (`siliconbench_answers.py generate`): 50 of 52 identical (48 before); the other two part at a
  tie (`a085_long_clawsbench`, " files" and " the", both 22.875) and at one step
  (`a079_vlong_bfcl_v3`, ".resolve" 21.25 against ".get" 21.125).

The levels, Apple M3 Ultra 256 GB (other users' programs running, load averages 2.1 to 3.1 at the
starts and ends of the holds; the script and both servers at nice 5, the shell's priority for jobs
it starts in the background, as before):

| Split | Concurrency | Server | Failed | TTFT avg (ms) | TTFT p99 (ms) | Throughput avg (tok/s) | Output (tok/s) | ITL avg (ms) | Latency p50 (s) | Wall (s) | Peak footprint (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chat | 1 | mlx-lm | 0 of 100 | 839.1 | 2995.4 | 98.9 | 51.9 | 10.1 | 1.12 | 175.5 | 8.58 |
| chat | 1 | `mlx-rt-serve` | 0 of 100 | 674.8 | 2961.8 | 115.5 | 62.0 | 8.7 | 1.00 | 144.7 | 13.57 |
| agent | 1 | mlx-lm | 52 of 100 | 4227.0 | 9155.6 | 112.2 | 14.8 | 8.9 | 5.61 | 449.7 | 11.50 |
| agent | 1 | `mlx-rt-serve` | 0 of 100 | 3043.3 | 8826.9 | 109.8 | 21.9 | 9.1 | 3.29 | 379.9 | 14.20 |
| agent | 16 | mlx-lm | 51 of 100 | 23973.1 | 77232.6 | 1.7 | 14.1 | 601.5 | 115.66 | 491.2 | 49.00 |
| agent | 16 | `mlx-rt-serve` | 0 of 100 | 31455.0 | 97503.7 | 3.7 | 24.2 | 269.1 | 48.36 | 338.8 | 15.30 |

mlx-lm's agent lines are over the 48 or 49 requests it answered with text, as in
[bench-siliconbench.md](bench-siliconbench.md#numbers).

- Chat at 1: decode 115.5 tok/s against 98.9 (1.17 times), the first token after 674.8 ms on
  average against 839.1, the level in 144.7 s against 175.5; serve's first tokens came after
  805.6 ms on 2026-12-09.
- Agent at 1: the first token after 3.04 s on average against mlx-lm's 4.23 s, and the level in
  379.9 s against 447.6 s for serve before: the agent split's conversations share prefixes, and
  on this machine serve now keeps more of them
  ([The prefix cache's share on a large machine](#the-prefix-caches-share-on-a-large-machine)).
  Its peak footprint is higher for the same reason, 14.20 GiB against 8.30 before (13.57 against
  7.96 at chat 1).
- Agent at 16: every request answered, the level in 338.8 s against mlx-lm's 491.2 and serve's
  465.1 before. The first token still comes later than mlx-lm's: 31.5 s on average against
  24.0 s, and 97.5 s at the 99th percentile against 77.2 s, where serve read 50.6 and 156.8 s
  before and mlx-lm 21.9 and 76.4 s (with the batcher's default share of each step's prompt
  tokens, `PromptShare::Even`, as before). The peak footprint is 15.30 GiB against 49.00.

### Against the thresholds at 0.3.3

Each line of the design against the better of the other two in the same round (time per output
token against mlx-lm's), every round's figure. Vision is not here: workload 5 was not run.

**Apple M6 32 GB**

| Measure | serve | the better of the other two | ratio | threshold | |
|---|---|---|---|---|---|
| Correctness gate | two of three answers equal, the third parts at one bfloat16 step | mlx-lm 0.32.2 | | milestone 4's rule | met |
| Decode, tok/s | 30.1, 30.0 | swift 29.9, 29.9 | 1.01 ×, 1.01 × | ≥ 0.98 × | met |
| Prefill, tok/s | 1120, 1082 | swift 1040, 1062 | 1.08 ×, 1.02 × | ≥ 0.98 × | met |
| Time to first token under concurrency, p95, ms | 676, 630 | mlx-lm 30573, 27053 | 0.022 ×, 0.023 × | ≤ 0.5 ×, under 1 s | met |
| 4 clients, tok/s | 70.9, 72.2 | mlx-lm 63.1, 63.6 | 1.12 ×, 1.14 × | ≥ 1.0 × | met |
| 8 clients, tok/s | 102.7, 106.9 | mlx-lm 89.6, 90.5 | 1.146 ×, 1.182 × | ≥ 1.15 × | missed in round 1, met in round 2 |
| 8 clients, time per output token, p95, ms | 48.1, 46.9 | mlx-lm 49.1, 48.5 | 0.98 ×, 0.97 × | ≤ 1.0 × | met |
| Turn 4, ms (/ its cold time) | 126.6, 126.4 (0.056, 0.058) | mlx-lm 165.8, 165.1 | 0.76 ×, 0.77 × | ≤ 0.2 of cold; ≤ 1.0 × | met |
| Peak at 8 clients, GiB | 6.66, 6.72 | swift 5.79, 5.79 | 1.15 ×, 1.16 × | ≤ 1.0 × | missed |
| KV pool / the run's tokens | 1.25, 1.25 | | | within 10 % | missed |
| Size, MB | 14.2 | swift 34.4; mlx-lm's environment 505.1 | 0.41 ×; 0.028 × | ≤ 0.5 ×; ≤ 0.1 × | met |
| Start-up to the first token, s | 0.48, 0.86, 0.45, 0.45 | mlx-lm 1.42, 1.29, 1.26, 1.27; swift 4.30, 0.35, 0.39, 0.36 | 0.34 ×, 0.67 ×, 0.35 ×, 0.35 ×; 0.11 ×, 2.42 ×, 1.15 ×, 1.25 × | ≤ 0.5 ×; ≤ 1.0 × | met in round 1; missed in rounds 2 to 4 |

**Apple M3 Ultra 256 GB**

| Measure | serve | the better of the other two | ratio | threshold | |
|---|---|---|---|---|---|
| Correctness gate | two of three answers equal, the third parts at a tie | mlx-lm 0.32.2 | | milestone 4's rule | met |
| Decode, tok/s | 117.4, 117.2 | swift 113.5, 113.5 | 1.03 ×, 1.03 × | ≥ 0.98 × | met |
| Prefill, tok/s | 1177, 1175 | mlx-lm 1162, 1165 | 1.01 ×, 1.01 × | ≥ 0.98 × | met |
| Time to first token under concurrency, p95, ms | 616, 656 | swift 19002, 19004 | 0.032 ×, 0.035 × | ≤ 0.5 ×, under 1 s | met |
| 4 clients, tok/s | 136.8, 136.9 | mlx-lm 133.3, 133.4 | 1.03 ×, 1.03 × | ≥ 1.0 × | met |
| 8 clients, tok/s | 174.0, 173.9 | mlx-lm 177.3, 178.2 | 0.98 ×, 0.98 × | ≥ 1.15 × | missed |
| 8 clients, time per output token, p95, ms | 16.1, 16.0 | mlx-lm 18.7, 18.6 | 0.86 ×, 0.86 × | ≤ 1.0 × | met |
| Turn 4, ms (/ its cold time) | 134.7, 134.4 (0.065, 0.065) | mlx-lm 125.5, 125.5 | 1.07 ×, 1.07 × | ≤ 0.2 of cold; ≤ 1.0 × | half: the share of cold met, slower than mlx-lm |
| Peak at 8 clients, GiB | 13.38, 13.38 | swift 6.19, 6.18 | 2.16 ×, 2.17 × | ≤ 1.0 × | missed |
| KV pool / the run's tokens | 7.75, 7.75 | | | within 10 % | missed (a server that ran workloads 1 and 2 first) |
| Size, MB | 14.2 | swift 60.2; mlx-lm's environment 515.1 | 0.24 ×; 0.028 × | ≤ 0.5 ×; ≤ 0.1 × | met |
| Start-up to the first token, s | 0.48, 0.50 | mlx-lm 1.61, 1.60; swift 3.95, 0.42 | 0.30 ×, 0.31 ×; 0.12 ×, 1.20 × | ≤ 0.5 ×; ≤ 1.0 × | met in round 1; missed against swift in round 2 |

### What moved since 2026-12-09

Each figure beside the session of
[The other servers at their latest releases](#the-other-servers-at-their-latest-releases) on the
same machine; other sessions, so a few percent either way can be the session's.

- **serve, e69110b to 0.3.3** (and MLX 0.32.5 to 0.33.0 under it). Better: the peak at 8
  clients on the M6, 6.66 and 6.72 GiB where 7.33 and 7.38, the fourth memory pass;
  SiliconBench's agent split, the first token at 16 after 31.5 s on average where 50.6 s and
  every level shorter (the prefix cache's share on a large machine). Worse: the short request's
  first token on the M6, 676 and 630 ms at the 95th percentile where 604 and 588 (354 and 517 at
  the median where 505 and 510; on the M3 Ultra 616 and 656 where 683 and 605); 8 clients on the
  M3 Ultra, 174.0 and 173.9 tok/s where 177.4 and 178.0, from
  level with mlx-lm to 0.98 ×; start-up, 0.45 to 0.50 s to the first token where 0.30 to 0.34 s,
  now behind the Swift server's starts other than a new build's first (the tokenizer's file read
  with tokenizers 1.0, [Start-up at 0.3.3](#start-up-at-033)); the peak at 8 clients and
  the footprint under SiliconBench on the M3 Ultra (13.38 GiB where 10.17, 14.20 where 8.30 at
  agent 1), the prefixes it now keeps there; the size, 14.2 MB where 12.7. The same: decode on
  both machines (117.2 to 117.4 tok/s on the M3 Ultra where 117.1 to 118.0; 30.0 to 30.1 on the
  M6 where 30.9 to 31.1, with the other two 3 to 4 % lower in this session as well), turn 4
  (126.4 to 126.6 ms on the M6 where 122.9 to 123.4, 134.4 to 134.7 on the M3 Ultra where
  134.6 to 137.3), the gate's answers.
- **mlx-lm 0.32.2, now on mlx 0.33.0**: on the M3 Ultra decode 98.3 and 98.4 tok/s (95.9 and
  97.4), 8 clients 177.3 and 178.2 (177.7 and 177.6), turn 4 125.5 ms (125.5 and 125.6); on the
  M6 decode 28.9 and 29.0 (30.1 and 30.3), 8 clients 89.6 and 90.5 (92.0 and 93.0), the short
  request's first token at the 95th percentile 30.6 and 27.1 s (25.4 and 24.9), turn 4 165.8 and
  165.1 ms (159.5 and 159.4); its peak at 8 clients 12.29 GiB on the M6 (12.28), 14.26 and 13.94
  on the M3 Ultra (12.85). Its environment is 505.1 MB on the M6 where 498.9.
- **The Swift server, the same release**: decode 113.5 tok/s on the M3 Ultra (114.0, 113.9) and
  29.9 on the M6 (31.0); peak at 8 clients 5.79 GiB on the M6 and 6.19 and 6.18 on the M3 Ultra,
  as before; what it ships 34.4 MB on the M6, 60.2 MB on the M3 Ultra, as before.
- **The lines whose verdict changed**: start-up against the Swift server, met in five starts of
  six before, is now met only against a new build's first start (two of six); the M6's KV pool,
  1.25 × where 1.00 × and 1.05 ×. Still missed: on the M3 Ultra 8 clients' tokens a second,
  further from the line (0.98 × where 1.00 ×), and the M6's peak memory, by less (1.15 × and
  1.16 × where 1.27 ×).

### Files of the 0.3.3 session

[`bench/release-0.3.3/`](bench/release-0.3.3/), a directory a machine: `round-1/` and `round-2/`
(workloads 1 to 4, one file a server; the correctness gate in `round-1/gate.json`), on the M6
`start-up-round-3/` and `start-up-round-4/` (starts alone), on the M3 Ultra `start-up-ab/`
(e69110b's executable and 0.3.3's in turns, `serve-e69110b.json` and `serve-0.3.3.json` in each
of three directories, and `line-times.txt`, the times of the lines each prints as it starts),
`chat-m3-ultra.json` (the Qwen4 recording),
`short-mlx-rt-m3-ultra-first.json` (the recording made during a build) and `siliconbench/` (as
`bench/siliconbench/`: each level's result, outputs, footprint and printout, the answer
comparisons and the template comparison), `holds.txt` (when each run ran, with `pmset` and the
load averages at the start and the end of each hold) and `environment/` (the Python packages, the
Swift packages' `Package.resolved`, the toolchains; on the M3 Ultra also SiliconBench's
environment). serve's files name its executable `bin/mlx-rt-serve`, and their `version` field
names no commit: it was built from an export of the release without git history.

## Adapters chosen per request (workload 7)

`--lora-modules name=directory` loads low-rank adapters (LoRA, DoRA) beside the weights; each is
a model of `/v1/models`, and requests with different adapters, and with none, share the
batcher's steps. Nothing is merged into the weights. The design, its sources and what is
promised are in [design.md](design.md), 9d. The adapters measured are random ones written by
`tools/make_adapters.py` in mlx-lm's layout: all 248 linear layers of the model's 32 blocks
(216 of 4096 inputs, the 32 `down_proj` of 12288), float32, scale 20, eight of each rank: 82.5
MiB each at rank 8, 165.1 at 16 and 660.4 at 64. What a forward pass costs does not depend on
the values. A public adapter, trained, is in the gate.

### With the gathered products (a5879a2, 474dc8e)

Decoding steps of several adapters now multiply each row by its adapter's matrices as vectors,
MLX's gathered matrix-vector products, with the adapters of every rank in one buffer per matrix
read through windows ([design.md](design.md), 9d). Apple M3 Ultra 256 GB, macOS 26.4.1, in holds
of the machine's GPU on 2026-12-10 and until 00:28 on the 11th ([`holds.txt`](bench/adapters/holds.txt)), three rounds, each
server built with the `size` profile and `MACOSX_DEPLOYMENT_TARGET=26.2`:

- Round 1: this branch at a5879a2, beside main at f4cce45 and the branch before the change at
  4ae400b (d3dc608's code, measured in the next part).
- Rounds 2 and 3: this branch at 474dc8e, which is a5879a2 with main at 0c45583 (its fourth
  memory pass, below) merged into it, beside main at 0c45583; round 2 in the reverse order of
  round 1 and with 4ae400b again, round 3 in round 1's order without 4ae400b.

Three runs of each workload on this branch and main (five of workloads 1 and 3), one on 4ae400b,
whose decoding with two adapters or more takes minutes a run. Values of the rounds are written
"round 1 / round 2 / round 3". The machine's load averages (1 minute) read 2.3 to 14.8 at the
starts of the runs of round 1 and 1.4 to 10.0 in rounds 2 and 3, but for the last hold of round
3 (rank 8 and workloads 1 and 3: 10.7 to 32.1, other work on the machine), whose workloads 1 and
3 were run again as rounds 4 and 5. Tests: the workspace's 564 tests pass on this machine at 474dc8e
(2 ignored, the Neural Engine's), those of `lora` (8), `lora_batcher` (4), qwen35's `adapters`
(2) and serve's (11) among them, and on CI.

Main itself moved between the rounds: at 0c45583 its 8 clients take 15.98 and 16.01 ms per
output token where f4cce45's took 15.70, and so does every server here on the base model. The
ratios below are within a round.

**The cost per number of adapters in a step.** Workload 7 (8 clients, distinct 1024-token
prompts, 256 tokens out) on the server with the eight adapters of rank 16 loaded, and on the
server with eight of three ranks loaded (three of rank 8, three of 16, two of 64, in that order,
so that two adapters are two of rank 8 and eight are all three ranks); the base model on main's
server without adapters. Time per output token at the median, ms, and its ratio to one adapter's
in the same round; 4ae400b in rounds 1 and 2:

| 8 clients on | this branch, rounds 1 / 2 / 3 | against one adapter | 4ae400b, rounds 1 / 2 | against one adapter |
|---|---:|---:|---:|---:|
| the base model, main's server without adapters | 15.70 / 15.98 / 16.01 | | | |
| the base model, server with the eight of rank 16 | 15.67 / 16.00 / 16.05 | | 15.65 / 15.86 | |
| 1 adapter of rank 16 (all eight clients on it) | 22.18 / 22.41 / 22.49 | 1.00 | 24.75 / 24.78 | 1.00 |
| 2 adapters of rank 16 (four clients each) | 19.64 / 19.93 / 19.94 | **0.89 / 0.89 / 0.89** | 113.56 / 114.11 | 4.59 / 4.61 |
| 8 adapters of rank 16 (one each) | 20.27 / 20.53 / 20.57 | **0.91 / 0.92 / 0.91** | 109.15 / 109.22 | 4.41 / 4.41 |
| the base model, server with the three ranks | 15.64 / 15.99 / 16.02 | | 15.67 / 15.66 | |
| 1 adapter (rank 8), three ranks loaded | 22.60 / 22.91 / 23.03 | 1.00 | 25.26 / 25.19 | 1.00 |
| 2 adapters of rank 8, three ranks loaded | 19.53 / 19.83 / 19.89 | **0.86 / 0.87 / 0.86** | 110.35 / 110.55 | 4.37 / 4.39 |
| 8 adapters of three ranks (one each) | 25.51 / 25.56 / 25.38 | **1.13 / 1.12 / 1.10** | 313.13 / 306.83 | 12.39 / 12.18 |

Against the base model on the same server, this branch: one adapter 1.40 to 1.44 times its time
per output token, two 1.24 to 1.25, eight of rank 16 1.28 to 1.29, eight of three ranks 1.58 to
1.63; 4ae400b: 1.56 to 1.61, 7.0 to 7.3, 6.9 to 7.0 and 19.6 to 20.0.

The same runs: tokens per second together, the time to first token of the eight prompts (read
at once) and the peak footprint, "this branch, rounds 1 / 2 / 3; 4ae400b, rounds 1 / 2":

| 8 clients on | tok/s | time to first token, s | peak footprint, GiB |
|---|---:|---:|---:|
| the base model, main's server without adapters | 177.9 / 176.8 / 176.4 | 7.51 / 7.51 / 7.52 | 7.82 / 7.38 / 7.38 |
| the base model, server with the eight of rank 16 | 177.7 / 176.7 / 176.6; 178.0 / 177.2 | 7.53 / 7.50 / 7.51; 7.52 / 7.51 | 9.18 / 9.27 / 8.82; 9.18 / 9.18 |
| 1 adapter of rank 16 | 144.1 / 144.2 / 143.8; 136.3 / 136.1 | 8.55 / 8.49 / 8.50; 8.72 / 8.72 | 9.15 / 8.93 / 8.94; 9.17 / 9.13 |
| 2 adapters of rank 16 | 138.6 / 142.3 / 142.0; 53.0 / 52.9 | 9.77 / 9.31 / 9.35; 9.67 / 9.64 | 9.25 / 9.08 / 9.08; 9.21 / 9.14 |
| 8 adapters of rank 16 | 137.3 / 140.1 / 138.1; 54.5 / 54.5 | 9.75 / 9.39 / 9.58; 9.73 / 9.72 | 9.17 / 9.07 / 8.91; 9.22 / 9.24 |
| the base model, server with the three ranks | 178.1 / 176.8 / 176.4; 178.0 / 177.9 | 7.51 / 7.50 / 7.52; 7.51 / 7.52 | 10.64 / 10.29 / 10.29; 10.64 / 10.63 |
| 1 adapter, three ranks loaded | 143.5 / 142.7 / 142.3; 135.1 / 135.3 | 8.51 / 8.51 / 8.52; 8.71 / 8.71 | 10.60 / 10.37 / 10.37; 10.59 / 10.59 |
| 2 adapters of rank 8, three ranks loaded | 139.5 / 143.3 / 142.9; 54.3 / 54.1 | 9.70 / 9.23 / 9.26; 9.58 / 9.65 | 10.62 / 10.56 / 10.56; 10.58 / 10.58 |
| 8 adapters of three ranks | 118.3 / 121.2 / 121.4; 20.1 / 20.5 | 10.81 / 10.39 / 10.38; 22.12 / 21.47 | 10.64 / 10.37 / 10.39; 10.53 / 10.53 |

- **Several adapters in a step cost what one does, or less, in all three rounds.** Two and eight
  adapters of rank 16: 0.89 and 0.91 to 0.92 times one adapter's time per output token (19.93
  and 20.53 ms against 22.41 in round 2), where at 4ae400b they cost 4.6 and 4.4 times one, 7
  times the base model. 8 clients on eight adapters get 137 to 140 tok/s together, 2.5 times
  4ae400b's 54.5.
- **Ranks mixed: 1.10 to 1.13 times one adapter.** Eight adapters of three ranks, 25.38 to 25.56
  ms per output token, against 306.83 and 313.13 at 4ae400b (12 times less): every row is read
  through windows of the largest rank of the step, 64, so the rows of rank 8 and 16 cost a
  little more than alone.
- **One adapter costs less than at 4ae400b**: 1.40 to 1.44 times the base model against 1.56 to
  1.61 (22.41 ms against 24.78 in round 2), what one adapter also costs mlx-lm (1.58, below).
  Its two plain products are 4ae400b's, with `A` read through a transposed view and the scale,
  cast and sum compiled into one kernel. Two adapters cost less than one: as vectors, 8 rows
  cost less than one adapter's two plain products. The rows of an adapter that has all the rows
  of a step are not tried as vectors in the server.
- **Prompts at ranks 8 and 16 and with ranks mixed: as before, or sooner.** On two and eight
  adapters of rank 16 the eight prompts reach their first token in 9.31 to 9.77 and 9.39 to
  9.75 s against 4ae400b's 9.64 to 9.67 and 9.72 to 9.73: within 1% of it in round 1 (1.3% for two of rank 8 beside
  the other ranks), 3 to 4% sooner at the merged head in round 2. Sooner on one adapter (8.49 to 8.55 against 8.72), and
  in half the time on eight of three ranks (10.38 to 10.81 s against 21.47 and 22.12).
- The base model runs at main's speed on either server in every round. The peak footprint is
  4ae400b's or less: within 0.1 GiB of it in round 1 (the arrays are the same, laid otherwise),
  and 0.02 to 0.36 GiB under it in round 2 at the merged head in every run but one (the base
  model on the server with rank 16, 0.09 over), with main's fourth memory pass.
- Every stream gave its 256 tokens in these runs.

**Ranks 8 and 64.** The same workload with the eight of rank 8 and the eight of rank 64 loaded
(rank 16 from the table above): time per output token at the median, ms, on 1, 2 and 8
adapters, the ratios to one adapter, and the time to first token of the eight prompts, s;
rounds 1 / 2 / 3 of this branch, rounds 1 / 2 of 4ae400b.

| Eight adapters loaded | 1 adapter | 2 adapters | 8 adapters | 2 against 1 | 8 against 1 |
|---|---:|---:|---:|---:|---:|
| rank 8, this branch | 22.66 / 22.85 / 22.83 | 19.47 / 19.60 / 19.59 | 19.51 / 19.69 / 19.66 | 0.86 / 0.86 / 0.86 | **0.86 / 0.86 / 0.86** |
| rank 8, 4ae400b | 25.37 / 25.30 | 109.61 / 110.08 | 105.97 / 105.38 | 4.32 / 4.35 | 4.18 / 4.17 |
| rank 16, this branch | 22.18 / 22.41 / 22.49 | 19.64 / 19.93 / 19.94 | 20.27 / 20.53 / 20.57 | 0.89 / 0.89 / 0.89 | **0.91 / 0.92 / 0.91** |
| rank 16, 4ae400b | 24.75 / 24.78 | 113.56 / 114.11 | 109.15 / 109.22 | 4.59 / 4.61 | 4.41 / 4.41 |
| rank 64, this branch | 22.68 / 22.99 / 23.06 | 20.93 / 21.27 / 21.24 | 24.86 / 24.98 / 24.96 | 0.92 / 0.93 / 0.92 | **1.10 / 1.09 / 1.08** |
| rank 64, 4ae400b | 24.92 / 25.08 | 108.41 / 108.85 | 107.06 / 107.98 | 4.35 / 4.34 | 4.30 / 4.31 |

| Eight adapters loaded | tok/s on 0 adapters | on 1 | on 2 | on 8 | first token on 0, s | on 1 | on 2 | on 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 8, this branch | 177.7 / 176.7 / 176.3 | 143.1 / 142.7 / 142.5 | 139.7 / 138.7 / 139.5 | 139.6 / 138.9 / 139.0 | 7.52 / 7.51 / 7.57 | 8.53 / 8.53 / 8.54 | 9.72 / 9.79 / 9.69 | 9.68 / 9.68 / 9.67 |
| rank 8, 4ae400b | 177.3 / 177.2 | 134.7 / 134.9 | 53.9 / 53.7 | 55.8 / 55.3 | 7.54 / 7.55 | 8.73 / 8.72 | 10.05 / 10.05 | 9.69 / 10.15 |
| rank 16, this branch | 177.7 / 176.7 / 176.6 | 144.1 / 144.2 / 143.8 | 138.6 / 142.3 / 142.0 | 137.3 / 140.1 / 138.1 | 7.53 / 7.50 / 7.51 | 8.55 / 8.49 / 8.50 | 9.77 / 9.31 / 9.35 | 9.75 / 9.39 / 9.58 |
| rank 16, 4ae400b | 178.0 / 177.2 | 136.3 / 136.1 | 53.0 / 52.9 | 54.5 / 54.5 | 7.52 / 7.51 | 8.72 / 8.72 | 9.67 / 9.64 | 9.73 / 9.72 |
| rank 64, this branch | 177.9 / 176.3 / 176.6 | 142.0 / 141.1 / 140.7 | 133.0 / 135.7 / 135.7 | 120.8 / 122.6 / 122.6 | 7.52 / 7.52 / 7.52 | 8.64 / 8.65 / 8.68 | 10.06 / 9.68 / 9.67 | 10.60 / 10.33 / 10.33 |
| rank 64, 4ae400b | 168.5 / 173.6 | 134.7 / 134.4 | 54.8 / 54.7 | 55.2 / 54.8 | 8.14 / 7.78 | 8.85 / 8.84 | 9.69 / 9.70 | 9.81 / 9.83 |

- Decoding: two or eight adapters cost 0.86 to 0.92 times one at ranks 8 and 16, and at rank 64
  0.92 to 0.93 (two) and 1.08 to 1.10 times (eight; 24.98 ms against 22.99 in round 2), the
  same in every round, where 4ae400b's cost 4.2 to 4.6 times one at every rank. The products as
  vectors grow with the rank; the plain products of one adapter at 8 rows hardly do.
- **Prompts on eight adapters of rank 64: 5% slower than 4ae400b.** The eight prompts read at
  once reached their first token in 10.33 s on eight adapters of rank 64 in rounds 2 and 3
  (10.60 in round 1), against 9.81 and 9.83 at 4ae400b: 5% more at the merged head, 8% in round
  1. On two adapters of rank 64, 9.68 and 9.67 s in rounds 2 and 3, 4ae400b's 9.69 to 9.70
  (10.06 in round 1, 4% more). Eight prompts on eight adapters are about 40 rows each in a
  step, under the limit of 64 rows read as vectors, which was chosen from the chain at rank 16;
  the chain at rank 64 (below) puts vectors and a pair of plain products per adapter level at
  32 rows each and the plain products ahead at 64. A limit that depends on the rank is not in
  this change. At ranks 8 and 16 prompts cost what they did, or less.
- One stream of the 24 on eight adapters of rank 8 ended at 94 tokens of its 256, in each of
  the three rounds (one of the three runs of workload 7 each time). At d3dc608 rank 8's runs
  gave every token, and the run with ranks mixed had two such streams (192 and 95 tokens):
  greedy answers on these random adapters can reach an end of text. The products as vectors add
  in another order than the sorted gather (the tests bound the difference against mlx-lm),
  which can tip a near tie either way; not looked into further.

**Prompts read while adapters decode (workload 8).** Workload 7's clients on the base model, on
one adapter of rank 16 and each on an adapter of its own, starting half a second apart, so that
the steps that decode the first clients' tokens also read the later clients' prompts (a step's
rows: the decoding rows of up to seven adapters, and a piece of a prompt on another). Rounds
1 / 2 / 3 of this branch and main, rounds 1 / 2 of 4ae400b.

| 8 clients, half a second apart, on | tok/s | time per output token, ms: median; p95 | time to first token, s: median; p95 |
|---|---:|---:|---:|
| the base model, main | 170.7 / 170.5 / 170.0 | 19.58 / 20.29 / 19.80; 42.01 / 42.08 / 42.19 | 4.56 / 4.61 / 4.55; 5.27 / 5.26 / 5.27 |
| the base model, this branch with the eight of rank 16 loaded | 170.9 / 170.3 / 170.4 | 19.56 / 20.31 / 20.35; 41.99 / 42.11 / 42.09 | 4.55 / 4.62 / 4.61; 5.26 / 5.26 / 5.26 |
| the base model, 4ae400b | 169.6 / 170.3 | 20.77 / 20.44; 39.40 / 39.49 | 4.63 / 4.60; 5.22 / 5.16 |
| 1 adapter, this branch | 140.7 / 141.9 / 142.1 | 26.21 / 26.07 / 25.99; 50.84 / 50.50 / 50.37 | 5.65 / 5.47 / 5.46; 6.21 / 6.11 / 6.11 |
| 1 adapter, 4ae400b | 133.4 / 133.7 | 28.84 / 28.80; 49.11 / 49.09 | 5.70 / 5.68; 6.19 / 6.17 |
| 8 adapters, this branch | 135.3 / 138.4 / 138.5 | 25.42 / 24.91 / 24.74; 53.26 / 52.07 / 52.04 | 6.46 / 6.44 / 6.28; 6.99 / 6.93 / 6.73 |
| 8 adapters, 4ae400b | 47.1 / 47.1 | 121.77 / 121.95; 143.31 / 143.50 | 9.72 / 9.69; 10.44 / 10.41 |

- With prompts being read beside them, eight adapters decode at one adapter's cost in every
  round: 24.74 to 25.42 ms per output token at the median against 25.99 to 26.21 on one (0.95
  to 0.97 times), and 1.22 to 1.30 times the base model; 4ae400b's 121.8 to 122.0, 4.8 times as
  long. The 95th percentile, the steps that read a piece of a prompt, is 52.0 to 53.3 ms
  against 143.3 to 143.5.
- Each prompt reaches its first token sooner than at 4ae400b: 6.28 to 6.46 s at the median on
  eight adapters against 9.69 and 9.72, 5.46 to 5.65 on one against 5.68 and 5.70.
- The base model on this branch's server with the adapters loaded: main's tokens per second and
  95th percentiles in every round. The median time per output token is main's in rounds 1 and
  2 (19.56 against 19.58, 20.31 against 20.29) and 0.55 ms over it in round 3 (20.35 against
  19.80), where main's own median moved by 0.5 ms from round 2: the median of this workload
  falls between two clients' times, 3 to 4 ms apart.

**No adapters, or adapters loaded and unused: main's speed.** Workloads 1 and 3, five runs each,
on main's server, on this branch's without adapters, and with the eight of rank 16 loaded and
none asked for. Round 1 at a5879a2 beside main at f4cce45, the others at 474dc8e beside main at
0c45583; the order of the three servers differs between the rounds. The last hold of round 3
ran beside other work on the machine (load averages of 15 to 32 at the starts of its runs) and
round 4 beside less of it (4 to 7), so the two workloads were run a fifth time on a quiet
machine (2 to 3).

| Round | Server | 1. decode, tok/s (median; its five runs) | 1. prefill of 4096 tokens, tok/s | 3. 4 clients, tok/s | 3. 8 clients, tok/s | 3. 8 clients, time per output token, ms (median; p95) | 3. MLX's peak at 8 clients, GiB | 3. peak footprint, GiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | main (f4cce45) | 117.4; 115.8 to 117.7 | 1178 | 135.7 | 177.3 | 15.68; 15.78 | 7.29 | 7.73 |
| 1 | this branch, no adapters (a5879a2) | 116.4; 116.1 to 116.7 | 1176 | 137.9 | 177.8 | 15.65; 15.72 | 7.29 | 8.05 |
| 1 | this branch, eight of rank 16 loaded, none asked for (a5879a2) | 117.5; 116.8 to 118.1 | 1180 | 134.6 | 177.2 | 15.67; 15.78 | 8.58 | 9.55 |
| 2 | main (0c45583) | 117.3; 117.2 to 117.4 | 1179 | 136.7 | 174.7 | 15.92; 16.13 | 6.95 | 7.38 |
| 2 | this branch, no adapters (474dc8e) | 117.2; 117.2 to 117.5 | 1179 | 136.7 | 176.4 | 16.01; 16.04 | 6.95 | 7.38 |
| 2 | this branch, eight of rank 16 loaded, none asked for (474dc8e) | 117.1; 117.1 to 117.3 | 1179 | 136.6 | 176.8 | 15.92; 16.00 | 8.24 | 8.84 |
| 3 | main (0c45583) | 117.1; 116.7 to 117.3 | 1179 | 136.9 | 174.9 | 15.96; 16.06 | 6.95 | 7.76 |
| 3 | this branch, no adapters (474dc8e) | 112.4; 110.6 to 113.7 | 1182 | 137.3 | 177.1 | 15.83; 15.88 | 6.95 | 7.38 |
| 3 | this branch, eight of rank 16 loaded, none asked for (474dc8e) | 117.3; 115.5 to 117.6 | 1179 | 128.7 | 167.8 | 16.32; 17.47 | 8.24 | 9.03 |
| 4 | main (0c45583) | 113.5; 112.4 to 114.3 | 1153 | 130.1 | 167.6 | 16.40; 16.45 | 6.95 | 7.38 |
| 4 | this branch, no adapters (474dc8e) | 113.5; 113.3 to 115.6 | 1158 | 130.5 | 168.1 | 16.39; 16.63 | 6.95 | 7.38 |
| 4 | this branch, eight of rank 16 loaded, none asked for (474dc8e) | 111.2; 110.5 to 113.2 | 1152 | 129.8 | 167.7 | 16.25; 16.49 | 8.24 | 8.84 |
| 5 | main (0c45583) | 117.8; 117.4 to 117.9 | 1181 | 137.1 | 176.9 | 15.99; 16.04 | 6.95 | 7.38 |
| 5 | this branch, no adapters (474dc8e) | 117.4; 117.2 to 117.6 | 1180 | 136.7 | 176.7 | 15.96; 16.00 | 6.95 | 7.38 |
| 5 | this branch, eight of rank 16 loaded, none asked for (474dc8e) | 117.4; 117.4 to 117.5 | 1179 | 136.8 | 176.6 | 15.98; 16.03 | 8.24 | 8.84 |

- **No difference against main on a quiet machine** (rounds 1, 2 and 5). At 8 clients the three
  servers get 177.2 to 177.8 tok/s in round 1, 174.7 to 176.8 in round 2 (main the lowest) and
  176.6 to 176.9 in round 5, with 15.65 to 15.68, 15.92 to 16.01 and 15.96 to 15.99 ms per
  output token at the median. One stream: 116.4 tok/s on the branch without adapters against
  117.4 on main in round 1, 117.2 against 117.3 in round 2 and 117.4 against 117.8 in round 5,
  with adapters loaded and unused 117.5, 117.1 and 117.4; prompts are read at 1176 to 1181
  tok/s. A step without adapters does not go through the code of this change.
- **Rounds 3 and 4 are disturbed.** In round 3 main ran first and the load rose after it: the
  branch without adapters decoded one stream at 112.4 tok/s and gave 177.1 tok/s at 8 clients,
  and with the adapters unused 117.3 and 167.8, each low in a different workload. In round 4
  all three ran beside the load and are level: 113.5, 113.5 and 111.2 tok/s for one stream
  (runs of 112.4 to 114.3, 113.3 to 115.6 and 110.5 to 113.2), 167.6 to 168.1 tok/s at 8
  clients. Neither round shows a difference that the quiet rounds do not; both are in the files.
- Memory: the budget held (6.72 GiB without adapters, 8.01 with the eight unused) is the same
  in every round, and MLX's peak is main's in each (7.29 GiB at f4cce45, 6.95 at 0c45583; 1.29
  more with the eight adapters). The footprint read 7.38 GiB on main and on the branch from
  round 2 on, but for main's 7.76 in round 3.
- In workload 3 one stream ended at 221 tokens of 256: on the branch and not on main in round
  1, on all three servers in rounds 2 and 5, and on some in rounds 3 and 4. At d3dc608 main and
  the branch both had it in rounds 1 and 2 and neither in round 3: the model's own end of text
  on one of the prompts, which the order of the steps can move.

**The gate at the merged head.** The three gates of the next part (greedy answers of 32 tokens to
three prompts; mlx-lm with the adapter, serve asked for it by name, and serve without it) at
474dc8e, after round 3 ([`vectors/gate-*.json`](bench/adapters/vectors/)):

| Adapter | serve with it, against mlx-lm with it | the model without it, against mlx-lm with it |
|---|---|---|
| the public adapter (rank 16, the last block's seven layers) | **3 of 3** | 0 of 3; at tokens 16, 3 and 16 |
| random LoRA, rank 16, all 248 layers | **2 of 3**; prompt 2 at token 2, where mlx-lm's scores of its token (" horizon") and serve's (" tide") are equal | 1 of 3; at tokens 2 and 16 |
| random DoRA, rank 8 (written again for this run: mlx-lm's answers are not those of the earlier run) | **2 of 3**; prompt 2 at token 27, where mlx-lm's scores of its token (" call") and serve's (" sigh") are equal | 1 of 3; at tokens 20 and 2 |

By milestone 4's rule, which takes one step of bfloat16 as a tie, all three pass, as at
d3dc608. Bit for bit, the random LoRA adapter's second answer is new: at d3dc608 serve gave
mlx-lm's token there, and mlx-lm's answers with this adapter are the same in both runs.
The two tokens have the same score in mlx-lm's own output, and the model without the adapter
also answers " tide"; one adapter's products are computed here through a transposed view of `A`
and a compiled tail, which rounds otherwise than d3dc608's.

**The limit of rows as vectors, and what was tried for prompts.** One round of workload 7 at rank
16 (2026-12-10, 14:01 to 14:15, load averages 2.0 to 14.7), on four servers: a5879a2's code with
the limit at 32 rows; the same with the sequences of the gated delta layers (Qwen3.5 hands those
layers a step's spans of one length as `[sequences, length, inputs]`) multiplied in one pair of
gathered products for all their adapters, an index per sequence, in place of a pair per adapter;
that with the limit at 64; and 4ae400b ([`vectors/variant-*.json`](bench/adapters/vectors/)).
Eight prompts read at once have about 40 rows each in a step.

| Server | time per output token, 1 / 2 / 8 adapters, ms | time to first token, 1 / 2 / 8 adapters, s |
|---|---:|---:|
| limit 32, a pair of products per adapter for sequences | 22.22 / 19.72 / 20.38 | 8.46 / 9.33 / 10.61 |
| limit 32, sequences gathered | 22.23 / 19.76 / 20.38 | 8.49 / 10.06 / 11.17 |
| limit 64, sequences gathered | 22.26 / 19.74 / 20.37 | 8.45 / 10.07 / 9.85 |
| 4ae400b | 24.79 / 114.07 / 109.82 | 8.70 / 9.66 / 9.73 |

- Decoding does not depend on either choice: a decoding step has at most 8 rows on an adapter.
- Gathering the sequences made prompts slower, by 0.6 to 0.7 s for the eight prompts, with two
  adapters as with eight: a5879a2 keeps a pair of products per adapter for them.
- With the limit at 32, the eight prompts on eight adapters were a pair of products per adapter
  in every layer that sees the flat tokens, 10.61 s to the first token against 9.73 at 4ae400b;
  at 64 they are vectors. With two adapters (about 160 rows each) the limit changes nothing in
  those steps. a5879a2 has the limit at 64 and the pair per adapter for sequences.

**Where the time goes, and the ways tried: the chain.** [`chain_timing.py`](bench/adapters/chain_timing.py)
with MLX's Python package (0.32.5), on random arrays in the shapes of this model's layers: the
low-rank part of 248 layers one after another, each layer's input the output of the one before,
as a step runs them, less the same chain without it; microseconds a layer, the median of 9
(`--part decode`, `mixed`, `none`, `rows` and `check`, two holds on 2026-12-10:
[`chain_decode.txt`](bench/adapters/chain_decode.txt),
[`chain_mixed.txt`](bench/adapters/chain_mixed.txt),
[`chain_none.txt`](bench/adapters/chain_none.txt),
[`chain_rows.txt`](bench/adapters/chain_rows.txt),
[`chain_check.txt`](bench/adapters/chain_check.txt)). A decoding step's 8 rows, row `i` on
adapter `i % adapters`; ranges over ranks 8, 16 and 64:

| Way | adapters in the rows | 4096 inputs | 12288 inputs |
|---|---:|---:|---:|
| 4ae400b: the sorted gather, a stack per rank | 2, 8 | 304.0 to 330.7 | 889.8 to 998.9 |
| 4ae400b: two plain `matmul`s by the adapter's matrices | 1 | 34.5 to 42.9 | 52.9 to 75.4 |
| the same two `matmul`s, the scale, cast and sum compiled into one kernel (as here for the one adapter of all the rows, whose `A` is read through a transposed view) | 1 | 27.6 to 34.1 | 46.0 to 64.4 |
| vectors: the gathered matrix-vector products, `A` laid `[rank, inputs]`, `B` as it is, one compiled tail (here) | 1 | 23.5 to 29.7 | 55.8 to 72.4 |
| the same | 2 | 22.5 to 29.8 | 60.0 to 78.4 |
| the same | 8 | 28.4 to 41.7 | 69.4 to 108.5 |
| the same with `B` laid `[outputs, rank]` | 2, 8 | 28.2 to 43.3 | 77.9 to 106.9 |

Ranks mixed in a step, the 8 rows on three of rank 8, three of 16 and two of 64:

| Way | 4096 inputs | 12288 inputs |
|---|---:|---:|
| 4ae400b: a stack per rank, the sorted gather, rows taken out and put back | 965.2 | 2779.3 |
| a stack per rank, vectors, rows taken out and put back | 55.9 | 111.4 |
| one stack padded to rank 64, vectors, one compiled tail | 40.2 | 109.2 |
| one buffer of every rank, windows of 64 rows, the rows past each rank set to zero between the products, one compiled tail (here) | 34.4 | 88.0 |

Rows without an adapter, 4 of the 8, the others on two adapters (rank 16; rank 64):

| Way | 4096 inputs | 12288 inputs |
|---|---:|---:|
| 4ae400b: the sorted gather, rows taken out and put back | 316.5; 319.9 | 985.3; 925.4 |
| vectors, the adapted rows taken out and put back | 36.6; 43.4 | 78.8; 91.3 |
| vectors over every row (another row's matrices for those without), then a compiled `where` (here) | 23.4; 32.0 | 67.6; 79.9 |

By rows per adapter (rank 16), vectors against a pair of plain products per adapter, rows taken
out and joined: with two adapters, vectors cost less up to 32 rows each at 4096 inputs (49.8
against 63.4 µs at 32) and about the same at 64 (71.1 against 73.5), and more from 16 rows each
at 12288 (107.9 against 91.7); with eight adapters, less up to 64 rows each at 4096 (200.9
against 236.7) and about the same at 12288 (545.9 against 527.3). The sorted gather costs more
than either in every case measured, up to 2048 rows. A step of seven decoding rows and a
prompt's piece of 256, 1024 or 2048 rows on an eighth adapter: vectors for the seven and plain
products for the piece, 103.1, 244.2 and 415.8 µs at 4096 inputs (250.9, 589.6 and 1165.6 at
12288), against 344.1, 444.1 and 567.2 for the sorted gather over all the rows (1021.4, 1262.7
and 1691.9), and 112.0, 394.5 and 745.1 for vectors over all of them.

The same by rows per adapter at rank 64 ([`chain_rows_64.txt`](bench/adapters/chain_rows_64.txt),
`--part rows --rank 64`, a third hold): with eight adapters, vectors cost less than a pair of
plain products per adapter at 16 rows each (124.0 against 234.0 µs a layer of 4096 inputs,
332.7 against 485.3 at 12288), about the same at 32 rows each at 4096 inputs (236.6 against
253.5) and more at 12288 (660.2 against 543.2), and more at 64 rows each (451.0 against 293.6;
1273.7 against 670.8), where the sorted gather costs less than vectors too (335.8; 937.1). With
two adapters, vectors and the plain products are level at 32 rows each at 4096 inputs (75.7
against 79.5) and the plain products ahead from 64 (130.2 against 92.4). A decoding step's 8
rows: 35.3 and 47.3 µs on two and eight adapters against 41.4 for one adapter's plain products.
At rank 64 the rows worth reading as vectors end near 32 an adapter, half the limit chosen at
rank 16.

- The sorted gather takes the same time with one adapter, two or eight, at every rank: 7 to 19
  times the plain products by one adapter. MLX's code says why: a gathered product with one row
  per index and sorted indices goes to `gather_mm_rhs` (`mlx/backend/metal/matmul.cpp` at the
  vendored commit, cfc675e9e59c), whose grid is one threadgroup of 64 threads for each tile of
  16 rows by 64 outputs, each walking the whole of the inputs 16 at a time. A shrink has as many
  outputs as the rank, so its tiles are one wide, and a step's 8 rows are at most 8
  threadgroups, each a loop of 256 steps over 4096 inputs or of 768 over 12288.
- Unsorted, with one row per index, MLX's `gather_mm` goes to its gathered matrix-vector kernels
  instead (`gemv_gather` with `A` on the left, laid `[rank, inputs]`; `gemv_t_gather` for `B`):
  the rows of two or eight adapters cost about what one adapter's plain products cost.
- Accuracy, against a product per row in float32: the vectors 1.2e-7 to 1.9e-7 of the largest
  value, the windows 2.7e-7, the stack padded 2.3e-7, the sorted gather 1.3e-6 to 2.3e-6.
- The first microbenchmark ([`chain_timing.txt`](bench/adapters/chain_timing.txt) and
  [`gather_timing.py`](bench/adapters/gather_timing.py), below) is kept as it was.

**What this says.** A step whose rows use two adapters or more now costs what a step of one adapter
costs, or less, the same in three rounds: 0.86 to 0.93 times its time per output token at ranks
8 and 16 and for two of rank 64, 1.08 to 1.10 for eight of rank 64 and 1.10 to 1.13 for eight
adapters of three ranks, where 4ae400b took 4.2 to 12.4 times. Against the base model that is
1.22 to 1.63 times, and one adapter 1.40 to 1.45 (1.56 to 1.61 at 4ae400b, 1.58 in mlx-lm).
With prompts read beside them, eight adapters decode at one adapter's cost. Prompts cost what
they did or less at ranks 8 and 16 and with ranks mixed, and 5% more (8% in round 1) on eight
adapters of rank 64 read at once. Without adapters, and with adapters loaded and unused, the
server is main's.

### Before them: 4ae400b, measured at d3dc608

Apple M3 Ultra 256 GB, macOS 26.4.1, in holds of the machine's GPU on 2026-12-10
([`holds.txt`](bench/adapters/holds.txt)); d3dc608 (this branch with main at f4cce45 merged
into it) built with the `size` profile and `MACOSX_DEPLOYMENT_TARGET=26.2`, and main at
f4cce45, without any of this, built the same way and run beside it in the same rounds; mlx-lm
0.32.2 with mlx 0.32.5; the model files and the harness of [Setup](#setup). The machine's load
averages read 1.6 to 14.1 (1 minute) at the starts of the runs: 5.9 to 14.1 in the hold of the
tests, the gates and the chain below, 4.8 to 10.3 in the first round, 1.6 to 4.1 in the others.
Tests: the workspace's 559 tests pass on this machine at d3dc608 (2 ignored, the Neural
Engine's), those of `lora` (6), `lora_batcher` (4), qwen35's `adapters` (2) and serve's (11)
among them.

**Correctness gate: mlx-lm's answers with the same adapter.** Greedy answers of 32 tokens to
the three prompts, each server started for it: mlx-lm with `--adapter-path`, serve with the
adapter as a model and asked for it by name, and serve without it, to show that the adapter
changes the answers. Where an answer leaves mlx-lm's is the number of the first token that
differs, from 1. Run at d3dc608, with the answers of the run at 1aab088 before the merge of
main, to the token.

| Adapter | serve with it, against mlx-lm with it | the model without it, against mlx-lm with it |
|---|---|---|
| public: [`jjjhenriksen/Qwen3.5-9B-MLX-research-qa-lora-experimental`](https://huggingface.co/jjjhenriksen/Qwen3.5-9B-MLX-research-qa-lora-experimental) at e674eed (`adapters.safetensors` SHA-256 7740a926…), trained with mlx-lm 0.31.3 on this checkpoint by its `provenance.json`: LoRA of rank 16, scale 16, on the seven linear layers of the last block, 4.9 MiB | **3 of 3** | 0 of 3; at tokens 16, 3 and 16 |
| random LoRA, rank 16, all 248 layers | **3 of 3** | 1 of 3; at tokens 2 and 16 |
| random DoRA, rank 8, `q_proj`, `v_proj`, the gated delta layers' `out_proj` and `down_proj` of the last 8 blocks | **2 of 3**; prompt 1 at token 19, where mlx-lm's scores of its token (" a") and serve's (" how") are equal | 0 of 3; at tokens 19, 2 and 2 |

By milestone 4's rule, which takes one step of bfloat16 as a tie, all three pass. That is the
public file loading as mlx-lm loads it (the layers' names, rank and scale of its
configuration) and computing what mlx-lm computes.

**Adapters loaded and not used, or none: main's speed.** Workloads 1 and 3 on main's server, on
this branch's without adapters, and on this branch's with the eight adapters of rank 16 loaded
and none asked for; five runs each, two rounds, the second in the reverse order. One value per
round.

| Server | 1. decode, tok/s (median) | 1. time per token, ms | 1. prefill of 4096 tokens, tok/s | 3. 4 clients, tok/s | 3. 8 clients, tok/s (median) | 3. 8 clients, time per output token, ms (median; p95) | 3. peak footprint at 8 clients, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| main (f4cce45) | 115.4, 117.1 | 8.67, 8.54 | 1179, 1178 | 137.9, 136.7 | 177.7, 177.6 | 15.68, 15.73; 15.69, 15.74 | 8.03, 8.06 |
| this branch, no adapters | 117.2, 117.1 | 8.54, 8.54 | 1179, 1179 | 137.9, 137.7 | 177.9, 177.6 | 15.66, 15.72; 15.68, 15.76 | 8.06, 8.12 |
| this branch, eight adapters of rank 16 loaded, none asked for | 117.3, 118.1 | 8.52, 8.47 | 1181, 1180 | 137.8, 138.0 | 177.7, 177.6 | 15.67, 15.72; 15.70, 15.74 | 9.50, 9.51 |

- **No difference against main.** At 8 clients the three get 177.6 to 177.9 tok/s in both
  rounds, and 15.66 to 15.73 ms per output token at the median, main within 0.02 ms of the
  branch in each round; prompts are read at 1178 to 1181 tok/s.
- One stream: in the first round main decoded at 115.4 tok/s (its five runs 115.0 to 115.8),
  first of the round, where the branch read 117.2 and 117.3; in the second, main and the branch
  without adapters 117.1, and the branch with the eight unused 118.1. A third round of workload
  1 alone, after the second ([`round-3-*.json`](bench/adapters/)): main 118.0, the branch without
  adapters 117.9, with eight of rank 8 loaded and unused 117.9, main again 117.8. No run of the
  branch is slower than main's slowest of the same round; a server moves between rounds (main
  from 115.4 to 118.0) by more than the servers differ within one.
- Memory, the same with none: the batcher's pool (0.71 GiB), the budget held (6.72 GiB) and
  MLX's peak (7.29 GiB) are main's in both rounds. The peak footprint reads 8.03 and 8.06 GiB
  on main and 8.06 and 8.12 on this branch without adapters.
- Loaded and unused, the eight adapters cost their memory and nothing else: MLX's peak is 8.58
  GiB and the budget held 8.01, 1.29 GiB over the server without, which is their arrays
  (counted with the weights); the footprint 9.50 and 9.51 GiB.
- In every run of workload 3 one stream ended at 221 tokens of its 256, on every server, as in
  the earlier sessions (the notes of the files). Not looked into.

**Adapters in use: what 1, 2 and 8 adapters cost at 8 clients.** Workload 7: workload 3's 8
clients (distinct 1024-token prompts, 256 tokens out), on the base model, all on one adapter, on
two adapters by turns, and each on an adapter of its own; three runs each, on the server with
the eight adapters of rank 16 loaded, and the base model on a server without adapters, in the
same two rounds as the table above. One value per round; the ratios are within a round, against
the base model on the same server.

| 8 clients on | tok/s (median) | against the base model on the same server | time per output token, ms (median) | against the base model | p95, ms | time to first token, s (median) | peak footprint, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| the base model, server without adapters | 178.0, 177.7 | 1.00, 1.00 | 15.66, 15.72 | 1.00, 1.00 | 15.68, 15.74 | 7.51, 7.51 | 7.73, 7.82 |
| the base model, server with the eight | 177.9, 178.0 | 1.00, 1.00 | 15.65, 15.67 | 1.00, 1.00 | 15.67, 15.72 | 7.51, 7.51 | 9.18, 9.18 |
| 1 adapter (all eight clients on it) | 136.5, 136.3 | 0.77, 0.77 | 24.70, 24.76 | 1.58, 1.58 | 24.72, 24.80 | 8.70, 8.71 | 9.26, 9.14 |
| 2 adapters (four clients each) | 52.8, 53.0 | 0.30, 0.30 | 114.05, 113.65 | 7.29, 7.25 | 114.18, 114.18 | 9.67, 9.65 | 9.32, 9.15 |
| 8 adapters (one each) | 54.8, 54.8 | 0.31, 0.31 | 108.50, 108.56 | 6.93, 6.93 | 108.67, 108.97 | 9.70, 9.71 | 9.32, 9.29 |

The cost per number of adapters in a step, plainly (8 clients, both rounds, against the server
without adapters of the same round; the last row against the base model on its own server, in
the run of ranks mixed below):

| Adapters in use in a step | tokens per second | time per output token | time to first token of the eight prompts |
|---|---:|---:|---:|
| none (loaded or not) | 1.00 times (177.7 to 178.0 tok/s) | 1.00 times (15.65 to 15.72 ms) | 1.00 times (7.51 s) |
| 1 | **0.77 times** | **1.58 times** (+9.0 ms) | 1.16 times |
| 2, of one rank | **0.30 times** | **7.23 to 7.28 times** (+98 ms) | 1.28 to 1.29 times |
| 8, of one rank | **0.31 times** | **6.91 to 6.93 times** (+93 ms) | 1.29 times |
| 8, of three ranks (8, 16, 64) | **0.11 times** | **19.6 times** (+292 ms) | 2.86 times |

- The base model on a server with adapters loaded runs at the speed of a server without them
  (177.9 and 178.0 tok/s against 178.0 and 177.7).
- **One adapter for all the rows of a step: 1.58 times the time per output token** (24.70 and
  24.76 ms against 15.66 and 15.72). Every adapted layer adds two products of its own (`x A`,
  then `z B`), a scale and a sum to the layer's product: 248 layers, 9 ms a step, about 36 µs a
  layer, what the two products take one layer after another alone (below). mlx-lm pays the same
  for one adapter (below).
- **Two adapters or more of one rank in a step: about 7 times**, with two as with eight (114.1
  and 113.7 ms with two, 108.5 and 108.6 with eight). 8 clients on two adapters or on eight get
  53 to 55 tok/s together, less than one client alone gets (117 tok/s, the table above).
- Prompts cost less: the time to first token of the eight prompts read together rises from 7.51
  s to 8.70 with one adapter and 9.65 to 9.71 with two and eight.
- Every stream gave its 256 tokens in every run of workload 7.

**Ranks, and ranks mixed.** The same workload with eight adapters of rank 8 and of rank 64, two
rounds, and once with eight of three ranks loaded together (three of rank 8, three of 16, two
of 64, in that order, so that two adapters are two of rank 8 and eight are all three ranks).
Values per round, "tok/s; time per output token, ms", and the time to first token of the eight
prompts.

| Eight adapters loaded | 8 clients on the base model, tok/s | 1 adapter: tok/s; time per output token, ms | 2 adapters | 8 adapters | time to first token on 0 / 1 / 2 / 8 adapters, s |
|---|---:|---:|---:|---:|---:|
| rank 8 | 177.6, 177.6 | 135.0; 25.4 / 134.9; 25.4 | 54.1; 110.6 / 54.1; 110.7 | 55.8; 105.8 / 55.6; 106.5 | 7.52 / 8.70 / 9.64 / 9.71; 7.52 / 8.72 / 9.64 / 9.70 |
| rank 16 | 177.9, 178.0 | 136.5; 24.7 / 136.3; 24.8 | 52.8; 114.1 / 53.0; 113.7 | 54.8; 108.5 / 54.8; 108.6 | 7.51 / 8.70 / 9.67 / 9.70; 7.51 / 8.71 / 9.65 / 9.71 |
| rank 64 | 177.5, 177.7 | 134.9; 24.9 / 134.4; 25.1 | 54.6; 109.0 / 54.5; 109.3 | 55.0; 107.7 / 54.8; 108.1 | 7.52 / 8.83 / 9.69 / 9.81; 7.52 / 8.84 / 9.70 / 9.83 |
| three of rank 8, three of 16, two of 64 | 177.9 | 135.3; 25.2 | 54.4; 110.3 | 19.8; 307.4 | 7.50 / 8.70 / 9.54 / 21.42 |

- The rank changes little: with one adapter 25.4, 24.7 to 24.8 and 24.9 to 25.1 ms per output
  token at ranks 8, 16 and 64; with two or eight of one rank, 105.8 to 114.1 ms at every rank.
  At 8 rows the products are short whatever the rank; what the shrink costs is its walk over
  the inputs (below).
- Prompts cost a little more at rank 64: 8.83 to 9.83 s to the first token on one, two and
  eight adapters, against 8.70 to 9.71 at the lower ranks.
- **Ranks mixed in a step add up.** With the three ranks loaded, the base model and one adapter
  cost what they cost on one rank (15.70 and 25.24 ms), and two adapters of rank 8 110.3 ms;
  eight adapters of the three ranks, one each, 307.4 ms per output token, 19.6 times the base
  model, 19.8 tok/s together, and 21.4 s to the first token, 2.86 times. Each rank in a step is
  a stack and a gathered product of its own (9d), each about as slow as one rank's.

**Memory: the arrays, and an eighth more in the footprint.** What the server holds before the
workload, from its `/v1/stats` and the process's footprint, against the server without adapters
of the same round, per adapter; and the peak footprint during the workload. Values per round.

| Rank | arrays of one adapter, MiB | MLX's memory, per adapter, MiB | footprint before the workload, per adapter, MiB | peak footprint at 8 clients with the eight, over the server without, GiB |
|---|---:|---:|---:|---:|
| 8 | 82.5 | 82.3, 82.5 | 93.3, 93.8 | 0.66 to 0.86, 0.66 to 0.83 |
| 16 | 165.1 | 165.1, 165.1 | 187.2, 187.1 | 1.46 to 1.60, 1.32 to 1.47 |
| 64 | 660.4 | 660.6, 660.4 | 744.0, 744.3 | 5.74 to 5.95, 5.67 to 5.87 |

- MLX holds each adapter's arrays and nothing more: 82.3 to 82.5, 165.1 and 660.4 to 660.6 MiB
  per adapter of rank 8, 16 and 64, against arrays of 82.5, 165.1 and 660.4, which is `rank ×
  (inputs + outputs) × 4` bytes summed over the 248 layers, 10.3 MiB a unit of rank for this
  model in float32. Cast to bfloat16 they would take half; the design leaves that out (9d).
- The process's footprint grows by 1.13 times that, at every rank. What the other eighth is, is
  not found.
- Before 1aab088, eight adapters of rank 16 left the footprint at 10.57 GiB before the first
  request, 5.14 GiB over the server without them, for 1.29 GiB of arrays: inserting an adapter
  rebuilds the stacks of its rank, and the stacks before it stayed in MLX's cache. The peak at 8
  clients was about what it is now, 9.18 GiB against 9.14 to 9.32
  ([`before-1aab088-r16.json`](bench/adapters/before-1aab088-r16.json), 2026-12-09). Emptying
  MLX's cache once the adapters are loaded is that commit.

**mlx-lm with one adapter.** mlx-lm's server takes one adapter for all its requests
(`--adapter-path`), so what can be set beside serve's is one adapter against none: workload 3 on
mlx-lm without an adapter and with the first of the eight of rank 16, five runs each, once, in
the hold of the mixed ranks.

| Server | 4 clients, tok/s | 8 clients, tok/s | against the same server without the adapter | 8 clients, time per output token, ms (median) | against the same server without the adapter | peak footprint at 8 clients, GiB |
|---|---:|---:|---:|---:|---:|---:|
| mlx-lm, no adapter | 133.8 | 178.3 | 1.00 | 18.70 | 1.00 | 12.84 |
| mlx-lm, `--adapter-path` one of rank 16 | 95.9 | 138.3 | 0.78 | 29.52 | 1.58 | 15.42 |

- One adapter costs mlx-lm what it costs serve: 1.58 times the time per output token at 8
  clients (29.52 ms against 18.70) and 0.78 times the tokens per second (serve: 1.58 and 0.77
  times, 24.70 ms against 15.66). mlx-lm's `LoRALinear` adds the same two products a layer.
- mlx-lm's peak footprint grows by 2.58 GiB with the adapter, for 165 MiB of arrays. Not looked
  into.
- Several adapters in one batch, which is what this change is for, mlx-lm does not do: a server
  per adapter, or one adapter at a time.

**Where the time of two or more adapters goes.** Two microbenchmarks with MLX's Python package
(0.32.5) on random arrays in the shapes of this model's layers, outside the server: 8 rows, as
a decoding step of 8 sequences has them, each on adapter `row % adapters` of a stack of eight.
[`chain_timing.py`](bench/adapters/chain_timing.py) evaluates the low-rank part of 248 layers one
after another, each layer's input the output of the one before, as a step runs them, less the
same chain without it; microseconds a layer, the median of 9, ranges over ranks 8, 16 and 64
([`chain_timing.txt`](bench/adapters/chain_timing.txt), 2026-12-10).

| Way of picking each row's matrices | adapters in the rows | 4096 inputs | 12288 inputs |
|---|---:|---:|---:|
| plain `matmul` by the adapter's matrices (serve's way for one adapter) | 1 | 34.2 to 41.3 | 49.7 to 73.8 |
| `gather_mm` with sorted indices (serve's way for several) | 1 | 294.5 to 307.3 | 868.2 to 927.4 |
| `gather_mm` with sorted indices | 2 | 288.0 to 301.8 | 841.4 to 899.5 |
| `gather_mm` with sorted indices | 8 | 275.8 to 285.4 | 805.8 to 834.6 |
| the shrink with the adapters' `A` on the left, `[rank, inputs]`, each row times its matrix as a vector; the expand sorted | 1 | 27.1 to 29.7 | 54.4 to 57.6 |
| the same | 2 | 27.2 to 29.6 | 54.8 to 59.6 |
| the same | 8 | 28.6 to 34.8 | 59.7 to 82.8 |

- The chain gives the server's numbers back. At rank 16, 216 layers of 4096 inputs and 32 of
  12288: one adapter by plain products, 216 × 34.2 + 32 × 49.7 µs = 9.0 ms a step, where the
  server's step grows by 9.0 ms; two adapters by the sorted gather, 94.0 ms, where it grows by
  98; eight, 88.4 ms, where it grows by 93. Ranks mixed are a gather per rank in a step: three,
  260 to 274 ms by the chain, where it grows by 292.
- The sorted gather takes the same time with one adapter, two or eight, and at every rank: 7
  to 19 times the plain product by one adapter. With the adapters' `A` on the left the
  low-rank part of two or eight adapters takes 7.7 to 8.6 ms a step at rank 16 (216 × 27.2 to
  30.9 + 32 × 55.7 to 61.5 µs), about one adapter's plain cost.
- MLX's code says why. A gathered product with one row per index and sorted indices goes to
  `gather_mm_rhs` (`mlx/backend/metal/matmul.cpp` at the vendored commit, cfc675e9e59c), whose
  grid is one threadgroup of 64 threads for each tile of 16 rows by 64 outputs, each walking the
  whole of the inputs 16 at a time. A shrink has as many outputs as the rank, so its tiles are
  one wide, and the 8 rows of a step are at most 8 threadgroups, each a loop of 256 steps over
  4096 inputs or of 768 over 12288: the product takes that loop's time however many adapters
  the rows use.
- [`gather_timing.py`](bench/adapters/gather_timing.py) times one product of each way side by
  side with 247 others, for 8 rows and for 8192 (the pieces of 8 prompts), in an earlier hold
  (2026-12-09, [`gather_timing.txt`](bench/adapters/gather_timing.txt)). With 8192 rows the
  sorted gather is the fastest of the ways tried (436.6 µs for a shrink of 4096 inputs at rank
  16, against 757.9 with the matrices on the left), which is why prompts cost 1.2 to 1.3 times
  where decoding costs 7.

**What this says.** Loading adapters costs their memory and nothing else, and requests without
an adapter run at main's speed. Steps whose rows use one adapter cost 1.58 times the time per
output token, what MLX's two extra products a layer cost, and what one adapter costs mlx-lm.
Steps whose rows use two adapters or more of one rank cost 7 times, with two as with eight, and
each further rank in a step adds as much again (19.6 times with three): that is not the
design's aim (a step of several adapters should cost about what a step of one does), and today
a server running requests of several adapters together is slower than one running them one
after the other. The cause is the route MLX's sorted gather takes for a few rows; the measured
alternative for a decoding step is MLX's gathered matrix-vector product over each adapter's `A`
laid `[rank, inputs]`, with the sorted gather kept for prompts, which the chain puts at about
one adapter's cost. It was not in d3dc608; it is the change [above](#with-the-gathered-products-a5879a2-474dc8e).

### Files and commands

Files: [`adapters/`](bench/adapters/). [`vectors/`](bench/adapters/vectors/), the runs of the
gathered products: `round-<round>-<server>.json`, where the server is `after-*` for this branch
(a5879a2 in round 1, 474dc8e from round 2; each file's `version` says which), `before-*` for
4ae400b and `main*` for main (f4cce45 in round 1, 0c45583 from round 2); rounds 4 and 5 are
workloads 1 and 3 again; `gate-*.json`, the gate at 474dc8e; `r8`, `r16`, `r64` and `mixed` (workload 7),
`w8` (workload 8), `none` and `unused` (workloads 1 and 3); `variant-*.json`, the limit and
the sequences (each file's `version` says which code it ran), and `variant-1a-*.json`, a first
hold with the limit at 32 rows. Those of d3dc608: `round-<round>-<server>.json`: `main`, `none` and
`unused` (workloads 1 and 3; in round 3 workload 1 alone, with `main-again` and `unused8`, eight
of rank 8), `base`, `r8`, `r16` and `r64` (workload 7); `mixed.json` (workload 7, three ranks);
`mlx-lm-none.json` and `mlx-lm-r16.json` (workload 3); each with its command (`{main}` is a
checkout of main at f4cce45 built as `{root}` is); `before-1aab088-base.json` and
`before-1aab088-r16.json` (5a7240b, 2026-12-09, five runs, before MLX's cache was emptied after
loading); `gate-public.json`, `gate-lora.json`, `gate-dora.json`; `chain_timing.py`,
`gather_timing.py` and their outputs; `holds.txt`.

```sh
python tools/make_adapters.py --model <dir> --out <adapters> --rank 16 --count 8
python tools/bench/bench.py run --server serve-r16 --model <dir> --out res --workloads 7 --runs 3 \
   --command 'target/size/mlx-rt-serve --model {model} --port {port} --lora-modules r16-0=<adapters>/r16-0 r16-1=<adapters>/r16-1 ...'
python tools/bench/bench.py run --server serve-w8 --model <dir> --out res --workloads 8 --runs 3 \
   --command 'target/size/mlx-rt-serve --model {model} --port {port} --lora-modules r16-0=<adapters>/r16-0 r16-1=<adapters>/r16-1 ...'
python tools/bench/bench.py run --server mlx-lm-r16 --model <dir> --out res --workloads 3 --runs 5 \
   --command '{python} -m mlx_lm server --model {model} --port {port} --decode-concurrency 32 --prompt-concurrency 8 --adapter-path <adapters>/r16-0'
python tools/bench/bench.py gate --model <dir> --out res-gate --server mlx-lm --server serve \
   --command 'mlx-lm={python} -m mlx_lm server --model {model} --port {port} --adapter-path <adapter>' \
   --command 'serve=target/size/mlx-rt-serve --model {model} --port {port} --lora-modules gated=<adapter>' \
   --ask mlx-lm=default_model --ask serve=gated
python docs/bench/adapters/chain_timing.py > chain_timing.txt
python docs/bench/adapters/chain_timing.py --part decode > chain_decode.txt  # also mixed, none, rows, check
```

## Peak memory, fourth pass: what the steps held beside the eight sequences

At 8 clients on the Apple M6 32 GB, main peaked at 6.86 and 6.91 GiB in servers that ran
workload 3 alone ([Main, measured again at full power](#main-measured-again-at-full-power)), and
at 7.33 and 7.38 GiB in servers that ran workloads 1 and 2 first ([The other servers at their
latest releases](#the-other-servers-at-their-latest-releases)); the Swift server at 5.77 and
5.79 GiB. This pass follows the peak step by step, takes off what steps held beside the
sequences and the prefix cache for no use, and measures what the prefix cache costs at the peak.

**How it was measured.** The harness now records, beside the sampled peak (a sample every
50 ms), the kernel's own maximum footprint of each run at 8 clients
(`ri_interval_max_phys_footprint` of `proc_pid_rusage`, started again for each run with
`proc_reset_footprint_interval`), and the server's maximum since it started
(`ri_lifetime_max_phys_footprint`); the peaks below are the kernel's, one per run. Same harness
and settings as above otherwise: five runs at each client count, Qwen3.5-9B-4bit, the build of
`examples/serve` in the size profile. Main (a11ec8b) and the branch ran in turns in the same holds
of the machine, the order changed from round to round. Low Power Mode was off; the load and the
busiest processes were recorded at the start and the end of each hold and every 5 s in it, and a
run during which another process kept the machine busy is not counted (its rates; its peak is the
server's own).

**Where the peak was.** A log of every step from a build made for it (not kept), on main and on
the changes, workload 3 in a server of its own and workloads 1 to 4 in one server, with MLX's
active memory, peak and cache and the kernel's footprint before and after each step:

- At 8 clients the footprint's maximum fell, in every run, in a step that keeps snapshots of the
  state for seven or eight of the prompts at once (at their 16th block of 32 tokens, or at their
  end; the eight prompts are read together, about 30 tokens of each a step). Before such a step
  MLX held 5.89 GiB: the weights (4.69), the pools (0.71: the eight sequences' blocks and state
  slots) and ten snapshots (0.49). The step makes seven or eight snapshots of 50 MiB, and gave
  back two or three older ones after it, for the prefix cache's limit (0.78 GiB, a 32nd of the
  budget). Beyond what was active before or after it, such a step took 301 MiB, or 664 to 776,
  where a prompt step of the same size that keeps nothing takes 180 to 190. The 370 MiB between
  the two is every gated delta layer's memory at the place kept for the rows that kept it inside
  the step's piece (24 layers of 2 MiB a row): the batcher copied each row's state out of the
  batch's with gathers that nothing in the step reads, and MLX evaluates such operations last (its
  tape is built breadth first from the outputs), so all of it stayed to the end of the step. Which
  steps had it changes from run to run with where the steps, cut by time, cut the prompts; so
  main's peak at 8 clients moves between runs, 7.00 to 7.29 GiB by the kernel in ten runs of
  servers that ran workload 3 alone (the sampled peak's two values,
  [Open questions](#open-questions)).
- While decoding, MLX's cache held 0.45 GiB (its limit 0.77 GiB, set by the largest prompt
  step): the snapshots of generated tokens let go of at each block's end, after the step that
  made the ones that replace them, and kept as free buffers for steps of the same size.
- In a server that ran workloads 1 and 2 first, the same steps were larger: the prompt pieces at
  8 clients were 372 tokens against 240 (the steps are cut by time, from the rates measured, and
  the long prompts of workloads 1 and 2 read faster).
  The server's maximum since its start (7.56 GiB) was in workload 3's run at 4 clients, in a step
  that made the pools larger (0.82 to 0.98 GiB): the copies of all the arrays made in that step,
  beside the arrays copied.
- An idle batcher that makes its pools smaller copies what stays. That step ran no model, but was
  measured as a decoding step: after workloads 1 and 2 it set what decoding takes, and MLX's
  cache limit while decoding, to 0.57 GiB where a decoding step takes 54 MiB.

What changed (`BatcherOptions`, the batcher and the Qwen3.5 model; no option is added):

1. **MLX's cache by the kind of step** (K; `fit_mlx_cache`, `--mlx-cache steps`, serve's
   default): the batcher measures the steps by kind, those that only decode, those that read
   prompts, and those that read a prompt alone (`BatchStats::decode_step_bytes`,
   `prompt_step_bytes`, `lone_step_bytes`, also in `/v1/stats`), and sets MLX's cache limit
   before each step to the most a step of its kind or of a smaller kind has taken
   (`BatchStats::mlx_cache_limit`). Between the steps that read prompts, which give the cache
   back at their end, it keeps what decoding takes, not what the largest lone step took.
2. **Snapshots made in room** (B): a step that keeps snapshots of the state lets go first of
   what keeping them lets go of after it: the snapshot of generated tokens each one replaces,
   and what the prefix cache's and the snapshots' limits give back with the new ones counted. In
   a decoding step sent ahead, built on the tokens of the step before, the snapshots at block
   ends are taken once that step's tokens have been read, so that an answer that stops just
   before a block's end keeps the snapshot before it
   (`an_answer_that_stops_before_a_block_end_keeps_its_snapshot_before`).
3. **The states kept inside a piece copied where they are kept** (G; `examples/qwen35`): each
   row's state is copied as the part of the recurrence that reaches the place kept ends, and the
   next part reads the copies, so the copies are what that part reads; `CacheView::keep_state`
   keeps the arrays as given.
4. **Steps that run no model are not measured, and the pools are copied one array at a time**
   (C): a step that runs no model, where an idle batcher makes its pools smaller, no longer sets
   what decoding steps take; making the pools larger or smaller copies each array as it is made.
5. **What a step kept read once its work is let go of** (S): with no step in flight, the batcher
   waits for MLX to let go of the step's buffers and temporaries before it reads what the step
   kept. Metal reports a command buffer complete on a thread of its own, and until then what the
   work used counts as active: read before, a step seemed to keep what it had used and to take
   almost nothing beyond it (a lone step of 64 MiB was measured at 320 bytes, once on CI).

Answers do not change: the correctness gate gives main's answers, three of three, with 6a839bd
and with 548b895 (`gate.json`, `gate-548b895.json`).

**The prefix cache, and snapshots at prompts' ends only.** What is left above the eight
sequences at the peak is, for the most part, the snapshots the prefix cache keeps (0.74 GiB
within its 0.78). Its options with the changes (6a839bd), workloads 3 and 4 in a server of their
own, five runs each:

| Option | peak at 8 clients, GiB | 8 clients, tok/s | time per output token, p95, ms | turn 4, ms |
|---|---|---:|---:|---:|
| None (its rates not counted) | 6.62, 6.67, 6.67, 6.67, 6.67 | – | – | 123.0 |
| `--snapshot-every off` | 6.56, 6.56, 6.56, 6.56, 6.56 | 109.0 | 45.6 | 122.8 |
| `--prefix-cache 0.39` | 6.37, 6.37, 6.37, 6.37, 6.37 | 106.8 | 45.4 | 154.1 |
| `--prefix-cache 0.2` | 6.37, 6.37, 6.37, 6.37, 6.37 | 106.1 | 45.8 | 369.5 |

Several conversations open at once ([`conversations.py`](bench/memory/fourth/conversations.py):
workload 4's conversations, a system text of 2048 tokens and four turns of 64 tokens in and 32
out, taken in turns, turn 1 of every conversation, then turn 2 of every one, one request at a
time). The turns 2 to 4 that resumed a prefix, and how much of those prompts was found cached; in
turn 1 only the conversations after one system text can resume, 7 of 8 in every run:

| Conversations | main | K+B+G+C | `--snapshot-every off` | `--prefix-cache 0.39` | `--prefix-cache 0.2` |
|---|---|---|---|---|---|
| 2 of their own | 6 of 6, 87 to 96 % | 6 of 6, 87 to 96 % | 6 of 6, 94 to 96 % | 0 of 6 | 0 of 6 |
| 4 of their own | 0 of 12 | 0 of 12 | 3 of 12, 23 to 24 % | 0 of 12 | 0 of 12 |
| 8 of their own | 0 of 24 | 0 of 24 | 0 of 24 | 0 of 24 | 0 of 24 |
| 8 after one system text | 24 of 24, 84 to 92 % | 24 of 24, 84 to 92 % | 0 of 24 | 24 of 24, 84 to 92 % | 24 of 24, 84 to 92 % |

(Eight after one system text twice for each but `--prefix-cache 0.39`, with the same counts both
times. The time to the first token of turn 4, the median of the eight: 364 to 378 ms where the
system text resumed, 2292 ms where it did not. Another process was busy during most of the
conversations' runs, which changes their times and not what they found cached; their times are
in the files and not compared here.)

- A smaller prefix cache lowers the peak, 0.29 GiB at 0.39 GiB and no further at 0.2 (the eight
  snapshots a step makes while the prompts are read are there whatever the limit), and slows
  turn 4: 154.1 ms at 0.39 GiB and 369.5 at 0.2 against 123.0, as the snapshot after the third
  answer no longer stays. Not a default.
- Snapshots at the end of prompts only (`--snapshot-every off`): 0.06 GiB lower, turn 4 as fast,
  and eight conversations after one system text no longer resume it (every turn read whole,
  about 2 s, where it resumed the system text at every size of the prefix cache). Not a default.
- Two conversations of their own resume every turn at the default (87 to 96 % of each prompt
  found cached), and nothing at 0.39 or 0.2 GiB. Four or eight resume nothing at any of the
  three, on main as with the changes: a conversation of workload 4's length keeps a snapshot
  every 512 tokens of its prompts (50 MiB each, where the keys and values of those 512 tokens
  are 16 MiB), and by the time its next turn comes the others' have pushed its own out. With
  snapshots at prompts' ends only, two resume more of each prompt (94 to 96 %) and four resume
  three turns of twelve (a quarter of each prompt): the snapshots inside the prompts take the
  room. Which snapshots to keep for later requests, so that more conversations fit, is not tried.

**Rounds.** Main (a11ec8b) and the changes together, in turns in each hold: K+B+G (2192f52) in
round 1, K+B+G+C (6a839bd) in rounds 2 and 3, K+B+G+C+S (548b895) in rounds 4 to 6. Workloads 1 to
4 in one server for each build, then workload 3 in a server of its own for each, the order changing
from round to round. Five runs at each client count; the peaks are the kernel's maximum at 8
clients in each of the five runs. Three runs' rates are not counted: in round 2 another server on
the machine was busy during the first build's start and workload 1; in round 3, the system's
indexing (three processes at up to 1.5 cores) during main's workloads 1 to 4, and a build of the
next candidate during main's workload 3. Their peaks are the servers' own and are kept.

Workloads 1 to 4 in one server (workload 3 after workloads 1 and 2):

| Round, build (place in the hold) | peak at 8 clients, GiB | 8 clients, tok/s | time per output token, p95, ms | 4 clients, tok/s | turn 4, ms | workload 1 prefill, tok/s | workload 1 decode, tok/s | workload 2 TTFT, ms (median, p95) | MLX's cache at most, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| 1, main (1st) | 7.40, 7.40, 7.40, 7.40, 7.40 | 105.3 | 48.1 | 70.9 | 123.4 | 1083 | 30.50 | 493, 587 | 0.91 |
| 1, K+B+G (2nd) | 6.83, 6.83, 6.83, 6.83, 6.83 | 109.2 | 45.1 | 74.3 | 122.9 | 1127 | 31.23 | 505, 583 | 0.58 |
| 2, K+B+G+C (1st) (rates not counted) | 6.83, 6.83, 6.83, 6.83, 6.83 | – | – | – | – | – | – | – | 0.41 |
| 2, main (2nd) | 7.40, 7.40, 7.40, 7.40, 7.40 | 109.5 | 45.1 | 74.5 | 122.9 | 1122 | 31.30 | 508, 586 | 0.89 |
| 3, main (1st) (rates not counted) | 7.26, 7.17, 7.40, 7.16, 7.16 | – | – | – | – | – | – | – | 0.88 |
| 3, K+B+G+C (2nd) | 6.83, 6.83, 6.83, 6.82, 6.83 | 109.2 | 45.8 | 74.2 | 123.0 | 1122 | 31.25 | 514, 583 | 0.28 |
| 4, K+B+G+C+S (1st) | 6.68, 6.78, 6.78, 6.78, 6.78 | 106.6 | 47.2 | 72.0 | 123.1 | 1071 | 30.59 | 529, 599 | 0.41 |
| 4, main (2nd) | 7.40, 7.40, 7.40, 7.40, 7.40 | 109.0 | 45.5 | 74.2 | 122.9 | 1119 | 31.22 | 480, 581 | 0.89 |
| 5, main (1st) | 7.40, 7.40, 7.40, 7.40, 7.40 | 105.6 | 47.7 | 71.2 | 123.6 | 1049 | 30.14 | 529, 602 | 0.90 |
| 5, K+B+G+C+S (2nd) | 6.83, 6.82, 6.83, 6.83, 6.83 | 109.5 | 45.1 | 74.5 | 123.2 | 1127 | 31.27 | 514, 583 | 0.31 |
| 6, K+B+G+C+S (1st) | 6.83, 6.83, 6.83, 6.83, 6.83 | 105.0 | 48.1 | 70.6 | 123.5 | 1073 | 30.35 | 527, 594 | 0.38 |
| 6, main (2nd) | 7.40, 7.40, 7.40, 7.40, 7.40 | 109.5 | 45.1 | 74.6 | 122.9 | 1123 | 31.27 | 491, 584 | 0.89 |

Workload 3 in a server of its own:

| Round, build (place in the hold) | peak at 8 clients, GiB | 8 clients, tok/s | time per output token, p95, ms | 4 clients, tok/s | MLX's cache at most, GiB |
|---|---|---:|---:|---:|---:|
| 1, K+B+G (3rd) | 6.67, 6.67, 6.67, 6.67, 6.67 | 106.7 | 45.5 | 73.7 | 0.33 |
| 1, main (4th) | 7.29, 7.14, 7.09, 7.09, 7.09 | 105.1 | 46.2 | 72.9 | 0.77 |
| 2, main (3rd) | 7.19, 7.09, 7.12, 7.12, 7.09 | 107.3 | 45.1 | 74.1 | 0.83 |
| 2, K+B+G+C (4th) | 6.56, 6.66, 6.66, 6.66, 6.66 | 105.9 | 45.8 | 73.6 | 0.30 |
| 3, K+B+G+C (3rd) | 6.67, 6.68, 6.67, 6.63, 6.67 | 106.7 | 45.6 | 73.7 | 0.32 |
| 3, main (4th) (rates not counted) | 7.09, 7.09, 7.09, 7.10, 7.10 | – | – | – | 0.78 |
| 4, main (3rd) | 7.19, 7.10, 7.12, 7.10, 7.09 | 106.3 | 45.6 | 73.7 | 0.83 |
| 4, K+B+G+C+S (4th) | 6.57, 6.66, 6.66, 6.66, 6.66 | 105.2 | 46.2 | 72.9 | 0.31 |
| 5, K+B+G+C+S (3rd) | 6.66, 6.67, 6.66, 6.66, 6.66 | 107.0 | 45.3 | 73.9 | 0.28 |
| 5, main (4th) | 7.29, 7.14, 7.09, 7.09, 7.09 | 105.9 | 45.8 | 73.3 | 0.78 |
| 6, main (3rd) | 7.19, 7.09, 7.09, 7.09, 7.09 | 106.8 | 45.3 | 73.8 | 0.83 |
| 6, K+B+G+C+S (4th) | 6.57, 6.66, 6.66, 6.66, 6.66 | 105.9 | 45.8 | 73.3 | 0.28 |

The first server of a hold reads about 3 % slower at 8 clients than the second, whichever build
it is (main 105.3 and 105.6 tok/s first, 109.0 to 109.5 second; the changes 105.0 and 106.6
first, 109.2 to 109.5 second), and the third a little faster than the fourth; hence the order
changing from round to round, and the rates are compared place for place.

Each change alone (workload 3 in a server of its own, in one hold; main's rates in that hold are
not given, another process was busy during its run):

| Build | peak at 8 clients, GiB | 8 clients, tok/s | time per output token, p95, ms | MLX's cache at most, GiB | a decoding step at most, GiB |
|---|---|---:|---:|---:|---:|
| main | 7.10, 7.00, 7.00, 7.00, 7.12 | – | – | 0.77 | – |
| K | 7.09, 7.00, 7.12, 7.00, 7.00 | 104.1 | 46.0 | 0.26 | 0.21 |
| B | 6.84, 6.84, 6.97, 6.94, 6.94 | 104.8 | 45.8 | 0.64 | – |
| G | 7.10, 6.86, 6.86, 6.86, 6.86 | 105.6 | 45.9 | 0.56 | – |
| K+B+G | 6.68, 6.67, 6.67, 6.67, 6.67 | 105.6 | 45.9 | 0.25 | 0.05 |

(Main measures no step by kind. K's largest decoding step, 0.21 GiB, is the step of an idle
batcher making its pools smaller, which C no longer measures.)

**What is left, and what holding eight sequences takes.** At the peak at 8 clients with the
changes, in a server that ran workload 3 alone (from the step log, MiB): the weights 4803; the
pools 722 (320 blocks of keys and values of 1 MiB, and the state slots, 402); the snapshots 754,
of which 402 are the eight the step makes; what the step itself takes beyond what it keeps, 300;
and 256 outside MLX's arrays. All but the snapshots, 6081 MiB (5.94 GiB), is what holding eight
sequences and a step over them takes: 1.03 × the Swift server's 5.77 and 5.79, which reads one
request at a time. The snapshots are what the prefix cache keeps for later requests, within its
0.78 GiB, a hybrid model's state at 50 MiB a snapshot. After workloads 1 and 2 the steps that
read prompts at 8 clients are larger (372 tokens against 240, as the steps are cut by time from
the rates measured), and the kernel's peak is 0.30 GiB above MLX's where it is 0.25: 6.83 GiB.

**Defaults changed.** No option is added and none changes its value; what the defaults do
changes:

- `--mlx-cache steps` (serve's default) sizes MLX's cache by the kind of step (K): while decoding
  it keeps 0.05 to 0.06 GiB where it kept up to 0.77 (workload 3 alone) and 0.91 GiB (after
  workloads 1 and 2). Alone it does not move the peak at 8 clients (7.00 to 7.12 GiB against main's
  7.00 to 7.29), which is in a step that reads prompts, after which the cache is emptied.
- Snapshots are made in room (B), the states kept inside a piece are copied where they are kept
  (G, Qwen3.5), and a step that runs no model is not measured, the pools copied one array at a
  time (C). Alone, B and G lower the peak at 8 clients to 6.84 to 6.97 and 6.86 to 7.10 GiB;
  together with K, to 6.56 to 6.68 GiB.
- All five (548b895), on every workload, against main in the same holds and the same places
  (rounds 4 to 6, and rounds 1 to 3 for main's other places): the peak at 8 clients after
  workloads 1 and 2, 6.68 to 6.83 GiB against 7.40; in a server that ran workload 3 alone, 6.57
  to 6.67 GiB against 7.09 to 7.29; the server's peak over workloads 1 to 4, 7.15 to 7.21 GiB
  against 7.52 to 7.56. Workload 1: prefill 1071 and 1073 tok/s first against main's 1083 and
  1049, 1127 second against 1119 to 1123; decode 30.59 and 30.35 tok/s first against 30.50 and
  30.14, 31.27 second against 31.22 to 31.30. Workload 3: 105.0 and 106.6 tok/s at 8 clients
  first against 105.3 and 105.6, 109.5 second against 109.0 to 109.5; time per output token at
  the 95th percentile 47.2 and 48.1 ms first against 48.1 and 47.7, 45.1 second against 45.1 and
  45.5; in a server of its own, 105.2 and 105.9 tok/s fourth against 105.1 and 105.9, 107.0 third
  against 106.3 to 107.3. Workload 4: turn 4 123.1 to 123.5 ms against 122.9 to 123.6.
  Workload 2 (rounds 1 to 6 and three more servers each, the runs counted): the long prompts'
  first token 23.2 to 25.3 s against 23.0 to 25.7, the median of each server; the short
  requests' first token, the median of ten, 497 to 529 ms against 431 to 529, as fewer of them
  start in the step after they come (short requests beside long prompts, below).

**MLX's cache at a fixed limit.** Main with `--mlx-cache 0.2` and `--mlx-cache 0.39`, workloads
1 to 4 in one server each, in one hold (one run each; main with the default ran first in that
hold, and its rates are not counted, another process was busy during it):

| Main, workloads 1 to 4 | peak at 8 clients, GiB | the server's peak, GiB | 8 clients, tok/s | time per output token, p95, ms | turn 4, ms | workload 1 prefill, tok/s | workload 1 decode, tok/s | workload 2 TTFT, ms (median, p95) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Default (its rates not counted) | 7.34, 7.29, 7.29, 7.29, 7.29 | 7.81 | – | – | – | – | – | – |
| `--mlx-cache 0.2` | 7.26, 7.31, 7.31, 7.31, 7.31 | 7.35 | 108.8 | 45.4 | 123.1 | 1121 | 31.23 | 507, 596 |
| `--mlx-cache 0.39` | 7.38, 7.38, 7.38, 7.38, 7.38 | 7.38 | 108.9 | 45.4 | 122.9 | 1116 | 31.25 | 446, 566 |
| Default, round 1 (first in its hold) | 7.40, 7.40, 7.40, 7.40, 7.40 | 7.57 | 105.3 | 48.1 | 123.4 | 1083 | 30.50 | 493, 587 |
| Default, round 2 (second in its hold) | 7.40, 7.40, 7.40, 7.40, 7.40 | 7.56 | 109.5 | 45.1 | 122.9 | 1122 | 31.30 | 508, 586 |

Neither limit costs anything measured on workloads 1, 2 and 4, and neither lowers the peak at
8 clients by more than 0.1 GiB: that peak is in a step that reads prompts (MLX's peak 6.95 GiB
at either limit, as with the default), and the steps that read prompts empty the cache at their
end. What they lower is the server's peak over its life, which is in workload 1 or 2 (a prompt
read alone, with the cache kept from the step before): 7.35 and 7.38 GiB against 7.52 to 7.81.
Sizing the cache by the kind of step (K) does it without a number to choose: 7.15 to 7.29 GiB
with the changes, and the cache holds 0.05 to 0.06 GiB while decoding.

**The steps beside the eight sequences.** A decoding step at 8 clients takes 48 to 57 MiB above
what is held before and after it; a step that reads prompts beside them, 170 to 460 MiB, 720 to
960 KiB for each token it reads. Steps that read fewer tokens are smaller: with `--step-ms 150`
(the default 300) the prompt steps take at most 169 MiB and the peak at 8 clients is 6.50 GiB in
all five runs, 0.16 GiB lower; and 8 clients read 100.6 tok/s, against 105.9 and 105.2 for the
changes in the same place of rounds 2 and 4 (106.1 for main right after it): 4 to 5 % slower.
Not a default.

**Short requests beside long prompts.** In workload 2 three clients send prompts of 8192 tokens
and a fourth sends 64 tokens for 16 more, the next once one has ended and 2 s have passed since it
was sent. Its 16 tokens come one a step, about 280 ms a step while the long prompts are read, so
2 s have always passed: each short request is sent at the end of a step, when the last token of
the one before arrives. It starts in the next step if it is in before the batcher takes in new
requests, a first token in about 260 to 290 ms; otherwise it waits for that step, 500 to 560 ms.
Of 80 short requests (eight servers of each, the runs counted), 30 of main's came in under
400 ms and 22 of the changes'. Workload 2 alone in one hold, with 30 short requests each sent
1 to 3 s (at random, the same for every build) after the one before was sent, which still sends
them at the end of a step while the long prompts are read:

| Build, in the order run | short requests | first token, median, ms | mean, ms | under 200 ms | 200 to 400 | 400 to 640 | 640 or more |
|---|---:|---:|---:|---:|---:|---:|---:|
| Main (a11ec8b) | 30 | 411 | 405 | 6 | 9 | 14 | 1 |
| K alone | 30 | 503 | 420 | 6 | 4 | 20 | 0 |
| B alone | 30 | 505 | 425 | 8 | 1 | 19 | 2 |
| G alone | 30 | 492 | 415 | 7 | 6 | 15 | 2 |
| K+B+G (2192f52) | 30 | 506 | 433 | 8 | 2 | 16 | 4 |
| K+B+G+C (6a839bd), another server busy during it | 30 | 512 | 447 | 5 | 5 | 18 | 2 |
| All five (548b895) | 30 | 530 | 474 | 6 | 0 | 20 | 4 |
| Main again, another server busy during it | 30 | 504 | 400 | 7 | 6 | 16 | 1 |

K alone and B alone have fewer of them in 200 to 400 ms than main (4 and 1 against 9, and 6 in
main's second run), G alone about as many (6), all five none. In another hold, four pairs with
40 short requests each, sent 1 to 3 s apart at other random gaps: 5, 2, 3 and 2 with the
changes against 8, 5 and 9 for main (one run of main not counted, another server busy during
it). What the changes do
differently is between handing out a step's tokens and taking in new requests: main gives back
the snapshots over the prefix cache's limit after the step, where B gives them back before it,
and then empties MLX's cache, which holds more where its limit is the largest step's than where
it is the step kind's (K); so a request sent the moment a step's tokens arrive is more often in
before main's next step. That this is the cause is not measured.

Sent at any point of a step instead, each short request 0 to 0.6 s (at random) after the one
before ended, three pairs in one hold, 40 short requests each: the first token's median 405 ms
with the changes against 404 for main, the mean 358 against 356, the 95th percentile 605
against 565 (the two pairs counted; main's first run not counted, another server busy during
it, and the changes' first, 366 and 360 ms, left out with it). The long prompts' first token,
25.0 and 24.8 s against 24.9 and 24.8. So a short request that comes at any moment waits as
long; the one workload 2 sends at the end of a step more often waits a step longer.

**The second machine: a bound in bytes on the prefix cache.** On the Apple M3 Ultra 256 GB the
prefix cache's share of the budget, a 32nd, is 7.0 GiB. With all five changes (548b895), workloads
1 to 4 in one server each, at that default and bounded at 2 GiB (`--prefix-cache 2`), one after
the other in one hold (main not run there; two virtual machines of other work used about one core
in all during it):

| Prefix cache | peak at 8 clients, GiB | the server's peak, GiB | 8 clients, tok/s | time per output token, p95, ms | turn 4, ms | workload 1 prefill, tok/s | workload 1 decode, tok/s | workload 2 TTFT, ms (median, p95) | the pool, × the run's tokens | snapshots at most, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| A 32nd of the budget (7.0 GiB) | 9.46, 9.50, 9.65, 9.65, 9.65 | 9.76 | 176.8 | 15.9 | 136.0 | 1181 | 117.37 | 519, 598 | 2.5 | 3.14 |
| `--prefix-cache 2` | 7.87, 7.99, 7.99, 7.99, 7.99 | 8.64 | 176.5 | 16.0 | 137.5 | 1185 | 117.15 | 516, 836 | 1.4 | 1.82 |

Bounded at 2 GiB the peak at 8 clients is 1.66 GiB lower, 1.27 to 1.29 × the Swift server's 6.19
and 6.18 GiB there (on 2026-12-09) where the default's is 1.53 to 1.56 ×: after workload 2's
prompts of 8192 tokens the pool keeps 1.4 × the tokens of workload 3's run where it kept 2.5 ×,
and the snapshots 1.82 GiB at most where they took 3.14. The rates are the same within 0.2 %,
turn 4 is 1.5 ms longer, and workload 2's short requests have the same median (the 95th
percentile, 836 ms against 598, is one request of ten). With the cache sized by the step's kind
MLX's cache held at most 0.24 GiB there, where a lone step took up to 1.07 GiB.

Sixteen conversations of workload 4's length, each with its own system text, their turns taken
in rounds one request at a time, in a second hold: none resumes at either limit (0 of 48 turns
after the first), and the server's counters at the end are the same: the pool's 256 blocks, 255
of them kept for later requests, and 19 snapshots, 1.18 GiB in all, under both limits. What
bounds them there is the pool, which is not made larger for the blocks kept for later requests
(256 blocks hold three such conversations), not the prefix cache's share. Proposed, not made a
default here: the prefix cache's default share bounded at 2 GiB, a 32nd of the budget below
64 GiB as now (on the Apple M6 32 GB nothing changes); measured above with `--prefix-cache 2`
on workloads 1 to 4 and these conversations, against the default in the same holds, not
against main.


**Files.** [`bench/memory/fourth/`](bench/memory/fourth/): `r<n>-<build>-w1234.json` and
`r<n>-<build>-w3.json`, the rounds (`main` at a11ec8b, `KB2G` at 2192f52, `KB2GC` at 6a839bd,
`KB2GCS` at 548b895);
`sep1-<build>-w3.json`, each change alone (`K`, `B2` for B and `G` on a11ec8b, and `KB2G`);
`caps-*.json`, MLX's cache at fixed limits and steps of 150 ms; `lead2-*-w34.json` and
`lead2-conversations-*.json`, the prefix cache's options and the conversations open at once
(written by `conversations.py`); `w2-<build>-w12-<n>.json`, workloads 1 and 2 in turns;
`w2r-*.json`, `w2b-*.json` and `w2p-*.json`, workload 2 alone with its short requests sent at
other times (each file's notes say how: two lines of the harness changed for them, the number of
short requests and the wait before each); `m3-w1234.json`, `m3-P2-w1234.json`,
`m3-distinct16.json` and `m3-distinct16-P2.json`, the second machine; `gate.json` and
`gate-548b895.json`; and
`holds.txt`, when each run ran, with Low Power Mode and the load averages at each hold's start
and end, and the runs during which another server on the machine was busy. The step logs came
from builds made for them and are not kept.

## Speculative decoding: prompt lookup and a draft model

`examples/serve` with `--prompt-lookup on` proposes the next tokens of a decoding request and
has the model check them in one forward pass with the request's last token
([design.md](design.md), 9c). Off by default. With `--prompt-lookup on` up to 10 tokens are
proposed at a step: those that followed the request's last 3 tokens (or its last 2, until
e823ed2) where they last occurred in its own prompt and output.

The rounds below also measured a draft model as the proposer (`--draft-model <dir>`, up to 3
tokens, mlx-lm's default: the best next tokens of a second, smaller checkpoint). It is left out
of this change and is [#77](https://github.com/Keith-CY/mlx-rt/pull/77): under the adaptive rule it gained nothing measured, and
switched on it lengthened the other clients' time per token at the 95th percentile. Its numbers
are kept here as measured. The draft model was `mlx-community/Qwen3.5-0.8B-4bit` (public,
revision da28692: 24 layers of 1024 features, 4-bit weights, 0.63 GB, the model's tokenizer and
vocabulary). Its output layer is its embedding table, which `examples/qwen35` reads with that
change; alone, its answers to the gate's three prompts are mlx-lm's in two, and in the third
they part at the 20th token, where mlx-lm's scores of the two tokens are 0.0625 apart
([`gate-draft-alone.json`](bench/speculative/gate-draft-alone.json)).

### Prompt lookup's peak memory (2211518)

Apple M3 Ultra 256 GB, macOS 26.4.1, 2026-12-11 between 16:54 and 20:46 in holds of the
machine's GPU ([`2211518-holds.txt`](bench/speculative/2211518-holds.txt)), the model files and
the harness of [Setup](#setup), `size` profile, `MACOSX_DEPLOYMENT_TARGET=26.2`.

With `--prompt-lookup on` the peak footprint at 8 clients was 8.06 and 8.43 GiB at 2b78eb2,
against 7.36 to 7.37 off and on main (the section below); on main at 6bc95f8, measured the same
way here, 7.89 to 8.69 against 7.37 to 7.44 off. Where the difference went was found with a
temporary trace of every step the batcher measures (MLX's active, cache and peak memory and the
kernel's footprint at each; [`6bc95f8-w3-steps.md`](bench/speculative/6bc95f8-w3-steps.md)) and
a new mode of `verify_parts`, `--memory`: what a step takes beyond what MLX holds before and
after it. Two things, both from the steps with proposed tokens beside other decoding sequences.

- **Such a step held the gated delta state of every sequence twice more, to its end.**
  Qwen3.5-9B has 24 gated delta layers, each with a state of 2.1 MiB a sequence (a memory of
  32 × 128 × 128 float32s and the convolution's last three rows of 8,192): 50 MiB a sequence.
  The settling ([design.md](design.md), 9c) read the memory the spans with proposed tokens
  started from as a slice of the step's memory, and a slice in MLX is a view of its input's
  buffer: the memory of every sequence of the step stayed until the settling, at the step's
  end. And the forward pass set the layer's state to that of all the spans joined, which the
  settling then split and joined again around the settled rows: a second copy of every
  sequence's state. At 8 sequences and a context of 576 positions
  ([`step-memory-6bc95f8.md`](bench/speculative/step-memory-6bc95f8.md),
  [`step-memory-235822c.md`](bench/speculative/step-memory-235822c.md); the model's part of the
  change is the same at 2211518):

  | 8 sequences: MiB beyond what MLX holds before and after the step | main | this change |
  |---|---:|---:|
  | plain | 219 | 219 |
  | plain, the rows in another order than the step before | 387 | 387 |
  | 7 plain, 1 with 2 proposed tokens | 1204 | 576 |
  | 4 plain, 4 with 2 | 1235 | 714 |
  | 1 plain, 7 with 2 | 1283 | 921 |
  | 8 with 2 | 577 | 577 |
  | 7 plain, 1 with 10 | 1223 | 618 |
  | 1 plain, 7 with 10 | 1375 | 994 |
  | 8 with 10 | 676 | 676 |

  When every sequence has proposed tokens nothing else is in the step, and the view held what
  the settling needs anyway: those steps are as they were.
- **MLX's cache kept what those steps took between the decoding steps.** The fourth memory pass
  sizes MLX's cache for a decoding step by the most a decoding step has taken
  ([Peak memory, fourth pass](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences)),
  and a step with proposed tokens counted as one: main with prompt lookup had a largest
  decoding step of 1,147 MiB and a cache limit of 1,152 MiB in the rounds, against 106 to 119
  and 512 off. In the trace, workload 3's kernel maximum at 8 clients came at two places: a
  step with proposed tokens at 7 sequences (6 of them, 18 tokens), 987 MiB beyond what was held
  before and after it (7.65 GiB); and the steps at which a sequence ended, 8 running to 7, with
  675 to 812 MiB of free buffers of the eight's shapes in MLX's cache under its limit of 992
  MiB: 7.86 and 7.89 GiB. Before that step the maximum was in steps that read prompts, at 7.38
  GiB, where off has it.

**Ruled out.** The keys and values of proposed tokens not accepted: they are written in the
sequence's own blocks beyond its length (design.md, 9c); the pool was 722 MiB at its largest
with and without prompt lookup, 320 blocks. The proposer: prompt lookup keeps nothing, it reads
the sequence's tokens at each step, and a proposal is 10 token ids at most. The rows of the
larger step itself: a step of one sequence with 10 proposed tokens takes 101 MiB beyond what is
held against 32 for a plain one, and 8 sequences with 10 each 676 against 219, where no row's
state is copied.

**The change.**

- `examples/qwen35/src/model.rs`: the spans with proposed tokens read the memory they start
  from in a buffer of their own (a gather of their rows), so that what stays to the settling
  is their memory only; when every span of the step has proposed tokens it is the step's
  memory, as before. The other spans' state is put aside part by part and joined with the
  settled state once, in the settling; the state the forward pass sets is replaced before
  anything is evaluated, and never computed.
- `crates/mlx-rt/src/serve/batcher.rs`: steps with proposed tokens are measured apart
  (`BatchStats::checked_step_bytes`, `checked_step_bytes` in `examples/serve`'s `/v1/stats`,
  recorded by `bench.py`). The plain decoding steps still keep room in MLX's cache for them;
  steps that read prompts, which give the cache back at their end, are sized without them.
- Tests: `examples/qwen35/tests/settle_memory.rs`, on the repository's small Qwen3.5 at 8
  sequences, one with proposed tokens: once the step's tokens are picked and before the
  settling, what MLX holds beyond what the step leaves is less than half the state of the eight
  (0.84 of one sequence's state with the change, 7.1 with main's model, a plain step 0:
  [`settle-memory-2211518.md`](bench/speculative/settle-memory-2211518.md)). It
  measures MLX's active memory with the GPU's work done, not the step's peak: a CI runner put
  the peak of such a step at 16 sequences at 21.6 states over a plain one, this machine at 2 to
  8 (22 with main's model), as what a step holds at its peak depends on how far behind the GPU
  is. And `steps_with_proposed_tokens_are_measured_apart_and_kept_room_for` in
  `crates/mlx-rt/tests/batcher_steps.rs`.

**Sizing the decoding steps' cache without the steps with proposed tokens** was the first
version of the change (235822c): it took the cache's room for them off, and the peak at 8
clients came to 7.48 and 8.09 GiB against 8.30 and 8.69 on main with prompt lookup in two rounds
([`235822c-round-*.json`](bench/speculative/)). But each step with proposed tokens after a plain
one then made its buffers again, and in workloads 1, 6 and 3 run in one server the adaptive rule
backed off more often: the text to repeat at 305.1 and 295.5 tok/s against 390.1 and 394.9 on
main, its runs 295 to 306 but one. A pass of four servers in one hold
([`235822c-variants-w1-6-3-*.json`](bench/speculative/)), the text to repeat run by run:

| | main | 235822c | decoding steps sized by both kinds (variant a) | a decoding step right after one with proposed tokens keeps its room (variant b) |
|---|---:|---:|---:|---:|
| 6. A text to repeat, decode tok/s | 412.4, 332.7, 413.0 | 412.2, 313.0, 269.4 | 411.5, 365.5, 451.2 | 408.1, 303.7, 302.4 |
| Steps that checked, of all steps | 85 of 134 | 74 of 165 | 91 of 125 | 78 of 147 |
| 3. Peak footprint, GiB, run by run | 7.28, 7.89, 7.66 | 7.34, 8.13, 7.38 | 7.33, 7.79, 7.38 | 7.20, 7.38, 7.40 |

Variant a is what 2211518 does; its peaks in the rounds below (7.56 and 8.06 GiB) are much
those of 235822c's (7.48 and 8.09): the room in the cache costs no clear part of the peak. In
servers that ran workload 6 alone none of it showed: 391.1 tok/s on main, 390.6 at 235822c,
389.4 and 389.6 for the variants (medians of 12 in two passes,
[`235822c-w6-pass-*.json`](bench/speculative/)).

**What is left** beyond a plain step: the memory the spans with proposed tokens started from
and the settled state beside it, 1 to 1.5 times their state in the table above (57 MiB a
sequence with proposed tokens at 8 sequences), the gather of every row's state when the order of
the rows changes, 168 MiB at 8 (the batcher puts the sequences with proposed tokens after those
of one token), and MLX's cache room for those steps between the decoding steps. In the trace at
235822c ([`235822c-w3-steps.md`](bench/speculative/235822c-w3-steps.md)) the kernel's maximum at 8
clients came in a step with proposed tokens at 7 sequences (6 of them, 23 tokens), 796 MiB beyond
what was held, 7.84 GiB. Not done: settling in a second evaluation after the tokens are read,
which would hold none of it but make every such step wait for its tokens before the settling is
sent; settling layer by layer, which MLX's order of evaluation does not give (the settled states
of all layers are evaluated before any is joined).

**Two rounds at 2211518**, against main at 6bc95f8: workloads 1, 6 and 3 (medians of 3), then
workload 9 (medians of 8), off and with `--prompt-lookup on`; round 1 main off, main on, this
change off, this change on; round 2 in the reverse order; the workspace's tests between them.
Load averages 1.3 to 5.1 (1 minute) in the two rounds (other users' programs). Raw results:
[`2211518-round-*.json`](bench/speculative/).

| Round 1 and round 2 | main, off | main, `--prompt-lookup on` | this change, off | this change, `--prompt-lookup on` |
|---|---:|---:|---:|---:|
| 1. Counting, decode tok/s | 117.5 and 117.3 | 116.9 and 117.0 | 118.1 and 117.2 | 117.1 and 117.1 |
| 1. Prefill of 4096 tokens, tok/s | 1181 and 1180 | 1178 and 1178 | 1179 and 1178 | 1178 and 1179 |
| 6. A text to repeat, decode tok/s | 117.4 and 117.2 | 400.3 and 393.8 | 117.4 and 117.0 | 406.5 and 403.7 |
| 6. A story to write, decode tok/s | 118.3 and 118.4 | 117.9 and 118.7 | 118.3 and 118.1 | 118.2 and 118.0 |
| 3. 4 clients, tok/s | 136.8 and 136.8 | 137.3 and 136.7 | 136.9 and 136.8 | 136.6 and 136.5 |
| 3. 4 clients, ms per output token (p95) | 14.43 and 14.44 | 14.49 and 14.49 | 14.43 and 14.42 | 14.47 and 14.49 |
| 3. 8 clients, tok/s | 176.2 and 175.5 | 177.0 and 177.7 | 176.1 and 176.2 | 177.0 and 177.1 |
| 3. 8 clients, ms per output token (p95) | 16.10 and 16.09 | 15.91 and 15.88 | 16.11 and 16.07 | 15.95 and 16.06 |
| 3. Peak footprint, GiB | 7.39 and 7.39 | 8.35 and 8.20 | 7.38 and 7.38 | 7.56 and 8.06 |
| 3. Peak footprint, GiB, run by run | 7.34, 7.37, 7.39; 7.19, 7.37, 7.39 | 8.35, 7.89, 7.77; 7.33, 8.20, 7.72 | 7.35, 7.38, 7.38; 7.36, 7.38, 7.38 | 7.33, 7.56, 7.38; 7.33, 8.06, 7.38 |
| 3. Largest decoding step, MiB | 82 and 106 | 1147 and 1053 | 106 and 119 | 106 and 119 |
| 3. Largest step with proposed tokens, MiB | – and – | – and – | – and – | 465 and 731 |
| 3. MLX's cache limit, most, MiB | 512 and 512 | 1152 and 1056 | 512 and 512 | 512 and 736 |
| 3. MLX's peak, MiB | 7117 and 7117 | 7117 and 7740 | 7117 and 7117 | 7197 and 7204 |
| 9. 2 clients: the other's tok/s | 64.7 and 64.8 | 64.4 and 64.4 | 64.8 and 64.8 | 64.6 and 64.4 |
| 9. 2 clients: the repeating client's decode tok/s | 89.6 and 89.9 | 89.3 and 89.2 | 89.9 and 89.9 | 89.0 and 89.3 |
| 9. 8 clients: the others' tok/s | 157.7 and 157.6 | 158.0 and 158.2 | 157.6 and 157.6 | 158.2 and 158.0 |
| 9. 8 clients: the others' ms per output token (p95) | 16.02 and 15.99 | 15.87 and 15.83 | 15.98 and 15.99 | 15.87 and 15.86 |
| 9. 8 clients: the repeating client's decode tok/s | 26.2 and 26.2 | 26.3 and 26.4 | 26.3 and 26.2 | 26.3 and 26.3 |

| Accepted of proposed (steps that checked, of all steps) | main | this change |
|---|---:|---:|
| 1. Counting | 1 of 6 (2 of 808) and 1 of 6 (2 of 808) | 1 of 6 (2 of 808) and 1 of 6 (2 of 808) |
| 6. A text to repeat | 667 of 669 (87 of 104) and 660 of 662 (81 of 111) | 641 of 643 (86 of 130) and 673 of 675 (83 of 98) |
| 3. 4 and 8 clients | 10 of 23 (12 of 1684) and 3 of 7 (5 of 1685) | 3 of 8 (6 of 1688) and 10 of 32 (18 of 1684) |
| 9. One client repeating beside others | 279 of 286 (58 of 4332) and 279 of 286 (58 of 4330) | 262 of 272 (54 of 4339) and 279 of 286 (58 of 4330) |

- **Peak footprint at 8 clients: 7.56 and 8.06 GiB with prompt lookup, against 8.35 and 8.20
  on main with it** and 7.38 to 7.39 off. Run by run, the change's other four runs peaked at
  7.33 to 7.38, as off; main's at 7.33 to 8.35, five of six over 7.7. MLX's cache held at most
  491 and 745 MiB against 1,155 and 1,066, and the largest step with proposed tokens took 465
  and 731 MiB, against a largest decoding step of 1,147 and 1,053 on main, where they counted
  as decoding steps. What is left over off comes in the runs whose steps check several of the
  eight sequences at once: the state those started from, and the cache's room for such a step.
  In round 2 a step with proposed tokens for several of the eight took 731 MiB, and the
  cache's limit followed it to 736 MiB: 8.06 GiB, 0.14 under main in that round.
- **Prompt lookup as fast as on main.** The text to repeat at 406.5 and 403.7 tok/s against
  400.3 and 393.8 (run by run 406.5, 307.2, 434.3 and 408.7, 403.7, 401.9, against 406.7,
  382.8, 400.3 and 408.8, 393.8, 368.3; 371.3 and 319.9 in #72's rounds). Every other line is
  within 0.6% of main with prompt lookup but one, 8 clients' p95 time per output token in round
  2, 16.06 ms against 15.88 (1.1%; 15.95 against 15.91 in round 1). Against off, prompt lookup
  is within 1% on every line but the text to repeat, as on main (0.7%).
- **Off is main** on every line to 0.5%, and workload 6's answers are main's, with prompt
  lookup too.
- Main off in round 1 ran while another program kept the machine busy (counting at 107.6 tok/s,
  8 clients at 161.0): it ran again after the round, after the workspace's tests, and that run
  is the column here; the busy one is kept,
  [`2211518-round-1-w1-6-3-main-off-disturbed.json`](bench/speculative/2211518-round-1-w1-6-3-main-off-disturbed.json).

### Off against main in workload 9: the cause, and two rounds after the fix (2b78eb2)

Apple M3 Ultra 256 GB, macOS 26.4.1, 2026-12-11 between 09:48 and 12:09 in holds of the
machine's GPU ([`2b78eb2-holds.txt`](bench/speculative/2b78eb2-holds.txt)), the model files and
the harness of [Setup](#setup), `size` profile, `MACOSX_DEPLOYMENT_TARGET=26.2`.

**The cause.** With a temporary trace of the batcher's steps, workload 9 at 2 clients goes
through two kinds of run by turns, set by the prompt chunk size the batcher learns from the
time of the last prompt step of the run before ([`2b78eb2-w9-steps.md`](bench/speculative/2b78eb2-w9-steps.md)):
starting at 128 tokens, both prompts end in the same step and the repeating client decodes at
97 tok/s; starting at 256, its first three decoding steps also read the other's prompt, 76
tok/s. The step that ends a run of the first kind reads 52 and 298 tokens; at 328 ms or less
it makes the next chunk 384 tokens, and the next runs read their prompts in other pieces: the
79 to 80 tok/s. Main took 333.2 ms for that step, the branch without the options 330.3. The 3
ms went with the branch's split of the Qwen3.5 example's gated delta layer, not with the
batcher or the cache: the branch's library with main's example took 333.3 ms, main with the
split 330.4. The split reshaped the qkv projection to `[batch, length, -1]`, a shape MLX never
finds equal to the array's own, so every gated delta layer had a reshape node main's graph
does not have. 2b78eb2 writes the width out, so a projection of that shape is used as it is:
333.5 ms, and every other step of the workload is main's too.

**Two rounds after the fix**, the branch at 2b78eb2 and main at b6f7361: workloads 1, 6 and 3
(medians of 3), then workload 9 (medians of 8), main, the branch without the options ("off")
and with `--prompt-lookup on`; round 1 in that order, round 2 in the reverse order, the
workspace's tests between them. Load averages 1.4 to 4.1 (other users' programs). Raw results:
[`2b78eb2-round-*.json`](bench/speculative/).

| Round 1 and round 2 | main | off | `--prompt-lookup on` |
|---|---:|---:|---:|
| 1. Counting, decode tok/s | 117.6 and 117.4 | 117.5 and 117.7 | 116.9 and 117.9 |
| 1. Prefill of 4096 tokens, tok/s | 1180 and 1179 | 1179 and 1180 | 1179 and 1181 |
| 6. A text to repeat, decode tok/s | 117.4 and 117.2 | 117.8 and 117.6 | **371.3 and 319.9** |
| 6. A story to write, decode tok/s | 118.5 and 118.3 | 119.0 and 118.2 | 118.2 and 118.6 |
| 3. 4 clients, tok/s | 136.8 and 137.3 | 136.9 and 137.1 | 137.2 and 137.5 |
| 3. 4 clients, ms per output token (p95) | 14.42 and 14.39 | 14.41 and 14.40 | 14.41 and 14.37 |
| 3. 8 clients, tok/s | 176.2 and 176.5 | 177.0 and 176.2 | 177.5 and 177.8 |
| 3. 8 clients, ms per output token (p95) | 16.07 and 16.01 | 16.04 and 16.09 | 16.31 and 15.94 |
| 3. Peak footprint, GiB | 7.36 and 7.37 | 7.37 and 7.37 | 8.43 and 8.06 |
| 9. 2 clients: the other's tok/s | 64.8 and 64.8 | 65.0 and 64.9 | 64.4 and 64.7 |
| 9. 2 clients: the repeating client's decode tok/s | 90.0 and 90.0 | 90.3 and 90.0 | 89.3 and 89.6 |
| 9. 8 clients: the others' tok/s | 157.5 and 157.7 | 157.9 and 157.7 | 158.7 and 158.5 |
| 9. 8 clients: the others' ms per output token (p95) | 16.27 and 15.97 | 15.96 and 15.99 | 15.71 and 15.76 |
| 9. 8 clients: the repeating client's decode tok/s | 26.2 and 26.2 | 26.3 and 26.2 | 26.4 and 26.4 |

| Accepted of proposed (steps that checked, of all steps), rounds 1 and 2 | `--prompt-lookup on` |
|---|---:|
| 1. Counting | 1 of 9 (3 of 808) and 1 of 6 (2 of 808) |
| 6. A text to repeat | 659 of 661 (82 of 112) and 638 of 640 (82 of 133) |
| 6. A story to write | none proposed |
| 3. 4 and 8 clients | 9 of 46 (21 of 1684) and 3 of 7 (5 of 1688) |
| 9. One client repeating beside others | 286 of 292 (60 of 4326) and 279 of 286 (58 of 4328) |

- **Off is main on every line**, to 0.5 % in both rounds, and workload 6's six answers are
  main's. Workload 9 at 2 clients, the repeating client, run by run: main 76.2, 97.4, 76.1,
  97.1, 76.2, 97.2, 82.8, 97.1 and 76.1, 97.1, 76.2, 97.1, 76.2, 97.4, 83.0, 96.9; off 76.4,
  97.4, 76.4, 97.4, 76.4, 97.4, 83.3, 97.5 and 76.6, 97.7, 76.5, 97.2, 75.9, 97.0, 83.1, 96.9.
  No pass of the branch went into the third state (with the trace, before the fix, off did in
  2 passes of 10 and main in none of 10; with the fix, none of 2, nor either round here).
- **Prompt lookup: 3.2 and 2.7 times on the text to repeat** (371.3 and 319.9 tok/s against
  117.8 and 117.6), 99.7 % of proposed tokens accepted. Medians of 3 runs here: the second run
  of the five is the slow one in every round (305 to 328 tok/s at 14894d8), and with three it
  weighs more. In workload 9 the repeating client is faster with it (78.4 to 78.6 and 100.0 to
  101.4 tok/s by turns, 141.8 in the sixth run).
- **Elsewhere, close to off, on either side.** On single streams 0.5 and 0.7 % under off in
  round 1 (counting 116.9 against 117.5, the story 118.2 against 119.0) and above it in round 2
  (117.9 against 117.7, 118.6 against 118.2). At 4 and 8 clients its tokens per second are
  off's or more; the time per output token at the 95th percentile at 8 clients is 16.31 ms
  against 16.04 in round 1 and 15.94 against 16.09 in round 2. In workload 9 at 2 clients the
  other client gets 64.4 and 64.7 tok/s against 65.0 and 64.9 (0.9 and 0.3 % less); at 8
  clients the others get more and wait less.
- Peak footprint at 8 clients: 7.36 to 7.37 GiB off and main, 8.06 and 8.43 with prompt lookup.
  Where the difference went, and the change that takes most of it off: [Prompt lookup's peak
  memory](#prompt-lookups-peak-memory-2211518).

### After main's adapters were merged in (14894d8), against main at b6f7361

Apple M3 Ultra 256 GB, macOS 26.4.1, 2026-12-11 between 07:14 and 08:46 in holds of the
machine's GPU ([`14894d8-holds.txt`](bench/speculative/14894d8-holds.txt)). The branch at
14894d8 (this change after main, with adapters chosen per request, was merged into it) and
main at b6f7361, both with the `size` profile: round 1 built with the default deployment
target (14.0), rounds 2 and 3 with `MACOSX_DEPLOYMENT_TARGET=26.2` as in [Setup](#setup); the
model files and the harness of Setup. Workloads 1, 6, 3 and 9, medians of 5: main, the branch
without the options ("off") and with `--prompt-lookup on` (10 tokens, runs of 3); rounds 1
and 3 in that order, round 2 in the reverse order. Load averages 0.8 to 2.2 during the
rounds, 3.1 to 8.8 during the passes of workload 9 alone (other users' programs). No adapters were loaded: requests with an adapter and proposed tokens are checked by
the tests ([design.md](design.md), 9c), not measured.

| Round 2 and Round 3 | main | off | `--prompt-lookup on` |
|---|---:|---:|---:|
| 1. Counting, decode tok/s | 117.4 and 117.4 | 117.3 and 117.7 | 116.9 and 116.9 |
| 1. Prefill of 4096 tokens, tok/s | 1180 and 1179 | 1178 and 1179 | 1179 and 1179 |
| 6. A text to repeat, decode tok/s | 117.4 and 117.4 | 117.3 and 117.3 | 380.6 and 436.0 |
| 6. A story to write, decode tok/s | 118.2 and 118.3 | 118.3 and 118.2 | 118.0 and 117.8 |
| 3. 4 clients, tok/s | 136.9 and 137.0 | 136.9 and 137.0 | 137.6 and 137.3 |
| 3. 4 clients, ms per output token (p95) | 14.42 and 14.41 | 14.43 and 14.42 | 14.39 and 14.49 |
| 3. 8 clients, tok/s | 176.6 and 176.5 | 177.0 and 177.1 | 178.2 and 178.4 |
| 3. 8 clients, ms per output token (p95) | 16.02 and 16.07 | 16.03 and 16.03 | 16.22 and 16.07 |
| 3. Peak footprint, GiB | 7.38 and 7.36 | 7.38 and 7.38 | 8.23 and 8.16 |
| 9. 2 clients: the other's tok/s | 64.4 and 64.3 | 65.4 and 64.4 | 64.8 and 64.3 |
| 9. 2 clients: the repeating client's decode tok/s | 75.8 and 75.7 | 79.3 and 75.7 | 79.0 and 76.7 |
| 9. 8 clients: the others' tok/s | 157.6 and 157.6 | 157.7 and 157.6 | 158.1 and 158.1 |
| 9. 8 clients: the others' ms per output token (p95) | 16.00 and 15.98 | 15.98 and 15.99 | 15.86 and 15.86 |
| 9. 8 clients: the repeating client's decode tok/s | 26.2 and 26.2 | 26.2 and 26.2 | 26.3 and 26.3 |

Round 1 (target 14.0), main, off and prompt lookup: counting 117.5, 117.2 and 116.7 tok/s; the
text to repeat 117.3, 117.1 and **306.1**; the story 118.9, 118.3 and 117.9; 4 clients 136.9,
137.0 and 137.5 tok/s; 8 clients 176.3, 177.2 and 178.3 tok/s at 16.08, 16.21 and 15.84 ms
(p95); workload 9 at 2 clients, the repeating client, 75.8, 78.8 and 79.3 tok/s
([`14894d8-round-*.json`](bench/speculative/)).

| Accepted of proposed (steps that checked, of all steps), rounds 2 and 3 | `--prompt-lookup on` |
|---|---:|
| 1. Counting | 1 of 12 (4 of 1335) and 1 of 12 (4 of 1335) |
| 6. A text to repeat | 1068 of 1072 (143 of 218) and 1077 of 1081 (154 of 208) |
| 6. A story to write | none proposed |
| 3. 4 and 8 clients | 16 of 48 (22 of 2772) and 20 of 22 (9 of 2782) |
| 9. One client repeating beside others | 21 of 21 (7 of 2766) and 12 of 12 (4 of 2769) |

- **Off is main, but for one line.** Every other line of the branch without the options is
  within 0.5 % of main's in all three rounds, and workload 6's ten answers are main's. The
  exception is workload 9 at 2 clients. Its runs take discrete values: in main, 76 and 96 to
  98 tok/s for the repeating client by turns, and 82 to 83 once in ten runs. In some runs of
  the branch, off or with prompt lookup, the repeating client takes a third value, 79 to 80,
  and keeps it in every run after: off from the fifth run in round 1 and from the third in
  round 2, not in round 3. Workload 9 alone, ten runs, main and off by turns twice
  ([`14894d8-w9-*.json`](bench/speculative/)): main 87.5 and 87.9 tok/s on average over the
  ten runs, off 87.8 (as main, run for run) and then 81.3 (79.6 to 80.0 from the third run;
  the other client 65.8 tok/s against 64.9 to 65.3). Over these passes and the rounds of
  257c8d0 and 25e6cf9, the branch, off or with prompt lookup, went into that state in 9 passes
  of 14, main in none of 8. With the options off the batcher plans, builds and samples the
  steps main does (no proposals, no checked spans), and the steps' memory is main's (the same
  bytes per prompt token, no step fitted to the budget). The cause, found later, was in the
  Qwen3.5 example: a reshape that main's graph does not have made one prompt step of this
  workload 1 % faster, at the edge where the prompt chunk size the batcher learns from it
  changes; fixed in 2b78eb2 ([the section above](#off-against-main-in-workload-9-the-cause-and-two-rounds-after-the-fix-2b78eb2)).
- **Prompt lookup: 3.2 and 3.7 times on the text to repeat** (380.6 and 436.0 tok/s against
  117.3), 99.6 % of proposed tokens accepted. Its five runs vary: the second is 305 to 328 tok/s
  in every round, as in e823ed2's rounds (306), the others 380 to 449. Built for 14.0 (round
  1) it was 306.1, 2.6 times, with checked proposals at 130 steps of 263 against 143 and 154
  of 218 and 208; whether the target is the cause was not measured further.
- **Elsewhere, a small cost on single streams.** In every round, prompt lookup is 0.3 to 0.7 %
  under off on counting (116.9 and 116.9 against 117.3 and 117.7; round 1 116.7 against
  117.2), where 4 or 5 steps of 1335 checked proposals and 1 token was accepted, and 0.1 to
  0.4 % under off on the story, where nothing was proposed (118.0 and 117.8 against 118.3 and
  118.2). At 4 and 8 clients its tokens per second are off's or more (137.6 and 137.3 against
  136.9 and 137.0; 178.2 and 178.4 against 177.0 and 177.1), and the time per output token at
  the 95th percentile at 8 clients is 16.22 and 16.07 ms against 16.03 and 16.03 (round 1:
  15.84 against 16.21).
- Peak footprint at 8 clients: 7.38 GiB off and main, 8.16 to 8.23 with prompt lookup.

### The adaptive rule measured (25e6cf9)

Apple M3 Ultra 256 GB, macOS 26.4.1, 2026-12-10 between 22:14 and 23:28 in holds of the
machine's GPU ([`25e6cf9-holds.txt`](bench/speculative/25e6cf9-holds.txt)); 25e6cf9 and main
at 0c45583 built with the `size` profile and `MACOSX_DEPLOYMENT_TARGET=26.2`, the model files
and the harness of [Setup](#setup). Two rounds of workloads 1, 6, 3 and 9, medians of 5: main,
the branch without the options ("off"), with `--prompt-lookup on` (10 tokens, runs of 3 or 2:
the default then) and with `--draft-model` (3 tokens); the second round in the reverse order.
Other users' programs ran on the machine: its load averages read 1.3 to 3.6 during the first
round and 5.5 to 12.3 during the second.

| Round 1 and round 2 | main | off | `--prompt-lookup on` | `--draft-model` |
|---|---:|---:|---:|---:|
| 1. Counting, decode tok/s | 117.7 and 117.2 | 116.9 and 117.4 | 115.8 and 115.2 | 117.4 and 117.2 |
| 1. Prefill of 4096 tokens, tok/s | 1180 and 1178 | 1179 and 1179 | 1179 and 1176 | 1177 and 1177 |
| 6. A text to repeat, decode tok/s | 117.5 and 117.0 | 117.0 and 117.7 | **409.0 and 336.2** | 117.4 and 117.3 |
| 6. A story to write, decode tok/s | 118.4 and 117.8 | 118.1 and 118.4 | 117.9 and 116.5 | 118.2 and 118.4 |
| 3. 4 clients, tok/s | 136.9 and 137.1 | 137.0 and 137.9 | 137.2 and 137.2 | 136.7 and 137.9 |
| 3. 4 clients, ms per output token (p95) | 14.40 and 14.37 | 14.43 and 14.30 | 14.48 and 14.47 | 15.86 and 15.10 |
| 3. 8 clients, tok/s | 176.5 and 176.3 | 177.2 and 177.9 | 178.0 and 178.5 | 177.6 and 177.6 |
| 3. 8 clients, ms per output token (p95) | 16.05 and 16.05 | 16.04 and 15.88 | 15.88 and 15.76 | 15.90 and 18.95 |
| 3. Peak footprint, GiB | 7.38 and 7.38 | 7.38 and 7.38 | 7.54 and 8.04 | 7.84 and 8.21 |
| 9. 2 clients: the other's tok/s | 64.4 and 64.9 | 64.4 and 65.6 | 64.0 and 65.1 | 65.1 and 64.6 |
| 9. 2 clients: the repeating client's decode tok/s | 75.7 and 76.5 | 75.8 and 79.5 | 77.7 and 81.7 | 78.8 and 76.3 |
| 9. 8 clients: the others' tok/s | 157.5 and 158.0 | 157.7 and 158.5 | 158.1 and 158.8 | 158.0 and 158.0 |
| 9. 8 clients: the others' ms per output token (p95) | 15.98 and 15.84 | 16.02 and 15.78 | 15.83 and 15.72 | 17.77 and 18.40 |
| 9. 8 clients: the repeating client's decode tok/s | 26.2 and 26.3 | 26.2 and 26.4 | 26.4 and 26.4 | 26.3 and 26.3 |

| Accepted of proposed (steps that checked, of all steps) | `--prompt-lookup on` | `--draft-model` |
|---|---:|---:|
| 1. Counting | 8 of 66 (23 of 1328) and 5 of 61 (21 of 1331) | 5 of 6 (2 of 1331) and 5 of 6 (2 of 1331) |
| 6. A text to repeat | 1072 of 1076 (150 of 214) and 1052 of 1056 (133 of 233) | none proposed |
| 6. A story to write | none proposed | none proposed |
| 3. 4 and 8 clients | 6 of 61 (25 of 2780) and 9 of 129 (45 of 2774) | 16 of 24 (8 of 2777) and 212 of 230 (79 of 2727) |
| 9. One client repeating beside others | 65 of 91 (31 of 2767) and 63 of 98 (34 of 2766) | 6 of 6 (2 of 2766) and 6 of 6 (2 of 2777) |

- **Off is main.** Every line of the branch without the options is within 1.1 % of main's in
  both rounds, but for workload 9's repeating client at 2 clients in the second round (79.5
  against 76.5 tok/s; that line's five runs take one of two values, 76 or 96 to 98, in main
  too, and one of three there), and workload 6's ten answers are main's.
- **Prompt lookup: 3.5 and 2.9 times on the text to repeat, and within 2 % of off elsewhere.**
  409.0 and 336.2 tok/s against 117.0 and 117.7 (the first version, which asked at every step:
  389 and 392). On the story nothing is proposed after the first requests and it decodes as
  without (117.9 and 116.5 against 118.1 and 118.4; the first version 96.6 and 97.1). At 4
  and 8 clients it is off's to 0.5 % (the first version: 56 and 64 to 67 tok/s). Workload 1's
  counting is 0.9 and 1.9 % slower than off: 21 to 23 steps of 1330 still checked proposals
  there, with 5 to 8 of 61 to 66 tokens accepted. That is what a least run of 3 tokens removes
  (below), and it is the default since.
- **The draft model is not asked, and changes nothing but the tail of the others' times.**
  Its tokens per second are off's in every line. The rule asks it for a new request's first
  tokens and then finds that a checked step and three passes of this draft model cost more
  than they are expected to give: on the M3 Ultra a plain step of the 9B model takes 8.4 ms, a
  step that checks 3 tokens 15, the three passes of Qwen3.5 0.8B before it about 10 (the
  first version's estimate), and the plain step after it is not sent ahead. Asked at every step it gains where its tokens are accepted
  and loses elsewhere (next table), so "not asked" gives up 13 to 20 % on the two texts it
  predicts and saves 34 % on the story. What it still costs: when it is first asked about a
  request it reads the request's prompt, 256 tokens a step, inside the step; with 8 clients
  that showed as 18.95 ms per output token at the 95th percentile in one round (15.88 without)
  and 17.8 and 18.4 for the other clients of workload 9 (16.0 and 15.8), and as 15.1 to 15.9
  at 4 clients (14.3 to 14.4). The medians are off's.
- With one client repeating a text beside others (workload 9), the others' rates are off's
  with either proposer, and the repeating client gains nothing at 8 clients (26.4 against
  26.2 to 26.4): its proposals would slow the other seven, and are not asked for.
- Workload 6's answers, texts and stories, are those of the server without the options in
  both rounds with both proposers: 5 of 5 and 5 of 5 (the first version: 0 of 5 stories).
  They are equal because nothing was checked while the stories were written, not because a
  checked step rounds as a plain one: see the gate below.
- Peak footprint at 8 clients: 7.38 GiB without, 7.54 and 8.04 with prompt lookup, 7.84 and
  8.21 with the draft model (its weights are 0.63 GB); the first version read 10.7 and 10.0.

**Asked at every step, and other least runs, one stream** (one round, 2026-12-10 23:17 to
23:28, load average 2.3 to 3.4 for the single streams and up to 9 during the clients;
[`25e6cf9-one-stream-*.json`](bench/speculative/), [`25e6cf9-clients-*.json`](bench/speculative/)).
`--speculation always` is the first version's rule with this version's step.

| Decode tok/s, median of 5 (accepted of proposed) | counting (workload 1) | a text to repeat | a story to write |
|---|---:|---:|---:|
| off (the rounds) | 116.9 and 117.4 | 117.0 and 117.7 | 118.1 and 118.4 |
| `--prompt-lookup on`, runs of 3 or 2 (the rounds) | 115.8 and 115.2 | 409.0 and 336.2 | 117.9 and 116.5 |
| `--prompt-lookup on --prompt-lookup-min 3` | 117.1 (1 of 12) | 402.7 (1066 of 1070) | 118.4 (none) |
| `--prompt-lookup on --prompt-lookup-max 4 --prompt-lookup-min 4` | 117.8 (0 of 6) | 388.6 (1078 of 1082) | 118.0 (none) |
| `--prompt-lookup on --prompt-lookup-max 5 --prompt-lookup-min 5` | 116.8 (0 of 3) | 395.4 (1091 of 1091) | 117.9 (none) |
| `--prompt-lookup on --speculation always` | 66.8 (132 of 4575) | 430.8 (1149 of 1149) | 99.1 (7 of 606) |
| `--draft-model` (the rounds) | 117.4 and 117.2 | 117.4 and 117.3 | 118.2 and 118.4 |
| `--draft-model --speculation always` | 133.3 (930 of 1003) | 140.9 (945 of 945) | 78.6 (621 of 1843) |

| Workload 3, asked at every step | off (the rounds) | `--prompt-lookup on --speculation always` | `--draft-model --speculation always` |
|---|---:|---:|---:|
| 4 clients, tok/s | 137.0 and 137.9 | 69.1 | 140.7 |
| 4 clients, ms per output token (p95) | 14.43 and 14.30 | 44.97 | 13.77 |
| 8 clients, tok/s | 177.2 and 177.9 | 76.5 | 150.3 |
| 8 clients, ms per output token (p95) | 16.04 and 15.88 | 77.77 | 23.54 |

- A least run of 3 tokens leaves the text to repeat as fast (402.7 tok/s) and checks 4 steps
  on the counting text where runs of 2 check 21 to 23: 117.1 tok/s, off's. Runs of 4 and 5
  change nothing more. `PromptLookup::default()` and `--prompt-lookup-min` are 3 since e823ed2
  (**a default changed**; measured again below).
- What the rule gives up: asked at every step, prompt lookup repeats the text at 430.8 tok/s
  where the rule reaches 336 to 409 (its first steps of a request measure before they ask,
  and a request starts at 3 tokens and grows by 2), and the draft model reaches 133.3 on the
  counting text and 140.9 on the text to repeat where the rule leaves it at 117. What it
  saves: 66.8 and 99.1 tok/s with prompt lookup on counting and the story, 78.6 with the
  draft model on the story, 69 and 77 tok/s for 4 and 8 clients with prompt lookup, 150 with
  the draft model at 8.
- So the draft model's part of the rule is too careful for one stream of predictable text
  and right everywhere else. A new request is weighed as if 80 % of its proposals were
  accepted; at that rate, by the costs the rule measures, this draft model does not pay, so
  it is never tried long enough to learn that a text is predicted at 93 to 100 %. Weighing a request's first proposals at the
  best case, and counting what a draft model must read before it can propose, is not done.

**The gate** ([`25e6cf9-gate.json`](bench/speculative/25e6cf9-gate.json),
[`25e6cf9-gate-stories.json`](bench/speculative/25e6cf9-gate-stories.json); mlx-lm 0.32.2 as the
reference, then the server without the options, with prompt lookup and with the draft model,
each started for the gate).

| Answers equal to those of the server without the options | `--prompt-lookup on` | `--draft-model` |
|---|---|---|
| The gate's three prompts, 32 tokens | 3 of 3 | 3 of 3 |
| Workload 6's five stories, 256 tokens | 5 of 5 | 4 of 5: the first from its 518th character |

The server without the options gives mlx-lm's answer to two of the three prompts and to one of
the five stories: the poem parts at its 10th token, where mlx-lm's scores of the
two tokens are equal, and four stories at their 36th, 41st, 102nd and 2nd tokens, each where
the two scores are 0.125 apart, one step of bfloat16. With the draft model the first story,
the first request the server got, had proposals checked and parts from the server's own answer
later, on a text mlx-lm did not write. So the reservation of the first version stands: a step
that checks proposed tokens can round to the other of two tokens that score alike, and the
text goes on from it. The rule makes it rare (nothing is checked where nothing is accepted);
it does not make the text with the options the text without.

**Runs of 3 tokens, the default since e823ed2** (the same day, 23:39 to 00:42; workloads 1, 6
and 3 without the options and with `--prompt-lookup on`, three pairs of rounds, each pair in
one hold and the second round in the reverse order;
[`e823ed2-round-<n>-<server>.json`](bench/speculative/), `r7-1` to `r9-2` in the holds' file).
The first two pairs ran beside other load on the machine and are kept as they came: the
server without the options read 82 to 84 tok/s in every one-stream line of round 1 (load
average 9 to 13), and 99 and 106 on counting and the text to repeat in round 3, where it
reads 117. The third pair (rounds 5 and 6, load average 1.8 to 2.0):

| Rounds 5 and 6, medians of 5 | off | `--prompt-lookup on` |
|---|---:|---:|
| 1. Counting, decode tok/s | 117.6 and 117.4 | 116.9 and 116.8 |
| 1. Prefill of 4096 tokens, tok/s | 1180 and 1179 | 1177 and 1178 |
| 6. A text to repeat, decode tok/s | 117.4 and 117.4 | **433.7 and 433.9** |
| 6. A story to write, decode tok/s | 118.6 and 118.4 | 117.8 and 118.0 |
| 3. 4 clients, tok/s | 137.0 and 137.0 | 137.1 and 137.0 |
| 3. 4 clients, ms per output token (p95) | 14.42 and 14.41 | 14.48 and 14.48 |
| 3. 8 clients, tok/s | 177.1 and 177.2 | 177.8 and 178.1 |
| 3. 8 clients, ms per output token (p95) | 16.04 and 16.02 | 15.94 and 15.91 |
| 3. Peak footprint, GiB | 7.38 and 7.37 | 8.03 and 8.06 |
| 1. Accepted of proposed (steps that checked) | | 5 of 22 (8) and 1 of 12 (4) |
| 6. A text to repeat: accepted of proposed (steps that checked, of all) | | 1077 of 1081 (154 of 208) in both |
| 3. Accepted of proposed (steps that checked) | | 5 of 11 (7) and 5 of 18 (10) |

- 3.7 times on the text to repeat; counting 0.5 and 0.6 % under off, the story 0.3 and 0.7 %,
  4 and 8 clients level (8 clients 0.4 and 0.5 % above). Workload 6's answers are off's in all
  six rounds.
- **Under other load the rule can stop asking where proposals are accepted.** In round 3
  prompt lookup repeated the text at 118, 118, 115, 117 and 135 tok/s, off's rate: 78 tokens
  proposed in the five requests, all accepted, in 11 steps. (Round 1: 91 tok/s in the first
  request, 255 to 286 after; rounds 2 and 4: 371 and 304.) The time of a step that checks
  proposals is measured only when one is asked for, the plain step's at every step: a checked
  step measured while the machine was slow stays as it was measured, for up to 4096 steps,
  beside a plain step's time that has recovered, and proposals look too dear. It never made
  the server slower than without the options; it takes the gain away. Not fixed: measuring a
  checked step as a multiple of the plain step of its moment would be the remedy.
- In round 4 the story read 75 tok/s with prompt lookup (73 to 79 in its five runs) with
  nothing proposed and the same number of steps as without, and 4 clients 125.7; the text to
  repeat before them fell from 408 to 191 over its five runs, and 8 clients after them read
  178.2. Other load is the likely cause, and it is not shown: round 6 has 118.0 and 137.0.

**The step itself**: the [table below](#asked-where-it-pays-257c8d0) is unchanged at 25e6cf9.
A step with up to 4 proposed tokens per sequence was to cost 1.3 times a plain one at most, at
1 and at 8 sequences. Reached: 1.24 times with one proposed token at one sequence. Not
reached: 1.45 and 1.62 times with 2 and 4 at one sequence, 1.67 to 5.05 times with 1 to 4 each
at 8 sequences. A step with proposed tokens costs what a plain step of as many rows costs, to
4 %, so what is left is what rows cost on this GPU, which this change does not touch.

**Tests**: the workspace's tests pass on this machine at c58b32b, and `tests/speculative.rs`
(17 tests) at 25e6cf9 and e823ed2.

What this says. With the rule, prompt lookup is safe to turn on: three to four times as fast
where a request repeats its input, and off's rates, to under 1 %, in every other workload
measured, alone and beside other clients; on a machine busy with other work the gain can go
missing, the rates without it staying. The draft model measured here gains nothing, and
switched on it lengthens the other clients' time per token at the 95th percentile (up to 3 ms
at 8 clients): the rule keeps it from slowing anything but that tail, and from gaining
anything. It is left out of this change ([#77](https://github.com/Keith-CY/mlx-rt/pull/77)). Prompt lookup stays off by default: a
text checked with proposals is still not always the text without them.

Files: `25e6cf9-round-<round>-<server>.json` (`main`, `off`, `lookup`, `draft`),
`25e6cf9-one-stream-<variant>.json`, `25e6cf9-clients-<variant>.json`, `25e6cf9-gate.json`,
`25e6cf9-gate-stories.json`, `e823ed2-round-<round>-<server>.json`, `25e6cf9-holds.txt`.

### Asked where it pays (257c8d0)

Since 257c8d0 a step with proposed tokens sets the state of Qwen3.5's gated delta layers to the
last accepted token in the step itself, and the server asks for proposals only where they are
expected to pay (`--speculation adaptive`, the default; `--speculation always` is the first
version's rule): [design.md](design.md), 9c.

**Where a step with proposed tokens spends its time** (`examples/qwen35/src/bin/verify_parts.rs`:
Qwen3.5-9B-4bit, a context of 576 positions, 30 steps of each kind, each waited for, ms;
[`verify-parts-ddab7e9.md`](bench/speculative/verify-parts-ddab7e9.md) before,
[`verify-parts-257c8d0.md`](bench/speculative/verify-parts-257c8d0.md) after, with the parts of
every step: the 24 recurrent mixers, the 8 attention mixers, the 32 MLPs, the head).

| Sequences | Proposed tokens | before (ddab7e9) | after (257c8d0) | after / plain | a plain step of as many rows |
|---|---|---:|---:|---:|---:|
| 1 | none | 9.50 | 9.31 | 1.00 × | |
| 1 | 1 | 12.44 | 11.53 | 1.24 × | 11.06 (2 rows) |
| 1 | 2 | 14.84 | 13.53 | 1.45 × | |
| 1 | 4 | 17.05 | 15.04 | 1.62 × | 14.78 (4 rows) |
| 1 | 10 | 28.00 | 24.41 | 2.62 × | |
| 8 | none | 15.88 | 16.00 | 1.00 × | |
| 8 | 1 each | 29.24 | 26.67 | 1.67 × | 25.85 (16 rows) |
| 8 | 2 each | 51.16 | 46.80 | 2.92 × | 47.41 (24 rows) |
| 8 | 4 each | 88.76 | 80.76 | 5.05 × | 49.48 (32), 84.12 (48) |
| 8 | 10 each | 153.38 | 115.56 | 7.22 × | |
| 8 | 4 with 4, 4 without | 66.90 | 49.57 | 3.10 × | |
| 8 | 1 to 8, one each | 129.24 | 83.00 | 5.19 × | |

- Before, the state after every proposed token was kept: the recurrence ran in one part per
  token, and after the step's tokens were read the one after the last accepted token was
  written back in a second evaluation (0.6 ms at one sequence, 2.3 to 21 ms at eight; counted
  in the column). After, the recurrence of the spans with proposed tokens runs once more from
  their start with the positions after the last accepted one left out, in the same
  evaluation; the gated delta layers project all the step's tokens at once and run the spans
  with proposed tokens as one padded batch; what the settling needs is made once a step, not
  once a layer. Settling itself costs 0.4 to 0.6 ms at one sequence and 1.5 to 2.7 at eight
  (the rows "not settled" of the file).
- What is left is the rows. A step with proposed tokens now costs what a plain step of as
  many rows costs, to 4 %: 11.53 ms against 11.06 for two rows, 26.67 against 25.85 for 16,
  46.80 against 47.41 for 24. And rows cost nearly in proportion past 8 on this GPU: the 32
  MLPs take 7.47 ms for 8 rows, 12.44 for 16, 23.36 for 24 and 43.17 for 40, where reading
  their weights once is the same for all. MLX 0.32.5's quantized products for so few rows are
  matrix-vector kernels; why 16 to 48 rows cost so much more than 8 on the M3 Ultra, and
  whether its tiled kernels would do better there, is not looked into (see the open
  questions).
- The aim was a step with up to 4 proposed tokens at no more than about 1.3 times a plain one,
  at 1 and at 8 sequences. Reached at one sequence with one proposed token (1.24 ×); 1.45 and
  1.62 times with 2 and 4. At 8 sequences it is not within reach of the verifying step: 1.67
  times with one token each, and a plain step of 16 sequences is itself 1.62 times one of 8. So
  at 8 sequences proposals pay only where nearly all are accepted, and the batcher has to
  know that before it asks.

**A first check of the rule** (257c8d0, one round on 2026-12-10 between 14:40 and 15:12, so a
check, not a result: main and the server without speculation at a load average of 2 to 7,
prompt lookup and the draft model at 9.5 to 10, other processes busy on the machine;
[`257c8d0-round-1-main.json`](bench/speculative/257c8d0-round-1-main.json), `-off`, `-lookup`,
`-draft`). Decode tokens per second unless marked; workload 9 is new: one client asks for a
384-token text to be repeated while the others decode 256 tokens of counting after a
1,024-token prompt, so that what one client's proposals cost the others shows.

| | main | off | lookup | draft |
|---|---:|---:|---:|---:|
| 1. counting | 118.1 | 117.1 | 110.8 | 132.1 |
| 1. prefill 4096 | 1179 | 1180 | 1181 | 1178 |
| 6. repeat | 117.9 | 117.3 | 377.8 | 129.6 |
| 6. story | 118.8 | 118.2 | 100.6 | 116.4 |
| 3. 4 clients | 138.0 | 137.7 | 135.9 | 140.5 |
| 3. 4 clients, p95 ms per token | 14.20 | 14.30 | 14.98 | 13.70 |
| 3. 8 clients | 177.5 | 178.4 | 178.3 | 151.3 |
| 3. 8 clients, p95 ms per token | 15.85 | 15.74 | 16.38 | 24.42 |
| 9. 2 clients: the other's | 64.6 | 65.2 | 64.6 | 65.7 |
| 9. 2 clients: the repeating client's | 76.0 | 79.2 | 82.0 | 88.1 |
| 9. 8 clients: the others' | 158.6 | 158.7 | 157.4 | 153.8 |
| 9. 8 clients: the repeating client's | 26.4 | 26.4 | 26.4 | 25.6 |

Accepted of proposed (checks, steps): prompt lookup 23/157 (95, 1311) on counting, 1115/1116
(152, 170) on the repeat, 1/66 (43, 1284) on the story; the draft model 918/999 (352, 413),
566/566 (192, 723) and 36/81 (57, 1249). What it showed, and what changed after it:

- Prompt lookup on the story, 0.85 times main, and on counting, 0.94: asking costs more than
  the step's rows. A step that asks is waited for, and the plain step after it is built while
  nothing runs; the rule priced neither, and lookup's few answers made asking look nearly free.
  Since 5e9bcca the step after is priced in, and proposals must be expected to give 1.05 times
  the plain step's tokens per millisecond.
- The draft model at 8 clients, 0.85 times main with 24 ms p95 per token: it read the
  1,024-token prompts of eight requests, 256 tokens of each per step (about 170 ms a step), and
  those steps were counted as plain steps' time, so that a plain step of eight looked ten
  times as slow as it is and proposals always looked worth it. Since 2576337 (below) the
  proposer's time is kept apart from the steps', and steps built while nothing ran apart from
  those sent ahead behind another.
- The draft model on the repeated text proposed at 192 of 723 steps: while it read the prompt
  it gave nothing, which counted as a proposer that seldom answers. Since 2576337 that does
  not count (`Proposer::reading`).

### The first version (ab3ded7): proposals at every step

Apple M3 Ultra 256 GB, macOS 26.4.1, one session on 2026-12-09 between 21:01 and 22:31 in
holds of the machine's GPU ([`holds.txt`](bench/speculative/holds.txt)); ab3ded7 built with
the `size` profile and `MACOSX_DEPLOYMENT_TARGET=26.2`, mlx-lm 0.32.2 with mlx 0.32.5, the
model files and the harness of [Setup](#setup). Two rounds of workloads 1, 6 and 3 for the
server without proposals, with prompt lookup and with the draft model, the second round in
the reverse order; workload 6 is new: a text of 384 tokens to repeat word for word and a story
to write, 256 tokens out each, one request at a time. Other users' programs ran on the machine:
its load averages read 1.5 to 8.9 between the runs of the rounds.

**The answers: the model's own tokens, but not always the text without proposals.** A
proposed token is given out only if it is the token the model picks at its place, and on the
small models of the tests, whose arithmetic is exact, every token with proposals is the token
without. On this model in bfloat16 the free text differs:

| Answers equal to those of the server without proposals | `--prompt-lookup on` | `--draft-model` |
|---|---|---|
| The gate's three prompts, 32 tokens | 3 of 3 | 2 of 3: the poem from its 7th token |
| Workload 6, five texts to repeat, 256 tokens | 5 of 5 in both rounds | 5 of 5 in both rounds |
| Workload 6, five stories, 256 tokens | **0 of 5** in both rounds | **0 of 5** in both rounds |
| Where the stories part, of about 1170 characters | at characters 707, 431, 243, 426 and 26 | at characters 518, 431, 345, 180 and 494 |

Each server gives its own answers again, character for character: in the second round, and in
the stories asked once more through the gate, where a second start of the server without
proposals is among the servers ([`gate-stories-serve.json`](bench/speculative/gate-stories-serve.json)).
So this is not noise between runs. The stories stay stories: each goes on fluently with
another word ("did not arrive with the usual fanfare" against "did not announce its arrival
with the usual shrill whistle").

What it is, as far as measured. A step with proposed tokens computes the same scores by
another route: more rows in every product, and the layers with a state read the request's
span as a piece of several tokens, as they read a prompt, where a plain step reads one token.
The scores are bfloat16, in steps of 0.125 at their size, and after the first such step the
request's state and its keys carry the other rounding on, so every later place where two
tokens score alike can fall the other way. Where an answer with proposals parts from the one
without while both are still on mlx-lm's own text, mlx-lm's scores of the two tokens say how
close they were ([`gate-mlx-lm.json`](bench/speculative/gate-mlx-lm.json),
[`gate-stories.json`](bench/speculative/gate-stories.json); tokens counted from 1):

| Where | the token without proposals and with | mlx-lm's scores apart by |
|---|---|---:|
| the poem, token 7, draft model | " grace", " feet" | 0.125 |
| story 3, token 58, prompt lookup | " mercy", " relief" | 0.125 |
| story 3, token 82, draft model | " verg", " law" | 0.125 |
| story 4, token 95, prompt lookup | " left", " always" | 0.0 |
| story 4, token 41, draft model | " se" (of "seep"), " settle" | 0.0 |

The stories' gate ran twice, with the same answers; the second run's report is the one kept
(the first named the token after the one where the last pair parts). For the other six of the
ten stories there is no such reference: the three servers had all
left mlx-lm's text earlier (at its 36th, 41st and 2nd token in stories 1, 2 and 5, each a
place where mlx-lm's two best scores are 0.125 apart), and the answers with proposals part
from the one without later, on a text mlx-lm did not write. Every place that could be
measured is within one step of bfloat16, milestone 4's rule for a tie. It is the
reservation milestone 9 makes for a step with more sequences in it, and free text meets it
every time: of ten stories of 256 tokens none came through without such a place.

**One stream.**

| Single stream, medians of 5 | off | `--prompt-lookup on` | `--draft-model` |
|---|---:|---:|---:|
| 1. Counting after a 512-token prompt, decode tok/s | 117.4 and 117.5 | 56.4 and 56.4 | 131.4 and 129.8 |
| 6. A text to repeat, decode tok/s | 118.5 and 117.0 | 389.0 and 392.1 | 144.0 and 144.5 |
| 6. A text to repeat, ms per output token | 8.44 and 8.54 | 2.57 and 2.55 | 6.95 and 6.92 |
| 6. A story to write, decode tok/s | 119.4 and 118.3 | 96.6 and 97.1 | 74.3 and 74.9 |
| 6. A story to write, ms per output token | 8.37 and 8.46 | 10.35 and 10.30 | 13.46 and 13.36 |
| 1. Prefill of 4096 tokens, tok/s | 1179 and 1179 | 1177 and 1179 | 1178 and 1179 |

| Proposed tokens accepted; checks in steps | `--prompt-lookup on` | `--draft-model` |
|---|---:|---:|
| 1. Counting: accepted of proposed | 105 of 5250 (2 %) and 105 of 5250 (2 %) | 927 of 1043 (89 %) and 927 of 1043 (89 %) |
| 1. Counting: checks in steps | 746 in 1225 and 746 in 1225 | 351 in 403 and 351 in 403 |
| 6. A text to repeat: accepted of proposed | 1154 of 1154 (100 %) and 1154 of 1154 (100 %) | 950 of 950 (100 %) and 950 of 950 (100 %) |
| 6. A text to repeat: checks in steps | 119 in 131 and 119 in 131 | 320 in 335 and 320 in 335 |
| 6. A story to write: accepted of proposed | 4 of 688 (1 %) and 4 of 688 (1 %) | 646 of 1872 (35 %) and 646 of 1872 (35 %) |
| 6. A story to write: checks in steps | 72 in 1276 and 72 in 1276 | 627 in 634 and 627 in 634 |
| 3. 4 and 8 clients: accepted of proposed | 1202 of 54184 (2 %) and 1345 of 52700 (3 %) | 11154 of 11666 (96 %) and 11154 of 11655 (96 %) |
| 3. 4 and 8 clients: checks in steps | 8191 in 2704 and 7995 in 2697 | 3897 in 930 and 3893 in 919 |

"Checks" are the steps in which a request read proposed tokens; the steps are all those of
the workload, the reading of prompts and the warm-up included.

- **A text to repeat: 3.3 times as fast with prompt lookup** (389.0 and 392.1 tok/s against
  118.5 and 117.0). Every proposed token was accepted, and a step gave 11 tokens. With the
  draft model 1.22 and 1.24 times (144.0 and 144.5): 4 tokens a step, all accepted.
- **The benchmark's own decode line, workload 1: 0.48 times with prompt lookup** (56.4 tok/s
  against 117.4 and 117.5). The answers count; their last two tokens have nearly always
  occurred before, and what followed them then is not what follows now: 746 steps read
  proposed tokens, 7 each on average, and 105 of 5250 were accepted. With the draft model, 89 % of whose
  tokens are accepted there, 1.12 and 1.10 times (131.4 and 129.8).
- **A story: slower with both.** Prompt lookup 0.81 and 0.82 times (96.6 and 97.1 tok/s
  against 119.4 and 118.3), with 72 of 1276 steps reading proposed tokens and 4 tokens
  accepted. The draft model 0.62 and 0.63 times (74.3 and 74.9): 35 % of its tokens accepted,
  two tokens a step.
- **What a step costs**, worked out from the workloads' times and counts, not measured apart.
  A plain step: 8.4 ms. A step of a request that allows proposals and got none: 9.6 ms; it
  cannot be sent ahead while the one before runs, because the proposer is asked with that
  step's token. A step that reads 7 to 10 proposed tokens: about 23 ms when the first is
  refused (workload 1 and the story together), 27 ms when all are accepted (the text to
  repeat). A step that reads 3: 16 to 18 ms (the variant below). A step with the draft
  model's 3 tokens: 27 to 28 ms, so the draft model's three passes are about 10 ms of it. A
  check of prompt lookup's 10 tokens pays from 2 accepted; this draft model from 2.3 accepted
  of 3, which is 76 %.
- Prefill is as without (1177 to 1179 tok/s): a request of one token is never asked about.
  Start-up to the first token with the draft model: 0.35 and 0.39 s against 0.32 and 0.33.

**4 and 8 clients** (workload 3: prompts of 1024 tokens, 256 tokens out, the counting text of
workload 1; every client's request allows proposals).

| Workload 3, medians of 5 | off | `--prompt-lookup on` | `--draft-model` |
|---|---:|---:|---:|
| 4 clients, tok/s | 137.5 and 138.1 | 55.8 and 56.3 | 136.4 and 137.4 |
| 4 clients, ms per output token (median) | 14.3 and 14.2 | 56.4 and 55.3 | 14.4 and 14.2 |
| 4 clients, ms per output token (p95) | 14.5 and 14.4 | 59.2 and 61.5 | 14.6 and 14.4 |
| 8 clients, tok/s | 177.5 and 177.9 | 63.7 and 66.7 | 147.5 and 149.7 |
| 8 clients, ms per output token (median) | 15.7 and 15.7 | 96.3 and 90.0 | 24.6 and 23.9 |
| 8 clients, ms per output token (p95) | 15.9 and 15.7 | 98.6 and 98.6 | 25.0 and 24.2 |
| Peak footprint at 8 clients, GiB | 8.07 and 8.16 | 10.68 and 10.73 | 10.02 and 9.95 |

- **Prompt lookup: 0.41 times the tokens per second at 4 clients and 0.36 and 0.37 at 8**, and
  a time per output token of 55 to 56 ms against 14.3 at 4 clients, 90 to 96 ms against 15.7
  at 8. Of 54,184 and 52,700 proposed tokens 2 and 3 % were accepted: a step read 20 rows of
  them on average, of the 32 it may, for nothing.
- **The draft model: the same at 4 clients (0.99 times), 0.83 and 0.84 times at 8** (147.5
  and 149.7 tok/s against 177.5 and 177.9; 24.6 and 23.9 ms per output token against 15.7),
  with 96 % of its tokens accepted: a step reads 24 proposed tokens beside the eight
  requests' own and waits for the draft model's three passes.
- Peak footprint at 8 clients: 8.1 and 8.2 GiB without proposals, 10.0 with the draft model
  (its weights and cache, and the states kept after each proposed token), 10.7 with prompt
  lookup (those states for up to 32 proposed tokens a step).
- In these runs every request allowed proposals. A request that allows none
  (`num_draft_tokens` 0) beside others that do is decoded by the same steps, so it waits for
  them as they do; that mix was not measured apart.

**Other numbers of tokens, one round each** ([`more-*.json`](bench/speculative/); the machine's
load average read 10 to 12 during the two prompt-lookup runs).

| One stream, decode tok/s (median of 5) | counting (workload 1) | a text to repeat | a story to write |
|---|---:|---:|---:|
| without proposals (the rounds) | 117.4 and 117.5 | 118.5 and 117.0 | 119.4 and 118.3 |
| `--prompt-lookup on` (10 tokens; the rounds) | 56.4 and 56.4 | 389.0 and 392.1 | 96.6 and 97.1 |
| `--prompt-lookup on --num-draft-tokens 3` | 74.2 (104 of 2226 accepted, 747 checks) | 248.8 (953 of 953, 319 checks) | 93.3 (4 of 210, 71 checks) |
| `--prompt-lookup on --prompt-lookup-min 3` | 93.2 (40 of 1065, 142 checks) | 381.1 (1149 of 1149, 115 checks) | 106.8 (2 of 50, 5 checks) |
| `--draft-model` (3 tokens; the rounds) | 131.4 and 129.8 | 144.0 and 144.5 | 74.3 and 74.9 |
| `--draft-model --num-draft-tokens 8` | – | 154.7 (1125 of 1125, 145 checks) | 44.5 (699 of 4524, 573 checks) |

Fewer tokens or longer runs to match lose less where proposals are wrong and still lose: with
runs of 3 tokens only, the story has 5 checks in 1278 steps and is at 0.90 times, which is
the steps not sent ahead. More draft tokens gain 7 % on the text to repeat and lose more on
the story (0.37 times).

Tests: the workspace's tests pass on this machine, the 16 of `tests/speculative.rs` among
them.

What this says. The mechanism does what it is for where the next tokens can be known: a text
repeated comes 3.3 times as fast. With the defaults measured here it is slower on everything
else, for the request and for every other request of the server: prompt lookup halves the
benchmark's own decode line and takes 8 clients from 178 to 64 tok/s, because it proposes 10
tokens wherever two tokens repeat and keeps doing so when none is accepted; this draft model
is too slow beside the model to pay under 76 % of its tokens accepted. And free text with
proposals is not the text without them, at places where two tokens score within a step of
bfloat16. So the options stay off, nothing in `examples/serve` chooses them, and a caller who
turns one on should know that its output repeats its input. What would change the picture is
not done: a number of proposed tokens that follows how many were accepted (design.md, 9c,
left out), and a cheaper step with proposed tokens (see the open questions).

Files: [`speculative/`](bench/speculative/). `round-<round>-<server>.json` (`off`, `lookup`,
`draft`), each with its command, its counts and workload 6's answers; `gate-first.json` (the
gate against the server without proposals), `gate-mlx-lm.json` (against mlx-lm, with its
scores), `gate-stories.json` and `gate-stories-serve.json` (the five stories, against mlx-lm
and against the server without proposals), `gate-draft-alone.json` (the draft checkpoint,
serve against mlx-lm), `more-*.json`, `holds.txt`.

```sh
mlx-rt-serve --model <dir> --port <port> --prompt-lookup on                    # up to 10 tokens, runs of 3
mlx-rt-serve --model <dir> --port <port> --draft-model <dir of Qwen3.5-0.8B-4bit>   # up to 3 tokens; pull request #77 only
python tools/bench/bench.py run --server serve-lookup --model <dir> --out res --workloads 1,6,3 \
   --command 'target/size/mlx-rt-serve --model {model} --port {port} --prompt-lookup on'
python tools/bench/bench.py gate --stories --model <dir> --out res-gate --server mlx-lm --server serve --server serve-lookup \
   --command 'serve=target/size/mlx-rt-serve --model {model} --port {port}' \
   --command 'serve-lookup=target/size/mlx-rt-serve --model {model} --port {port} --prompt-lookup on'
```

## One client after the fourth memory pass

The [fourth pass](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences)
(merged as 0c45583) measured equal rates in its own rounds. One run of SiliconBench's chat split
at concurrency 1 ([bench-siliconbench.md](bench-siliconbench.md)) on a busy machine read main at
0c45583 about 12 % slower in decode rate than f4cce45, the commit before it, where concurrency 8
and 16 were within 2 %. Measured again on a quiet machine, the two are level: 0c45583 is not
slower for one client.

**How it was measured.** Apple M3 Ultra 256 GB, macOS 26.4.1, Low Power Mode off. Both commits
built the same way: the `size` profile of `examples/serve`, Rust 1.97.1, Xcode 26.5, on the
prebuilt core (the release workflow's archive without Core ML; its digest of `patches/`,
`runtime/` and the build script is the same for both commits, which change none of them). The
archive carries MLX's CPU backend and is built for macOS 14.0, so both builds have the backend
(`--features cpu`) and that target, where the fourth pass built MLX from source. The two builds
differ only in their own sources. Leaving the backend out measured nothing on the Apple M6
([Without MLX's CPU backend,
again](#without-mlxs-cpu-backend-again-no-gap-when-the-builds-alternate)); the target decides
whether MLX builds kernels for the GPU's neural accelerators, M5 and later ([The deployment
target](#the-deployment-target)), which the M3 Ultra does not have. Qwen3.5-9B-4bit. In each round,
`bench.py`'s workload 1 (a 512-token prompt and 256 tokens out, five times: decode; a 4096-token
prompt, five times: prefill) in a server of its own for each build, then SiliconBench's chat split
at concurrency 1 (`benchmark.py` at 58cc538 unmodified, 3 warm-ups and 100 requests, a fresh server
for each build), the builds in turns: f4cce45 first in round 1, 0c45583 first in round 2
([`c1-0c45583/run.sh`](bench/c1-0c45583/run.sh)). Both rounds in one session, 06:47 to 07:01,
nothing else of this work running. The one-minute load average was 4.76 at the
start (the system's media analysis and indexing were busy then, about two cores, during
f4cce45's first workload 1) and 1.4 to 2.6 at every later run's start; the load averages and the
busiest processes are recorded at the start and end of every run and every 5 s
(`holds.txt`, `load-r1.txt`, `load-r2.txt`).

Workload 1 (decode: the median of five runs, and the runs; prefill: the median of five):

| Round, build (place in the round) | decode, tok/s | the five runs | prefill of 4096 tokens, tok/s |
|---|---:|---|---:|
| 1, f4cce45 (1st) | 117.23 | 117.4, 117.3, 117.2, 117.2, 117.2 | 1180 |
| 1, 0c45583 (2nd) | 118.06 | 118.2, 118.1, 118.1, 117.4, 117.2 | 1179 |
| 2, 0c45583 (1st) | 117.92 | 117.9, 118.0, 118.2, 117.7, 117.5 | 1178 |
| 2, f4cce45 (2nd) | 117.06 | 117.0, 117.1, 117.1, 117.1, 117.0 | 1179 |

SiliconBench's chat split at concurrency 1 (`benchmark.py`'s figures: "throughput" is the
decode rate of a request, its tokens after the first over the time after its first text,
aggregated over the 100; none failed):

| Round, build (place) | decode, tok/s | decode, p50 | TTFT avg, ms | TTFT p50, ms | TTFT p99, ms | output, tok/s | ITL avg, ms | latency p50, s | wall, s | peak footprint, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1, f4cce45 (3rd) | 116.8 | 115.8 | 805.3 | 460.8 | 2974.2 | 57.1 | 8.56 | 1.00 | 156.8 | 8.17 |
| 1, 0c45583 (4th) | 117.1 | 116.0 | 803.5 | 460.7 | 2973.7 | 57.1 | 8.54 | 1.00 | 156.1 | 7.92 |
| 2, 0c45583 (3rd) | 117.1 | 116.0 | 803.8 | 460.5 | 2974.3 | 57.2 | 8.54 | 1.00 | 156.5 | 8.04 |
| 2, f4cce45 (4th) | 116.9 | 115.9 | 803.5 | 460.8 | 2972.0 | 57.2 | 8.55 | 1.00 | 156.6 | 8.17 |

(The peak is the kernel's maximum of the server's footprint since it started, read before it was
stopped. The script's warning about tokens bundled in a delta, 16 of 100 requests in every run, is
the one explained in [bench-siliconbench.md](bench-siliconbench.md).)

- Workload 1's decode: 0c45583 117.92 and 118.06 tok/s against f4cce45's 117.06 and 117.23, in
  both places; over the ten runs of each, 117.98 against 117.12 (0c45583's slowest run, 117.2, is
  f4cce45's median). 0.7 % faster, not slower. Prefill alike (1178 to 1180 tok/s).
- SiliconBench chat at 1: 117.1 and 117.1 tok/s against 116.8 and 116.9; first tokens, output
  rate, time between tokens, latency and wall time within 0.5 %. The same as #75's run of this
  split at f0b465a (117.1 tok/s, 805.6 ms), before the fourth pass.

So the 12 % of the earlier run is not in the code: in a run on a busy machine one client's
decode rate, about 8.5 ms a token here, is the first to show what else the GPU and the CPU are
doing, where at 8 and 16 clients a step's own work is larger. Nothing to look for among the
pass's changes.

Files: [`bench/c1-0c45583/`](bench/c1-0c45583/): `r<round>-<commit>-w1/serve.json`, workload 1;
`sb/r<round>-<commit>_chat_c1*`, SiliconBench's result, outputs, log and footprint (with the
server's counters, `--stats`); `holds.txt` and `load-r<round>.txt`.

## The prefix cache's share on a large machine

On the Apple M3 Ultra 256 GB the memory budget is the working set the GPU recommends, 222.7 GiB,
and the prefix cache's default share of it a 32nd, 6.96 GiB (shown as 7.0 by the server). The
[fourth pass](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences) measured
`--prefix-cache 2` there on workloads 1 to 4 (the peak at 8 clients 1.66 GiB lower, the same
rates) and sixteen conversations taken one at a time (none resumed at either), and proposed a
default bounded at 2 GiB. This section measures what the larger share buys before deciding.

**What is kept, and what bounds it** (read from `crates/mlx-rt/src/serve/batcher.rs`,
`blocks.rs`, `disk.rs` and `examples/serve/src/main.rs` at 0c45583):

- A request's full blocks are named by their tokens and their parent. When it ends, its blocks
  are released last first and stay in the pools as cached blocks, in order of release; a later
  request that starts with the same tokens takes them. For a model with state (Qwen3.5's gated
  delta layers) a prefix can be resumed only where a snapshot of the state was kept: inside a
  prompt every 16 blocks (`--snapshot-every`, 512 tokens), at the last full block of every prompt,
  and while decoding at every block end, where each replaces the request's previous one, so that
  one stays: the last block end of its answer. A snapshot goes with the named block it ends.
- `--prefix-cache` (`BatcherOptions::cache_limit`) bounds the bytes of the cached blocks and of
  every snapshot, those of running requests' blocks included. After every step, and before a step
  that makes snapshots, what is over it goes: the least recently released cached blocks first,
  each with its snapshot (a cached prefix is shortened from its end); when no cached block is
  left, the least recently made or used snapshots, of running requests too (their blocks stay).
- The pools are not made larger for what is kept. A request takes a free block, else the least
  recently released cached one (which loses its name and its snapshot); the pools grow, by a
  quarter, only when every block is held by a running request; they start at 256 blocks (8,192
  tokens) and an idle batcher makes them smaller, down to the blocks held or cached. So the
  blocks kept are at most what the pools hold beyond the running requests' blocks: room left by
  the most blocks ever held at once.
- The budget gives cached memory back when its total is over its limit; at 222.7 GiB it binds
  nothing here.
- `--snapshot-cache` (a bound on the snapshots alone) is off by default.
- The disk tier (`--disk-cache <dir>`) is off by default. With it, blocks and snapshots that leave
  memory, for the limit, for the budget, or taken by a request when no free block is left, are
  written to files by a thread of the tier (at most 1 GiB on its way at once; beyond that they are
  dropped), up to `--disk-cache-limit` GiB of files (16 by default), the least recently used
  removed first. A request whose prefix reaches further with the files reads back the blocks
  memory lacks, up to the last snapshot it can resume from, and that one snapshot.

**What a cached prefix takes**, Qwen3.5-9B-4bit (from `config.json` and the model's
`ServedLayer::State` shapes; the snapshot's size is the server's own count):

| | Bytes |
|---|---:|
| Keys and values of one token: 8 attention layers × 4 key-value heads × 256 × 2 × bfloat16 | 32 KiB |
| One block of 32 tokens | 1 MiB |
| One snapshot: 24 gated delta layers × (a state of 32 × 128 × 128 and the convolution's 3 × 8192 inputs, float32) | 50.25 MiB |
| A prompt's prefix, per token, with a snapshot every 512 tokens | 132.5 KiB |
| And per request: the snapshot at its prompt's end and at its answer's last block end | 100.5 MiB |

A snapshot is the keys and values of 1,608 tokens: three quarters of what a prefix keeps is
snapshots. A share of 2 GiB holds about 15,800 tokens of prompts' prefixes, 4 GiB 31,600, the
default about 55,000; the two snapshots of each request take more again.

**How it was measured.** Apple M3 Ultra 256 GB, macOS 26.4.1, Low Power Mode off; main at
0c45583 built as in [One client after the fourth memory pass](#one-client-after-the-fourth-memory-pass);
Qwen3.5-9B-4bit; a fresh server for every run, so that what it keeps comes only from the run.
Five settings: `--prefix-cache 2`, `--prefix-cache 4`, the default (6.96 GiB), `--prefix-cache 2`
with the disk tier on (`--disk-cache <dir> --disk-cache-limit 6`, an empty directory for each
run, removed after it), and `--prefix-cache off` (no limit: what the pools alone bound) in the
first round only. The disk tier's files were limited to 6 GiB, not its default 16, to keep the
files of a run small; what 16 GiB would do is not measured. Two rounds, the
settings of each workload in the order above in round 1 and the reverse in round 2
([`prefix-share/run.sh`](bench/prefix-share/run.sh)). The load averages and the busiest processes
are recorded at the start and end of every run and every 5 s (`holds.txt`, `load-r<round>.txt`).

The synthetic workloads ([`tools/bench/prefix_share.py`](../tools/bench/prefix_share.py), new;
text from `bench.py`'s word list, 64 tokens out per request with `ignore_eos`, temperature 0):

- **16 conversations** (`conversations`): each with a history of 1024 tokens of its own, then three
  turns of 64 user tokens, 16 clients; turn 1 of every conversation, then turn 2 of every one,
  then turn 3. Every later turn sends the whole conversation again. Unbounded, the server keeps
  6.28 GiB of snapshots for them (128: eight a conversation) and 600 cached blocks: between 2 GiB
  and the default.
- **16 long conversations**: histories of 3072 tokens, two turns: 7.85 GiB of snapshots
  unbounded, more than the default.
- **32 conversations**: histories of 768 tokens, two turns, 16 clients: more conversations than
  sequences run at once, so that turn 1 of the second sixteen runs while the first sixteen wait
  for turn 2.
- **Agent-like sessions** (`agent`): 16 sessions, 8 clients starting 2 s apart; every session
  starts with the same system text of 4096 tokens and a task of 64 tokens of its own, then four
  requests that each add the answer and a tool's output of 1024 tokens of its own: 8.0 GiB of
  snapshots unbounded.

And SiliconBench's agent split ([bench-siliconbench.md](bench-siliconbench.md): 100 recorded
agent conversations, 461,760 prompt tokens) at concurrency 8 and 16, `benchmark.py` unmodified as
above; the server's counters are read after its warm-ups (`siliconbench.py --stats`, new). Counted
in characters of the messages, 60 of the 100 begin with the equivalent of at least 512 tokens of
an earlier request's messages, about 51 % of all prompt tokens: the most any cache could find; 34
different first messages, the most common one the first message of 24 requests.

Measured for every request of the synthetic workloads: the prompt tokens the server read from
its cache (`usage.prompt_tokens_details.cached_tokens`), the time to first token and the time per
output token; for the run, the output tokens over the wall time, the kernel's peak of the
server's footprint, and the server's counters every 0.25 s. The tables give the later requests
(turns or steps after the first), where the cache can help: the share of their prompt tokens
read from cache, how many resumed at all, TTFT median and p95, TPOT p95. SiliconBench gives no
per-request TTFT or TPOT, so its TTFT is its avg, p50 and p99, its "throughput" the decode rate
of a request; its tokens read from cache are the server's count over the 100 requests.

16 conversations (6.28 GiB of snapshots unbounded):

| Prefix cache | round | later requests: prompt tokens read from cache | resumed | TTFT median, s | TTFT p95, s | TPOT p95, ms | output, tok/s | peak, GiB | snapshots at most, GiB | disk tier, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 GiB | 1 | 66.0% | 23 of 32 | 1.67 | 8.00 | 161 | 82.0 | 9.23 | 1.96 | – |
| 2 GiB | 2 | 65.9% | 23 of 32 | 1.69 | 7.69 | 138 | 84.1 | 9.24 | 1.96 | – |
| 4 GiB | 1 | 87.2% | 30 of 32 | 1.80 | 3.03 | 60 | 109.7 | 11.28 | 3.97 | – |
| 4 GiB | 2 | 86.9% | 30 of 32 | 1.52 | 2.99 | 77 | 108.2 | 11.24 | 3.97 | – |
| 6.96 GiB (default) | 1 | 93.4% | 32 of 32 | 1.53 | 1.66 | 47 | 119.8 | 13.47 | 6.28 | – |
| 6.96 GiB (default) | 2 | 93.4% | 32 of 32 | 1.56 | 1.58 | 28 | 120.7 | 13.31 | 6.28 | – |
| 2 GiB, disk tier on | 1 | 81.1% | 29 of 32 | 1.35 | 4.47 | 78 | 98.8 | 9.89 | 1.96 | 4.91 |
| 2 GiB, disk tier on | 2 | 79.5% | 28 of 32 | 1.38 | 4.74 | 76 | 100.7 | 9.82 | 1.96 | 4.93 |
| off (no limit) | 1 | 93.4% | 32 of 32 | 1.60 | 1.67 | 39 | 117.8 | 13.46 | 6.28 | – |

16 long conversations (7.85 GiB unbounded):

| Prefix cache | round | later requests: prompt tokens read from cache | resumed | TTFT median, s | TTFT p95, s | TPOT p95, ms | output, tok/s | peak, GiB | snapshots at most, GiB | disk tier, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 GiB | 1 | 54.8% | 9 of 16 | 1.72 | 25.25 | 264 | 25.4 | 10.36 | 1.96 | – |
| 2 GiB | 2 | 60.7% | 10 of 16 | 2.07 | 22.13 | 261 | 26.9 | 10.44 | 1.96 | – |
| 4 GiB | 1 | 76.8% | 13 of 16 | 1.47 | 13.12 | 211 | 29.2 | 12.34 | 3.97 | – |
| 4 GiB | 2 | 71.9% | 12 of 16 | 1.78 | 16.56 | 239 | 29.0 | 12.39 | 3.97 | – |
| 6.96 GiB (default) | 1 | 86.3% | 15 of 16 | 1.73 | 8.10 | 142 | 33.8 | 15.24 | 6.92 | – |
| 6.96 GiB (default) | 2 | 86.3% | 15 of 16 | 1.93 | 8.18 | 119 | 32.8 | 15.23 | 6.92 | – |
| 2 GiB, disk tier on | 1 | 60.7% | 10 of 16 | 2.07 | 21.96 | 260 | 26.8 | 11.22 | 1.96 | 5.99 |
| 2 GiB, disk tier on | 2 | 66.5% | 12 of 16 | 1.81 | 20.79 | 290 | 27.2 | 11.30 | 1.96 | 6.00 |
| off (no limit) | 1 | 97.5% | 16 of 16 | 1.64 | 1.64 | 37 | 34.8 | 16.26 | 7.85 | – |

Agent-like sessions (8.0 GiB unbounded):

| Prefix cache | round | later requests: prompt tokens read from cache | resumed | TTFT median, s | TTFT p95, s | TPOT p95, ms | output, tok/s | peak, GiB | snapshots at most, GiB | disk tier, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 GiB | 1 | 71.0% | 61 of 64 | 3.65 | 22.51 | 256 | 32.3 | 9.36 | 1.96 | – |
| 2 GiB | 2 | 70.3% | 62 of 64 | 4.14 | 19.13 | 284 | 31.7 | 9.35 | 1.96 | – |
| 4 GiB | 1 | 80.3% | 64 of 64 | 4.03 | 9.78 | 194 | 43.7 | 11.63 | 3.97 | – |
| 4 GiB | 2 | 80.1% | 64 of 64 | 3.98 | 10.41 | 193 | 43.7 | 11.43 | 3.97 | – |
| 6.96 GiB (default) | 1 | 84.4% | 64 of 64 | 3.29 | 6.56 | 138 | 53.3 | 14.35 | 6.92 | – |
| 6.96 GiB (default) | 2 | 84.8% | 64 of 64 | 2.91 | 8.90 | 144 | 53.8 | 14.34 | 6.92 | – |
| 2 GiB, disk tier on | 1 | 83.3% | 64 of 64 | 2.67 | 4.44 | 158 | 51.9 | 9.60 | 1.96 | 6.00 |
| 2 GiB, disk tier on | 2 | 83.7% | 64 of 64 | 2.85 | 5.58 | 157 | 52.5 | 9.69 | 1.96 | 6.00 |
| off (no limit) | 1 | 84.8% | 64 of 64 | 2.99 | 9.23 | 146 | 53.7 | 15.35 | 8.00 | – |

32 conversations at 16 clients:

| Prefix cache | round | later requests: prompt tokens read from cache | resumed | TTFT median, s | TTFT p95, s | TPOT p95, ms | output, tok/s | peak, GiB | snapshots at most, GiB | disk tier, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 GiB | 1 | 0.0% | 0 of 32 | 16.14 | 16.33 | 27 | 62.8 | 8.98 | 1.96 | – |
| 2 GiB | 2 | 0.0% | 0 of 32 | 15.10 | 15.99 | 27 | 63.9 | 8.94 | 1.96 | – |
| 4 GiB | 1 | 4.5% | 2 of 32 | 14.23 | 15.02 | 163 | 63.5 | 9.70 | 2.94 | – |
| 4 GiB | 2 | 4.5% | 2 of 32 | 13.94 | 15.30 | 36 | 64.7 | 9.77 | 2.94 | – |
| 6.96 GiB (default) | 1 | 4.5% | 2 of 32 | 14.40 | 14.83 | 161 | 63.3 | 9.70 | 2.94 | – |
| 6.96 GiB (default) | 2 | 1.6% | 1 of 32 | 14.48 | 15.35 | 36 | 63.7 | 9.84 | 2.94 | – |
| 2 GiB, disk tier on | 1 | 68.7% | 24 of 32 | 1.92 | 4.97 | 147 | 94.9 | 9.82 | 1.96 | 5.99 |
| 2 GiB, disk tier on | 2 | 68.7% | 24 of 32 | 2.04 | 5.72 | 140 | 91.1 | 9.74 | 1.96 | 5.99 |
| off (no limit) | 1 | 4.5% | 2 of 32 | 14.74 | 14.92 | 72 | 63.4 | 9.75 | 2.94 | – |

SiliconBench's agent split at concurrency 8 ("decode" is the script's "throughput", a request's
tokens after its first over the time after its first text; none failed):

| Prefix cache | round | prompt tokens read from cache | TTFT avg, s | TTFT p50, s | TTFT p99, s | decode, tok/s | output, tok/s | latency p50, s | wall, s | peak, GiB | snapshots at most, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 GiB | 1 | 11.4% | 17.0 | 13.0 | 51.7 | 4.4 | 18.4 | 29.0 | 442 | 9.64 | 1.96 |
| 2 GiB | 2 | 8.4% | 17.6 | 12.8 | 59.9 | 4.3 | 18.1 | 30.3 | 460 | 9.65 | 1.96 |
| 4 GiB | 1 | 18.3% | 14.1 | 9.5 | 51.3 | 4.4 | 19.8 | 27.1 | 409 | 11.63 | 3.97 |
| 4 GiB | 2 | 15.6% | 14.8 | 10.0 | 53.2 | 4.3 | 19.3 | 27.5 | 420 | 11.62 | 3.97 |
| 6.96 GiB (default) | 1 | 19.7% | 14.7 | 10.6 | 54.8 | 4.6 | 20.1 | 29.0 | 408 | 13.50 | 5.64 |
| 6.96 GiB (default) | 2 | 18.5% | 14.2 | 9.8 | 52.1 | 4.5 | 20.1 | 26.5 | 406 | 13.35 | 5.69 |
| 2 GiB, disk tier on | 1 | 23.0% | 12.1 | 8.9 | 47.4 | 4.4 | 21.6 | 24.7 | 388 | 10.33 | 1.96 |
| 2 GiB, disk tier on | 2 | 24.5% | 12.1 | 9.0 | 45.3 | 4.5 | 21.6 | 25.0 | 378 | 10.39 | 1.96 |

At concurrency 16:

| Prefix cache | round | prompt tokens read from cache | TTFT avg, s | TTFT p50, s | TTFT p99, s | decode, tok/s | output, tok/s | latency p50, s | wall, s | peak, GiB | snapshots at most, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 GiB | 1 | 5.3% | 60.0 | 54.7 | 161.2 | 3.4 | 15.5 | 84.8 | 531 | 11.83 | 1.96 |
| 4 GiB | 1 | 9.6% | 56.0 | 50.1 | 168.3 | 3.5 | 16.3 | 76.0 | 505 | 13.17 | 3.97 |
| 4 GiB | 2 | 9.5% | 57.2 | 50.0 | 173.6 | 3.5 | 16.0 | 81.3 | 514 | 13.50 | 3.97 |
| 6.96 GiB (default) | 1 | 16.0% | 50.7 | 44.9 | 163.6 | 3.5 | 17.0 | 72.4 | 471 | 16.56 | 6.77 |
| 6.96 GiB (default) | 2 | 20.6% | 48.5 | 37.8 | 163.7 | 3.5 | 17.8 | 69.8 | 451 | 16.63 | 6.87 |
| 2 GiB, disk tier on | 1 | 24.6% | 43.9 | 33.5 | 163.5 | 3.6 | 19.5 | 65.2 | 427 | 12.63 | 1.96 |
| 2 GiB, disk tier on | 2 | 26.0% | 44.4 | 33.4 | 168.6 | 3.6 | 18.4 | 61.7 | 422 | 12.50 | 1.96 |

(The peaks of the synthetic workloads are the kernel's maximum over the run; SiliconBench's the
server's maximum since it started. The pools grew to the same size at every setting of a
synthetic workload, 800 blocks (784 once), 1984, 1264 and 640, and of SiliconBench's split at 8,
1584; at 16, 3104 at 2 GiB and the default and 2480 at 4 GiB. What a larger share adds to the
peak is snapshots.) The TTFT median of the conversations hardly moves, as the
16 later turns arrive together and the median one waits for the others' prompts either way; the
p95 is where a turn read again from its start shows.

- **The share decides, while the pools have room.** 16 conversations whose snapshots need 6.28
  GiB all resume at the default (93.4 % of their later turns' prompt tokens read from cache, the
  same as with no limit); at 4 GiB 87 % (30 of 32 resume), at 2 GiB 66 % (23 of 32). The turns
  that do not resume read their 1,234 or 1,371 tokens again, and the p95 of the first token goes from
  1.6 s to 3.0 and 7.7 to 8.0 s, the output rate from 120 tok/s to 108 to 110 and 82 to 84.
  The long conversations, which need more than the default, resume 15 of 16 at it (86.3 %),
  12 or 13 at 4 GiB, 9 or 10 at 2 GiB (55 to 61 %), with no limit 16 (97.5 %); TTFT p95 8.1 s,
  13 to 17 s and 22 to 25 s against 1.6 s. The agent-like sessions read 84 to 85 % from cache
  at the default and with no limit, 80 % at 4 GiB, 70 to 71 % at 2 GiB; TTFT p95 6.6 to 8.9 s,
  10 s and 19 to 22.5 s; output 53 to 54, 44 and 32 tok/s.
- **Beyond the pools' room no share helps.** The 32 conversations resume none to two of 32 at
  every share and with no limit (at most 4.5 %): the pools grow only when every block is held, so
  the turns 1 of the second sixteen take the first sixteen's cached blocks, and their snapshots
  with them, before those come back. The first token then waits 14 to 16 s (median).
- **The disk tier keeps what memory lets go.** With 2 GiB in memory and the tier on, the 32
  conversations read 68.7 % from cache (24 of 32 resume; TTFT median 1.9 to 2.0 s, output 91 to
  95 tok/s against 63 to 65); the 16 conversations 80 to 81 %, the agent-like sessions 83.5 %
  (the default's 84.6, with a lower TTFT p95, 4.4 to 5.6 s), at a peak 0.2 to 0.9 GiB above
  2 GiB's. The long conversations need more than its 6 GiB of files here: 61 to 67 %, and in
  round 1 it read nothing back, as the conversations that come back first were the first
  written, so the least recently used and the first removed.
- **SiliconBench's agent split** reads little from any cache in memory: of the 51 % its prompts
  share with earlier ones, most is shared with requests far back (17 requests apart at the median,
  52 at the 90th percentile, counted in its order), whose blocks the pools have given to other
  requests by then; at concurrency 8 the default's limit was not reached (5.6 to 5.7 GiB of
  snapshots at most). At concurrency 8 the default reads 18.5 to 19.7 % of its prompt tokens
  from cache, 4 GiB 15.6 to 18.3 %, 2 GiB 8.4 to 11.4 %, 2 GiB with the disk tier 23.0 to
  24.5 %; wall time 406 to 408 s, 409 to 420 s, 442 to 460 s and 378 to 388 s. At 16: 16.0 to
  20.6 %, 9.5 %, 5.3 % (one round: the second run at 2 GiB was not made) and 24.6 to 26.0 %;
  wall time 451 to 471 s, 505 to 514 s, 531 s and 422 to 427 s; TTFT avg 48.5 to 50.7 s, 56 to
  57 s, 60 s and 44 s.
- **What the share costs.** When a workload fills it, the peak rises by about the share: the
  default's peak is 3.9 to 5.0 GiB above 2 GiB's (13.3 to 16.6 GiB against 9.2 to 11.8), 4 GiB's
  1.9 to 3.4 GiB below the default's. A workload that keeps less costs less: 1.66 GiB at workloads
  1 to 4's peak at 8 clients ([fourth pass](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences)).
  The budget, 222.7 GiB, bound nothing in any run.

**Kept: the default stays a 32nd of the budget, not bounded at 2 GiB.** What
each choice costs on this machine:

- *A 32nd (6.96 GiB), as now:* up to 5 GiB more at the peak than 2 GiB when a workload fills it,
  2 % of the budget; nothing when it does not.
- *Bounded at 2 GiB:* 3.9 to 5.0 GiB less at the peak of such workloads, for a sixth to a third
  fewer of the prompt tokens read from cache (conversations 66 % against 93 %; long ones 55 to
  61 % against 86 %; sessions 70 to 71 % against 84 to 85 %), a TTFT p95 2.1 to 5 times as long,
  20 to 40 % less output rate, and on SiliconBench's agent split 8 to 18 % more wall time (442 to 460 s
  against 406 to 408 at 8; 531 against 451 to 471 at 16).
- *Bounded at 4 GiB:* 1.9 to 3.4 GiB less at the peak, for 4 to 14 points of the prompt tokens
  read from cache and a TTFT p95 1.1 to 2 times the default's; SiliconBench at 16 7 to 14 % more
  wall time.
- *Relative to something else:* what was kept here followed the model's snapshot (50.25 MiB, the
  keys and values of 1,608 tokens), the snapshots a conversation keeps (eight for one of 1,100 to
  1,400 tokens: one every 512 prompt tokens, one at each prompt's end, one at each answer's last
  block end) and the conversations the pools have room for; not the machine's memory. 16
  conversations or sessions of 1,200 to 8,600 tokens needed 6.3 to 8.0 GiB of snapshots, near
  the 32nd here by coincidence. A share sized from the model's snapshot bytes and the sequences
  run at once (eight snapshots for each of 16 sequences is 6.3 GiB for this model) would follow
  that need on any machine, under the 32nd where the budget is small (the Apple M6 32 GB keeps
  0.78 GiB); it is not measured here.
- *The disk tier* (off by default) recovers most of what 2 GiB loses for these workloads, and the
  32 conversations that no share helps, at the 2 GiB peak; it writes up to its limit to disk
  (16 GiB by default; 6 GiB measured here). Turning it on by default is a separate decision, not
  made here.

Other processes (a virtual machine, compilers, the system's indexing) used more than two cores
during parts of seven of SiliconBench's runs (named in `holds.txt` and the load files); the two
rounds of a setting agree within 5 % in wall time, and none is left out.

Not measured: the second round of SiliconBench's split at 16 with 2 GiB (stopped before it ran);
the disk tier at its default limit of 16 GiB, or with the default share; models
other than Qwen3.5-9B-4bit, more than 16 clients, and any other machine; SiliconBench's agent
split with no limit; a share sized from the sequences as above.

Files: [`bench/prefix-share/`](bench/prefix-share/): `r<round>-<workload>-<setting>.json` and
`.log` (the run and the server's log; `P2`, `P4`, `P7` the default, `P2D` 2 GiB with the disk
tier, `Poff` no limit; `conv16`, `conv16L`, `conv32` and `agent`), `sb/r<round>-<setting>_agent_c<8|16>*`
(SiliconBench's result, outputs, log, and footprint with the server's counters), `holds.txt` and
`load-r<round>.txt`, `run.sh`. The first round's `kept_bytes` in the counters overstates a block
(the pools' bytes over their blocks counted the running requests' state slots too; fixed before
round 2); the server's own counters are as it reported them.

## The disk tier at its defaults, on a 16 GB machine

The prefix cache's disk tier (`--disk-cache <dir>`) is off by default; its default limit is 16 GiB
of files. [The prefix cache's share on a large machine](#the-prefix-caches-share-on-a-large-machine)
measured it only with a 6 GiB limit and a 2 GiB share in memory on the Apple M3 Ultra 256 GB. This
section measures it where memory is short: on an Apple M2 16 GB the default share in memory, a 32nd
of the memory budget, is 0.37 GiB: seven of Qwen3.5-9B's snapshots (50.25 MiB each). The default
share with the tier off against the tier on at its default limit, to decide whether it should be on
by default.

**What the tier writes, when, where, and what it reads back** (read from
`crates/mlx-rt/src/serve/disk.rs`, `batcher.rs` and `examples/serve/src/main.rs` at 6bc95f8):

- *Where:* only where `--disk-cache` names a directory (`BatcherOptions::disk` in the library);
  there is no default directory. The files are made with the process's default permissions, so
  whoever can read the directory can read what the server kept of the prompts (their keys and
  values, and the snapshots' state), and they stay after the server ends.
- *What:* two files per block at most, `<name>.block.safetensors` with its keys and values (for
  Qwen3.5-9B 1 MiB and a header of about 1.3 KiB) and `<name>.snapshot.safetensors` with the state
  of the gated delta layers at its end when one was kept (50.25 MiB), each with the model's
  fingerprint and a checksum. Written to a `.partial` file and renamed; not synced to the disk.
- *When:* whenever a block or a snapshot leaves memory: given back for `--prefix-cache` (cached
  blocks, the least recently released first, with their snapshots, and then the snapshots of running
  requests, which count against it too), for `--snapshot-cache` or the memory budget; and the oldest
  cached blocks (at least 8) whenever a request is about to take one because no block is free. The
  worker gathers the blocks out of the pools on the GPU in the step that lets them go
  (`spill_micros`), and a thread of the tier checksums and writes them; at most 1 GiB is on its way
  at once (counted in the budget), and what leaves memory beyond that is dropped (`unspilled`). Over
  the limit the least recently written or read files are removed, a block's snapshot with it. When
  the server is stopped (SIGTERM or SIGINT) it ends at once (`_exit`): what is in memory is not
  written, and a file half written is removed when the tier is opened next.
- *Read back:* when a request is admitted, once: if the files make its resumable prefix longer than
  memory does, the blocks memory lacks up to the last block with a snapshot (in memory or in a
  file), and that one snapshot, on the tier's thread while the request waits; then it resumes as
  from memory. At start the tier indexes the directory's files by their names and times (it reads
  none of them) and removes `.partial` files; the limit is applied at the next write.

**How it was measured.** Apple M2 16 GB, macOS 26.4.1, Low Power Mode off: a test machine with a
desktop session and programs of its own running, no other measurements on it. The memory budget is
the working set the GPU recommends, 11.8 GiB; the prefix cache's default share 0.37 GiB (shown as
0.4 by the server). main at 6bc95f8 built as in [One client after the fourth memory
pass](#one-client-after-the-fourth-memory-pass) (the `size` profile of `examples/serve`, Rust
1.97.1, the prebuilt core without Core ML, so `--features cpu` and macOS 14.0) on the Apple M3 Ultra
and copied over. Qwen3.5-9B-4bit (`mlx-community/Qwen3.5-9B-4bit` at 8b2b98c, the same files as the
earlier sections). A fresh server for every run. The settings:

- `T0`: the defaults (the prefix cache 0.37 GiB, no disk tier).
- `T16`: the defaults with `--disk-cache <dir>`, at the tier's default limit of 16 GiB, in an empty
  directory on the internal SSD for each run, removed after it.
- `T16X`: `T16` with this change's fix below (the same build otherwise).
- `T16F`: `T16` in the directory one `T16` run of SiliconBench left, kept: a server started again on
  its files.

Three rounds ([`disk-tier-default/run.sh`](bench/disk-tier-default/run.sh)): in each workload `T0`
then `T16` in round 1; `T16X`, `T16`, `T0` in round 2 (bench.py's workloads `T16`, `T0`); `T16` then
`T16X` in round 3 (not bench.py's workloads). Before every run the script waited until no other
program took more than half a core; the load averages, swap, the pages swapped in and out and the
memory pressure level are recorded at the start and end of every run, and all but the pages every 5
s (`holds.txt`, `load-r<round>.txt`); the server's reads and writes of the disk (`proc_pid_rusage`:
`ri_diskio_bytesread`, `ri_diskio_byteswritten`, and `ri_logical_writes` for what it wrote to files)
and the tier's counters around every workload.

The workloads are those of the earlier section scaled down to what this machine reads in minutes: it
reads a prompt at about 136 tokens a second and decodes one stream at 19 (workload 1 below), about
an eighth of the Apple M3 Ultra, and its budget leaves about 5 GiB beside the weights. What was
changed, and why:

- **8 conversations** (`conv8`, for the earlier section's 16): histories of 1024 tokens, three turns
  of 64 user tokens, 8 clients. Unbounded, they keep about 3.1 GiB of snapshots (eight a
  conversation), eight times the share.
- **8 long conversations** (`conv8L`, for 16 of 3072 tokens): histories of 2048, two turns, 8
  clients.
- **16 conversations at 8 clients** (`conv16`, for 32 at 16): histories of 768, two turns: more
  conversations than clients, so that turn 1 of the second eight runs while the first eight wait for
  turn 2.
- **Agent-like sessions** (`agent`, for 16 sessions at 8 clients after a system text of 4096 tokens
  with four tool outputs of 1024): 8 sessions, 4 clients 2 s apart, a system text of 2048 tokens,
  three tool outputs of 512 tokens each.
- **SiliconBench's agent split** at concurrency 2, its first 20 requests (`benchmark.py --requests
  20`; 3 warm-ups, as before), for the 100 at 8 and 16: at 8 and 16 on this machine a request would
  wait longer than the script's limit of 300 s, and the 100 requests would take more than an hour a
  run. 111,853 prompt tokens, 5,600 a request on average. Counted in characters (a common start of
  at least 2,048 characters, about 512 tokens), 12 of the 20 begin with an earlier request's
  messages, 40 % of their characters; counting the three warm-ups, which are the first three
  requests again, 15 of the 20 and 56 %: the most any cache could find. `benchmark.py` is
  unmodified; this machine's Python is 3.9, which evaluates its annotation `int | None`, so it is
  run through [`future.py`](bench/disk-tier-default/future.py), which compiles it with `from
  __future__ import annotations`.
- **bench.py's workloads 1, 3, 6 and 9** in one server, three runs each where the other sections ran
  five.

**A request that comes while its prefix is on its way to the disk does not find it** (fixed in this
change, measured beside main as `T16X`). A request looks for its prefix in the files once, when it
is admitted, by the tier's index; what is still on its way there (gathered, not written yet) is not
in the index, so the request reads its whole prompt again, and is not looked up a second time. With
0.37 GiB in memory, a conversation's blocks and snapshots leave memory as its turn ends, and its
next turn comes at once: in every round of `conv8`, 3 of the 8 second turns and 1 or 2 of the 8
third turns read their prompts again (cached 0) though their files were written a moment later, and
in `conv8L` 4 of the 8 second turns; in `conv16` at 8 clients, whose second turns come after eight
other first turns, all 16 resumed. A test on main with the tier's writes held back
(`BlockCodec::seal` waiting on a gate) finds 0 of the 40 tokens on their way; with the change, 40
(and 32 with state: up to the snapshot at the end of the fourth block). The change counts what is on
its way to the tier as in its files (`restorable_prefix`): the tier's thread takes its jobs in the
order they were sent, so the read sent for the request runs after those writes.

Measured for every request and run as in the earlier section: the later requests are the turns or
steps after the first; SiliconBench's counters are read after its warm-ups, and its "decode" is the
script's "throughput". The peaks are the kernel's maximum of the server's footprint over the run
(SiliconBench's since the server started). "Written to disk" and "read from disk" are what the
kernel counted for the server's process (`ri_diskio_*`; SiliconBench's after its warm-ups; reads the
file cache answered are not in it), "read back" the bytes of the tier's files the tier read, "files
at the end" the bytes of its files when the run ended. The worker's time sending is its time
gathering blocks and snapshots to send to the tier, in all and in its longest step (since the server
started). Swap stayed at 251 MiB used in every run, the memory pressure level was 1 (normal) at
every start, end and 5 s sample, and no run swapped out a page; 0 to 94 pages (of 16 KiB) were
swapped in during a run, with the tier off as well as on.

8 conversations (`conv8`):

| Disk tier | round | later requests: prompt tokens read from cache | resumed | TTFT median, s | TTFT p95, s | TPOT p95, ms | output, tok/s | wall, s | peak, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off (default) | 1 | 28.9% | 5 of 16 | 47.91 | 53.93 | 781 | 7.0 | 221 | 6.31 |
| off (default) | 2 | 28.9% | 5 of 16 | 53.88 | 69.46 | 1011 | 7.3 | 211 | 6.39 |
| on, 16 GiB | 1 | 63.0% | 11 of 16 | 13.46 | 41.81 | 507 | 9.4 | 163 | 6.73 |
| on, 16 GiB | 2 | 69.6% | 12 of 16 | 7.59 | 41.48 | 594 | 10.4 | 148 | 6.77 |
| on, 16 GiB | 3 | 69.6% | 12 of 16 | 7.58 | 35.90 | 506 | 10.8 | 143 | 6.84 |
| on, 16 GiB, with the fix | 2 | 93.4% | 16 of 16 | 6.30 | 6.46 | 98 | 15.2 | 101 | 6.99 |
| on, 16 GiB, with the fix | 3 | 93.4% | 16 of 16 | 6.30 | 6.45 | 98 | 15.1 | 102 | 7.00 |

| Disk tier | round | written to disk, GiB | read from disk, GiB | sent: blocks / snapshots | dropped unwritten | blocks read back | read back, GiB | files at the end, GiB | worker's time sending, s / ms at most | swap, MiB | swapped in / out, pages | first token after start, s | stop, s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off (default) | 1 | 0.00 | 0.00 | – | – | – | – | – | – | 251 → 251 | 0 / 0 | 2.31 | 0.13 |
| off (default) | 2 | 0.00 | 0.00 | – | – | – | – | – | – | 251 → 251 | 0 / 0 | 2.69 | 0.13 |
| on, 16 GiB | 1 | 3.92 | 0.18 | 340 / 73 | 0 | 76 | 0.37 | 3.92 | 0.6 / 60 | 251 → 251 | 16 / 0 | 2.42 | 0.13 |
| on, 16 GiB | 2 | 3.97 | 0.09 | 341 / 75 | 0 | 116 | 0.41 | 3.96 | 0.7 / 55 | 251 → 251 | 0 / 0 | 2.75 | 0.12 |
| on, 16 GiB | 3 | 3.97 | 0.18 | 341 / 74 | 0 | 117 | 0.41 | 3.97 | 0.6 / 55 | 251 → 251 | 0 / 0 | 2.45 | 0.14 |
| on, 16 GiB, with the fix | 2 | 3.33 | 0.00 | 294 / 65 | 0 | 230 | 0.72 | 3.33 | 0.5 / 56 | 251 → 251 | 0 / 0 | 1.68 | 0.14 |
| on, 16 GiB, with the fix | 3 | 3.23 | 0.00 | 298 / 65 | 0 | 230 | 0.72 | 3.22 | 0.5 / 55 | 251 → 251 | 0 / 0 | 2.94 | 0.12 |

8 long conversations (`conv8L`):

| Disk tier | round | later requests: prompt tokens read from cache | resumed | TTFT median, s | TTFT p95, s | TPOT p95, ms | output, tok/s | wall, s | peak, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off (default) | 1 | 24.1% | 2 of 8 | 119.80 | 119.80 | 1151 | 3.8 | 269 | 6.63 |
| off (default) | 2 | 24.1% | 2 of 8 | 117.54 | 117.55 | 1116 | 3.8 | 267 | 6.63 |
| on, 16 GiB | 1 | 47.8% | 4 of 8 | 43.39 | 79.10 | 1036 | 4.5 | 228 | 7.08 |
| on, 16 GiB | 2 | 47.8% | 4 of 8 | 43.37 | 79.06 | 1036 | 4.4 | 234 | 7.08 |
| on, 16 GiB | 3 | 47.8% | 4 of 8 | 46.18 | 84.69 | 1125 | 4.4 | 234 | 7.12 |
| on, 16 GiB, with the fix | 2 | 96.4% | 8 of 8 | 6.28 | 6.28 | 105 | 6.4 | 162 | 7.40 |
| on, 16 GiB, with the fix | 3 | 96.4% | 8 of 8 | 6.52 | 6.52 | 159 | 6.6 | 156 | 7.34 |

| Disk tier | round | written to disk, GiB | read from disk, GiB | sent: blocks / snapshots | dropped unwritten | blocks read back | read back, GiB | files at the end, GiB | worker's time sending, s / ms at most | swap, MiB | swapped in / out, pages | first token after start, s | stop, s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off (default) | 1 | 0.00 | 0.00 | – | – | – | – | – | – | 251 → 251 | 0 / 0 | 3.10 | 0.15 |
| off (default) | 2 | 0.00 | 0.00 | – | – | – | – | – | – | 251 → 251 | 0 / 0 | 2.61 | 0.13 |
| on, 16 GiB | 1 | 3.70 | 0.05 | 575 / 64 | 0 | 0 | 0.10 | 3.65 | 0.3 / 49 | 251 → 251 | 0 / 0 | 2.76 | 0.12 |
| on, 16 GiB | 2 | 3.61 | 0.00 | 575 / 64 | 0 | 0 | 0.10 | 3.60 | 0.3 / 54 | 251 → 251 | 0 / 0 | 2.86 | 0.12 |
| on, 16 GiB | 3 | 3.50 | 0.05 | 568 / 60 | 0 | 0 | 0.10 | 3.50 | 0.3 / 55 | 251 → 251 | 0 / 0 | 2.75 | 0.12 |
| on, 16 GiB, with the fix | 2 | 3.44 | 0.00 | 510 / 65 | 0 | 273 | 0.56 | 3.39 | 0.4 / 46 | 251 → 251 | 0 / 0 | 1.55 | 0.12 |
| on, 16 GiB, with the fix | 3 | 3.38 | 0.22 | 326 / 62 | 0 | 273 | 0.56 | 3.36 | 0.4 / 44 | 251 → 251 | 0 / 0 | 2.60 | 0.08 |

16 conversations at 8 clients (`conv16`):

| Disk tier | round | later requests: prompt tokens read from cache | resumed | TTFT median, s | TTFT p95, s | TPOT p95, ms | output, tok/s | wall, s | peak, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off (default) | 1 | 0.0% | 0 of 16 | 61.04 | 62.91 | 155 | 8.1 | 254 | 6.20 |
| off (default) | 2 | 0.0% | 0 of 16 | 62.11 | 65.06 | 94 | 8.1 | 253 | 6.20 |
| on, 16 GiB | 1 | 91.6% | 16 of 16 | 5.35 | 6.46 | 166 | 14.5 | 142 | 6.98 |
| on, 16 GiB | 2 | 91.6% | 16 of 16 | 6.38 | 6.45 | 174 | 14.4 | 143 | 6.96 |
| on, 16 GiB | 3 | 91.6% | 16 of 16 | 5.37 | 6.46 | 181 | 13.9 | 148 | 6.93 |
| on, 16 GiB, with the fix | 2 | 91.6% | 16 of 16 | 6.44 | 6.44 | 174 | 14.5 | 142 | 6.98 |
| on, 16 GiB, with the fix | 3 | 91.6% | 16 of 16 | 6.38 | 6.45 | 174 | 14.5 | 142 | 6.98 |

| Disk tier | round | written to disk, GiB | read from disk, GiB | sent: blocks / snapshots | dropped unwritten | blocks read back | read back, GiB | files at the end, GiB | worker's time sending, s / ms at most | swap, MiB | swapped in / out, pages | first token after start, s | stop, s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off (default) | 1 | 0.00 | 0.00 | – | – | – | – | – | – | 251 → 251 | 0 / 0 | 2.38 | 0.12 |
| off (default) | 2 | 0.00 | 0.00 | – | – | – | – | – | – | 251 → 251 | 0 / 0 | 2.54 | 0.15 |
| on, 16 GiB | 1 | 4.56 | 1.22 | 501 / 84 | 0 | 448 | 1.22 | 4.51 | 1.0 / 56 | 251 → 251 | 0 / 0 | 2.60 | 0.12 |
| on, 16 GiB | 2 | 4.52 | 1.23 | 501 / 84 | 0 | 448 | 1.22 | 4.51 | 1.0 / 57 | 251 → 251 | 0 / 0 | 2.95 | 0.12 |
| on, 16 GiB | 3 | 4.65 | 1.23 | 493 / 85 | 0 | 448 | 1.22 | 4.65 | 1.0 / 41 | 251 → 251 | 0 / 0 | 2.51 | 0.08 |
| on, 16 GiB, with the fix | 2 | 4.61 | 1.23 | 501 / 84 | 0 | 448 | 1.22 | 4.56 | 1.0 / 55 | 251 → 251 | 0 / 0 | 2.41 | 0.12 |
| on, 16 GiB, with the fix | 3 | 4.61 | 1.23 | 501 / 84 | 0 | 448 | 1.22 | 4.61 | 1.0 / 56 | 251 → 251 | 0 / 0 | 2.87 | 0.14 |

Agent-like sessions (`agent`):

| Disk tier | round | later requests: prompt tokens read from cache | resumed | TTFT median, s | TTFT p95, s | TPOT p95, ms | output, tok/s | wall, s | peak, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off (default) | 1 | 45.0% | 18 of 24 | 27.38 | 96.05 | 993 | 4.1 | 505 | 6.22 |
| off (default) | 2 | 48.2% | 20 of 24 | 20.18 | 96.08 | 797 | 4.3 | 480 | 6.22 |
| on, 16 GiB | 1 | 79.8% | 24 of 24 | 17.82 | 27.87 | 283 | 8.4 | 245 | 6.26 |
| on, 16 GiB | 2 | 81.4% | 24 of 24 | 14.53 | 21.14 | 290 | 9.0 | 228 | 6.22 |
| on, 16 GiB | 3 | 79.7% | 24 of 24 | 15.46 | 25.57 | 337 | 8.3 | 248 | 6.32 |
| on, 16 GiB, with the fix | 2 | 83.6% | 24 of 24 | 18.29 | 22.52 | 123 | 9.2 | 223 | 6.35 |
| on, 16 GiB, with the fix | 3 | 83.6% | 24 of 24 | 18.29 | 19.81 | 179 | 9.2 | 223 | 6.35 |

| Disk tier | round | written to disk, GiB | read from disk, GiB | sent: blocks / snapshots | dropped unwritten | blocks read back | read back, GiB | files at the end, GiB | worker's time sending, s / ms at most | swap, MiB | swapped in / out, pages | first token after start, s | stop, s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off (default) | 1 | 0.00 | 0.00 | – | – | – | – | – | – | 251 → 251 | 0 / 0 | 2.79 | 0.08 |
| off (default) | 2 | 0.00 | 0.00 | – | – | – | – | – | – | 251 → 251 | 0 / 0 | 1.81 | 0.12 |
| on, 16 GiB | 1 | 4.80 | 0.05 | 414 / 90 | 0 | 4 | 0.45 | 4.77 | 1.2 / 60 | 251 → 251 | 0 / 0 | 2.36 | 0.11 |
| on, 16 GiB | 2 | 4.78 | 0.05 | 372 / 90 | 0 | 10 | 0.55 | 4.78 | 1.2 / 36 | 251 → 251 | 0 / 0 | 2.67 | 0.13 |
| on, 16 GiB | 3 | 4.91 | 0.05 | 408 / 92 | 0 | 2 | 0.44 | 4.91 | 1.3 / 40 | 251 → 251 | 0 / 0 | 2.80 | 0.11 |
| on, 16 GiB, with the fix | 2 | 4.66 | 0.05 | 366 / 90 | 0 | 120 | 0.76 | 4.61 | 0.9 / 44 | 251 → 251 | 0 / 0 | 2.01 | 0.13 |
| on, 16 GiB, with the fix | 3 | 4.68 | 0.05 | 366 / 90 | 0 | 120 | 0.76 | 4.61 | 0.9 / 68 | 251 → 251 | 0 / 0 | 2.15 | 0.14 |

SiliconBench's agent split, its first 20 requests at concurrency 2 (none failed):

| Disk tier | round | prompt tokens read from cache | failed | TTFT avg, s | TTFT p50, s | TTFT p99, s | decode, tok/s | output, tok/s | latency p50, s | wall, s | peak, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off (default) | 1 | 0.0% | 0 of 20 | 60.4 | 60.9 | 116.2 | 2.2 | 1.5 | 91.6 | 931 | 6.27 |
| off (default) | 2 | 0.0% | 0 of 20 | 60.4 | 54.7 | 122.2 | 2.2 | 1.6 | 94.2 | 931 | 6.27 |
| on, 16 GiB | 1 | 40.5% | 0 of 20 | 35.5 | 38.0 | 91.6 | 3.2 | 2.5 | 69.6 | 587 | 6.70 |
| on, 16 GiB | 2 | 40.5% | 0 of 20 | 34.4 | 37.0 | 79.6 | 3.1 | 2.6 | 63.1 | 589 | 6.82 |
| on, 16 GiB | 3 | 40.5% | 0 of 20 | 34.1 | 38.8 | 80.0 | 3.1 | 2.6 | 58.3 | 583 | 6.78 |
| on, 16 GiB, with the fix | 2 | 47.8% | 0 of 20 | 32.0 | 32.4 | 85.8 | 3.7 | 2.8 | 47.5 | 526 | 6.83 |
| on, 16 GiB, with the fix | 3 | 47.8% | 0 of 20 | 32.4 | 30.6 | 86.3 | 3.9 | 2.9 | 47.4 | 526 | 6.92 |
| on, 16 GiB, on the files of the run before | 1 | 91.0% | 0 of 20 | 5.3 | 0.7 | 62.7 | 7.9 | 10.0 | 4.9 | 145 | 6.68 |

| Disk tier | round | written to disk, GiB | read from disk, GiB | sent: blocks / snapshots | dropped unwritten | blocks read back | read back, GiB | files at the end, GiB | worker's time sending, s / ms at most | swap, MiB | swapped in / out, pages | ready after start, s | stop, s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off (default) | 1 | 0.00 | 0.00 | – | – | – | – | – | – | 251 → 251 | 0 / 0 | 2.84 | 0.12 |
| off (default) | 2 | 0.00 | 0.00 | – | – | – | – | – | – | 251 → 251 | 0 / 0 | 3.04 | 0.12 |
| on, 16 GiB | 1 | 8.56 | 1.19 | 1827 / 144 | 0 | 1086 | 1.80 | 10.35 | 1.0 / 36 | 251 → 251 | 64 / 0 | 2.03 | 0.12 |
| on, 16 GiB | 2 | 8.65 | 1.36 | 1767 / 141 | 0 | 1163 | 1.87 | 10.43 | 1.0 / 36 | 251 → 251 | 0 / 0 | 3.24 | 0.12 |
| on, 16 GiB | 3 | 8.65 | 1.36 | 1716 / 142 | 0 | 1163 | 1.87 | 10.43 | 1.1 / 43 | 251 → 251 | 0 / 0 | 2.43 | 0.12 |
| on, 16 GiB, with the fix | 2 | 8.55 | 0.77 | 1765 / 139 | 0 | 1408 | 2.11 | 10.33 | 1.1 / 62 | 251 → 251 | 94 / 0 | 2.47 | 0.12 |
| on, 16 GiB, with the fix | 3 | 8.58 | 0.94 | 1796 / 139 | 0 | 1408 | 2.11 | 10.37 | 1.1 / 37 | 251 → 251 | 4 / 0 | 2.64 | 0.12 |
| on, 16 GiB, on the files of the run before | 1 | 0.45 | 2.40 | 8 / 9 | 0 | 2882 | 3.80 | 10.84 | 0.1 / 31 | 251 → 251 | 0 / 0 | 0.63 | 0.12 |

bench.py's workloads 1, 3, 6 and 9 (medians of three runs; in workload 9 "others" are the clients
beside the one repeating a text), and the tier's counters over each workload:

| Disk tier | round | 1: decode, tok/s | 1: prefill, tok/s | 3: 4 clients, tok/s | 3: 8 clients, tok/s | 3: 8 clients TPOT p95, ms | 3: peak, GiB | 6: copy, tok/s | 6: free, tok/s | 9: 2 clients, others, tok/s | 9: 8 clients, others, tok/s | 9: 8 clients, others' TPOT p95, ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off (default) | 1 | 18.56 | 136.1 | 18.50 | 22.92 | 94 | 6.11 | 18.63 | 18.65 | 6.73 | 20.90 | 99 |
| off (default) | 2 | 18.56 | 136.1 | 19.11 | 23.09 | 94 | 6.13 | 18.66 | 18.70 | 9.34 | 17.97 | 142 |
| on, 16 GiB | 1 | 18.61 | 135.9 | 19.08 | 22.87 | 94 | 6.54 | 18.56 | 18.66 | 9.33 | 21.23 | 114 |
| on, 16 GiB | 2 | 18.61 | 136.0 | 19.08 | 23.25 | 94 | 6.54 | 18.52 | 16.82 | 9.32 | 20.61 | 94 |

| Disk tier | round | written to disk, GiB | read from disk, GiB | sent: blocks / snapshots | dropped unwritten | blocks read back | read back, GiB | files at the end, GiB | worker's time sending, s / ms at most |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| on, 16 GiB, workload 1 | 1 | 1.51 | 0.00 | 314 / 23 | 0 | 0 | 0.00 | 1.51 | 0.1 / 23 |
| on, 16 GiB, workload 3 | 1 | 8.95 | 0.00 | 1749 / 155 | 0 | 0 | 0.00 | 10.46 | 1.5 / 47 |
| on, 16 GiB, workload 6 | 1 | 0.97 | 0.00 | 243 / 9 | 0 | 0 | 0.00 | 11.43 | 0.2 / 47 |
| on, 16 GiB, workload 9 | 1 | 7.92 | 0.00 | 1121 / 139 | 0 | 0 | 0.00 | 15.96 | 1.8 / 58 |
| on, 16 GiB, workload 1 | 2 | 1.51 | 0.00 | 314 / 23 | 0 | 0 | 0.00 | 1.51 | 0.1 / 23 |
| on, 16 GiB, workload 3 | 2 | 8.95 | 0.00 | 1748 / 155 | 0 | 0 | 0.00 | 10.46 | 1.6 / 52 |
| on, 16 GiB, workload 6 | 2 | 0.97 | 0.00 | 243 / 9 | 0 | 0 | 0.00 | 11.43 | 0.2 / 52 |
| on, 16 GiB, workload 9 | 2 | 7.92 | 0.00 | 1121 / 139 | 0 | 0 | 0.00 | 15.96 | 1.7 / 52 |

| Disk tier | round | swap, MiB | swapped in / out, pages | stop, s |
|---|---|---:|---:|---:|
| off (default) | 1 | 251 → 251 | 0 / 0 | 0.15 |
| off (default) | 2 | 251 → 251 | 10 / 0 | 0.13 |
| on, 16 GiB | 1 | 251 → 251 | 14 / 0 | 0.13 |
| on, 16 GiB | 2 | 251 → 251 | 20 / 0 | 0.08 |

Start and stop: the server started three times in a row, each time answering `/v1/models` and giving
one first token, then stopped with SIGTERM; with the tier on, in an empty directory and in the 10.4
GiB SiliconBench's round 1 left (2,216 files and one `.partial`, which it removed):

| Disk tier | round | /v1/models answered, s | first token, s | stop, s |
|---|---|---:|---:|---:|
| off (default) | 1 | 2.95, 0.62, 0.62 | 3.13, 0.89, 0.87 | 0.12, 0.12, 0.12 |
| on, 16 GiB | 1 | 3.06, 0.50, 0.47 | 3.18, 0.64, 0.61 | 0.08, 0.13, 0.13 |
| on, 16 GiB, on the files of the run before | 1 | 0.59, 0.50, 0.52 | 0.85, 0.71, 0.76 | 0.13, 0.12, 0.11 |

The first start after another run takes 1.6 to 3.2 s to its first token in every setting, the next
ones 0.6 to 0.9 s; the tier's index of 2,216 files is not seen in it. From SIGTERM to the end of the
process: 0.08 to 0.15 s in every setting.

- **With the tier on, the later turns resume.** The default share keeps seven snapshots, fewer than
  eight conversations need, and every turn's blocks and snapshots leave memory as it ends. With the
  tier off, 5 of the 16 later turns of the conversations resumed (28.9 % of their prompt tokens read
  from cache), 2 of 8 long ones (24.1 %), none of the 16 conversations at 8 clients, 18 to 20 of the
  24 agent steps (45 to 48 %). With the tier on (main), 11 or 12 of 16 (63 to 70 %), 4 of 8 (47.8
  %), all 16 (91.6 %) and all 24 (80 to 81 %); the median first token of the later turns came after
  7.6 to 13.5 s instead of 48 to 54, 43 to 46 s instead of 118 to 120, 5.4 to 6.4 s instead of 61 to
  62, 14.5 to 17.8 s instead of 20 to 27 (p95 21 to 28 s instead of 96); wall time 143 to 163 s
  against 211 to 221, 228 to 234 against 267 to 269, 142 to 148 against 253 to 254, 228 to 248
  against 480 to 505.
- **With the fix, every turn resumes.** The conversations whose next turns came while their blocks
  were on their way to the files resume all 16 (93.4 %, against 63 to 70 % on main) and all 8 long
  ones (96.4 %, against 47.8 %): TTFT p95 6.5 s against 36 to 42 s and 6.3 to 6.5 s against 79 to 85
  s, wall time 101 to 102 s against 143 to 163 and 156 to 162 s against 228 to 234; the agent steps
  read 83.6 % (80 to 81 % on main), their TPOT p95 123 to 179 ms against 283 to 337, wall time 223 s
  against 228 to 248; the 16 conversations at 8 clients, whose second turns come after the writes,
  are the same. Against the tier off, with the fix: wall time 2.1, 1.7, 1.8 and 2.2 times shorter,
  the median first token of the later turns 7.6 to 8.6, 18 to 19, 9.6 and 1.1 to 1.5 times sooner.
- **SiliconBench's agent split.** Each of its prompts takes more snapshots than the share holds, so
  with the tier off it read nothing from cache, not even the first three requests, which are the
  warm-ups again (0.0 %, both rounds; 931 s). With the tier on 40.5 % (583 to 589 s, TTFT avg 34 to
  35.5 s against 60.4), with the fix 47.8 % (526 s, TTFT avg 32 s); latency p50 58 to 70 s and 47.4
  s against 92 to 94.
- **bench.py's workloads are as fast with the tier on.** Decode 18.61 tok/s against 18.56, prefill
  136.0 against 136.1, 8 clients 22.87 to 23.25 tok/s against 22.92 to 23.09 (TPOT p95 94 ms in all
  four runs), workload 6's copy 18.52 to 18.56 against 18.63 to 18.66, workload 9's others at 8
  clients 20.6 to 21.2 tok/s against 18.0 to 20.9. Single runs of one stream fell to 14 tok/s in
  both settings (workload 6's free text in round 2 with the tier on, one of its three runs at 14.5;
  its copy in round 2 with it off, one at 13.9), as other programs ran (below); workload 9 at 2
  clients swings between 5.6 and 9.3 tok/s from run to run with either. The peak of workload 3 is
  0.41 to 0.43 GiB higher (6.54 against 6.11 to 6.13 GiB). Their prompts never repeat, so the tier
  read nothing back and wrote 19.35 GiB in 20 minutes.
- **What the tier costs while it runs.** *Writes:* 3.2 to 4.9 GiB per run of the conversations and
  sessions, 8.6 GiB for SiliconBench's 20 requests, 19.35 GiB for bench.py's workloads: 0.9 to 2.0
  GiB a minute while the server is busy (53 to 120 GiB an hour), 80 to 93 % of it snapshots (50.25
  MiB each against 1 MiB a block), whether or not anything is read back. What the process wrote to
  the disk and to files are the same within 1 %; its reads from the disk are at most what the tier
  read back, often less (the rest came from the file cache). *Memory:* the peak is 0.0 to 0.8 GiB
  higher (synthetic workloads 0.0 to 0.78 GiB on main, 0.13 to 0.78 with the fix; SiliconBench 0.43
  to 0.65), what is on its way to the files (up to 0.54 GiB at once here; it is bounded at 1 GiB and
  counted in the budget) and what is read back. *Time:* the worker spends 0.3 to 1.8 s a run
  gathering what it sends, at most 23 to 68 ms in one step (a step at 8 streams takes 94 ms), and
  nothing was dropped unwritten (`unspilled` 0 in every run). *Space:* 3.2 to 4.9 GiB of files at
  the end of a synthetic run, 10.3 to 10.8 GiB after SiliconBench's 20 requests, 15.96 GiB after
  bench.py's workloads.
- **At the limit.** Only bench.py's workloads filled 16 GiB: 10.46 GiB of files after workloads 1
  and 3, 11.43 after 6, and in workload 9, which wrote 7.92 GiB more, the least recently used files
  were removed to stay under it (15.96 GiB at the end, both rounds). Nothing was dropped, the
  worker's longest step since the start went from 47 to 58 ms in round 1 and stayed at 52 in round
  2, and workload 9 ran as fast as with the tier off. The time the tier's thread took to remove
  files is not counted by itself.
- **After a restart.** A server started on the files SiliconBench's round 1 left, given the same 20
  requests again, read 91.0 % of their prompt tokens from cache (3.80 GiB read back, 2,882 blocks),
  in 145 s (TTFT avg 5.3 s, p50 0.7 s) against 587 s with an empty directory and 931 s with the tier
  off. The same requests again are the most a restart could find; one run.

Other programs: the machine's own programs (in the load files, `node` and "(another program)") took
more than half a core, up to 1.7 cores, in 10 to 47 % of the 5 s samples of every run but the start
and stop ones (28 % of the samples with the tier off, 24 % with it on, 28 % with the fix), and the
script waited 30 or 60 s for them before 11 of the 43 runs. The settings ran in turn under the same
load, and none is left out; `summarize.py` prints the samples per run.

**Recommendation: keep the tier off by default, and take the fix.** Measured, the tier should be on
wherever the share in memory is small and requests come back to earlier prefixes: with the fix it
made every conversation and session here resume and none of bench.py's workloads slower. What stands
against a default is the files, not the speed: the server has no directory of its own to put them
in, they keep what it kept of every prompt after it ends, readable by whoever can read the
directory, and the tier writes 1 to 2 GiB a minute while the server is busy whether or not anything
comes back. A server that writes its prompts to the disk should be asked to. On a 16 GB machine
serving conversations or agents, `--disk-cache <dir>` is worth turning on, and the server's help
could say so. What each choice costs on this machine:

- *Off by default, as now:* conversations and agent sessions read 0 to 48 % of their later prompts
  from cache instead of 84 to 96 % (with the fix); their first tokens come 1.1 to 19 times later
  (median), and they take 1.6 to 2.3 times as long (SiliconBench's 20 requests: 931 s against 526 s
  with the tier). Nothing is written.
- *On by default:* those gains, and 0.9 to 2.0 GiB written a minute while busy (53 to 120 GiB an
  hour of such load), all of it for nothing where prompts do not come back (bench.py's workloads:
  19.35 GiB in 20 minutes); up to 16 GiB of disk kept (7 % of this machine's 228 GiB volume, two
  fifths of the 40 GiB free before the runs); what the server kept of every prompt left on disk
  after it ends; 0.0 to 0.8 GiB more at the peak; up to 68 ms in a step that sends blocks. It needs
  what does not exist today: a default directory per user, made readable by its owner only, and a
  rule for two servers on one directory (each keeps its own index and limit, so together they can
  keep twice the limit, and each removes files the other indexed; read from the code, not measured).
  Start, stop and bench.py's workloads are as fast.
- *On by default only where the share is small:* the same costs, on the machines where the gains
  were measured; with a larger share there is less to gain (on the Apple M3 Ultra the default share
  resumed all of 16 conversations from memory, but none of 32 at 16 clients, which the tier
  recovered: the earlier section). Where the bound would be is not measured.
- *A smaller default limit:* the synthetic runs kept 3.2 to 4.9 GiB of files and SiliconBench's 20
  requests 10.3 to 10.8 GiB; only bench.py's 20 minutes reached 16 GiB. A lower limit would lose the
  oldest files sooner; not measured here.

Not measured: any machine but the Apple M2 16 GB (nothing on the Apple M3 Ultra); models other than
Qwen3.5-9B-4bit; the earlier section's workloads at their full size, and SiliconBench's split at 8
and 16 and its 100 requests (scaled as above); other limits than 16 GiB, other disks than the
internal SSD, and the SSD's own wear (the writes are the process's I/O as the kernel counts it);
bench.py's workloads, start and stop with the fix (bench.py's workloads read nothing back, the only
thing the fix changes); more than one round of the start, stop and restart runs, or a restart with
requests other than the same ones again; the time the tier's thread spends removing files at the
limit; two servers on one directory; a stop while files are written beyond the one `.partial` found.
No default is changed here.

Files: [`bench/disk-tier-default/`](bench/disk-tier-default/): `r<round>-<workload>-<setting>.json`
and `.log` (`prefix_share.py`'s result and the server's log; `conv8`, `conv8L`, `conv16`, `agent`),
`r<round>-common-<setting>/` (bench.py's result and the server's log), `r1-startup-<setting>.json`
and `-<n>.log`, `sb/r<round>-<setting>_agent_c2*` (SiliconBench's result, outputs, log, and
footprint with the server's counters and I/O; the prompt file's path given relative to the run's
directory), `holds.txt`, `load-r<round>.txt`, `tier-files.txt` (each tier directory's files at the
end of its run), `run.sh`, `future.py`, and `summarize.py`, which prints the tables above from them.
`bench.py`, `prefix_share.py` and `siliconbench.py` now record the server's reads and writes of the
disk (`ri_diskio_bytesread`, `ri_diskio_byteswritten`, `ri_logical_writes`), the disk tier's
counters around every workload, and the time from SIGTERM to the process's end.
## Scoring given tokens against forcing them through a hook

`BatchHandle::score` gives the log probabilities of token sequences that may follow a prompt.
Before it, a program got them with one generating request per candidate and a `LogitsHook` that
leaves each request only its candidate's next token and records that token's log probability: a
step per token, and the prompt's last tokens read once per candidate.
`examples/qwen35/src/bin/score_bench.rs` runs both on the batcher, with the candidates submitted
together, and a scoring request per candidate as well:

```text
cargo run --release -p qwen35 --bin score_bench -- <model directory>
```

Qwen3.5-0.8B (4-bit, bfloat16), Apple M3 Ultra 256 GB, at the batcher's defaults; milliseconds from
the first submission to the last result, the median of 5 rounds after two untimed, each round with
a prompt and candidates of its own (token ids spread over the vocabulary). "Read before": the same
prompt was read once before, so that its full blocks (of 32 tokens) are in the prefix cache. One
run of the program: a rough look, not a measurement with a spread.

| prompt | read before | candidates | tokens each | hook, a request each | one scoring request | a scoring request each | hook against scoring | same bits | largest difference |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | no | 4 | 1 | 12.1 | 7.2 | 11.9 | 1.7 × | 0 of 20 | 0.0826 |
| 16 | no | 4 | 4 | 26.1 | 17.6 | 14.4 | 1.5 × | 0 of 80 | 0.1275 |
| 16 | no | 4 | 16 | 89.8 | 30.0 | 21.4 | 3.0 × | 0 of 320 | 0.1017 |
| 16 | no | 16 | 1 | 33.0 | 11.0 | 41.6 | 3.0 × | 0 of 80 | 0.0887 |
| 16 | no | 16 | 4 | 60.8 | 30.0 | 45.9 | 2.0 × | 0 of 320 | 0.1517 |
| 16 | no | 16 | 16 | 162.6 | 67.5 | 77.0 | 2.4 × | 0 of 1280 | 0.1353 |
| 16 | yes | 4 | 1 | 14.0 | 7.8 | 13.2 | 1.8 × | 0 of 20 | 0.0564 |
| 16 | yes | 4 | 4 | 29.5 | 20.0 | 14.9 | 1.5 × | 0 of 80 | 0.1575 |
| 16 | yes | 4 | 16 | 94.7 | 29.7 | 20.3 | 3.2 × | 0 of 320 | 0.1091 |
| 16 | yes | 16 | 1 | 43.2 | 8.5 | 41.5 | 5.1 × | 0 of 80 | 0.0973 |
| 16 | yes | 16 | 4 | 65.7 | 29.6 | 44.4 | 2.2 × | 0 of 320 | 0.1655 |
| 16 | yes | 16 | 16 | 168.4 | 67.9 | 84.8 | 2.5 × | 0 of 1280 | 0.1326 |
| 256 | no | 4 | 1 | 97.7 | 40.2 | 101.9 | 2.4 × | 0 of 20 | 0.0564 |
| 256 | no | 4 | 4 | 130.5 | 45.2 | 118.9 | 2.9 × | 0 of 80 | 0.1092 |
| 256 | no | 4 | 16 | 195.2 | 50.0 | 123.5 | 3.9 × | 0 of 320 | 0.1131 |
| 256 | no | 16 | 1 | 365.4 | 48.6 | 375.6 | 7.5 × | 0 of 80 | 0.0716 |
| 256 | no | 16 | 4 | 410.4 | 55.0 | 397.2 | 7.5 × | 0 of 320 | 0.1182 |
| 256 | no | 16 | 16 | 516.5 | 84.4 | 403.1 | 6.1 × | 0 of 1280 | 0.1273 |
| 256 | yes | 4 | 1 | 22.5 | 14.0 | 18.9 | 1.6 × | 0 of 20 | 0.0552 |
| 256 | yes | 4 | 4 | 43.9 | 29.6 | 22.4 | 1.5 × | 0 of 80 | 0.0619 |
| 256 | yes | 4 | 16 | 105.5 | 33.7 | 25.9 | 3.1 × | 0 of 320 | 0.1020 |
| 256 | yes | 16 | 1 | 53.8 | 14.0 | 72.4 | 3.8 × | 0 of 80 | 0.0757 |
| 256 | yes | 16 | 4 | 83.7 | 38.4 | 71.7 | 2.2 × | 0 of 320 | 0.0843 |
| 256 | yes | 16 | 16 | 192.8 | 77.7 | 96.9 | 2.5 × | 0 of 1280 | 0.1120 |

One scoring request took 1.5 to 7.5 times less than the hook way in every row. Most where the
prompt is new and the candidates many (the prompt's end is read once and not per candidate) and
where the candidates are long (a piece per candidate and not a step per token). A scoring request
per candidate reads the end of the prompt per candidate as the hook way does, and is level with
it for candidates of one token; with few candidates of several tokens it was faster than one
request (14 against 18 ms for 4 candidates of 4 tokens after 16), which spends a step on the
prompt's end before the candidates start from it.

No value was the same bits both ways, and the largest difference was 0.17: the weights are
bfloat16, where a score of this size moves in steps of 0.06, and a candidate's tokens read as one
piece are rounded otherwise than the same tokens read a step each. mlx-lm's own values for this
checkpoint move by 0.08 between reading a text in one pass and through a cache
(`crates/mlx-rt-models/tools/score_reference.py`). With the same layout of the step, a candidate
that starts from a copy of the prompt's last block and state gave the bits of one that read the
prompt itself (every value of 24 settings, at the cache's level, before the batcher had the
feature).

Against mlx-lm's log probabilities of the same tokens from one pass over prompt and continuation
without a cache (mlx 0.32.5, mlx-lm 0.32.2; `crates/mlx-rt-models/tests/score.rs`, two prompts of 5
and 232 tokens with 4 and 5 continuations of 1 to 9 tokens, 58 values compared twice, in one
request and in a request each):

| checkpoint | largest value | off by at most | mlx-lm in other pieces |
|---|---:|---:|---:|
| Qwen3.5-0.8B 4-bit | 7.2 | 0.10 | 0.08 |
| Qwen3.5-9B 4-bit | 8.1 | 0.17 | 0.05 |
| Gemma 4 26B A4B 8-bit | 20.1 | 4.2 | 2.3 |

The last column is how far mlx-lm's own values move when it reads the prompt through a cache and
the continuation from a copy of it. For this Gemma 4 checkpoint that is 2.3, and the comparison
says little: values computed in the same layout as the reference's agree to 1e-6 (the
continuations of one token in one request), and the others differ as mlx-lm's own do. The small
models in float32 hold the computation itself: within 1.4e-6 of mlx-lm for Qwen3.5 and 1.5e-5 for
Gemma 4.

## MLX's cache bounded while a prompt is read

A step that reads a piece of a prompt is evaluated layer by layer, and the buffers each layer
frees go to MLX's cache of free buffers, of which the next layer reuses those of its own shapes;
the batcher gives the cache back at the step's end. In between it holds what no later layer of
the step took, beside the buffers in use: memory of the process at its peak.
`BatcherOptions::prompt_mlx_cache` (`--prompt-mlx-cache <GiB>` of `examples/serve`) sets MLX's
cache limit to its bytes before a step that reads prompt tokens, where the limit is not lower
already, and puts the limit back when the step has run: the steps that only decode run under
the limit they had. Off by default.

Measured with `examples/serve` on an Apple M3 Ultra 256 GB: one cold
request to a server started for it, a prompt of 20,000 token ids (synthetic prose, Chinese and
code) to `/v1/completions`, 256 tokens out at temperature 0, `--memory-budget 21.3` (what a 32 GB
machine recommends), prompts read in pieces of 1,024 tokens (`--step-tokens 1024
--alone-step-tokens 1024`) so that the pieces are the same in every run. The peak is the
highest footprint of the process over its life (`ri_lifetime_max_phys_footprint`), given as
what it adds to the footprint of the loaded server at rest; the prompt's rate is that of the
steps that read it (`prompt_tokens` over `prompt_micros` of `/v1/stats`); the decoding rate is
that of the answer's tokens from the fourth to the last as the client receives them. Median of 3
runs, with the lowest and the highest.

Qwen4-35B-A3B (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`, the experts in memory, the head
proposing: 18.16 GB at rest):

| `--prompt-mlx-cache` | peak over rest, GB | prompt, tokens/s | decoding, tokens/s |
|---|---:|---:|---:|
| off (`--mlx-cache steps`, the default) | 3.76 [3.75..3.76] | 2008 [1760..2014] | 132.8 [128.4..132.9] |
| 0.25 (256 MiB) | 3.03 [3.01..3.18] | 1968 [1965..1969] | 132.2 [132.1..132.6] |
| 0.0625 (64 MiB) | 3.07 [3.03..3.07] | 2000 [1998..2010] | 132.5 [132.5..132.6] |
| 0 | 2.93 [2.89..2.94] | 1994 [1991..1996] | 132.0 [131.6..132.4] |
| off, with `--mlx-cache off` | 3.76 [3.75..3.76] | 2018 [2012..2018] | 132.8 [132.7..132.9] |
| 0.0625, with `--mlx-cache off` | 3.02 [2.95..3.04] | 2002 [2000..2002] | 132.8 [132.5..132.9] |

With 64 MiB the request peaks 0.69 GB lower; the prompt is read 0.4 % more slowly, which is
inside the spread of the runs, and the decoding steps as fast as without (the first run of the
first row read the checkpoint's files from the disk). Nothing kept at all takes another
0.14 GB. Without the option the peak is the same whether the cache is fitted to the steps or
left to MLX's own limit: what bounds it there is that the step gives it back at its end.

The answers are the same: the 256 pieces of the streamed answer, one a token, are identical in
all 18 runs above, and in 2 runs each with and without `--prompt-mlx-cache 0.0625` on a second
prompt of 20,000 tokens.

## A server with Qwen4's experts in files

`examples/serve` takes `--experts-dir <directory>` and `--experts-limit <GiB>`
(`qwen4::Options::experts`): the experts of a Qwen4 checkpoint stay in files that are mapped, and
the pages of those in use are the system's copy of the files, not memory of the process.

Measured as the section above: an Apple M3 Ultra 256 GB, one cold request to a server started
for it, the same prompt of 20,000 token ids, 256 tokens out at temperature 0,
`--memory-budget 21.3`, pieces of 1,024 tokens, Qwen4-35B-A3B
(`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`) with the head proposing; the experts' files written by
a start before those measured. Footprint of the process at rest after loading and at its
highest; median of 3 runs with the lowest and the highest (the experts in memory: the first row
of the section above).

| experts | `--prompt-mlx-cache` | at rest, GB | peak, GB | prompt, tokens/s | decoding, tokens/s |
|---|---|---:|---:|---:|---:|
| in memory | off | 18.16 | 21.92 [21.91..21.92] | 2008 [1760..2014] | 132.8 [128.4..132.9] |
| in files, `--experts-limit 4` | off | 4.06 | 8.02 [8.01..8.03] | 1197 [1001..1202] | 60.1 [37.4..60.1] |
| in files, `--experts-limit 4` | 0.0625 | 4.06 | 6.72 [6.72..6.72] | 1089 [789..1103] | 55.8 [51.3..60.8] |

With the experts in files the process holds 14.1 GB less at rest and 13.9 GB less at its peak;
the prompt is read at 60 % of the speed and the answer decoded at 45 %, on a machine whose
memory would hold the experts: the limit of 4 GiB lets go of experts that the next steps pick
again. The rates spread more than with the experts in memory, with the state of the system's
file cache. MLX's cache bounded to 64 MiB while the prompt is read takes another 1.30 GB off the
peak here, more than the 0.69 GB with the experts in memory, and the prompt is read 9 % more
slowly (medians; the ranges overlap).

The streamed answer is the same in the six runs with the experts in files. It is not that of the
experts in memory: the experts in files are computed by kernels of their own
(`docs/qwen4-design.md`).

## The first token after an idle time

A model that has computed nothing for a second or two answers its next request late.
`BatcherOptions::idle` (`--keep-alive-ms <ms>` of `examples/serve`) has the batcher run work
while it has no request: the model reads one token on a cache of its own every `<ms>`. It is on by
default, a token a second for a minute after the last request (`--keep-alive-for-s`), where the
model says it helps; the tables below up to "On by default" were measured before it was, with the
flag given and no window.

Measured with `examples/serve` and Qwen4-35B-A3B (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`, the
head proposing), one stream: a chat request of a prompt not seen before (about 35 tokens) and 160
tokens at temperature 0, sent back to back, then each after 5 s and after 30 s without a request,
3 requests each; then 30 s idle, in which the process's processor time is read. One start of the
server per row; the time to the first token in ms, the median and the range.

Apple M3 Ultra 256 GB:

| `--keep-alive-ms` | back to back | after 5 s | after 30 s | processor time in 30 s idle | a run |
|---|---|---|---|---|---|
| off | 68 [67..72] | 170 [163..183] | 173 [168..183] | 0.01 s | |
| 1000 | 66 [66..67] | 91 [84..100] | 104 [82..114] | 2.07 s (6.9 %) | 63 ms |
| off (earlier build) | 66 [65..67] | 169 [166..176] | 179 [176..189] | 0.02 s | |
| off (earlier build) | 82 [81..193] | 201 [193..220] | 248 [179..255] | 0.01 s | |
| 1000 (earlier build) | 66 [65..66] | 95 [93..99] | 105 [81..109] | 2.12 s (7.1 %) | 65 ms |
| 1000 (earlier build) | 75 [66..89] | 93 [87..94] | 92 [87..114] | 2.05 s (6.8 %) | 62 ms |
| 500 (earlier build) | 73 [67..101] | 98 [87..101] | 95 [95..96] | 2.49 s (8.3 %) | 33 ms |
| 1000, 32 tokens a run (earlier build) | 72 [68..79] | 88 [85..100] | 92 [91..96] | 3.52 s (11.7 %) | 138 ms |

The earlier build is the same batcher on the commit before the experts in files, reading token
1000 in place of token 0 (and 32 tokens 37 apart in the last row). The idle work takes two
thirds to four fifths of the late first token away; 25 to 38 ms remain at both paces, and
reading 32 tokens a time takes little more of it for 1.7 times the processor time. A run takes 62 to 65 ms a second apart and 33 ms half a second apart, where a
step of one token is about 10 ms back to back: the GPU slows down within half a second.

Requests at random times, 0.2 to 2.5 s apart (40 short requests, 8 tokens; same machine and
model), time to the first token:

| | all | gap under 1 s | 1 to 2 s | 2 s and more |
|---|---|---|---|---|
| off | 165 [57..233], 90 % under 169 | 72 (at most 81, 12 requests) | 166 (at most 233, 18) | 166 (at most 169, 10) |
| 1000 | 83 [58..199], 90 % under 97 | 73 (at most 89) | 90 (at most 102) | 82 (at most 199) |

The first token is late from a gap of one second on, and with the idle work it is not. One
request of the 40 took 199 ms with it, more than any without: a request that comes while a run
is under way waits for the rest of it (47 ms a run here), and other work ran on the machine
too; the two were not told apart.

Apple M6 32 GB (the earlier build, on the commit of the experts in files, reading token 1000):

| experts, `--keep-alive-ms` | back to back | after 5 s | after 30 s | processor time in 30 s idle | a run |
|---|---|---|---|---|---|
| in memory, off | 117 [116..119] | 264 [262..271] | 255 [250..256] | 0.00 s | |
| in memory, 1000 | 117 [116..118] | 132 [131..136] | 132 [132..132] | 1.04 s (3.5 %) | 46 ms |
| in files (`--experts-dir`), off | 120 [115..124] | 193 [183..194] | 189 [181..191] | 0.01 s | |
| in files, 1000 | 115 [114..116] | 186 [176..199] | 187 [183..194] | 0.98 s (3.3 %) | 54 ms |

With the experts in memory the idle work takes 90 % of the late first token away. With the
experts in files (4.0 GB resident) the first token after an idle time is late too, by
70 ms, and one token read a second does not change it. No stall of seconds was seen in these
runs.

Decoding is not slower with the idle work: back to back, 54.7 [52.7..55.8] tokens/s without and
55.0 [53.0..56.1] with it on the M6 (experts in memory), 39.4 and 43.7 with the experts in
files; on the M3 Ultra, where other work ran beside these runs, 100.4 [88.2..102.0] without and
118.3 [113.8..121.5] with it. The answers are the same: 24 requests 1.5 s apart (6 prompts in
English, Chinese and code, at temperature 0 and seeded at 0.8 with top-p 0.9, each sent twice)
to servers without, with `--keep-alive-ms 500` and without again give the same texts, token
counts and cached prompt tokens, with Qwen4-35B-A3B and with Qwen3.5-9B (49 idle runs each).

### On by default, for a minute

By default (`Idle::default`, `examples/serve` without a flag) the model reads token 0 every
second for 60 s after the batcher last had work, and then nothing until the next request, which
starts the window again (`--keep-alive-for-s <s>|off`); the work's cache is let go of when the
window is over. Qwen4 with its experts in files says the reads do not help it
(`BatchModel::idle_work_helps`): none are made there unless `--keep-alive-ms` is given.

Measured as above: the same requests, back to back, then 3 each after 5, 30 and 90 s without a
request; one start of the server per row, started in the order default, default, off, no window,
default, off (the first no-window row is from an earlier round). Apple M3 Ultra 256 GB, Qwen4-35B-A3B with its experts in memory, the head
proposing; the time to the first token in ms, the median and the range. The reads every second
without a window, as they were before (`--keep-alive-ms 1000` of the build before this one), are
the last rows:

| reads | back to back | after 5 s | after 30 s | after 90 s | runs |
|---|---|---|---|---|---|
| off | 65.5 [65.4..66.4] | 162.1 [159.7..163.0] | 163.9 [162.9..164.1] | 161.0 [159.5..163.7] | 0 |
| off | 65.6 [65.4..66.5] | 179.5 [178.6..189.3] | 179.6 [179.4..181.9] | 180.6 [178.7..181.2] | 0 |
| default | 65.4 [65.3..66.2] | 102.9 [99.0..113.9] | 102.1 [98.1..154.8] | 166.6 [163.6..166.8] | 261 |
| default | 65.7 [65.4..66.5] | 95.3 [88.4..102.8] | 103.3 [99.3..105.7] | 165.1 [164.0..168.8] | 264 |
| default | 65.5 [65.4..66.5] | 96.2 [94.4..102.2] | 113.0 [97.6..163.2] | 172.0 [165.9..208.6] | 262 |
| every second, no window | 66.0 [65.4..66.5] | 87.1 [85.5..96.2] | 96.5 [93.2..99.0] | 105.7 [105.6..157.0] | 345 |
| every second, no window | 65.6 [65.4..66.4] | 99.0 [98.7..106.3] | 108.8 [81.4..118.2] | 103.1 [90.5..106.0] | 347 |

After 5 and 30 s the default is as soon as the reads without a window: 99.0 and 103.3 ms at the
median of its 9 requests against 97.5 and 97.8 of their 6; in one hold of the machine, the two
servers in turns, 5 requests each 5 s apart twice (100.6 [89.5..112.6] against 98.2
[84.8..109.1]) and 4 each 30 s apart twice (93.1 [84.1..157.5] against 98.0 [73.6..137.8]).
After 90 s, past the window, it is as late as without the reads (166.6 against 171.2 at the
median; how late a server without the reads is changed from one start to the next, 161 to 181).
Single requests now and then are as late as without the reads (155 to 163 ms after 30 s with
the default, 137.8 after 30 s and 157.0 after 90 s with the reads without a window); a request
that comes while a read runs waits for the rest of it, about 60 ms at most.

After one request, the process's processor time (`ps`) and the energy impact `top` reports for it
(its `POWER` column, a score and not watts; one sample a second, 56 a phase, the median) in the
minute after it and in the minute after that; then the decoding speed back to back (4 requests of
256 tokens, the median and the range):

| `--keep-alive-ms` | 0 to 60 s: processor time | runs | a run | `POWER` | 60 to 120 s: processor time | runs | `POWER` | tokens/s |
|---|---|---|---|---|---|---|---|---|
| off | 0.05 s (0.08 %) | 0 | | 0.0 | 0.04 s (0.07 %) | 0 | 0.0 | 117.1 [112.9..119.2] |
| default | 4.09 s (6.8 %) | 56 | 60 ms | 4.5 | 0.05 s (0.08 %) | 0 | 0.0 | 116.7 [112.7..118.9] |

The reads' cache, one block of 32 positions and one row of state, is 66,763,008 bytes for
Qwen4-35B-A3B (`idle_bytes` of `/v1/stats`), nearly all of it the state of the 30 linear
attention layers. It is held from the first read until the window is over, through the requests
that come within it: 30 s after a request MLX's active memory was 66,778,624 bytes more than at
90 s, and with the reads off the same at both.

The answers are the same with the reads on by default as with them off: the 24 requests 1.5 s
apart described above give the same texts, token counts and cached prompt tokens, with
Qwen4-35B-A3B (2,202 tokens, 24 reads between them) and with Qwen3.5-9B (2,140 tokens, 24 reads;
its cache for the reads is 53,739,520 bytes).

With Qwen4's experts in files (`--experts-dir`) and no flag, the server says at its start that it
makes no reads, and `idle_runs` is 0 five seconds after a request; with `--keep-alive-ms 1000` it
reads (4 runs in those 5 s).

## Qwen4's input embedding table left in the files

`qwen4::Options::embedding_in_files` (`--embedding-in-files on` of `examples/serve`,
`--embedding-in-files` of `examples/qwen4` and of the `inspect` example) leaves the table that
turns token ids into the first hidden states in the checkpoint's files: the rows of a pass's
tokens are read from the files by the token ids on the host, and the table is not held. Off by
default.

Measured as the sections above: an Apple M3 Ultra 256 GB, `examples/serve`, one cold request to
a server started for it, a prompt of 20,000 token ids, 256 tokens out at temperature 0,
`--memory-budget 21.3`, pieces of 1,024 tokens, Qwen4-35B-A3B
(`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`) with the head proposing. Footprint of the process at
rest after loading and at its highest; the decoding rate is that between two tokens of the
answer as the client receives them, from the fourth to the last (a step with the head gives
about 2.4 tokens here). Median of 3 runs with the lowest and the highest, the two tables in
turns. Other builds ran on the machine at the same time: the decoding rates spread widely.

| experts | table | at rest, GB | peak, GB | prompt, tokens/s | decoding, tokens/s |
|---|---|---:|---:|---:|---:|
| in memory | in memory | 18.16 | 21.92 [21.90..21.92] | 1977 [1953..2002] | 127.8 [93.8..127.8] |
| in memory | in the files | 17.62 | 21.37 [21.37..21.38] | 1986 [1982..1989] | 124.5 [88.0..126.0] |
| in files, `--experts-limit 4` | in memory | 4.06 | 8.03 [8.02..8.03] | 1135 [1008..1150] | 49.8 [23.1..56.2] |
| in files, `--experts-limit 4` | in the files | 3.52 | 7.38 [7.38..7.39] | 1133 [1002..1171] | 55.1 [50.4..58.9] |

0.54 GB less is held at rest (the table's 540,344,320 bytes), and 0.55 to 0.65 GB less at the
peak. The prompt is read as fast. With the experts in memory, a token of the answer takes 0.21 ms
more (7.82 against 8.03 ms, 2.7 %; medians, the fastest runs 7.82 and 7.93): a step that
proposes with the head is evaluated up to its token, whose row is then read, before the head is
built. With the head off (`--mtp off`, experts in files) the decoding rate is the same: 40.4
against 40.5 tokens/s on two prompts. With the experts in files the cost is under the spread of
the rates.

With MLX's cache bounded while the prompt is read as well (`--prompt-mlx-cache 0.0625`, experts
in files at 4 GiB), a build of this change together with that option measured a peak of 6.18
[6.17..6.19] GB against 6.72 [6.72..6.72] with the table in memory (3 runs each).

The answers are the same: the 256 pieces of the streamed answer are identical with the table in
memory and in the files in every pair above, on a second prompt of 20,000 tokens, and with the
head off on both prompts; the tests compare the scores bit for bit (`tests/qwen4/batch.rs`).

## The peak of a prompt read, predicted

`mlx_rt_models::fit` predicts the peak of the process's memory while a prompt is read alone, by
part: the weights the process holds (the load estimate's bytes in memory and the row caches of
tables read by row; not the pages of experts left in files, which are the system's), the KV
pools, which grow by a quarter at a time from the 256 blocks they start with, the snapshots of
the state the options keep, the memory a step takes while it runs, MLX's free buffers during
the step (the `--prompt-mlx-cache` bound, or as much again as the step without one) and 0.35 GB
for the process. The step's memory is measured, not derived: `qwen4::STEP_NEED`, 65 MB + 0.98 MB
for each token of the piece + 4.1 bytes for each token of the piece and position before its end,
fitted on the steps of the single-request example on Qwen4-35B-A3B. `examples/serve
--fit-prompt-tokens <n> --fit-memory <GiB>` reads prompts in the longest pieces predicted to keep
a prompt of `n` tokens within the limit, with a margin of 10 % on the step.

Measured against the peaks of `examples/serve`: an Apple M3 Ultra 256 GB, one cold request to a
server started for it, Qwen4-35B-A3B (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`) with the head
proposing and its experts in files (`--experts-limit 4`), `--memory-budget 21.3` (a prefix cache
of 0.67 GiB, ten snapshots of 66 MB), prompts of 5,000, 10,000 and 20,000 token ids in fixed
pieces (`--alone-step-tokens` and `--step-tokens`) of 512, 1,024 and 2,048, 256 tokens out; with
neither memory option, with both (`--prompt-mlx-cache 0.0625 --embedding-in-files on`), and with
both and `--snapshot-every off`. One run a cell (the peak repeats within 0.01 GB, the sections
above); the prediction is what the server says at its start, and without the margin the same
with the step a tenth less.

| options | prompt | piece | measured peak, GB | predicted | error | with the server's margin | error |
|---|---:|---:|---:|---:|---:|---:|---:|
| neither | 5,000 | 512 | 6.28 | 6.58 | +4.7 % | 6.69 | +6.5 % |
| neither | 5,000 | 1,024 | 7.71 | 7.61 | -1.3 % | 7.82 | +1.4 % |
| neither | 5,000 | 2,048 | 9.20 | 9.67 | +5.1 % | 10.07 | +9.5 % |
| neither | 10,000 | 512 | 6.23 | 6.65 | +6.8 % | 6.76 | +8.6 % |
| neither | 10,000 | 1,024 | 7.75 | 7.69 | -0.8 % | 7.91 | +2.1 % |
| neither | 10,000 | 2,048 | 9.79 | 9.78 | -0.1 % | 10.21 | +4.3 % |
| neither | 20,000 | 512 | 6.44 | 6.93 | +7.5 % | 7.05 | +9.4 % |
| neither | 20,000 | 1,024 | 8.03 | 8.02 | -0.1 % | 8.24 | +2.6 % |
| neither | 20,000 | 2,048 | 10.05 | 10.18 | +1.3 % | 10.64 | +5.8 % |
| both | 5,000 | 512 | 5.39 | 5.52 | +2.5 % | 5.58 | +3.6 % |
| both | 5,000 | 1,024 | 5.99 | 6.04 | +0.8 % | 6.15 | +2.7 % |
| both | 5,000 | 2,048 | 6.86 | 7.07 | +3.1 % | 7.27 | +6.0 % |
| both | 10,000 | 512 | 5.36 | 5.58 | +4.1 % | 5.64 | +5.2 % |
| both | 10,000 | 1,024 | 6.07 | 6.10 | +0.5 % | 6.22 | +2.5 % |
| both | 10,000 | 2,048 | 7.33 | 7.14 | -2.5 % | 7.37 | +0.6 % |
| both | 20,000 | 512 | 5.67 | 5.84 | +3.1 % | 5.90 | +4.1 % |
| both | 20,000 | 1,024 | 6.18 | 6.38 | +3.3 % | 6.50 | +5.2 % |
| both | 20,000 | 2,048 | 7.33 | 7.47 | +1.9 % | 7.70 | +5.1 % |
| both, `--snapshot-every off` | 5,000 | 512 | 4.77 | 4.92 | +3.2 % | 4.99 | +4.6 % |
| both, `--snapshot-every off` | 20,000 | 512 | 5.00 | 5.25 | +4.9 % | 5.31 | +6.1 % |
| both, `--snapshot-every off` | 20,000 | 1,024 | 5.22 | 5.79 | +11.0 % | 5.91 | +13.2 % |
| both, `--snapshot-every off` | 20,000 | 2,048 | 6.04 | 6.88 | +13.8 % | 7.10 | +17.5 % |

The prediction is 2.5 % under to 13.8 % over the peak (5 of 22 cells under, by 0.1 to 2.5 %);
with the margin, 0.6 to 17.5 % over, none under. It is furthest over without snapshots inside
the prompt. The step's coefficients were fitted on the steps of the single-request example, and
give 1.15 GB for a piece of 1,024 at 20,000 tokens; the server's steps take less without
snapshots of the state inside the piece (the batcher measured 0.84 GB for a lone step of 1,024)
and more with them (1.28 to 1.33 GB). Pieces of 512 take less than the formula (0.41 to 0.47 GB
measured, 0.58 to 0.61 predicted).

The piece the server chose, measured: the same server and prompt of 20,000 tokens, with pieces
of at most 2,048 (`--alone-step-tokens 2048 --step-tokens 2048`), and with `--fit-prompt-tokens
20000 --fit-memory` or without the fit flags; three runs each, in turns, median [range]:

| options | `--fit-memory` | piece | predicted, GB | peak, GB | prompt, tok/s | decode, tok/s |
|---|---:|---:|---:|---:|---:|---:|
| both | 5.5 GiB (5.91 GB) | 512 | 5.90 | 5.66 [5.66..5.67] | 819 [740..824] | 58.2 [57.8..58.3] |
| both | without | 2,048 | | 7.33 [7.33..7.33] | 1375 [1373..1377] | 59.6 [59.3..59.7] |
| neither | 7 GiB (7.52 GB) | 704 | 7.50 | 7.46 [7.45..7.46] | 1062 [1061..1064] | 59.1 [58.8..59.2] |
| neither | without | 2,048 | | 10.08 [10.06..10.10] | 1422 [1421..1423] | 60.4 [60.3..60.4] |

Both stayed within the limit, 1.67 and 2.62 GB below the peak without the flags, for a prompt
read 40 % and 25 % slower in the shorter pieces; decoding is 2 % slower. The peaks without the
flags are those of the table above within 0.3 %. The chosen piece bounds every step that reads
prompts, not only those of a prompt read alone: a request's first piece is of the size of the
steps beside others, and with only the pieces read alone bounded, the first piece of 2,048 took
a first run to 6.05 GB. Without the flags nothing changes, and with them the server is as fast as
without when the longest piece fits. The answers are the same run to run in each row, and change
with the piece, as with any change of what is computed together.

## Snapshots on the way through a prompt, under a small prefix cache

The snapshots of a model with state kept every `snapshot_every` blocks on the way through a
prompt go first when the prefix cache is full, once a later snapshot of the prompt is kept
(`docs/design.md`). With a disk tier they go to its files when they leave memory, as before; and
the batcher now sends a restore's read to the tier's thread before the writes that make room for
it.

Measured with `examples/serve` on an Apple M3 Ultra 256 GB: six conversations of eight turns,
asked in turns round-robin, one request at a time (48 requests): a system prompt of 1,200 words
that all share, a context of 600 words for each conversation and 120 more words a turn, answers
of up to 96 tokens at temperature 0. The answers of a first run are replayed into the histories,
so that every build reads the same prompts (197,120 prompt tokens with Qwen4, 197,993 with
Qwen3.5); Qwen4-35B-A3B (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`) and Qwen3.5-9B in 4 bits.
`--exact-resume on --alone-step-ms 0` and `--prefix-cache` of 0.5 or 8 GiB (8 GiB is what the
server takes on this machine). Reuse is the cached prompt tokens over the prompt tokens; the wall
time is that of the 48 requests; the time to first token is summed over them. Median of 3 runs
with the lowest and the highest, the builds in turns, unless the count says otherwise.

| model | prefix cache | reuse, main | reuse, change | wall s, main | wall s, change | first token, s, main | first token, s, change |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4, head proposing | 0.5 GiB (4 runs of main) | 15.3 % | 40.2 % | 127.0 [125.3..127.7] | 103.2 [96.9..104.5] | 101.4 [100.1..103.3] | 75.6 [74.1..76.1] |
| Qwen4, head off | 0.5 GiB (1 run each) | 12.5 % | 34.5 % | 147.5 | 111.6 | 101.1 | 76.8 |
| Qwen4, head proposing | 8 GiB | 88.5 % | 88.5 % | 40.6 [39.5..43.6] | 39.6 [39.5..40.1] | 16.2 [16.1..16.4] | 16.2 [16.1..16.4] |
| Qwen3.5 | 0.5 GiB | 21.0 % | 40.0 % | 178.6 [176.1..181.0] | 144.3 [143.1..145.9] | 144.9 [143.9..145.7] | 111.2 [110.8..111.5] |
| Qwen3.5 | 8 GiB | 88.1 % | 88.1 % | 59.9 [59.5..59.9] | 59.6 [59.6..60.7] | 23.6 [23.6..23.8] | 23.6 [23.6..23.6] |

Under 0.5 GiB the cache held the snapshots on the way through the most recent prompts, and
each turn of a conversation found its last prompt's end gone; it now holds the ends of prompts,
and reuse goes from 15 to 40 % (21 to 40 % with Qwen3.5): the 48 requests take 19 to 24 % less
time. With 8 GiB nothing has to go and the times are the same. Main at e365bd5 against the change
on it; the first two rows are of builds of main at d04273c and of an earlier commit of the
change, and at e365bd5 one run each gave the same reuse, 15.3 against 40.2 %, and 123.1 against
104.0 s.

With the disk tier (`--disk-cache`, limit 64 GiB) and 0.5 GiB in memory, Qwen4, and the server
started again after the session for a ninth turn of each conversation; main at 5edd552 against
the change on it, 3 runs each:

| | main | change |
|---|---:|---:|
| files written in the session | 657 blocks, 90 snapshots: 6.43 GB | 657 blocks, 90 snapshots: 6.43 GB |
| read back in the session | 4.74 GB | 4.74 GB |
| reuse in the session; after the restart | 88.5 %; 77.7 % | 88.5 %; 77.7 % |
| wall s, 48 requests | 43.45 [43.30..44.88] | 43.47 [43.23..52.60] |
| first token, s, summed | 20.86 [20.71..21.33] | 20.83 [20.70..23.22] |
| ninth turns after the restart, wall s | 8.58 [8.57..8.61] | 8.50 [8.48..8.88] |
| on the disk after the ninth turns | 7.00 GB | 7.06 GB |

The same files are written and read back, and the times are the same. In the slowest run of the
change, the first, the decoding of the 48 answers alone took 29.4 s against 22.5 to 23.5 s in
the others: other work on the machine.

A prompt of 16,384 tokens read cold with `--prefix-cache 0` (nothing kept in memory, everything
from the files), then 4 times another prompt of 2,030 tokens and the first one's prefix with
another ending (`--exact-resume on`, 8 tokens out); the prefix either a whole number of blocks
(16,384 tokens and an ending of 30) or not (16,400 and an ending of 60). Time to first token, s,
median [range] of the 4 reads of each prefix and of the 6 reads of the other prompt after its
first in each run:

| | main | change |
|---|---:|---:|
| the prefix on a block boundary (16,384 restored) | 0.585 [0.581..0.594], 3 reads | 0.583 [0.570..0.650] |
| the prefix off one (16,384 restored) | 0.645 [0.630..0.684] | 0.641 [0.614..0.701] |
| the other prompt (1,536 restored) | 0.369 [0.362..0.701] | 0.364 [0.362..0.378] |

The first read of main's prefix on a block boundary resumed only 512 tokens and took 8.8 s, in
the run that also read the cold prompt more slowly; it is left out.

An earlier version of the change did not write the snapshots on the way to the files: 44 % fewer
bytes in the session above (657 blocks and 47 snapshots, 3.59 GB), and the same reuse there. But
a prompt that shares only part of one that has left memory then found no snapshot to resume
from: the prefix off a block boundary was read from its start every time, 9.3 to 9.5 s against
0.62 to 0.67 s for main, and the other prompt took 1.05 to 1.13 s against 0.37 s. Keeping the
snapshot where a second prompt parts from blocks read before restored the prefix from its second
read on and the other prompt from its third, not from the first. The snapshots on the way are
written as before.

The read of a restore going before the writes made for its room was measured on that earlier
version: under 0.5 GiB the end of the previous prompt, a block and its snapshot of 66 MB, was
written just before each read, and the tier's thread does one thing at a time. Over 6 runs each
of main at e365bd5 and of the change without that, the summed time to first token was 21.3
[20.4..21.8] s against 22.4 [21.8..24.4] s, and builds that timed each read put the median wait
for one at 113 ms against 87 ms for main; with it, over 6 runs each against main at 43d8cbf,
21.68 [21.30..23.03] s against 21.90 [20.54..23.31] s.

The answers are the same: the 48 answers of every run above (3,125 tokens with Qwen4, 3,590
with Qwen3.5) are identical to those of main, with the head proposing and with it off, and the
six answers after the restart too; and the answers to the reads of the prefixes above are
those of main, but for one of main's answers to the cold prompt (the slower run).

## 8 clients at 0.3.3: where the rate went

At 0.3.3 the Apple M3 Ultra 256 GB served 8 clients at 174.0 and 173.9 tok/s, where e69110b
served 177.4 and 178.0 on 2026-12-09 ([What moved since 2026-12-09](#what-moved-since-2026-12-09)).
This section measures it again with the builds in turns, takes it apart, and changes the one
part that was a fault: the chunker counted the trims for the prefix cache's limit as the time of
the prompt tokens.

**How it was measured.** Apple M3 Ultra 256 GB, macOS 26.4.1, Low Power Mode off; Qwen3.5-9B-4bit
at `8b2b98c`, every file checked against its SHA-256 on the Hub; `bench.py run --workloads 1,2,3
--runs 5`, a new server for every run, so that workload 3 runs after workloads 1 and 2 as for
the README's figures. Each executable built as 0.3.3's ([How 0.3.3 was measured](#how-033-was-measured):
the `size` profile, `MACOSX_DEPLOYMENT_TARGET=26.2`, Xcode 26.5, Rust 1.97.1): 0.3.3
(`7057619`); e69110b; e69110b with 0.3.3's MLX (0.33.0, `e3bfb83`, with 0.3.3's patches of MLX
and mlx-c); and 0.3.3 with the change below. One run a hold of a lock of the machine, at least
90 s between holds, the settings in turns. Load averages 1.6 to 3.7 at the starts and ends of the
holds, but 9.0 at the start of the first (another user's build).

**Taken apart.** Workload 3 at 8 clients: tok/s the median of five runs, each run's figure;
time per output token the median of the 40 streams; the pool and the snapshots at the largest
pool of the runs at 8 clients.

| Build, setting | tok/s | time per output token, ms | peak, GiB | pool, blocks (held or cached) | snapshots, GiB |
|---|---|---|---|---|---|
| e69110b | 178.3, 178.1, 178.0 | 15.61 to 15.65 | 10.13 to 10.19 | 800 (800) | 3.14 |
| e69110b, MLX 0.33.0 | 177.3, 177.3 | 15.65 | 10.26, 10.28 | 800 (800) | 3.14 |
| 0.3.3, `--prefix-cache off` | 176.9, 176.9, 177.1, 177.0 | 15.73 to 15.77 | 9.66 to 9.74 | 800 (800) | 3.14 |
| 0.3.3, `--prefix-cache 3.5` | 175.8, 175.7 | 15.89, 15.90 | 9.93, 9.98 | 1280 (1161) | 2.70 |
| 0.3.3, `--snapshot-cache 3` | 175.9, 176.0 | 15.94, 15.95 | 12.85, 12.84 | 3888 (3888) | 2.99 |
| 0.3.3 | 174.5, 174.1, 174.5, 174.5, 174.5, 174.1, 174.0 | 15.89 to 15.94 | 13.37 to 13.46 | 2480 (2226) | 5.15 |
| 0.3.3 with the change | 176.0, 175.8 | 15.93, 15.95 | 13.43, 13.44 | 2480 (2226) | 5.15 |
| 0.3.3, `--prefix-cache 0` | 162.3, 166.6 | 17.21, 16.63 | 6.61, 6.56 | 320 (320) | 0 |

At 4 clients every setting read 136.7 to 137.3 tok/s, but `--prefix-cache 0` (128.0, 127.8).

- **MLX 0.33.0**: 0.8 tok/s (0.5 %), the time per output token the same.
- **The rest of the code between e69110b and 0.3.3**, with the pools not grown for cached
  blocks (`--prefix-cache off`: no limit, so the cache keeps what the pools hold beyond the
  running requests' blocks, as every setting did at e69110b): 0.4 tok/s more.
- **The pools grown for cached blocks under the limit** (since 4869fbc; the default limit, a
  32nd of the budget, is 6.96 GiB here): 2.5 tok/s more, in two parts.
  - *The prompts in more steps.* The first and last of the harness's samples of `/v1/stats` in
    each run at 8 clients: with `--prefix-cache off` every run read its 8,192 prompt tokens in 22
    steps, 7.49 to 7.52 s of steps that read prompts; at the default the first two or three runs
    in 22 or 23 steps and the others in 27, 7.63 to 7.68 s. The chunker sizes a step's prompt
    tokens from the time the step before took, and that time held the trims before and after the
    step (`make_snapshot_room`'s, `finish_step`'s), which let go of cached blocks and snapshots
    for the limit: as long whatever the step's tokens, and longer once the cache is full. Counted
    in, they made the pieces smaller as the cache filled.
  - *Decoding steps 1.2 % longer*, 15.93 against 15.75 ms per output token: with the pools grown,
    at every size measured (1,280 to 3,888 blocks), and with the snapshots held lower
    (`--snapshot-cache 3`) as well. Not found. A profile of the server through workload 3
    (`sample`, every millisecond, at the default and with `--prefix-cache off`): the batcher's
    thread spent 95 % of the time in MLX's evaluation in both, mostly waiting for the GPU; its
    time outside differed by 0.15 s in 105 s; the trims and the sums of the snapshots' bytes took
    1.2 % of it at the default and 0.6 % with the limit off, while a decoding step sent ahead ran
    on the GPU; MLX's allocations took the same time in both.
- **The change**: the chunker leaves the trims out of the time it sizes the next step from
  (`BatcherOptions::step`). Every run read its prompts in 22 steps again (7.46 to 7.55 s), 176.0
  and 175.8 tok/s against 174.0 for 0.3.3 in the same holds; the time per output token and the
  peak as before. Against mlx-lm's 177.3 and 178.2 of the 0.3.3 session, 0.99 ×, from 0.98 ×.
- **`--prefix-cache 0`** is slower than the default, 162.3 and 166.6 tok/s, with 2.5 % more steps;
  the pools start at 256 blocks and shrink back to them when the batcher is idle. Not taken apart.

Files: [`bench/rate-033/`](bench/rate-033/): each run's `serve.json` under its name (`r` the
first two rounds, e69110b, 0.3.3 and `--prefix-cache 0`; `s` MLX 0.33.0 under e69110b and
`--prefix-cache off`; `t` `--prefix-cache 3.5` and `--snapshot-cache 3`; `u` the counters of the
default and `--prefix-cache off`; `v` the change; `1209` e69110b, `1209m` e69110b with MLX 0.33.0,
`033` 0.3.3), the counters' first and last samples of each run at 8 clients (`*.stats.jsonl`,
from a copy of `bench.py` that wrote them), and `holds.txt`.

## The memory thresholds with the prefix cache apart

Workload 3 runs after workloads 1 and 2 in the same server, and its prompts share no prefix.
Since 4869fbc the pools grow for cached blocks as far as `--prefix-cache` allows (a 32nd of the
budget by default: 6.96 GiB on the Apple M3 Ultra 256 GB), so the peak at 8 clients holds what
the cache keeps from the workloads before: what the setting allows, not what the run needs. The
share stays a 32nd ([The prefix cache's share on a large machine](#the-prefix-caches-share-on-a-large-machine)
measured what it buys). The line of the design is now held to the peak without what the prefix
cache keeps, with that given beside it; and the KV clause to the tokens the pool holds, the
running requests' and those kept, as the design words it ("the tokens it holds"), where the
harness had divided the pool by the run's tokens alone (docs/design.md).

- `examples/serve` reports `kept_bytes` in `/v1/stats`: the cached blocks' bytes and the
  snapshots', as `--prefix-cache` counts them (`BatchStats::kept_bytes`).
- `bench.py` reads the server's footprint with each sample of `/v1/stats` at 8 clients, and gives
  the largest footprint less what was kept with it (`peak_without_kept_bytes`), the most kept
  (`max_kept_bytes`) and what was kept at the largest footprint sampled
  (`kept_at_sampled_peak_bytes`); the table has rows for the first two, and the pool over the
  blocks holding tokens first.

**Measured** on the Apple M3 Ultra 256 GB, main at 696e2b7 with this change, Qwen3.5-9B-4bit,
`bench.py run --workloads 1,2,3 --runs 5`, two runs, each a new server and a hold of the
machine's lock (load averages 2.2 to 7.1 at their starts and ends):

| Run | 8 clients, tok/s | peak, GiB (the kernel's) | kept at most, GiB | kept at the largest sample, GiB | peak without what is kept, GiB | pool, blocks (holding tokens) |
|---|---|---|---|---|---|---|
| 1 | 175.8 | 13.47 (13.50) | 6.96 | 6.92 | 6.52 | 2480 (2226) |
| 2 | 175.9 | 13.50 (13.50) | 6.96 | 6.96 | 6.52 | 2480 (2226) |

- **Peak memory**: 6.52 GiB in both runs without what the cache keeps, 1.05 × the Swift server's
  6.19 and 6.18 of the [0.3.3 session](#against-the-thresholds-at-033), where the peak with it
  was 2.16 ×: missed, by 0.33 GiB. What is kept is the limit, 6.96 GiB.
- **The KV clause**: 2,480 blocks for 2,226 holding tokens, 1.11 ×: missed, by a point and a half.
  The pools grow by a quarter at a time, and the last quarter was not full when the runs ended.
- The Apple M6 32 GB was not measured with the footprint read beside what is kept. Its pool in the
  0.3.3 session was 400 blocks, all 400 holding tokens: 1.00 ×, met.

Files: [`bench/kept-apart/`](bench/kept-apart/), each run's `serve.json` and `holds.txt`.

## Decoding steps at 8 clients: MLX's cache and the snapshots

After the chunker's change ([8 clients at 0.3.3: where the rate went](#8-clients-at-033-where-the-rate-went))
the Apple M3 Ultra 256 GB served 8 clients at 175.8 to 176.0 tok/s, and its decoding steps were
still 1.2 % longer than with `--prefix-cache off`. This section takes that apart: two parts of
about 1 % each, which add up. One is MLX's cache, bounded by a decoding step's needs, giving back
the buffers of the snapshots a step lets go of; this change keeps them for the snapshots the step
takes. The other was not found.

**How it was measured.** As in the section above (Qwen3.5-9B-4bit at `8b2b98c`, `bench.py run
--workloads 1,2,3 --runs 5`, a new server for every run, one run a hold of a lock of the machine,
at least 90 s between holds, the settings in turns; load averages 1.7 to 3.8 at the starts and
ends of the holds, but 7.4 at the start of the first), main at 618029b built as 0.3.3's. To count
the steps, a build of main that adds up the time of each kind of step (not in this change), the
first and last samples of `/v1/stats` of each run at 8 clients.

**Not the paged attention.** A microbenchmark of a decoding step's writes and paged attention
over Qwen3.5-9B's 8 attention layers ([`decode-033/paged_spread.rs`](bench/decode-033/paged_spread.rs)),
8 sequences at position 1,100 and on, the pools of 800 to 3,888 blocks, the sequences' blocks at
the start of the pools or drawn from all of them: 1.42 to 1.62 ms a step, in no order of the
pools' size (the 1,280 blocks the fastest), and the same with the blocks spread (4 sequences:
0.98 to 1.18 ms). The machine was busy then (load average 7.7).

**Taken apart.** Workload 3 at 8 clients, two runs of each in turns: tok/s and the time per output
token as in the section above; the peak and the peak without what the prefix cache keeps as in
[The memory thresholds with the prefix cache apart](#the-memory-thresholds-with-the-prefix-cache-apart).

| Main (618029b), setting | tok/s | time per output token, ms | peak, GiB | without what is kept, GiB |
|---|---|---|---|---|
| The defaults | 176.0, 175.8 | 15.94, 15.93 | 13.47, 13.40 | 6.54, 6.53 |
| `--mlx-cache off` | 176.6, 176.4 | 15.77, 15.77 | 13.46, 13.45 | 6.54, 6.57 |
| `--prefix-cache off` | 176.9, 176.9 | 15.77, 15.78 | 9.73, 9.70 | 6.74, 6.64 |
| both | 177.4, 177.5 | 15.62, 15.60 | 10.06, 10.02 | 6.66, 6.71 |
| The defaults, with this change | 176.6, 176.5 | 15.77, 15.78 | 13.44, 13.41 | 6.52, 6.48 |

The steps, from the build that counts them: in every run, 274 to 278 steps at 8 clients, 22 of
them reading prompts in 7.47 to 7.55 s; the decoding steps sent ahead of their tokens, the mean
of each run:

| Setting | pools, blocks (holding tokens) | snapshots, GiB | a decoding step, ms |
|---|---|---|---|
| The defaults | 2480 (2226) | 5.15 | 15.81 to 15.95 |
| `--mlx-cache off` | 2480 (2226) | 5.15 | 15.65 to 15.82 |
| `--prefix-cache off` | 800 (800) | 3.14 | 15.69 to 15.73 |
| both | 800 (800) | 3.14 | 15.50 to 15.58 |
| `--prefix-cache 1 --mlx-cache off` | 480 (450) | 0.88 | 15.64 to 15.68 |
| `--prefix-cache off --mlx-cache off`, pools of 2,480 blocks from the start | 2480 (2480) | 9.32 | 15.67 to 15.74 |

- **MLX's cache, 1 %.** `--mlx-cache steps`, the default, bounds MLX's cache before each step at
  what a step of its kind has taken (since 116da2d), for a decoding step about 0.05 GiB. A
  snapshot of Qwen3.5-9B's state is 50 MiB, and a sequence that ends a block of generated tokens
  lets go of the snapshot it kept at the block before and keeps one at this one: with the cache
  at its limit, MLX gave the first one's buffers back to the system as they were let go of, and
  made the second one's anew. Without the bound (`--mlx-cache off`) a decoding step is 0.15 ms
  shorter, with or without the prefix cache's limit, and the peak is the same.
- **The change**: a step that keeps snapshots raises the limit by their bytes until the next step
  sets it (`BatcherOptions::fit_mlx_cache`), before it lets go of what goes for them: their
  buffers stay in the cache for the new ones, which are of the same sizes. 176.6 and 176.5 tok/s,
  15.77 and 15.78 ms, as `--mlx-cache off`; the peak as before. Workload 1 the same (prefill 1177
  and 1177 tok/s against main's 1178 and 1176, decode 117.4 against 117.4 and 117.6); workload 2,
  the short requests' first token 469 and 478 ms (median) against 511 and 512, the long prompts'
  24.81 and 24.83 s against 24.66 and 24.86.
- **The rest, 1 %, not found** then; found since: MLX's command buffers ([Decoding steps at 8
  clients: MLX's command buffers](#decoding-steps-at-8-clients-mlxs-command-buffers)). With MLX's cache unbounded, a decoding step takes 15.50 to 15.58 ms
  with `--prefix-cache off`, the pools at 800 blocks all holding tokens, as at e69110b; 15.64 to
  15.82 ms with the default limit (2,480 blocks), with a limit of 1 GiB (480 blocks, fewer than
  that), and with no limit in pools made 2,480 blocks large at the start. Not the pools' size,
  nor the limit, nor the snapshots kept (0.88 to 9.32 GiB in the slower ones, 3.14 in the
  faster), nor the steps (as many, and the same prompt steps). The time is the GPU's: steps
  sent ahead.

Against mlx-lm's 177.3 and 178.2 tok/s of the 0.3.3 session, the change is 0.99 ×.

Files: [`bench/decode-033/`](bench/decode-033/): each run's `serve.json` under its name (`a` and
`b` main's rounds: `main` the defaults, `off` `--prefix-cache off`, `mlxoff` `--mlx-cache off`,
`offmlx` both; `room` this change; `p` the build that counts the steps: `pmain`, `pmlxoff`,
`poff`, `poffmlx` as above, `ppc1` `--prefix-cache 1 --mlx-cache off`, `pbig` the pools made
large at the start), the counted steps' first and last samples of each run at 8 clients
(`*.stats.jsonl`, `probe`: the microseconds and number of steps sent ahead, then after a prompt
step, then waited for), `holds.txt`, and the microbenchmark.

## The pools grown for cached blocks by an eighth

Under the prefix cache's limit the pools grow for cached blocks (since 4869fbc) by a quarter at
the least, and only when the limit has room for all of it. The snapshots kept after a growth count
against the same limit, so the blocks of the last growth that the limit then has no room to cache
stay free: on the Apple M3 Ultra 256 GB, at 8 clients after workloads 1 and 2, 2,480 blocks for
2,226 holding tokens, 1.11 ×, over the KV clause's 10 %
([The memory thresholds with the prefix cache apart](#the-memory-thresholds-with-the-prefix-cache-apart)).
The free blocks are one growth at most, so a smaller step leaves fewer; each growth copies the
pools, so a smaller step copies more often. This change grows them for cached blocks by an eighth
(`CACHED_GROWTH`); for held blocks they still grow by a quarter.

**How it was measured.** As in [the section above](#decoding-steps-at-8-clients-mlxs-cache-and-the-snapshots)
(Qwen3.5-9B-4bit at `8b2b98c`, `bench.py run --workloads 1,2,3 --runs 5`, a new server for every
run, one run a hold of a lock of the machine, at least 90 s between holds, the builds in turns),
each build as 0.3.3's. First on main at 618029b, by a quarter (main), an eighth and a sixteenth,
two rounds; workload 1 alone three more rounds of main and the eighth, and of the eighth without
MLX's cache emptied after a growth. Then on main at f2ac2ad (the snapshots' buffers kept in MLX's
cache), main and the eighth, three rounds; in the first, main's 8 clients read 154 to 157 tok/s
in all five runs and its 4 clients' fifth run 124 (the load average 6.8 at the hold's start:
another user's work on the machine), so that round's main is left out of the comparisons below.
Load averages 1.8 to 3.0 at the starts and ends of the other holds.

**On 618029b.** Workload 3 at 8 clients as in the sections above; prefill the median of workload
1's five 4,096-token prompts.

| Growth for cached blocks | pool, blocks (holding tokens) | pool / holding | peak without what is kept, GiB | 8 clients, tok/s | 4 clients, tok/s | prefill, tok/s |
|---|---|---|---|---|---|---|
| a quarter (main) | 2480 (2226) | 1.114 | 6.54, 6.53 | 176.0, 175.8 | 136.9, 136.9 | 1178, 1177, 1177, 1176 |
| an eighth | 2384 (2226) | 1.071 | 6.43, 6.45 | 175.6, 175.7 | 136.9, 136.8 | 1172, 1173, 1173, 1173, 1175 |
| a sixteenth | 2256 (2226) | 1.013 | 6.31, 6.30 | 175.7, 175.7 | 135.5, 135.4 | 1169, 1170 |
| an eighth, MLX's cache not emptied | | | | | | 1172, 1173, 1173 |

The first round of main read workload 1 at 1,112 tok/s (decode 96.1) under another user's load
(7.4 at the hold's start) and is left out of its prefill; its workload 3 was as in the second
round.

**On f2ac2ad**, the rounds in which both ran clean:

| Build | pool / holding | peak without what is kept, GiB | peak, GiB | 8 clients, tok/s | time per output token, ms | 4 clients, tok/s | prefill, tok/s | decode, tok/s |
|---|---|---|---|---|---|---|---|---|
| main | 2480 / 2226, 1.114 | 6.55, 6.53 | 13.46, 13.50 | 176.5, 176.5 | 15.78, 15.78 | 137.1, 137.0 | 1178, 1176 | 117.4, 117.3 |
| an eighth | 2384 / 2226, 1.071 | 6.33, 6.43, 6.38 | 13.39, 13.48, 13.37 | 176.4, 176.3, 176.3 | 15.76, 15.78, 15.78 | 137.1, 137.1, 137.1 | 1174, 1172, 1173 | 117.2, 117.2, 117.2 |

- **The KV clause** is met: 2,384 blocks for 2,226 holding tokens, 1.07 ×, from 1.11 ×. A
  sixteenth gives 1.01 × but reads 4 clients 1 % slower and prefill 0.6 % slower.
- **Peak memory without what is kept**: 6.33 to 6.45 GiB in five runs, 0.1 GiB under main's,
  1.02 to 1.04 × the Swift server's 6.19 and 6.18 of the 0.3.3 session: still missed. The peak
  with it is the same (the cache is at its limit, 6.96 GiB, in every run).
- **Prefill is 0.3 % slower**: 1172 to 1175 tok/s in eight runs against main's 1176 to 1178 in
  six, across both sessions. While workload 1's prompts are read the pools grow for the blocks the
  earlier prompts left cached, an eighth at a time, so more often, and each growth is a copy of
  the pools. Not emptying MLX's cache after a growth gives the same 1172 to 1173: the copies are
  the cost.
- **8 clients** read 176.3 to 176.4 tok/s against main's 176.5, the time per output token the
  same (15.76 to 15.78 ms against 15.78). 4 clients and decode as main.
- **Workload 2**, the short requests' first token at the median: 352 to 510 ms against main's 293
  to 512. Ten probes a run fall at about 250 or about 510 ms, by where they arrive among the long
  prompts' steps, so the median moves between the two in both builds; at the 95th percentile
  592 to 608 ms in four of five runs of the eighth (main 586 to 623), and 1,048 ms in one, whose
  slowest probe waited 1.37 s. The long prompts' first token 24.59 to 24.93 s against 24.81 to
  24.86.

Files: [`bench/growth-033/`](bench/growth-033/), each run's `serve.json` under its name (`a`, `b`
the rounds on 618029b: `main`, `g8`, `g16`; `w1` to `w3` workload 1 alone: `main`, `g8`, `g8nc`
without MLX's cache emptied; `h1` to `h3` the rounds on f2ac2ad: `f2` main, `f2g8` the eighth),
and `holds.txt`.

## Decoding steps at 8 clients: MLX's command buffers

The rest of the 1 % that [the section
above](#decoding-steps-at-8-clients-mlxs-cache-and-the-snapshots) did not find is in MLX's command
buffers. MLX ends a command buffer and starts the next once it holds more than 50 operations, or
inputs of more than 50 MiB (on a Max or an Ultra; 40 and 40 on the other chips of a Mac), each
input counted once, at its whole size: the weights and the pools of keys and values count with the
rest. With the prefix cache's pools a decoding step of Qwen3.5-9B at 8 clients was cut into 8 more
buffers than with `--prefix-cache off`, and took 1 % longer; with MLX's limit on the inputs out of
the way the two are within 0.3 % (15.48 and 15.51 ms against 15.47 in the quiet runs), and both
faster. This change lifts it for the steps that only
decode (`BatcherOptions::decode_buffer_megabytes`, 4096 MiB by default; `--decode-buffer-mb` in
`examples/serve`, `off` for MLX's limit): 1.6 % shorter decoding steps at 8 clients, for MLX's peak
0.09 GiB higher. The steps that read prompts keep MLX's limit. A program's `MLX_MAX_MB_PER_BUFFER`
is kept for every step. Off by default since 0.3.5: a conversation's next turn starts later with
it ([The command buffers' limit and a conversation's next
turn](#the-command-buffers-limit-and-a-conversations-next-turn)).

**How it was measured.** The Apple M3 Ultra 256 GB, Qwen3.5-9B-4bit, `bench.py run --workloads
1,2,3 --runs 5`, a new server for every run, one run a hold of a lock of the machine, at least 90 s
between holds, the settings in turns. Main at 8b21c7f, and this change on it, built as 0.3.3's. The
machine was shared that day: runs whose rate at 8 clients was below 175 tok/s (153 to 173; the
others 176.0 to 177.7) are marked disturbed and left out, and from workload 1's figures runs whose
decode rates differed by more than 5 % (load averages up to 12 at the starts and ends of their
holds). For the trace, Xcode's `xctrace record --template "Metal System Trace" --attach <pid>
--time-limit 40s` over the 8-client part of workload 3, and the GPU's interval of each command
buffer from `xctrace export` (the `metal-gpu-intervals` table), read by
[`buffers-033/gpu_iv.py`](bench/buffers-033/gpu_iv.py): the plain decoding steps found by their
pattern of buffers, 553 and 571 of them.

**Where the time went.** Main at its defaults against `--prefix-cache off --mlx-cache off`, 8
clients:

| | defaults | both off |
|---|---|---|
| The pools, blocks | 2,384 | 800 |
| Command buffers in a decoding step | 43 | 35 |
| A decoding step on the GPU, µs: mean (median) | 15,464 (15,600) | 15,319 (15,420) |
| Its first 6 buffers, µs | 2,811 | 2,801 |
| Each of the 7 groups of buffers after them, µs | 1,786 to 1,788 | 1,756 to 1,764 |
| The GPU idle within a step, µs | 84 | 78 |

The 145 µs are spread over the groups, 25 µs each, a group of 5 buffers where the other has 4. At 4
clients the same 8 more buffers cost 3 µs a group (1,642 to 1,644 µs against 1,634 to 1,642). Which
inputs end the extra buffers is not taken apart: at 800 blocks a layer's keys and values are 100
MiB, over the limit too. What is certain is the limit: without it, a step is as fast with the
prefix cache's pools as without them.

**Measured.** Workload 3 at 8 clients, the median of five runs each; the peak and the peak without
what is kept as in [The memory thresholds with the prefix cache
apart](#the-memory-thresholds-with-the-prefix-cache-apart), MLX's peak from `/v1/stats`:

| Build, setting | runs | time per output token, ms | tok/s | peak, GiB | without what is kept, GiB | MLX's peak, GiB |
|---|---|---|---|---|---|---|
| main, defaults; this change with `--decode-buffer-mb off` | 4 | 15.74 to 15.78 | 176.3 to 176.5 | 13.47 to 13.77 | 6.36 to 6.48 | 12.80 |
| this change, defaults (4096) | 4 | 15.49 to 15.54 | 177.3 to 177.4 | 13.52 to 13.97 | 6.39 to 6.46 | 12.89 |
| this change, `--decode-buffer-mb 1024` | 2 | 15.51, 15.52 | 177.3, 177.3 | 13.62, 13.96 | 6.46, 6.46 | 12.89, 12.90 |
| this change, `--decode-buffer-mb 256` | 2 | 15.51, 15.52 | 177.4, 177.5 | 13.62, 13.62 | 6.48, 6.43 | 12.89 |
| `MLX_MAX_MB_PER_BUFFER=100000`, every step | 3 | 15.48 to 15.70 | 176.0 to 176.6 | 13.62 to 13.97 | 6.43 to 6.47 | 12.89 to 12.92 |
| `MLX_MAX_MB_PER_BUFFER=100000`, both caches off | 2 | 15.47, 15.47 | 177.7, 177.7 | 9.88, 9.98 | 6.45, 6.44 | 9.33 |

- **Decoding steps** are 0.23 ms shorter, 1.6 %, from 256 MiB up alike, and as short as with the
  limit lifted for every step: the steps that read prompts gain nothing measured from it. Main with
  both caches off, without the limit, is 15.47 ms (15.60 to 15.62 with it, at 618029b, in the
  section above): the limit costs that step too, less.
- **MLX's peak** is 0.09 GiB higher in every run: a decoding step's arrays are kept until their
  buffer has run, and a buffer holds more of them. The process's peak takes a few values, 13.47 to 13.77 GiB in main and 13.52 to
  13.97 with the change; without what is kept for later requests, the same.
- **Workload 1** the same: prefill 1169 to 1175 tok/s against 1173 to 1174, decode 115.1 to 117.5
  against 117.4 to 117.6 (the two lowest in holds that ended or started at load averages of 7.5 and
  12.3; 117.4 and 117.5 in the quiet ones). **Workload 2**: the short requests' first token at the
  median 351 to 503 ms against 352 to 511 (each probe falls at about 250 or about 510 ms, as
  before); the long prompts' 24.57 to 24.76 s against 24.60 to 24.88.

Files: [`bench/buffers-033/`](bench/buffers-033/): each run's `serve.json` under its name (`e1`,
`e2` main's build and the variable: `slow` the defaults, `slowmb` with `MLX_MAX_MB_PER_BUFFER`,
`fast` both caches off, `fastmb` both off with the variable; `b1`, `c1` to `c3` this change: `new`
its defaults, `off` `--decode-buffer-mb off`, `env` the variable; `d1`, `d2` this change at `256`,
`1024`, `4096` and `off`; disturbed: `b1-new`, `b1-off`, `c2-off`, `c3-off`, `c2-new`, `e1-fast`,
`e2-slowmb`, and `e1-fastmb` in workload 1), `holds.txt`, the trace's figures (`trace-summary.txt`)
and the script that reads them.

## The command buffers' limit and a conversation's next turn

0.3.4's numbers ([numbers.md](numbers.md)) put the first token of a conversation's fourth turn
later than 0.3.3's on both machines: at the median 139 ms against 134 to 135 on the Apple M3 Ultra
256 GB, 135 to 136 against 126 to 127 on the Apple M6 32 GB. With `--decode-buffer-mb off` it is
135 and 127 ms: lifting MLX's limit for the steps that only decode ([the section
above](#decoding-steps-at-8-clients-mlxs-command-buffers)) costs it 3 % and 7 %. What the lift gave
in the same rounds, at 8 clients: 177.3 to 177.5 tok/s against 176.3 on the M3 Ultra, and nothing
on the M6 (104.4 to 106.3 against 105.3 to 106.3). `BatcherOptions::decode_buffer_megabytes` is
`None` by default since 0.3.5; `--decode-buffer-mb 4096` in `examples/serve` keeps the lift for a
server on a Max or an Ultra that decodes for many clients at once.

**How it was measured.** The M3 Ultra, Qwen3.5-9B-4bit at `8b2b98c`, 0.3.4 (37abc79) built as
its release. Workload 4 alone, `bench.py run --workloads 4 --runs 10`, a new server for every run,
one run a hold of a lock of the machine, 95 s between holds, the settings in turns, two rounds.
Then [`buffers-034/turn4probe.py`](bench/buffers-034/turn4probe.py), which runs workload 4's
conversations, 12 a run, and reads `/v1/stats` before the fourth turn, which asks for one token,
and 0.3 s after it; the fourth turn sent as soon as the third's answer has ended, or 0.5 s later.

| Setting | workload 4: the fourth turn's first token, ms (median of 10) | the script, sent at once | the script, 0.5 s later |
|---|---|---|---|
| 0.3.4's defaults (4096) | 140.8, 139.6 | 138.6, 138.8 | 140.1, 139.9 |
| `--decode-buffer-mb 64` | 136.3, 136.2 | | |
| `--decode-buffer-mb off` | 136.1, 135.6 | 135.1, 135.1 | 139.9, 139.8 |

- **The fourth turn is one step** that reads 100 new tokens after the conversation's cached ones:
  139.3 to 139.7 ms by the counters' `prompt_micros`, 0.5 s after the third answer, in both
  settings. (The script's runs that sent it at once read the counters before the server had
  published them: their first tokens only.) That step runs under MLX's limit in both settings;
  what differs is what the GPU ran just before it, decoding steps in fewer and larger command
  buffers. Sent at once, the step is 4 to 5 ms faster after decoding steps run under MLX's limit,
  and about 1 ms faster after those of 4096 MiB; 0.5 s later, neither. Why the larger buffers
  leave it slower is not taken apart (the GPU's clock is a guess, not measured).
- **64 MiB** is as fast as `off` here. At 8 clients the lift's gain was measured from 256 MiB up,
  not at 64.

Files: [`bench/buffers-034/`](bench/buffers-034/): workload 4's runs (`w4/`: `new` 0.3.4's
defaults, `off` and `mb64` the settings, `1` and `2` the rounds), the script's rows (`probe/`
sent at once, `probe-gap/` 0.5 s later), and the script.

## Qwen4 at 0.3.5: the README's figures

`mlx-community/Qwen4-35B-A3B-oQ3e-mtp` at `ef6dc3d` on MLX RT 0.3.5 (`0803630`), `examples/serve`
built with the `size` profile and run at its defaults: the multi-token-prediction head proposes
tokens, and the n-gram table stays in the checkpoint's files, read by row. `tools/bench/bench.py
run --workloads 1,3,4 --runs 5`. The prompts are counted with the `tokenizer.json` of
`mlx-community/Qwen3.5-9B-4bit`, because the Qwen4 checkpoint has none of its own. Each round is
one hold of a lock of the machine, with 60 s (M6) or 95 s (M3 Ultra) between holds. Medians of
five runs:

| Measure | M6 32 GB, round 1 | round 2 | M3 Ultra 256 GB, round 1 | round 3 | round 2, set aside |
|---|---:|---:|---:|---:|---:|
| One stream: decode, tok/s | 75.8 | 75.7 | 169.0 | 167.2 | 136.8 |
| One stream: a 4096-token prompt read, tok/s | 1386 | 1380 | 2101 | 2086 | 2070 |
| 4 clients: output, tok/s | 98.2 | 97.2 | 181.0 | 188.3 | 188.1 |
| 8 clients: output, tok/s | 129.2 | 129.9 | 197.9 | 200.3 | 197.4 |
| 8 clients: time per output token, ms (p95) | 38.0 | 37.3 | 25.2 | 24.6 | 25.9 |
| 8 clients: peak memory, GiB | 19.70 | 19.71 | 26.74 | 26.51 | 26.75 |
| A conversation's fourth turn: first token, ms (median) | 251 | 250 | 97 | 97 | 98 |
| The same prompt sent cold: first token, ms (median) | 1688 | 1664 | 1138 | 1150 | 1137 |
| From launch to the first token, s | 4.00 | 3.92 | 0.67 | 2.66 | 0.74 |

- **The M3 Ultra's second round is set aside.** Its five single-stream runs read 172.7, 162.2,
  136.8, 90.2 and 90.9 tok/s, the last two at about half the rate of the others and of the first
  round's (163.3 to 174.8). A third round was run an hour later (164.5 to 175.3). The README gives
  rounds 1 and 3.
- In the third round the M3 Ultra's launch took 2.66 s to the first token, against 0.67 and
  0.74 s in the other two. What it waited for was not looked into.
- **The animation** (`tools/readme-media/record.py chat`, [its README](../tools/readme-media/README.md)
  has every run): runs 2 to 5 read 60.6 to 61.5 pieces a second on the M6 and 126.6 to 129.1 on the
  M3 Ultra. The first token came after 88 to 89 ms and 69 to 77 ms. At 0.3.3 the M3 Ultra read 128
  to 130 ([above](#qwen4-one-stream-at-033)). The M6 was last recorded at 4869fbc, at 56.0 to 57.1.
  The peak footprint of the server's process after the runs was 19.13 GB on the M6 and 19.40 GB on
  the M3 Ultra.
- Workload 1's stream and the animation's answer are different texts: on the M6 the one decodes
  at 76 tokens a second and the other at 61.

Files: [`bench/qwen4-0.3.5/`](bench/qwen4-0.3.5/), each round's `serve.json` and the server's log
(`m6/bench-1`, `m6/bench-2`, `m3-ultra/bench-1` to `bench-3`), and the recordings of the animation
in `tools/readme-media/recordings/chat-m6.json` and `chat-m3-ultra.json`.

## Copies of a request's own tokens (`--copy`)

`examples/serve` now proposes, by default, a copy of a request's own tokens where they repeat a
long run ([`CopyLookup`](../crates/mlx-rt/src/serve/speculate.rs)): where the request's last 12
tokens occurred earlier in its prompt or output, the tokens that followed them there, 8 at
first, twice as many after a copy that held whole, 16 at most; after four copies in a row of
which nothing held, eight steps go without. Beside a model that proposes tokens itself (Qwen4's
head, a draft model) a copy is read in place of the model's proposal at that step, and the
model's own proposals keep the length they have without copies
([`Proposer::model_tokens`](../crates/mlx-rt/src/serve/speculate.rs)). For any other model
copies are asked for where they pay, as prompt lookup is. `--copy off` for none;
`--copy-match`, `--copy-first`, `--copy-tokens` for the sizes. A proposed token is given out
only where it is the model's own choice; every answer below at the default sizes is the answer
without copies.

### Why not prompt lookup beside the head

`--prompt-lookup on` beside Qwen4's head shares `--num-draft-tokens` with it: the head then
chains up to 10 tokens of its own wherever the lookup finds nothing, and pays for them on free
text. On the Apple M6 32 GB with the chat prompts below (decode tok/s, round 1 / round 2):

| Qwen4-35B-A3B-oQ3e-mtp, M6 | rename | code (2) | arithmetic (2) | JSON | explain (2) |
|---|---:|---:|---:|---:|---:|
| head alone | 77.5 / 77.5 | 70.8–72.7 | 69.2–74.4 | 72.4 / 72.4 | 60.5–63.6 |
| `--prompt-lookup on` (3 tokens) | 111.6 / 131.1 | 61.5–68.8 | 56.9–62.1 | 58.3 / 59.1 | 48.9–55.8 |
| `--prompt-lookup-min 12 --prompt-lookup-max 12` | 161.1 / 92.4 | 62.6–69.0 | 59.0–70.0 | 64.9 / 72.3 | 49.2–60.5 |
| the same, `--prompt-lookup-min 8 --prompt-lookup-max 8` | 161.2 / 161.6 | 60.2–68.7 | 59.1–62.7 | 63.3 / 63.1 | 48.3–54.7 |
| 12, with `--speculation always` | 140.5 / 140.3 | 31.9–32.4 | 32.7–35.2 | 36.4 / 36.3 | 30.3–31.1 |

A copy needs a long match, so it is rarely tried on free text, and the head's proposals keep
their length.

### How it was measured

2026-12-29. `tools/bench/chat_mix.py` starts the server, warms it up, and sends eight chat
prompts, greedy, thinking off, 256 tokens at most: two to write code, one to rename a class in
70 lines of given code and output all of it ("rename"), two arithmetic word problems, a receipt
to turn into JSON, and two explanations (English, Chinese). Each prompt alone (decode tok/s:
completion tokens after the first over the time from the first to the last), then the eight
four at a time (all completion tokens over the wall time). Two rounds, the second in the
reverse order of the configurations. `tools/bench/bench.py` workloads 1, 3, 6 and 9, three
runs each, two rounds.

- Apple M6 32 GB, macOS 27.0.1: `Qwen4-35B-A3B-oQ3e-mtp` (revision ef6dc3d), its head on as by
  default; the DFlash2 draft `incoai/Qwen4-35B-A3B-DFlash2` (revision c5a9152) with
  `--drafter dflash2`.
- Apple M3 Ultra 256 GB, macOS 26.4.1: `mlx-community/Qwen3.5-9B-4bit`, which proposes nothing
  itself (copies alone, `--copy on`, now the default).

### Qwen4 with its head, M6

Decode tok/s, round 1 / round 2:

| | code-iso | code-lru | rename | train | shop | JSON | explain | explain-zh | four at a time (two groups) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `--copy off` | 73.1 / 72.8 | 71.1 / 70.9 | 78.3 / 77.6 | 70.1 / 69.5 | 75.0 / 74.5 | 73.1 / 72.7 | 63.6 / 63.4 | 60.8 / 60.3 | 121.6, 112.2 / 120.9, 111.2 |
| copies (the default) | 73.8 / 73.8 | 70.8 / 70.8 | **189.0 / 189.3** | 69.2 / 69.6 | 74.5 / 74.6 | 71.3 / 71.2 | 63.5 / 63.6 | 60.6 / 60.4 | 127.9, 111.1 / 127.3, 111.1 |
| `--copy-match 8` | 72.4 / 72.3 | 71.0 / 70.9 | 184.8 / 184.6 | 69.6 / 69.5 | 74.6 / 74.3 | 72.6 / 72.9 | 63.7 / 63.7 | 60.4 / 60.7 | 122.0, 110.4 / 123.0, 110.1 |
| `--copy-tokens 8` | 73.7 / 73.7 | 70.7 / 70.8 | 156.4 / 156.2 | 69.6 / 69.6 | 74.5 / 74.5 | 71.2 / 71.1 | 63.6 / 63.7 | 60.6 / 60.5 | 123.8, 110.9 / 124.0, 111.4 |

The rename prompt 2.4 times as fast; the others within 1 %, but JSON 2 % slower. Every answer
with copies is the answer without. With `--copy-match 8` one answer of the eight parts from the
one without, as a step that reads several tokens can where two tokens score alike
([above](#speculative-decoding-prompt-lookup-and-a-draft-model)), and the rename prompt gains
less: the match stays at 12. `--copy-tokens 8` gains less too: copies go on to 16.

`tools/bench/bench.py` (median of three runs, round 1 / round 2):

| Qwen4, M6 | `--copy off` | copies |
|---|---:|---:|
| 1. decode, tok/s | 77.0 / 76.4 | 76.3 / 76.5 |
| 3. 4 clients, tok/s | 99.6 / 99.3 | 99.3 / 99.3 |
| 3. 8 clients, tok/s | 130.3 / 127.9 | 128.5 / 128.4 |
| 3. peak footprint at 8 clients, GiB | 19.64 / 19.68 | 19.68 / 19.62 |
| 6. a text to repeat, decode tok/s | 76.8 / 77.3 | **215.0 / 215.3** |
| 6. a story to write, decode tok/s | 54.5 / 55.2 | 55.1 / 55.2 |
| 9. 2 clients: the one repeating a text / the other, tok/s | 47.1 / 42.0, 47.7 / 42.6 | **130.1 / 47.0, 129.3 / 46.9** |
| 9. 8 clients: the one repeating / the other seven, tok/s | 26.6 / 113.3, 18.6 / 114.5 | **45.1 / 115.8, 44.5 / 115.8** |

Beside other clients the request that repeats a text gains, and the others lose nothing.

### Qwen4 with the DFlash2 draft, M6

| | code-iso | code-lru | rename | train | shop | JSON | explain | explain-zh | four at a time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `--copy off` | 84.9 / 87.8 | 118.5 / 117.5 | 135.4 / 136.5 | 106.2 / 106.8 | 119.4 / 120.6 | 134.0 / 137.8 | 62.5 / 63.3 | 51.9 / 52.1 | 135.1, 95.5 / 134.9, 95.7 |
| copies | 88.3 / 88.2 | 119.1 / 118.0 | **219.3 / 218.4** | 107.4 / 106.9 | 119.4 / 119.9 | 138.8 / 138.8 | 63.3 / 63.2 | 52.0 / 51.7 | 151.1, 94.9 / 143.1, 94.9 |

The rename prompt 1.6 times as fast, the others as fast or faster, the same answers.

### Qwen3.5-9B, no head, M3 Ultra

| | code-iso | code-lru | rename | train | shop | JSON | explain | explain-zh | four at a time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no proposals | 114.9 / 118.3 | 117.0 / 118.3 | 116.4 / 116.3 | 117.1 / 117.1 | 117.3 / 116.9 | 116.7 / 116.4 | 117.4 / 116.9 | 118.4 / 117.6 | 224.6, 239.2 / 236.3, 239.6 |
| copies | 117.2 / 117.3 | 117.2 / 117.0 | **369.6 / 368.5** | 117.3 / 117.0 | 117.3 / 116.9 | 116.9 / 116.5 | 117.2 / 117.3 | 118.3 / 118.5 | 238.1, 239.6 / 236.1, 240.1 |

The rename prompt 3.2 times as fast, the others as fast, the same answers. Copies alone are
asked for where they pay (`--speculation adaptive`), so the steps of free text are plain steps.

### Files

[`docs/bench/copy/`](bench/copy/): `chat-*.json` (`chat_mix.py`, every answer and the
speculation counters around each prompt) and `bench-*.json` (`bench.py`).

## A prompt read alone, snapshots inside a prompt, turn points: serve's defaults

`examples/serve` now reads a prompt that is all it has in pieces of 2,048 tokens
(`--alone-step-tokens 2048`; it aimed at 1,000 ms a piece, 128 to 2,048 tokens), keeps no
snapshot of the state inside a prompt (`--snapshot-every off`; it kept one every 16 blocks),
and has every chat request without images name its turn points (`--turn-points on`: the end of a
leading system message, the start of each assistant message, where the answer starts; it was on
only with `--exact-resume on`). With `--disk-cache` the snapshots inside a prompt stay as they
were, every 16 blocks, as the disk tier resumes a prompt that shares only the start of one that
went to its files from them ([above](#snapshots-on-the-way-through-a-prompt-under-a-small-prefix-cache)).

Why: a snapshot inside a piece of a prompt splits the recurrence of the piece's gated delta
layers there, and the parts are copied in and joined again; and the snapshots inside a prompt
are the first to go when the prefix cache is full, once the snapshot at its end is kept. Under
the default prefix cache (a 32nd of the budget, 0.78 GiB on the machine below, where a snapshot of
Qwen4 with its block is 66 MB) a new conversation after one with the same long system prompt
found none of them, and read its prompt from the start. A turn point is kept as the end of a
prompt is, so the system prompt's end stays and the next conversation resumes there.

Measured on an Apple M6 32 GB with Qwen4-35B-A3B (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`) and
every other option at its default (the head proposing, copies on), two rounds with the builds in
turns. The prompts are [`chat_mix.py`](../tools/bench/chat_mix.py)'s long texts, numbered
sentences of random words, with one token out, by
[`shared_start.py`](../tools/bench/shared_start.py): two completions of about 20,500 tokens read
cold; and for two system prompts of about 8,200 tokens, three new conversations each, the system
prompt and a user message of about 2,100 tokens of its own (chat, thinking off): the first read
cold, the next two sharing only the system prompt with it. Time to first token, s, median
[range] of 4 cold completions, 4 first conversations and 8 later ones:

| | main | change |
|---|---:|---:|
| a completion of 20.5k tokens, cold | 16.14 [16.11..16.33] | 15.15 [15.12..15.26] |
| a new conversation, 10.3k tokens, cold | 8.01 [7.86..8.10] | 7.62 [7.45..7.83] |
| a new conversation after one with the same system prompt | 8.01 [7.92..8.06] | 1.83 [1.77..1.90] |

The completion is read at 1,268 tok/s on main and 1,351 with the change (6.5 % more).

Each change alone, in an earlier session of the same script and two rounds (time to first token,
s, as above):

| | 20.5k completion, cold | new conversation, cold | the next, same system prompt |
|---|---:|---:|---:|
| main | 16.10 [16.03..16.77] | 7.92 [7.52..8.14] | 8.05 [7.45..8.12] |
| snapshots off | 15.89 [15.57..16.18] | 7.79 [7.75..7.93] | 7.77 [7.72..7.83] |
| pieces of 2,048, snapshots off | 15.29 [15.10..17.51] | 7.73 [7.46..9.59] | 7.59 [7.46..9.28] |
| turn points | 16.27 [16.10..16.77] | 8.06 [7.96..8.18] | 1.86 [1.85..1.89] |
| snapshots off, turn points | 15.75 [15.58..16.34] | 7.81 [7.76..7.91] | 1.82 [1.77..1.91] |

And before it, completions alone read cold, of 20.5k and 4.1k tokens, 4 of each, two rounds:

| | 20.5k cold | 4.1k cold |
|---|---:|---:|
| main | 16.10 [16.06..16.65] | 2.83 [2.80..2.86] |
| pieces of 2,048 | 16.43 [16.09..16.68] | 2.81 [2.79..2.83] |
| pieces of 2,048, snapshots every 64 blocks | 15.95 [15.71..16.29] | 2.79 [2.76..2.82] |
| pieces of 2,048, snapshots off | 15.29 [15.07..15.60] | 2.73 [2.72..2.75] |

Pieces of 2,048 pay only with no snapshots inside the prompt; with one every 64 blocks (2,048
positions) the 20.5k prompt was still 4 % slower to read than with none.

`bench.py run --workloads 1,2,3,4 --runs 3`, the same builds, two rounds (round 1 / round 2):

| Measure | main | change |
|---|---:|---:|
| 1. decode, tok/s (median) | 75.9 / 76.1 | 76.0 / 75.8 |
| 1. prefill 4096, tok/s (median) | 1446 / 1428 | 1446 / 1433 |
| 2. TTFT of the short request, ms (median) | 360 / 293 | 320 / 292 |
| 3. 4 clients, tok/s (median) | 98.1 / 97.9 | 98.0 / 99.2 |
| 3. 8 clients, tok/s (median) | 128.9 / 128.7 | 129.5 / 129.5 |
| 3. 8 clients, time per output token, ms (p95) | 37.4 / 37.5 | 37.5 / 37.4 |
| 3. peak footprint at 8 clients, GiB | 19.70 / 19.62 | 19.78 / 19.79 |
| 3. the same without what the prefix cache keeps, GiB | 18.92 / 18.92 | 19.06 / 18.86 |
| 3. KV pool / blocks holding tokens (running or kept) | 1.05 / 1.05 | 1.08 / 1.08 |
| 3. KV pool / bytes of the run's tokens | 1.35 / 1.35 | 1.75 / 1.75 |
| 4. turn 4 TTFT, ms (median) | 250 / 250 | 250 / 251 |
| 4. same prompt cold, ms (median) | 1672 / 1654 | 1597 / 1595 |

The rates and times are the same. The peak at 8 clients is 0.08 to 0.17 GiB higher: the pool
grew to 560 blocks against 432 (199 of them cached for later requests against 93), with the same
0.74 GiB of snapshots kept, and it is 1.08 times the blocks that hold tokens against 1.05, within
the 10 % of the KV clause.

What a request no longer finds: a completion (which names no turn points) or a chat request
with images that shares only the start of an earlier prompt, under a prefix cache large enough
to have kept the snapshots inside it; `--snapshot-every 16` keeps them as before.

Files: [`docs/bench/prefill-defaults/`](bench/prefill-defaults/): `prompts-*` the first table,
`each-*` the second, `cold-*` the third (an earlier version of the script, which also asked short
questions after each cold completion; those resumed at its end in every build and are left out),
`bench-*` the fourth.

## Qwen4's quantized checkpoint against its BF16 release (`kl`)

`examples/qwen4`'s `--bin kl` measures how far a checkpoint's distributions of the next token are
from a reference's over a text: it writes the reference's log-probabilities to a file
(`--write-base`), and scores a checkpoint against such a file (`--base`): the mean
Kullback-Leibler divergence over the scored positions with its standard error and percentiles,
how often the most likely token is the reference's, and both perplexities. The file is in the
format of llama.cpp's `llama-perplexity --kl-divergence-base`, with its scoring, so a file
written by either scores in the other. Each chunk of `--ctx` tokens is read from an empty cache
and the positions of its second half are scored.

The reference: `Qwen/Qwen4-35B-A3B` as released (BF16, 114 GB), its shards converted one at a
time to the layout of the quantized checkpoints by
[`examples/qwen4/tools/bf16_layout.py`](../examples/qwen4/tools/bf16_layout.py) (111 GB without
the vision tower and the proposal head). The texts, as token ids by
[`kl_tokens.py`](../examples/qwen4/tools/kl_tokens.py):

- wiki: the raw WikiText-2 test file (`wiki.test.raw`, 297,193 tokens); its first 65,536 tokens
  in 32 chunks of 2,048, and the 49,152 after them in 3 chunks of 16,384;
- code: Python 3.14.7's standard library (`kl_tokens.py code`, 138,584 tokens), its first
  32,768 tokens in 16 chunks of 2,048;
- zh: two Chinese novels from Project Gutenberg (`kl_tokens.py zh`, 122,992 tokens), the first
  32,768 in 16 chunks of 2,048.

`mlx-community/Qwen4-35B-A3B-oQ3e-mtp` against it on an Apple M3 Ultra 256 GB (the reference
scored against its own file: a divergence of 0 and the same most likely token everywhere):

| text | mean divergence | 99th percentile | most likely token the reference's | perplexity | reference's |
|---|---:|---:|---:|---:|---:|
| wiki, 2,048 | 0.1203 ± 0.0016 | 1.310 | 85.99 % | 6.787 | 6.667 |
| wiki, 16,384 | 0.1037 ± 0.0017 | 1.197 | 87.32 % | 5.187 | 5.077 |
| code | 0.1321 ± 0.0038 | 2.324 | 92.47 % | 1.999 | 1.947 |
| zh | 0.2152 ± 0.0038 | 2.383 | 87.15 % | 3.275 | 3.141 |

The reference's perplexity is that of its file, where log-probabilities more than 16 nats under
a row's highest are cut: scored as a checkpoint, the reference's perplexity over the first text
is 6.675.

The checkpoint's n-gram table is packed in 4 bits (groups of 32, 12.8 GB, read from the files
a row at a time). With the reference's table in its place (`bf16_layout.py table`), the rest
unchanged:

| text | mean divergence, 4-bit table | the reference's table |
|---|---:|---:|
| wiki, 2,048 | 0.1203 | 0.1192 (-0.9 %) |
| wiki, 16,384 | 0.1037 | 0.1022 (-1.4 %) |
| code | 0.1321 | 0.1271 (-3.8 %) |
| zh | 0.2152 | 0.1933 (-10.2 %) |

The table's 4 bits are a tenth of the divergence over the Chinese text, and little over the
English one. A reference's file is 0.5 MB a scored position (the 32 chunks of 2,048: 16 GB),
and scoring the 32 chunks took 54 s.

## A prompt read alone in the pieces that read it fastest: serve's default

`examples/serve` now reads a prompt that is all it has in pieces of 512, 1,024 or 2,048 tokens,
whichever has read such prompts fastest so far on that machine with that model
(`--alone-step-tokens 512-2048`, the default; [`ChunkSize::Fastest`](../crates/mlx-rt/src/prefill.rs)).
0.3.6 read them in pieces of 2,048 (`--alone-step-tokens 2048`,
[above](#a-prompt-read-alone-snapshots-inside-a-prompt-turn-points-serves-defaults)) and 0.3.5
aimed at 1,000 ms a piece (`--alone-step-ms 1000`). A request's first piece is sized as before,
by its time. `GET /v1/stats` gives the size of the next lone piece (`lone_piece`).

Why: on the M6, 0.3.6 read Qwen3.5-9B's prompts 9 % slower than 0.3.5 and its cold prompts 8 %
later ([numbers](numbers.md)); the pieces of 2,048 had been measured with Qwen4 only. 0.3.6 with
each of its new defaults put back, `bench.py run --workloads 1,2,4 --runs 5`,
`mlx-community/Qwen3.5-9B-4bit`, two rounds with the builds in turns (round 1 / round 2):

| Measure | 0.3.5 | 0.3.6 | `--alone-step-ms 1000` | `--turn-points off` | `--snapshot-every 16` | `--copy off` |
|---|---:|---:|---:|---:|---:|---:|
| 1. decode, tok/s | 30.1 / 30.1 | 30.2 / 30.0 | 30.0 / 30.0 | 30.0 / 30.0 | 30.0 / 30.1 | 30.1 / 30.1 |
| 1. prefill 4096, tok/s | 1111 / 1114 | 1017 / 1015 | 1123 / 1117 | 1016 / 1016 | 1005 / 1007 | 1018 / 1014 |
| 2. TTFT of the short request, ms (median) | 516 / 514 | 536 / 531 | 524 / 540 | 524 / 536 | 535 / 514 | 535 / 540 |
| 2. the same, p95 | 617 / 591 | 613 / 629 | 629 / 627 | 628 / 631 | 623 / 568 | 628 / 631 |
| 4. turn 4 TTFT, ms | 127 / 127 | 127 / 127 | 126 / 127 | 127 / 127 | 127 / 126 | 127 / 127 |
| 4. same prompt cold, ms | 2190 / 2185 | 2387 / 2422 | 2185 / 2189 | 2398 / 2399 | 2431 / 2433 | 2395 / 2397 |

Only the lone pieces: with them aimed at 1,000 ms again, 0.3.6 reads as 0.3.5 did.

How the size is chosen, from the batcher's time of each lone piece:

- The sizes: `min`, twice `min` and so on below `max`, and `max`; 512, 1,024 and 2,048 here.
- Each is tried on two pieces first, up from the smallest and back down (512, 1,024, 2,048,
  2,048, 1,024, 512), so that on the whole the sizes are tried as far into their prompts.
- Only a piece of the size asked for counts, with its time per token and the position of its
  middle in its prompt; one cut short by the end of a prompt says nothing of its size.
- A piece's time per token grows with the tokens before it, which its attention reads. One slope
  over position, fitted within the pieces of each size and pooled (never below 0), takes each
  piece's time back to position 0, and a size counts with the best of its last 8 pieces so taken
  back: a piece read during a passing load does not move the choice. The size of the best is
  read.
- After every 32 pieces, one of the size tried longest ago, so that a size that became faster is
  found.

The size each machine settled on, by [`lone_piece.py`](../tools/bench/lone_piece.py): a new
server, 8 completions of about 10,300 tokens one after another, and the size after each:

| Machine, model | After each of the 8 prompts | Their first token, s |
|---|---|---|
| M6, Qwen3.5-9B | 512, 512, 1,024, 512, 512, 512, 512, 2,048 | 9.42 to 10.34 |
| M6, Qwen4-35B-A3B | 2,048 after each | 7.02 to 7.29 (8.51 the first) |
| M3 Ultra, Qwen4-35B-A3B | 1,024 after each | 4.89 to 4.99 (5.82 the first) |

On the M6 the 9B reads in pieces of 512 and 1,024 about as fast, and it moves between them; the
2,048 after the last prompt can be the piece of another size read after every 32. The 9B on the
M3 Ultra was not run: there every size reads it as fast (below). The first prompt of a server
reads its first pieces at each size in turn, and those of the slower sizes cost: on the M6 the 9B
read the first two 4,096-token prompts of workload 1 at 1,066 to 1,075 tok/s with the change and
the next three at 1,123 to 1,164.

### Qwen3.5-9B, M6

`bench.py run --workloads 1,2,4 --runs 5`, every lone piece fixed at a size, aimed at 1,000 ms,
and the fastest (the change), two rounds with the five in turns:

| Measure | 512 | 1,024 | 2,048 (0.3.6) | 1,000 ms (0.3.5) | fastest |
|---|---:|---:|---:|---:|---:|
| 1. decode, tok/s | 29.9 / 29.7 | 30.0 / 29.9 | 30.0 / 29.9 | 30.0 / 29.9 | 30.0 / 30.0 |
| 1. prefill 4096, tok/s | 1073 / 1176 | 1105 / 1146 | 991 / 1007 | 1059 / 1119 | 1127 / 1123 |
| 2. TTFT of the short request, ms (median) | 541 / 536 | 538 / 528 | 546 / 530 | 530 / 527 | 523 / 517 |
| 2. the same, p95 | 691 / 634 | 633 / 623 | 631 / 628 | 657 / 635 | 626 / 622 |
| 4. turn 4 TTFT, ms | 126 / 126 | 127 / 127 | 126 / 127 | 127 / 127 | 127 / 126 |
| 4. same prompt cold, ms | 2016 / 2075 | 2136 / 2159 | 2400 / 2413 | 2238 / 2191 | 2000 / 1993 |

1,000 ms first ran while the machine was not quiet (decode at 29.7 and 29.1 tok/s); the column
is its two rounds run again on their own. Workload 1's prefill drifts down within a round on this
machine (the five runs of 512 in round 1: 1,170, 1,104, 1,073, 1,063, 1,049 tok/s), so 512, 1,024
and the change read about as fast; 2,048 is 10 to 12 % slower than the change and its cold prompt
20 % later, 1,000 ms up to 6 % slower and its cold prompt 10 to 12 % later.

### Qwen3.5-9B, M3 Ultra

The same, two rounds; 512 not run:

| Measure | 1,024 | 2,048 (0.3.6) | 1,000 ms (0.3.5) | fastest |
|---|---:|---:|---:|---:|
| 1. decode, tok/s | 116.2 / 117.0 | 116.0 / 117.1 | 117.0 / 116.5 | 116.2 / 116.3 |
| 1. prefill 4096, tok/s | 1179 / 1179 | 1176 / 1176 | 1180 / 1181 | 1175 / 1179 |
| 2. TTFT of the short request, ms (median) | 520 / 520 | 520 / 521 | 519 / 519 | 518 / 518 |
| 2. the same, p95 | 731 / 731 | 711 / 712 | 732 / 731 | 731 / 1140 |
| 4. turn 4 TTFT, ms | 135 / 135 | 134 / 134 | 135 / 136 | 135 / 135 |
| 4. same prompt cold, ms | 2032 / 2032 | 2043 / 2041 | 2074 / 2074 | 2043 / 2040 |

Every size reads the 9B as fast here. Workload 2 again with 30 short requests a run
(`--runs 15`), two rounds, for the p95 of 1,140: median 519 / 535, 533 / 523 and 519 / 529 ms,
p95 708 / 714, 708 / 914 and 710 / 712 ms for 1,024, 2,048 and the change; the outliers fall on
any of them.

### Qwen4-35B-A3B, M6 and M3 Ultra

`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`, every other option at its default.
[`shared_start.py`](../tools/bench/shared_start.py) as above, time to first token, s, median
[range] of 4 cold completions, 4 first conversations and 8 later ones over two rounds:

| | 20.5k completion, cold | new conversation, cold | the next, same system prompt |
|---|---:|---:|---:|
| M6, 2,048 (0.3.6), round 2 only | 15.08 [15.08..15.09] | 7.28 [7.21..7.36] | 1.81 [1.70..1.85] |
| M6, 1,000 ms (0.3.5) | 15.58 [15.53..15.63] | 7.60 [7.38..7.66] | 1.80 [1.71..1.84] |
| M6, fastest | 15.15 [15.10..15.20] | 7.26 [7.11..7.55] | 1.77 [1.70..1.79] |
| M3 Ultra, 2,048 (0.3.6) | 9.74 [9.66..9.90] | 4.84 [4.79..4.85] | 1.09 [1.05..1.13] |
| M3 Ultra, 1,000 ms (0.3.5) | 9.61 [9.56..9.64] | 4.84 [4.82..4.85] | 1.09 [1.05..1.11] |
| M3 Ultra, fastest | 9.67 [9.64..9.70] | 4.85 [4.79..4.89] | 1.09 [1.06..1.16] |

On the M6 the first round of 2,048 found the model not yet in memory and read it from the disk
(53.78 s for the first cold completion, 21.22 s for the second); it is left out.

`bench.py run --workloads 1,2,4 --runs 3 --tokenizer <a tokenizer.json of the model>`, two
rounds:

| Measure | M6, 2,048 | M6, 1,000 ms | M6, fastest | M3 Ultra, 2,048 | M3 Ultra, 1,000 ms | M3 Ultra, fastest |
|---|---:|---:|---:|---:|---:|---:|
| 1. decode, tok/s | 76.8 / 76.8 | 76.6 / 76.9 | 77.0 / 77.0 | 170.7 / 165.9 | 171.9 / 170.7 | 173.0 / 172.6 |
| 1. prefill 4096, tok/s | 1458 / 1479 | 1485 / 1484 | 1493 / 1493 | 1994 / 1865 | 2138 / 2137 | 2125 / 2125 |
| 2. TTFT of the short request, ms (median) | 355 / 355 | 352 / 353 | 350 / 355 | 313 / 314 | 329 / 305 | 334 / 315 |
| 2. the same, p95 | 637 / 445 | 570 / 566 | 565 / 697 | 656 / 819 | 858 / 593 | 552 / 599 |
| 4. turn 4 TTFT, ms | 253 / 254 | 256 / 252 | 253 / 252 | 99 / 98 | 98 / 97 | 98 / 97 |
| 4. same prompt cold, ms | 1710 / 1671 | 1701 / 1673 | 1718 / 1733 | 1130 / 1128 | 1125 / 1124 | 1129 / 1128 |

The cold prompt of workload 4 on the M6 was 0.5 to 4 % later with the change.
Workloads 1 and 4 again, 5 runs, three rounds in turns (round 1 / 2 / 3):

| Measure | 2,048 | 1,000 ms | fastest |
|---|---:|---:|---:|
| 1. decode, tok/s | 74.9 / 75.7 / 75.8 | 75.6 / 75.6 / 75.6 | 75.7 / 75.1 / 75.6 |
| 1. prefill 4096, tok/s | 1349 / 1463 / 1460 | 1484 / 1515 / 1512 | 1450 / 1487 / 1493 |
| 4. turn 4 TTFT, ms | 261 / 251 / 251 | 252 / 250 / 250 | 255 / 251 / 253 |
| 4. same prompt cold, ms | 1749 / 1628 / 1618 | 1697 / 1667 / 1644 | 1699 / 1635 / 1619 |

In rounds 2 and 3 the change's cold prompt is as early as with 2,048 and 1.5 to 2 % earlier than
with 1,000 ms; the first round of 2,048 ran right after another job on the machine. The 4,096-token
prefill of 1,000 ms and of the change is within 2.3 % either way across the two sessions.

So the change reads each model about as fast as the best fixed size on each machine, where one
fixed size is 10 to 12 % slower on the M6 with the 9B (2,048) and 6 to 12 % on the M3 Ultra with
Qwen4 (2,048, at 4,096 tokens). The peak memory was not measured: workload 3, where
it is taken, runs no lone steps. A lone piece of 2,048 holds more than one of 512, and the change
takes 2,048 only where it reads fastest (`--fit-prompt-tokens` still bounds the largest).

Files: [`docs/bench/lone-pieces/`](bench/lone-pieces/): `causes-*` the first table, `m6-9b-*`,
`m3-9b-*` and `m3-9b-w2-*` the 9B's, `*-qwen4-shared-*` and `*-qwen4-bench-*` Qwen4's, and
`m6-qwen4-w14-*` the last; `chosen.txt` the sizes chosen.

## Open questions

- With Qwen4's experts in files, the first token after an idle time is 70 ms late on the M6 and
  reading one token a second does not help (docs above, "The first token after an idle time");
  whether the pages of the experts a request picks are what is lost, and whether reading more
  tokens keeps them, is not looked into. Until then the reads are not made there by default
  (`BatchModel::idle_work_helps`).
- Why the M6 reads Qwen3.5-9B slower in pieces of 2,048 than of 512 or 1,024, in mlx-lm too,
  while it reads Qwen4-35B-A3B fastest in pieces of 2,048, is not looked into; serve now
  measures which size reads fastest ([above](#a-prompt-read-alone-in-the-pieces-that-read-it-fastest-serves-default)).
- Workload 2 on the M3 Ultra with the first-piece rule (workloads 1, 3 and 4 and the gate are
  measured with it), and why workload 1's prefill drifts within a round on the M6 in some
  rounds.
- The batcher's largest step is larger with lone steps and yield points sending ahead (0.89 GiB
  against 0.60 to 0.69 on the M6), and MLX's cache was sized by it. Since the [fourth
  pass](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences) the cache is sized by the kind of step: between the steps that read prompts it
  keeps what decoding takes, 0.05 to 0.06 GiB on the M6, and the server's peak over workloads 1
  to 4 is 7.15 to 7.29 GiB where main's is 7.52 to 7.81. Fixed limits of 0.2 and 0.39 GiB
  bring main's to 7.35 and 7.38 GiB and cost nothing measured on workloads 1, 2 and 4. A lone
  step still takes up to 0.77 GiB, kept in the cache while lone steps follow one another. On the
  M3 Ultra with the fourth pass's changes: MLX's cache held at most 0.24 GiB over workloads 1
  to 4, where a lone step took up to 1.07 GiB (main not run in that hold).
- Tokens per second at 8 clients between sessions: the same code read 107.5 tok/s in one session
  and 104.0 in another, mlx-lm 93.0 and 92.8; the threshold, 1.15 ×, lies between them. Within
  one later session main read 107.2, 107.0, 104.3, 103.0 and 104.3 tok/s in five runs of workload
  3 (mlx-lm not run): the same spread inside a session. On 2026-12-09, in one session with
  mlx-lm in turns, 105.6 and 108.1 against 92.0 and 93.0: 1.148 × and 1.162 ×, the line between
  two rounds.
- The peak of main at 8 clients takes one of two values: 7.55, 7.33, 7.30, 7.54 and 7.30 GiB in
  five runs of workload 3 in one session, with the same pools, snapshots, budget and MLX's active
  memory in all five to 0.02 GiB. Found in the [fourth pass](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences): in some runs, with where
  the steps cut the prompts, a step that kept snapshots inside its piece held every gated delta
  layer's state at the place kept, for the rows that kept it, to the end of the step (about
  0.37 GiB at 8 clients). Gone with that pass: its peaks read 6.56 to 6.68 GiB in thirty-five
  runs of workload 3 alone.
- With the [fourth pass](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences),
  the kernel's peak at 8 clients is 0.30 GiB above MLX's in a server that ran workloads 1 and 2,
  and 0.25 GiB in one that ran workload 3 alone. What the other 0.05 GiB is, is not looked into.
- On the M6, built for macOS 26.2, tests failed that pass on CI (token sequences that differ from
  the expected ones): MLX computes float32 products and attention in TF32 there. At 0.4.0, 133 of
  1,052 fail with MLX's default and none with `MLX_ENABLE_TF32=0`, as
  [docs/build.md](build.md#from-source) now says to run them.
- Workload 2 sends each short request once the one before has ended, which while the long
  prompts are read is at the end of a step: its first token then depends on what a server does
  between handing out a step's tokens and taking in requests. With the fourth pass's changes
  fewer of them start in the next step, and it is 497 to 529 ms (the median of ten) against
  main's 431 to 529; sent at any point of a step, the two match (405 and 404 ms). Whether the
  workload should send them at random points instead is open.

  The same from 0.3.5 to 0.3.6 on the M3 Ultra (the median of ten from 351–487 ms to 514–522,
  the p95 from 587–588 to 667–713): each short request's first token came at one of a few times
  about 130 ms apart (near 260, 390, 510 and 640 ms), and which of them the ten mostly came at
  decided the median: from 0.3.6 on, most came at 510 ms. Put back one at a time on 0.4.0, the
  copies (`--copy off`) and the turn points (`--turn-points off`) left the median at 508–528 ms.
  With each short request sent 2 to 3 s after the one before (at random), forty a run, two runs
  each:

  | | first token, mean (ms) | median (ms) | long prompts read, tok/s |
  |---|---:|---:|---:|
  | 0.3.5 | 390–404 | 370–392 | 918–921 |
  | 0.4.0 | 384–409 | 407–413 | 941–949 |
  | 0.4.0 `--snapshot-every 16` | 372–408 | 384–400 | 916–920 |
  | 0.4.0 `--step-ms 200` | 297–396 | 266–321 | 872–903 |
  | 0.4.0 `--step-ms 150` | 229–285 | 209–260 | 780–803 |

  (the last column: the 8192-token prompts the three clients had read, over the run's length).
  At random points 0.4.0's short requests wait as long as 0.3.5's, and its long prompts are read
  2 to 3 % faster; a shorter step target trades the one for the other. Since, workload 2 waits 0
  to 1 s at random before each short request, beyond 2 s from the one before's start and beyond
  its end, twenty a run (`tools/bench/bench.py`), and `release_numbers.py` does not compare them
  with those sent without the wait. Sent 2 to 3 s after the one before started, at random but
  with no wait after its end, twenty against 0.4.0 came as before (median 531 ms, ten of them at
  508 to 536): sent as the one before ended, above.
- Start-up against the Swift server: its first token came 0.85 s after its launch in the first
  session and 0.31 to 0.38 s after it in every start recorded since, serve's 0.60 to 0.66 s. Each
  is one start a run; the first session's ratio (0.77 ×) has not been seen again.
- A step measured with the snapshots of generated tokens: 0.60 GiB at the most with the defaults
  on main where the third memory pass, without them, read 0.20 to 0.25 GiB, and MLX's cache is
  sized by it. Found in the [fourth pass](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences): a step that kept snapshots inside its piece
  (above), and, after workloads 1 and 2, an idle batcher's copy of its pools made smaller,
  measured as a decoding step; neither is measured so since. A decoding step at 8 clients takes
  48 to 57 MiB in four servers of five with the defaults; in the fifth, 125 MiB, and 98 and 249
  with `--prefix-cache 0.39` and `0.2`: which step that was is not looked into.
- The prefix cache's default share (a 32nd of the budget now): workload 4 does not see the
  difference from an eighth. Measured in the [fourth pass](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences) with several conversations open
  on the M6: four or eight conversations of workload 4's length, each with its own system text and
  taken in turns, resume nothing at 0.78 GiB (the default), 0.39 or 0.2, on main too, as each
  keeps a snapshot every 512 tokens of its prompts (50 MiB, where the keys and values of those
  tokens are 16 MiB); eight after one system text resume it at every turn at all three. A smaller
  share lowers the peak at 8 clients and slows turn 4 (154 and 370 ms at 0.39 and 0.2 GiB,
  against 123). Which snapshots to keep for later requests, so that more conversations fit, is
  not tried. Whether a share of the budget suits a large one (on the second machine a 32nd is
  7.0 GiB, and the pool held 2.5 × the run's tokens): bounded at 2 GiB (`--prefix-cache 2`) the
  peak at 8 clients there is 1.66 GiB lower with the same rates and turn 4, and sixteen
  conversations of their own resume nothing at either, as the pool's 256 blocks, not the share,
  bound them ([fourth pass](#peak-memory-fourth-pass-what-the-steps-held-beside-the-eight-sequences)).
  A default share of a 32nd bounded at 2 GiB was proposed, not made; measured since ([The prefix
  cache's share on a large machine](#the-prefix-caches-share-on-a-large-machine)): where the
  conversations fit in the pools, 2 GiB reads a sixth to a third fewer of their prompt tokens
  from cache than the default and their TTFT p95 is 2 to 5 times as long, for 4 to 5 GiB less at
  the peak; the 32nd stays. A share sized from the model's snapshot bytes and the sequences run at
  once is not tried. Keeping more blocks for later requests than the pool's free ones is not
  tried in memory: 32 conversations at 16 clients resume none to two of 32 at any share, and 24
  with the disk tier (off by default); whether the tier should be on by default is open.
- The third memory pass on the second machine: one usable round. Why the cache sized by the
  steps does not show in the peak there. (What keys and values in 8 bits cost there at 8
  clients, 1 to 8 % in that round, read about 1 % in two later rounds, and mlx-lm's scores
  with the 8-bit cache at the token where serve's answer differs are one step of bfloat16
  apart: [Keys and values in 4 bits](#keys-and-values-in-4-bits).) Main's defaults were measured there since (7.72 GiB in two
  rounds); the build before the pass read 7.75 and 8.36 GiB with the same pool, snapshots and
  budget, and why its footprint moves by 0.6 GiB between runs is not found.
- The second machine against the Swift server: run there again on 2026-12-09, with main at
  e69110b (the first-piece rule and the third memory pass together) and mlx-lm on all four
  workloads ([The other servers at their latest
  releases](#the-other-servers-at-their-latest-releases)). The lines missed there: tokens per
  second at 8 clients (1.00 ×), turn 4 in absolute time (1.09 × and 1.07 ×), and peak memory
  (1.64 × the Swift server's, with the pool at 2.50 × the run's tokens in a server that ran
  workloads 1 and 2 first).
- Turn 4 on the second machine: 158.5 and 157.1 ms on main against mlx-lm's 126.2 and 126.4,
  1.26 × and 1.24 ×, and 1.09 × with the first-piece rule's yield points. Its pass of 100 tokens
  is four of MLX's tiles of 32 rows where turns 2 and 3 are three (126 to 128 ms); the rows after
  the last full tile in a call of their own are 12 to 18 % faster for one product on that GPU
  ([kernel-paths.md](kernel-paths.md), candidate 10), not tried in serve.
- Prompt steps cut to the budget's room (`fit_steps`): not yet run with a budget the requests
  go over, so what it saves is not shown.
- Gemma 4's time to first token on the Apple M3 Ultra 256 GB was 1.05 times the Swift server's
  (mlx-swift 0.33.0) with the tower's attention change; on 2026-12-09 main reads 496.5 to 497.6
  ms, 0.98 to 0.99 times the better of mlx-vlm 0.8.4 and the Swift server on mlx-swift 0.33.1,
  and level with the Swift server on 0.33.0 (497.4 to 498.0). MLX's kernel for the neural
  accelerators is not used there, and the tower's norms on MLX's kernel gain nothing there
  (520.3 and 520.6 ms against 520.8 and 520.9), though one norm is 0.07 ms faster on that GPU:
  where the 6 ms of 81 norms go is not looked into. What is left to look at: the 15 ms by which
  serve was behind the Swift server on a text prompt of the same length (on the first machine),
  which the tower does not explain, and the tower's attention on the ordinary kernel.
- Gemma 4's `--check` takes its reference from one machine: against the committed reference all
  three prompts fail on the second machine (0.52 to 1.07 where 0.25 is allowed), because
  mlx-lm's own scores differ between the two machines by up to 1.06. A reference per machine, or
  a limit taken from mlx-lm's own spread, is not decided.
- The Chinese prompt of that check on the second machine: 0.53 from a reference made on that
  machine, where the other two prompts are within 0.04 and the same prompt is within 0.125 on
  the first machine. Not explained.
- Workload 5 on the second machine ran with mlx-vlm and the Swift server on 2026-12-09, and the
  image gate gives mlx-vlm's three answers there ([The other servers at their latest
  releases](#the-other-servers-at-their-latest-releases)). Gemma 4's toy text tests
  (`float32_matches_mlx_lm`, `bfloat16_matches_mlx_lm` and `a_prompt_in_pieces_matches_mlx_lm`
  in `examples/gemma4/tests/text.rs`) failed on that machine in most runs and passed on CI.
  Their prompt held a token outside the toy model's vocabulary (2364 of 256), and a lookup past
  the embedding table reads whatever memory follows it, which differs from run to run. With
  references made for a prompt inside it the float32 test and the prompt in pieces passed there
  ten times of ten and the bfloat16 test failed by 0.609 where 0.5 was allowed. The prompt and
  the references are corrected since, and the bfloat16 allowance is 1.0: mlx-lm's own bfloat16
  scores on a GPU and on the CPU differ by 0.64. The corrected tests have not been run on that
  machine ([Gemma 4 on the second machine](#gemma-4-on-the-second-machine)).
- Keys and values in 4 bits: answers at a long context, where the saving would count, and a
  task measure in place of the gate's 32 tokens; whether reading a piece of a prompt over its
  own plain keys, as mlx-lm does, keeps more of the answers; scales per channel for the keys.
  None tried.
- Adapters: with the gathered products a step of two adapters or more costs what a step of one
  does, in one round ([Adapters chosen per request](#adapters-chosen-per-request-workload-7)).
  Open: the second round; prompts of several adapters of rank 64 read at once, 4 to 8% slower
  than with the sorted gather, and the rows per adapter at rank 64 (the limit of 64 rows was
  chosen at rank 16); one adapter's rows as vectors when it has all of a step's few rows (two
  adapters' 8 rows as vectors cost less than one adapter's two plain products); the limit on
  other machines. Also not looked into: the eighth of the footprint over the adapters' arrays,
  mlx-lm's 2.6 GiB more footprint with one adapter, and what adapters cast to bfloat16 would
  save and change.
- Reusing a prompt with an image: a prefix hit never ends inside an image's tokens (it would
  split the span that attends both ways), and the batcher names no block after the first one that
  ends inside them. So a conversation about an image reads the image, and everything after it,
  again at every turn, unless the image ends exactly at a block's end. Naming the blocks after the
  span, with hits allowed to end only outside it, would keep them; not measured, since workload 5
  sends a new image every time.
- Speculative decoding ([above](#speculative-decoding-prompt-lookup-and-a-draft-model)): a
  step with proposed tokens costs what a plain step of as many rows costs, and rows cost nearly
  in proportion past 8 on the M3 Ultra (the 32 MLPs: 7.5 ms for 8 rows, 12.4 for 16, 43 for
  40); why, and whether MLX's tiled kernels would do better for 16 to 48 rows, is not looked
  into, and it is what keeps proposals from paying beside other clients. A plain step built
  while no step ran (after one that checked proposals, or one the proposer gave nothing for)
  took 14 to 15 ms at the median in the traced runs, where one sent ahead takes 8.4 and one
  waited for 9.4: not explained. With a draft model at 4 clients four
  plain steps of thirty took 51 to 95 ms: not explained either (the rule no longer takes them
  for the step's time). The draft model (left out of this change,
  [#77](https://github.com/Keith-CY/mlx-rt/pull/77)): a request's first proposals weighed at
  the best case and what the draft must read counted, so that predictable text is found; a draft model
  small enough to pay (asked at every step, 0.8B beside 9B gains at 93 % accepted and loses
  at 34 %); its passes measured apart. Not tried: a request without proposals beside requests with them, apart
  from workload 9; sampled output (the tests draw tokens, the benchmark is greedy); any of
  this on the M6.
