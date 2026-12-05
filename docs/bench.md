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
python -m venv py && py/bin/pip install mlx-vlm==0.8.3 tokenizers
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

Files: [`bench/vision/second-machine/`](bench/vision/second-machine/).

## Against the thresholds

Each line against the better of the other two servers, as the design defines winning.

| Measure | Threshold | Measured | |
|---|---|---|---|
| Single-stream decode | ≥ 0.98 × | 31.3 and 31.2 against 31.6 and 31.4 (swift) in one session: 0.99 × in both rounds, with the change of [Decode](#decode-a-step-sent-ahead-copied-the-kv-pools) (main in the same session 0.96 × and 0.97 ×; the run in the table above 30.3 against 31.7, 0.95 ×) | met |
| Single-stream prefill | ≥ 0.98 × | 1098 against 1098 (swift): 1.00 × (second run 1087: 0.99 ×; earlier runs 1049 and 1154: 0.96 × and 1.05 ×) | met in both runs of this session |
| Time to first token under concurrency, p95 | ≤ 0.5 × and under 1 s | 872 ms against 24489 ms (mlx-lm): 0.04 × | met |
| Throughput at 4 clients | ≥ 1.0 × | 71.3 against 68.3 (mlx-lm): 1.04 × | met |
| Throughput at 8 clients | ≥ 1.15 ×, time per output token ≤ 1.0 × | 104.0 against 91.5: 1.14 × (second run 103.2: 1.13 ×; against mlx-lm's 94.6 of the second session: 1.10 ×); 67.1 ms against 45.7 ms: 1.47 × (47.2 ms: 1.42 ×) | missed |
| Prefix reuse | turn 4 ≤ 0.2 × its cold time, and no slower than the others | 0.08 ×; 178 ms against 158 ms (mlx-lm) | half met: the ratio, not the absolute time |
| Vision (Gemma 4) | time to first token ≤ 1.0 × | 825 ms against 710 ms (swift): 1.16 × (1.02 × mlx-vlm's 807). With the tower's attention on MLX's kernel for the neural accelerators, in a later session with the machine in Low Power Mode: 1185 ms against 1207 (swift) and 1187 against 1200, 0.98 × and 0.99 × (before the change in that session 1.11 × and 1.12 ×). At full power with that and the decode change: 701.5 ms against 704.2 (swift) and 706.3 against 705.8, 0.996 × and 1.001 × (before the changes in that session 1.17 ×). On the Apple M3 Ultra 256 GB, with the tower's change: 523.9 ms against 498.3, 1.05 × | level at full power: met in one round by 2.7 ms, missed in the other by 0.5 ms; missed on the second machine |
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
- **8 clients**: serve reads new prompts in the same forward pass as the decoding sequences, with
  chunks sized for 300 ms. The eight prompts of a run arrive together; the first one read starts
  decoding while the other seven are read beside it, and its time per output token counts all of
  that reading, however it is cut: with steps of 150 ms the 95th percentile was 70.0 ms (67.6 at
  300 ms) and the throughput fell to 96.1 tok/s
  ([`bench/memory/serve-step-150ms.json`](bench/memory/serve-step-150ms.json), workload 3 alone).
  mlx-lm reads the eight prompts as one batch before any of them decodes, so its time per output
  token is decoding alone and its time to first token carries the reading.
- **Peak memory against swift** (1.20 ×): the Swift server holds one request at a time, and its
  5.96 GiB are the weights and one sequence. At 8 clients serve holds the weights (4.7 GiB), the KV
  of the eight sequences (0.63 GiB for their 10,240 tokens) and their state slots (0.39 GiB), the
  snapshots of the prompts being read and MLX's buffers of the step: at most 6.39 GiB in MLX's
  arrays, plus up to 0.78 GiB of MLX's cache of free buffers. The lowest measured, with MLX's
  cache and the prefix cache at 0.39 GiB each and snapshots at the end of prompts only, was 6.48
  GiB (1.09 ×) with throughput unchanged: below 1.0 × needs eight requests in what the Swift
  server needs for one.
- **Vision** (1.16 ×): the tower's attention ran on the slower of MLX's two kernels for it,
  because of a mask of zeros; see
  [where the time to first token goes](#where-the-time-to-first-token-goes-the-towers-attention).
  serve's decode on the same model is also behind (0.85 × mlx-vlm's), which is the cost of its
  decoding step and not the picture's.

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

## Open questions

- The time per output token at 8 clients: shorter prompt steps do not lower it (see above);
  reading prompts that arrive together as one batch before they decode would, at the cost of
  their time to first token, which workload 2 measures.
- The prefix cache's default share (a 32nd of the budget now): workload 4 does not see the
  difference from an eighth; what it costs a server with many conversations open is not measured.
  And whether to count the snapshots of a hybrid model apart from its blocks.
- Why serve without MLX's CPU backend reads 1.2 % less at 8 clients with MLX's cache not limited
  (above; with the limit of the second memory pass it reads as with the backend), when nothing it
  computes moves between the CPU and the GPU.
- The Max or Ultra machine.
- Gemma 4's time to first token is level with the Swift server's at full power (0.996 and 1.001
  times), with no margin, and 1.05 times on the Apple M3 Ultra 256 GB, where MLX's kernel for
  the neural accelerators is not used. What is left to look at: the 15 ms by which serve is
  behind the Swift server on a text prompt of the same length, which the tower does not explain,
  and the tower's attention on the ordinary kernel.
- Workload 5 on the second machine without mlx-vlm and without the image gate (its server did
  not start in that machine's Python environment), and without the build that has both changes.
- Reusing a prompt with an image: a prefix hit never ends inside an image's tokens (it would
  split the span that attends both ways), and the batcher names no block after the first one that
  ends inside them. So a conversation about an image reads the image, and everything after it,
  again at every turn, unless the image ends exactly at a block's end. Naming the blocks after the
  span, with hits allowed to end only outside it, would keep them; not measured, since workload 5
  sends a new image every time.
