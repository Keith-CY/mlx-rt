# The README's animations

`docs/media/short-request.gif`, `docs/media/quickstart.gif` and `docs/media/qwen4.gif` are drawn
from recordings of real runs: `record.py` notes when each piece of a streamed answer arrived,
`render.py` draws every piece at that time. The recordings drawn are in `recordings/`, with all
their runs, one file for each machine (and, for the short request, each of the three servers).

```sh
# record, on each machine (the servers one after the other; Python with `tokenizers`, as tools/bench/bench.py)
MACOSX_DEPLOYMENT_TARGET=26.2 cargo build --profile size -p serve
python tools/readme-media/record.py short --server mlx-rt --model <Qwen3.5-9B-4bit> \
    --command 'target/size/mlx-rt-serve --model {model} --port {port}' \
    --out tools/readme-media/recordings/short-mlx-rt-<machine>.json
python tools/readme-media/record.py short --server mlx-lm --model <Qwen3.5-9B-4bit> \
    --command '{python} -m mlx_lm server --model {model} --port {port} --decode-concurrency 32 --prompt-concurrency 8' \
    --out tools/readme-media/recordings/short-mlx-lm-<machine>.json
(cd tools/bench/swift-server && xcodebuild -scheme swift-server -destination platform=macOS \
    -configuration Release -derivedDataPath <dd> -skipMacroValidation build)
python tools/readme-media/record.py short --server mlx-swift-lm --model <Qwen3.5-9B-4bit> \
    --command '<dd>/Build/Products/Release/swift-server --model {model} --port {port}' \
    --out tools/readme-media/recordings/short-mlx-swift-lm-<machine>.json
python tools/readme-media/record.py quickstart --model <Qwen3.5-9B-4bit> --runs 5 --port 8080 \
    --body '{"chat_template_kwargs": {"enable_thinking": false}}' \
    --command 'target/size/mlx-rt-serve --model {model}' \
    --out tools/readme-media/recordings/quickstart-<machine>.json
python tools/readme-media/record.py chat --model <Qwen4-35B-A3B-oQ3e-mtp> --runs 5 \
    --body '{"chat_template_kwargs": {"enable_thinking": false}}' \
    --command 'target/size/mlx-rt-serve --model {model} --port {port}' \
    --out tools/readme-media/recordings/chat-<machine>.json

# draw (Python with Pillow; Helvetica Neue and Menlo, or the fonts render.py falls back to)
python tools/readme-media/render.py short tools/readme-media/recordings/short-*.json \
    --out docs/media/short-request.gif
python tools/readme-media/render.py quickstart tools/readme-media/recordings/quickstart-*.json \
    --out docs/media/quickstart.gif
python tools/readme-media/render.py chat tools/readme-media/recordings/chat-*.json \
    --out docs/media/qwen4.gif
```

What is recorded and what is drawn:

- **Recorded**: the time of every piece of every answer, the time of the server's line that says
  it listens, and that line itself; for `chat`, the peak memory footprint of the server's
  process. Pieces are drawn to the nearest frame, at most 20 ms from when they arrived
  (`render.py` checks it).
- **Not recorded**: the pace at which the commands are typed in the quick start, and the pauses
  before them. The model directory is drawn as `~/models/<its name>`. The quick start shows the
  text of the stream's chunks, not the `data:` lines `curl` prints.
- **The run drawn** is the one with the median time to first token: of five starts for the quick
  start, of five requests for the chat answer; for the short request, of each server's three
  runs, taking the first short request of each run, the one sent 2 s after the three clients
  start. `render.py` prints every run's times.
- **Rows of one animation** are recordings made one after the other, on two machines and, for the
  short request, of three servers on each; they are drawn from the moment each request was sent.
- **The faster clock** in `short-request.gif`: the first three seconds, the time in which
  MLX RT's answers arrive and the second around every first token are played in real time. The
  waits between are played 16 times faster, with `×16` beside the clock (`render.py` takes the
  smallest of 8, 16 and 32 that keeps the animation under 15 s); later tokens of the other
  servers' answers that arrive during them are drawn at the clock's time.
- **Tokens a second** in `qwen4.gif` is the pieces that have arrived divided by the seconds since
  the request was sent, the time to the first token included. A piece is a token with text; the
  server counts a few more tokens than pieces (the table below has both).

## The recordings here

The short request and the quick start: MLX RT 0.3.3 (`7057619`; the `size` profile,
`MACOSX_DEPLOYMENT_TARGET=26.2`, Xcode 26.5, Rust 1.97.1, one executable run on both machines);
mlx-lm 0.32.2 with mlx 0.33.0; `tools/bench/swift-server` on mlx-swift-lm 3.33.0, mlx-swift 0.33.1,
swift-transformers 1.4.0 and swift-huggingface 1.0.2, with the other packages at the versions of
`docs/bench/release-0.3.3/*/environment/swift-Package.resolved`, built on each machine with its
Xcode; `mlx-community/Qwen3.5-9B-4bit` (revision `8b2b98c`), each server with the command above
and its defaults, recorded on 2026-12-26 in the session of
[MLX RT 0.3.3 against the latest releases](../../docs/bench.md#mlx-rt-033-against-the-latest-releases).
The Qwen4 answer: MLX RT 0.3.5, built the same way, and `mlx-community/Qwen4-35B-A3B-oQ3e-mtp`
(revision `ef6dc3d`), recorded on 2026-12-29.

| | Apple M6 32 GB | Apple M3 Ultra 256 GB |
|---|---|---|
| System | macOS 27.0.1 | macOS 26.4.1 |
| Python of mlx-lm | 3.12.16 | 3.14.7 |
| Xcode of the Swift server | 27.2 | 26.5 |

**The short request** is workload 2 of [docs/bench.md](../../docs/bench.md), whose tables have
the percentiles over more requests. Time to first token, s:

| | Run 1 | Run 2 | Run 3 | Drawn |
|---|---|---|---|---|
| M6, MLX RT: the first of the run | 0.447 | 0.638 | 0.598 | run 3 |
| M6, mlx-lm: the first of the run | 25.884 | 26.969 | 26.906 | run 3 |
| M6, mlx-swift-lm: the first of the run | 26.192 | 26.248 | 26.116 | run 1 |
| M6, MLX RT: all ten of the run, lowest to highest | 0.134 to 0.556 | 0.117 to 0.650 | 0.122 to 0.598 | |
| M6, mlx-lm: all ten of the run, lowest to highest | 0.618 to 27.389 | 0.555 to 27.518 | 0.639 to 27.684 | |
| M6, mlx-swift-lm: all ten of the run, lowest to highest | 26.192 to 29.833 | 26.248 to 28.402 | 26.116 to 28.120 | |
| M3 Ultra, MLX RT: the first of the run | 0.691 | 0.540 | 0.377 | run 2 |
| M3 Ultra, mlx-lm: the first of the run | 21.267 | 18.309 | 18.313 | run 3 |
| M3 Ultra, mlx-swift-lm: the first of the run | 21.609 | 21.576 | 21.623 | run 1 |
| M3 Ultra, MLX RT: all ten of the run, lowest to highest | 0.377 to 0.754 | 0.118 to 0.540 | 0.252 to 0.651 | |
| M3 Ultra, mlx-lm: all ten of the run, lowest to highest | 0.509 to 21.267 | 0.469 to 18.717 | 0.367 to 18.701 | |
| M3 Ultra, mlx-swift-lm: all ten of the run, lowest to highest | 15.610 to 23.371 | 15.605 to 23.369 | 15.598 to 23.365 | |

mlx-lm's server gives a short request its first token after 0.4 to 0.8 s when it arrives between
two rounds of long prompts and after 18 to 21 s (M3 Ultra) or 26 to 28 s (M6) when it arrives during
one: every second request of a run on the M3 Ultra, the first and the sixth on the M6. The first
of a run arrives during one. The Swift server runs one request at a time, so every short request
waits for a long one to end. On the M3 Ultra its three runs are three recordings of one run each
(`record.py short --runs 1`), a new server for each, merged into one file, because the three
together take longer than the ten minutes one run could have that shared machine for; their
servers answered after 0.372, 0.389 and 0.379 s (`ready_s_of_each_run`).

**The quick start**, a new start of the server for every run. Seconds from the launch until the
server answers, and from the request to the first token:

| | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Drawn |
|---|---|---|---|---|---|---|
| M6, until it answers | 0.399 | 0.395 | 0.399 | 0.404 | 0.398 | |
| M6, first token | 0.199 | 0.075 | 0.075 | 0.073 | 0.079 | run 2 |
| M6, 64 tokens | 2.291 | 2.162 | 2.166 | 2.162 | 2.177 | |
| M3 Ultra, until it answers | 0.448 | 0.477 | 0.474 | 0.464 | 0.461 | |
| M3 Ultra, first token | 0.622 | 0.071 | 0.067 | 0.067 | 0.069 | run 5 |
| M3 Ultra, 64 tokens | 1.161 | 0.607 | 0.602 | 0.603 | 0.604 | |

On each machine the first of the five starts took longer to its first token; what it waited for
was not looked into.

**Qwen4, one stream**: one server, a warm-up request, then the same request five times (greedy,
thinking off, at most 300 tokens).

| | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Drawn |
|---|---|---|---|---|---|---|
| M6, first token, s | 0.168 | 0.089 | 0.089 | 0.089 | 0.088 | run 3 |
| M6, the last piece, s | 2.761 | 3.022 | 2.985 | 2.975 | 2.975 | |
| M6, pieces (tokens the server counts) | 161 (167) | 183 (190) | 183 (190) | 183 (190) | 183 (190) | |
| M6, pieces a second (tokens) | 58.3 (60.5) | 60.6 (62.9) | 61.3 (63.6) | 61.5 (63.9) | 61.5 (63.9) | |
| M3 Ultra, first token, s | 0.117 | 0.077 | 0.076 | 0.075 | 0.069 | run 3 |
| M3 Ultra, the last piece, s | 1.359 | 1.296 | 1.293 | 1.294 | 1.270 | |
| M3 Ultra, pieces (tokens the server counts) | 167 (177) | 164 (171) | 164 (171) | 164 (171) | 164 (171) | |
| M3 Ultra, pieces a second (tokens) | 122.9 (130.3) | 126.6 (132.0) | 126.9 (132.3) | 126.8 (132.2) | 129.1 (134.6) | |

Runs 2 to 5 found the first 32 tokens of the prompt in the prefix cache. The peak footprint of
the server's process after the runs: 19.13 GB on the M6 32 GB (the checkpoint's files are
30.9 GB; the n-gram table stays in them and is read by row), 19.40 GB on the M3 Ultra.

mlx-lm 0.32.2 (`ValueError: Model type qwen4_moe not supported.`) and mlx-swift-lm 3.33.0 do not
load this checkpoint, so MLX RT is drawn alone.
