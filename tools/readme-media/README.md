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
  mlx-rt's answers arrive and the second around every first token are played in real time. The
  waits between are played 8 times faster, with `×8` beside the clock; later tokens of the other
  servers' answers that arrive during them are drawn at the clock's time.
- **Tokens a second** in `qwen4.gif` is the pieces that have arrived divided by the seconds since
  the request was sent, the time to the first token included. A piece is a token with text; the
  server counts a few more tokens than pieces (the table below has both).

## The recordings here

mlx-rt 4869fbc (the `size` profile, `MACOSX_DEPLOYMENT_TARGET=26.2`, Xcode 26.5, Rust 1.97.1, one
executable run on both machines); mlx-lm 0.32.2 with mlx 0.32.5; `tools/bench/swift-server` on
mlx-swift-lm 3.33.0, mlx-swift 0.33.1, swift-transformers 1.4.0 and swift-huggingface 1.0.2, with
the other packages at the versions of `docs/bench/latest-releases/*/environment/swift-Package.resolved`,
built on each machine with its Xcode. `mlx-community/Qwen3.5-9B-4bit`
and `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` (revision `ef6dc3d`), each server with the command
above and its defaults.

| | Apple M6 32 GB | Apple M3 Ultra 256 GB |
|---|---|---|
| System | macOS 27.0.1 | macOS 26.4.1 |
| Python of mlx-lm | 3.12.16 | 3.14.7 |
| Xcode of the Swift server | 27.2 | 26.5 |

**The short request** is workload 2 of [docs/bench.md](../../docs/bench.md), whose tables have
the percentiles over more requests. Time to first token, s:

| | Run 1 | Run 2 | Run 3 | Drawn |
|---|---|---|---|---|
| M6, mlx-rt: the first of the run | 0.426 | 0.624 | 0.584 | run 3 |
| M6, mlx-lm: the first of the run | 26.390 | 26.905 | 26.657 | run 3 |
| M6, mlx-swift-lm: the first of the run | 26.278 | 26.412 | 26.335 | run 3 |
| M6, mlx-rt: all ten of the run, lowest to highest | 0.147 to 0.576 | 0.127 to 0.624 | 0.155 to 0.585 | |
| M6, mlx-lm: all ten of the run, lowest to highest | 0.617 to 27.428 | 0.553 to 27.346 | 0.618 to 27.637 | |
| M6, mlx-swift-lm: all ten of the run, lowest to highest | 26.278 to 29.959 | 26.412 to 28.627 | 26.335 to 28.523 | |
| M3 Ultra, mlx-rt: the first of the run | 0.376 | 0.389 | 0.608 | run 2 |
| M3 Ultra, mlx-lm: the first of the run | 20.869 | 18.000 | 18.129 | run 3 |
| M3 Ultra, mlx-swift-lm: the first of the run | 21.756 | 21.560 | 21.657 | run 3 |
| M3 Ultra, mlx-rt: all ten of the run, lowest to highest | 0.116 to 0.634 | 0.109 to 0.554 | 0.119 to 0.608 | |
| M3 Ultra, mlx-lm: all ten of the run, lowest to highest | 0.509 to 20.869 | 0.484 to 18.383 | 0.366 to 18.428 | |
| M3 Ultra, mlx-swift-lm: all ten of the run, lowest to highest | 15.592 to 23.361 | 15.601 to 23.358 | 15.599 to 23.366 | |

mlx-lm's server gives a short request its first token after 0.4 to 0.8 s when it arrives between
two rounds of long prompts and after 18 s (M3 Ultra) or 26 to 28 s (M6) when it arrives during
one: every second request of a run on the M3 Ultra, the first and the sixth on the M6. The first
of a run arrives during one. The Swift server runs one request at a time, so every short request
waits for a long one to end.

**The quick start**, a new start of the server for every run. Seconds from the launch until the
server answers, and from the request to the first token:

| | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Drawn |
|---|---|---|---|---|---|---|
| M6, until it answers | 0.506 | 0.410 | 0.405 | 0.411 | 0.409 | |
| M6, first token | 1.501 | 0.093 | 0.092 | 0.090 | 0.090 | run 3 |
| M6, 64 tokens | 3.652 | 2.176 | 2.182 | 2.176 | 2.175 | |
| M3 Ultra, until it answers | 0.429 | 0.472 | 0.451 | 0.444 | 0.473 | |
| M3 Ultra, first token | 0.066 | 0.070 | 0.068 | 0.069 | 0.066 | run 3 |
| M3 Ultra, 64 tokens | 0.602 | 0.606 | 0.603 | 0.605 | 0.600 | |

The M6's first start was the first after the model's files were written.

**Qwen4, one stream**: one server, a warm-up request, then the same request five times (greedy,
thinking off, at most 300 tokens).

| | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Drawn |
|---|---|---|---|---|---|---|
| M6, first token, s | 0.365 | 0.274 | 0.278 | 0.280 | 0.281 | run 4 |
| M6, the last piece, s | 3.060 | 3.266 | 3.206 | 3.215 | 3.210 | |
| M6, pieces (tokens the server counts) | 161 (167) | 183 (190) | 183 (190) | 183 (190) | 183 (190) | |
| M6, pieces a second (tokens) | 52.6 (54.6) | 56.0 (58.2) | 57.1 (59.3) | 56.9 (59.1) | 57.0 (59.2) | |
| M3 Ultra, first token, s | 0.161 | 0.148 | 0.149 | 0.149 | 0.151 | run 3 |
| M3 Ultra, the last piece, s | 1.518 | 1.436 | 1.440 | 1.440 | 1.442 | |
| M3 Ultra, pieces (tokens the server counts) | 167 (177) | 164 (171) | 164 (171) | 164 (171) | 164 (171) | |
| M3 Ultra, pieces a second (tokens) | 110.0 (116.6) | 114.2 (119.1) | 113.8 (118.7) | 113.9 (118.8) | 113.8 (118.6) | |

Runs 2 to 5 found the first 32 tokens of the prompt in the prefix cache. The peak footprint of
the server's process after the runs: 19.05 GB on the M6 32 GB (the checkpoint's files are
30.9 GB; the n-gram table stays in them and is read by row), 19.31 GB on the M3 Ultra.

mlx-lm 0.32.2 does not load this checkpoint (`ValueError: Model type qwen4_moe not supported.`),
so mlx-rt is drawn alone.
