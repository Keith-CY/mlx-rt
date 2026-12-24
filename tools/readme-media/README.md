# The README's animations

`docs/media/quickstart.gif` and `docs/media/short-request.gif` are drawn from recordings of real
runs: `record.py` notes when each piece of a streamed answer arrived, `render.py` draws every
piece at that time. The recordings drawn are in `recordings/`, with all their runs.

```sh
# record (the servers one after the other; Python with `tokenizers`, as tools/bench/bench.py)
MACOSX_DEPLOYMENT_TARGET=26.2 cargo build --profile size -p serve
python tools/readme-media/record.py quickstart --model <dir> --runs 5 --port 8080 \
    --body '{"chat_template_kwargs": {"enable_thinking": false}}' \
    --command 'target/size/mlx-rt-serve --model {model}' --out tools/readme-media/recordings/quickstart.json
python tools/readme-media/record.py short --server mlx-rt --model <dir> \
    --command 'target/size/mlx-rt-serve --model {model} --port {port}' \
    --out tools/readme-media/recordings/short-mlx-rt.json
python tools/readme-media/record.py short --server mlx-lm --model <dir> \
    --command '{python} -m mlx_lm server --model {model} --port {port} --decode-concurrency 32 --prompt-concurrency 8' \
    --out tools/readme-media/recordings/short-mlx-lm.json

# draw (Python with Pillow)
python tools/readme-media/render.py quickstart tools/readme-media/recordings/quickstart.json \
    --out docs/media/quickstart.gif
python tools/readme-media/render.py short tools/readme-media/recordings/short-mlx-rt.json \
    tools/readme-media/recordings/short-mlx-lm.json --out docs/media/short-request.gif
```

What is recorded and what is not:

- **Recorded**: the time of every piece of every answer, the time of the server's line that says
  it listens, and that line itself. Pieces are drawn to the nearest frame, at most 20 ms from
  when they arrived (`render.py` checks it).
- **Not recorded**: the pace at which the commands are typed in the quick start, and the pauses
  before them. The model directory is drawn as `~/models/<its name>`. The client pane of the
  quick start shows the text of the stream's chunks, not the `data:` lines `curl` prints.
- **The run drawn** is the one with the median time to first token: of five starts for the quick
  start; for the short request, of each server's three runs, taking the first short request of
  each run, the one sent 2 s after the three clients start. `render.py` prints every run's times.
- **Fast-forward**: in `short-request.gif` the wait between the end of the faster answer and the
  start of the slower one is played 8 times faster, with a badge, an amber clock and a marked
  stretch of the bar above the panes. Nothing arrives in either pane during it.

The recordings here: Apple M3 Ultra 256 GB, macOS 26.4.1, `mlx-community/Qwen3.5-9B-4bit`;
mlx-rt 4869fbc (the `size` profile, `MACOSX_DEPLOYMENT_TARGET=26.2`, Xcode 26.5, Rust 1.97.1);
mlx-lm 0.32.2 with mlx 0.32.5 on Python 3.14.7. The short request is workload 2 of
[docs/bench.md](../../docs/bench.md), whose tables have the percentiles over more requests.

| Time to first token, s | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Drawn |
|---|---|---|---|---|---|---|
| Quick start | 0.072 | 0.067 | 0.070 | 0.067 | 0.072 | run 3 |
| Short request, mlx-rt: the first of the run | 0.369 | 0.505 | 0.575 | | | run 2 |
| Short request, mlx-lm: the first of the run | 20.871 | 18.029 | 17.982 | | | run 2 |
| Short request, mlx-rt: all ten of the run, lowest to highest | 0.110 to 0.629 | 0.118 to 0.536 | 0.118 to 0.575 | | | |
| Short request, mlx-lm: all ten of the run, lowest to highest | 0.527 to 20.871 | 0.481 to 18.392 | 0.379 to 18.401 | | | |

mlx-lm's server gives a short request its first token after about 0.5 s when it arrives between
two rounds of long prompts and after about 18 s when it arrives during one; in these runs the
two alternate, and the first of a run arrives during one.
