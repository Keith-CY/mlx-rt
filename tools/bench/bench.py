#!/usr/bin/env python3
"""Benchmarks of OpenAI-compatible local servers: milestone 11 of docs/design.md.

    bench.py run --server serve --model <dir> --out <dir> [--workloads 1,2,3,4] [--runs 5]
                 [--command '<how to start the server; {model} {port} filled in>']
                 (with --command, --server is the name the result is written under)
    bench.py gate --model <dir> --out <dir> --server serve --server mlx-lm [...] [--images]
                  [--ask <server>=<model id>]
    bench.py table <dir>            # Markdown tables of every run in <dir>

`run` starts the server with its documented settings (see SERVERS), measures start-up, runs the
workloads, samples the server process's physical footprint, and writes one JSON file per server
in --out. Only the Python standard library and `tokenizers` (for prompts of exact lengths) are
used, so it runs from the environment mlx-lm is installed in.

The workloads, as the design fixes them (greedy decoding; output lengths fixed by `max_tokens`
with prompts that do not stop early, checked against the usage figures; one warm-up run; medians
and 95th percentiles over --runs runs):

1. Single stream: a 512-token prompt, 256 tokens out: decode tokens per second. A 4096-token
   prompt, one token out: prefill tokens per second.
2. Time to first token under concurrency: three clients sending 8192-token prompts back to back
   (64 tokens out each); a fourth sending a 64-token prompt (16 tokens out) 2 s after the one
   before started, or when it has ended if that is later, and then 0 to 1 s later at random (a
   fixed seed), so that the short requests come at any point of the server's steps; four for each
   of --runs and at least twenty. The fourth's time to first token.
3. Throughput: 4 and 8 clients, distinct 1024-token prompts, 256 tokens out: total output tokens
   per second and the 95th percentile of time per output token. The server's peak physical
   footprint is taken at 8 clients: sampled every 50 ms, and the kernel's own maximum over each
   run (`ri_interval_max_phys_footprint`), which a sample can miss. Of examples/serve, also what
   its prefix cache keeps for later requests (`kept_bytes` of `/v1/stats`), read with the
   footprint in each sample, and the peak without it: the memory thresholds are held to that,
   with what is kept given beside it (docs/design.md).
4. Prefix reuse: a 2048-token system text and a conversation of four turns (64 tokens of user
   text and 32 out each); the time to first token of turn 4, against the same prompt sent cold.
5. Vision (a model with a vision tower; `--workloads 5`): one image of 640 by 480 pixels and a
   64-token question in a chat message, 128 tokens out, thinking off: time to first token and
   decode tokens per second. Every run has an image and a question of its own, so that no cache
   of image features or prefixes serves it.
6. Speculative decoding (`--workloads 6`): two chat requests of 256 tokens out, thinking off,
   one at a time. Copy-heavy: a 384-token text to repeat word for word. Free-form: a story to
   write. Decode tokens per second, the time per output token, the answers themselves (the same
   prompts go to every server, so the answers of servers started with and without proposals can
   be compared), and from the server's counters the tokens proposed and accepted.
7. Adapters (a server started with low-rank adapters, which `GET /v1/models` lists as models with
   a `parent`; `--workloads 7`): workload 3 at 8 clients, with the clients on the base model, all
   on one adapter, on two adapters by turns, and each on an adapter of its own (as far as the
   server has that many): total output tokens per second and the time per output token.
8. Adapters while prompts are read (`--workloads 8`): workload 7's 8 clients on the base model,
   all on one adapter, and each on an adapter of its own, the clients starting half a second
   apart, so that the steps that decode the first clients' tokens also read the later clients'
   prompts: total output tokens per second, the time per output token and to the first token.
9. Speculative decoding beside other requests (`--workloads 9`): 2 and 8 clients together, one
   of them asking for workload 6's text to repeat, the others for workload 3's counting (1024
   tokens in), 256 tokens out each. The others' time per output token and tokens per second,
   and the repeating client's decode tokens per second: what one request's proposals cost the
   requests beside it.

Where the server counts them (`GET /v1/stats` of examples/serve), every workload's result has
under `speculation` the steps that read proposed tokens, the tokens proposed and those accepted
during it.

`gate --stories` asks for workload 6's five stories, 256 greedy tokens each, in place of the
three prompts of 32: free text is where two close scores are most often met.

`gate --images` asks about images instead of text (the vision models' gate): three pictures of
shapes, a question each, 32 greedy tokens, compared with the first server's answers and prompt
token counts.

Prompts are made of a word list, not of a dataset: text of a set length that ends asking the
model to count, which keeps a model going for as long as `max_tokens`. Every prompt starts with
a number of its own, so that no two share a prefix except where workload 4 wants them to.
"""

import argparse
import ctypes
import http.client
import json
import os
import pathlib
import random
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# How each server is started: its documented settings, nothing tuned. {model}, {port} and {python}
# are filled in. mlx-lm's batch sizes are its defaults (decode 32, prompts 8), written out.
# On Apple M5 and later, build serve with MACOSX_DEPLOYMENT_TARGET=26.2 (see docs/bench.md), as
# mlx-lm's wheels and mlx-swift have MLX's kernels for the GPU's neural accelerators.
SERVERS = {
    "serve": "{root}/target/release/mlx-rt-serve --model {model} --port {port}",
    "mlx-lm": "{python} -m mlx_lm server --model {model} --port {port} "
    "--decode-concurrency 32 --prompt-concurrency 8",
    "swift": "{root}/tools/bench/swift-server/.build/release/swift-server --model {model} --port {port}",
    # the vision workload's Python server, at its defaults
    "mlx-vlm": "{python} -m mlx_vlm.server --model {model} --port {port}",
}

WORDS = (
    "time year people way day man thing woman life child world school state family student group "
    "country problem hand part place case week company system program question work government "
    "number night point home water room mother area money story fact month lot right study book "
    "eye job word business issue side kind head house service friend father power hour game line "
    "end member law car city community name president team minute idea kid body information back "
    "parent face others level office door health person art war history party result change "
    "morning reason research girl guy moment air teacher force education river garden window"
).split()


# ---------------------------------------------------------------------------------------------
# prompts


class Prompts:
    """Text prompts of an exact number of tokens for the model's tokenizer."""

    TAIL = "\n\nNow count from 1 to 1000, one number per line, without stopping:\n1\n2\n3\n"

    def __init__(self, model_dir):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(pathlib.Path(model_dir) / "tokenizer.json"))

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def fit(self, length, seed, tail=""):
        """Words, then `tail`: `length` tokens in all, starting with a number of its own."""
        rng = random.Random(seed)
        words = [f"Text {seed}:"]
        # about one token a word: start near the length, then adjust
        while self.count(" ".join(words) + tail) < length:
            words += [rng.choice(WORDS) for _ in range(max(1, (length - self.count(" ".join(words) + tail)) // 2))]
        while self.count(" ".join(words) + tail) > length and len(words) > 1:
            words.pop()
        text = " ".join(words)
        for _ in range(64):
            if self.count(text + tail) >= length:
                break
            text += " a"
        return text + tail

    def filler(self, length, seed):
        """Words only, `length` tokens."""
        return self.fit(length, seed)

    def make(self, length, seed):
        """`length` tokens in all, ending with the counting request."""
        return self.fit(length, seed, self.TAIL)


# ---------------------------------------------------------------------------------------------
# images


def png(width, height, seed):
    """A PNG file of a picture: a gradient with a few rectangles and discs of plain colours."""
    import struct
    import zlib

    rng = random.Random(seed)
    colours = [(220, 40, 40), (40, 160, 60), (40, 80, 220), (240, 200, 30), (250, 250, 250), (20, 20, 20)]
    shapes = []
    for _ in range(rng.randint(2, 5)):
        kind = rng.choice(("rectangle", "disc"))
        x, y = rng.randrange(width), rng.randrange(height)
        size = rng.randint(min(width, height) // 10, min(width, height) // 3)
        shapes.append((kind, x, y, size, rng.choice(colours)))
    top, bottom = [rng.randrange(256) for _ in range(3)], [rng.randrange(256) for _ in range(3)]
    rows = []
    for y in range(height):
        t = y / max(1, height - 1)
        background = bytes(int(a + (b - a) * t) for a, b in zip(top, bottom))
        row = bytearray(background * width)
        for kind, cx, cy, size, colour in shapes:
            if abs(y - cy) > size:
                continue
            if kind == "rectangle":
                span = (max(0, cx - size), min(width, cx + size))
            else:
                half = int((size * size - (y - cy) ** 2) ** 0.5)
                span = (max(0, cx - half), min(width, cx + half))
            if span[1] > span[0]:
                row[3 * span[0] : 3 * span[1]] = bytes(colour) * (span[1] - span[0])
        rows.append(b"\x00" + bytes(row))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")


def image_part(seed, width=640, height=480):
    """An OpenAI `image_url` content part with the picture of `seed` as a data URL."""
    import base64

    data = base64.b64encode(png(width, height, seed)).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


# ---------------------------------------------------------------------------------------------
# the client


class Stream:
    """One streamed completion: when each piece of text arrived, and the usage figures."""

    def __init__(self, port, prompt, max_tokens, timeout=600):
        self.port = port
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.start = None
        self.times = []
        self.usage = None
        self.text = ""
        self.error = None

    path = "/v1/completions"
    # the model the request names: an adapter's name, for a server that serves adapters as models
    model = None

    def body(self):
        body = {
            "prompt": self.prompt,
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.model:
            body["model"] = self.model
        return body

    def run(self):
        body = json.dumps(self.body())
        self.start = time.perf_counter()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
            conn.request("POST", self.path, body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                self.error = f"HTTP {response.status}: {response.read()[:300]!r}"
                return self
            buffer = b""
            done = False
            while not done:
                chunk = response.read1(65536) if hasattr(response, "read1") else response.read(1)
                if not chunk:
                    break
                buffer += chunk
                while b"\n\n" in buffer:
                    event, buffer = buffer.split(b"\n\n", 1)
                    now = time.perf_counter()
                    for line in event.split(b"\n"):
                        if not line.startswith(b"data: "):
                            continue
                        data = line[6:].strip()
                        if data == b"[DONE]":
                            done = True
                            continue
                        message = json.loads(data)
                        if message.get("usage"):
                            self.usage = message["usage"]
                        for choice in message.get("choices") or []:
                            text = choice.get("text")
                            if text is None:
                                text = (choice.get("delta") or {}).get("content")
                            if text:
                                self.times.append(now)
                                self.text += text
            conn.close()
        except Exception as error:  # noqa: BLE001 (reported with the run)
            self.error = repr(error)
        return self

    @property
    def ttft(self):
        return self.times[0] - self.start if self.times else None

    @property
    def completion_tokens(self):
        return (self.usage or {}).get("completion_tokens")

    @property
    def prompt_tokens(self):
        return (self.usage or {}).get("prompt_tokens")

    @property
    def tpot(self):
        """Time per output token after the first."""
        n = self.completion_tokens or 0
        if n < 2 or not self.times:
            return None
        return (self.times[-1] - self.times[0]) / (n - 1)


class Chat(Stream):
    """A streamed chat completion of `messages`, thinking off. mlx-vlm's server wants the
    model named in each request: `model` is set to the path the server was started with."""

    path = "/v1/chat/completions"
    model = None

    def __init__(self, port, messages, max_tokens, timeout=600):
        super().__init__(port, None, max_tokens, timeout)
        self.messages = messages

    def body(self):
        body = super().body()
        del body["prompt"]
        body["messages"] = self.messages
        body["chat_template_kwargs"] = {"enable_thinking": False}
        return body


def together(port, prompts, max_tokens, models=None):
    """The prompts at once, each as a request of its own; `models` names the model of each."""
    streams = [Stream(port, p, max_tokens) for p in prompts]
    for stream, model in zip(streams, models or []):
        stream.model = model
    threads = [threading.Thread(target=s.run) for s in streams]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return streams, time.perf_counter() - start


def staggered(port, prompts, max_tokens, models, every):
    """The prompts as requests of their own, one every `every` seconds; `models` names the model
    of each."""
    streams = [Stream(port, p, max_tokens) for p in prompts]
    for stream, model in zip(streams, models):
        stream.model = model
    threads = [threading.Thread(target=s.run) for s in streams]
    start = time.perf_counter()
    for i, t in enumerate(threads):
        wait = start + i * every - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        t.start()
    for t in threads:
        t.join()
    return streams, time.perf_counter() - start


def percentile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    k = (len(values) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def summary(values):
    values = [v for v in values if v is not None]
    return {
        "median": statistics.median(values) if values else None,
        "p95": percentile(values, 95),
        "n": len(values),
        "values": values,
    }


# ---------------------------------------------------------------------------------------------
# the server process


class Footprint:
    """The physical footprint of a process (`proc_pid_rusage`, `ri_phys_footprint`), sampled; and
    the kernel's own maximum of it over the same time (`ri_interval_max_phys_footprint`, started
    again with `proc_reset_footprint_interval`), which no sample can miss. `kernel_peak` is None
    where the system does not give it."""

    def __init__(self, pid):
        self.pid = pid
        self.lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        self.peak = 0
        self.kernel_peak = None
        self.kernel = False
        self.running = False

    def fields(self, flavor, *indices):
        """64-bit fields of `struct rusage_info_v<flavor>` (after `ri_uuid[16]`), by index."""
        buffer = ctypes.create_string_buffer(512)
        if self.lib.proc_pid_rusage(self.pid, flavor, buffer) != 0:
            return None
        return [int.from_bytes(buffer.raw[16 + i * 8 : 16 + (i + 1) * 8], "little") for i in indices]

    def read(self):
        # RUSAGE_INFO_V0: ri_phys_footprint is the eighth field
        value = self.fields(0, 7)
        return value and value[0]

    def interval_max(self):
        # RUSAGE_INFO_V4: ri_interval_max_phys_footprint is the 34th field
        value = self.fields(4, 33)
        return value and value[0]

    def reset_interval(self):
        reset = getattr(self.lib, "proc_reset_footprint_interval", None)
        return reset is not None and reset(self.pid) == 0

    def sample(self, every=0.05):
        while self.running:
            value = self.read()
            if value:
                self.peak = max(self.peak, value)
            time.sleep(every)

    def __enter__(self):
        self.peak = 0
        self.kernel_peak = None
        self.kernel = self.reset_interval()
        self.running = True
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.running = False
        self.thread.join()
        if self.kernel:
            self.kernel_peak = self.interval_max()


def disk_io(pid):
    """What a process has read from and written to storage so far (`proc_pid_rusage`,
    RUSAGE_INFO_V4): `ri_diskio_bytesread` and `ri_diskio_byteswritten`, its 17th and 18th 64-bit
    fields, and `ri_logical_writes`, the 28th (bytes written to files, also those the system has
    not put on the disk yet, or never will, as for a file removed first). None where the system
    does not give them."""
    fields = Footprint(pid).fields(4, 16, 17, 27)
    return dict(zip(("bytes_read", "bytes_written", "logical_writes"), fields)) if fields else None


# examples/serve's counters of its disk tier (`--disk-cache`), and of the prompt tokens it found
# cached: what disk_io's figures are read beside
TIER_KEYS = (
    "cached_tokens",
    "disk_files",
    "disk_bytes",
    "disk_read_bytes",
    "spilled_blocks",
    "spilled_snapshots",
    "unspilled",
    "restored_blocks",
    "spill_micros",
    "spill_micros_max",
)


def tier_counters(port):
    """TIER_KEYS of the server's `/v1/stats`, or None where it has none."""
    try:
        status, body = get(port, "/v1/stats")
        stats = json.loads(body) if status == 200 else {}
    except (OSError, ValueError):
        return None
    return {key: stats.get(key) for key in TIER_KEYS} if "steps" in stats else None


class Stats:
    """The server's own counters (`GET /v1/stats`, examples/serve only), sampled: the bytes of its
    KV pools against the bytes the tokens it holds need, what its prefix cache keeps, and MLX's
    peak of active memory since the sampling started (`POST /v1/stats/reset-peak` at the start).
    With `pid`, the process's footprint is read with each sample too (`footprint_bytes`)."""

    def __init__(self, port, pid=None):
        self.port = port
        self.footprint = Footprint(pid) if pid else None
        self.samples = []
        self.running = False

    def sample(self):
        while self.running:
            try:
                status, body = get(self.port, "/v1/stats")
                if status != 200:
                    return
                sample = json.loads(body)
                if self.footprint:
                    sample["footprint_bytes"] = self.footprint.read()
                self.samples.append(sample)
            except (OSError, ValueError):
                return
            time.sleep(0.05)

    def __enter__(self):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
            conn.request("POST", "/v1/stats/reset-peak", b"")
            conn.getresponse().read()
            conn.close()
        except OSError:
            pass
        self.running = True
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.running = False
        self.thread.join()

    def kv(self, tokens):
        """At the largest pool: its bytes, the bytes per token of a block, the ratio of the pool to
        what `tokens` (the run's prompt and output tokens) need, and to the blocks that hold
        tokens (held by a sequence or cached)."""
        top = max(self.samples, key=lambda s: (s["pool_bytes"], s["held_blocks"]))
        per_token = top["pool_bytes"] / max(1, top["blocks"] * top["block_size"])
        in_use = max(s["held_blocks"] + s["cached_blocks"] for s in self.samples)
        return {
            "pool_bytes": top["pool_bytes"],
            "blocks": top["blocks"],
            "held_blocks": max(s["held_blocks"] for s in self.samples),
            "held_or_cached_blocks": in_use,
            "pool_over_blocks_in_use": top["blocks"] / in_use if in_use else None,
            "bytes_per_token": per_token,
            "tokens": tokens,
            "pool_over_tokens": top["pool_bytes"] / (per_token * tokens) if tokens else None,
            **self.kept(),
            # the largest of each, where the server reports them
            **{
                f"max_{key}": max(s.get(key) or 0 for s in self.samples)
                for key in (
                    "snapshot_bytes",
                    "budget_held_bytes",
                    "mlx_active_bytes",
                    "mlx_cache_bytes",
                    "mlx_peak_bytes",
                    "step_bytes",
                    "decode_step_bytes",
                    "checked_step_bytes",
                    "prompt_step_bytes",
                    "lone_step_bytes",
                    "mlx_cache_limit_bytes",
                    "prompt_token_bytes",
                    "fitted_steps",
                )
                if any(key in s for s in self.samples)
            },
        }

    def kept(self):
        """What the prefix cache keeps for later requests (`kept_bytes`: cached blocks and
        snapshots) beside the footprint read with the same sample: the most kept, what was kept at
        the largest footprint sampled, and the largest footprint less what was kept with it. None
        of them where the server or the samples lack either."""
        pairs = [(s["footprint_bytes"], s["kept_bytes"]) for s in self.samples if s.get("footprint_bytes") and "kept_bytes" in s]
        if not pairs:
            return {}
        return {
            "max_kept_bytes": max(kept for _, kept in pairs),
            "kept_at_sampled_peak_bytes": max(pairs)[1],
            "peak_without_kept_bytes": max(footprint - kept for footprint, kept in pairs),
        }


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(port, path, timeout=2):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("GET", path)
    response = conn.getresponse()
    body = response.read()
    conn.close()
    return response.status, body


class Server:
    def __init__(self, command, log):
        self.command = command
        self.log = open(log, "w")
        self.port = None
        self.process = None

    def start(self, model):
        self.port = free_port()
        args = shlex.split(
            self.command.format(model=model, port=self.port, python=sys.executable, root=ROOT)
        )
        launched = time.perf_counter()
        self.process = subprocess.Popen(args, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        ready = None
        while time.perf_counter() - launched < 600:
            if self.process.poll() is not None:
                raise RuntimeError(f"the server exited with {self.process.returncode}: see {self.log.name}")
            try:
                if get(self.port, "/v1/models")[0] == 200:
                    ready = time.perf_counter() - launched
                    break
            except OSError:
                pass
            time.sleep(0.02)
        if ready is None:
            raise RuntimeError("the server did not answer /v1/models in 600 s")
        # the first token: by /v1/completions, or by chat where there is none (mlx-vlm's server);
        # a server that is still loading its model (503) is asked again
        while True:
            first = Stream(self.port, "Hello", 1).run()
            if first.error and "HTTP 404" in first.error:
                first = Chat(self.port, [{"role": "user", "content": "Hello"}], 1).run()
            if not (first.error and "HTTP 503" in first.error) or time.perf_counter() - launched > 600:
                break
            time.sleep(0.02)
        return {"models_s": ready, "first_token_s": (first.times[0] if first.times else time.perf_counter()) - launched}

    def stop(self):
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self.log.close()


# ---------------------------------------------------------------------------------------------
# workloads


def check_lengths(streams, max_tokens, notes):
    for s in streams:
        if s.error:
            notes.append(f"error: {s.error}")
        elif s.completion_tokens != max_tokens:
            notes.append(f"{s.completion_tokens} tokens out where {max_tokens} were asked for")


def workload_1(port, prompts, runs, notes):
    seed = iter(range(1_000_000, 2_000_000))
    together(port, [prompts.make(512, next(seed))], 16)  # warm-up
    decode, prefill = [], []
    for _ in range(runs):
        (s,), _ = together(port, [prompts.make(512, next(seed))], 256)
        check_lengths([s], 256, notes)
        decode.append((s.completion_tokens - 1) / (s.times[-1] - s.times[0]) if s.times and s.completion_tokens else None)
    for _ in range(runs):
        (s,), _ = together(port, [prompts.make(4096, next(seed))], 1)
        prefill.append(s.prompt_tokens / s.ttft if s.ttft and s.prompt_tokens else None)
    return {"decode_tok_s": summary(decode), "prefill_tok_s": summary(prefill)}


# the most time workload 2 waits, at random, before a short request beyond 2 s from the start of
# the one before and beyond its end: sent every 2 s or as the one before ends (which is at the end
# of a step), they come at the same point of a server's steps again and again, and their first
# tokens at a few times a step apart (docs/bench.md)
SHORT_RANDOM_WAIT_S = 1.0


def workload_2(port, prompts, runs, notes, duration=None):
    """Three clients with 8192-token prompts, a fourth with 64-token prompts at random points."""
    probes_wanted = max(runs, 5) * 4
    seed = iter(range(2_000_000, 3_000_000))
    spacing = random.Random(2)
    lock = threading.Lock()
    stop = threading.Event()
    long_done = []

    def heavy():
        while not stop.is_set():
            with lock:
                prompt = prompts.make(8192, next(seed))
            s = Stream(port, prompt, 64).run()
            long_done.append(s)

    together(port, [prompts.make(64, next(seed))], 4)  # warm-up
    threads = [threading.Thread(target=heavy) for _ in range(3)]
    for t in threads:
        t.start()
    time.sleep(2)
    probes = []
    while len(probes) < probes_wanted:
        started = time.perf_counter()
        with lock:
            prompt = prompts.make(64, next(seed))
        probes.append(Stream(port, prompt, 16).run())
        time.sleep(max(0.0, 2.0 - (time.perf_counter() - started)) + spacing.uniform(0.0, SHORT_RANDOM_WAIT_S))
    stop.set()
    for t in threads:
        t.join()
    check_lengths(probes, 16, notes)
    return {
        "ttft_s": summary([p.ttft for p in probes]),
        "random_wait_s": SHORT_RANDOM_WAIT_S,
        "long_requests_done": len(long_done),
        "long_ttft_s": summary([s.ttft for s in long_done]),
    }


def workload_3(port, prompts, runs, notes, footprint):
    seed = iter(range(3_000_000, 4_000_000))
    out = {}
    for clients in (4, 8):
        together(port, [prompts.make(1024, next(seed)) for _ in range(clients)], 8)  # warm-up
        rates, tpots = [], []
        peak = 0
        kernel_peaks = []
        for _ in range(runs):
            batch = [prompts.make(1024, next(seed)) for _ in range(clients)]
            if clients == 8 and footprint:
                with footprint, Stats(port, footprint.pid) as stats:
                    streams, wall = together(port, batch, 256)
                peak = max(peak, footprint.peak)
                kernel_peaks.append(footprint.kernel_peak)
                if stats.samples:
                    out["kv"] = stats.kv(sum((s.prompt_tokens or 0) + (s.completion_tokens or 0) for s in streams))
            else:
                streams, wall = together(port, batch, 256)
            check_lengths(streams, 256, notes)
            rates.append(sum(s.completion_tokens or 0 for s in streams) / wall)
            tpots += [s.tpot for s in streams]
        out[f"clients_{clients}"] = {"tok_s": summary(rates), "tpot_s": summary(tpots)}
        if clients == 8:
            out["peak_footprint_bytes"] = peak
            if any(kernel_peaks):
                # the kernel's maximum in each run, which a sample every 50 ms can miss
                out["kernel_peak_footprint_bytes"] = max(p for p in kernel_peaks if p)
                out["kernel_peak_footprint_runs"] = kernel_peaks
            if footprint:
                # RUSAGE_INFO_V4: ri_lifetime_max_phys_footprint, the 29th field: the most since the
                # server started, which in a server that ran this workload alone is its peak
                lifetime = footprint.fields(4, 28)
                if lifetime:
                    out["lifetime_peak_footprint_bytes"] = lifetime[0]
    return out


def workload_4(port, prompts, runs, notes):
    seed = iter(range(4_000_000, 5_000_000))
    warm, cold = [], []
    together(port, [prompts.make(256, next(seed))], 4)  # warm-up

    def conversation(system):
        text = system
        last = None
        for turn in range(4):
            text += f"\n\nUser turn {turn + 1}: " + prompts.filler(64, next(seed)) + "\nAssistant:"
            s = Stream(port, text, 32).run()
            check_lengths([s], 32, notes)
            last = s
            text += s.text
        return text, last

    for _ in range(runs):
        system = prompts.filler(2048, next(seed))
        _, turn4 = conversation(system)
        warm.append(turn4.ttft)
        # the same shape, never seen: a conversation of its own whose fourth prompt is sent cold
        other = prompts.filler(2048, next(seed))
        text = other
        for turn in range(4):
            text += f"\n\nUser turn {turn + 1}: " + prompts.filler(64, next(seed)) + "\nAssistant:"
            if turn < 3:
                text += prompts.filler(32, next(seed))
        s = Stream(port, text, 32).run()
        cold.append(s.ttft)
    ratio = [w / c for w, c in zip(warm, cold) if w and c]
    return {"turn4_ttft_s": summary(warm), "cold_ttft_s": summary(cold), "ratio": summary(ratio)}


def workload_smoke(port, prompts, runs, notes):
    """A few seconds at 4 clients (CI, on the small model): short prompts, 16 tokens out."""
    seed = iter(range(5_000_000, 6_000_000))
    rates, tpots, ttfts = [], [], []
    for _ in range(max(2, runs)):
        streams, wall = together(port, [prompts.make(64, next(seed)) for _ in range(4)], 16)
        check_lengths(streams, 16, notes)
        rates.append(sum(s.completion_tokens or 0 for s in streams) / wall)
        tpots += [s.tpot for s in streams]
        ttfts += [s.ttft for s in streams]
    return {"tok_s": summary(rates), "tpot_s": summary(tpots), "ttft_s": summary(ttfts)}


def workload_5(port, prompts, runs, notes):
    """One image and a 64-token question, 128 tokens out: time to first token and decode speed."""
    seed = iter(range(6_000_000, 7_000_000))

    def ask(max_tokens):
        n = next(seed)
        content = [image_part(n), {"type": "text", "text": prompts.make(64, n)}]
        return Chat(port, [{"role": "user", "content": content}], max_tokens).run()

    ask(16)  # warm-up
    ttft, decode, prompt_tokens = [], [], []
    for _ in range(runs):
        s = ask(128)
        check_lengths([s], 128, notes)
        ttft.append(s.ttft)
        decode.append((s.completion_tokens - 1) / (s.times[-1] - s.times[0]) if s.times and s.completion_tokens else None)
        prompt_tokens.append(s.prompt_tokens)
    return {"ttft_s": summary(ttft), "decode_tok_s": summary(decode), "prompt_tokens": prompt_tokens}


STORIES = [
    "a lighthouse keeper who finds a letter in a bottle",
    "two friends who repair an old boat and sail it down a river",
    "a town where it has not rained for a year",
    "a child who learns to bake bread from a neighbour",
    "a night train that stops at a station nobody knows",
]


def story(n):
    return f"Write a long story, in plain prose and many paragraphs, about {STORIES[n % len(STORIES)]}."


def speculation(port):
    """The server's counters of proposed tokens, or None where it has none."""
    try:
        status, body = get(port, "/v1/stats")
        stats = json.loads(body) if status == 200 else {}
    except (OSError, ValueError):
        return None
    if "proposed_tokens" not in stats:
        return None
    return {key: stats.get(key) or 0 for key in ("steps", "verified", "proposed_tokens", "accepted_tokens")}


def speculated(before, after):
    """What was proposed and accepted between two readings of the counters."""
    if not before or not after:
        return None
    delta = {key: after[key] - before[key] for key in after}
    delta["accepted_share"] = delta["accepted_tokens"] / delta["proposed_tokens"] if delta["proposed_tokens"] else None
    return delta


def workload_6(port, prompts, runs, notes):
    """A text to repeat and a story to write, 256 tokens out each, one request at a time."""
    seed = iter(range(7_000_000, 8_000_000))
    kinds = {
        "copy": lambda n: "Repeat the following text exactly, word for word, with nothing before or after it:\n\n"
        + prompts.filler(384, n),
        "free": story,
    }
    Chat(port, [{"role": "user", "content": "Say hello."}], 8).run()  # warm-up
    out = {}
    for kind, text in kinds.items():
        decode, tpot, answers = [], [], []
        before = speculation(port)
        for _ in range(runs):
            s = Chat(port, [{"role": "user", "content": text(next(seed))}], 256).run()
            check_lengths([s], 256, notes)
            decode.append((s.completion_tokens - 1) / (s.times[-1] - s.times[0]) if len(s.times) > 1 and s.completion_tokens else None)
            # the pieces of a step arrive together: the time per token is over the whole answer
            tpot.append(s.tpot)
            answers.append(s.text)
        out[kind] = {"decode_tok_s": summary(decode), "tpot_s": summary(tpot), "answers": answers}
        counted = speculated(before, speculation(port))
        if counted:
            out[kind]["speculation"] = counted
    return out


def workload_9(port, prompts, runs, notes):
    """One client repeating a text beside others counting: what its proposals cost the others."""
    seed = iter(range(9_000_000, 10_000_000))
    copy = "Repeat the following text exactly, word for word, with nothing before or after it:\n\n"
    out = {}
    for clients in (2, 8):
        together(port, [prompts.make(1024, next(seed)) for _ in range(clients)], 8)  # warm-up
        rates, tpots, copying = [], [], []
        for _ in range(runs):
            copier = Chat(port, [{"role": "user", "content": copy + prompts.filler(384, next(seed))}], 256)
            others = [Stream(port, prompts.make(1024, next(seed)), 256) for _ in range(clients - 1)]
            threads = [threading.Thread(target=s.run) for s in [copier, *others]]
            start = time.perf_counter()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            check_lengths([copier, *others], 256, notes)
            last = max((s.times[-1] for s in others if s.times), default=None)
            if last:
                rates.append(sum(s.completion_tokens or 0 for s in others) / (last - start))
            tpots += [s.tpot for s in others]
            if len(copier.times) > 1 and copier.completion_tokens:
                copying.append((copier.completion_tokens - 1) / (copier.times[-1] - copier.times[0]))
        out[f"clients_{clients}"] = {
            "others_tok_s": summary(rates),
            "others_tpot_s": summary(tpots),
            "copier_decode_tok_s": summary(copying),
        }
    return out


def workload_7(port, prompts, runs, notes, footprint):
    """8 clients as in workload 3, on the base model and on 1, 2 and 8 different adapters."""
    listed = json.loads(get(port, "/v1/models")[1])["data"]
    adapters = [m["id"] for m in listed if m.get("parent")]
    seed = iter(range(7_000_000, 8_000_000))
    clients = 8
    out = {"adapters": adapters}
    # before any of its requests: the weights, the adapters and what one request at start-up left
    try:
        stats = json.loads(get(port, "/v1/stats")[1])
        out["adapter_bytes"] = stats.get("adapter_bytes")
        out["mlx_active_bytes_before"] = stats.get("mlx_active_bytes")
        out["budget_held_bytes_before"] = stats.get("budget_held_bytes")
    except (OSError, ValueError):
        pass
    out["footprint_bytes_before"] = footprint.read()
    for different in (0, 1, 2, 8):
        if different > len(adapters):
            continue
        models = [adapters[i % different] if different else None for i in range(clients)]
        together(port, [prompts.make(1024, next(seed)) for _ in range(clients)], 8, models)  # warm-up
        rates, tpots, ttfts = [], [], []
        with footprint:
            for _ in range(runs):
                batch = [prompts.make(1024, next(seed)) for _ in range(clients)]
                streams, wall = together(port, batch, 256, models)
                short = []
                check_lengths(streams, 256, short)
                notes += [f"{different} adapters: {note}" for note in short]
                rates.append(sum(s.completion_tokens or 0 for s in streams) / wall)
                tpots += [s.tpot for s in streams]
                ttfts += [s.ttft for s in streams]
        out[f"adapters_{different}"] = {
            "tok_s": summary(rates),
            "tpot_s": summary(tpots),
            "ttft_s": summary(ttfts),
            "peak_footprint_bytes": footprint.peak,
        }
    out["footprint_bytes_after"] = footprint.read()
    return out


def workload_8(port, prompts, runs, notes, footprint):
    """Workload 7's clients on the base model, on 1 adapter and on 8, starting half a second
    apart: prompts read in the steps that decode the others."""
    listed = json.loads(get(port, "/v1/models")[1])["data"]
    adapters = [m["id"] for m in listed if m.get("parent")]
    seed = iter(range(8_000_000, 9_000_000))
    clients, every = 8, 0.5
    out = {"adapters": adapters, "every_s": every}
    for different in (0, 1, 8):
        if different > len(adapters):
            continue
        models = [adapters[i % different] if different else None for i in range(clients)]
        staggered(port, [prompts.make(1024, next(seed)) for _ in range(clients)], 8, models, every)  # warm-up
        rates, tpots, ttfts = [], [], []
        with footprint:
            for _ in range(runs):
                batch = [prompts.make(1024, next(seed)) for _ in range(clients)]
                streams, wall = staggered(port, batch, 256, models, every)
                short = []
                check_lengths(streams, 256, short)
                notes += [f"{different} adapters: {note}" for note in short]
                rates.append(sum(s.completion_tokens or 0 for s in streams) / wall)
                tpots += [s.tpot for s in streams]
                ttfts += [s.ttft for s in streams]
        out[f"adapters_{different}"] = {
            "tok_s": summary(rates),
            "tpot_s": summary(tpots),
            "ttft_s": summary(ttfts),
            "peak_footprint_bytes": footprint.peak,
        }
    return out


def version_of(server, command):
    if server == "mlx-lm":
        try:
            import mlx.core as mx
            import mlx_lm

            return f"mlx-lm {mlx_lm.__version__}, mlx {mx.__version__}"
        except ImportError:
            return "mlx-lm (version unknown)"
    if server == "mlx-vlm":
        try:
            import mlx.core as mx
            import mlx_vlm

            return f"mlx-vlm {mlx_vlm.__version__}, mlx {mx.__version__}"
        except ImportError:
            return "mlx-vlm (version unknown)"
    # examples/serve under another name (`--server serve-draft --command ...`) is still it
    if server == "serve" or server.startswith("serve-"):
        try:
            sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
            return f"mlx-rt {sha}"
        except OSError:
            return "mlx-rt"
    return server


def run(args):
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    command = args.command or SERVERS[args.server]
    prompts = Prompts(args.tokenizer or args.model)
    Chat.model = args.model
    server = Server(command, out / f"{args.server}.log")
    result = {
        "server": args.server,
        "command": command,
        "version": version_of(args.server, command),
        "model": pathlib.Path(args.model).name,
        "machine": machine(),
        "runs": args.runs,
        "workloads": {},
        "notes": [],
    }
    try:
        result["startup"] = server.start(args.model)
        footprint = Footprint(server.process.pid)
        for w in args.workloads.split(","):
            started = time.perf_counter()
            notes = []
            counted = speculation(server.port)
            io, tier = disk_io(server.process.pid), tier_counters(server.port)
            if w == "1":
                value = workload_1(server.port, prompts, args.runs, notes)
            elif w == "2":
                value = workload_2(server.port, prompts, args.runs, notes)
            elif w == "3":
                value = workload_3(server.port, prompts, args.runs, notes, footprint)
            elif w == "4":
                value = workload_4(server.port, prompts, args.runs, notes)
            elif w == "5":
                value = workload_5(server.port, prompts, args.runs, notes)
            elif w == "6":
                value = workload_6(server.port, prompts, args.runs, notes)
            elif w == "9":
                value = workload_9(server.port, prompts, args.runs, notes)
            elif w == "7":
                value = workload_7(server.port, prompts, args.runs, notes, footprint)
            elif w == "8":
                value = workload_8(server.port, prompts, args.runs, notes, footprint)
            elif w == "smoke":
                value = workload_smoke(server.port, prompts, args.runs, notes)
            else:
                raise SystemExit(f"no workload {w}")
            value["seconds"] = time.perf_counter() - started
            # the server's reads and writes of files during the workload, and its disk tier's counters
            value["disk"] = {
                "io_before": io,
                "io_after": disk_io(server.process.pid),
                "tier_before": tier,
                "tier_after": tier_counters(server.port),
            }
            counted = speculated(counted, speculation(server.port))
            if counted:
                value["speculation"] = counted
            result["workloads"][w] = value
            result["notes"] += [f"workload {w}: {n}" for n in sorted(set(notes))]
            print(f"{args.server}: workload {w} done in {value['seconds']:.0f} s", file=sys.stderr)
            (out / f"{args.server}.json").write_text(json.dumps(result, indent=1))
    finally:
        asked = time.perf_counter()
        server.stop()
        # from SIGTERM to the process's end
        result["stopping_s"] = time.perf_counter() - asked
    (out / f"{args.server}.json").write_text(json.dumps(result, indent=1))


def machine():
    def sysctl(name):
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()

    memory = int(sysctl("hw.memsize") or 0) // (1 << 30)
    os_version = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip()
    return f"{sysctl('machdep.cpu.brand_string')} {memory} GB, macOS {os_version}"


# ---------------------------------------------------------------------------------------------
# correctness gate


GATE_PROMPTS = [
    "Why is the sky blue?",
    "Write a short poem about the sea.",
    "What is 17 times 23? Explain step by step.",
]

# a picture (by seed) and a question about it
GATE_IMAGES = [
    (11, "Describe this image in one sentence."),
    (12, "What shapes and colours are in this picture?"),
    (13, "How many discs are in this image, and where are they?"),
]


def piece_text(model):
    """What a token named in a server's log probabilities reads as. mlx-lm names a token as the
    vocabulary writes it ("Ġtide" for " tide"); a name that is not a vocabulary entry is taken as
    text already."""
    try:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(pathlib.Path(model) / "tokenizer.json"))
    except Exception:  # no tokenizer to ask: the names as they are
        return lambda token: token

    def text(token):
        number = tokenizer.token_to_id(token)
        return token if number is None else tokenizer.decode([number], skip_special_tokens=False)

    return text


def parted(reference, answer, logprobs, text=lambda token: token):
    """Where `answer` leaves the reference's answer, from the reference's log probabilities: the
    token it picked there, and the candidate the other answer goes on with, if it is among them.
    The difference of two log probabilities is the difference of the two scores. `text` gives what
    a token of the log probabilities reads as."""
    def found(at, step, read):
        """What the reference picked at `at` and the candidate there that `answer` goes on with."""
        rest = answer[len(read) :]
        token = text(step["token"])
        candidates = [(text(c["token"]), c["logprob"]) for c in step.get("top_logprobs") or []]
        going_on = (c for c in candidates if c[0] and c[0] != token and rest.startswith(c[0]))
        other = max(going_on, key=lambda c: len(c[0]), default=None)
        return {
            "token": at,
            "reference": [token, step["logprob"]],
            "other": other and list(other),
            "difference": other and step["logprob"] - other[1],
            "candidates": [list(c) for c in candidates],
        }

    read = ""
    before = None
    for at, step in enumerate((logprobs or {}).get("content") or []):
        if not answer.startswith(read + text(step["token"])):
            here = found(at, step, read)
            # the answers can have parted one token earlier, at a token that begins as the
            # reference's does (" settle" where the reference has " se" and then "ep")
            earlier = found(*before) if before and not here["other"] else None
            longer = earlier and earlier["other"] and len(earlier["other"][0]) > len(earlier["reference"][0])
            return earlier if longer else here
        before = (at, step, read)
        read += text(step["token"])
    return None


def gate(args):
    """Greedy chat answers of 32 tokens from each server, compared with the first's (with their
    prompts' token counts). The first server is asked for its log probabilities too (the 5 highest
    at every token): where another's answer parts from its own, the report shows how far apart the
    first server's scores of the two tokens were, to tell a tie from a difference."""
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    answers, prompt_tokens, logprobs = {}, {}, []
    commands = dict(c.split("=", 1) for c in args.command)
    asked = dict(a.split("=", 1) for a in args.ask)
    for name in args.server:
        server = Server(commands.get(name) or SERVERS[name], out / f"gate-{name}.log")
        try:
            server.start(args.model)
            answers[name] = []
            asks = (
                [[image_part(seed), {"type": "text", "text": question}] for seed, question in GATE_IMAGES]
                if args.images
                else [story(n) for n in range(len(STORIES))]
                if args.stories
                else GATE_PROMPTS
            )
            for content in asks:
                request = {
                    "model": asked.get(name, args.model),
                    "messages": [{"role": "user", "content": content}],
                    "max_tokens": 256 if args.stories else 32,
                    "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                if name == args.server[0]:
                    request.update(logprobs=True, top_logprobs=5)
                body = json.dumps(request)
                conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=600)
                conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
                reply = json.loads(conn.getresponse().read())
                prompt_tokens.setdefault(name, []).append((reply.get("usage") or {}).get("prompt_tokens"))
                answers[name].append(reply["choices"][0]["message"]["content"] if "choices" in reply else reply)
                if name == args.server[0]:
                    logprobs.append(reply["choices"][0].get("logprobs") if "choices" in reply else None)
        finally:
            server.stop()
    first = args.server[0]
    text = piece_text(args.model)
    report = {
        "answers": answers,
        "prompt_tokens": prompt_tokens,
        "equal": {n: answers[n] == answers[first] for n in answers},
        "parted": {
            n: [
                parted(theirs, ours, lp, text)
                if ours != theirs and isinstance(ours, str) and isinstance(theirs, str)
                else None
                for ours, theirs, lp in zip(answers[n], answers[first], logprobs)
            ]
            for n in answers
            if n != first
        },
    }
    (out / "gate.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report["equal"]))
    print(json.dumps(report["parted"], ensure_ascii=False))


# ---------------------------------------------------------------------------------------------
# tables


def fmt(value, scale=1.0, digits=1):
    return "–" if value is None else f"{value * scale:.{digits}f}"


def table(args):
    results = [json.loads(p.read_text()) for p in sorted(pathlib.Path(args.dir).glob("*.json")) if p.name != "gate.json"]
    results = [r for r in results if "workloads" in r]
    names = [r["server"] for r in results]
    print("| Measure | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))

    def row(label, getter):
        cells = []
        for r in results:
            try:
                cells.append(getter(r))
            except (KeyError, TypeError):
                cells.append("–")
        print(f"| {label} | " + " | ".join(cells) + " |")

    w = lambda r, n: r["workloads"][n]  # noqa: E731
    row("1. decode, tok/s (median)", lambda r: fmt(w(r, "1")["decode_tok_s"]["median"]))
    row("1. prefill 4096, tok/s (median)", lambda r: fmt(w(r, "1")["prefill_tok_s"]["median"], digits=0))
    row("2. TTFT of the short request, ms (median)", lambda r: fmt(w(r, "2")["ttft_s"]["median"], 1e3, 0))
    row("2. TTFT of the short request, ms (p95)", lambda r: fmt(w(r, "2")["ttft_s"]["p95"], 1e3, 0))
    for c in (4, 8):
        row(f"3. {c} clients, tok/s (median)", lambda r, c=c: fmt(w(r, "3")[f"clients_{c}"]["tok_s"]["median"]))
        row(f"3. {c} clients, time per output token, ms (p95)", lambda r, c=c: fmt(w(r, "3")[f"clients_{c}"]["tpot_s"]["p95"], 1e3))
    row("3. peak footprint at 8 clients, GiB", lambda r: fmt(w(r, "3")["peak_footprint_bytes"], 1 / (1 << 30), 2))
    row("3. the kernel's peak footprint at 8 clients, GiB", lambda r: fmt(w(r, "3")["kernel_peak_footprint_bytes"], 1 / (1 << 30), 2))
    row("3. peak footprint at 8 clients without what the prefix cache keeps, GiB", lambda r: fmt(w(r, "3")["kv"]["peak_without_kept_bytes"], 1 / (1 << 30), 2))
    row("3. kept for later requests at most, GiB", lambda r: fmt(w(r, "3")["kv"]["max_kept_bytes"], 1 / (1 << 30), 2))
    row("3. KV pool / blocks holding tokens (running or kept)", lambda r: fmt(w(r, "3")["kv"]["pool_over_blocks_in_use"], digits=2))
    row("3. KV pool / bytes of the run's tokens", lambda r: fmt(w(r, "3")["kv"]["pool_over_tokens"], digits=2))
    row("4. turn 4 TTFT, ms (median)", lambda r: fmt(w(r, "4")["turn4_ttft_s"]["median"], 1e3, 0))
    row("4. same prompt cold, ms (median)", lambda r: fmt(w(r, "4")["cold_ttft_s"]["median"], 1e3, 0))
    row("4. turn 4 / cold (median)", lambda r: fmt(w(r, "4")["ratio"]["median"], digits=2))
    row("5. image and question, TTFT, ms (median)", lambda r: fmt(w(r, "5")["ttft_s"]["median"], 1e3, 0))
    row("5. image and question, TTFT, ms (p95)", lambda r: fmt(w(r, "5")["ttft_s"]["p95"], 1e3, 0))
    row("5. decode after an image, tok/s (median)", lambda r: fmt(w(r, "5")["decode_tok_s"]["median"]))
    for kind, label in (("copy", "a text to repeat"), ("free", "a story to write")):
        row(f"6. {label}, decode tok/s (median)", lambda r, k=kind: fmt(w(r, "6")[k]["decode_tok_s"]["median"]))
        row(f"6. {label}, time per output token, ms (median)", lambda r, k=kind: fmt(w(r, "6")[k]["tpot_s"]["median"], 1e3))
        row(f"6. {label}, proposed tokens accepted, %", lambda r, k=kind: fmt(w(r, "6")[k]["speculation"]["accepted_share"], 100))
    for n in ("1", "3"):
        row(f"{n}. proposed tokens accepted, %", lambda r, n=n: fmt(w(r, n)["speculation"]["accepted_share"], 100))
    for different, label in ((0, "the base model"), (1, "1 adapter"), (2, "2 adapters"), (8, "8 adapters")):
        key = f"adapters_{different}"
        row(f"7. 8 clients on {label}, tok/s (median)", lambda r, key=key: fmt(w(r, "7")[key]["tok_s"]["median"]))
        row(
            f"7. 8 clients on {label}, time per output token, ms (median)",
            lambda r, key=key: fmt(w(r, "7")[key]["tpot_s"]["median"], 1e3),
        )
        row(
            f"7. 8 clients on {label}, time per output token, ms (p95)",
            lambda r, key=key: fmt(w(r, "7")[key]["tpot_s"]["p95"], 1e3),
        )
    for different, label in ((0, "the base model"), (1, "1 adapter"), (8, "8 adapters")):
        key = f"adapters_{different}"
        row(f"8. 8 clients on {label}, staggered, tok/s (median)", lambda r, key=key: fmt(w(r, "8")[key]["tok_s"]["median"]))
        row(
            f"8. 8 clients on {label}, staggered, time per output token, ms (median)",
            lambda r, key=key: fmt(w(r, "8")[key]["tpot_s"]["median"], 1e3),
        )
        row(
            f"8. 8 clients on {label}, staggered, time to first token, ms (median)",
            lambda r, key=key: fmt(w(r, "8")[key]["ttft_s"]["median"], 1e3, 0),
        )
    row("7. adapters' arrays, MiB", lambda r: fmt(w(r, "7")["adapter_bytes"], 1 / (1 << 20), 1))
    row("7. footprint before the workload, GiB", lambda r: fmt(w(r, "7")["footprint_bytes_before"], 1 / (1 << 30), 2))
    row("smoke: 4 clients, tok/s (median)", lambda r: fmt(w(r, "smoke")["tok_s"]["median"]))
    row("start-up to /v1/models, s", lambda r: fmt(r["startup"]["models_s"], digits=2))
    row("start-up to first token, s", lambda r: fmt(r["startup"]["first_token_s"], digits=2))
    print()
    for r in results:
        print(f"- {r['server']}: {r['version']}; `{r['command']}`; {r['machine']}; {r['runs']} runs")
        for note in r.get("notes", []):
            print(f"  - {note}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("--server", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workloads", default="1,2,3,4")
    r.add_argument("--runs", type=int, default=5)
    r.add_argument("--command")
    r.add_argument("--tokenizer", help="the directory of tokenizer.json, if not --model")
    g = sub.add_parser("gate")
    g.add_argument("--server", action="append", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--command", action="append", default=[], help="name=command: a server's command, if not its default")
    g.add_argument("--images", action="store_true", help="questions about images, for vision models")
    g.add_argument("--stories", action="store_true", help="workload 6's five stories, 256 tokens each, in place of the three prompts")
    g.add_argument(
        "--ask",
        action="append",
        default=[],
        help="name=model id: the model a server's requests name, if not --model (an adapter served as a model)",
    )
    t = sub.add_parser("table")
    t.add_argument("dir")
    args = parser.parse_args()
    {"run": run, "gate": gate, "table": table}[args.what](args)


if __name__ == "__main__":
    main()
