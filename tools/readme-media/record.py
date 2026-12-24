#!/usr/bin/env python3
"""Records what the README's animations replay: when each piece of a streamed answer arrived.

    record.py quickstart --model <dir> --out quickstart.json [--runs 3]
              --command 'target/release/mlx-rt-serve --model {model} --port {port}'
    record.py short --server mlx-rt --model <dir> --out short-mlx-rt.json [--runs 3]
              --command 'target/size/mlx-rt-serve --model {model} --port {port}'
    record.py short --server mlx-lm --model <dir> --out short-mlx-lm.json [--runs 3]
              --command '{python} -m mlx_lm server --model {model} --port {port}
                         --decode-concurrency 32 --prompt-concurrency 8'
    record.py short --server mlx-swift-lm --model <dir> --out short-mlx-swift-lm.json [--runs 3]
              --command '<dd>/Build/Products/Release/swift-server --model {model} --port {port}'
    record.py chat --model <dir> --out chat-mlx-rt.json [--runs 3] [--max-tokens 300]
              --command 'target/size/mlx-rt-serve --model {model} --port {port}'

`quickstart` starts the server anew for every run, notes when each line it prints arrived, and
sends the README's chat request with `"stream": true`.

`short` is workload 2 of tools/bench/bench.py (docs/bench.md), with the same prompts, lengths and
pauses: after a warm-up, three clients send 8192-token prompts back to back (64 tokens out each);
2 s after they start, a fourth sends a 64-token prompt every 2 s (16 tokens out), ten in a run.
One server runs all the runs.

`chat` sends one chat request at a time to one server, after a warm-up request, and notes the
peak memory footprint of the server's process when the runs are done.

Every time written is read from `time.perf_counter()` when the bytes came out of the socket or
the pipe. The model's directory is not written: the server's lines, which only `quickstart`
keeps, have it replaced by `<model>`.
Python's standard library and `tokenizers` (through bench.py, for prompts of exact lengths).
"""

import argparse
import ctypes
import http.client
import json
import pathlib
import shlex
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "bench"))
import bench  # noqa: E402  (tools/bench/bench.py: prompts, ports, the machine)


def stream(port, path, body):
    """One streamed request: its pieces as (seconds since it was sent, field, text)."""
    pieces, usage, error = [], None, None
    sent = time.perf_counter()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            return {"error": f"HTTP {response.status}: {response.read()[:300]!r}", "pieces": []}
        buffer, done = b"", False
        while not done:
            chunk = response.read1(65536)
            if not chunk:
                break
            now = time.perf_counter() - sent
            buffer += chunk
            while b"\n\n" in buffer:
                event, buffer = buffer.split(b"\n\n", 1)
                for line in event.split(b"\n"):
                    if not line.startswith(b"data: "):
                        continue
                    data = line[6:].strip()
                    if data == b"[DONE]":
                        done = True
                        continue
                    message = json.loads(data)
                    usage = message.get("usage") or usage
                    for choice in message.get("choices") or []:
                        delta = choice.get("delta") or {}
                        for field, text in (
                            ("text", choice.get("text")),
                            ("content", delta.get("content")),
                            ("reasoning", delta.get("reasoning_content") or delta.get("reasoning")),
                        ):
                            if text:
                                pieces.append([round(now, 4), field, text])
        conn.close()
    except Exception as failure:  # noqa: BLE001 (written with the run)
        error = repr(failure)
    return {"error": error, "usage": usage, "pieces": pieces}


def first(result, fields=("text", "content", "reasoning")):
    return next((t for t, field, _ in result["pieces"] if field in fields), None)


class Server:
    """The server process, with the time of every line it prints."""

    def __init__(self, command, model, port=None):
        self.port = port or bench.free_port()
        self.model = str(model)
        args = shlex.split(command.format(model=model, port=self.port, python=sys.executable))
        self.lines = []
        self.launched = time.perf_counter()
        self.process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for raw in self.process.stdout:
            now = time.perf_counter() - self.launched
            text = raw.decode("utf-8", "replace").rstrip("\n").replace(self.model, "<model>")
            self.lines.append([round(now, 4), text])

    def ready(self):
        """Seconds from the launch until /v1/models answers."""
        while time.perf_counter() - self.launched < 600:
            if self.process.poll() is not None:
                raise RuntimeError(f"the server exited with {self.process.returncode}: {self.lines}")
            try:
                if bench.get(self.port, "/v1/models")[0] == 200:
                    return round(time.perf_counter() - self.launched, 4)
            except OSError:
                pass
            time.sleep(0.01)
        raise RuntimeError("the server did not answer /v1/models in 600 s")

    def peak_footprint(self):
        """The peak memory footprint of the process so far, in bytes (macOS; None elsewhere)."""
        try:
            info = (ctypes.c_uint64 * 64)()  # rusage_info_v4: a 16-byte uuid, then 64-bit counters
            if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(self.process.pid, 4, ctypes.byref(info)):
                return None
            return int(info[2 + 28])  # ri_lifetime_max_phys_footprint
        except OSError:
            return None

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


QUICKSTART = {
    "messages": [{"role": "user", "content": "Why is the sky blue?"}],
    "max_tokens": 64,
    "stream": True,
}


def quickstart(args):
    runs = []
    for _ in range(args.runs):
        server = Server(args.command, args.model, args.port)
        try:
            ready = server.ready()
            body = dict(QUICKSTART, **json.loads(args.body or "{}"))
            answer = stream(server.port, "/v1/chat/completions", body)
        finally:
            server.stop()
        runs.append({
            "ready_s": ready,
            "port": server.port,
            "server_lines": server.lines,
            "request": body,
            "first_token_s": first(answer),
            **answer,
        })
        print(f"ready {ready:.3f} s, first token {runs[-1]['first_token_s']} s, {answer['usage']}", flush=True)
        time.sleep(args.pause)
    return {"runs": runs}


def short(args):
    prompts = bench.Prompts(args.model)
    server = Server(args.command, args.model)
    seed = iter(range(2_000_000, 3_000_000))
    lock = threading.Lock()

    def completion(length, max_tokens):
        with lock:
            prompt = prompts.make(length, next(seed))
        body = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        return stream(server.port, "/v1/completions", body)

    runs = []
    try:
        ready = server.ready()
        completion(64, 4)  # warm-up
        for _ in range(args.runs):
            stop = threading.Event()
            long_requests = []
            started = time.perf_counter()

            def heavy():
                while not stop.is_set():
                    sent = time.perf_counter() - started
                    result = completion(8192, 64)
                    long_requests.append({
                        "sent_s": round(sent, 4),
                        "first_token_s": first(result),
                        "last_token_s": result["pieces"][-1][0] if result["pieces"] else None,
                        "usage": result["usage"],
                        "error": result["error"],
                    })

            threads = [threading.Thread(target=heavy) for _ in range(3)]
            for thread in threads:
                thread.start()
            time.sleep(2)
            probes = []
            while len(probes) < args.probes:
                sent = time.perf_counter()
                result = completion(64, 16)
                probes.append({"sent_s": round(sent - started, 4), "first_token_s": first(result), **result})
                print(f"{args.server}: short request sent at {probes[-1]['sent_s']:.2f} s, "
                      f"first token after {probes[-1]['first_token_s']} s", flush=True)
                time.sleep(max(0.0, 2.0 - (time.perf_counter() - sent)))
            stop.set()
            for thread in threads:
                thread.join()
            runs.append({"short_requests": probes, "long_requests": sorted(long_requests, key=lambda r: r["sent_s"])})
            time.sleep(args.pause)
    finally:
        server.stop()
    return {"server": args.server, "ready_s": ready, "runs": runs}


CHAT = {
    "messages": [{
        "role": "user",
        "content": "Why do we see lightning before we hear thunder, and how can I tell how far away a storm is? "
                   "Answer in two short paragraphs.",
    }],
    "temperature": 0,
    "stream": True,
    "stream_options": {"include_usage": True},
}


def chat(args):
    server = Server(args.command, args.model)
    body = dict(CHAT, max_tokens=args.max_tokens, **json.loads(args.body or "{}"))
    runs = []
    try:
        ready = server.ready()
        warm = dict(body, max_tokens=8, messages=[{"role": "user", "content": "Say hello."}])
        stream(server.port, "/v1/chat/completions", warm)
        time.sleep(args.pause)
        for _ in range(args.runs):
            answer = stream(server.port, "/v1/chat/completions", body)
            runs.append({"request": body, "first_token_s": first(answer), **answer})
            tokens = (answer["usage"] or {}).get("completion_tokens")
            last = answer["pieces"][-1][0] if answer["pieces"] else None
            print(f"first token {runs[-1]['first_token_s']} s, {tokens} tokens, the last after {last} s, "
                  f"{len(answer['pieces'])} pieces, {answer['error']}", flush=True)
            time.sleep(args.pause)
        peak = server.peak_footprint()
    finally:
        server.stop()
    return {"ready_s": ready, "peak_footprint_bytes": peak, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    for name in ("quickstart", "short", "chat"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--command", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--runs", type=int, default=3)
        p.add_argument("--pause", type=float, default=5.0, help="seconds between runs")
        p.add_argument("--version", default="", help="what the server is, for the record")
    sub.choices["quickstart"].add_argument("--body", help="JSON merged into the request")
    sub.choices["quickstart"].add_argument("--port", type=int, help="the port to listen on (default: a free one)")
    sub.choices["chat"].add_argument("--body", help="JSON merged into the request")
    sub.choices["chat"].add_argument("--max-tokens", type=int, default=300)
    sub.choices["short"].add_argument("--server", required=True)
    sub.choices["short"].add_argument("--probes", type=int, default=10)
    args = parser.parse_args()
    result = {"quickstart": quickstart, "short": short, "chat": chat}[args.what](args)
    record = {
        "what": args.what,
        "machine": bench.machine(),
        "model": pathlib.Path(args.model).name,
        "command": args.command,
        "version": args.version,
        **result,
    }
    pathlib.Path(args.out).write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
