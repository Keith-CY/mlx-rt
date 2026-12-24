#!/usr/bin/env python3
"""Records what the README's two animations replay: when each piece of a streamed answer arrived.

    record.py quickstart --model <dir> --out quickstart.json [--runs 3]
              --command 'target/release/mlx-rt-serve --model {model} --port {port}'
    record.py short --server mlx-rt --model <dir> --out short-mlx-rt.json [--runs 3]
              --command 'target/size/mlx-rt-serve --model {model} --port {port}'
    record.py short --server mlx-lm --model <dir> --out short-mlx-lm.json [--runs 3]
              --command '{python} -m mlx_lm server --model {model} --port {port}
                         --decode-concurrency 32 --prompt-concurrency 8'

`quickstart` starts the server anew for every run, notes when each line it prints arrived, and
sends the README's chat request with `"stream": true`.

`short` is workload 2 of tools/bench/bench.py (docs/bench.md), with the same prompts, lengths and
pauses: after a warm-up, three clients send 8192-token prompts back to back (64 tokens out each);
2 s after they start, a fourth sends a 64-token prompt every 2 s (16 tokens out), ten in a run.
One server runs all the runs.

Every time written is read from `time.perf_counter()` when the bytes came out of the socket or
the pipe. The model's directory is not written: the server's lines, which only `quickstart`
keeps, have it replaced by `<model>`.
Python's standard library and `tokenizers` (through bench.py, for prompts of exact lengths).
"""

import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    for name in ("quickstart", "short"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--command", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--runs", type=int, default=3)
        p.add_argument("--pause", type=float, default=5.0, help="seconds between runs")
        p.add_argument("--version", default="", help="what the server is, for the record")
    sub.choices["quickstart"].add_argument("--body", help="JSON merged into the request")
    sub.choices["quickstart"].add_argument("--port", type=int, help="the port to listen on (default: a free one)")
    sub.choices["short"].add_argument("--server", required=True)
    sub.choices["short"].add_argument("--probes", type=int, default=10)
    args = parser.parse_args()
    result = (quickstart if args.what == "quickstart" else short)(args)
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
