"""One level of SiliconBench's speed benchmark against one server, as its `run_all_apple.sh` runs a
level: a fresh server, `scripts/benchmark.py` unmodified (3 warm-ups, 100 requests in a closed loop
at one concurrency), the server stopped afterwards. Beside it, the server process's physical
footprint (`proc_pid_rusage`, `ri_phys_footprint`) sampled every second.

SiliconBench: https://github.com/WindChimeRan/SiliconBench (arXiv 2609.19169). The numbers of
docs/bench-siliconbench.md were made with its commit 58cc538.

  python tools/bench/siliconbench.py level --benchmark <SiliconBench>/scripts/benchmark.py \
      --name serve --command 'target/size/mlx-rt-serve --model {model} --port {port}' \
      --model <model directory> --split chat --concurrency 1 --out <directory>

  # mlx-lm's server as SiliconBench's serve_mlx_lm.sh starts it; it takes the model of each
  # request from the request, so the benchmark is given the directory as the model's name
  python tools/bench/siliconbench.py level --benchmark <SiliconBench>/scripts/benchmark.py \
      --name mlx_lm --command '<python> -m mlx_lm.server --model {model} --port {port}' \
      --request-model <model directory> \
      --model <model directory> --split agent --concurrency 16 --out <directory>

  python tools/bench/siliconbench.py table <directory>        # the levels found there, as Markdown

Files written, per level: `<name>_<split>_c<N>.json` (benchmark.py's result, with its `machine.host`
field emptied), `..._outputs.jsonl` (its outputs file), `..._memory.json` (the footprint: peak,
the samples, the kernel's maximum since the server started, how long the server took to answer
`/v1/models`, how it ended on SIGTERM, the bytes the server read from and wrote to files by the
time it answered, when the measured requests started and when they ended) and `..._benchmark.log`
(what benchmark.py printed).
With `--stats` (examples/serve only), `..._memory.json` also has the server's counters
(`GET /v1/stats`) every second: their largest values, and the counters when the measured requests
start (after the warm-ups) and when they have ended, so that the prompt tokens found cached
during the measured requests are the difference of `cached_tokens`. Python's standard library
only; benchmark.py itself needs aiohttp, so run this with a Python that has it, or name one with
`--python`.
"""

import argparse
import ctypes
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path


def footprint(lib, pid):
    """The physical footprint of a process in bytes, or None once it is gone."""
    buffer = ctypes.create_string_buffer(256)
    # RUSAGE_INFO_V0: ri_uuid[16], then 64-bit fields; ri_phys_footprint is the eighth
    if lib.proc_pid_rusage(pid, 0, buffer) != 0:
        return None
    return int.from_bytes(buffer.raw[16 + 7 * 8 : 16 + 8 * 8], "little")


def lifetime_peak(lib, pid):
    """The kernel's maximum of the process's physical footprint since it started
    (`ri_lifetime_max_phys_footprint`, the 29th 64-bit field of RUSAGE_INFO_V4), or None."""
    buffer = ctypes.create_string_buffer(512)
    if lib.proc_pid_rusage(pid, 4, buffer) != 0:
        return None
    return int.from_bytes(buffer.raw[16 + 28 * 8 : 16 + 29 * 8], "little")


def disk_io(lib, pid):
    """What a process has read from and written to storage so far, or None: `ri_diskio_bytesread`,
    `ri_diskio_byteswritten` and `ri_logical_writes` (writes to files, also those not on the disk
    yet), the 17th, 18th and 28th 64-bit fields of RUSAGE_INFO_V4."""
    buffer = ctypes.create_string_buffer(512)
    if lib.proc_pid_rusage(pid, 4, buffer) != 0:
        return None
    field = lambda i: int.from_bytes(buffer.raw[16 + i * 8 : 16 + (i + 1) * 8], "little")
    return {"bytes_read": field(16), "bytes_written": field(17), "logical_writes": field(27)}


def server_stats(port):
    """examples/serve's counters, or None."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/stats", timeout=2) as reply:
            return json.loads(reply.read())
    except Exception:
        return None


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def level(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{args.name}_{args.split}_c{args.concurrency}"
    port = args.port or free_port()
    command = [part.format(model=args.model, port=port) for part in shlex.split(args.command)]
    server_log = open(f"{stem}_server.log", "w")
    started = time.time()
    server = subprocess.Popen(command, stdout=server_log, stderr=subprocess.STDOUT)
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    samples = []
    sampling = True
    # with --stats: the largest of each of the server's counters, and the counters at the measured
    # requests' start and end
    counters = {"max": {}, "at_start": None, "at_end": None}
    # the server's reads and writes of files when it answers, and as the measured requests start and end
    io = {"ready": None, "at_start": None, "at_end": None}

    def sample():
        while sampling:
            value = footprint(lib, server.pid)
            if value:
                samples.append(value)
            stats = server_stats(port) if args.stats else None
            for key, value in (stats or {}).items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    counters["max"][key] = max(counters["max"].get(key, 0), value)
            time.sleep(1.0)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    status = None
    try:
        # ready when /v1/models answers, with our process alive, as serve_mlx_lm.sh waits
        while True:
            if server.poll() is not None:
                raise SystemExit(f"the server ended while starting (status {server.returncode}); see {stem}_server.log")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2):
                    break
            except Exception:
                if time.time() - started > 300:
                    raise SystemExit("the server did not answer /v1/models within 300 s")
                time.sleep(0.2)
        ready = time.time() - started
        io["ready"] = disk_io(lib, server.pid)
        benchmark = [
            args.python,
            args.benchmark,
            "--framework",
            args.name,
            "--port",
            str(port),
            "--concurrency",
            str(args.concurrency),
            "--requests",
            str(args.requests),
            "--warmup",
            str(args.warmup),
            "--split",
            args.split,
            "--output",
            f"{stem}.json",
            "--outputs",
            f"{stem}_outputs.jsonl",
        ]
        if args.request_model:
            benchmark += ["--model", args.request_model]
        if args.prompts:
            benchmark += ["--prompts", args.prompts]
        with open(f"{stem}_benchmark.log", "w") as log:
            # its lines as it prints them, not when a pipe's buffer fills
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            run = subprocess.Popen(benchmark, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            for line in run.stdout:
                sys.stdout.write(line)
                log.write(line)
                # benchmark.py prints this after its warm-ups, as the measured requests start
                if line.strip().startswith("Running "):
                    io["at_start"] = disk_io(lib, server.pid)
                    if args.stats:
                        counters["at_start"] = server_stats(port)
            status = run.wait()
        io["at_end"] = disk_io(lib, server.pid)
        if args.stats:
            counters["at_end"] = server_stats(port)
    finally:
        sampling = False
        lifetime = lifetime_peak(lib, server.pid) if server.poll() is None else None
        asked = time.time()
        server.send_signal(signal.SIGTERM)
        try:
            ended = server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            ended = "killed after 10 s"
            server.wait()
        stopping = time.time() - asked
        sampler.join()
        server_log.close()
    memory = {
        "name": args.name,
        "split": args.split,
        "concurrency": args.concurrency,
        "command": args.command,
        "ready_s": round(ready, 2),
        "peak_footprint_bytes": max(samples) if samples else None,
        "lifetime_peak_footprint_bytes": lifetime,
        "samples_every_s": 1.0,
        "footprint_bytes": samples,
        "status_after_sigterm": ended,
        "stopping_s": round(stopping, 2),
        "benchmark_status": status,
        "disk_io": io,
    }
    if args.stats:
        memory["server_stats"] = counters
    Path(f"{stem}_memory.json").write_text(json.dumps(memory) + "\n")
    result = Path(f"{stem}.json")
    if result.exists():
        # the machine is named in the write-up by chip and memory
        data = json.loads(result.read_text())
        data.get("machine", {})["host"] = ""
        if args.request_model:
            data["model"] = Path(data.get("model", "")).name
        result.write_text(json.dumps(data, indent=2) + "\n")
    print(f"peak footprint {max(samples) / 2**30:.2f} GiB; the server ended with {ended} in {stopping:.2f} s")
    return status or 0


def table(args):
    rows = []
    for path in sorted(Path(args.directory).glob("*_c*.json")):
        data = json.loads(path.read_text())
        if "concurrency_results" not in data:
            continue
        name, split, concurrency = path.stem.rsplit("_", 2)
        memory = Path(str(path)[: -len(".json")] + "_memory.json")
        peak = json.loads(memory.read_text())["peak_footprint_bytes"] if memory.exists() else None
        for result in data["concurrency_results"]:
            rows.append((split, result["concurrency"], name, result, peak))
    rows.sort(key=lambda row: (row[0] != "chat", row[1], row[2]))
    print(
        "| Split | Concurrency | Server | Failed | TTFT avg (ms) | TTFT p99 (ms) | Throughput avg (tok/s) "
        "| Output (tok/s) | ITL avg (ms) | Latency p50 (s) | Wall (s) | Peak footprint (GiB) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for split, concurrency, name, r, peak in rows:
        cells = [
            split,
            str(concurrency),
            name,
            f"{r.get('failed', 0)} of {r.get('num_requests')}",
            f"{r.get('ttft_avg_ms', 0):.1f}",
            f"{r.get('ttft_p99_ms', 0):.1f}",
            f"{r.get('throughput_avg_tps', 0):.1f}",
            f"{r.get('output_throughput_tps', 0):.1f}",
            f"{r.get('itl_avg_ms', 0):.1f}",
            f"{r.get('latency_p50_s', 0):.2f}",
            f"{r.get('wall_time_s', 0):.1f}",
            f"{peak / 2**30:.2f}" if peak else "",
        ]
        print("| " + " | ".join(cells) + " |")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command_name", required=True)
    one = commands.add_parser("level")
    one.add_argument("--benchmark", required=True, help="SiliconBench's scripts/benchmark.py")
    one.add_argument("--python", default=sys.executable, help="the Python that runs benchmark.py (needs aiohttp)")
    one.add_argument("--name", required=True, help="the server's name in the files and in benchmark.py's --framework")
    one.add_argument("--command", required=True, help="the server's command line, with {model} and {port}")
    one.add_argument("--model", required=True, help="the model directory")
    one.add_argument("--request-model", help="benchmark.py's --model; without it, it asks /v1/models")
    one.add_argument("--split", choices=["chat", "agent"], required=True)
    one.add_argument("--concurrency", type=int, required=True)
    one.add_argument("--requests", type=int, default=100)
    one.add_argument("--warmup", type=int, default=3)
    one.add_argument("--prompts", help="benchmark.py's --prompts: a local copy of the split's prompt file")
    one.add_argument("--port", type=int)
    one.add_argument("--stats", action="store_true", help="sample examples/serve's /v1/stats every second")
    one.add_argument("--out", required=True)
    listing = commands.add_parser("table")
    listing.add_argument("directory")
    args = parser.parse_args()
    return level(args) if args.command_name == "level" else table(args)


if __name__ == "__main__":
    sys.exit(main())
