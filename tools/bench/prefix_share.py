#!/usr/bin/env python3
"""Workloads where what the prefix cache keeps for later requests decides how much of each prompt is
read again: several conversations revisited in turn, and agent-like sessions that grow a prompt
from one long shared system text. One server per run, started with the given command (bench.py's
`Server`), so that what it keeps comes only from the run.

    prefix_share.py conversations --model <dir> --out <file.json> --command '<server; {model} {port}>'
        [--conversations 16] [--clients 16] [--history 1024] [--turns 3] [--user 64] [--answer 64]
    prefix_share.py agent --model <dir> --out <file.json> --command '...'
        [--sessions 16] [--clients 8] [--system 4096] [--task 64] [--steps 4] [--tool 1024]
        [--answer 64] [--stagger 2]
    prefix_share.py table <file.json>...      # Markdown rows of the runs given

conversations: each conversation has a text of its own of `--history` tokens, then turns of
`--user` tokens of user text and `--answer` tokens out. Turns are taken in rounds, turn 1 of every
conversation, then turn 2 of every one, by `--clients` clients that take the next turn in that
order as soon as they are free (a conversation's turn waits for its turn before). Turn 1 reads
each history cold; every later turn sends the whole conversation again with one new user turn,
so the server can resume it after what it kept of the conversation's last request.

agent: `--sessions` sessions, `--clients` at a time, client i starting `--stagger` seconds after
client i - 1 and running its sessions one after another. Every session starts with the same
system text of `--system` tokens and a task of its own of `--task` tokens; each of its `--steps`
later requests appends the answer and a tool's output of `--tool` tokens of its own, as an agent
that calls a tool and sends what came back. Step 1 can resume the shared system text; the later
steps the session's own prompt so far.

Text is bench.py's word list; every request asks for exactly `--answer` tokens (`ignore_eos`), at
temperature 0, through /v1/completions. Recorded for every request: its prompt tokens, the
tokens the server found cached (`usage.prompt_tokens_details.cached_tokens`), the time to first
token and the time per output token; for the run: the output tokens over the wall time, the
server process's peak physical footprint (the kernel's maximum over the run, which no sample can
miss, and its maximum since it started), and the server's counters (`/v1/stats`) every 0.25 s:
the pool's blocks, those held and cached, the snapshots' bytes, the disk tier's files; the bytes
the server process read from and wrote to files during the run (`bench.disk_io`), and the time
it took to end on SIGTERM.

Only the standard library and bench.py (and through it `tokenizers`) are used.
"""

import argparse
import importlib.util
import json
import pathlib
import queue
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bench", HERE / "bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

GIB = float(1 << 30)


class Request(bench.Stream):
    """A streamed completion of exactly `max_tokens` tokens: the end of the turn does not stop it."""

    def body(self):
        body = super().body()
        body["ignore_eos"] = True
        return body


def record(s, **what):
    usage = s.usage or {}
    return {
        **what,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "ttft_s": s.ttft,
        "tpot_s": s.tpot,
        "start": s.start,
        "end": s.times[-1] if s.times else None,
        "error": s.error,
    }


class Counters:
    """`/v1/stats` every `every` seconds while the run lasts: the largest of each counter, and the
    bytes kept for later requests (cached blocks and every snapshot, as the batcher counts them)."""

    KEYS = (
        "blocks",
        "held_blocks",
        "cached_blocks",
        "snapshots",
        "snapshot_bytes",
        "pool_bytes",
        "budget_held_bytes",
        "mlx_active_bytes",
        "mlx_cache_bytes",
        "disk_files",
        "disk_bytes",
        "spilling_bytes",
    )

    def __init__(self, port, every=0.25):
        self.port = port
        self.every = every
        self.top = {}
        self.first = None
        self.last = None
        self.running = False

    def read(self):
        try:
            status, body = bench.get(self.port, "/v1/stats")
            return json.loads(body) if status == 200 else None
        except (OSError, ValueError):
            return None

    def sample(self):
        # A block's bytes, from a sample with nothing running: the pools' bytes then are their
        # blocks only (a running request's state slot is counted in them too).
        per_block = None
        while self.running:
            stats = self.read()
            if stats:
                self.last = stats
                if per_block is None and not stats.get("running") and stats.get("blocks"):
                    per_block = stats["pool_bytes"] / stats["blocks"]
                pairs = [(k, stats.get(k)) for k in self.KEYS]
                if per_block is not None:
                    pairs.append(("kept_bytes", stats["cached_blocks"] * per_block + (stats.get("snapshot_bytes") or 0)))
                for key, value in pairs:
                    if isinstance(value, (int, float)):
                        self.top[key] = max(self.top.get(key, 0), value)
            time.sleep(self.every)

    def __enter__(self):
        self.first = self.read()
        self.running = True
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.running = False
        self.thread.join()
        self.last = self.read() or self.last


def conversations(port, prompts, args):
    """Turns in rounds, taken by `args.clients` clients in that order."""
    seed = iter(range(8_000_000, 9_000_000))
    texts = [prompts.filler(args.history, next(seed)) for _ in range(args.conversations)]
    # the next turn of each conversation: a client that took a later one waits for it
    next_turn = [1] * args.conversations
    turns = threading.Condition()
    work = queue.Queue()
    for turn in range(1, args.turns + 1):
        for c in range(args.conversations):
            work.put((c, turn, prompts.filler(args.user, next(seed))))
    rows, lock = [], threading.Lock()

    def client():
        while True:
            try:
                c, turn, user = work.get_nowait()
            except queue.Empty:
                return
            with turns:
                turns.wait_for(lambda: next_turn[c] == turn)
            texts[c] += f"\n\nUser turn {turn}: " + user + "\nAssistant:"
            s = Request(port, texts[c], args.answer).run()
            texts[c] += s.text
            with lock:
                rows.append(record(s, conversation=c, turn=turn))
            with turns:
                next_turn[c] += 1
                turns.notify_all()

    threads = [threading.Thread(target=client) for _ in range(args.clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return rows, lambda r: r["turn"] > 1


def agent(port, prompts, args):
    """Sessions after one system text, `args.clients` at a time, started `args.stagger` s apart."""
    seed = iter(range(9_000_000, 10_000_000))
    system = prompts.filler(args.system, next(seed))
    sessions = queue.Queue()
    for n in range(args.sessions):
        sessions.put(n)
    rows, lock = [], threading.Lock()
    # every tool output and task made before the clients start, so that no client waits for another's
    material = {
        n: (prompts.filler(args.task, next(seed)), [prompts.filler(args.tool, next(seed)) for _ in range(args.steps)])
        for n in range(args.sessions)
    }

    def client(i):
        time.sleep(i * args.stagger)
        while True:
            try:
                n = sessions.get_nowait()
            except queue.Empty:
                return
            task, tools = material[n]
            text = system + f"\n\nTask {n}: " + task + "\nAssistant:"
            for step in range(1, args.steps + 2):
                if step > 1:
                    text += f"\nTool result {step - 1}:\n" + tools[step - 2] + "\nAssistant:"
                s = Request(port, text, args.answer).run()
                text += s.text
                with lock:
                    rows.append(record(s, session=n, step=step, client=i))

    threads = [threading.Thread(target=client, args=(i,)) for i in range(args.clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return rows, lambda r: r["step"] > 1


def part(rows):
    """What a set of requests found cached, their first tokens and their pace."""
    prompt = sum(r["prompt_tokens"] or 0 for r in rows)
    cached = sum(r["cached_tokens"] or 0 for r in rows)
    starts = [r["start"] for r in rows if r["start"]]
    ends = [r["end"] for r in rows if r["end"]]
    out = sum(r["completion_tokens"] or 0 for r in rows)
    wall = (max(ends) - min(starts)) if starts and ends else None
    return {
        "requests": len(rows),
        "errors": sum(1 for r in rows if r["error"]),
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "reused": cached / prompt if prompt else None,
        "resumed_requests": sum(1 for r in rows if r["cached_tokens"]),
        "ttft_s": bench.summary([r["ttft_s"] for r in rows]),
        "tpot_s": bench.summary([r["tpot_s"] for r in rows]),
        "output_tokens": out,
        "wall_s": wall,
        "output_tok_s": out / wall if wall else None,
    }


def run(args):
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prompts = bench.Prompts(args.model)
    server = bench.Server(args.command, str(out.with_suffix(".log")))
    result = {"workload": args.what, "command": args.command, "machine": bench.machine(),
              "options": {k: v for k, v in vars(args).items() if k not in ("what", "command", "out")}}
    try:
        result["startup"] = server.start(args.model)
        # a warm-up of its own text, which no request of the run shares
        Request(server.port, prompts.make(256, 1), 8).run()
        footprint = bench.Footprint(server.process.pid)
        io = bench.disk_io(server.process.pid)
        started = time.time()
        with footprint, Counters(server.port) as counters:
            rows, later = (conversations if args.what == "conversations" else agent)(server.port, prompts, args)
        result["seconds"] = time.time() - started
        # the server's reads and writes of files during the run (its disk tier's, with --disk-cache)
        result["disk_io"] = {"start": io, "end": bench.disk_io(server.process.pid)}
        lifetime = footprint.fields(4, 28)
        result["footprint"] = {
            "kernel_peak_bytes": footprint.kernel_peak,
            "sampled_peak_bytes": footprint.peak,
            "lifetime_peak_bytes": lifetime and lifetime[0],
        }
        result["counters"] = {"max": counters.top, "first": counters.first, "last": counters.last}
        result["all"] = part(rows)
        result["first"] = part([r for r in rows if not later(r)])
        result["later"] = part([r for r in rows if later(r)])
        # turn by turn (conversations) or step by step (agent)
        key = "turn" if args.what == "conversations" else "step"
        result[f"by_{key}"] = {n: part([r for r in rows if r[key] == n]) for n in sorted({r[key] for r in rows})}
        result["requests"] = rows
    finally:
        asked = time.time()
        server.stop()
        # from SIGTERM to the process's end
        result["stopping_s"] = time.time() - asked
    out.write_text(json.dumps(result, indent=1))
    later = result.get("later", {})
    print(
        f"{out.name}: later requests reused {later.get('reused') or 0:.1%}, TTFT median "
        f"{(later.get('ttft_s') or {}).get('median') or 0:.3f} s, kernel peak "
        f"{(result.get('footprint', {}).get('kernel_peak_bytes') or 0) / GIB:.2f} GiB, {result.get('seconds', 0):.0f} s"
    )


def table(args):
    print(
        "| Run | later: reused | resumed | TTFT median, ms | TTFT p95, ms | TPOT p95, ms | first: reused "
        "| output tok/s | peak, GiB | kept at most, GiB | pool, blocks | disk, GiB |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for path in args.files:
        r = json.loads(pathlib.Path(path).read_text())
        later, first, top = r["later"], r["first"], r["counters"]["max"]
        cells = [
            pathlib.Path(path).stem,
            f"{later['reused']:.1%}",
            f"{later['resumed_requests']} of {later['requests']}",
            f"{later['ttft_s']['median'] * 1e3:.0f}",
            f"{later['ttft_s']['p95'] * 1e3:.0f}",
            f"{later['tpot_s']['p95'] * 1e3:.1f}",
            f"{first['reused']:.1%}",
            f"{r['all']['output_tok_s']:.1f}",
            f"{(r['footprint']['kernel_peak_bytes'] or 0) / GIB:.2f}",
            f"{top.get('kept_bytes', 0) / GIB:.2f}",
            f"{top.get('blocks', 0)}",
            f"{top.get('disk_bytes', 0) / GIB:.2f}",
        ]
        print("| " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    for name in ("conversations", "agent"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--command", required=True)
        p.add_argument("--answer", type=int, default=64)
        if name == "conversations":
            p.add_argument("--conversations", type=int, default=16)
            p.add_argument("--clients", type=int, default=16)
            p.add_argument("--history", type=int, default=1024)
            p.add_argument("--turns", type=int, default=3)
            p.add_argument("--user", type=int, default=64)
        else:
            p.add_argument("--sessions", type=int, default=16)
            p.add_argument("--clients", type=int, default=8)
            p.add_argument("--system", type=int, default=4096)
            p.add_argument("--task", type=int, default=64)
            p.add_argument("--steps", type=int, default=4)
            p.add_argument("--tool", type=int, default=1024)
            p.add_argument("--stagger", type=float, default=2.0)
    t = sub.add_parser("table")
    t.add_argument("files", nargs="+")
    args = parser.parse_args()
    (table if args.what == "table" else run)(args)


if __name__ == "__main__":
    main()
