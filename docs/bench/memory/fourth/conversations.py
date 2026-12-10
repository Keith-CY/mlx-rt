#!/usr/bin/env python3
"""Several conversations open at once against one server, their turns taken in rounds: turn 1 of
every conversation, then turn 2 of every one, and so on, one request at a time. Each conversation
is workload 4's (a system text of 2048 tokens, four turns of 64 tokens of user text and 32 out):
of its own (`distinct`), or all of them after one system text (`shared`). For every turn: the
prompt's tokens, how many the server found cached (usage.prompt_tokens_details.cached_tokens)
and the time to first token; and the server's counters at the end.

    conversations.py <bench.py> <model dir> <out.json> <conversations> <distinct|shared> <server command...>
"""
import importlib.util
import json
import pathlib
import statistics
import sys

spec = importlib.util.spec_from_file_location("bench", sys.argv[1])
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
model, out, n, kind = sys.argv[2], pathlib.Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
command = " ".join(sys.argv[6:])
assert kind in ("distinct", "shared")
prompts = bench.Prompts(model)
server = bench.Server(command, str(out) + ".log")
rows = []
try:
    server.start(model)
    seed = iter(range(7_000_000, 8_000_000))
    bench.together(server.port, [prompts.make(256, next(seed))], 4)  # warm-up
    shared = prompts.filler(2048, next(seed))
    texts = [shared if kind == "shared" else prompts.filler(2048, next(seed)) for _ in range(n)]
    for turn in range(4):
        for c in range(n):
            texts[c] += f"\n\nUser turn {turn + 1}: " + prompts.filler(64, next(seed)) + "\nAssistant:"
            s = bench.Stream(server.port, texts[c], 32).run()
            u = s.usage or {}
            rows.append({
                "conversation": c, "turn": turn + 1, "prompt_tokens": u.get("prompt_tokens"),
                "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "completion_tokens": u.get("completion_tokens"), "ttft_ms": s.ttft and round(s.ttft * 1000, 1),
                "error": s.error,
            })
            texts[c] += s.text
    try:
        stats = json.loads(bench.get(server.port, "/v1/stats")[1])
    except Exception as error:  # noqa: BLE001 (recorded)
        stats = repr(error)
finally:
    server.stop()
summary = {}
for turn in range(1, 5):
    of_turn = [r for r in rows if r["turn"] == turn]
    summary[f"turn {turn}"] = {
        "ttft_ms_median": statistics.median(r["ttft_ms"] for r in of_turn if r["ttft_ms"]),
        "resumed": sum(1 for r in of_turn if r["cached_tokens"]),
        "cached_tokens": sum(r["cached_tokens"] or 0 for r in of_turn),
        "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in of_turn),
    }
out.write_text(json.dumps({"command": command, "conversations": n, "kind": kind, "summary": summary,
                           "turns": rows, "stats": stats}, indent=1))
print(json.dumps(summary, indent=1))
