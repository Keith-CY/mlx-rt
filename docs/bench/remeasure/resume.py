#!/usr/bin/env python3
"""Workload 4's conversation against one server, printing for every turn the prompt's tokens, how
many of them the server found cached (usage.prompt_tokens_details.cached_tokens) and the time to
first token.  resume.py <bench.py> <model dir> <out.json> <conversations> <server command...>"""
import importlib.util, json, sys, pathlib

spec = importlib.util.spec_from_file_location("bench", sys.argv[1])
bench = importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)
model, out, n, command = sys.argv[2], pathlib.Path(sys.argv[3]), int(sys.argv[4]), " ".join(sys.argv[5:])
prompts = bench.Prompts(model)
server = bench.Server(command, str(out) + ".log")
rows = []
try:
    server.start(model)
    seed = iter(range(4_000_000, 5_000_000))
    bench.together(server.port, [prompts.make(256, next(seed))], 4)
    for c in range(n):
        text = prompts.filler(2048, next(seed))
        for turn in range(4):
            text += f"\n\nUser turn {turn + 1}: " + prompts.filler(64, next(seed)) + "\nAssistant:"
            s = bench.Stream(server.port, text, 32).run()
            u = s.usage or {}
            rows.append({"conversation": c, "turn": turn + 1, "prompt_tokens": u.get("prompt_tokens"),
                         "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                         "completion_tokens": u.get("completion_tokens"), "ttft_ms": s.ttft and round(s.ttft * 1000, 1),
                         "error": s.error})
            text += s.text
        next(seed)
    stats = None
    try:
        stats = json.loads(bench.get(server.port, "/v1/stats")[1])
    except Exception as e:  # noqa
        stats = repr(e)
finally:
    server.stop()
out.write_text(json.dumps({"command": command, "turns": rows, "stats": stats}, indent=1))
for r in rows:
    print(r)
