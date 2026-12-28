"""Turn 4 of workload 4's conversations, with the server's counters read around it.

    turn4probe.py <model> '<server command>' <out prefix> <conversations> [<seconds before turn 4>]

Writes <out prefix>.json (a row a conversation) and the server's log beside it."""
import json, statistics as st, sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools" / "bench"))
import bench

model, command, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
gap = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
prompts = bench.Prompts(model)
server = bench.Server(command, out + ".log")
server.start(model)
port = server.port
def stats():
    return json.loads(bench.get(port, "/v1/stats")[1])
seed = iter(range(4_000_000, 5_000_000))
bench.together(port, [prompts.make(256, next(seed))], 4)
rows = []
try:
    for i in range(n):
        text = prompts.filler(2048, next(seed))
        for turn in range(3):
            text += f"\n\nUser turn {turn + 1}: " + prompts.filler(64, next(seed)) + "\nAssistant:"
            s = bench.Stream(port, text, 32).run()
            text += s.text
        time.sleep(gap)
        a = stats()
        text += "\n\nUser turn 4: " + prompts.filler(64, next(seed)) + "\nAssistant:"
        s = bench.Stream(port, text, 1).run()
        time.sleep(0.3)
        b = stats()
        d = {k: b[k] - a[k] for k in ("steps", "prompt_steps", "prompt_tokens", "prompt_micros", "ahead", "idle_runs") if k in a}
        rows.append({"ttft_ms": s.ttft * 1e3, **d, "limit_before": a.get("mlx_cache_limit"), "limit_after": b.get("mlx_cache_limit"),
                     "decode_step_bytes": b.get("decode_step_bytes"), "prompt_step_bytes": b.get("prompt_step_bytes")})
finally:
    server.stop()
json.dump(rows, open(out + ".json", "w"), indent=1)
med = lambda k: st.median(r[k] for r in rows)
print(out, "ttft %.1f" % med("ttft_ms"), "prompt step %.1f ms" % (med("prompt_micros") / 1e3),
      "steps", med("steps"), "prompt_steps", med("prompt_steps"), "tokens", med("prompt_tokens"),
      "cache limit", rows[-1]["limit_before"], "->", rows[-1]["limit_after"], "dec/prompt bytes", rows[-1]["decode_step_bytes"], rows[-1]["prompt_step_bytes"])
