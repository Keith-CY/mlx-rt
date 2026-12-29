#!/usr/bin/env python3
"""shared_start.py --command '<server with {port}>' --model <id> --out <file.json>
1. cold: two ~20k-token completion prompts, one token out: TTFT.
2. shared: for two system prompts of ~8k tokens, three new conversations each (system + a ~2k-token
   user message of its own, chat API, thinking off, one token out): TTFT of each. The first is cold;
   the next two share only the system prompt with it.
Stops the server by its own process group at the end. The prompts are chat_mix.py's long texts
(numbered sentences of random words). Standard library only."""
import argparse, http.client, json, os, signal, subprocess, time
import chat_mix as cm

ap = argparse.ArgumentParser()
ap.add_argument("--command", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
port = cm.free_port()
log = open(a.out + ".log", "w")
proc = subprocess.Popen(a.command.replace("{port}", str(port)), shell=True, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

def chat(system, user):
    body = {"model": a.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": 1, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); ttft = None; usage = None
    if r.status != 200: return {"status": r.status, "error": r.read()[:300].decode(errors="replace")}
    while True:
        line = r.readline()
        if not line: break
        line = line.strip()
        if not line.startswith(b"data:"): continue
        d = line[5:].strip()
        if d == b"[DONE]": break
        ev = json.loads(d)
        if ev.get("usage"): usage = ev["usage"]
        for ch in ev.get("choices") or []:
            dl = ch.get("delta") or {}
            if (dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")) and ttft is None:
                ttft = time.perf_counter() - t0
    return {"status": 200, "ttft": ttft, "prompt_tokens": (usage or {}).get("prompt_tokens")}

res = {"command": a.command, "cold": [], "shared": []}
try:
    t0 = time.perf_counter()
    while True:
        if proc.poll() is not None: raise RuntimeError("server exited")
        try:
            if cm.get(port, "/v1/models", 2)[0] == 200: break
        except Exception: pass
        if time.perf_counter() - t0 > 600: raise RuntimeError("no /v1/models")
        time.sleep(0.25)
    cm.chat(port, a.model, "Say hello.", 16)
    cm.chat(port, a.model, cm.long_text(1, 2000), 1, completion=True)
    for seed in (901, 902):
        r = cm.chat(port, a.model, cm.long_text(seed, 12000), 1, completion=True)
        x = {"seed": seed, "prompt_tokens": r.get("prompt_tokens"), "ttft": r.get("ttft")}
        res["cold"].append(x); print(json.dumps(x), flush=True)
    for seed in (911, 912):
        system = cm.long_text(seed, 4800)
        for u in (1, 2, 3):
            x = chat(system, cm.long_text(seed * 10 + u, 1200)); x.update({"seed": seed, "user": u})
            res["shared"].append(x); print(json.dumps(x), flush=True)
finally:
    try:
        os.killpg(proc.pid, signal.SIGTERM); proc.wait(30)
    except Exception:
        try: os.killpg(proc.pid, signal.SIGKILL)
        except Exception: pass
    json.dump(res, open(a.out, "w"), indent=1)
