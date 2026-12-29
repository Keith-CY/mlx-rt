#!/usr/bin/env python3
"""Chat prompts of several kinds against one OpenAI-compatible server, greedy, thinking off.

    chat_mix.py --command '<server; {port} filled in>' --model <id> --out <file.json>
               [--stats]   (read GET /v1/stats speculation counters around each prompt)

Starts the server, waits for /v1/models, warms up, then:
  single: every prompt alone, 256 tokens at most: time to first token, decode tokens/s
          ((completion_tokens - 1) / (last token - first token)), the answer;
  four:   the prompts four at a time: all completion tokens over the wall time;
  long:   two ~16k-token prompts, one token out: prompt tokens over time to first token.
Stops the server it started (by its own pid) at the end.
Standard library only.
"""
import argparse, http.client, json, os, random, signal, socket, subprocess, sys, threading, time

CODE = '''class Parser:
    """Reads a small expression language into a tree."""

    def __init__(self, text):
        self.text = text
        self.pos = 0

    def peek(self):
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def advance(self):
        ch = self.peek()
        self.pos += 1
        return ch

    def skip_spaces(self):
        while self.peek().isspace():
            self.advance()

    def number(self):
        start = self.pos
        while self.peek().isdigit():
            self.advance()
        return int(self.text[start:self.pos])

    def factor(self):
        self.skip_spaces()
        if self.peek() == "(":
            self.advance()
            value = self.expr()
            self.skip_spaces()
            self.advance()
            return value
        return self.number()

    def term(self):
        value = self.factor()
        while True:
            self.skip_spaces()
            if self.peek() in "*/":
                op = self.advance()
                value = (op, value, self.factor())
            else:
                return value

    def expr(self):
        value = self.term()
        while True:
            self.skip_spaces()
            if self.peek() in "+-":
                op = self.advance()
                value = (op, value, self.term())
            else:
                return value


def parse(text):
    return Parser(text).expr()
'''

RECEIPT = """GREEN LEAF MARKET  #0412
2026-11-03 18:42
Oat milk 1L        2 x 3.49
Sourdough loaf     1 x 5.20
Free-range eggs 12 1 x 6.75
Bananas (kg)    1.32 x 2.10
Dark chocolate     3 x 2.95
SUBTOTAL          31.45
TAX 8%             2.52
TOTAL             33.97 USD
Paid: VISA ****1188"""

PROMPTS = {
    "code-iso": "Write a Python function that parses an ISO 8601 duration string such as 'P3DT4H5M' "
    "into a total number of seconds, with a docstring, and three unit tests using unittest. Output only code.",
    "code-lru": "Implement a thread-safe LRU cache class in Python with get and put in O(1), using "
    "collections.OrderedDict and threading.Lock, with type hints. Output only code.",
    "rename": "In the code below, rename the class `Parser` to `TokenParser` everywhere and output the "
    "complete code, unchanged otherwise, with nothing before or after it.\n\n" + CODE,
    "math-train": "A train leaves a station at 9:40 travelling at 72 km/h. A second train leaves the same "
    "station at 10:15 on a parallel track in the same direction at 96 km/h. At what time does the second "
    "train catch up, and how far from the station? Solve it step by step.",
    "math-shop": "Mia buys 3 notebooks at $4.25 each and 5 pens at $1.20 each. A 6% sales tax applies to "
    "the total, and she pays with a $50 bill. How much change does she get? Show your work step by step.",
    "json": "Turn this receipt into JSON with the keys store, datetime, items (a list of objects with name, "
    "quantity, unit_price, line_total), subtotal, tax, total, currency and card_last4. Output only the "
    "JSON.\n\n" + RECEIPT,
    "explain": "Explain how a household refrigerator moves heat from inside to outside, covering the "
    "compressor, the condenser, the expansion valve and the evaporator.",
    "explain-zh": "用三段话解释为什么白天的天空是蓝色的，而日落时天空会变红。",
}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(port, path, timeout=10):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    return r.status, r.read()


def stats(port):
    try:
        status, body = get(port, "/v1/stats")
        if status == 200:
            return json.loads(body)
    except Exception:
        pass
    return None


def chat(port, model, content, max_tokens, completion=False):
    """One streamed request; returns dict with ttft, times of content pieces, usage, text."""
    if completion:
        path = "/v1/completions"
        body = {"model": model, "prompt": content, "max_tokens": max_tokens, "temperature": 0,
                "stream": True, "stream_options": {"include_usage": True}}
    else:
        path = "/v1/chat/completions"
        body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False}}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    start = time.perf_counter()
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    out = {"start": start, "times": [], "text": "", "reasoning": "", "usage": None, "status": r.status}
    if r.status != 200:
        out["error"] = r.read().decode(errors="replace")[:500]
        return out
    buf = b""
    while True:
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        ev = json.loads(data)
        now = time.perf_counter()
        if ev.get("usage"):
            out["usage"] = ev["usage"]
        for ch in ev.get("choices") or []:
            piece = ch.get("text") if completion else (ch.get("delta") or {}).get("content")
            reason = None if completion else (ch.get("delta") or {}).get("reasoning_content") or (ch.get("delta") or {}).get("reasoning")
            if piece:
                out["text"] += piece
                out["times"].append(now)
            if reason:
                out["reasoning"] += reason
                out["times"].append(now)
    out["end"] = time.perf_counter()
    if out["times"]:
        out["ttft"] = out["times"][0] - start
    n = (out["usage"] or {}).get("completion_tokens")
    out["completion_tokens"] = n
    out["prompt_tokens"] = (out["usage"] or {}).get("prompt_tokens")
    if n and n > 1 and len(out["times"]) > 1 and out["times"][-1] > out["times"][0]:
        out["decode_tok_s"] = (n - 1) / (out["times"][-1] - out["times"][0])
    return out


def long_text(seed, words=12000):
    rnd = random.Random(seed)
    vocab = ("river stone lantern harbor quiet signal maple orbit copper meadow thunder velvet " +
             "archive compass ember glacier hollow island jasmine kettle ledger marble nectar " +
             "orchard pepper quartz raven saddle timber umbrella valley willow yarrow zephyr").split()
    out = [f"Document {seed}."]
    for i in range(words // 12):
        out.append(" ".join(rnd.choice(vocab) for _ in range(11)) + f" {rnd.randint(0, 99999)}.")
    return " ".join(out) + "\n\nIn one word, which word appears most often above?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--command", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    port = free_port()
    log = open(a.log or (a.out + ".log"), "w")
    proc = subprocess.Popen(a.command.replace("{port}", str(port)), shell=True, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    result = {"command": a.command, "model": a.model}
    try:
        launched = time.perf_counter()
        while True:
            if proc.poll() is not None:
                raise RuntimeError("server exited")
            try:
                if get(port, "/v1/models", 2)[0] == 200:
                    break
            except Exception:
                pass
            if time.perf_counter() - launched > 600:
                raise RuntimeError("no /v1/models in 600 s")
            time.sleep(0.25)
        w = chat(port, a.model, "Say hello.", 16)
        result["warmup"] = {"ttft": w.get("ttft"), "status": w["status"], "error": w.get("error")}
        chat(port, a.model, "Count from one to twenty in words.", 64)
        single = {}
        for i, (kind, text) in enumerate(PROMPTS.items()):
            before = stats(port) if a.stats else None
            r = chat(port, a.model, f"[{i}] " + text, 256)
            after = stats(port) if a.stats else None
            single[kind] = {k: r.get(k) for k in ("ttft", "decode_tok_s", "completion_tokens", "prompt_tokens", "text", "reasoning", "status", "error")}
            if before and after:
                single[kind]["stats_before"] = before.get("speculation")
                single[kind]["stats_after"] = after.get("speculation")
        result["single"] = single
        kinds = list(PROMPTS)
        four = []
        for g in range(0, len(kinds), 4):
            group = kinds[g:g + 4]
            res = [None] * len(group)

            def run(j, kind):
                res[j] = chat(a_port, a.model, f"[{100 + g + j}] " + PROMPTS[kind], 256)

            a_port = port
            threads = [threading.Thread(target=run, args=(j, k)) for j, k in enumerate(group)]
            t0 = time.perf_counter()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            last = max(r["times"][-1] for r in res if r["times"])
            total = sum(r.get("completion_tokens") or 0 for r in res)
            four.append({"kinds": group, "tokens": total, "wall_s": last - t0, "tok_s": total / (last - t0),
                         "per_request_decode": [r.get("decode_tok_s") for r in res],
                         "texts": [r["text"] for r in res]})
        result["four"] = four
        longs = []
        for seed in (901, 902):
            r = chat(port, a.model, long_text(seed), 1, completion=True)
            longs.append({"prompt_tokens": r.get("prompt_tokens"), "ttft": r.get("ttft"),
                          "prefill_tok_s": (r["prompt_tokens"] / r["ttft"]) if r.get("prompt_tokens") and r.get("ttft") else None,
                          "status": r["status"], "error": r.get("error")})
        result["long"] = longs
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(30)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        json.dump(result, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
