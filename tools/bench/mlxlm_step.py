"""One decoding step of mlx-lm's Qwen3.5 at a context of 576 positions: per step waited for, sent
ahead (as generate_step does), split into build / send / wait, and the primitives of the step.
Usage: python mlxlm_step.py <model dir> [--sequences N] [--steps N] [--census FILE]"""
import argparse, io, re, time, collections
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--sequences", type=int, default=1)
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--position", type=int, default=576)
ap.add_argument("--census", default=None)
a = ap.parse_args()

model, _ = load(a.model)
n, p = a.sequences, a.position
prompt = mx.array([[1000 + ((i * 7919 + s * 104729) % 100000) for i in range(p)] for s in range(n)])
cache = make_prompt_cache(model)
for start in range(0, p, 512):
    model(prompt[:, start:start + 512], cache=cache)
    mx.eval([c.state for c in cache])
token = mx.full((n, 1), 1000, dtype=mx.int32)

def step():
    logits = model(token, cache=cache)[:, -1, :]
    return mx.argmax(logits, axis=-1)

def waited(k):
    for _ in range(10):
        mx.eval(step())
    t = time.perf_counter()
    for _ in range(k):
        mx.eval(step())
    return (time.perf_counter() - t) * 1e3 / k

def ahead(k):
    y = step(); mx.async_eval(y)
    for _ in range(10):
        nxt = step(); mx.async_eval(nxt); y.tolist(); y = nxt
    t = time.perf_counter()
    for _ in range(k):
        nxt = step(); mx.async_eval(nxt); y.tolist(); y = nxt
    y.tolist()
    return (time.perf_counter() - t) * 1e3 / k

def split(k):
    for _ in range(10):
        mx.eval(step())
    s = [0.0, 0.0, 0.0]
    for _ in range(k):
        t0 = time.perf_counter(); y = step(); t1 = time.perf_counter()
        mx.async_eval(y); t2 = time.perf_counter(); mx.eval(y); t3 = time.perf_counter()
        s[0] += t1 - t0; s[1] += t2 - t1; s[2] += t3 - t2
    return [x * 1e3 / k for x in s]

if a.census:
    y = step()
    with open(a.census, "w") as f:
        mx.export_to_dot(f, y, *[s for c in cache for s in c.state])
    mx.eval(y)
    names = collections.Counter(re.findall(r'\[label ="([^"]+)", shape=rectangle\]', open(a.census).read()))
    for name, count in sorted(names.items()):
        print(f"| {name} | {count} |")
    print(f"| all | {sum(names.values())} |")
else:
    print(f"mlx-lm, {n} sequence(s), context {p}")
    print(f"| waited for | {waited(a.steps):.2f} ms |")
    print(f"| sent ahead | {ahead(a.steps):.2f} ms |")
    b, s_, w = split(a.steps)
    print(f"| one at a time: built / sent / waited | {b:.2f} / {s_:.2f} / {w:.2f} ms | {b + s_ + w:.2f} ms |")
