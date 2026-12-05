"""Micro-measurements of MLX kernel paths (MLX's Python package, same version and kernels).

Every group alternates its arms round by round; a sample is the time of building and evaluating
one call. Prints one JSON line per arm: the median of each round's median, and the rounds.
"""
import json
import statistics
import sys
import time

import mlx.core as mx

ROUNDS = 5
ONLY = set(sys.argv[1:])


def timed(fn, n):
    out = []
    for _ in range(n):
        t = time.perf_counter()
        mx.eval(fn())
        out.append((time.perf_counter() - t) * 1e3)
    return statistics.median(out)


def group(name, arms, n=15, warm=3):
    """arms: {label: fn}"""
    if ONLY and name.split(":")[0] not in ONLY:
        return
    for fn in arms.values():
        for _ in range(warm):
            mx.eval(fn())
    rounds = {label: [] for label in arms}
    order = list(arms)
    for r in range(ROUNDS):
        for label in order if r % 2 == 0 else reversed(order):
            rounds[label].append(timed(arms[label], n))
    for label in order:
        m = rounds[label]
        print(json.dumps({"group": name, "arm": label, "ms": round(statistics.median(m), 4),
                          "min": round(min(m), 4), "max": round(max(m), 4)}), flush=True)


def rnd(shape, dtype=mx.bfloat16, scale=1.0):
    x = (mx.random.normal(shape) * scale).astype(dtype)
    mx.eval(x)
    return x



def diff(name, a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    d = mx.abs(a - b)
    print(json.dumps({"group": name, "arm": "difference", "elements": a.size,
                      "differing": int(mx.sum(d > 0).item()), "max_abs": float(mx.max(d).item())}), flush=True)


def sdpa_groups():
    s = 256 ** -0.5
    for (ql, kl) in [(9, 2436), (16, 2436), (32, 2436), (64, 2436), (100, 2436), (132, 2436),
                     (448, 4096), (511, 4096), (512, 4096), (256, 1024), (384, 2048)]:
        q, k, v = rnd((1, 16, ql, 256)), rnd((1, 4, kl, 256)), rnd((1, 4, kl, 256))
        f = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask="causal")
        g = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask="causal", force_fused=True)
        group(f"sdpa:qwen d256 h16/4 causal q{ql} k{kl}", {"default": f, "force_fused": g})
        diff(f"sdpa:qwen d256 h16/4 causal q{ql} k{kl}", f(), g())
    # the causal flag against a bool mask that says the same, Gemma's sliding layers
    for (ql, kl) in [(344, 344), (512, 512), (1024, 1024)]:
        q, k, v = rnd((1, 16, ql, 256)), rnd((1, 8, kl, 256)), rnd((1, 8, kl, 256))
        allowed = mx.arange(kl)[None, :] <= mx.arange(kl - ql, kl)[:, None]
        mx.eval(allowed)
        f = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask=allowed)
        g = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask="causal")
        diff(f"sdpa:gemma d256 h16/8 q{ql} k{kl} bool mask vs causal flag", f(), g())


def qmm_groups():
    for (kk, nn) in [(4096, 248320), (4096, 12288), (4096, 8192), (12288, 4096), (4096, 4096), (2816, 262144), (2816, 2112)]:
        w = mx.random.normal((nn, kk)) * 0.02
        wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
        mx.eval(wq, sc, bi)
        del w
        mul = lambda x: mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4)
        arms = {}
        xs = {}
        for m in (3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16):
            x = rnd((m, kk))
            xs[m] = x
            arms[f"rows {m}"] = (lambda x=x: mul(x))
            if 4 <= m < 16:
                pad = mx.zeros((16 - m, kk), dtype=x.dtype)
                mx.eval(pad)
                arms[f"rows {m} padded to 16"] = (lambda x=x, pad=pad, m=m: mul(mx.concatenate([x, pad], axis=0))[:m])
        group(f"qmm:4-bit {kk}->{nn}", arms, n=12)
        for m in (4, 8, 12, 15):
            x = xs[m]
            pad = mx.zeros((16 - m, kk), dtype=x.dtype)
            diff(f"qmm:4-bit {kk}->{nn} rows {m} against padded to 16", mul(x), mul(mx.concatenate([x, pad], axis=0))[:m])
        del wq, sc, bi, arms, xs
        mx.clear_cache()


print(json.dumps({"mlx": mx.__version__, "device": mx.device_info()["device_name"],
                  "arch": mx.device_info()["architecture"]}), flush=True)
for name, fn in (("sdpa", sdpa_groups), ("qmm", qmm_groups)):
    if not ONLY or name in ONLY:
        fn()
        mx.clear_cache()
