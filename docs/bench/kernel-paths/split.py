"""A quantized matrix product of a number of rows just above a multiple of the kernel's tile,
whole and split into the full tiles and the few rows left (which go to MLX's kernel for a few
rows), joined again. 4-bit affine weights in groups of 64, rows, scales and biases in bfloat16.

Arms alternate round by round; one JSON line per arm: the median of each round's median.
"""
import json
import statistics
import time

import mlx.core as mx

ROUNDS = 5


def timed(fn, n):
    out = []
    for _ in range(n):
        t = time.perf_counter()
        mx.eval(fn())
        out.append((time.perf_counter() - t) * 1e3)
    return statistics.median(out)


def group(name, arms, n=12, warm=3):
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


print(json.dumps({"mlx": mx.__version__, "device": mx.device_info()["device_name"],
                  "arch": mx.device_info()["architecture"]}), flush=True)
for kk, nn in [(4096, 4096), (4096, 8192), (4096, 12288), (12288, 4096)]:
    w = mx.random.normal((nn, kk)) * 0.02
    wq, sc32, bi32 = mx.quantize(w, group_size=64, bits=4)
    sc, bi = sc32.astype(mx.bfloat16), bi32.astype(mx.bfloat16)
    mx.eval(wq, sc, bi)
    del w, sc32, bi32
    mul = lambda x: mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4)
    arms = {}
    for whole, full in ((100, 96), (132, 128), (68, 64), (36, 32), (140, 128)):
        x = (mx.random.normal((whole, kk))).astype(mx.bfloat16)
        mx.eval(x)
        arms[f"rows {whole}"] = (lambda x=x: mul(x))
        arms[f"rows {whole} as {full} and {whole - full}"] = (
            lambda x=x, full=full: mx.concatenate([mul(x[:full]), mul(x[full:])], axis=0))
        arms[f"rows {full}"] = (lambda x=x, full=full: mul(x[:full]))
    group(f"split:4-bit {kk}->{nn}", arms)
    del wq, sc, bi, arms
    mx.clear_cache()
