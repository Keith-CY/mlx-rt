"""Quantized matrix products of a few rows (MLX's Python package): 4-bit affine weights in groups
of 64 and bfloat16 rows, with the scales and biases in bfloat16 (as the models store them) and in
float32 (as `mx.quantize` of a float32 matrix returns them: MLX then promotes the rows to float32).

Arms alternate round by round; a sample is the time of building and evaluating one call. One JSON
line per arm: the median of each round's median.
"""
import json
import statistics
import sys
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


def diff(name, a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    d = mx.abs(a - b)
    print(json.dumps({"group": name, "arm": "difference", "elements": a.size,
                      "differing": int(mx.sum(d > 0).item()), "max_abs": float(mx.max(d).item())}), flush=True)


shapes = [tuple(int(v) for v in a.split(":")) for a in sys.argv[1:]] or [
    (4096, 248320), (4096, 12288), (4096, 8192), (12288, 4096), (4096, 4096), (2816, 262144), (2816, 2112)]
print(json.dumps({"mlx": mx.__version__, "device": mx.device_info()["device_name"],
                  "arch": mx.device_info()["architecture"]}), flush=True)
for kk, nn in shapes:
    w = mx.random.normal((nn, kk)) * 0.02
    wq, sc32, bi32 = mx.quantize(w, group_size=64, bits=4)
    sc, bi = sc32.astype(mx.bfloat16), bi32.astype(mx.bfloat16)
    mx.eval(wq, sc, bi, sc32, bi32)
    del w
    mul = lambda x: mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4)
    mul32 = lambda x: mx.quantized_matmul(x, wq, sc32, bi32, transpose=True, group_size=64, bits=4)
    arms, xs, pads = {}, {}, {}
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 24, 25, 32):
        x = (mx.random.normal((m, kk))).astype(mx.bfloat16)
        mx.eval(x)
        xs[m] = x
        arms[f"rows {m}"] = (lambda x=x: mul(x))
        if m < 16:
            pad = mx.zeros((16 - m, kk), dtype=x.dtype)
            mx.eval(pad)
            pads[m] = pad
            arms[f"rows {m} padded to 16"] = (lambda x=x, pad=pad, m=m: mul(mx.concatenate([x, pad], axis=0))[:m])
        arms[f"rows {m}, float32 scales"] = (lambda x=x: mul32(x))
    group(f"qmm:4-bit {kk}->{nn}", arms)
    for m in (2, 4, 8, 12, 15):
        x = xs[m]
        diff(f"qmm:4-bit {kk}->{nn} rows {m} against padded to 16", mul(x), mul(mx.concatenate([x, pads[m]], axis=0))[:m])
        diff(f"qmm:4-bit {kk}->{nn} rows {m} against float32 scales", mul(x), mul32(x))
    del wq, sc, bi, sc32, bi32, arms, xs, pads
    mx.clear_cache()


# A short piece of a prompt: do the matrix kernels cost by the row or by a tile of rows?
piece = [] if sys.argv[1:] else [(4096, 4096), (4096, 8192), (4096, 12288), (12288, 4096)]
for kk, nn in piece:
    w = mx.random.normal((nn, kk)) * 0.02
    wq, sc32, bi32 = mx.quantize(w, group_size=64, bits=4)
    sc, bi = sc32.astype(mx.bfloat16), bi32.astype(mx.bfloat16)
    mx.eval(wq, sc, bi)
    del w, sc32, bi32
    arms = {}
    for m in (31, 32, 33, 48, 63, 64, 65, 82, 91, 96, 97, 100, 127, 128, 129, 132, 160, 161, 192, 256):
        x = (mx.random.normal((m, kk))).astype(mx.bfloat16)
        mx.eval(x)
        arms[f"rows {m}"] = (lambda x=x: mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4))
    group(f"piece:4-bit {kk}->{nn}", arms)
    del wq, sc, bi, arms
    mx.clear_cache()
