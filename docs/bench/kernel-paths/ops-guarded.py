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
    # guarded copy of ops.py: an arm MLX refuses on this GPU is reported and left out
    for label in list(arms):
        try:
            for _ in range(warm):
                mx.eval(arms[label]())
        except Exception as e:  # noqa
            print(json.dumps({"group": name, "arm": label, "error": str(e)[:200]}), flush=True)
            del arms[label]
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


def sdpa_groups():
    # Qwen3.5-9B full-attention layers: 16 heads of 256, 4 key heads, causal
    for (ql, kl) in [(128, 4096), (256, 4096), (384, 4096), (512, 4096), (1024, 4096), (2048, 4096),
                     (128, 128), (256, 256), (384, 384), (512, 512), (1024, 1024), (2048, 2048)]:
        q, k, v = rnd((1, 16, ql, 256)), rnd((1, 4, kl, 256)), rnd((1, 4, kl, 256))
        s = 256 ** -0.5
        group(f"sdpa:qwen d256 h16/4 causal q{ql} k{kl}", {
            "default": lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask="causal"),
            "force_fused": lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask="causal", force_fused=True),
        })
    # Gemma 4 sliding-window layers: 16 heads of 256, 8 key heads; a bool mask or the causal flag
    for (ql, kl) in [(128, 128), (216, 344), (344, 344), (512, 512), (512, 1024)]:
        q, k, v = rnd((1, 16, ql, 256)), rnd((1, 8, kl, 256)), rnd((1, 8, kl, 256))
        s = 256 ** -0.5
        allowed = mx.arange(kl)[None, :] <= mx.arange(kl - ql, kl)[:, None]
        mx.eval(allowed)
        group(f"sdpa:gemma d256 h16/8 q{ql} k{kl}", {
            "bool mask": lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask=allowed),
            "causal flag": lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask="causal"),
            "bool mask, force_fused": lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask=allowed, force_fused=True),
            "causal flag, force_fused": lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask="causal", force_fused=True),
        })
    # Gemma 4 global layers: 16 heads of 512, 2 key heads, causal
    for (ql, kl) in [(128, 128), (216, 344), (344, 344), (1024, 1024)]:
        q, k, v = rnd((1, 16, ql, 512)), rnd((1, 2, kl, 512)), rnd((1, 2, kl, 512))
        s = 512 ** -0.5
        group(f"sdpa:gemma d512 h16/2 causal q{ql} k{kl}", {
            "default": lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask="causal"),
            "force_fused": lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask="causal", force_fused=True),
        })


def norm_groups():
    # the tower's query/key/value norms: [1, patches, 16, 72], 27 layers x 3
    x = rnd((1, 2394, 16, 72))
    w = rnd((72,))

    def precise():
        f = x.astype(mx.float32)
        var = mx.mean(mx.power(f, 2.0), axis=-1, keepdims=True)
        return (f * mx.rsqrt(var + 1e-6) * w.astype(mx.float32)).astype(x.dtype)

    def fast32():
        return mx.fast.rms_norm(x.astype(mx.float32), w.astype(mx.float32), 1e-6).astype(x.dtype)

    def fast16():
        return mx.fast.rms_norm(x, w, 1e-6)

    group("norm:tower q/k/v norm [1,2394,16,72] bf16", {
        "element-wise in float32": precise, "rms_norm kernel in float32": fast32, "rms_norm kernel in bfloat16": fast16})
    a, b, c = precise().astype(mx.float32), fast32().astype(mx.float32), fast16().astype(mx.float32)
    mx.eval(a, b, c)
    for label, o in (("rms_norm kernel in float32", b), ("rms_norm kernel in bfloat16", c)):
        d = mx.abs(a - o)
        print(json.dumps({"group": "norm:difference from element-wise", "arm": label,
                          "elements": a.size, "differing": int(mx.sum(d > 0).item()),
                          "max_abs": float(mx.max(d).item()),
                          "max_rel": float(mx.max(d / mx.maximum(mx.abs(a), 1e-3)).item())}), flush=True)


def delta_groups():
    from mlx_lm.models.gated_delta import gated_delta_kernel
    for t in (1, 16, 128, 256, 512, 1024, 2048):
        s = 128 ** -0.5
        q, k = rnd((1, t, 16, 128), scale=s), rnd((1, t, 16, 128), scale=s)
        v = rnd((1, t, 32, 128))
        g = mx.random.uniform(0.5, 1.0, (1, t, 32))
        beta = mx.random.uniform(0.0, 1.0, (1, t, 32))
        state = mx.random.normal((1, 32, 128, 128)) * 0.1
        mx.eval(g, beta, state)
        group(f"delta:recurrence t{t}", {
            "mlx-lm's kernel": lambda: gated_delta_kernel(q, k, v, g, beta, state),
            "fast.gated_delta_update": lambda: mx.fast.gated_delta_update(q, k, v, g, beta, state),
        }, n=30 if t <= 128 else 12)


def qmm_groups():
    for (kk, nn) in [(4096, 4096), (4096, 8192), (4096, 12288), (12288, 4096), (4096, 248320)]:
        w = mx.random.normal((nn, kk)) * 0.02
        wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
        mx.eval(wq, sc, bi)
        del w
        arms = {}
        for m in (1, 2, 3, 4, 5, 6, 8, 12, 16, 17, 24, 25, 32):
            x = rnd((m, kk))
            arms[f"rows {m}"] = (lambda x=x: mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4))
        x32 = rnd((4, kk), dtype=mx.float32)
        arms["rows 4, float32 input"] = lambda: mx.quantized_matmul(x32, wq, sc, bi, transpose=True, group_size=64, bits=4)
        group(f"qmm:4-bit {kk}->{nn}", arms, n=20)
        del wq, sc, bi
        mx.clear_cache()


def sort_groups():
    x = mx.random.normal((248320,))
    mx.eval(x)
    group("sort:logits of 248320, float32", {
        "sort": lambda: mx.sort(x), "argsort": lambda: mx.argsort(x),
        "argpartition": lambda: mx.argpartition(x, -20), "topk 20": lambda: mx.topk(x, 20),
        "argmax": lambda: mx.argmax(x),
    })


print(json.dumps({"mlx": mx.__version__, "device": mx.device_info()["device_name"],
                  "arch": mx.device_info()["architecture"]}), flush=True)
for name, fn in (("sdpa", sdpa_groups), ("norm", norm_groups), ("delta", delta_groups),
                 ("qmm", qmm_groups), ("sort", sort_groups)):
    if not ONLY or name in ONLY:
        fn()
        mx.clear_cache()
