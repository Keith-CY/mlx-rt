#!/usr/bin/env python3
"""Perplexity with mlx-lm, the text read as `--bin perplexity` reads it, for comparison.

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-lm==0.32.2
    ref/bin/python examples/qwen35/tools/perplexity_mlx_lm.py <model directory> --tokens <file>
        [--window 2048] [--piece 512] [--limit N] [--kv plain,8,4] [--group-size 64]
        [--out <file.jsonl>] [--losses <prefix>] [--one-pass]

The same windows as `--bin perplexity`: the first `--limit` token ids of the file (little-endian
uint32, as tools/perplexity_text.py writes them) cut into windows of `--window`, each read from a
new cache (`model.make_cache()`), its tokens but the last through `model(x, cache=cache)` in
pieces of `--piece`, the loss of each next token `nn.losses.cross_entropy` of the float32
logits, as `mlx_lm.perplexity.eval_ppl` computes it.

The settings: `plain`, the model's own cache; `8` and `4`, the attention layers' `KVCache`
replaced by `QuantizedKVCache(group_size, bits)` before the first token (the gated delta layers
keep their `ArraysCache`). `QuantizedKVCache.update_and_fetch` packs the keys and values of a
piece before attention reads them, and returns the packed arrays with the piece's own positions
in them, which `quantized_scaled_dot_product_attention` reads: every query reads the keys and
values as packed, as in `--bin perplexity`. (mlx-lm's own generation starts from a plain cache and
packs it after the first step that reaches `--quantized-kv-start`, so the first step of a prompt
reads its keys and values plain; that is not what is measured here.) As in `--bin perplexity`
the settings take turns piece by piece over a window, and each one after the first gets the
divergence of its distribution of the next token from the first's and whether its most likely
token is the same.

`--one-pass`: also `mlx_lm.perplexity.eval_ppl`, unchanged, on the same windows (the model
without a cache, one pass over each window, a batch of one), its perplexity printed and written.
"""
import argparse
import json
import math
import pathlib
import time

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import numpy as np
from mlx_lm.models.cache import KVCache, QuantizedKVCache
from mlx_lm.perplexity import eval_ppl


def setting(text, group):
    if text in ("plain", "bf16"):
        return {"name": "plain", "bits": None, "group": None}
    bits = int(text)
    if bits not in (8, 4):
        raise SystemExit(f"{text!r}: plain, 8 or 4")
    return {"name": f"kv{bits}-g{group}", "bits": bits, "group": group}


def make_cache(model, s):
    cache = model.make_cache()
    if s["bits"] is None:
        return cache
    return [
        QuantizedKVCache(group_size=s["group"], bits=s["bits"]) if isinstance(c, KVCache) else c for c in cache
    ]


def score_window(model, tokens, piece, settings):
    caches = [make_cache(model, s) for s in settings]
    out = [{"losses": [], "divergence": [], "same_top": [], "seconds": 0.0} for _ in settings]
    inputs = tokens[:-1]
    for start in range(0, len(inputs), piece):
        end = min(start + piece, len(inputs))
        x = mx.array(inputs[start:end])[None]
        y = mx.array(tokens[start + 1 : end + 1])
        reference = None
        for cache, scored in zip(caches, out):
            started = time.perf_counter()
            logits = model(x, cache=cache)[0].astype(mx.float32)
            loss = nn.losses.cross_entropy(logits, y, reduction="none")
            logp = nn.log_softmax(logits, axis=-1)
            top = mx.argmax(logits, axis=-1)
            if reference is None:
                mx.eval(loss, logp, top, [c.state for c in cache])
                reference = (logp, top)
            else:
                divergence = mx.sum(mx.exp(reference[0]) * (reference[0] - logp), axis=-1)
                same = top == reference[1]
                mx.eval(loss, divergence, same, [c.state for c in cache])
                scored["divergence"].extend(divergence.tolist())
                scored["same_top"].extend(same.tolist())
            scored["losses"].extend(loss.tolist())
            scored["seconds"] += time.perf_counter() - started
    return out


def summary(s, total, first, args, windows):
    losses = np.array(total["losses"], dtype=np.float64)
    n = losses.size
    loss = losses.mean()
    ppl = math.exp(loss)
    out = {
        "summary": True,
        "setting": s["name"],
        "keys": "plain" if s["bits"] is None else {"bits": s["bits"], "group_size": s["group"]},
        "values": "plain" if s["bits"] is None else {"bits": s["bits"], "group_size": s["group"]},
        "window": args.window,
        "piece": args.piece,
        "windows": windows,
        "scored": n,
        "mean_loss": loss,
        "perplexity": ppl,
        "perplexity_se": ppl * losses.std(ddof=1) / math.sqrt(n),
        "seconds": total["seconds"],
        "tokens_per_second": n / total["seconds"],
    }
    if first is not None:
        delta = losses - np.array(first["losses"], dtype=np.float64)
        kl = np.array(total["divergence"], dtype=np.float64)
        ordered = np.sort(kl)
        at = lambda q: float(ordered[int(round((ordered.size - 1) * q))])
        first_ppl = math.exp(np.mean(np.array(first["losses"], dtype=np.float64)))
        out.update({
            "delta_mean_loss": delta.mean(),
            "delta_mean_loss_se": delta.std(ddof=1) / math.sqrt(n),
            "delta_perplexity": ppl - first_ppl,
            "delta_perplexity_percent": 100.0 * (ppl / first_ppl - 1.0),
            "mean_kl": kl.mean(),
            "median_kl": at(0.5),
            "p99_kl": at(0.99),
            "max_kl": at(1.0),
            "same_top": sum(total["same_top"]) / n,
        })
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--window", type=int, default=2048)
    parser.add_argument("--piece", type=int, default=512)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--kv", default="plain,8,4")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--out")
    parser.add_argument("--losses")
    parser.add_argument("--one-pass", action="store_true")
    args = parser.parse_args()

    tokens = np.fromfile(args.tokens, dtype="<u4").astype(np.int64).tolist()
    if args.limit:
        tokens = tokens[: args.limit]
    windows = len(tokens) // args.window
    settings = [setting(t.strip(), args.group_size) for t in args.kv.split(",")]
    model, _ = mlx_lm.load(args.model)
    out = open(args.out, "w") if args.out else None

    def emit(line):
        if out:
            out.write(json.dumps(line) + "\n")
            out.flush()

    emit({
        "program": "mlx-lm, tools/perplexity_mlx_lm.py",
        "mlx": mx.__version__,
        "mlx_lm": mlx_lm.__version__,
        "model": pathlib.Path(args.model).name,
        "tokens_file": pathlib.Path(args.tokens).name,
        "tokens": len(tokens),
        "window": args.window,
        "piece": args.piece,
        "windows": windows,
        "settings": [s["name"] for s in settings],
    })
    totals = [{"losses": [], "divergence": [], "same_top": [], "seconds": 0.0} for _ in settings]
    for w in range(windows):
        start = w * args.window
        scored = score_window(model, tokens[start : start + args.window], args.piece, settings)
        for s, r, total in zip(settings, scored, totals):
            emit({
                "window": w,
                "first_token": start,
                "scored": len(r["losses"]),
                "setting": s["name"],
                "loss_sum": math.fsum(r["losses"]),
                "kl_sum": math.fsum(r["divergence"]) if r["divergence"] else None,
                "same_top": sum(r["same_top"]) if r["same_top"] else None,
                "seconds": r["seconds"],
            })
            for key in ("losses", "divergence", "same_top"):
                total[key].extend(r[key])
            total["seconds"] += r["seconds"]
        first = totals[0]["losses"]
        print(f"window {w + 1}/{windows}: {len(first)} tokens, plain perplexity so far {math.exp(np.mean(first)):.4f}")
    for i, (s, total) in enumerate(zip(settings, totals)):
        line = summary(s, total, totals[0] if i > 0 else None, args, windows)
        print(json.dumps(line))
        emit(line)
        if args.losses:
            np.array(total["losses"], dtype="<f4").tofile(f"{args.losses}-{s['name']}.f32")
            if total["divergence"]:
                np.array(total["divergence"], dtype="<f4").tofile(f"{args.losses}-{s['name']}.kl.f32")
    if args.one_pass:
        data = mx.array(tokens[: windows * args.window]).reshape(windows, args.window)
        started = time.perf_counter()
        ppl, se = eval_ppl(model, data, batch_size=1)
        line = {
            "one_pass": "mlx_lm.perplexity.eval_ppl",
            "window": args.window,
            "windows": windows,
            "scored": windows * (args.window - 1),
            "perplexity": ppl,
            "perplexity_se": se,
            "seconds": time.perf_counter() - started,
        }
        print(json.dumps(line))
        emit(line)
    if out:
        out.close()


if __name__ == "__main__":
    main()
