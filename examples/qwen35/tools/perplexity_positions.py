#!/usr/bin/env python3
"""The most likely next tokens at chosen positions of a perplexity run, per setting, with mlx-lm:
what the largest changes of a token's loss are made of.

    ref/bin/python examples/qwen35/tools/perplexity_positions.py <model directory> --tokens <file>
        --window 2048 --at 23070,40119 [--kv plain,8,4] [--group-size 64] [--piece 512] [--out <file.json>]

`--at` takes indices of scored tokens as the loss files of `--bin perplexity` and
tools/perplexity_mlx_lm.py count them (window after window, `window - 1` per window). The window of
each is read as tools/perplexity_mlx_lm.py reads it (the same pieces, `QuantizedKVCache` from the
first token for `8` and `4`) up to the piece that holds the position, and the position's five
most likely next tokens are printed with their probabilities, beside the token that came.
"""
import argparse
import json
import pathlib
import sys

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import numpy as np

# the settings and caches of the tool beside this one
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from perplexity_mlx_lm import make_cache, setting  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--window", type=int, required=True)
    parser.add_argument("--at", required=True)
    parser.add_argument("--kv", default="plain,8,4")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--piece", type=int, default=512)
    parser.add_argument("--out")
    args = parser.parse_args()

    ids = np.fromfile(args.tokens, dtype="<u4").astype(np.int64).tolist()
    settings = [setting(t.strip(), args.group_size) for t in args.kv.split(",")]
    model, tokenizer = mlx_lm.load(args.model)
    out = []
    for index in (int(i) for i in args.at.split(",")):
        w, pos = divmod(index, args.window - 1)
        window = ids[w * args.window : (w + 1) * args.window]
        target = window[pos + 1]
        entry = {
            "index": index,
            "window": w,
            "position": pos,
            "context": tokenizer.decode(window[max(0, pos - 24) : pos + 1]),
            "next": tokenizer.decode([target]),
            "settings": {},
        }
        for s in settings:
            cache = make_cache(model, s)
            start = 0
            while True:
                end = min(start + args.piece, len(window) - 1)
                logits = model(mx.array(window[start:end])[None], cache=cache)[0]
                mx.eval(logits, [c.state for c in cache])
                if pos < end:
                    break
                start = end
            row = logits[pos - start].astype(mx.float32)
            logp = nn.log_softmax(row)
            top = mx.argsort(-row)[:5].tolist()
            entry["settings"][s["name"]] = {
                "loss": -logp[target].item(),
                "top": [(tokenizer.decode([t]), round(row[t].item(), 3), round(mx.exp(logp[t]).item(), 6)) for t in top],
            }
        print(json.dumps(entry, ensure_ascii=False))
        out.append(entry)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
