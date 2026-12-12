#!/usr/bin/env python3
"""Writes what tests/perplexity.rs compares against: mlx-lm's loss of every token of a short
text on the small model of mlx-rt-models (crates/mlx-rt-models/tests/qwen35/reference/), read in
pieces through its cache.

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-lm==0.32.2
    ref/bin/python examples/qwen35/tools/loss_reference.py

The model is the one crates/mlx-rt-models/tools/qwen35/layer_reference.py wrote (four layers
with random weights, quantized like the real checkpoint: three gated delta layers and one
attention layer of two key heads of 32 features), read back from tiny_f32.safetensors and
tiny_bf16.safetensors. The text is 200 token
ids drawn at random. It is read as tools/perplexity_mlx_lm.py reads a window: the tokens but the
last in pieces of 48 through one cache, the loss of each next token from the float32 logits with
`nn.losses.cross_entropy`.

The runs: the plain cache (`KVCache`) for both files, and for the float32 file the quantized cache
(`QuantizedKVCache`, groups of 32, the head's size) in 8 and in 4 bits, in place of the plain
cache from the first token. With the plain cache the losses are also computed in one pass without
a cache, as `mlx_lm.perplexity` computes them, and the largest difference is written beside them.
"""
import json
import pathlib
import random

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3_5
from mlx_lm.models.cache import KVCache, QuantizedKVCache

MODELS = pathlib.Path(__file__).resolve().parents[3] / "crates/mlx-rt-models/tests/qwen35/reference"
OUT = pathlib.Path(__file__).resolve().parent.parent / "tests/reference/tiny_losses.json"
PIECE = 48
LENGTH = 200


def load(name):
    arrays, metadata = mx.load(str(MODELS / f"{name}.safetensors"), return_metadata=True)
    config = json.loads(metadata["config"])
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(config))
    quantization = config["quantization"]
    nn.quantize(model, group_size=quantization["group_size"], bits=quantization["bits"])
    weights = [(k, v) for k, v in arrays.items() if not k.startswith("ref.")]
    model.load_weights(weights, strict=True)
    # evaluation mode is what makes the gated delta layers use their Metal kernel
    model.eval()
    mx.eval(model.parameters())
    assert len(tree_flatten(model.parameters())) == len(weights)
    return model


def make_cache(model, bits, group):
    cache = model.make_cache()
    if bits is None:
        return cache
    return [QuantizedKVCache(group_size=group, bits=bits) if isinstance(c, KVCache) else c for c in cache]


def losses(model, tokens, bits=None, group=32):
    cache = make_cache(model, bits, group)
    out = []
    for start in range(0, len(tokens) - 1, PIECE):
        end = min(start + PIECE, len(tokens) - 1)
        x = mx.array(tokens[start:end])[None]
        y = mx.array(tokens[start + 1 : end + 1])[None]
        logits = model(x, cache=cache).astype(mx.float32)
        loss = nn.losses.cross_entropy(logits, y, reduction="none")
        mx.eval(loss, [c.state for c in cache])
        out.extend(loss[0].tolist())
    return out


def one_pass(model, tokens):
    logits = model(mx.array(tokens[:-1])[None]).astype(mx.float32)
    loss = nn.losses.cross_entropy(logits, mx.array(tokens[1:])[None], reduction="none")
    return loss[0].tolist()


def main():
    rng = random.Random(20261211)
    tokens = [rng.randrange(256) for _ in range(LENGTH)]
    runs = []
    for name in ("tiny_f32", "tiny_bf16"):
        model = load(name)
        plain = losses(model, tokens)
        whole = one_pass(model, tokens)
        runs.append({
            "model": name,
            "setting": "plain",
            "losses": plain,
            "one_pass_largest_difference": max(abs(a - b) for a, b in zip(plain, whole)),
        })
        if name == "tiny_f32":
            for bits in (8, 4):
                runs.append({"model": name, "setting": f"kv{bits}-g32", "losses": losses(model, tokens, bits, 32)})
    for run in runs:
        mean = sum(run["losses"]) / len(run["losses"])
        print(run["model"], run["setting"], f"mean loss {mean:.6f}", run.get("one_pass_largest_difference", ""))
    reference = {
        "mlx": mx.__version__,
        "mlx_lm": __import__("mlx_lm").__version__,
        "piece": PIECE,
        "tokens": tokens,
        "runs": runs,
    }
    OUT.write_text(json.dumps(reference, indent=1) + "\n")


if __name__ == "__main__":
    main()
