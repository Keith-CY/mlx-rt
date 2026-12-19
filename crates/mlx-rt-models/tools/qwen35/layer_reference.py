#!/usr/bin/env python3
"""Writes what the small-model tests in tests/qwen35/layers.rs compare against.

A Qwen3.5 model of four small layers (three gated delta, one attention) with random weights,
quantized to 4 bits like the real checkpoint, is run by mlx-lm's implementation. The weights and
the hidden states after every layer go to tests/qwen35/reference/, once with float32 parameters and once
with bfloat16, the type the real checkpoint is in.

    python -m venv ref && ref/bin/pip install mlx==0.33.0 mlx-lm==0.32.2
    ref/bin/python crates/mlx-rt-models/tools/qwen35/layer_reference.py

A third file, `tiny_tied_f32`, is the same model with `tie_word_embeddings`: no `lm_head` in the
file, and the logits read off the embedding table.

The runs: a prompt of eight tokens into an empty cache, three single tokens, then five tokens at
once on top of the cache.
"""
import json
import pathlib

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models import qwen3_5

OUT = pathlib.Path(__file__).resolve().parents[2] / "tests/qwen35/reference"

CONFIG = {
    "model_type": "qwen3_5",
    "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 256,
        "rms_norm_eps": 1e-6,
        "full_attention_interval": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        # 128, as in the real model: the size mlx-lm's packed Metal kernel is written for
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
    },
}

PROMPT = [3, 141, 59, 26, 53, 58, 97, 93]
STEPS = [23, 84, 62]
CHUNK = [64, 33, 83, 27, 95]


def config(tied):
    """The configuration, with the head tied to the embedding table or not."""
    made = json.loads(json.dumps(CONFIG))
    made["text_config"]["tie_word_embeddings"] = tied
    return made


def build(dtype, seed, tied=False):
    mx.random.seed(seed)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(config(tied)))
    # Norm weights start at one and the convolution small; move them all so every weight matters.
    moved = []
    for name, value in tree_flatten(model.parameters()):
        if value.ndim == 1:
            value = value + 0.2 * mx.random.normal(value.shape)
        elif "conv1d" in name:
            value = value + 0.5 * mx.random.normal(value.shape)
        elif name.endswith("embed_tokens.weight"):
            value = mx.random.normal(value.shape)
        moved.append((name, value))
    model.update(tree_unflatten(moved))
    nn.quantize(model, group_size=64, bits=4)
    cast = []
    for name, value in tree_flatten(model.parameters()):
        # A_log stays float32 in real checkpoints too
        if mx.issubdtype(value.dtype, mx.floating) and not name.endswith("A_log"):
            value = value.astype(dtype)
        cast.append((name, value))
    model.update(tree_unflatten(cast))
    # evaluation mode is what makes the gated delta layers use their Metal kernel
    model.eval()
    mx.eval(model.parameters())
    return model


def run(model, cache, tokens, name, out):
    """One call of the model, recording the stream after the embedding, every layer and the norm."""
    text = model.language_model
    inner = text.model
    h = inner.embed_tokens(mx.array(tokens)[None])
    out[f"ref.{name}.tokens"] = mx.array(tokens, dtype=mx.int32)
    out[f"ref.{name}.h.0"] = h
    for index, (layer, state) in enumerate(zip(inner.layers, cache)):
        # what Qwen3_5TextModel passes: no mask for the delta layers, "causal" for several tokens
        mask = None if layer.is_linear or len(tokens) == 1 else "causal"
        h = layer(h, mask=mask, cache=state)
        out[f"ref.{name}.h.{index + 1}"] = h
    h = inner.norm(h)
    out[f"ref.{name}.h.{len(inner.layers) + 1}"] = h
    tied = text.args.tie_word_embeddings
    out[f"ref.{name}.logits"] = inner.embed_tokens.as_linear(h) if tied else text.lm_head(h)
    mx.eval(out, [c.state for c in cache])


def check_against_the_model(model, out):
    """The loop above has to be what the model's own __call__ computes."""
    cache = model.make_cache()
    for name, tokens in [("prefill", PROMPT)] + [(f"step{i}", [t]) for i, t in enumerate(STEPS)] + [("chunk", CHUNK)]:
        logits = model(mx.array(tokens)[None], cache=cache)
        assert mx.array_equal(logits, out[f"ref.{name}.logits"]).item(), name


def main():
    for label, dtype, tied in (("f32", mx.float32, False), ("bf16", mx.bfloat16, False), ("tied_f32", mx.float32, True)):
        model = build(dtype, seed=7, tied=tied)
        out = dict(tree_flatten(model.parameters()))
        assert tied == (not any("lm_head" in name for name in out)), label
        cache = model.make_cache()
        run(model, cache, PROMPT, "prefill", out)
        for index, token in enumerate(STEPS):
            run(model, cache, [token], f"step{index}", out)
        run(model, cache, CHUNK, "chunk", out)
        check_against_the_model(model, out)
        metadata = {"config": json.dumps(config(tied)), "mlx_version": mx.__version__}
        mx.save_safetensors(str(OUT / f"tiny_{label}.safetensors"), out, metadata=metadata)
        print(label, "logits", out["ref.prefill.logits"].dtype, "largest", mx.abs(out["ref.prefill.logits"]).max().item())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
