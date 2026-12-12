#!/usr/bin/env python3
"""Writes what the small-model tests in tests/gemma4/text.rs compare against.

A Gemma 4 model of four small layers (three with a sliding window of 8 positions, one that sees
every position with wider heads and its keys as values), with a mixture of 8 experts of which 2
are picked per token beside every layer's MLP, random weights, quantized to 4 bits like the real
checkpoint (the routers to 8), is run by mlx-lm's implementation. The weights, the configuration
and the scores of a few calls go to tests/gemma4/reference/, once with float32 parameters and once with
bfloat16, the type the real checkpoint is in.

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-lm==0.32.2
    ref/bin/python crates/mlx-rt-models/tools/gemma4/tiny_reference.py

The calls: a prompt of 12 tokens (longer than the window) in one pass, then the greedy
continuation one token at a time, 4 tokens.

In bfloat16 every token goes to all 8 experts (`top_k_experts` 8): a near tie between a token's
second and third expert goes either way on different hardware, and moves the scores by whole
units. The float32 files and the real checkpoint test the choice of 2.

The models run on the CPU, which gives the same files every time. A GPU's scores are its own: on
an Apple M6 32 GB mlx-lm's float32 scores for this model are 0.007 from the CPU's with MLX's
default kernels (1e-5 with `MLX_ENABLE_TF32=0`), and its bfloat16 scores 0.64 with either.

Every prompt token must be in the vocabulary (`in_vocabulary`): the prompt once held a token of
the real tokenizer, 2364, which this model of 256 tokens has no row for.
"""
import copy
import json
import pathlib

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models import gemma4

OUT = pathlib.Path(__file__).resolve().parents[2] / "tests/gemma4/reference"

LAYERS = 4
TEXT = {
    "model_type": "gemma4_text",
    "hidden_size": 128,
    "num_hidden_layers": LAYERS,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "head_dim": 32,
    "global_head_dim": 64,
    "num_key_value_heads": 2,
    "num_global_key_value_heads": 1,
    "attention_k_eq_v": True,
    "vocab_size": 256,
    "vocab_size_per_layer_input": 256,
    "rms_norm_eps": 1e-6,
    "sliding_window": 8,
    "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
    "rope_parameters": {
        "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    },
    "final_logit_softcapping": 30.0,
    "enable_moe_block": True,
    "num_experts": 8,
    "top_k_experts": 2,
    "moe_intermediate_size": 64,
    "num_kv_shared_layers": 0,
    "hidden_size_per_layer_input": 0,
    "tie_word_embeddings": True,
    "use_double_wide_mlp": False,
    "use_bidirectional_attention": "vision",
}
QUANTIZATION = {"group_size": 64, "bits": 4, "mode": "affine"}
for i in range(LAYERS):
    QUANTIZATION[f"language_model.model.layers.{i}.router.proj"] = {"group_size": 64, "bits": 8}
CONFIG = {"model_type": "gemma4", "quantization": QUANTIZATION, "text_config": TEXT, "vocab_size": 256}
# the text model of the bfloat16 files: every expert for every token
EVERY_EXPERT = {**TEXT, "top_k_experts": TEXT["num_experts"]}

PROMPT = [2, 105, 236, 107, 141, 59, 26, 53, 58, 97, 93, 23]
STEPS = 4


def build(dtype, seed, config):
    mx.random.seed(seed)
    model = gemma4.Model(gemma4.ModelArgs.from_dict(copy.deepcopy(config)))
    # norm weights and scalars start at one; move every weight so that each one matters
    moved = []
    for name, value in tree_flatten(model.parameters()):
        if value.ndim <= 1:
            value = value + 0.2 * mx.random.normal(value.shape)
        elif name.endswith("embed_tokens.weight"):
            # small enough that the scores stay clear of the cap at 30, where they would bunch
            value = 0.25 * mx.random.normal(value.shape)
        moved.append((name, value))
    model.update(tree_unflatten(moved))

    def predicate(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        if path.endswith("router.proj"):
            return {"group_size": 64, "bits": 8}
        return True

    nn.quantize(model, group_size=64, bits=4, class_predicate=predicate)
    cast = []
    for name, value in tree_flatten(model.parameters()):
        if mx.issubdtype(value.dtype, mx.floating):
            value = value.astype(dtype)
        cast.append((name, value))
    model.update(tree_unflatten(cast))
    model.eval()
    mx.eval(model.parameters())
    return model


def in_vocabulary(tokens, config):
    """Stops on a token the embedding table has no row for.

    MLX does not check the index of a lookup. A token past the table reads what lies in memory
    after it: other data of the process, zeros, or no memory at all, and then the run stops with
    a bus error. Scores recorded that way are of a different model on every device and in every
    run, and no implementation can be held to them.
    """
    size = config["text_config"]["vocab_size"]
    outside = [token for token in tokens if not 0 <= token < size]
    if outside:
        raise SystemExit(f"prompt tokens {outside} are outside the vocabulary of {size}: no reference written")


def main():
    in_vocabulary(PROMPT, CONFIG)
    for label, dtype in (("f32", mx.float32), ("bf16", mx.bfloat16)):
        config = CONFIG if dtype == mx.float32 else {**CONFIG, "text_config": EVERY_EXPERT}
        model = build(dtype, 11, config)
        out = dict(tree_flatten(model.parameters()))
        cache = model.make_cache()
        logits = model(mx.array(PROMPT)[None], cache=cache)[0, -1]
        tokens = []
        for step in range(STEPS):
            out[f"ref.logits.{step}"] = logits
            token = mx.argmax(logits).item()
            tokens.append(token)
            logits = model(mx.array([[token]]), cache=cache)[0, -1]
        out["ref.prompt"] = mx.array(PROMPT, dtype=mx.int32)
        out["ref.tokens"] = mx.array(tokens, dtype=mx.int32)
        mx.eval(out)
        metadata = {"config": json.dumps(config), "mlx_version": mx.__version__}
        mx.save_safetensors(str(OUT / f"text_{label}.safetensors"), out, metadata=metadata)
        print(label, tokens, "largest score", mx.abs(out["ref.logits.0"]).max().item())


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    OUT.mkdir(parents=True, exist_ok=True)
    main()
