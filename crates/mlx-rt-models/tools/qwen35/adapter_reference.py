#!/usr/bin/env python3
"""Writes what tests/qwen35/adapters.rs compares against: the small model of layer_reference.py with
adapters, run by mlx-lm.

Two adapters with random matrices are written to tests/qwen35/reference/adapters/ as mlx-lm's trainer
writes them (`adapters.safetensors`, `adapter_config.json`): `lora` (rank 4 on every linear layer
of all four layers) and `dora` (DoRA, rank 8 on the projections of the last two layers that
`keys` names). mlx-lm loads each onto the model (`mlx_lm.tuner.utils.load_adapters`) and decodes
greedily; the tokens and the scores they were picked from go to
tests/qwen35/reference/adapters_{f32,bf16}.safetensors, with those of the model without adapters.

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-lm==0.32.2
    ref/bin/python crates/mlx-rt-models/tools/qwen35/adapter_reference.py
"""
import json
import pathlib
import sys

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from layer_reference import OUT, build  # noqa: E402

ADAPTERS = {
    "lora": ("lora", 4, {"rank": 4, "scale": 2.0, "dropout": 0.0}),
    "dora": (
        "dora",
        2,
        {
            "rank": 8,
            "scale": 1.5,
            "dropout": 0.0,
            "keys": ["self_attn.q_proj", "self_attn.v_proj", "linear_attn.in_proj_qkv", "linear_attn.out_proj", "mlp.down_proj"],
        },
    ),
}
PROMPTS = {"short": [(i * 31 + 3) % 256 for i in range(8)], "long": [(i * 37 + 11) % 256 for i in range(40)]}
STEPS = 6


def write_adapters():
    """Random adapters for the model, in float32 as mlx-lm trains them."""
    mx.random.seed(11)
    for name, (kind, num_layers, parameters) in ADAPTERS.items():
        model = build(mx.float32, seed=7)
        model.freeze()
        linear_to_lora_layers(model, num_layers, parameters, use_dora=(kind == "dora"))
        drawn = {}
        for path, value in tree_flatten(model.trainable_parameters()):
            leaf = path.rsplit(".", 1)[-1]
            if leaf == "m":
                drawn[path] = value * (1 + 0.2 * mx.random.normal(value.shape))
            elif leaf == "lora_b":
                drawn[path] = 0.05 * mx.random.normal(value.shape)
            else:
                drawn[path] = value
        mx.eval(drawn)
        target = OUT / "adapters" / name
        target.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(target / "adapters.safetensors"), drawn)
        config = {"fine_tune_type": kind, "num_layers": num_layers, "lora_parameters": parameters}
        (target / "adapter_config.json").write_text(json.dumps(config, indent=4) + "\n")
        print(name, len(drawn), "arrays")


def decode(model, prompt):
    """Greedy tokens after `prompt` and the scores each was picked from."""
    cache = model.make_cache()
    logits = model(mx.array(prompt)[None], cache=cache)[0, -1]
    tokens, scores = [], []
    for _ in range(STEPS):
        token = mx.argmax(logits).item()
        tokens.append(token)
        scores.append(logits)
        logits = model(mx.array([[token]]), cache=cache)[0, -1]
    return mx.array(tokens, dtype=mx.int32), mx.stack(scores)


def main():
    write_adapters()
    for label, dtype in (("f32", mx.float32), ("bf16", mx.bfloat16)):
        stored, _ = mx.load(str(OUT / f"tiny_{label}.safetensors"), return_metadata=True)
        out = {}
        for adapter in ["none", *ADAPTERS]:
            model = build(dtype, seed=7)
            # the model of the tests: the one layer_reference.py wrote
            for name, value in tree_flatten(model.parameters()):
                assert mx.array_equal(value, stored[name]).item(), name
            if adapter != "none":
                model = load_adapters(model, str(OUT / "adapters" / adapter))
            for prompt, ids in PROMPTS.items():
                tokens, scores = decode(model, ids)
                out[f"{adapter}.{prompt}.prompt"] = mx.array(ids, dtype=mx.int32)
                out[f"{adapter}.{prompt}.tokens"] = tokens
                out[f"{adapter}.{prompt}.scores"] = scores
                print(label, adapter, prompt, tokens.tolist())
        mx.eval(out)
        mx.save_safetensors(str(OUT / f"adapters_{label}.safetensors"), out, metadata={"mlx_version": mx.__version__})


if __name__ == "__main__":
    main()
