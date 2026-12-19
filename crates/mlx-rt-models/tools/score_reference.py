#!/usr/bin/env python3
"""Writes what tests/score.rs compares against: mlx-lm's log probabilities of the tokens of
texts that follow a prompt.

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-lm==0.32.2
    ref/bin/python crates/mlx-rt-models/tools/score_reference.py
    ref/bin/python crates/mlx-rt-models/tools/score_reference.py <model directory> <out.json>

Without arguments, for the small models of the repository (tests/qwen35/reference/ and
tests/gemma4/reference/, float32 and bfloat16), on the CPU, which gives the same file every
time: two prompts of random token ids and, after each, continuations of 1 to 40 tokens, into
tests/reference/scores.json.

With a model directory, for a real checkpoint as mlx-lm loads it, on the GPU: prompts and
continuations of text, tokenized with the checkpoint's tokenizer, into the file named.

A token's log probability is computed as `mlx_lm.perplexity` computes a loss: the model reads the
prompt and the continuation's tokens before the last in one pass without a cache, and the value
is the token's score less the logarithm of the summed exponentials of the scores at the position
before it, in float32. Beside the values the file has, per model, how far they move when mlx-lm
reads the same tokens in other pieces (the prompt through a cache, then each continuation from a
copy of that cache): what an implementation that cuts the work otherwise is apart from them at
the least.
"""
import copy
import json
import pathlib
import random
import sys

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

HERE = pathlib.Path(__file__).resolve().parents[1] / "tests"
OUT = HERE / "reference/scores.json"

SMALL = [
    ("qwen35", "qwen35/reference/tiny_f32.safetensors"),
    ("qwen35", "qwen35/reference/tiny_bf16.safetensors"),
    ("gemma4", "gemma4/reference/text_f32.safetensors"),
    ("gemma4", "gemma4/reference/text_bf16.safetensors"),
]
PROMPTS = [21, 70]
CONTINUATIONS = [1, 5, 1, 12, 3, 40]

TEXTS = [
    {
        "prompt": "The capital of France is",
        "continuations": [" Paris", " Lyon", " a city on the Seine", " not Berlin, which is the capital of Germany"],
    },
    {
        "prompt": (
            "A recipe for bread has four ingredients: flour, water, salt and yeast. The flour and the "
            "water are mixed first and left to rest. The salt and the yeast are added after that, and the "
            "dough is folded every half hour for two hours. It is shaped, left to rise once more, and "
            "baked in a hot oven until the crust is dark. "
        )
        * 3
        + "Question: which ingredient is added together with the salt? Answer:",
        "continuations": [" yeast", " flour", " water", " The yeast is added together with the salt.", " salt"],
    },
]


def small(kind, path):
    arrays, metadata = mx.load(str(HERE / path), return_metadata=True)
    config = json.loads(metadata["config"])
    weights = [(k, v) for k, v in arrays.items() if not k.startswith("ref.")]
    if kind == "qwen35":
        from mlx_lm.models import qwen3_5

        model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(config))
        quantization = config["quantization"]
        nn.quantize(model, group_size=quantization["group_size"], bits=quantization["bits"])
    else:
        from mlx_lm.models import gemma4

        model = gemma4.Model(gemma4.ModelArgs.from_dict(copy.deepcopy(config)))

        def predicate(path, module):
            if not hasattr(module, "to_quantized"):
                return False
            if path.endswith("router.proj"):
                return {"group_size": 64, "bits": 8}
            return True

        nn.quantize(model, group_size=64, bits=4, class_predicate=predicate)
    model.load_weights(weights, strict=True)
    # evaluation mode is what makes Qwen3.5's gated delta layers use their Metal kernel
    model.eval()
    mx.eval(model.parameters())
    assert len(tree_flatten(model.parameters())) == len(weights)
    vocabulary = config.get("text_config", config).get("vocab_size", config.get("vocab_size"))
    return model, vocabulary


def values(logits, tokens):
    """The log probability of `tokens[i]` under row `i` of `logits`."""
    logits = logits.astype(mx.float32)
    picked = mx.take_along_axis(logits, mx.array(tokens)[:, None], axis=-1)[:, 0]
    return (picked - mx.logsumexp(logits, axis=-1)).tolist()


def one_pass(model, prompt, continuation):
    tokens = prompt + continuation[:-1]
    logits = model(mx.array(tokens)[None])[0, len(prompt) - 1 :]
    return values(logits, continuation)


def in_pieces(model, prompt, continuation):
    """The prompt through a cache, then the continuation from a copy of it."""
    cache = model.make_cache()
    first = model(mx.array(prompt)[None], cache=cache)[0, -1:]
    mx.eval(first, [c.state for c in cache])
    out = values(first, continuation[:1])
    if len(continuation) > 1:
        rest = model(mx.array(continuation[:-1])[None], cache=copy.deepcopy(cache))[0]
        out += values(rest, continuation[1:])
    return out


def score(model, cases):
    out, spread = [], 0.0
    for prompt, continuations in cases:
        scored = [one_pass(model, prompt, c) for c in continuations]
        for c, whole in zip(continuations, scored):
            pieces = in_pieces(model, prompt, c)
            spread = max(spread, max(abs(a - b) for a, b in zip(whole, pieces)))
        out.append({"prompt": prompt, "continuations": continuations, "values": scored})
    return out, spread


def versions():
    return {"mlx": mx.__version__, "mlx_lm": __import__("mlx_lm").__version__}


def main_small():
    mx.set_default_device(mx.cpu)
    models = []
    for kind, path in SMALL:
        model, vocabulary = small(kind, path)
        rng = random.Random(20261219)
        cases = [
            ([rng.randrange(vocabulary) for _ in range(p)], [[rng.randrange(vocabulary) for _ in range(n)] for n in CONTINUATIONS])
            for p in PROMPTS
        ]
        cases, spread = score(model, cases)
        print(path, "in other pieces within", spread)
        models.append({"model": path, "cases": cases, "in_other_pieces": spread})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({**versions(), "models": models}, indent=1) + "\n")


def main_real(directory, out):
    import mlx_lm

    model, tokenizer = mlx_lm.load(directory)
    model.eval()
    cases = [
        (tokenizer.encode(text["prompt"]), [tokenizer.encode(c, add_special_tokens=False) for c in text["continuations"]])
        for text in TEXTS
    ]
    cases, spread = score(model, cases)
    print(directory, "in other pieces within", spread)
    for case in cases:
        print(len(case["prompt"]), "prompt tokens;", [round(sum(v), 3) for v in case["values"]])
    model = {"model": pathlib.Path(directory).name, "cases": cases, "in_other_pieces": spread}
    pathlib.Path(out).write_text(json.dumps({**versions(), "models": [model]}, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        main_real(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 1:
        main_small()
    else:
        raise SystemExit(__doc__)
