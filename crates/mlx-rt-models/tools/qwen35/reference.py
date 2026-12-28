#!/usr/bin/env python3
"""Writes what `qwen35 --check` compares against: mlx-lm's results for three short prompts.

    python -m venv ref && ref/bin/pip install mlx==0.33.0 mlx-lm==0.32.2
    MLX_RT_QWEN35_DIR=<model directory> ref/bin/python crates/mlx-rt-models/tools/qwen35/reference.py

The model directory is a local copy of mlx-community/Qwen3.5-9B-4bit. For every prompt the file
holds the text the chat template gives with thinking switched off, its token ids, the token with
the highest score after the prompt, the 20 highest scores, and the first 32 tokens of the greedy
continuation (fewer when the model ends its turn before that).

The prompt goes through the model in one pass and the continuation one token at a time, the way
the Rust binary does it. mlx-lm's own generate loop splits off the last prompt token; the model is
the same, the order of the calls is not, which is why it is not used here.

For another checkpoint of the same architecture, name it and where the file goes:

    MLX_RT_QWEN35_DIR=<local copy of prism-ml/Ternary-Bonsai-2-4B-mlx-2bit> \
    MLX_RT_QWEN35_MODEL=prism-ml/Ternary-Bonsai-2-4B-mlx-2bit \
    MLX_RT_QWEN35_OUT=crates/mlx-rt-models/reference/ternary-bonsai-2-4b.json \
    ref/bin/python crates/mlx-rt-models/tools/qwen35/reference.py

With `--trace <file>.safetensors` it writes, for the first prompt only, the residual stream after
the embedding, after every layer and after the last norm, for `qwen35 --trace <file>` to compare
layer by layer. That file is some megabytes and is not kept in the repository.
"""
import json
import os
import pathlib
import sys

import mlx.core as mx
import mlx_lm

OUT = pathlib.Path(__file__).resolve().parents[2] / "reference/qwen35-9b-4bit.json"
MODEL = "mlx-community/Qwen3.5-9B-4bit"

PROMPTS = [
    ("chinese", "用三句话介绍一下长城。"),
    ("english", "Why is the sky blue? Answer in one sentence."),
    ("list", "List five animals that live in the ocean, each with one short fact."),
]
MAX_TOKENS = 32
TOP = 20
STOP = ("<|im_end|>", "<|endoftext|>")


def trace(model, ids, path):
    """Records the stream of one prompt as it goes through the layers, from an empty cache."""
    text = model.language_model
    inner = text.model
    cache = model.make_cache()
    out = {"tokens": mx.array(ids, dtype=mx.int32)}
    h = inner.embed_tokens(mx.array(ids)[None])
    out["h.0"] = h
    for index, (layer, state) in enumerate(zip(inner.layers, cache)):
        # what the model passes: no mask for the gated delta layers, "causal" for the attention
        mask = None if layer.is_linear or len(ids) == 1 else "causal"
        h = layer(h, mask=mask, cache=state)
        out[f"h.{index + 1}"] = h
    h = inner.norm(h)
    out[f"h.{len(inner.layers) + 1}"] = h
    # the loop above has to be what the model's own call computes
    whole = model(mx.array(ids)[None], cache=model.make_cache())
    assert mx.array_equal(text.lm_head(h), whole).item()
    mx.save_safetensors(path, out)
    print("wrote", len(out) - 1, "stages of", len(ids), "tokens")


def main():
    model_dir = os.environ.get("MLX_RT_QWEN35_DIR")
    if not model_dir:
        sys.exit("set MLX_RT_QWEN35_DIR to a local copy of mlx-community/Qwen3.5-9B-4bit")
    model, tokenizer = mlx_lm.load(model_dir)
    stop = [tokenizer.convert_tokens_to_ids(token) for token in STOP]

    prompts = []
    for name, user in PROMPTS:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(sys.argv) == 3 and sys.argv[1] == "--trace":
            trace(model, ids, sys.argv[2])
            return

        cache = model.make_cache()
        logits = model(mx.array(ids)[None], cache=cache)[0, -1]
        mx.eval(logits, [c.state for c in cache])
        scores = logits.astype(mx.float32).tolist()
        # highest first; among equal scores the lower id, as argmax picks
        top = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:TOP]
        token = mx.argmax(logits).item()

        continuation = [token]
        while len(continuation) < MAX_TOKENS and token not in stop:
            logits = model(mx.array([[token]]), cache=cache)[0, -1]
            token = mx.argmax(logits).item()
            mx.eval([c.state for c in cache])
            continuation.append(token)

        prompts.append({
            "name": name,
            "user": user,
            "text": text,
            "prompt_ids": ids,
            "argmax": continuation[0],
            "top_ids": top,
            "top_logits": [scores[i] for i in top],
            "logits_dtype": str(logits.dtype).split(".")[-1],
            "continuation": continuation,
            "continuation_text": tokenizer.decode(continuation),
        })
        print(name, len(ids), "prompt tokens ->", repr(prompts[-1]["continuation_text"]))

    reference = {
        "model": os.environ.get("MLX_RT_QWEN35_MODEL", MODEL),
        "mlx": mx.__version__,
        "mlx_lm": mlx_lm.__version__,
        "thinking": False,
        "max_tokens": MAX_TOKENS,
        "top": TOP,
        "stop": list(STOP),
        "prompts": prompts,
    }
    out = pathlib.Path(os.environ.get("MLX_RT_QWEN35_OUT", OUT))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reference, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
