#!/usr/bin/env python3
"""Writes what `qwen35 --check` compares against: mlx-lm's results for three short prompts.

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-lm==0.32.2
    MLX_RT_QWEN35_DIR=<model directory> ref/bin/python examples/qwen35/tools/reference.py

The model directory is a local copy of mlx-community/Qwen3.5-9B-4bit. For every prompt the file
holds the text the chat template gives with thinking switched off, its token ids, the token with
the highest score after the prompt, the 20 highest scores, and the first 32 tokens of the greedy
continuation (fewer when the model ends its turn before that).

The prompt goes through the model in one pass and the continuation one token at a time, the way
the Rust binary does it. mlx-lm's own generate loop splits off the last prompt token; the model is
the same, the order of the calls is not, which is why it is not used here.
"""
import json
import os
import pathlib
import sys

import mlx.core as mx
import mlx_lm

OUT = pathlib.Path(__file__).resolve().parent.parent / "reference/qwen35-9b-4bit.json"

PROMPTS = [
    ("chinese", "用三句话介绍一下长城。"),
    ("english", "Why is the sky blue? Answer in one sentence."),
    ("list", "List five animals that live in the ocean, each with one short fact."),
]
MAX_TOKENS = 32
TOP = 20
STOP = ("<|im_end|>", "<|endoftext|>")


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
        "model": "mlx-community/Qwen3.5-9B-4bit",
        "mlx": mx.__version__,
        "mlx_lm": mlx_lm.__version__,
        "thinking": False,
        "max_tokens": MAX_TOKENS,
        "top": TOP,
        "stop": list(STOP),
        "prompts": prompts,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(reference, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
