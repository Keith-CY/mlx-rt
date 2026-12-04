#!/usr/bin/env python3
"""Writes what `gemma4 --check` compares against: mlx-lm's results for three short prompts.

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-lm==0.32.2
    ref/bin/python examples/gemma4/tools/reference.py <model directory>

The model directory is a local copy of mlx-community/gemma-4-26b-a4b-it-4bit. For every prompt
the file holds the text the chat template gives (with thinking on, as mlx-lm renders it for a
template that has the switch), its token ids, the token with the highest score after the prompt,
the 20 highest scores, the first 32 tokens of the greedy continuation (fewer when the model ends
its turn before that), and for each of those tokens the 5 highest scores it was picked from, to
tell a tie from a difference. It also records the reference's own spread: how far the 20 highest
scores move when mlx-lm reads the same prompt in other shapes (a token at a time, 4 at a time, in a
batch of two), the most it lets the check allow. In bfloat16 a mixture of experts moves by more
than a rounding step: a token whose rounding changes which experts it goes to scores differently.

The prompt goes through the model in one pass and the continuation one token at a time, as the
batcher reads a short prompt.
"""
import json
import pathlib
import sys

import mlx.core as mx
import mlx_lm

OUT = pathlib.Path(__file__).resolve().parent.parent / "reference/gemma4-26b-a4b-it-4bit.json"

PROMPTS = [
    ("chinese", "用三句话介绍一下长城。"),
    ("english", "Why is the sky blue? Answer in one sentence."),
    ("list", "List five animals that live in the ocean, each with one short fact."),
]
MAX_TOKENS = 32
TOP = 20
STEP_TOP = 5


def highest(logits, count):
    order = mx.argsort(-logits.astype(mx.float32))[:count].tolist()
    return {"ids": order, "logits": [logits[i].item() for i in order]}


def last_scores(model, ids, chunk, batch=1):
    """The scores after the prompt, read `chunk` tokens at a time in a batch of `batch` copies."""
    cache = model.make_cache()
    x = mx.concatenate([mx.array(ids)[None]] * batch)
    for start in range(0, len(ids), chunk):
        logits = model(x[:, start : start + chunk], cache=cache)
        mx.eval(logits)
    return logits[0, -1]


SHAPES = {"a token at a time": (1, 1), "4 at a time": (4, 1), "a batch of two": (None, 2)}


def main():
    model_dir = pathlib.Path(sys.argv[1])
    model, tokenizer = mlx_lm.load(str(model_dir))
    config = json.loads((model_dir / "config.json").read_text())
    stop_ids = sorted(set(config.get("eos_token_id") or []))
    out = {
        "model": "mlx-community/gemma-4-26b-a4b-it-4bit",
        "mlx": mx.__version__,
        "mlx_lm": mlx_lm.__version__,
        "max_tokens": MAX_TOKENS,
        "top": TOP,
        "stop_ids": stop_ids,
        "prompts": [],
    }
    for name, user in PROMPTS:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False, enable_thinking=True
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
        cache = model.make_cache()
        logits = model(mx.array(ids)[None], cache=cache)[0, -1]
        order = mx.argsort(-logits.astype(mx.float32))[:TOP]
        mx.eval(logits, order)
        top_ids = order.tolist()
        top_logits = [logits[i].item() for i in top_ids]
        spreads = {}
        for shape, (chunk, batch) in SHAPES.items():
            other = last_scores(model, ids, chunk or len(ids), batch)
            spreads[shape] = max(abs(other[i].item() - s) for i, s in zip(top_ids, top_logits))
        tokens = []
        token = top_ids[0]
        steps = [highest(logits, STEP_TOP)]
        while True:
            tokens.append(token)
            if token in stop_ids or len(tokens) == MAX_TOKENS:
                break
            step = model(mx.array([[token]]), cache=cache)[0, -1]
            token = mx.argmax(step).item()
            steps.append(highest(step, STEP_TOP))
        out["prompts"].append(
            {
                "name": name,
                "user": user,
                "text": text,
                "prompt_ids": ids,
                "argmax": top_ids[0],
                "top_ids": top_ids,
                "top_logits": top_logits,
                "logits_dtype": str(logits.dtype).split(".")[-1],
                "continuation": tokens,
                "continuation_text": tokenizer.decode(tokens),
                "continuation_top": steps,
                "spread": max(spreads.values()),
                "spread_by_shape": spreads,
            }
        )
        print(name, len(ids), repr(tokenizer.decode(tokens)), spreads, file=sys.stderr)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
