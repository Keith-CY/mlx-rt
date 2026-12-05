#!/usr/bin/env python3
"""mlx-lm's side of `prefill_parts`: the same prompts read by mlx-lm's Qwen3.5 model.

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-lm==0.32.2
    ref/bin/python examples/qwen35/tools/prefill_parts.py <model directory> \
        [--tokens 2048,8192] [--chunks 2048,512,256] [--runs 3]

- whole: the prompt read as mlx-lm's batch generator reads one prompt: every token but the last
  in chunks (the model called on the chunk, the cache's state evaluated, MLX's cache cleared),
  then the last token, and the next token picked and read. Tokens per second, median of
  `--runs` after one untimed read.
- layers: the prompt's last chunk, after the chunks before it were read, with every mixer and
  every MLP evaluated on its own: the milliseconds of each kind of layer, as `prefill_parts
  layers` measures the Rust model. And mlx-lm's gated delta kernel alone, once per recurrent
  layer, at the chunk's length.

The prompts are the token ids `prefill_parts` makes, spread over the vocabulary.
"""
import argparse
import statistics
import time

import mlx.core as mx
import mlx_lm
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.gated_delta import gated_delta_kernel


def prompt(length, seed):
    return [((i * 7919 + seed * 104_729) % 100_000) + 1000 for i in range(length)]


def read(model, tokens, chunk):
    cache = make_prompt_cache(model)
    ids = mx.array(tokens)[None]
    body = ids[:, :-1]
    while body.shape[1] > 0:
        n = min(chunk, body.shape[1])
        model(body[:, :n], cache=cache)
        mx.eval([c.state for c in cache])
        mx.clear_cache()
        body = body[:, n:]
    logits = model(ids[:, -1:], cache=cache)
    token = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(token)
    return token.item()


def layers(model, tokens, chunk):
    inner = model.language_model.model
    cache = make_prompt_cache(model)
    ids = mx.array(tokens)[None]
    head = ids[:, : len(tokens) - chunk]
    while head.shape[1] > 0:
        n = min(chunk, head.shape[1])
        model(head[:, :n], cache=cache)
        mx.eval([c.state for c in cache])
        mx.clear_cache()
        head = head[:, n:]
    h = inner.embed_tokens(ids[:, len(tokens) - chunk :])
    mx.eval(h)
    fa_mask = create_attention_mask(h, cache[inner.fa_idx])
    ssm_mask = create_ssm_mask(h, cache[inner.ssm_idx])
    kinds = {"delta": 0.0, "attention": 0.0, "mlp": 0.0}
    for layer, c in zip(inner.layers, cache):
        start = time.perf_counter()
        normed = layer.input_layernorm(h)
        if layer.is_linear:
            r = layer.linear_attn(normed, ssm_mask, c)
        else:
            r = layer.self_attn(normed, fa_mask, c)
        mx.eval(r, c.state)
        mixed = time.perf_counter()
        kinds["delta" if layer.is_linear else "attention"] += (mixed - start) * 1e3
        mid = h + r
        h = mid + layer.mlp(layer.post_attention_layernorm(mid))
        mx.eval(h)
        kinds["mlp"] += (time.perf_counter() - mixed) * 1e3
    mx.clear_cache()
    return kinds


def recurrence(model, chunk, count):
    args = model.language_model.args
    hk, dk = args.linear_num_key_heads, args.linear_key_head_dim
    hv, dv = args.linear_num_value_heads, args.linear_value_head_dim
    q = mx.random.normal((1, chunk, hk, dk)).astype(mx.bfloat16)
    k = mx.random.normal((1, chunk, hk, dk)).astype(mx.bfloat16)
    v = mx.random.normal((1, chunk, hv, dv)).astype(mx.bfloat16)
    g = mx.random.uniform(0.5, 1.0, (1, chunk, hv)).astype(mx.float32)
    beta = mx.random.uniform(0.0, 1.0, (1, chunk, hv)).astype(mx.bfloat16)
    state = mx.zeros((1, hv, dv, dk), dtype=mx.float32)
    mx.eval(q, k, v, g, beta, state)
    times = []
    for run in range(4):
        start = time.perf_counter()
        out = []
        for _ in range(count):
            out.extend(gated_delta_kernel(q, k, v, g, beta, state))
        mx.eval(out)
        if run > 0:
            times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--tokens", default="2048,8192")
    parser.add_argument("--chunks", default="2048,512,256")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--only", choices=["whole", "layers"])
    args = parser.parse_args()
    lengths = [int(t) for t in args.tokens.split(",")]
    chunks = [int(c) for c in args.chunks.split(",")]
    model, _ = mlx_lm.load(args.model)
    layers_of = model.language_model.model.layers
    deltas = sum(1 for layer in layers_of if layer.is_linear)

    if args.only in (None, "whole"):
        print("## The prompt read whole (mlx-lm)\n")
        print("| tokens | chunk | tok/s (median) | runs | token |")
        print("|---:|---:|---:|---|---:|")
        for n in lengths:
            tokens = prompt(n, 1)
            for chunk in chunks:
                rates, token = [], None
                for run in range(args.runs + 1):
                    start = time.perf_counter()
                    token = read(model, tokens, chunk)
                    if run > 0:
                        rates.append(n / (time.perf_counter() - start))
                print(
                    f"| {n} | {chunk} | {statistics.median(rates):.0f} | "
                    f"{min(rates):.0f}–{max(rates):.0f} | {token} |"
                )
        print()

    if args.only in (None, "layers"):
        print(f"## The last chunk, layer by layer (mlx-lm, milliseconds, median of {args.runs} runs)\n")
        print(
            f"| tokens | chunk | {deltas} recurrent mixers | {len(layers_of) - deltas} attention mixers | "
            f"{len(layers_of)} MLPs | sum | recurrence alone x{deltas} |"
        )
        print("|---:|---:|---:|---:|---:|---:|---:|")
        for n in lengths:
            tokens = prompt(n, 2)
            for chunk in chunks:
                if chunk > n:
                    continue
                runs = []
                for run in range(args.runs + 1):
                    kinds = layers(model, tokens, chunk)
                    if run > 0:
                        runs.append(kinds)
                d, a, m = (statistics.median(r[key] for r in runs) for key in ("delta", "attention", "mlp"))
                alone = recurrence(model, chunk, deltas)
                print(f"| {n} | {chunk} | {d:.1f} | {a:.1f} | {m:.1f} | {d + a + m:.1f} | {alone:.1f} |")
        print()


if __name__ == "__main__":
    main()
