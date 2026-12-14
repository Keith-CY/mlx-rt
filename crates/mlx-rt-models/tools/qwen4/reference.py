#!/usr/bin/env python3
"""Writes what tests/qwen4/reference.rs compares against: mlx-vlm's results for a Qwen4 checkpoint.

    python -I reference.py --model <checkpoint directory> --chats <export_tokens.py's output>
        [--long <long_prompts.py's output>] --out <directory> [--float32] [--layers all|last]
        [--only <name> ...] [--greedy 24] [--greedy-long 64]

Needs mlx and mlx-vlm with the qwen4_exp model; it loads the model's graph and weights and runs
nothing from the checkpoint directory. Prompts come as token ids: from `--chats` the conversations
`system-user`, `thinking-off`, `tool-round` and `long`, and `long` twice over; from `--long`
whatever it holds.

With `--float32` every floating-point weight is cast to float32 first (quantized weights stay
packed; their scales and biases are cast), so that a comparison is not about half-precision
rounding. Without it the checkpoint runs as shipped.

Output, in `--out`:
    meta.json
        layers, attention_layers (the indices of the layers with attention), float32, the versions
        prompts: name, tokens, positions ("all": every position of the layers kept), greedy (the
            tokens a greedy continuation picks, read with a cache one token at a time)
        rows: for short token sequences with end-of-sequence tokens in them, the rows of the
            n-gram table every position reads ([tokens][heads]), read in one call and again in
            two calls with a cache (`split`: where the second call starts; `split_equal`: the two
            gave the same rows)
    ref.safetensors, float32 unless said
        p{i}.layer{j}      the hyper state after layer j, [tokens, streams * hidden]; with
                           `--layers last` only the last layer's
        p{i}.logits        the scores after the last position, [vocabulary]
        p{i}.expert_gap    [layers, tokens]: the probability of the last expert the router picked
                           less that of the best one it left out
        p{i}.block_gap     [attention layers, tokens]: the score of the last block selected less
                           that of the best one left out; infinite where nothing was left out
        p{i}.blocks        int16 [attention layers, tokens, top]: the blocks selected, ascending,
                           -1 for none; only for prompts long enough to select
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

CHATS = ["system-user", "thinking-off", "tool-round", "long"]


class Recording:
    """`mlx.core` with `argpartition` recorded: the gap at the cut, and the picks if asked."""

    def __init__(self, mx, gaps: list, picks: list | None):
        self._mx, self._gaps, self._picks, self.on = mx, gaps, picks, False

    def __getattr__(self, name):
        return getattr(self._mx, name)

    def argpartition(self, a, kth, axis=-1):
        mx = self._mx
        if self.on:
            assert kth < 0 and axis == -1
            k = -kth
            if a.shape[-1] > k:
                ordered = mx.sort(a.astype(mx.float32), axis=-1)
                gap = ordered[..., -k] - ordered[..., -k - 1]
                self._gaps.append(mx.where(mx.isnan(gap), mx.inf, gap))
            else:
                self._gaps.append(mx.full(a.shape[:-1], mx.inf, dtype=mx.float32))
            if self._picks is not None:
                picked = mx.argpartition(a, kth=kth, axis=-1)[..., -k:]
                valid = mx.take_along_axis(a, picked, axis=-1) > -mx.inf
                self._picks.append(mx.sort(mx.where(valid, picked.astype(mx.int32), -1), axis=-1).astype(mx.int16))
        return mx.argpartition(a, kth=kth, axis=axis)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chats", required=True)
    ap.add_argument("--long")
    ap.add_argument("--out", required=True)
    ap.add_argument("--float32", action="store_true")
    ap.add_argument("--layers", choices=["all", "last"], default="all")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--greedy", type=int, default=24)
    ap.add_argument("--greedy-long", type=int, default=64)
    ap.add_argument("--no-rows", action="store_true")
    a = ap.parse_args()

    import mlx.core as mx
    import mlx_vlm
    from mlx_vlm.models.qwen3_5_moe import language as moe_language
    from mlx_vlm.models.qwen4_exp import language
    from mlx_vlm.utils import load_model

    chats = {c["name"]: c for c in json.load(open(a.chats, encoding="utf-8"))["chats"]}
    prompts = [{"name": n, "tokens": chats[n]["tokens"], "greedy_count": a.greedy} for n in CHATS]
    prompts.append({"name": "long-twice", "tokens": chats["long"]["tokens"] * 2, "greedy_count": a.greedy})
    if a.long:
        for p in json.load(open(a.long, encoding="utf-8"))["prompts"]:
            prompts.append({"name": p["name"], "tokens": p["tokens"], "greedy_count": a.greedy_long})
    if a.only:
        prompts = [p for p in prompts if p["name"] in a.only]

    model = load_model(Path(a.model))
    if a.float32:
        from mlx.utils import tree_map
        model.update(tree_map(lambda x: x.astype(mx.float32) if mx.issubdtype(x.dtype, mx.floating) else x, model.parameters()))
    lm = model.language_model
    layer_modules = lm.model.layers
    attention_layers = [i for i, layer in enumerate(layer_modules) if not layer.is_linear]
    top = layer_modules[attention_layers[0]].self_attn.indexer.block_topk
    ratio = layer_modules[attention_layers[0]].self_attn.indexer.compress_ratio

    seen, expert_gaps, block_gaps, block_picks, row_ids = [], [], [], [], []
    plain_layer = language.Qwen4ExpDecoderLayer.__call__
    plain_rows = language.ShardedEmbedding.__call__
    routers = Recording(mx, expert_gaps, None)
    scorers = Recording(mx, block_gaps, block_picks)
    moe_language.mx, language.mx = routers, scorers

    def tapped_layer(self, *args, **kwargs):
        out = plain_layer(self, *args, **kwargs)
        seen.append(out)
        return out

    def tapped_rows(self, indices):
        row_ids.append(indices)
        return plain_rows(self, indices)

    def tap(on: bool) -> None:
        language.Qwen4ExpDecoderLayer.__call__ = tapped_layer if on else plain_layer
        routers.on = scorers.on = on
        for record in (seen, expert_gaps, block_gaps, block_picks):
            record.clear()

    arrays = {}
    for i, p in enumerate(prompts):
        ids = mx.array([p["tokens"]])
        count = len(p["tokens"])
        tap(True)
        logits = lm(ids).logits
        layers = len(seen)
        assert layers == len(layer_modules) and len(expert_gaps) == layers and len(block_gaps) == len(attention_layers)
        kept = range(layers) if a.layers == "all" else [layers - 1]
        for j in kept:
            arrays[f"p{i}.layer{j}"] = seen[j][0].astype(mx.float32)
        arrays[f"p{i}.logits"] = logits[0, -1].astype(mx.float32)
        arrays[f"p{i}.expert_gap"] = mx.stack([g.reshape(count) for g in expert_gaps]).astype(mx.float32)
        arrays[f"p{i}.block_gap"] = mx.stack([g.reshape(count) for g in block_gaps]).astype(mx.float32)
        if count // ratio > top:
            arrays[f"p{i}.blocks"] = mx.stack([b.reshape(count, top) for b in block_picks])
        mx.eval(*[v for k, v in arrays.items() if k.startswith(f"p{i}.")])
        tap(False)
        p["positions"] = "all"

        cache = lm.make_cache()
        out = lm(ids, cache=cache).logits
        greedy = []
        for _ in range(p.pop("greedy_count")):
            token = int(mx.argmax(out[0, -1]).item())
            greedy.append(token)
            out = lm(mx.array([[token]]), cache=cache).logits
        p["greedy"] = greedy
        close_experts = int((arrays[f"p{i}.expert_gap"] <= 1e-5).sum().item())
        close_blocks = int((arrays[f"p{i}.block_gap"] <= 1e-4).sum().item())
        print(p["name"], count, "tokens ->", greedy[:8], "| expert gaps within 1e-5:", close_experts,
              "| block gaps within 1e-4:", close_blocks, flush=True)
        del cache, out, logits
        mx.clear_cache()

    rows = []
    if not a.no_rows:
        eos = lm.model.layers[[i for i, layer in enumerate(layer_modules) if "ple" in layer][0]].ple.ple_embedding.eos_token_id
        word = lambda i: (i * 7919 + 13) % 240_000
        cases = {
            "no-eos": [word(i) for i in range(24)],
            "eos-inside": [word(i) if i not in (5, 11, 12, 20) else eos for i in range(24)],
            "eos-first": [eos] + [word(i) for i in range(23)],
            "eos-first-two": [eos, eos] + [word(i) for i in range(10)] + [eos] + [word(i) for i in range(11)],
            "eos-last": [word(i) for i in range(23)] + [eos],
        }
        language.ShardedEmbedding.__call__ = tapped_rows
        for name, tokens in cases.items():
            row_ids.clear()
            lm(mx.array([tokens])).logits
            assert len(row_ids) == 1
            whole = row_ids[0][0].tolist()
            for split in (1, 6, 12, 13, 21):
                row_ids.clear()
                cache = lm.make_cache()
                mx.eval(lm(mx.array([tokens[:split]]), cache=cache).logits)
                mx.eval(lm(mx.array([tokens[split:]]), cache=cache).logits)
                assert len(row_ids) == 2
                pieces = row_ids[0][0].tolist() + row_ids[1][0].tolist()
                rows.append({"name": name, "tokens": tokens, "split": split, "ids": whole, "split_equal": pieces == whole})
                if pieces != whole:
                    rows[-1]["split_ids"] = pieces
            print("rows", name, "eos", eos, "splits equal:", all(r["split_equal"] for r in rows if r["name"] == name), flush=True)
        language.ShardedEmbedding.__call__ = plain_rows

    try:
        source = json.loads(importlib.metadata.distribution("mlx-vlm").read_text("direct_url.json") or "{}")
    except Exception:
        source = {}
    os.makedirs(a.out, exist_ok=True)
    mx.save_safetensors(os.path.join(a.out, "ref.safetensors"), arrays)
    with open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"layers": len(layer_modules), "attention_layers": attention_layers, "kept_layers": a.layers, "prompts": prompts,
                   "rows": rows, "mlx": mx.__version__, "mlx_vlm": mlx_vlm.__version__,
                   "mlx_vlm_commit": source.get("vcs_info", {}).get("commit_id"), "mlx_vlm_url": source.get("url"),
                   "model": os.path.basename(os.path.abspath(a.model)), "float32": a.float32}, f, ensure_ascii=False)
    print("done", a.out)


if __name__ == "__main__":
    main()
