#!/usr/bin/env python3
"""Writes what tests/qwen4/reference.rs compares a prompt with an image against: mlx-vlm's results
for a Qwen4 checkpoint in float32.

    python -I image_reference.py --model <checkpoint directory> --cases <cases.json> --out <directory>
        [--greedy 16]

Needs mlx, mlx-vlm with the qwen4_exp model, and Pillow; it runs nothing from the checkpoint
directory. `cases.json` is a list of `{"name", "tokens", "image"}`: the token ids of a prompt with
one image in it, its placeholder already repeated once per token of the image (what
`POST /tokenize` of `mlx-rt-serve` answers for a chat request with the image), and the path of the
image file.

Every floating-point weight is cast to float32 first (quantized weights stay packed), so that the
comparison is not about half-precision rounding.

Output, in `--out`:
    image.json
        cases: name, tokens, start (the index of the image's first token), rows and columns (of
            the image's tokens), greedy (the tokens a greedy continuation picks, read with a cache
            one token at a time)
    image.safetensors, float32
        c{i}.embeddings    the tower's embeddings of the image, [rows * columns, hidden]
        c{i}.logits        the scores after the last position, [vocabulary]
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--greedy", type=int, default=16)
    a = parser.parse_args()

    import mlx.core as mx
    import mlx_vlm
    from mlx.utils import tree_map
    from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor, _qwen_vl_image_kwargs
    from mlx_vlm.utils import load_image, load_model

    model = load_model(Path(a.model))
    model.update(tree_map(lambda x: x.astype(mx.float32) if mx.issubdtype(x.dtype, mx.floating) else x, model.parameters()))
    lm = model.language_model
    processor = Qwen3VLImageProcessor(**_qwen_vl_image_kwargs(a.model, default_patch_size=16))
    merge = model.config.vision_config.spatial_merge_size
    image_token = model.config.image_token_index

    arrays, cases = {}, []
    for i, case in enumerate(json.load(open(a.cases, encoding="utf-8"))):
        tokens = case["tokens"]
        made = processor(images=[load_image(case["image"])])
        grid = mx.array(made["image_grid_thw"])
        _, high, wide = (int(v) for v in made["image_grid_thw"][0])
        rows, columns = high // merge, wide // merge
        start = tokens.index(image_token)
        assert tokens[start : start + rows * columns] == [image_token] * (rows * columns)
        assert tokens.count(image_token) == rows * columns
        ids = mx.array([tokens])
        features, _ = model.vision_tower(mx.array(made["pixel_values"]).astype(mx.float32), grid)
        embedded = model.get_input_embeddings(
            ids, mx.array(made["pixel_values"]), image_grid_thw=grid, cached_image_features=features
        )
        positions = {
            k: v for k, v in (("position_ids", embedded.position_ids), ("rope_deltas", embedded.rope_deltas)) if v is not None
        }
        cache = lm.make_cache()
        out = lm(ids, inputs_embeds=embedded.inputs_embeds, cache=cache, **positions).logits
        arrays[f"c{i}.embeddings"] = features.reshape(rows * columns, -1).astype(mx.float32)
        arrays[f"c{i}.logits"] = out[0, -1].astype(mx.float32)
        mx.eval(arrays[f"c{i}.embeddings"], arrays[f"c{i}.logits"])
        greedy = []
        for _ in range(a.greedy):
            token = int(mx.argmax(out[0, -1]).item())
            greedy.append(token)
            out = lm(mx.array([[token]]), cache=cache).logits
        cases.append(
            {"name": case["name"], "tokens": tokens, "start": start, "rows": rows, "columns": columns, "greedy": greedy}
        )
        print(case["name"], len(tokens), "tokens,", rows, "by", columns, "->", greedy[:8], flush=True)
        del cache, out
        mx.clear_cache()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "image.safetensors"), arrays)
    meta = {"float32": True, "mlx": mx.__version__, "mlx_vlm": mlx_vlm.__version__, "cases": cases}
    (out / "image.json").write_text(json.dumps(meta), encoding="utf-8")


if __name__ == "__main__":
    main()
