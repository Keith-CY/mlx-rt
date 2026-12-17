#!/usr/bin/env python3
"""Writes what the ignored tests of tests/qwen4/vision.rs compare a real checkpoint's tower against:
mlx-vlm's embeddings of a few synthetic images.

    python -I vision_check.py --model <checkpoint directory> --out <directory>
        [--sizes 224x224 640x480 1280x960]

Needs mlx, mlx-vlm with the qwen4_exp model, and Pillow. Of the checkpoint it reads `config.json`,
`preprocessor_config.json` and the arrays named `vision_tower.*`; it runs nothing from the
directory. Each image (width by height; a gradient, blocks of colour and noise from a fixed seed)
is written as a PNG file, read back as mlx-vlm reads an image, prepared by its image processor
with the checkpoint's numbers and run through its `VisionModel`: once with the weights as shipped
and once with them cast to float32, so that a comparison can be told from half-precision rounding.

Output, in `--out`:
    vision.safetensors
        file.{i}           the PNG file's bytes
        grid.{i}           the processor's grid: 1, rows and columns of patches
        embeddings.{i}     [soft tokens, hidden], the weights as shipped
        embeddings32.{i}   the same with the weights in float32
    and on the standard output, for each image and element type, the seconds of a second run and
    MLX's peak memory.
"""
import argparse
import io
import json
import pathlib
import time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor, _qwen_vl_image_kwargs
from mlx_vlm.models.qwen4_exp.config import VisionConfig
from mlx_vlm.models.qwen4_exp.vision import VisionModel
from mlx_vlm.utils import load_image
from PIL import Image


def tower(model_dir):
    config = json.loads((model_dir / "config.json").read_text())["vision_config"]
    # the checkpoint names its tower after its own model_type; the class is the same
    model = VisionModel(VisionConfig.from_dict({**config, "model_type": "qwen4_exp_vision"}))
    weights = {}
    for file in sorted(model_dir.glob("*.safetensors")):
        for name, value in mx.load(str(file)).items():
            if name.startswith("vision_tower."):
                weights[name[len("vision_tower.") :]] = value
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


def picture(width, height, seed):
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:height, 0:width]
    rgb = np.stack([xs * 255 // max(width - 1, 1), ys * 255 // max(height - 1, 1), (xs + ys) % 256], axis=-1)
    rgb = rgb.astype(np.int32)
    for _ in range(12):
        top, left = int(rng.integers(0, height)), int(rng.integers(0, width))
        tall, wide = int(rng.integers(8, max(9, height // 3))), int(rng.integers(8, max(9, width // 3)))
        rgb[top : top + tall, left : left + wide] = rng.integers(0, 256, 3)
    rgb += rng.integers(-12, 13, rgb.shape)
    buffer = io.BytesIO()
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def run(model, rows, grid, dtype):
    def once():
        embeddings, _ = model(mx.array(rows).astype(dtype), mx.array([grid]))
        mx.eval(embeddings)
        return embeddings

    once()
    mx.reset_peak_memory()
    start = time.perf_counter()
    embeddings = once()
    return embeddings, time.perf_counter() - start, mx.get_peak_memory()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--sizes", nargs="+", default=["224x224", "640x480", "1280x960"])
    args = parser.parse_args()

    model = tower(args.model)
    shipped = model.patch_embed.proj.weight.dtype
    processor = Qwen3VLImageProcessor(**_qwen_vl_image_kwargs(str(args.model), default_patch_size=16))
    prepared, out = [], {}
    for index, size in enumerate(args.sizes):
        width, height = (int(v) for v in size.split("x"))
        data = picture(width, height, 100 + index)
        made = processor(images=[load_image(io.BytesIO(data))])
        grid = [int(v) for v in made["image_grid_thw"][0]]
        prepared.append((size, made["pixel_values"], grid))
        out[f"file.{index}"] = mx.array(np.frombuffer(data, dtype=np.uint8))
        out[f"grid.{index}"] = mx.array(grid, dtype=mx.int32)
    for key, dtype in (("embeddings", shipped), ("embeddings32", mx.float32)):
        model.update(tree_unflatten([(name, value.astype(dtype)) for name, value in tree_flatten(model.parameters())]))
        mx.eval(model.parameters())
        for index, (size, rows, grid) in enumerate(prepared):
            embeddings, seconds, peak = run(model, rows, grid, dtype)
            out[f"{key}.{index}"] = embeddings
            print(f"{size} {dtype}: grid {grid}, {embeddings.shape[0]} soft tokens, {seconds:.3f} s, peak {peak / 2**30:.2f} GiB")
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {"mlx_version": mx.__version__, "sizes": " ".join(args.sizes)}
    mx.save_safetensors(str(args.out / "vision.safetensors"), out, metadata=metadata)


if __name__ == "__main__":
    main()
