#!/usr/bin/env python3
"""Writes what tests/qwen4/vision.rs and tests/qwen4/image.rs compare against.

    python -m venv ref && ref/bin/pip install mlx==0.32.3 mlx-vlm==0.7.4 pillow==12.3.0
    ref/bin/python crates/mlx-rt-models/tools/qwen4/vision_reference.py

Two kinds of file go to tests/qwen4/reference/.

vision_f32.safetensors, vision_bf16.safetensors: a small Qwen4 vision tower, run by mlx-vlm's
`VisionModel`. Two layers of two heads of 48 features (which mlx-vlm pads to 64 for MLX's fused
attention, as it pads the 72 of the full size to 80), patches of 4 by 4 pixels over 2 frames,
merged 2 by 2, a position table of 6 by 6. Random weights, not quantized, as the real checkpoint's
tower is. Recorded: the normalized pixels of one image of 32 by 40 pixels (a grid of 8 by 10
patches, so the position table is stretched along both sides, by different factors), the rows
mlx-vlm's image processor lays them out in, the grid, and the embeddings of the image's 20 soft
tokens.

image.safetensors: what mlx-vlm's image processor makes of a few PNG files, for a processor of
patches of 4 by 4 pixels merged 2 by 2, between 1,024 and 4,096 pixels: an image it enlarges to
the least pixels, one it reduces to the most, one whose sides it rounds to multiples of 8, and one
it leaves as it is. For each the file, the processor's rows, its grid and its count of soft
tokens. And the sizes it picks for a list of image sizes with the real checkpoint's numbers
(multiples of 32, between 65,536 and 16,777,216 pixels).

The models run on the CPU.
"""
import io
import json
import pathlib

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor, _smart_resize_image
from mlx_vlm.models.qwen4_exp.config import VisionConfig
from mlx_vlm.models.qwen4_exp.vision import VisionModel
from mlx_vlm.utils import load_image
from PIL import Image

OUT = pathlib.Path(__file__).resolve().parents[2] / "tests/qwen4/reference"

PATCH, FRAMES, MERGE = 4, 2, 2
VISION = {
    "model_type": "qwen4_exp_vision",
    "depth": 2,
    "hidden_size": 96,
    "intermediate_size": 64,
    "out_hidden_size": 40,
    "num_heads": 2,
    "in_channels": 3,
    "patch_size": PATCH,
    "temporal_patch_size": FRAMES,
    "spatial_merge_size": MERGE,
    "num_position_embeddings": 36,
    "deepstack_visual_indexes": [],
    "hidden_act": "gelu_pytorch_tanh",
}
CONFIG = {
    "model_type": "qwen4_exp",
    "vision_config": VISION,
    "image_token_id": 250,
    "vision_start_token_id": 249,
    "vision_end_token_id": 251,
}
HEIGHT, WIDTH = 32, 40


def build(dtype, seed):
    mx.random.seed(seed)
    model = VisionModel(VisionConfig.from_dict(dict(VISION)))
    # norm weights start at one and biases at zero: move every weight so that each one matters
    moved = []
    for name, value in tree_flatten(model.parameters()):
        if value.ndim <= 1:
            value = value + 0.2 * mx.random.normal(value.shape)
        moved.append((name, value.astype(dtype)))
    model.update(tree_unflatten(moved))
    model.eval()
    mx.eval(model.parameters())
    return model


def model_files():
    rng = np.random.default_rng(7)
    pixels = (rng.random((3, HEIGHT, WIDTH), dtype=np.float32) * 2 - 1).astype(np.float32)
    # the processor's own layout of an image that is float32 already: no resize at this size, no
    # rescaling of what is not bytes, and normalization turned off
    layout = Qwen3VLImageProcessor(
        patch_size=PATCH, temporal_patch_size=FRAMES, merge_size=MERGE, min_pixels=64, max_pixels=1 << 20, do_normalize=False
    )
    rows, grid = layout._process_one(pixels)
    assert grid == [1, HEIGHT // PATCH, WIDTH // PATCH], grid
    for label, dtype in (("f32", mx.float32), ("bf16", mx.bfloat16)):
        model = build(dtype, 13)
        out = {f"vision_tower.{name}": value for name, value in tree_flatten(model.parameters())}
        # as mlx-vlm's model calls its tower: the rows in the element type of the weights
        embeddings, deep = model(mx.array(rows).astype(dtype), mx.array([grid]))
        assert deep == []
        out["ref.pixels"] = mx.array(pixels)
        out["ref.rows"] = mx.array(rows)
        out["ref.grid"] = mx.array(grid, dtype=mx.int32)
        out["ref.embeddings"] = embeddings
        mx.eval(out)
        metadata = {"config": json.dumps(CONFIG), "mlx_version": mx.__version__}
        mx.save_safetensors(str(OUT / f"vision_{label}.safetensors"), out, metadata=metadata)
        print(label, "embeddings", embeddings.shape, embeddings.dtype, float(mx.abs(embeddings.astype(mx.float32)).max()))


def encoded(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def image_file():
    rng = np.random.default_rng(3)
    processor = Qwen3VLImageProcessor(
        patch_size=PATCH, temporal_patch_size=FRAMES, merge_size=MERGE, min_pixels=1024, max_pixels=4096
    )
    out = {}
    # height by width: rounded to 64 by 48; enlarged to the least pixels; reduced to the most;
    # left as it is
    for index, (height, width) in enumerate(((61, 45), (16, 20), (120, 200), (48, 64))):
        rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        # a smooth part beside the noise, where rounding shows
        third = width // 3
        rgb[:, :third] = (np.arange(third)[None, :, None] * 12 + np.arange(height)[:, None, None] * 2).astype(np.uint8)
        data = encoded(Image.fromarray(rgb))
        image = load_image(io.BytesIO(data))
        made = processor(images=[image])
        grid = [int(v) for v in made["image_grid_thw"][0]]
        out[f"file.{index}"] = mx.array(np.frombuffer(data, dtype=np.uint8))
        out[f"rows.{index}"] = mx.array(made["pixel_values"])
        out[f"grid.{index}"] = mx.array(grid, dtype=mx.int32)
        out[f"tokens.{index}"] = mx.array([processor.num_image_tokens(height, width)], dtype=mx.int32)
        print((height, width), "grid", grid, "rows", made["pixel_values"].shape, made["pixel_values"].dtype)
    sizes = []
    for height, width in (
        (480, 640), (640, 480), (1080, 1920), (4000, 3000), (6000, 8000), (224, 224), (256, 256), (10, 10), (1, 1),
        # halves: Python rounds 8.5 to 8, 9.5 to 10, 10.5 to 10, 12.5 to 12
        (272, 400), (304, 336), (400, 272), (336, 304), (720, 1296), (1040, 1968),
        # long and narrow: 200 times is taken, more is not
        (2000, 10), (10, 2000), (2010, 10), (10, 2001), (6000, 30), (30, 9000), (20000, 100),
        (4096, 4096), (4097, 4096), (4112, 4112), (5000, 3355), (255, 257), (33, 3000),
    ):  # fmt: skip
        try:
            target = _smart_resize_image(height, width, factor=32, min_pixels=65536, max_pixels=16777216)
        except ValueError:
            target = (0, 0)
        sizes.append([height, width, *target])
    out["sizes"] = mx.array(sizes, dtype=mx.int32)
    mx.save_safetensors(str(OUT / "image.safetensors"), out)
    print("sizes", sizes)


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    OUT.mkdir(parents=True, exist_ok=True)
    model_files()
    image_file()
