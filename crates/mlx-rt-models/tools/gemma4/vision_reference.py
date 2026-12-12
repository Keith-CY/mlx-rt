#!/usr/bin/env python3
"""Writes what tests/gemma4/vision.rs and tests/gemma4/image.rs compare against.

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-lm==0.32.2 mlx-vlm==0.8.3 pillow==13.0.0
    ref/bin/python crates/mlx-rt-models/tools/gemma4/vision_reference.py

Two kinds of file go to tests/gemma4/reference/.

vision_f32.safetensors, vision_bf16.safetensors: a small Gemma 4 model with a vision tower, run by
mlx-vlm. The text model is the one of tiny_reference.py; the tower has two layers of two heads of
72 features (padded to 80 for MLX's fused attention, as at full size), patches of 4 by 4 pixels
averaged in squares of 3 by 3. Random weights, quantized as the real checkpoint is: the text model
to 4 bits with the routers at 8, the projection of the image into the text model's width to 4
bits, the tower not at all. Recorded: the pixels of one image of 24 by 36 pixels (6 soft tokens),
their embeddings, and the scores of a prompt of 16 tokens holding the image (in one pass, the
image's tokens seeing each other, as mlx-vlm reads a prompt with an image) and of the greedy
continuation, one token at a time, 4 tokens.

image.safetensors: what Pillow and mlx-vlm's image processor make of a few files. A random image
of 61 by 45 pixels as PNG files in four modes (RGB, RGBA, grey, palette) and as JPEG files (one
with an EXIF orientation), the pixels mlx-vlm's `load_image` reads from each, bicubic resizes of
the RGB pixels to a few sizes, what the processor makes of the image for the small model's budget
of 16 soft tokens, and the sizes it picks for a list of image sizes at the real budget of 280.

The models run on the CPU, and the bfloat16 one sends every token to every expert, as in
tiny_reference.py.
"""
import copy
import io
import json
import pathlib
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models import gemma4
from mlx_vlm.models.gemma4.processing_gemma4 import Gemma4ImageProcessor, get_aspect_ratio_preserving_size
from mlx_vlm.utils import load_image
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tiny_reference import EVERY_EXPERT, QUANTIZATION, TEXT  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / "tests/gemma4/reference"

IMAGE, BEGIN, END = 250, 249, 251
VISION = {
    "model_type": "gemma4_vision",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 72,
    "global_head_dim": 72,
    "rms_norm_eps": 1e-6,
    "patch_size": 4,
    "pooling_kernel_size": 3,
    "position_embedding_size": 32,
    "default_output_length": 16,
    "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
    "standardize": True,
    "use_clipped_linears": False,
}
CONFIG = {
    "model_type": "gemma4",
    "quantization": QUANTIZATION,
    "text_config": TEXT,
    "vision_config": VISION,
    "vocab_size": 256,
    "image_token_id": IMAGE,
    "boi_token_id": BEGIN,
    "eoi_token_id": END,
    "audio_token_id": 252,
    "boa_token_id": 253,
    "eoa_token_id": 254,
    "vision_soft_tokens_per_image": 16,
}

HEIGHT, WIDTH = 24, 36
TOKENS = (HEIGHT // 4) * (WIDTH // 4) // 9
PROMPT = [2, 105, 10, 11, BEGIN] + [IMAGE] * TOKENS + [END, 33, 44, 106, 107]
STEPS = 4


def build(dtype, seed, text):
    mx.random.seed(seed)
    config = gemma4.ModelConfig.from_dict(copy.deepcopy({**CONFIG, "text_config": text}))
    config.text_config = gemma4.TextConfig.from_dict(copy.deepcopy(text))
    config.vision_config = gemma4.VisionConfig.from_dict(copy.deepcopy(VISION))
    config.audio_config = None
    model = gemma4.Model(config)
    # norm weights, scalars and the standardization start at zero or one, the position table at
    # one: move every weight so that each one matters
    moved = []
    for name, value in tree_flatten(model.parameters()):
        if value.ndim <= 1 or name.endswith("position_embedding_table"):
            value = value + 0.2 * mx.random.normal(value.shape)
        elif name.endswith("embed_tokens.weight"):
            # small enough that the scores stay clear of the cap at 30, where they would bunch
            value = 0.25 * mx.random.normal(value.shape)
        moved.append((name, value))
    model.update(tree_unflatten(moved))

    def predicate(path, module):
        if not hasattr(module, "to_quantized") or path.startswith("vision_tower"):
            return False
        if path.endswith("router.proj"):
            return {"group_size": 64, "bits": 8}
        return True

    nn.quantize(model, group_size=64, bits=4, class_predicate=predicate)
    cast = []
    for name, value in tree_flatten(model.parameters()):
        if mx.issubdtype(value.dtype, mx.floating):
            value = value.astype(dtype)
        cast.append((name, value))
    model.update(tree_unflatten(cast))
    model.eval()
    mx.eval(model.parameters())
    return model


def model_files():
    rng = np.random.default_rng(7)
    pixels = mx.array(rng.random((3, HEIGHT, WIDTH), dtype=np.float32))
    for label, dtype in (("f32", mx.float32), ("bf16", mx.bfloat16)):
        text = TEXT if dtype == mx.float32 else EVERY_EXPERT
        model = build(dtype, 13, text)
        out = dict(tree_flatten(model.parameters()))
        out["ref.pixels"] = pixels
        out["ref.embeddings"] = model.encode_image(pixels[None])[0]
        ids = mx.array(PROMPT)[None]
        cache = model.make_cache()
        types = (ids == IMAGE).astype(mx.int32)
        logits = model(ids, pixel_values=pixels[None], cache=cache, mm_token_type_ids=types).logits[0, -1]
        tokens = []
        for step in range(STEPS):
            out[f"ref.logits.{step}"] = logits
            token = mx.argmax(logits).item()
            tokens.append(token)
            logits = model(mx.array([[token]]), cache=cache).logits[0, -1]
        out["ref.prompt"] = mx.array(PROMPT, dtype=mx.int32)
        out["ref.tokens"] = mx.array(tokens, dtype=mx.int32)
        mx.eval(out)
        metadata = {"config": json.dumps({**CONFIG, "text_config": text}), "mlx_version": mx.__version__}
        mx.save_safetensors(str(OUT / f"vision_{label}.safetensors"), out, metadata=metadata)
        print(label, tokens, "embeddings", out["ref.embeddings"].shape)


def encoded(image, fmt, **options):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def image_file():
    rng = np.random.default_rng(3)
    rgb = rng.integers(0, 256, (45, 61, 3), dtype=np.uint8)
    # a smooth part beside the noise, where rounding shows
    rgb[:, :20] = (np.arange(20)[None, :, None] * 12 + np.arange(45)[:, None, None] * 2).astype(np.uint8)
    source = Image.fromarray(rgb)
    alpha = Image.fromarray(rng.integers(0, 256, (45, 61), dtype=np.uint8))
    rgba = source.copy()
    rgba.putalpha(alpha)
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: the stored image is turned; shown turned 90 degrees clockwise
    files = {
        "rgb.png": encoded(source, "PNG"),
        "rgba.png": encoded(rgba, "PNG"),
        "grey.png": encoded(source.convert("L"), "PNG"),
        "palette.png": encoded(source.convert("P", palette=Image.Palette.ADAPTIVE, colors=64), "PNG"),
        "photo.jpg": encoded(source, "JPEG", quality=90),
        "turned.jpg": encoded(source, "JPEG", quality=90, exif=exif),
    }
    out = {"rgb": mx.array(rgb)}
    for name, data in files.items():
        out[f"file.{name}"] = mx.array(np.frombuffer(data, dtype=np.uint8))
        out[f"read.{name}"] = mx.array(np.asarray(load_image(io.BytesIO(data))))
    for height, width in ((24, 36), (72, 96), (30, 61), (45, 20), (48, 144)):
        resized = source.resize((width, height), resample=Image.BICUBIC)
        out[f"resized.{height}x{width}"] = mx.array(np.asarray(resized))
    processor = Gemma4ImageProcessor(patch_size=4, max_soft_tokens=16, pooling_kernel_size=3, rescale_factor=0.00392156862745098)
    data, soft_tokens = processor.preprocess([source])
    out["prepared"] = mx.array(data["pixel_values"][0])
    out["prepared.tokens"] = mx.array(soft_tokens, dtype=mx.int32)
    sizes = []
    for height, width in ((45, 61), (480, 640), (640, 480), (1080, 1920), (4000, 3000), (48, 48), (2000, 10), (10, 2000), (7, 9), (1, 1)):
        try:
            target = get_aspect_ratio_preserving_size(height, width, 16, 280 * 9, 3)
        except ValueError:
            target = (0, 0)
        sizes.append([height, width, *target])
    out["sizes"] = mx.array(sizes, dtype=mx.int32)
    mx.save_safetensors(str(OUT / "image.safetensors"), out)
    print("prepared", out["prepared"].shape, soft_tokens, "sizes", sizes)


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    OUT.mkdir(parents=True, exist_ok=True)
    model_files()
    image_file()
