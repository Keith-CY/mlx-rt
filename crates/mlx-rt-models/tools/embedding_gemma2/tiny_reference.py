#!/usr/bin/env python3
"""Writes what tests/embedding_gemma2/tiny.rs compares against.

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-vlm==0.8.3 pillow==13.0.0
    ref/bin/python crates/mlx-rt-models/tools/embedding_gemma2/tiny_reference.py

A small EmbeddingGemma 2 model, run by mlx-vlm: six layers of width 64, four that see a window of
4 positions on either side (4 heads of 16 features, 2 key heads) and two that see every position
(4 heads of 32 features, 1 key head, as `per_layer_config` sizes them), each with its own input of
width 48; vectors of width 40. Its vision tower is the one of the small Gemma 4 model
(tools/gemma4/vision_reference.py) without the standardization, as in the real checkpoint. Random
weights, not quantized. The weights, the configuration and what follows go to
tests/embedding_gemma2/reference/, once with float32 parameters and once with bfloat16, the type
the real checkpoint is in.

Recorded:

- Rows of token ids of 3, 6, 9 and 20 tokens (the last longer than the window), the vector of each
  alone and the vectors of the four in one padded batch. In the batch the short rows' padding lies
  farther than the window from their tokens.
- For the row of 20 tokens: the embeddings the first layer reads, every layer's output, and the
  projected states the mean is taken over.
- An image of 61 by 45 pixels as a PNG file, what mlx-vlm's image processor makes of it at 70 soft
  tokens (the smallest size it takes; with patches of 4 by 4 pixels the image is enlarged to 108 by
  84 and gives 63), the tower's embeddings of it, the image's row and its vector; and the vector of
  a row with text around the image.
- Pillow's bicubic resizes of the image to sizes at which it resamples the columns before the rows
  (the height shrinks by more than twice what the width does: to 60 by 24, and to 72 by 30, whose
  width grows) and to one at which it does not (36 by 24).

The models run on the CPU, which gives the same files every time.
"""
import io
import json
import pathlib

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models import embedding_gemma2
from mlx_vlm.models.embedding_gemma2.image_processing_embedding_gemma2 import EmbeddingGemma2ImageProcessor
from mlx_vlm.utils import load_image
from PIL import Image

OUT = pathlib.Path(__file__).resolve().parents[2] / "tests/embedding_gemma2/reference"

PAD, EOS, BOS = 0, 1, 2
BEGIN, IMAGE, END, AUDIO, VIDEO = 249, 250, 251, 252, 253
LAYERS = ["sliding_attention", "sliding_attention", "full_attention"] * 2
TEXT = {
    "model_type": "embedding_gemma2_text",
    "vocab_size": 256,
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": len(LAYERS),
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "hidden_size_per_layer_input": 48,
    "embedding_dim": 40,
    "rms_norm_eps": 1e-6,
    "sliding_window": 4,
    "attention_bias": False,
    "hidden_activation": "gelu_pytorch_tanh",
    "pad_token_id": PAD,
    "bos_token_id": BOS,
    "eos_token_id": EOS,
    "layer_types": LAYERS,
    "per_layer_config": {"02": {"head_dim": 32, "num_key_value_heads": 1}, "05": {"head_dim": 32, "num_key_value_heads": 1}},
    "rope_parameters": {
        "full_attention": {"rope_theta": 1000000.0, "rope_type": "default"},
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    },
}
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
    "default_output_length": 70,
    "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
    "standardize": False,
    "use_clipped_linears": False,
}
CONFIG = {
    "model_type": "embedding_gemma2",
    "text_config": TEXT,
    "vision_config": VISION,
    "image_token_id": IMAGE,
    "boi_token_id": BEGIN,
    "eoi_token_id": END,
    "audio_token_id": AUDIO,
    "video_token_id": VIDEO,
    "vision_soft_tokens_per_image": 70,
}
BUDGET = 70

ROWS = [
    [BOS, 17, EOS],
    [BOS, 40, 41, 42, 43, EOS],
    [BOS, 9, 200, 31, 7, 120, 64, 5, EOS],
    [BOS, 105, 10, 11, 33, 44, 106, 107, 12, 13, 99, 98, 97, 201, 202, 203, 150, 151, 152, EOS],
]
TRACED = 3
# height by width
RESIZED = [(24, 60), (30, 72), (24, 36)]


def build(dtype, seed):
    mx.random.seed(seed)
    config = embedding_gemma2.ModelConfig.from_dict(json.loads(json.dumps(CONFIG)))
    config.audio_config = None
    model = embedding_gemma2.Model(config)
    # norm weights and scalars start at one, and so does the position table: move every weight so
    # that each one matters
    moved = []
    for name, value in tree_flatten(model.parameters()):
        if value.ndim <= 1 or name.endswith("position_embedding_table"):
            value = value + 0.2 * mx.random.normal(value.shape)
        moved.append((name, value.astype(dtype)))
    model.update(tree_unflatten(moved))
    model.eval()
    mx.eval(model.parameters())
    return model


def traced(model, ids):
    """The embeddings, every layer's output and the projected states of one row: the loop of
    `TextModel.__call__`, whose result it is checked against."""
    text = model.language_model
    ids = mx.array([ids])
    embeddings = text.embed_tokens(ids) * mx.array(text.config.hidden_size**0.5, dtype=text.embed_tokens.weight.dtype)
    length = ids.shape[1]
    positions = mx.arange(length)
    full = mx.ones((1, 1, 1, length), dtype=mx.bool_)
    sliding = full & (mx.abs(positions[:, None] - positions[None, :]) <= text.config.sliding_window)
    inputs = text.ple(embeddings)
    out = [embeddings]
    h = embeddings
    for i, layer in enumerate(text.layers):
        mask = sliding if text.config.layer_types[i] == "sliding_attention" else full
        h = layer(h, mask, positions[None], inputs[:, :, i])
        out.append(h)
    states = text.embedding_projection(text.norm(h))
    whole = model(ids).last_hidden_state
    assert mx.array_equal(states, whole), "the traced loop is not the model's"
    return [x[0] for x in out], states[0]


def padded(rows):
    longest = max(len(row) for row in rows)
    ids = mx.array([row + [PAD] * (longest - len(row)) for row in rows])
    mask = mx.array([[1] * len(row) + [0] * (longest - len(row)) for row in rows])
    return ids, mask


def image_file():
    rng = np.random.default_rng(3)
    rgb = rng.integers(0, 256, (45, 61, 3), dtype=np.uint8)
    # a smooth part beside the noise, where rounding shows
    rgb[:, :20] = (np.arange(20)[None, :, None] * 12 + np.arange(45)[:, None, None] * 2).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def main():
    file = image_file()
    processor = EmbeddingGemma2ImageProcessor(
        patch_size=4, max_soft_tokens=BUDGET, pooling_kernel_size=3, rescale_factor=0.00392156862745098
    )
    made = processor.preprocess([load_image(io.BytesIO(file))])
    tokens = made["num_soft_tokens_per_image"][0]
    patches, places = mx.array(made["pixel_values"]), mx.array(made["image_position_ids"])
    image_row = [BOS, BEGIN] + [IMAGE] * tokens + [END, EOS]
    mixed_row = [BOS, 30, 31, BEGIN] + [IMAGE] * tokens + [END, 32, 33, 34, EOS]
    for label, dtype in (("f32", mx.float32), ("bf16", mx.bfloat16)):
        model = build(dtype, 17)
        out = dict(tree_flatten(model.parameters()))
        for index, row in enumerate(ROWS):
            out[f"ref.tokens.{index}"] = mx.array(row, dtype=mx.int32)
            out[f"ref.vector.{index}"] = model(mx.array([row])).text_embeds[0]
        ids, mask = padded(ROWS)
        out["ref.vectors.batch"] = model(ids, attention_mask=mask).text_embeds
        layers, states = traced(model, ROWS[TRACED])
        for index, value in enumerate(layers):
            out[f"ref.layer.{index}"] = value
        out["ref.states"] = states
        out["ref.image.file"] = mx.array(np.frombuffer(file, dtype=np.uint8))
        for height, width in RESIZED:
            resized = load_image(io.BytesIO(file)).resize((width, height), resample=Image.BICUBIC)
            out[f"ref.resized.{height}x{width}"] = mx.array(np.asarray(resized))
        out["ref.image.features"] = model.get_image_features(patches, places)
        assert out["ref.image.features"].shape[0] == tokens
        out["ref.image.tokens"] = mx.array(image_row, dtype=mx.int32)
        out["ref.image.vector"] = model(mx.array([image_row]), pixel_values=patches, image_position_ids=places).text_embeds[0]
        out["ref.mixed.tokens"] = mx.array(mixed_row, dtype=mx.int32)
        out["ref.mixed.vector"] = model(mx.array([mixed_row]), pixel_values=patches, image_position_ids=places).text_embeds[0]
        mx.eval(out)
        for name, value in out.items():
            if name.startswith("ref.") and mx.issubdtype(value.dtype, mx.floating):
                assert not mx.any(mx.isnan(value)).item(), name
        metadata = {"config": json.dumps(CONFIG), "mlx_version": mx.__version__}
        mx.save_safetensors(str(OUT / f"tiny_{label}.safetensors"), out, metadata=metadata)
        alone = mx.stack([out[f"ref.vector.{index}"] for index in range(len(ROWS))])
        print(label, "soft tokens", tokens, "vectors", out["ref.vectors.batch"].shape, out["ref.vectors.batch"].dtype,
              "batch from alone", mx.abs(alone - out["ref.vectors.batch"]).max().item())


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    OUT.mkdir(parents=True, exist_ok=True)
    main()
