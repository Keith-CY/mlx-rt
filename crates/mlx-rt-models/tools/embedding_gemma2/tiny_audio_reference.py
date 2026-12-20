#!/usr/bin/env python3
"""Writes what tests/embedding_gemma2/tiny_audio.rs compares against.

    python -m venv ref && ref/bin/pip install mlx==0.33.0 mlx-vlm==0.8.3 pillow==13.0.0
    ref/bin/python crates/mlx-rt-models/tools/embedding_gemma2/tiny_audio_reference.py

A small EmbeddingGemma 2 model with an audio tower and no vision tower, run by mlx-vlm: the text
encoder of tiny_reference.py with three layers, and a tower of two conformer blocks of width 32
(4 heads; chunks of 4 rows that see 6 rows back; a light convolution over 3 rows; convolutions of
8 and 4 channels in front; rows projected to width 48 and then to the encoder's 64). Random
weights, every linear layer of the tower with finite bounds on its input and output, so that the
clipping does something. The weights, the configuration and what follows go to
tests/embedding_gemma2/reference/, once with float32 parameters and once with bfloat16, the type
the real checkpoint is in.

Recorded, for made-up sounds of 400, 3,000, 9,777 and 16,128 samples (tones that glide, with
noise; the third is not a multiple of the 128 samples the extractor pads to):

- the samples; the log-mel features of mlx-vlm's `Gemma4AudioFeatureExtractor` with their valid
  frames; the tower's embeddings; the sound's row and its vector;
- for a row with text around the second and the third sound, which the reference runs through
  the tower as one padded batch: the row and its vector.

The models run on the CPU, which gives the same files every time.
"""
import json
import pathlib

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models import embedding_gemma2
from mlx_vlm.models.gemma4.audio_feature_extractor import Gemma4AudioFeatureExtractor

OUT = pathlib.Path(__file__).resolve().parents[2] / "tests/embedding_gemma2/reference"

PAD, EOS, BOS = 0, 1, 2
BEGIN, END, IMAGE, AUDIO, VIDEO = 247, 248, 250, 252, 253
LAYERS = ["sliding_attention", "sliding_attention", "full_attention"]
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
    "per_layer_config": {"02": {"head_dim": 32, "num_key_value_heads": 1}},
    "rope_parameters": {
        "full_attention": {"rope_theta": 1000000.0, "rope_type": "default"},
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    },
}
SOUND = {
    "model_type": "gemma4_audio",
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "hidden_act": "silu",
    "subsampling_conv_channels": [8, 4],
    "conv_kernel_size": 3,
    "residual_weight": 0.5,
    "attention_chunk_size": 4,
    "attention_context_left": 7,
    "attention_context_right": 0,
    "attention_logit_cap": 50.0,
    "attention_invalid_logits_value": -1e9,
    "use_clipped_linears": True,
    "rms_norm_eps": 1e-6,
    "gradient_clipping": 1e10,
    "output_proj_dims": 48,
}
CONFIG = {
    "model_type": "embedding_gemma2",
    "text_config": TEXT,
    "audio_config": SOUND,
    "image_token_id": IMAGE,
    "audio_token_id": AUDIO,
    "video_token_id": VIDEO,
    "boa_token_id": BEGIN,
    "eoa_token_index": END,
}
LENGTHS = [400, 3000, 9777, 16128]
MIXED = (1, 2)
BOUNDS = ("input_min", "input_max", "output_min", "output_max")


def build(dtype, seed):
    mx.random.seed(seed)
    config = embedding_gemma2.ModelConfig.from_dict(json.loads(json.dumps(CONFIG)))
    model = embedding_gemma2.Model(config)
    # norm weights and scales start at one or zero: move every weight so that each one matters,
    # and give the bounds of the tower's linear layers values that cut
    moved = []
    for name, value in tree_flatten(model.parameters()):
        if name.rsplit(".", 1)[-1] in BOUNDS:
            sign = -1.0 if name.endswith("_min") else 1.0
            value = sign * (0.6 + mx.random.uniform(shape=value.shape))
        elif value.ndim <= 1:
            value = value + 0.2 * mx.random.normal(value.shape)
        moved.append((name, value.astype(dtype)))
    model.update(tree_unflatten(moved))
    model.eval()
    mx.eval(model.parameters())
    return model


def sound(length, seed):
    """A tone whose pitch glides, a second one that fades, and noise, in -1 to 1."""
    rng = np.random.default_rng(seed)
    t = np.arange(length) / 16000.0
    glide = np.sin(2 * np.pi * (220.0 * (seed + 1) * t + 900.0 * t * t))
    fading = np.sin(2 * np.pi * 3100.0 * t) * np.exp(-3.0 * t)
    return (0.45 * glide + 0.25 * fading + 0.05 * rng.standard_normal(length)).astype(np.float32)


def row(tokens):
    return [BOS, BEGIN] + [AUDIO] * tokens + [END, EOS]


def main():
    extractor = Gemma4AudioFeatureExtractor()
    sounds = [sound(length, seed) for seed, length in enumerate(LENGTHS)]
    made = [extractor([samples]) for samples in sounds]
    both = extractor([sounds[index] for index in MIXED])
    for label, dtype in (("f32", mx.float32), ("bf16", mx.bfloat16)):
        model = build(dtype, 23)
        out = dict(tree_flatten(model.parameters()))
        counts = []
        for index, samples in enumerate(sounds):
            features, mask = made[index]["input_features"][0], made[index]["input_features_mask"][0]
            frames = int(mask.sum())
            assert mask[:frames].all() and features.dtype == np.float32
            embeddings = model.get_audio_features(mx.array(features[None]), mx.array(mask[None]))
            counts.append(embeddings.shape[0])
            tokens = row(counts[-1])
            out[f"ref.sound.{index}.samples"] = mx.array(samples)
            out[f"ref.sound.{index}.features"] = mx.array(features[:frames])
            out[f"ref.sound.{index}.embeddings"] = embeddings
            out[f"ref.sound.{index}.tokens"] = mx.array(tokens, dtype=mx.int32)
            out[f"ref.sound.{index}.vector"] = model(
                mx.array([tokens]), input_features=mx.array(features[None]), input_features_mask=mx.array(mask[None])
            ).text_embeds[0]
        first, second = (counts[index] for index in MIXED)
        mixed = [BOS, 30, 31, BEGIN] + [AUDIO] * first + [END, 32, BEGIN] + [AUDIO] * second + [END, 33, 34, EOS]
        out["ref.mixed.sounds"] = mx.array(MIXED, dtype=mx.int32)
        out["ref.mixed.tokens"] = mx.array(mixed, dtype=mx.int32)
        out["ref.mixed.vector"] = model(
            mx.array([mixed]),
            input_features=mx.array(np.stack(both["input_features"])),
            input_features_mask=mx.array(np.stack(both["input_features_mask"])),
        ).text_embeds[0]
        mx.eval(out)
        for name, value in out.items():
            if name.startswith("ref.") and mx.issubdtype(value.dtype, mx.floating):
                assert not mx.any(mx.isnan(value)).item(), name
        metadata = {"config": json.dumps(CONFIG), "mlx_version": mx.__version__}
        mx.save_safetensors(str(OUT / f"tiny_audio_{label}.safetensors"), out, metadata=metadata)
        print(label, "soft tokens", counts, "embeddings", out["ref.sound.0.embeddings"].dtype,
              "vector", out["ref.sound.0.vector"].dtype)


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    OUT.mkdir(parents=True, exist_ok=True)
    main()
