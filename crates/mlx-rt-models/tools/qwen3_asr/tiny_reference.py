#!/usr/bin/env python3
"""Writes what tests/qwen3_asr/tiny.rs compares against.

    python -m venv ref && ref/bin/pip install mlx==0.33.0 mlx-audio==0.6.12 transformers==5.27.1
    ref/bin/python crates/mlx-rt-models/tools/qwen3_asr/tiny_reference.py

Two files go to tests/qwen3_asr/reference/: tiny_f32.safetensors and tiny_q8.safetensors, a small
Qwen3-ASR model run by mlx-audio. The audio tower has two layers of width 32 over 16 mel bins,
chunks of 100 frames as the real one (the reference's count of rows is written for that) and
windows of attention of 200 frames; the decoder two layers of width 64 with 4 heads of 16 over 2
key heads. Random weights. The second file is as the published conversions are: bfloat16, the
decoder quantized to 8 bits (in groups of 32 here), the tower not.

Recorded in each:

- `ref.samples`: 2.37 seconds of sound at 16 kHz as 16-bit samples: tones, a sweep and noise
  under an envelope. Its first half second is the short sound.
- `ref.features`: the 16-bin log-mel features of the sound, by transformers'
  WhisperFeatureExtractor on its NumPy path, called as mlx-audio calls it. `ref.features128`:
  the same with the published 128 bins (in the float32 file only).
- `ref.encoded`: the tower's rows for the sound, 31 of them (three chunks, the last one short; a
  whole window of attention and part of one). `ref.short.features`, `ref.short.encoded`: the
  short sound, one chunk alone, 7 rows.
- `ref.prompt`: a prompt holding the 31 placeholders; `ref.logits.{step}`: the scores after it
  and after each token of the greedy continuation, `ref.tokens`.

The models run on the CPU.
"""
import json
import pathlib

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_audio.stt.models.qwen3_asr.config import ModelConfig
from mlx_audio.stt.models.qwen3_asr.qwen3_asr import Qwen3ASRModel, _get_feat_extract_output_lengths
from transformers import WhisperFeatureExtractor

OUT = pathlib.Path(__file__).resolve().parents[2] / "tests/qwen3_asr/reference"

AUDIO, START, END = 290, 291, 292
AUDIO_CONFIG = {
    "num_mel_bins": 16,
    "encoder_layers": 2,
    "encoder_attention_heads": 2,
    "encoder_ffn_dim": 64,
    "d_model": 32,
    "activation_function": "gelu",
    "scale_embedding": False,
    "max_source_positions": 1500,
    "n_window": 50,
    "n_window_infer": 200,
    "conv_chunksize": 2,
    "downsample_hidden_size": 8,
    "output_dim": 64,
}
TEXT_CONFIG = {
    "model_type": "qwen3",
    "vocab_size": 300,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": True,
    "rope_theta": 1000000.0,
}
CONFIG = {
    "model_type": "qwen3_asr",
    "support_languages": ["Chinese", "English"],
    "thinker_config": {
        "model_type": "qwen3_asr",
        "audio_config": AUDIO_CONFIG,
        "text_config": TEXT_CONFIG,
        "audio_token_id": AUDIO,
        "audio_start_token_id": START,
        "audio_end_token_id": END,
    },
}
QUANTIZATION = {"group_size": 32, "bits": 8, "mode": "affine"}
SAMPLES, SHORT = 37920, 8000
STEPS = 4


def sound():
    """16-bit samples: two tones, a sweep from 300 to 3,000 Hz and noise, louder and softer."""
    rng = np.random.default_rng(11)
    t = np.arange(SAMPLES) / 16000.0
    sweep = np.sin(2 * np.pi * (300.0 * t + 0.5 * (2700.0 / t[-1]) * t * t))
    wave = 0.3 * np.sin(2 * np.pi * 440.0 * t) + 0.2 * np.sin(2 * np.pi * 1730.0 * t) + 0.25 * sweep
    wave += 0.05 * rng.standard_normal(SAMPLES)
    wave *= 0.55 + 0.45 * np.sin(2 * np.pi * 1.3 * t)
    return np.clip(np.round(wave * 20000.0), -32768, 32767).astype(np.int16)


def features(extractor, samples):
    """As mlx-audio's `_preprocess_audio` calls the extractor: (features, mask, placeholders)."""
    made = extractor(
        samples, sampling_rate=16000, return_attention_mask=True, truncation=False, padding=True, return_tensors="np"
    )
    feats, mask = mx.array(made["input_features"]), mx.array(made["attention_mask"])
    placeholders = int(_get_feat_extract_output_lengths(mask.sum(axis=-1))[0].item())
    return feats, mask, placeholders


def build(dtype, quantized):
    mx.random.seed(29)
    model = Qwen3ASRModel(ModelConfig.from_dict(json.loads(json.dumps(CONFIG))))
    # norm weights start at one and biases at zero: move every weight so that each one matters
    moved = []
    for name, value in tree_flatten(model.parameters()):
        if value.ndim <= 1:
            value = value + 0.2 * mx.random.normal(value.shape)
        elif name.endswith("embed_tokens.weight"):
            value = 0.5 * mx.random.normal(value.shape)
        elif "conv2d" in name:
            value = value + 0.3 * mx.random.normal(value.shape)
        moved.append((name, value))
    model.update(tree_unflatten(moved))
    if quantized:
        nn.quantize(
            model,
            group_size=QUANTIZATION["group_size"],
            bits=QUANTIZATION["bits"],
            class_predicate=lambda path, module: hasattr(module, "to_quantized") and not path.startswith("audio_tower"),
        )
    cast = []
    for name, value in tree_flatten(model.parameters()):
        # the positions' table is not a weight of the checkpoint
        if name.endswith("_positional_embedding"):
            continue
        if mx.issubdtype(value.dtype, mx.floating):
            value = value.astype(dtype)
        cast.append((name, value))
    model.update(tree_unflatten(cast))
    model.eval()
    mx.eval(model.parameters())
    return model


def main():
    mx.set_default_device(mx.cpu)
    OUT.mkdir(parents=True, exist_ok=True)
    pcm = sound()
    samples = pcm.astype(np.float32) / 32768.0
    small = WhisperFeatureExtractor(feature_size=16, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)
    real = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)
    for label, dtype, quantized in (("f32", mx.float32, False), ("q8", mx.bfloat16, True)):
        model = build(dtype, quantized)
        out = {
            name: value
            for name, value in tree_flatten(model.parameters())
            if not name.endswith("_positional_embedding")
        }
        out["ref.samples"] = mx.array(pcm)
        feats, mask, placeholders = features(small, samples)
        out["ref.features"] = feats[0]
        out["ref.encoded"] = model.get_audio_features(feats, mask)
        assert out["ref.encoded"].shape[0] == placeholders, (out["ref.encoded"].shape, placeholders)
        short, short_mask, short_placeholders = features(small, samples[:SHORT])
        out["ref.short.features"] = short[0]
        out["ref.short.encoded"] = model.get_audio_features(short, short_mask)
        assert out["ref.short.encoded"].shape[0] == short_placeholders
        if not quantized:
            out["ref.features128"] = features(real, samples)[0][0]

        prompt = [5, 17, 6, START] + [AUDIO] * placeholders + [END, 7, 23, 8]
        ids = mx.array(prompt)[None]
        cache = model.make_cache()
        logits = model(ids, input_features=feats, feature_attention_mask=mask, cache=cache)[0, -1]
        tokens = []
        for step in range(STEPS):
            out[f"ref.logits.{step}"] = logits
            token = mx.argmax(logits).item()
            tokens.append(token)
            logits = model(mx.array([[token]]), cache=cache)[0, -1]
        out["ref.prompt"] = mx.array(prompt, dtype=mx.int32)
        out["ref.tokens"] = mx.array(tokens, dtype=mx.int32)
        mx.eval(out)
        config = {**CONFIG, **({"quantization": QUANTIZATION} if quantized else {})}
        metadata = {"config": json.dumps(config), "mlx_version": mx.__version__}
        mx.save_safetensors(str(OUT / f"tiny_{label}.safetensors"), out, metadata=metadata)
        print(
            label,
            "features", out["ref.features"].shape,
            "encoded", out["ref.encoded"].shape,
            "short", out["ref.short.encoded"].shape,
            "tokens", tokens,
        )


if __name__ == "__main__":
    main()
