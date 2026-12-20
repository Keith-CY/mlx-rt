#!/usr/bin/env python3
"""Writes what tests/embedding_gemma2/real_audio.rs compares a real checkpoint against.

    python -m venv ref && ref/bin/pip install mlx==0.33.0 mlx-vlm==0.8.3 pillow==13.0.0
    ref/bin/python crates/mlx-rt-models/tools/embedding_gemma2/reference_audio.py <model directory> <output directory>

The model directory is a local copy of google/embeddinggemma-2. To the output directory goes
reference_audio.safetensors, with mlx-vlm's results from the weights as shipped (bfloat16) and
from the weights cast to float32 (names ending in `32`), for the made-up sounds of SOUNDS (tones
that glide, a pulse train, noise; 16 kHz, one channel):

- `sound.<i>.samples`: the samples, and `sound.<i>.features`: the valid frames of the log-mel
  features mlx-vlm's `Gemma4AudioFeatureExtractor` makes of them with the checkpoint's settings.
  A sound longer than 30 seconds is cut there by the extractor.
- `sound.<i>.embeddings`, `sound.<i>.embeddings32`: the tower's embeddings of those features.
- `sound.<i>.tokens`, `sound.<i>.vector`, `sound.<i>.vector32`: the sound's row (the first
  token, the begin of a sound, a placeholder per soft token, the end of a sound, the last token,
  as the checkpoint's processor writes a sound alone) and its vector.
- `mixed.sounds`, `mixed.tokens`, `mixed.vector`, `mixed.vector32`: a row with text around two of
  the sounds, which the reference runs through the tower as one padded batch.

Printed (and written to report_audio.txt): how far the reference's bfloat16 results are from its
float32 ones, and what running a sound in a padded batch changes against running it alone.
"""
import json
import pathlib
import sys

import mlx.core as mx
import numpy as np
from mlx_vlm.models import embedding_gemma2
from mlx_vlm.models.gemma4.audio_feature_extractor import Gemma4AudioFeatureExtractor
from transformers import AutoTokenizer

# (name, samples)
SOUNDS = [
    ("blip", 4000),
    ("short", 16000),
    ("odd", 52801),
    ("phrase", 176000),
    ("half-minute", 480000),
    ("too-long", 544000),
]
MIXED = ("short", "odd")


def sound(length, seed):
    """A tone whose pitch glides up and down, a train of short pulses, and noise, in -1 to 1."""
    rng = np.random.default_rng(seed)
    t = np.arange(length) / 16000.0
    pitch = 180.0 + 60.0 * seed + 400.0 * np.sin(2 * np.pi * 0.31 * t)
    glide = np.sin(2 * np.pi * np.cumsum(pitch) / 16000.0)
    pulses = (np.sin(2 * np.pi * 4.0 * t) > 0.92) * np.sin(2 * np.pi * 2600.0 * t)
    loudness = 0.35 + 0.25 * np.sin(2 * np.pi * 0.7 * t + seed)
    return (loudness * glide + 0.2 * pulses + 0.03 * rng.standard_normal(length)).astype(np.float32)


def load(model_dir, dtype=None):
    config = embedding_gemma2.ModelConfig.from_dict(json.loads((model_dir / "config.json").read_text()))
    config.vision_config = None
    model = embedding_gemma2.Model(config)
    weights = {}
    for file in sorted(model_dir.glob("*.safetensors")):
        weights.update(mx.load(str(file)))
    weights = model.sanitize(weights)
    if dtype is not None:
        weights = {name: value.astype(dtype) for name, value in weights.items()}
    model.load_weights(list(weights.items()))
    model.eval()
    mx.eval(model.parameters())
    return model


def apart(a, b):
    """The largest difference of an element and the smallest cosine between rows."""
    a, b = a.astype(mx.float32).reshape(-1, a.shape[-1]), b.astype(mx.float32).reshape(-1, b.shape[-1])
    cosine = (a * b).sum(-1) / (mx.linalg.norm(a, axis=-1) * mx.linalg.norm(b, axis=-1))
    return mx.abs(a - b).max().item(), cosine.min().item()


def main():
    model_dir, out_dir = (pathlib.Path(arg) for arg in sys.argv[1:3])
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []

    def report(*parts):
        lines.append(" ".join(str(part) for part in parts))
        print(lines[-1], flush=True)

    report("mlx", mx.__version__, "device", mx.default_device())
    settings = json.loads((model_dir / "processor_config.json").read_text())["feature_extractor"]
    extractor = Gemma4AudioFeatureExtractor(**{k: v for k, v in settings.items() if k != "feature_extractor_type"})
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    config = json.loads((model_dir / "config.json").read_text())
    boa, audio, eoa = (
        tokenizer.convert_ids_to_tokens(config[key]) for key in ("boa_token_id", "audio_token_id", "eoa_token_index")
    )

    names = [name for name, _ in SOUNDS]
    sounds = {name: sound(length, seed) for seed, (name, length) in enumerate(SOUNDS)}
    made, rows, out = {}, {}, {}
    for index, name in enumerate(names):
        result = extractor([sounds[name]])
        features, mask = result["input_features"][0], result["input_features_mask"][0]
        frames = int(mask.sum())
        assert mask[:frames].all() and features.dtype == np.float32
        count = frames
        for _ in range(2):
            count = (count + 1) // 2
        rows[name] = tokenizer(boa + audio * count + eoa)["input_ids"]
        assert len(rows[name]) == count + 4
        made[name] = (mx.array(features[None]), mx.array(mask[None]))
        out[f"sound.{index}.samples"] = mx.array(sounds[name])
        out[f"sound.{index}.features"] = mx.array(features[:frames])
        out[f"sound.{index}.tokens"] = mx.array(rows[name], dtype=mx.int32)
        report("sound", name, len(sounds[name]), "samples", frames, "frames", count, "soft tokens")
    both = extractor([sounds[name] for name in MIXED])
    counts = [len(rows[name]) - 4 for name in MIXED]
    mixed = tokenizer(
        "A recording: " + boa + audio * counts[0] + eoa + " and another: " + boa + audio * counts[1] + eoa + " to compare."
    )["input_ids"]
    out["mixed.sounds"] = mx.array([names.index(name) for name in MIXED], dtype=mx.int32)
    out["mixed.tokens"] = mx.array(mixed, dtype=mx.int32)
    batch = (mx.array(np.stack(both["input_features"])), mx.array(np.stack(both["input_features_mask"])))

    for suffix, dtype in (("", None), ("32", mx.float32)):
        model = load(model_dir, dtype)
        for index, name in enumerate(names):
            features, mask = made[name]
            embeddings = model.get_audio_features(features, mask)
            assert embeddings.shape[0] == len(rows[name]) - 4
            vector = model(mx.array([rows[name]]), input_features=features, input_features_mask=mask).text_embeds[0]
            mx.eval(embeddings, vector)
            out[f"sound.{index}.embeddings{suffix}"] = embeddings
            out[f"sound.{index}.vector{suffix}"] = vector
        out[f"mixed.vector{suffix}"] = model(
            mx.array([mixed]), input_features=batch[0], input_features_mask=batch[1]
        ).text_embeds[0]
        together = model.get_audio_features(*batch)
        alone = mx.concatenate([out[f"sound.{names.index(name)}.embeddings{suffix}"] for name in MIXED])
        mx.eval(out, together)
        report("float32" if suffix else "bfloat16", "two sounds in a padded batch against each alone", apart(together, alone))
        del model
    for name, value in out.items():
        if mx.issubdtype(value.dtype, mx.floating):
            assert not mx.any(mx.isnan(value)).item(), name
    mx.save_safetensors(str(out_dir / "reference_audio.safetensors"), out, metadata={"mlx_version": mx.__version__})

    report()
    report("# the reference's results from the weights as shipped against those from the weights in float32")
    report("# (largest difference, smallest cosine)")
    for index, name in enumerate(names):
        report(name, "embeddings", apart(out[f"sound.{index}.embeddings"], out[f"sound.{index}.embeddings32"]),
               "mean size", mx.abs(out[f"sound.{index}.embeddings32"]).mean().item(),
               "vector", apart(out[f"sound.{index}.vector"][None], out[f"sound.{index}.vector32"][None]))
    report("mixed vector", apart(out["mixed.vector"][None], out["mixed.vector32"][None]))
    (out_dir / "report_audio.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
