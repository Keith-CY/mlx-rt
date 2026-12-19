#!/usr/bin/env python3
"""Writes what tests/qwen3_asr/real.rs and examples/qwen3_asr compare against: mlx-audio's
results on a real Qwen3-ASR checkpoint (`mlx-community/Qwen3-ASR-1.7B-8bit`), for sounds made
here. macOS, for its `say` command.

    python -m venv ref && ref/bin/pip install mlx==0.33.0 mlx-audio==0.6.12 transformers==5.27.1
    ref/bin/python crates/mlx-rt-models/tools/qwen3_asr/reference.py --model <model directory> --out <directory>

The sounds are synthetic: speech by the system's voices (English and Chinese), and one second of
tones and noise. None is a recording of a person. Into the directory go

- `<name>.wav`: each sound, 16 kHz, one channel, 16-bit.
- `reference.safetensors`: for each sound its samples, its features (transformers'
  WhisperFeatureExtractor on its NumPy path, as mlx-audio calls it) and the audio tower's rows;
  for two prompts, the decoder's scores after the prompt and after each of 8 greedy tokens, and
  the scores after the prompt when the reference reads it in two calls.
- `reference.json`: the versions, and for each case (a sound, a context, a language or none) the
  prompt's ids, the ids generated at temperature 0, the text, and what `generate` made of it; and
  how long the reference took for each case (the best of three runs after a first) with its peak
  memory. And where the reference cuts some of the sounds when they are longer than a piece
  may be.
"""
import argparse
import importlib.metadata
import json
import pathlib
import subprocess
import time
import wave

import mlx.core as mx
import numpy as np

RATE = 16000

ENGLISH = (
    "The quick brown fox jumps over the lazy dog. Every morning the ferry leaves the harbour at seven, "
    "crosses the bay in forty minutes, and returns before noon. Nobody on board remembers when the timetable "
    "last changed. The captain keeps a small notebook in which he writes the weather, the tide and the number "
    "of passengers. On a clear day you can see the lighthouse from the upper deck, and behind it the long grey "
    "line of the hills. In winter the crossing is rough and the cafe sells more tea than coffee. "
    "Children count the gulls that follow the boat, and lose count somewhere past one hundred and twenty. "
    "When the fog comes down the horn sounds twice a minute, and the passengers fall silent and listen. "
)
LONG = ENGLISH + (
    "The library opens at nine. Its oldest book is a ledger of ships that called at the port three hundred "
    "years ago, written in brown ink that has faded to the colour of sand. Students come to read it with white "
    "gloves and a magnifying glass. The librarian says that the best stories are in the margins, where a clerk "
    "once drew a whale and wrote beside it the price of oil. Outside, the square fills with market stalls every "
    "Thursday. There is bread, cheese, honey and a man who repairs clocks. He claims that no two clocks in the "
    "town have ever agreed, and that this is why the trains are always on time. "
)
CHINESE = "今天天气很好，我们一起去公园散步吧。春天来了，花都开了，小鸟在树上唱歌。下午我想去图书馆借几本书，晚上回家做饭。"
NAMES = "Kowalczyk and Oyelaran met Dr. Ishikawa at the Xenakis symposium in Reykjavik."

# name, voice, text, seconds to cut to (None for the whole)
SPOKEN = [
    ("en-short", "Samantha", "The quick brown fox jumps over the lazy dog.", None),
    ("en-10s", "Samantha", ENGLISH, 10.0),
    ("en-30s", "Samantha", ENGLISH, 30.0),
    ("en-long", "Samantha", LONG, 67.37),
    ("en-names", "Samantha", NAMES, None),
    ("zh", "Tingting", CHINESE, None),
]

# name, sound, context, language
CASES = [
    ("en-short", "en-short", "", None),
    ("en-short, English given", "en-short", "", "English"),
    ("en-10s", "en-10s", "", None),
    ("en-30s", "en-30s", "", None),
    ("en-long", "en-long", "", None),
    ("en-names", "en-names", "", None),
    ("en-names, with context", "en-names", "Kowalczyk, Oyelaran, Ishikawa, Xenakis, Reykjavik", None),
    ("zh", "zh", "", None),
    ("zh, Chinese given", "zh", "", "Chinese"),
    ("zh, with context", "zh", "公园 图书馆", None),
    ("tones", "tones-1s", "", None),
]

# the sounds whose prompts the decoder's scores are recorded for
SCORED = ["en-short", "en-10s"]
STEPS = 8
# sound, the longest piece and how far the quiet place is looked for, in seconds
CUTS = [("en-long", 20.0, 5.0), ("en-long", 7.0, 1.0), ("zh", 4.0, 2.0), ("en-30s", 29.5, 5.0)]
# the runs of a case after the first, whose times are not kept: the best time of each part is
RUNS = 3


def speak(out, name, voice, text, seconds):
    path = out / f"{name}.wav"
    subprocess.run(
        ["say", "-v", voice, "-o", str(path), f"--data-format=LEI16@{RATE}", text], check=True
    )
    with wave.open(str(path)) as file:
        assert (file.getframerate(), file.getnchannels(), file.getsampwidth()) == (RATE, 1, 2)
        pcm = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2").copy()
    if seconds is not None:
        count = int(round(seconds * RATE))
        assert len(pcm) >= count, f"{name}: {len(pcm) / RATE:.1f} s of speech for {seconds} s"
        pcm = pcm[:count]
    write(path, pcm)
    return pcm


def tones():
    rng = np.random.default_rng(5)
    t = np.arange(RATE) / RATE
    wave_ = 0.3 * np.sin(2 * np.pi * 440.0 * t) + 0.2 * np.sin(2 * np.pi * 1730.0 * t) + 0.05 * rng.standard_normal(RATE)
    return np.clip(np.round(wave_ * 20000.0), -32768, 32767).astype(np.int16)


def write(path, pcm):
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(pcm.astype("<i2").tobytes())


def floats(pcm):
    return pcm.astype(np.float32) / 32768.0


def run_case(model, samples, context, language, max_tokens):
    """One request as `generate` runs a sound that needs no cutting: the ids and the times."""
    mx.reset_peak_memory()
    start = time.perf_counter()
    feats, mask, placeholders = model._preprocess_audio(samples)
    featured = time.perf_counter()
    rows = model.get_audio_features(feats, mask)
    mx.eval(rows)
    encoded = time.perf_counter()
    prompt = model._build_prompt(placeholders, language, context or None)
    tokens, first = [], None
    begun = time.perf_counter()
    for token, _ in model.stream_generate(
        samples, max_tokens=max_tokens, language=language, system_prompt=context or None
    ):
        if first is None:
            first = time.perf_counter()
        tokens.append(int(token))
    done = time.perf_counter()
    text = model._tokenizer.decode(tokens, skip_special_tokens=True)
    return {
        "placeholders": placeholders,
        "prompt": [int(t) for t in np.array(prompt[0])],
        "tokens": tokens,
        "text": text,
        "seconds": {
            "features": featured - start,
            "tower": encoded - featured,
            # stream_generate makes the features and the tower's rows again before it decodes
            "first_token": (first or done) - begun,
            "all": done - begun,
        },
        "peak_bytes": mx.get_peak_memory(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tokens", type=int, default=512)
    arguments = parser.parse_args()
    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)

    import transformers
    from mlx_audio.stt.models.qwen3_asr.qwen3_asr import split_audio_into_chunks
    from mlx_audio.stt.utils import load_model

    sounds = {"tones-1s": tones()}
    write(out / "tones-1s.wav", sounds["tones-1s"])
    for name, voice, text, seconds in SPOKEN:
        sounds[name] = speak(out, name, voice, text, seconds)
        print(f"{name}: {len(sounds[name]) / RATE:.2f} s")

    model = load_model(arguments.model)
    weights = mx.get_active_memory()
    arrays = {}
    for name, pcm in sounds.items():
        feats, mask, placeholders = model._preprocess_audio(floats(pcm))
        rows = model.get_audio_features(feats, mask)
        assert rows.shape[0] == placeholders
        arrays[f"{name}.samples"] = mx.array(pcm)
        arrays[f"{name}.features"] = feats[0]
        arrays[f"{name}.encoded"] = rows
        mx.eval(rows)
        print(f"{name}: features {feats.shape}, rows {rows.shape} {rows.dtype}")

    for name in SCORED:
        feats, mask, placeholders = model._preprocess_audio(floats(sounds[name]))
        prompt = model._build_prompt(placeholders, None, None)
        cache = model.make_cache()
        logits = model(prompt, input_features=feats, feature_attention_mask=mask, cache=cache)[0, -1]
        picked = []
        for step in range(STEPS + 1):
            arrays[f"{name}.logits.{step}"] = logits.astype(mx.float32)
            token = mx.argmax(logits).item()
            picked.append(token)
            logits = model(mx.array([[token]]), cache=cache)[0, -1]
            mx.eval(logits)
        # the same prompt read in two calls, cut after the sound: how far the reference's own
        # scores move with the shape of the computation
        ids = np.array(prompt[0])
        cut = int(np.where(ids == model.config.audio_token_id)[0][-1]) + 1
        cache = model.make_cache()
        model(prompt[:, :cut], input_features=feats, feature_attention_mask=mask, cache=cache)
        arrays[f"{name}.logits.split"] = model(prompt[:, cut:], cache=cache)[0, -1].astype(mx.float32)
        spread = mx.abs(arrays[f"{name}.logits.split"] - arrays[f"{name}.logits.0"]).max().item()
        print(f"{name}: the prompt in two calls moves its scores by {spread:.3f}")
        arrays[f"{name}.prompt"] = mx.array(np.array(prompt[0]), dtype=mx.int32)
        arrays[f"{name}.tokens"] = mx.array(picked, dtype=mx.int32)
        print(f"{name}: scores of {STEPS + 1} steps, tokens {picked}")
    mx.eval(arrays)
    mx.save_safetensors(str(out / "reference.safetensors"), arrays)

    cases = []
    for name, sound, context, language in CASES:
        samples = floats(sounds[sound])
        run_case(model, samples, context, language, arguments.max_tokens)
        mx.clear_cache()
        made = run_case(model, samples, context, language, arguments.max_tokens)
        for _ in range(RUNS - 1):
            again = run_case(model, samples, context, language, arguments.max_tokens)
            assert again["tokens"] == made["tokens"]
            made["seconds"] = {key: min(value, again["seconds"][key]) for key, value in made["seconds"].items()}
            made["peak_bytes"] = max(made["peak_bytes"], again["peak_bytes"])
        whole = model.generate(
            samples, max_tokens=arguments.max_tokens, temperature=0.0, language=language, system_prompt=context or None
        )
        made.update(
            name=name,
            sound=sound,
            context=context,
            language=language,
            audio_seconds=len(samples) / RATE,
            generate={"text": whole.text, "language": whole.language},
        )
        cases.append(made)
        seconds = made["seconds"]
        print(
            f"{name}: {len(made['prompt'])} prompt tokens, {len(made['tokens'])} generated, "
            f"tower {seconds['tower']:.3f} s, first token {seconds['first_token']:.3f} s, all {seconds['all']:.3f} s, "
            f"peak {made['peak_bytes'] / 2**30:.2f} GiB\n    {made['text']!r}"
        )
    # where the reference cuts a sound that is longer than a request may be: the pieces' ends
    cuts = []
    for sound, longest, search in CUTS:
        pieces = split_audio_into_chunks(floats(sounds[sound]), RATE, chunk_duration=longest, search_expand_sec=search)
        starts = [int(round(offset * RATE)) for _, offset in pieces]
        cuts.append({"sound": sound, "longest": longest, "search": search, "ends": starts[1:] + [len(sounds[sound])]})
        print(f"{sound} cut at {longest} s: {cuts[-1]['ends']}")
    reference = {
        "mlx": mx.__version__,
        "mlx_audio": importlib.metadata.version("mlx-audio"),
        "transformers": transformers.__version__,
        "model": pathlib.Path(arguments.model).name,
        "weights_bytes": weights,
        "max_tokens": arguments.max_tokens,
        "cases": cases,
        "cuts": cuts,
    }
    (out / "reference.json").write_text(json.dumps(reference, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
