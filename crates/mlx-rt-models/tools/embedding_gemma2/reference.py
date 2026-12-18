#!/usr/bin/env python3
"""Writes what tests/embedding_gemma2/real.rs compares a real checkpoint against, and prints what
docs/embedding-gemma2.md reports about the reference itself.

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-vlm==0.8.3 pillow==13.0.0
    ref/bin/python crates/mlx-rt-models/tools/embedding_gemma2/reference.py <model directory> <output directory>

The model directory is a local copy of google/embeddinggemma-2. To the output directory goes
reference.safetensors, with mlx-vlm's results from the weights as shipped (bfloat16) and from the
weights cast to float32 (names ending in `32`), which tell an error from rounding:

- `tokens.<i>`, `vector.<i>`, `vector32.<i>`: the token ids of each text of TEXTS, as the
  checkpoint's tokenizer writes them, and the text's vector alone. The texts: short ones in
  several scripts, one of a few hundred tokens, one longer than the sliding window, and one cut
  short by the tokenizer at TRUNCATED tokens.
- `vectors.batch`, `vectors32.batch`: the vectors of the texts of BATCH in one padded batch.
- `layer.<k>`, `layer32.<k>`, `states`, `states32`: for the text TRACED, the embeddings the first
  layer reads, every layer's output, and the projected states the mean is taken over.
- `image.file.<i>`: synthetic PNG and JPEG files of several sizes, and `image.pixels.<i>`, the
  pixels Pillow reads from each; for each budget of soft tokens of IMAGE_BUDGETS,
  `image.resized.<i>.<budget>`, the bytes of the image as mlx-vlm's processor resized it, and
  `image.features.<i>.<budget>`, `image.vector.<i>.<budget>` and their `32`: the tower's
  embeddings and the vector of the image so prepared.
- `mixed.tokens`, `mixed.vector`, `mixed.vector32`: a row with text around the first image.

Printed (and written to report.txt): for the reference alone, how far its float32 and bfloat16
vectors are apart; what a frequency of the rotary encoding one step of float32 away does to the
vectors; whether the frequencies computed on the CPU, on the GPU and in float64 are the same
numbers; and what padding an image, or a batch of images of different sizes, changes in the
tower's embeddings.

With `--transformers` (which needs `pip install torch torchvision`), the vectors of the texts
and images from transformers' own `EmbeddingGemma2Model` in float32 on the CPU are compared with
mlx-vlm's float32 vectors.

With `--speed`, mlx-vlm's texts per second for rows of a few lengths in batches of a few sizes.
"""
import io
import json
import pathlib
import sys
import time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models import embedding_gemma2
from mlx_vlm.models.embedding_gemma2.image_processing_embedding_gemma2 import EmbeddingGemma2ImageProcessor
from mlx_vlm.utils import load_image
from PIL import Image
from transformers import AutoTokenizer

SENTENCES = [
    "The harbour was quiet before the ferries began to run.",
    "A recipe for bread needs flour, water, salt and time.",
    "Rivers carry silt from the mountains to the delta.",
    "The committee postponed its decision until the spring session.",
    "Glaciers retreat when summers grow longer than the winters can repair.",
    "She tuned the old radio until a voice came through the static.",
    "Copper wire conducts heat almost as well as it conducts current.",
]


def passage(sentences):
    """A text of `sentences` sentences, each numbered so that no two are the same."""
    return " ".join(f"({i + 1}) {SENTENCES[i % len(SENTENCES)]}" for i in range(sentences))


TRUNCATED = 1024
# (name, text, tokens it is cut to)
TEXTS = [
    ("short", "task: search result | query: how do tides work", None),
    ("sentence", "title: none | text: The moon's pull raises the sea twice a day.", None),
    ("chinese", "长城是中国古代的军事防御工程。", None),
    ("mixed", "Tokyo 東京 is the capital of Japan — столица Японии, عاصمة اليابان, 일본의 수도 🗼.", None),
    ("code", "def mean(xs):\n    return sum(xs) / max(len(xs), 1)  # 平均値", None),
    ("paragraph", passage(14), None),
    ("long", passage(48), None),
    ("truncated", passage(120), TRUNCATED),
]
# the texts in one padded batch: the short rows' padding lies farther than the window from them
BATCH = ["short", "sentence", "chinese", "mixed", "code", "paragraph", "long"]
TRACED = "long"

# (name, width, height, format)
IMAGES = [
    ("landscape.png", 640, 480, "PNG"),
    ("portrait.jpg", 300, 900, "JPEG"),
    ("square.png", 1024, 1024, "PNG"),
    ("small.png", 96, 64, "PNG"),
    ("wide.jpg", 1600, 400, "JPEG"),
]
IMAGE_BUDGETS = {
    "landscape.png": (70, 140, 280, 560, 1120),
    "portrait.jpg": (70, 280),
    "square.png": (280, 1120),
    "small.png": (70, 280),
    "wide.jpg": (280,),
}


def synthetic(width, height, seed):
    """Smooth gradients, a few rectangles and discs, and noise in one corner."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    rgb = np.stack(
        [255 * x / width, 255 * y / height, 127 + 127 * np.sin(x / 23.0 + seed) * np.cos(y / 31.0)], axis=-1
    )
    for _ in range(6):
        left, top = int(rng.integers(0, width)), int(rng.integers(0, height))
        wide, tall = int(rng.integers(8, max(9, width // 3))), int(rng.integers(8, max(9, height // 3)))
        rgb[top : top + tall, left : left + wide] = rng.integers(0, 256, 3)
    for _ in range(4):
        cx, cy, r = rng.integers(0, width), rng.integers(0, height), rng.integers(6, max(7, min(width, height) // 4))
        rgb[(x - cx) ** 2 + (y - cy) ** 2 < r * r] = rng.integers(0, 256, 3)
    rgb[: height // 4, : width // 4] = rng.integers(0, 256, (height // 4, width // 4, 3))
    return np.clip(rgb, 0, 255).astype(np.uint8)


def image_files():
    files = {}
    for seed, (name, width, height, fmt) in enumerate(IMAGES):
        buffer = io.BytesIO()
        Image.fromarray(synthetic(width, height, seed + 1)).save(buffer, format=fmt, **({"quality": 90} if fmt == "JPEG" else {}))
        files[name] = buffer.getvalue()
    return files


def load(model_dir, dtype=None):
    config = json.loads((model_dir / "config.json").read_text())
    config = embedding_gemma2.ModelConfig.from_dict(config)
    config.audio_config = None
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


def padded(rows):
    longest = max(len(row) for row in rows)
    ids = mx.array([row + [0] * (longest - len(row)) for row in rows])
    mask = mx.array([[1] * len(row) + [0] * (longest - len(row)) for row in rows])
    return ids, mask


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
    mx.eval(out, states)
    whole = model(ids).last_hidden_state
    assert mx.array_equal(states, whole), "the traced loop is not the model's"
    return [x[0] for x in out], states[0]


def apart(a, b):
    """The largest difference of an element and the smallest cosine between rows."""
    a, b = a.astype(mx.float32).reshape(-1, a.shape[-1]), b.astype(mx.float32).reshape(-1, b.shape[-1])
    cosine = (a * b).sum(-1) / (mx.linalg.norm(a, axis=-1) * mx.linalg.norm(b, axis=-1))
    return mx.abs(a - b).max().item(), cosine.min().item()


class Report:
    def __init__(self, path):
        self.file = open(path, "w")

    def __call__(self, *parts):
        line = " ".join(str(part) for part in parts)
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()


def main():
    flags = {arg for arg in sys.argv[1:] if arg.startswith("--")}
    model_dir, out_dir = (pathlib.Path(arg) for arg in sys.argv[1:] if not arg.startswith("--"))
    out_dir.mkdir(parents=True, exist_ok=True)
    report = Report(out_dir / "report.txt")
    report("mlx", mx.__version__, "device", mx.default_device())

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    rows = {}
    for name, text, cut in TEXTS:
        made = tokenizer(text) if cut is None else tokenizer(text, truncation=True, max_length=cut)
        rows[name] = made["input_ids"]
        report("text", name, len(rows[name]), "tokens")
    assert len(rows["long"]) > 600 and len(rows["truncated"]) == TRUNCATED and rows["truncated"][-1] == 1

    files = image_files()
    processor_config = json.loads((model_dir / "processor_config.json").read_text())["image_processor"]
    processor = EmbeddingGemma2ImageProcessor(**{k: v for k, v in processor_config.items() if k != "image_processor_type"})
    boi, image, eoi = tokenizer.boi_token, tokenizer.image_token, tokenizer.eoi_token
    patch, pool = processor.patch_size, processor.pooling_kernel_size**2
    prepared, resized = {}, {}
    for name, budgets in IMAGE_BUDGETS.items():
        for budget in budgets:
            made = processor.preprocess([load_image(io.BytesIO(files[name]))], max_soft_tokens=budget)
            count = made["num_soft_tokens_per_image"][0]
            row = tokenizer(boi + image * count + eoi)["input_ids"]
            assert len(row) == count + 4
            prepared[name, budget] = (mx.array(made["pixel_values"]), mx.array(made["image_position_ids"]), row, count)
            # the resized image the processor cut into patches, as bytes again
            real = made["pixel_values"][0, : count * pool]
            columns = int(made["image_position_ids"][0, : count * pool, 0].max()) + 1
            grid = real.reshape(count * pool // columns, columns, patch, patch, 3).transpose(0, 2, 1, 3, 4)
            resized[name, budget] = np.rint(grid.reshape(-1, columns * patch, 3) * 255).astype(np.uint8)
            report("image", name, "budget", budget, "soft tokens", count)
    first = IMAGES[0][0]
    patches, places, _, count = prepared[first, 280]
    mixed = tokenizer("A picture: " + boi + image * count + eoi + " and what it shows.")["input_ids"]

    out = {f"tokens.{index}": mx.array(rows[name], dtype=mx.int32) for index, (name, _, _) in enumerate(TEXTS)}
    out["batch"] = mx.array([[n for n, _, _ in TEXTS].index(name) for name in BATCH], dtype=mx.int32)
    out["traced"] = mx.array([[n for n, _, _ in TEXTS].index(TRACED)], dtype=mx.int32)
    out["mixed.tokens"] = mx.array(mixed, dtype=mx.int32)
    for index, (name, _, _, _) in enumerate(IMAGES):
        out[f"image.file.{index}"] = mx.array(np.frombuffer(files[name], dtype=np.uint8))
        out[f"image.pixels.{index}"] = mx.array(np.asarray(load_image(io.BytesIO(files[name]))))
        out[f"image.budgets.{index}"] = mx.array(IMAGE_BUDGETS[name], dtype=mx.int32)
        for budget in IMAGE_BUDGETS[name]:
            out[f"image.resized.{index}.{budget}"] = mx.array(resized[name, budget])

    models = {}
    for suffix, dtype in (("", None), ("32", mx.float32)):
        model = models[suffix] = load(model_dir, dtype)
        for index, (name, _, _) in enumerate(TEXTS):
            out[f"vector{suffix}.{index}"] = model(mx.array([rows[name]])).text_embeds[0]
            mx.eval(out[f"vector{suffix}.{index}"])
        ids, mask = padded([rows[name] for name in BATCH])
        out[f"vectors{suffix}.batch"] = model(ids, attention_mask=mask).text_embeds
        layers, states = traced(model, rows[TRACED])
        for index, value in enumerate(layers):
            out[f"layer{suffix}.{index}"] = value
        out[f"states{suffix}"] = states
        for index, (name, _, _, _) in enumerate(IMAGES):
            for budget in IMAGE_BUDGETS[name]:
                patches, places, row, count = prepared[name, budget]
                features = model.get_image_features(patches, places)
                assert features.shape[0] == count
                out[f"image.features{suffix}.{index}.{budget}"] = features
                vector = model(mx.array([row]), pixel_values=patches, image_position_ids=places).text_embeds[0]
                out[f"image.vector{suffix}.{index}.{budget}"] = vector
                mx.eval(features, vector)
        patches, places, _, _ = prepared[first, 280]
        out[f"mixed.vector{suffix}"] = model(mx.array([mixed]), pixel_values=patches, image_position_ids=places).text_embeds[0]
        mx.eval(out)
    for name, value in out.items():
        if mx.issubdtype(value.dtype, mx.floating):
            assert not mx.any(mx.isnan(value)).item(), name
    mx.save_safetensors(str(out_dir / "reference.safetensors"), out, metadata={"mlx_version": mx.__version__})

    report()
    report("# the reference's bfloat16 vectors from its float32 vectors (largest difference, smallest cosine)")
    texts = range(len(TEXTS))
    report("texts alone", apart(mx.stack([out[f"vector.{i}"] for i in texts]), mx.stack([out[f"vector32.{i}"] for i in texts])))
    report("texts in a batch", apart(out["vectors.batch"], out["vectors32.batch"]))
    for suffix in ("", "32"):
        alone = mx.stack([out[f"vector{suffix}.{[n for n, _, _ in TEXTS].index(name)}"] for name in BATCH])
        report(f"a batch from its rows alone{' (float32)' if suffix else ''}", apart(out[f"vectors{suffix}.batch"], alone))
    keys = [(i, b) for i, (name, _, _, _) in enumerate(IMAGES) for b in IMAGE_BUDGETS[name]]
    report("images", apart(mx.stack([out[f"image.vector.{i}.{b}"] for i, b in keys]), mx.stack([out[f"image.vector32.{i}.{b}"] for i, b in keys])))
    for index in range(len(models[""].language_model.layers) + 1):
        a, b = out[f"layer.{index}"].astype(mx.float32), out[f"layer32.{index}"]
        report("layer", index, "largest", mx.abs(a - b).max().item(), "mean", mx.abs(a - b).mean().item(), "of a mean size", mx.abs(b).mean().item())

    report()
    report("# the frequencies of the rotary encoding")
    for dims, base in ((256, 10000.0), (512, 1000000.0)):
        def frequencies():
            return 1.0 / (base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims))
        gpu = np.array(frequencies())
        with mx.stream(mx.cpu):
            cpu = np.array(frequencies())
        exact = (1.0 / np.float64(base) ** (np.arange(0, dims, 2, dtype=np.float64) / dims)).astype(np.float32)
        report(f"dims {dims} base {base}: of {dims // 2}, the GPU's differ from the CPU's at {int((gpu != cpu).sum())},",
               f"the GPU's from float64's rounded at {int((gpu != exact).sum())}, the CPU's at {int((cpu != exact).sum())};",
               "largest relative difference GPU to float64", float(np.abs(gpu / exact - 1).max()))

    report()
    report("# every frequency one step of float32 up: the vectors against the unchanged model's (largest difference, smallest cosine)")
    probe = ["short", "paragraph", "long", "truncated"]
    for suffix in ("", "32"):
        model = models[suffix]
        before = [model(mx.array([rows[name]])).text_embeds[0] for name in probe]
        mx.eval(before)
        kept = []
        for layer in model.language_model.layers:
            rope = layer.self_attn.rope
            kept.append(rope._frequencies)
            rope._frequencies = mx.array(np.nextafter(np.array(rope._frequencies), np.float32(np.inf)))
        after = [model(mx.array([rows[name]])).text_embeds[0] for name in probe]
        mx.eval(after)
        for layer, frequencies in zip(model.language_model.layers, kept):
            layer.self_attn.rope._frequencies = frequencies
        for name, a, b in zip(probe, before, after):
            report("float32" if suffix else "bfloat16", name, len(rows[name]), "tokens", apart(a[None], b[None]))
        again = [model(mx.array([rows[name]])).text_embeds[0] for name in probe]
        report("float32" if suffix else "bfloat16", "the same model run twice", apart(mx.stack(before), mx.stack(again)))

    report()
    report("# the tower: an image padded to its budget (as the processor pads it) against the image alone, and two images")
    report("# of different sizes in one padded batch against each alone (largest difference, mean difference, mean size)")
    for suffix in ("", "32"):
        model = models[suffix]
        label = "float32" if suffix else "bfloat16"

        def spread(a, b):
            a, b = a.astype(mx.float32), b.astype(mx.float32)
            return mx.abs(a - b).max().item(), mx.abs(a - b).mean().item(), mx.abs(b).mean().item()

        for name, budget in ((first, 280), ("portrait.jpg", 70), ("small.png", 280)):
            patches, places, _, count = prepared[name, budget]
            with_padding = out[f"image.features{suffix}.{[n for n, _, _, _ in IMAGES].index(name)}.{budget}"]
            real = count * pool
            alone = model.get_image_features(patches[:, :real], places[:, :real])
            report(label, name, budget, f"{real} of {patches.shape[1]} patches", spread(with_padding, alone))
        a, b = prepared[first, 280], prepared["portrait.jpg", 280]
        both = model.get_image_features(mx.concatenate([a[0], b[0]]), mx.concatenate([a[1], b[1]]))
        each = mx.concatenate([model.get_image_features(a[0], a[1]), model.get_image_features(b[0], b[1])])
        report(label, "two images in a batch:", both.shape[0], "soft tokens, each alone gives", a[3], "+", b[3], spread(both, each))

    if "--transformers" in flags:
        report()
        report("# transformers' EmbeddingGemma2Model, float32 on the CPU, against mlx-vlm's float32 (largest difference, smallest cosine)")
        import torch
        import transformers

        report("transformers", transformers.__version__, "torch", torch.__version__)
        theirs = transformers.AutoModel.from_pretrained(str(model_dir), dtype=torch.float32).eval()
        report("class", type(theirs).__name__)
        with torch.no_grad():
            for index, (name, _, _) in enumerate(TEXTS):
                ids = torch.tensor([rows[name]])
                made = theirs(input_ids=ids, attention_mask=torch.ones_like(ids))
                states = made.last_hidden_state[0].float()
                assert states.shape == (len(rows[name]), out[f"vector32.{index}"].shape[0]), states.shape
                vector = torch.nn.functional.normalize(states.mean(0), dim=-1).numpy()
                report("text", name, len(rows[name]), "tokens", apart(mx.array(vector)[None], out[f"vector32.{index}"][None]))
            for index, (name, _, _, _) in enumerate(IMAGES):
                budget = IMAGE_BUDGETS[name][0]
                patches, places, row, count = prepared[name, budget]
                ids = torch.tensor([row])
                made = theirs(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    pixel_values=torch.tensor(np.array(patches)),
                    image_position_ids=torch.tensor(np.array(places)),
                )
                vector = torch.nn.functional.normalize(made.last_hidden_state[0].float().mean(0), dim=-1).numpy()
                report("image", name, budget, apart(mx.array(vector)[None], out[f"image.vector32.{index}.{budget}"][None]))

    if "--speed" in flags:
        report()
        report("# mlx-vlm's speed, weights as shipped: rows of one length in a batch, the best of 5 calls after 2")
        model = models[""]
        source = rows["truncated"]
        for length in (16, 128, 512, 2048):
            for batch in (1, 8, 32):
                row = (source * (length // len(source) + 1))[: length - 1] + [1]
                ids = mx.array([row] * batch)
                best = float("inf")
                mx.reset_peak_memory()
                for call in range(7):
                    start = time.perf_counter()
                    mx.eval(model(ids).text_embeds)
                    if call >= 2:
                        best = min(best, time.perf_counter() - start)
                report(f"{length} tokens, batch {batch}: {batch / best:.1f} texts a second, {best * 1000:.1f} ms a call,",
                       f"peak {mx.get_peak_memory() / (1 << 30):.2f} GiB")


if __name__ == "__main__":
    main()
