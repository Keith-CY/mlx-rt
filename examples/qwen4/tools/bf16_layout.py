#!/usr/bin/env python3
"""Qwen4-35B-A3B's BF16 release in the layout the quantized MLX checkpoints have, which
`mlx-rt-models` reads: the reference `--bin kl` scores those checkpoints against. Needs `mlx`.

    python bf16_layout.py convert <shard.safetensors> <out directory> <index>
    python bf16_layout.py finish <out directory> <quantized checkpoint directory>
    python bf16_layout.py table <quantized checkpoint directory> <out directory> <new directory>

`convert`: one shard of the release (`model-NNNNN-of-NNNNN.safetensors`, so that the 114 GB can
be fetched and converted a shard at a time) to `part-<index>.safetensors`, unquantized:
`model.language_model.*` to `language_model.model.*`, `lm_head` to `language_model.lm_head`,
`ngram_embedding.shard_<n>` to `ngram_embedding.shards.<n>`, an expert layer's `gate_up_proj`
split in half along its rows into `switch_mlp.gate_proj` and `switch_mlp.up_proj`, its
`down_proj` to `switch_mlp.down_proj`, and a convolution's weight from [channels, 1, width] to
[channels, width, 1]. The vision tower and the proposal head are left out: they are not scored.
`finish`: the index of the parts, and the configuration and the tokenizer of a quantized
checkpoint of the model in this layout, its quantization taken out.
`table`: a quantized checkpoint with the n-gram table of `finish`'s directory in place of its own,
in a new directory of links (the arrays of a file that holds both are written again): how much of
the divergence the table's quantization makes.
"""
import glob
import json
import os
import re
import shutil
import sys

TABLE = ".ngram_embedding.shards."


def convert(source, out, index):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    converted = {}
    for key, value in mx.load(source).items():
        if key.startswith(("mtp.", "model.visual", "model.language_model.visual")):
            continue
        if key.startswith("model.language_model."):
            key = "language_model.model." + key[len("model.language_model.") :]
        elif key.startswith("lm_head"):
            key = "language_model." + key
        else:
            raise SystemExit(f"{source}: an array {key} of no known part")
        key = re.sub(r"\.ngram_embedding\.shard_(\d+)(?=\.)", r".ngram_embedding.shards.\1", key)
        if key.endswith(".mlp.experts.gate_up_proj"):
            gate, up = mx.split(value, 2, axis=-2)
            stem = key[: -len("experts.gate_up_proj")]
            converted[stem + "switch_mlp.gate_proj.weight"] = mx.contiguous(gate)
            converted[stem + "switch_mlp.up_proj.weight"] = mx.contiguous(up)
            continue
        if key.endswith(".mlp.experts.down_proj"):
            key = key[: -len("experts.down_proj")] + "switch_mlp.down_proj.weight"
        elif "conv1d.weight" in key and value.shape[-1] != 1:
            value = mx.contiguous(value.moveaxis(2, 1))
        converted[key] = value
    name = f"part-{int(index):05d}.safetensors"
    if converted:
        mx.save_safetensors(os.path.join(out, name), converted, metadata={"format": "mlx"})
    with open(os.path.join(out, f"part-{int(index):05d}.keys.json"), "w") as f:
        json.dump({key: name for key in converted}, f)


def finish(out, quantized):
    weights = {}
    for path in sorted(glob.glob(os.path.join(out, "part-*.keys.json"))):
        with open(path) as f:
            weights.update(json.load(f))
    total = sum(os.path.getsize(os.path.join(out, name)) for name in set(weights.values()))
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(weights.items()))}, f, indent=1)
    with open(os.path.join(quantized, "config.json")) as f:
        config = json.load(f)
    for key in ("quantization", "quantization_config"):
        config.pop(key, None)
        config.get("text_config", {}).pop(key, None)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    kept = ("tokenizer_config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json")
    for name in os.listdir(quantized):
        if name.endswith((".py", ".model")) or name in kept:
            shutil.copy(os.path.join(quantized, name), os.path.join(out, name))
    for path in glob.glob(os.path.join(out, "part-*.keys.json")):
        os.remove(path)
    print(f"{len(weights)} arrays, {total / 1e9:.2f} GB")


def table(quantized, plain, out):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    quantized, plain = os.path.abspath(quantized), os.path.abspath(plain)
    os.makedirs(out)

    def files(directory):
        with open(os.path.join(directory, "model.safetensors.index.json")) as f:
            weights = json.load(f)["weight_map"]
        by_file = {}
        for key, name in weights.items():
            by_file.setdefault(name, []).append(key)
        return by_file

    # the quantized checkpoint's arrays but its table's, then the table of the other
    for keep_table, directory, prefix in ((False, quantized, "rest-"), (True, plain, "table-")):
        for name, keys in sorted(files(directory).items()):
            wanted = [key for key in keys if (TABLE in key) == keep_table]
            if len(wanted) == len(keys):
                os.symlink(os.path.join(directory, name), os.path.join(out, name))
            elif wanted:
                arrays = mx.load(os.path.join(directory, name))
                kept = {key: value for key, value in arrays.items() if (TABLE in key) == keep_table}
                mx.save_safetensors(os.path.join(out, prefix + name), kept, metadata={"format": "mlx"})
    for name in os.listdir(quantized):
        path = os.path.join(quantized, name)
        if not name.endswith(".safetensors") and name != "model.safetensors.index.json" and os.path.isfile(path):
            os.symlink(path, os.path.join(out, name))


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    commands = {"convert": convert, "finish": finish, "table": table}
    if command not in commands:
        raise SystemExit(__doc__)
    commands[command](*args)
