#!/usr/bin/env python3
"""Random low-rank adapters for a checkpoint, in mlx-lm's layout: for the measurements of
docs/bench.md ("Adapters"), which need adapters of chosen ranks and none that was trained.

    make_adapters.py --model <checkpoint directory> --out <directory> --rank 16 [--count 8]
                     [--num-layers 16] [--keys self_attn.q_proj,mlp.down_proj] [--scale 20]
                     [--dora] [--seed 0] [--b-std 0.001]

Writes `<out>/r<rank>-<i>/adapters.safetensors` and `adapter_config.json` for i below --count, as
`mlx_lm.lora` writes them: `<layer>.lora_a` of `[inputs, rank]` and `<layer>.lora_b` of
`[rank, outputs]` in float32 (with --dora, `<layer>.m` of `[outputs]` too), for every linear layer
of the model's last --num-layers blocks (all of them by default), or for those whose names end
with one of --keys. The shapes are read from the headers of the checkpoint's `.safetensors`
files; no weight is read, and MLX is not needed (only numpy).

`lora_a` is drawn as mlx-lm starts it (uniform within 1/sqrt(inputs)); `lora_b`, which training
starts at zero, is drawn small (normal, --b-std), so that the model's answers move a little: what
a forward pass costs does not depend on the values. The magnitudes of --dora are drawn around 1;
they are not the norms of the weights that training starts from, so a model with such an adapter
answers nonsense, at the cost of a real one.
"""

import argparse
import json
import pathlib
import re
import struct

import numpy


def headers(model):
    """Name, element type and shape of every array of the checkpoint."""
    found = {}
    for file in sorted(pathlib.Path(model).glob("*.safetensors")):
        with open(file, "rb") as handle:
            (length,) = struct.unpack("<Q", handle.read(8))
            for name, entry in json.loads(handle.read(length)).items():
                if name != "__metadata__":
                    found[name] = (entry["dtype"], entry["shape"])
    return found


def linear_layers(model):
    """(block index, path, inputs, outputs) of every linear layer inside the model's blocks."""
    config = json.loads((pathlib.Path(model) / "config.json").read_text())
    quantization = config.get("quantization") or {}
    arrays = headers(model)
    layers = []
    for name, (dtype, shape) in arrays.items():
        match = re.fullmatch(r"(.*\blayers\.(\d+)\..*)\.weight", name)
        if not match or len(shape) != 2:
            continue
        path, block = match.group(1), int(match.group(2))
        outputs, inputs = shape
        if f"{path}.scales" in arrays:
            # packed: [outputs, inputs * bits / 32] of uint32
            own = quantization.get(path)
            bits = (own if isinstance(own, dict) else quantization).get("bits")
            if dtype != "U32" or not bits:
                raise SystemExit(f"{name}: packed weights of {dtype}, and config.json says {bits} bits")
            inputs = inputs * 32 // bits
        layers.append((block, path, inputs, outputs))
    if not layers:
        raise SystemExit(f"{model}: no linear layers under `layers.<index>.`")
    return sorted(layers)


def save(path, arrays):
    """A .safetensors file of float32 arrays."""
    header, offset = {"__metadata__": {"format": "mlx"}}, 0
    for name, array in arrays.items():
        size = array.size * 4
        header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [offset, offset + size]}
        offset += size
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(text)))
        handle.write(text)
        for array in arrays.values():
            handle.write(numpy.ascontiguousarray(array, dtype="<f4").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--num-layers", type=int, help="the last blocks; all of them by default")
    parser.add_argument("--keys", help="comma-separated ends of the layers' names; all linear layers by default")
    parser.add_argument("--scale", type=float, default=20.0)
    parser.add_argument("--dora", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--b-std", type=float, default=0.001, help="the standard deviation of lora_b")
    args = parser.parse_args()

    layers = linear_layers(args.model)
    blocks = sorted({block for block, *_ in layers})
    kept = set(blocks[-args.num_layers :] if args.num_layers else blocks)
    keys = args.keys.split(",") if args.keys else None
    layers = [
        layer for layer in layers if layer[0] in kept and (keys is None or any(layer[1].endswith(key) for key in keys))
    ]
    if not layers:
        raise SystemExit("no layer is named by --keys")
    parameters = {"rank": args.rank, "scale": args.scale, "dropout": 0.0}
    if keys:
        parameters["keys"] = keys
    config = {"fine_tune_type": "dora" if args.dora else "lora", "num_layers": len(kept), "lora_parameters": parameters}
    for index in range(args.count):
        rng = numpy.random.default_rng([args.seed, args.rank, index])
        arrays = {}
        for _, path, inputs, outputs in layers:
            bound = 1 / inputs**0.5
            arrays[f"{path}.lora_a"] = rng.uniform(-bound, bound, (inputs, args.rank)).astype("<f4")
            arrays[f"{path}.lora_b"] = (args.b_std * rng.standard_normal((args.rank, outputs))).astype("<f4")
            if args.dora:
                arrays[f"{path}.m"] = (1 + 0.05 * rng.standard_normal(outputs)).astype("<f4")
        target = pathlib.Path(args.out) / f"r{args.rank}-{index}"
        target.mkdir(parents=True, exist_ok=True)
        save(target / "adapters.safetensors", arrays)
        (target / "adapter_config.json").write_text(json.dumps(config, indent=4) + "\n")
        size = sum(array.size * 4 for array in arrays.values())
        print(f"{target}: {len(layers)} layers, {size / (1 << 20):.1f} MiB")


if __name__ == "__main__":
    main()
