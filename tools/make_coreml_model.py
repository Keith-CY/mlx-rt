#!/usr/bin/env python3
"""Makes the Core ML models the tests and the measurements of mlx_rt::coreml run.

    python -m venv cm && cm/bin/pip install coremltools==8.3.0 numpy==1.26.4
    cm/bin/python tools/make_coreml_model.py <directory> [--encoder]

It writes, with coremltools' MIL builder (no PyTorch), ML programs for macOS 14:

- <directory>/tiny.mlpackage, for the tests (crates/mlx-rt/tests/coreml.rs):
    inputs   x  Float16 [1, 4, 64]
             g  Float32 [1, 4]
    outputs  y  Float16 [1, 4, 64]  = relu(x W^T + b)
             s  Float32 [1, 4]      = sum(y, last axis) * g
  W[o][i] = ((7 o + 3 i) mod 17 - 8) / 64 and b[o] = ((5 o) mod 11 - 5) / 16, so the tests compute
  the reference from the same formulas with MLX and need no file of values. The last axis is 64 so
  that a Float16 pixel buffer of this shape has no row padding.

- with --encoder, <directory>/encoder.mlpackage, for the measurements (examples/coreml_bench.rs):
  an encoder-shaped stack of 12 blocks, each 1x1 convolutions 512 -> 2048 -> 512 with GELU and a
  residual, on Float16 [1, 512, 1, 128] (batch, channels, 1, sequence: the layout Apple's
  "Deploying Transformers on the Apple Neural Engine" recommends), input "features", output
  "hidden". Its weights are random with a fixed seed.

The tests take the path of tiny.mlpackage from MLX_RT_COREML_TEST_MODEL. CI makes it in a step
before the tests, so no binary model is kept in the repository.
"""
import argparse
import pathlib
import sys

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

PINNED = "8.3.0"
TARGET = ct.target.macOS14


def tiny_weights():
    o = np.arange(64)[:, None]
    i = np.arange(64)[None, :]
    weight = (((7 * o + 3 * i) % 17) - 8) / 64.0
    bias = (((5 * np.arange(64)) % 11) - 5) / 16.0
    return weight.astype(np.float16), bias.astype(np.float16)


def tiny():
    weight, bias = tiny_weights()

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 4), dtype=types.fp32), mb.TensorSpec(shape=(1, 4, 64), dtype=types.fp16)],
        opset_version=TARGET,
    )
    def program(g, x):
        y = mb.linear(x=x, weight=weight, bias=bias)
        y = mb.relu(x=y, name="y")
        s = mb.reduce_sum(x=y, axes=[-1], keep_dims=False)
        s = mb.cast(x=s, dtype="fp32")
        s = mb.mul(x=s, y=g, name="s")
        return y, s

    return program


def encoder(blocks=12, channels=512, hidden=2048, length=128):
    rng = np.random.default_rng(6)

    def conv_weight(out, into):
        return (rng.standard_normal((out, into, 1, 1)) / np.sqrt(into)).astype(np.float16)

    weights = [(conv_weight(hidden, channels), conv_weight(channels, hidden)) for _ in range(blocks)]

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, channels, 1, length), dtype=types.fp16)], opset_version=TARGET)
    def program(features):
        h = features
        for n, (up, down) in enumerate(weights):
            t = mb.conv(x=h, weight=up, pad_type="valid")
            t = mb.gelu(x=t, mode="TANH_APPROXIMATION")
            t = mb.conv(x=t, weight=down, pad_type="valid")
            named = {"name": "hidden"} if n == blocks - 1 else {}
            h = mb.add(x=h, y=t, **named)
        return h

    return program


def save(program, path):
    model = ct.convert(
        program,
        convert_to="mlprogram",
        minimum_deployment_target=TARGET,
        compute_precision=ct.precision.FLOAT32,
    )
    model.save(str(path))
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--encoder", action="store_true", help="also make the encoder of the measurements")
    args = parser.parse_args()
    if ct.__version__ != PINNED:
        print(f"coremltools {ct.__version__} is not the pinned {PINNED}", file=sys.stderr)
        sys.exit(1)
    args.directory.mkdir(parents=True, exist_ok=True)
    save(tiny(), args.directory / "tiny.mlpackage")
    if args.encoder:
        save(encoder(), args.directory / "encoder.mlpackage")


if __name__ == "__main__":
    main()
