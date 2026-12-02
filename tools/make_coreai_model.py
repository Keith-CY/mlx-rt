#!/usr/bin/env python3
"""Makes the Core AI models the tests and the measurements of mlx_rt::coreai run.

    python3 -m venv ca && ca/bin/pip install coreai-core==1.0.0 numpy==2.5.5
    ca/bin/python tools/make_coreai_model.py <directory> [--encoder] [--check]

It writes, with coreai-core's graph builder (no PyTorch), Core AI models for macOS 27:

- <directory>/tiny.aimodel, for the tests (crates/mlx-rt/tests/coreai.rs), the same model as
  tools/make_coreml_model.py's tiny.mlpackage, with a state besides. Two functions:
    main        inputs   g  Float32 [1, 4]
                         x  Float16 [1, 4, 64]
                outputs  s  Float32 [1, 4]      = sum(y, last axis) * g
                         y  Float16 [1, 4, 64]  = relu(x W^T + b)
    accumulate  the same, and a state  acc  Float32 [1, 4], to which s is added in place
  W[o][i] = ((7 o + 3 i) mod 17 - 8) / 64 and b[o] = ((5 o) mod 11 - 5) / 16, so the tests compute
  the reference from the same formulas and need no file of values.

- with --encoder, <directory>/encoder.aimodel, for the measurements (examples/coreai_bench.rs):
  the encoder of tools/make_coreml_model.py --encoder, with the same weights (the same seed and
  draws): 12 blocks of 1x1 convolutions 512 -> 2048 -> 512 with GELU (tanh) and a residual, on
  Float16 [1, 512, 1, 128], input "features", output "hidden".

With --check, it runs tiny.aimodel with coreai-core's own runtime (on the CPU) and compares the
values with the formulas, as a check of the model before the tests use it.

The tests take the path of tiny.aimodel from MLX_RT_COREAI_TEST_MODEL. CI makes it in a step
before the tests, so no binary model is kept in the repository.

coreai-core 1.0.0 builds a graph with states only through its lower-level dialect: a state is a
graph argument of handle type, read and written with tokens, and the graph returns one token per
state (named after it, with "_token"). That is what `accumulate` does.
"""
import argparse
import asyncio
import importlib.metadata
import pathlib
import shutil
import sys

import coreai.authoring  # noqa: F401  (imported before the dialect, which depends on it)
import numpy as np
from coreai.authoring import AIProgram, Module, TensorSpec
from coreai._compiler.dialects import coreai as ops
from coreai._compiler.dialects.coreai import GraphOp, HandleType, OutputOp, TokenType

PINNED = "1.0.0"


def tiny_weights():
    o = np.arange(64)[:, None]
    i = np.arange(64)[None, :]
    weight = (((7 * o + 3 * i) % 17) - 8) / 64.0
    bias = (((5 * np.arange(64)) % 11) - 5) / 16.0
    return weight.astype(np.float16), bias.astype(np.float16)


def tensor(shape, dtype):
    return TensorSpec(list(shape), dtype)._to_mlir_type()


def tiny_body(g, x):
    weight, bias = tiny_weights()
    y = ops.broadcasting_batch_matmul(x, np.ascontiguousarray(weight.T)[None])
    y = ops.broadcasting_add(y, bias[None, None])
    y = ops.relu(y)
    s = ops.reduce_sum(y, np.array([2], dtype=np.int32))
    s = ops.reshape(s, np.array([1, 4], dtype=np.int32))
    s = ops.cast(s, np.float32)
    s = ops.broadcasting_mul(s, g)
    return s, y


def tiny(path):
    module = Module.create()
    with module:
        g_type = tensor([1, 4], np.float32)
        x_type = tensor([1, 4, 64], np.float16)
        main = GraphOp("main", input_types=[g_type, x_type], result_types=[g_type, x_type],
                       input_names=["g", "x"], result_names=["s", "y"])
        with main.block:
            g, x = main.arguments
            OutputOp(list(tiny_body(g, x)))
        accumulate = GraphOp(
            "accumulate",
            input_types=[HandleType.get(g_type), g_type, x_type],
            result_types=[g_type, x_type, TokenType.get()],
            input_names=["acc", "g", "x"],
            result_names=["s", "y", "acc_token"],
        )
        with accumulate.block:
            acc, g, x = accumulate.arguments
            s, y = tiny_body(g, x)
            token = ops.create_token()
            old, token = ops.read_handle(acc, token)
            token = ops.write_handle(acc, ops.broadcasting_add(old, s), token)
            OutputOp([s, y, token])
    module.verify()
    save(module, path)


def encoder(path, blocks=12, channels=512, hidden=2048, length=128):
    # the draws of tools/make_coreml_model.py's encoder, in the same order
    rng = np.random.default_rng(6)

    def conv_weight(out, into):
        return (rng.standard_normal((out, into, 1, 1)) / np.sqrt(into)).astype(np.float16)

    weights = [(conv_weight(hidden, channels), conv_weight(channels, hidden)) for _ in range(blocks)]
    one = np.array([1, 1], dtype=np.int32)
    module = Module.create()
    with module:
        features_type = tensor([1, channels, 1, length], np.float16)
        graph = GraphOp("main", input_types=[features_type], result_types=[features_type],
                        input_names=["features"], result_names=["hidden"])
        with graph.block:
            (h,) = graph.arguments
            for up, down in weights:
                t = ops.conv2d(h, up, one, one, np.array(1, dtype=np.int32))
                t = ops.gelu(t, approximate="tanh")
                t = ops.conv2d(t, down, one, one, np.array(1, dtype=np.int32))
                h = ops.add(h, t)
            OutputOp([h])
    module.verify()
    save(module, path)


def save(module, path):
    shutil.rmtree(path, ignore_errors=True)
    AIProgram(module).save_asset(path)
    print(f"wrote {path}")


def reference(x, g):
    weight, bias = tiny_weights()
    y = np.maximum(x.astype(np.float64) @ weight.astype(np.float64).T + bias.astype(np.float64), 0)
    return y.sum(-1) * g, y


async def check(path):
    from coreai.authoring import AIModelAsset
    from coreai.runtime import NDArray

    x = np.array([((13 * k) % 23 - 11) / 16 for k in range(256)], dtype=np.float16).reshape(1, 4, 64)
    g = np.array([[0.5, 1.0, -1.0, 2.0]], dtype=np.float32)
    want_s, want_y = reference(x, g)
    asset = AIModelAsset.load(path)
    async with asset.executable() as model:
        for name in ["main", "accumulate"]:
            function = model.load_function(name)
            print(function)
            acc = NDArray(np.ones((1, 4), np.float32))
            state = {"acc": acc} if name == "accumulate" else None
            outputs = await function({"x": NDArray(x), "g": NDArray(g)}, state=state)
            y = outputs["y"].numpy()
            s = outputs["s"].numpy()
            assert np.abs(y - want_y).max() <= 0.02, np.abs(y - want_y).max()
            assert np.allclose(s, want_s, atol=0.25, rtol=1e-2), (s, want_s)
            if state:
                assert np.allclose(acc.numpy(), 1 + want_s, atol=0.25, rtol=1e-2), (acc.numpy(), want_s)
    print(f"checked {path} with coreai-core's runtime")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--encoder", action="store_true", help="also make the encoder of the measurements")
    parser.add_argument("--check", action="store_true", help="run tiny.aimodel with coreai-core's runtime")
    args = parser.parse_args()
    version = importlib.metadata.version("coreai-core")
    if version != PINNED:
        print(f"coreai-core {version} is not the pinned {PINNED}", file=sys.stderr)
        sys.exit(1)
    args.directory.mkdir(parents=True, exist_ok=True)
    tiny(args.directory / "tiny.aimodel")
    if args.encoder:
        encoder(args.directory / "encoder.aimodel")
    if args.check:
        asyncio.run(check(args.directory / "tiny.aimodel"))


if __name__ == "__main__":
    main()
