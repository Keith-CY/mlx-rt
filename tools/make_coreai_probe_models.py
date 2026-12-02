#!/usr/bin/env python3
"""Makes the Core AI models of tools/coreai_probe.swift.

    python3 -m venv ca && ca/bin/pip install coreai-core==1.0.0 numpy==2.5.5
    ca/bin/python tools/make_coreai_probe_models.py <directory>

It writes, with coreai-core's graph builder and the encoder of tools/make_coreai_model.py:

- sum16m.aimodel, sum256m.aimodel: input x Float16 [1, 512, 1, 16384] (16 MB) and
  [1, 2048, 1, 65536] (256 MB), output s Float16 [1, rows] = the sum of each row. Large inputs and
  a small output, so that a copy of the input shows in the time of an inference.
- scale256m.aimodel: input x Float16 [1, 2048, 1, 65536], output y = 2 x (256 MB each), for the
  copies of an output.
- big_encoder.aimodel: tools/make_coreai_model.py's encoder with 24 blocks, 1024 channels, a hidden
  width of 4096 and a length of 512 (384 MB of weights), for a long inference and the cost of
  specializing a large model.
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import make_coreai_model as base  # noqa: E402
import numpy as np  # noqa: E402
from coreai.authoring import Module  # noqa: E402
from coreai._compiler.dialects import coreai as ops  # noqa: E402
from coreai._compiler.dialects.coreai import GraphOp, OutputOp  # noqa: E402


def row_sums(path, rows, cols):
    module = Module.create()
    with module:
        x_type = base.tensor([1, rows, 1, cols], np.float16)
        s_type = base.tensor([1, rows], np.float16)
        graph = GraphOp("main", input_types=[x_type], result_types=[s_type], input_names=["x"], result_names=["s"])
        with graph.block:
            (x,) = graph.arguments
            s = ops.reduce_sum(x, np.array([2, 3], dtype=np.int32))
            OutputOp([ops.reshape(s, np.array([1, rows], dtype=np.int32))])
    module.verify()
    base.save(module, path)


def scale(path, rows, cols):
    module = Module.create()
    with module:
        x_type = base.tensor([1, rows, 1, cols], np.float16)
        graph = GraphOp("main", input_types=[x_type], result_types=[x_type], input_names=["x"], result_names=["y"])
        with graph.block:
            (x,) = graph.arguments
            OutputOp([ops.broadcasting_mul(x, np.full((1, 1, 1, 1), 2.0, dtype=np.float16))])
    module.verify()
    base.save(module, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=pathlib.Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    row_sums(args.directory / "sum16m.aimodel", 512, 16384)
    row_sums(args.directory / "sum256m.aimodel", 2048, 65536)
    scale(args.directory / "scale256m.aimodel", 2048, 65536)
    base.encoder(args.directory / "big_encoder.aimodel", blocks=24, channels=1024, hidden=4096, length=512)


if __name__ == "__main__":
    main()
