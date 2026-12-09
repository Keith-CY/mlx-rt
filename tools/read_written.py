#!/usr/bin/env python3
"""Reads back, with Python MLX and NumPy, the files the tests of this library wrote.

The tests that write files (tests/files.rs, tests/export.rs and the unit tests of src/io.rs) leave
them in the directory the environment variable MLX_RT_WRITTEN_DIR names, when it names one:

    mkdir written
    MLX_RT_WRITTEN_DIR=$PWD/written cargo test -p mlx-rt --features npz-deflate \
        --lib --test files --test export
    ref/bin/python tools/read_written.py written

Run it with the Python MLX of the version pinned in vendor/mlx (see tools/make_reference.py). It
compares what Python reads from each file with the reference the test wrote it from
(crates/mlx-rt/tests/reference/), calls the exported functions and compares their results with
what Python computed for the same functions, and fails on the first difference or missing file.
A file written without the `npz-deflate` feature is not there; `--without-deflate` leaves the
compressed archive out.
"""
import pathlib
import sys
import zipfile

import mlx.core as mx
import numpy as np

REFERENCE = pathlib.Path(__file__).resolve().parent.parent / "crates/mlx-rt/tests/reference"
checked = []


def same(name, got, expected):
    """Requires two arrays to have one shape, one element type and the same values."""
    got, expected = mx.array(got), mx.array(expected)
    assert got.shape == expected.shape, (name, got.shape, expected.shape)
    assert got.dtype == expected.dtype, (name, got.dtype, expected.dtype)
    # bfloat16 has no NumPy type: compared as float32, which holds every one of its values
    wide = [a.astype(mx.float32) if a.dtype == mx.bfloat16 else a for a in (got, expected)]
    assert np.array_equal(np.array(wide[0]), np.array(wide[1])), name


def close(name, got, expected, tolerance):
    assert got.shape == expected.shape and got.dtype == expected.dtype, name
    worst = mx.abs(got - expected).max().item() if got.size else 0.0
    assert worst <= tolerance, (name, worst)
    return worst


def archive(path, expected, numpy_reads=True):
    """An .npz file: sound as a zip archive, and holding `expected` for NumPy and for MLX."""
    with zipfile.ZipFile(path) as zipped:
        assert zipped.testzip() is None, path
        assert sorted(zipped.namelist()) == sorted(f"{name}.npy" for name in expected), zipped.namelist()
    by_mlx = mx.load(str(path))
    assert sorted(by_mlx) == sorted(expected), (path, sorted(by_mlx))
    for name, value in expected.items():
        same(f"{path.name}: {name} (mx.load)", by_mlx[name], value)
    if numpy_reads:
        with np.load(path) as by_numpy:
            assert sorted(by_numpy.files) == sorted(expected), (path, by_numpy.files)
            for name, value in expected.items():
                same(f"{path.name}: {name} (np.load)", by_numpy[name], value)
    checked.append(f"{path.name}: {len(expected)} arrays")


def functions(path, cases, arrays, named=False):
    """An exported function against the reference cases of its Python twin."""
    function = mx.import_function(str(path))
    for case in cases:
        name = case["name"]
        keywords = {key: arrays[f"{name}.{key}"] for key in case["params"].get("named", [])}
        if named:
            keywords = {"scale": arrays[f"{name}.scale"]}
        positional = [arrays[f"{name}.x"]]
        if f"{name}.y" in arrays:
            positional.append(arrays[f"{name}.y"])
        outputs = function(*positional, **keywords)
        worst = close(f"{path.name}: {name}", outputs[0], arrays[f"{name}.output"], 1e-5)
        if f"{name}.index" in arrays:
            same(f"{path.name}: {name} index", outputs[1], arrays[f"{name}.index"])
        checked.append(f"{path.name}: {name} within {worst:.1e}")


def listing(group):
    import json
    cases = json.loads((REFERENCE / f"{group}.json").read_text())["cases"]
    return cases, mx.load(str(REFERENCE / f"{group}.safetensors"))


def main():
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(arguments) != 1:
        sys.exit(__doc__)
    written = pathlib.Path(arguments[0])
    print(f"MLX {mx.__version__}, NumPy {np.__version__}")

    # .npy from memory: the array of the file Python MLX wrote
    expected = mx.load(str(REFERENCE / "files/mlx_float32.npy"))
    same("float32.npy (mx.load)", mx.load(str(written / "float32.npy")), expected)
    same("float32.npy (np.load)", np.load(written / "float32.npy"), expected)
    checked.append("float32.npy")

    # safetensors from memory, and the archives: the arrays of the reference's archives
    cases, arrays = listing("files")
    weights = {case["params"]["key"]: arrays[f"{case['name']}.output"] for case in cases if case["op"] == "npz"}
    by_mlx, metadata = mx.load(str(written / "weights.safetensors"), return_metadata=True)
    assert sorted(by_mlx) == sorted(weights) and metadata == {"made": "by Python MLX"}, (sorted(by_mlx), metadata)
    for name, value in weights.items():
        same(f"weights.safetensors: {name}", by_mlx[name], value)
    checked.append(f"weights.safetensors: {len(weights)} arrays")
    archive(written / "weights.npz", weights)
    if "--without-deflate" not in sys.argv:
        archive(written / "weights_compressed.npz", weights)
    # the zip64 layout, forced (src/io.rs)
    archive(written / "zip64.npz",
            {"a": np.array([1, 2, 3], np.float32), "b/c": np.array([[7], [8]], np.int64)})
    # names outside ASCII, bfloat16 (which NumPy does not read), an array without elements
    x = mx.array([[1.0, 2.0], [3.0, 4.0]])
    archive(written / "mixed.npz",
            {"层/权重.weight": x.astype(mx.bfloat16), "blocks.0/mlp": (x @ x).T, "empty": mx.zeros((0, 3), mx.int32),
             ".scale": mx.array(2.5)}, numpy_reads=False)

    # exported functions: several traces, named inputs
    cases, arrays = listing("written")
    functions(written / "named_traces.mlxfn", [c for c in cases if c["op"] == "named_traces"], arrays)
    cases, arrays = listing("functions")
    functions(written / "two_traces.mlxfn", [c for c in cases if c["params"]["file"] == "two_traces.mlxfn"], arrays)
    functions(written / "keywords.mlxfn", [c for c in cases if c["op"] == "function_named"], arrays, named=True)

    for line in checked:
        print(f"ok | {line}")


if __name__ == "__main__":
    main()
