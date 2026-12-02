#!/usr/bin/env python3
"""Writes the reference outputs the parity tests compare against.

Run it with the Python MLX of the version pinned in vendor/mlx:

    python -m venv ref && ref/bin/pip install mlx==0.32.5 numpy
    ref/bin/python tools/make_reference.py

It writes two files per group of cases to crates/mlx-rt/tests/reference/:

- <group>.safetensors: the inputs and the output of every case, named `<case>.<role>`.
- <group>.json: the cases, each with its operation, element type and parameters.

The groups: `reference` (the transformer pieces: tests/parity.rs) and `kernels` (custom Metal
kernels: tests/kernel.rs). Every random input comes from a fixed key, counted from 1 in each
group, so a second run writes the same values and a new group leaves the others as they were.
"""
import json
import math
import pathlib
import sys

import mlx.core as mx

PINNED = "0.32.5"
OUT = pathlib.Path(__file__).resolve().parent.parent / "crates/mlx-rt/tests/reference"

arrays = {}
cases = []
seeds = iter(range(1, 1000))


def normal(shape, dtype=mx.float32):
    return mx.random.normal(shape, key=mx.random.key(next(seeds))).astype(dtype)


def uniform(shape, dtype=mx.float32):
    """Values between -1 and 1."""
    return mx.random.uniform(-1.0, 1.0, shape, key=mx.random.key(next(seeds))).astype(dtype)


def case(name, op, dtype, params, **roles):
    """Records one case; `roles` are its arrays, the result under `output`."""
    for role, array in roles.items():
        arrays[f"{name}.{role}"] = array
    cases.append({"name": name, "op": op, "dtype": dtype, "params": params})


def attention():
    # one batch, two heads, six positions, eight features
    shape = (1, 2, 6, 8)
    scale = 1.0 / math.sqrt(shape[-1])
    for name, dtype in (("float32", mx.float32), ("float16", mx.float16)):
        q, k, v = uniform(shape, dtype), uniform(shape, dtype), uniform(shape, dtype)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        case(f"attention_causal_{name}", "attention", name, {"scale": scale, "mask": "causal"},
             queries=q, keys=k, values=v, output=out)

        # true where a query may look: a random pattern in which every query sees itself
        seen = mx.random.bernoulli(0.6, (6, 6), key=mx.random.key(next(seeds)))
        seen = mx.logical_or(seen, mx.eye(6).astype(mx.bool_))
        q, k, v = uniform(shape, dtype), uniform(shape, dtype), uniform(shape, dtype)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=seen)
        case(f"attention_bool_mask_{name}", "attention", name, {"scale": scale, "mask": "array"},
             queries=q, keys=k, values=v, mask=seen, output=out)

        # numbers added to the scores, one row of them per head
        added = uniform((2, 6, 6), dtype) * 4
        q, k, v = uniform(shape, dtype), uniform(shape, dtype), uniform(shape, dtype)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=added)
        case(f"attention_added_mask_{name}", "attention", name, {"scale": scale, "mask": "array"},
             queries=q, keys=k, values=v, mask=added, output=out)


def norms():
    for name, dtype in (("float32", mx.float32), ("float16", mx.float16)):
        x, weight = normal((2, 5, 16), dtype), uniform((16,), dtype)
        case(f"rms_norm_{name}", "rms_norm", name, {"eps": 1e-5},
             x=x, weight=weight, output=mx.fast.rms_norm(x, weight, 1e-5))
        x, weight, bias = normal((2, 5, 16), dtype), uniform((16,), dtype), uniform((16,), dtype)
        case(f"layer_norm_{name}", "layer_norm", name, {"eps": 1e-5},
             x=x, weight=weight, bias=bias, output=mx.fast.layer_norm(x, weight, bias, 1e-5))


def rope():
    # two heads, five positions, eight features
    settings = [
        ("rope_offset_0", False, 10000.0, 1.0, 0),
        ("rope_offset_3", False, 10000.0, 1.0, 3),
        ("rope_offset_100", False, 10000.0, 1.0, 100),
        ("rope_traditional_offset_7", True, 10000.0, 1.0, 7),
        ("rope_base_500_scale_half_offset_2", False, 500.0, 0.5, 2),
    ]
    for name, traditional, base, scale, offset in settings:
        x = normal((1, 2, 5, 8))
        out = mx.fast.rope(x, 8, traditional=traditional, base=base, scale=scale, offset=offset)
        params = {"dims": 8, "traditional": traditional, "base": base, "scale": scale, "offset": offset}
        case(name, "rope", "float32", params, x=x, output=out)
    x = normal((1, 2, 5, 8), mx.float16)
    out = mx.fast.rope(x, 8, traditional=False, base=10000.0, scale=1.0, offset=3)
    params = {"dims": 8, "traditional": False, "base": 10000.0, "scale": 1.0, "offset": 3}
    case("rope_offset_3_float16", "rope", "float16", params, x=x, output=out)


def softmax():
    for name, dtype in (("float32", mx.float32), ("float16", mx.float16)):
        x = normal((3, 4, 10), dtype) * 3
        case(f"softmax_{name}", "softmax", name, {"axis": -1}, x=x, output=mx.softmax(x, axis=-1))
    x = normal((3, 4, 10)) * 3
    case("softmax_axis_1", "softmax", "float32", {"axis": 1}, x=x, output=mx.softmax(x, axis=1))


def quantized():
    for bits in (4, 8):
        # a linear layer from 128 features to 6
        w, x = normal((6, 128)), normal((3, 128))
        packed, scales, biases = mx.quantize(w, group_size=64, bits=bits)
        unpacked = mx.dequantize(packed, scales, biases, group_size=64, bits=bits)
        out = mx.quantized_matmul(x, packed, scales, biases, transpose=True, group_size=64, bits=bits)
        case(f"quantized_matmul_{bits}_bit", "quantized_matmul", "float32",
             {"group_size": 64, "bits": bits, "transpose": True},
             w=w, x=x, packed=packed, scales=scales, biases=biases, unpacked=unpacked, output=out)


def gated_delta():
    # five positions, two key heads of 64 features, four value heads of 16: sizes the Metal kernel
    # takes. Queries and keys have a length near one, as a model's normalized ones do.
    q, k = normal((1, 5, 2, 64)) / 8, normal((1, 5, 2, 64)) / 8
    v = normal((1, 5, 4, 16))
    gates = (uniform((1, 5, 4)) + 3) / 4
    beta = (uniform((1, 5, 4)) + 1) / 2
    state = normal((1, 4, 16, 64)) / 2
    out, memory = mx.fast.gated_delta_update(q, k, v, gates, beta, state)
    case("gated_delta_float32", "gated_delta", "float32", {},
         q=q, k=k, v=v, gates=gates, beta=beta, state=state, output=out, memory=memory)


def metal_kernels():
    """Custom Metal kernels, after MLX's own tests of `metal_kernel` (python/tests/test_fast.py).
    Each case names its kernel in `params["kernel"]`; the Rust test has the same sources."""
    copy = mx.fast.metal_kernel(
        name="copy", input_names=["a"], output_names=["out1"],
        source="uint elem = thread_position_in_grid.x; out1[elem] = a[elem];")
    a = normal((2, 2))
    out = copy(inputs=[a], grid=(4, 1, 1), threadgroup=(2, 1, 1),
               output_shapes=[(2, 2)], output_dtypes=[mx.float32])
    case("kernel_copy", "metal_kernel", "float32", {"kernel": "copy"}, a=a, output=out[0])

    # inputs of three element types, a scalar, and template arguments of the three kinds
    args = mx.fast.metal_kernel(
        name="args", input_names=["a", "b", "c", "d"], output_names=["out1", "out2"],
        source="""
            uint elem = thread_position_in_grid.x;
            T tmp = a[0];
            if (e) {
                out1[elem] = a[1] + b[2] + c[3] + d + f + tmp;
            } else {
                out1[elem] = 1;
            }
            out2[elem] = a[1] + b[2] + c[1] - d;
        """)
    a, c = normal((3, 6)), normal((2, 2)).astype(mx.bfloat16)
    b, d = mx.array([3, 4, 5], dtype=mx.int32), mx.array(7.25)
    for e in (True, False):
        out = args(inputs=[a, b, c, d], template=[("e", e), ("f", 3), ("T", mx.float16)],
                   grid=(6, 1, 1), threadgroup=(2, 1, 1),
                   output_shapes=[(3, 2), (3, 2)], output_dtypes=[mx.float32, mx.int32])
        case(f"kernel_args_{'on' if e else 'off'}", "metal_kernel", "float32", {"kernel": "args", "e": e},
             a=a, b=b, c=c, d=d, output=out[0], output2=out[1])

    # a transposed input, read in place through its strides or copied first
    strided = """
        uint elem = thread_position_in_grid.x;
        uint loc = elem_to_loc(elem, inp_shape, inp_strides, inp_ndim);
        T tmp = inp[loc];
        out[elem] = metal::precise::exp(tmp) * threads_per_simdgroup;
    """
    contiguous = """
        uint elem = thread_position_in_grid.x;
        T tmp = inp[elem];
        out[elem] = metal::precise::exp(tmp) * threads_per_simdgroup;
    """
    x = normal((6, 4))
    for row_contiguous in (True, False):
        kernel = mx.fast.metal_kernel(
            name=f"strides_{'copied' if row_contiguous else 'in_place'}", input_names=["inp"],
            output_names=["out"], source=contiguous if row_contiguous else strided,
            ensure_row_contiguous=row_contiguous)
        out = kernel(inputs=[x.T], template=[("T", mx.float32)], grid=(24, 1, 1), threadgroup=(256, 1, 1),
                     output_shapes=[(4, 6)], output_dtypes=[mx.float32])
        case(f"kernel_strides_{'copied' if row_contiguous else 'in_place'}", "metal_kernel", "float32",
             {"kernel": "strides", "row_contiguous": row_contiguous}, x=x, output=out[0])

    # a helper function in the header
    helper = mx.fast.metal_kernel(
        name="helper", input_names=["a"], output_names=["out1"],
        header="template <typename T> T do_exp(T x) { return metal::precise::exp(x); }",
        source="uint elem = thread_position_in_grid.x; out1[elem] = do_exp(a[elem]);")
    a = normal((2, 2))
    out = helper(inputs=[a], grid=(4, 1, 1), threadgroup=(2, 1, 1),
                 output_shapes=[(2, 2)], output_dtypes=[mx.float32])
    case("kernel_helper", "metal_kernel", "float32", {"kernel": "helper"}, a=a, output=out[0])

    # threads adding to the same elements of an atomic output that starts at init_value
    histogram = mx.fast.metal_kernel(
        name="histogram", input_names=["bins"], output_names=["counts"], atomic_outputs=True,
        source="""
            uint elem = thread_position_in_grid.x;
            atomic_fetch_add_explicit(&counts[bins[elem]], 1.0f, memory_order_relaxed);
        """)
    bins = mx.random.randint(0, 8, (100,), key=mx.random.key(next(seeds))).astype(mx.int32)
    out = histogram(inputs=[bins], grid=(100, 1, 1), threadgroup=(32, 1, 1),
                    output_shapes=[(8,)], output_dtypes=[mx.float32], init_value=2.0)
    case("kernel_histogram", "metal_kernel", "float32", {"kernel": "histogram", "init_value": 2.0},
         bins=bins, output=out[0])

    # a kernel as one operation of a compiled function
    @mx.compile
    def doubled_plus_one(x):
        y = copy(inputs=[x * 2], grid=(4, 1, 1), threadgroup=(2, 1, 1),
                 output_shapes=[(2, 2)], output_dtypes=[mx.float32])[0]
        return y + 1

    x = normal((2, 2))
    case("kernel_compiled", "metal_kernel", "float32", {"kernel": "compiled"}, x=x, output=doubled_plus_one(x))


GROUPS = {
    "reference": [attention, norms, rope, softmax, quantized, gated_delta],
    "kernels": [metal_kernels],
}


def main():
    global seeds
    version = mx.__version__
    if version != PINNED:
        print(f"warning: this is MLX {version}, the pinned core is {PINNED}", file=sys.stderr)
    OUT.mkdir(parents=True, exist_ok=True)
    for group, makers in GROUPS.items():
        arrays.clear()
        cases.clear()
        seeds = iter(range(1, 1000))
        for make in makers:
            make()
        mx.eval(list(arrays.values()))
        mx.save_safetensors(str(OUT / f"{group}.safetensors"), arrays, {"mlx_version": version})
        listing = {"mlx_version": version, "cases": cases}
        (OUT / f"{group}.json").write_text(json.dumps(listing, indent=2) + "\n")
        print(f"{group}: {len(cases)} cases, {len(arrays)} arrays, MLX {version}")


if __name__ == "__main__":
    main()
