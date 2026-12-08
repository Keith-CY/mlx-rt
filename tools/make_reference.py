#!/usr/bin/env python3
"""Writes the reference outputs the parity tests compare against.

Run it with the Python MLX of the version pinned in vendor/mlx:

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-lm==0.32.2 numpy
    ref/bin/python tools/make_reference.py [group ...]

It writes two files per group of cases (all groups, or those named) to crates/mlx-rt/tests/reference/:

- <group>.safetensors: the inputs and the output of every case, named `<case>.<role>`.
- <group>.json: the cases, each with its operation, element type and parameters.

The groups: `reference` (the transformer pieces: tests/parity.rs), `kernels` (custom Metal
kernels: tests/kernel.rs) and `moe` (mixture-of-experts operations and a toy layer of mlx-lm's
`SwitchGLU`: tests/moe.rs) and `encoders` (convolutions, pooling, upsampling, activations,
normalizations, Fourier transforms and the other operations of vision and audio encoders, a ViT
block and an audio front end: tests/encoders.rs), `signal` (Fourier transforms over several axes and
short-time transforms: tests/signal.rs), `host` (half-precision, bfloat16 and complex values read
and written by the host: tests/host_types.rs), `linalg` (`mx.linalg` and the CPU stream:
tests/linalg.rs), `files` (`.npy` and `.npz` files, which it also writes, into
tests/reference/files/: tests/files.rs), `functions` (functions exported with `mx.export_function`,
there too: tests/export.rs). Every random input comes from a fixed key, counted from 1 in each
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


def moe():
    """The operations of a mixture-of-experts layer, and mlx-lm's SwitchGLU with random weights.

    The products are computed on the CPU. On the GPU, MLX's kernels depend on the GPU's generation
    and on how MLX was built: on an Apple M6 the kernels of the prebuilt wheel for a sorted
    gather_mm and for segmented_mm differ from the CPU by 1e-2 on sums of 32 products of values
    near one, where MLX built from source (as this library builds it) agrees with the CPU to 1e-5.
    """
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchGLU

    def randint(low, high, shape):
        return mx.random.randint(low, high, shape, key=mx.random.key(next(seeds))).astype(mx.uint32)

    # six tokens, two experts each, out of five matrices of 32 by 24
    a, b = normal((6, 1, 1, 32)), normal((5, 32, 24))
    rhs = randint(0, 5, (6, 2))
    cpu = mx.cpu
    case("gather_mm", "gather_mm", "float32", {"sorted": False}, a=a, b=b, rhs=rhs,
         output=mx.gather_mm(a, b, rhs_indices=rhs, stream=cpu))
    lhs = randint(0, 6, (6, 2))
    case("gather_mm_both_indices", "gather_mm", "float32", {"sorted": False}, a=a, b=b, lhs=lhs, rhs=rhs,
         output=mx.gather_mm(a, b, lhs_indices=lhs, rhs_indices=rhs, stream=cpu))
    flat = mx.sort(rhs.flatten())
    rows = normal((12, 1, 32))
    case("gather_mm_sorted", "gather_mm", "float32", {"sorted": True}, a=rows, b=b, rhs=flat,
         output=mx.gather_mm(rows, b, rhs_indices=flat, sorted_indices=True, stream=cpu))

    for bits in (4, 8):
        w = normal((5, 24, 64))
        packed, scales, biases = mx.quantize(w, group_size=64, bits=bits)
        x = normal((6, 1, 1, 64))
        out = mx.gather_qmm(x, packed, scales, biases, rhs_indices=rhs, transpose=True, group_size=64, bits=bits,
                            stream=cpu)
        case(f"gather_qmm_{bits}_bit", "gather_qmm", "float32", {"bits": bits, "sorted": False},
             x=x, packed=packed, scales=scales, biases=biases, rhs=rhs, output=out)
        x = normal((12, 1, 64))
        out = mx.gather_qmm(x, packed, scales, biases, rhs_indices=flat, transpose=True, group_size=64, bits=bits,
                            sorted_indices=True, stream=cpu)
        case(f"gather_qmm_{bits}_bit_sorted", "gather_qmm", "float32", {"bits": bits, "sorted": True},
             x=x, packed=packed, scales=scales, biases=biases, rhs=flat, output=out)

    a, b = normal((8, 40)), normal((40, 6))
    segments = mx.array([[0, 10], [10, 40], [5, 25], [0, 0]], dtype=mx.uint32)
    case("segmented_mm", "segmented_mm", "float32", {}, a=a, b=b, segments=segments,
         output=mx.segmented_mm(a, b, segments, stream=cpu))

    # top-k: the value at the k-th place is what any correct partition has there
    scores = normal((5, 16))
    for kth in (3, -4):
        part = mx.partition(scores, kth, axis=-1)
        case(f"partition_{kth}", "partition", "float32", {"kth": kth}, x=scores, output=part)

    x = normal((4, 6))
    idx = randint(0, 6, (4, 2))
    values = normal((4, 2))
    case("put_along_axis", "put_along_axis", "float32", {"axis": 1}, x=x, indices=idx, values=values,
         output=mx.put_along_axis(x, idx, values, axis=1))

    # scatter along two axes, with repeated positions for the combining forms
    base = normal((5, 4, 3))
    rows_i = mx.array([0, 2, 2, 4, 0], dtype=mx.int32)
    cols_i = mx.array([1, 3, 3, 0, 1], dtype=mx.int32)
    updates = normal((5, 1, 1, 3))
    x = base
    case("scatter_add", "scatter", "float32", {"how": "add"}, x=x, rows=rows_i, cols=cols_i, updates=updates,
         output=x.at[rows_i, cols_i].add(updates[:, 0, 0]))
    case("scatter_max", "scatter", "float32", {"how": "max"}, x=x, rows=rows_i, cols=cols_i, updates=updates,
         output=x.at[rows_i, cols_i].maximum(updates[:, 0, 0]))
    case("scatter_min", "scatter", "float32", {"how": "min"}, x=x, rows=rows_i, cols=cols_i, updates=updates,
         output=x.at[rows_i, cols_i].minimum(updates[:, 0, 0]))
    case("scatter_prod", "scatter", "float32", {"how": "prod"}, x=x, rows=rows_i, cols=cols_i, updates=updates,
         output=x.at[rows_i, cols_i].multiply(updates[:, 0, 0]))
    distinct_r = mx.array([0, 2, 4], dtype=mx.int32)
    distinct_c = mx.array([1, 3, 0], dtype=mx.int32)
    plain_updates = normal((3, 1, 1, 3))
    replaced = mx.array(x)
    replaced[distinct_r, distinct_c] = plain_updates[:, 0, 0]
    case("scatter_set", "scatter", "float32", {"how": "set"}, x=x, rows=distinct_r, cols=distinct_c,
         updates=plain_updates, output=replaced)
    # gather: the elements at (rows, cols), as x[rows, cols] reads them
    case("gather", "gather", "float32", {}, x=x, rows=rows_i, cols=cols_i, output=x[rows_i, cols_i])

    # bits: shifts, masks and a view, as unpacking 4-bit values out of uint32 words takes
    words = mx.random.randint(0, 2**31 - 1, (4, 3), key=mx.random.key(next(seeds))).astype(mx.uint32)
    shifts = mx.array([0, 4, 8], dtype=mx.uint32)
    nibbles = mx.bitwise_and(mx.right_shift(words, shifts), mx.array(15, dtype=mx.uint32))
    case("bits", "bits", "uint32", {}, words=words, shifts=shifts,
         nibbles=nibbles, left=mx.left_shift(words, shifts), xor=mx.bitwise_xor(words, nibbles),
         invert=mx.bitwise_invert(words), bytes=words.view(mx.uint8))
    x = normal((3, 8))
    case("fp8", "fp8", "float32", {}, x=x, encoded=mx.to_fp8(x), decoded=mx.from_fp8(mx.to_fp8(x), mx.float32))

    # the router of mlx-lm's MoE models: softmax, the top k by argpartition, normalised
    logits = normal((7, 8))
    gates = mx.softmax(logits, axis=-1, precise=True)
    k = 2
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    scores = scores / mx.sum(scores, axis=-1, keepdims=True)
    case("top_k_route", "top_k_route", "float32", {"k": k}, probabilities=gates, experts=inds, weights=scores)

    # mlx-lm's SwitchGLU: eight experts of 64 to 64 to 64, two per token; four tokens take the
    # unsorted path, forty the sorted one (64 pairs or more). The weights are stored with the first
    # case of each layer.
    for quantized in (None, 4, 8):
        mx.random.seed(next(seeds))
        layer = SwitchGLU(64, 64, 8)
        if quantized:
            nn.quantize(layer, group_size=64, bits=quantized)
        mx.eval(layer.parameters())
        label = f"q{quantized}" if quantized else "plain"
        weights = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            module = getattr(layer, proj)
            weights[f"{proj}.weight"] = module.weight
            if quantized:
                weights[f"{proj}.scales"] = module.scales
                weights[f"{proj}.biases"] = module.biases
        first = f"switch_glu_{label}_4"
        for tokens in (4, 40):
            x = normal((tokens, 64))
            inds = randint(0, 8, (tokens, 2))
            stored = weights if tokens == 4 else {}
            with mx.stream(cpu):
                out = layer(x, inds)
            case(f"switch_glu_{label}_{tokens}", "switch_glu", "float32",
                 {"bits": quantized or 0, "tokens": tokens, "weights": first},
                 x=x, experts=inds, output=out, **stored)

def encoders():
    """The operations of vision and audio encoders, the layers of mlx.nn they make up, a small ViT
    block and a small Whisper-style front end, all with random inputs.

    Convolutions, attention with sinks and the two models are computed on the CPU, as the products
    of `moe` are: what the GPU gives depends on its generation and on how MLX was built. On an
    Apple M6 the prebuilt wheel's GPU kernels give these small float32 attentions 5e-4 away from
    the CPU, where MLX built from source agrees with the CPU to the last place.
    """
    import numpy as np
    import mlx.nn as nn

    cpu = mx.cpu
    f32 = "float32"

    # convolutions
    x, w = normal((2, 9, 9, 4)), normal((6, 3, 3, 4))
    params = {"stride": [2, 1], "padding": [1, 0], "dilation": [1, 2], "groups": 1}
    case("conv2d", "conv2d", f32, params, x=x, weight=w,
         output=mx.conv2d(x, w, stride=(2, 1), padding=(1, 0), dilation=(1, 2), stream=cpu))
    w = normal((6, 3, 3, 2))
    params = {"stride": [1, 1], "padding": [1, 1], "dilation": [1, 1], "groups": 2}
    case("conv2d_grouped", "conv2d", f32, params, x=x, weight=w,
         output=mx.conv2d(x, w, padding=1, groups=2, stream=cpu))
    x, w = normal((1, 4, 6, 6, 3)), normal((5, 2, 3, 3, 3))
    params = {"stride": [1, 2, 2], "padding": [0, 1, 1], "dilation": [1, 1, 1], "groups": 1}
    case("conv3d", "conv3d", f32, params, x=x, weight=w,
         output=mx.conv3d(x, w, stride=(1, 2, 2), padding=(0, 1, 1), stream=cpu))
    x, w = normal((1, 7, 7, 4)), normal((4, 3, 3, 2))
    params = {"stride": [1, 2], "padding_low": [1, 0], "padding_high": [0, 2], "kernel_dilation": [2, 1],
              "input_dilation": [1, 2], "groups": 2, "flip": True}
    case("conv_general", "conv_general", f32, params, x=x, weight=w,
         output=mx.conv_general(x, w, stride=[1, 2], padding=([1, 0], [0, 2]), kernel_dilation=[2, 1],
                                input_dilation=[1, 2], groups=2, flip=True, stream=cpu))
    x, w = normal((2, 8, 4)), normal((3, 4, 4))
    params = {"stride": 2, "padding": 1, "dilation": 1, "output_padding": 1, "groups": 1}
    case("conv_transpose1d", "conv_transpose1d", f32, params, x=x, weight=w,
         output=mx.conv_transpose1d(x, w, stride=2, padding=1, output_padding=1, stream=cpu))
    x, w = normal((1, 5, 5, 4)), normal((3, 3, 3, 4))
    params = {"stride": [2, 2], "padding": [1, 1], "dilation": [1, 1], "output_padding": [1, 1], "groups": 1}
    case("conv_transpose2d", "conv_transpose2d", f32, params, x=x, weight=w,
         output=mx.conv_transpose2d(x, w, stride=2, padding=1, output_padding=1, stream=cpu))
    x, w = normal((1, 3, 4, 4, 2)), normal((2, 2, 3, 3, 2))
    params = {"stride": [1, 2, 2], "padding": [0, 1, 1], "dilation": [1, 1, 1], "output_padding": [0, 0, 0],
              "groups": 1}
    case("conv_transpose3d", "conv_transpose3d", f32, params, x=x, weight=w,
         output=mx.conv_transpose3d(x, w, stride=(1, 2, 2), padding=(0, 1, 1), stream=cpu))

    # shapes
    x = normal((3, 5))
    widths = [(1, 2), (2, 3)]
    for mode in ("constant", "edge", "reflect", "symmetric"):
        case(f"pad_{mode}", "pad", f32, {"mode": mode, "widths": widths, "value": 0.5}, x=x,
             output=mx.pad(x, widths, mode=mode, constant_values=0.5))
    x = normal((4, 5))
    case("pad_symmetric_reflect", "pad_symmetric", f32, {"mode": "reflect", "width": 2}, x=x,
         output=mx.pad(x, 2, mode="reflect"))
    x = mx.arange(24, dtype=mx.float32).reshape(4, 6)
    case("as_strided", "as_strided", f32, {"shape": [3, 4], "strides": [5, 1], "offset": 2}, x=x,
         output=mx.as_strided(x, [3, 4], [5, 1], 2))
    x = normal((2, 3, 4))
    case("moveaxis", "moveaxis", f32, {"source": 0, "destination": -1}, x=x, output=mx.moveaxis(x, 0, -1))
    case("flip", "flip", f32, {"axes": [0, 2]}, x=x, output=x[::-1, :, ::-1])

    # element-wise
    x, y = uniform((4, 8)) * 4, uniform((4, 8)) * 4
    for op, out in (("sin", mx.sin(x)), ("cos", mx.cos(x)), ("floor", mx.floor(x)), ("ceil", mx.ceil(x)),
                    ("round", mx.round(x)), ("round_1", mx.round(x, 1))):
        case(op, "unary", f32, {"fn": op}, x=x, output=out)
    a, b = x > 0, y > 0
    case("logical_and", "logical", "bool", {"fn": "and"}, a=a, b=b, output=mx.logical_and(a, b))
    case("logical_or", "logical", "bool", {"fn": "or"}, a=a, b=b, output=mx.logical_or(a, b))
    case("logical_not", "logical", "bool", {"fn": "not"}, a=a, b=b, output=mx.logical_not(a))
    rx, ry = mx.round(x), mx.round(y)
    case("not_equal", "not_equal", f32, {}, a=rx, b=ry, output=rx != ry)
    special = mx.array([0.0, float("nan"), float("inf"), -float("inf"), 1.5, -2.0])
    case("isnan", "special", f32, {"fn": "isnan"}, x=special, output=mx.isnan(special))
    case("isinf", "special", f32, {"fn": "isinf"}, x=special, output=mx.isinf(special))
    case("nan_to_num", "special", f32, {"fn": "nan_to_num"}, x=special, output=mx.nan_to_num(special))
    case("nan_to_num_given", "special", f32, {"fn": "nan_to_num_given"}, x=special,
         output=mx.nan_to_num(special, nan=-1.0, posinf=100.0, neginf=-100.0))

    # reductions
    x = uniform((3, 4, 5))
    positive = x > 0
    reductions = [
        ("all_1", positive, mx.all(positive, axis=1)), ("all", positive, mx.all(positive)),
        ("any_1", positive, mx.any(positive, axis=1)), ("any", positive, mx.any(positive)),
        ("argmin", x, mx.argmin(x, axis=-1)), ("prod", x, mx.prod(x, axis=1)),
        ("var", x, mx.var(x, axis=2, ddof=1)), ("std", x, mx.std(x)),
        ("sum_axes", x, mx.sum(x, axis=(0, 2))), ("mean_axes", x, mx.mean(x, axis=(0, 2), keepdims=True)),
        ("max_axes", x, mx.max(x, axis=(0, 2))), ("min_axes", x, mx.min(x, axis=(0, 2))),
    ]
    for name, inp, out in reductions:
        case(name, "reduction", f32, {"fn": name}, x=inp, output=out)

    # softmax in full precision
    x = (uniform((2, 64)) * 8).astype(mx.bfloat16)
    case("softmax_precise", "softmax_precise", "bfloat16", {}, x=x, output=mx.softmax(x, axis=-1, precise=True))

    # norms
    x = uniform((3, 4, 5))
    for name, out in (("norm_2", mx.linalg.norm(x, ord=2, axis=-1)), ("norm_1", mx.linalg.norm(x, ord=1, axis=-1)),
                      ("norm_inf", mx.linalg.norm(x, ord=float("inf"), axis=-1)),
                      ("l2_norm", mx.linalg.norm(x, axis=(0, 1))), ("l2_norm_all", mx.linalg.norm(x))):
        case(name, "norm", f32, {"fn": name}, x=x, output=out)

    # rope with an array of offsets, and with custom frequencies
    x = uniform((2, 2, 5, 8))
    offsets = mx.array([3, 7], dtype=mx.int32)
    for traditional in (False, True):
        case(f"rope_offsets_{'traditional' if traditional else 'split'}", "rope_dynamic", f32,
             {"traditional": traditional, "base": 10000.0, "scale": 1.0}, x=x, offset=offsets,
             output=mx.fast.rope(x, 8, traditional=traditional, base=10000.0, scale=1.0, offset=offsets))
    periods = mx.exp(uniform((4,)) * 3) + 1
    offset = mx.array(4, dtype=mx.int32)
    case("rope_periods", "rope_dynamic", f32, {"traditional": False, "scale": 0.5}, x=x, offset=offset,
         periods=periods,
         output=mx.fast.rope(x, 8, traditional=False, base=None, scale=0.5, offset=offset, freqs=periods))

    # attention with sinks, grouped heads
    for name, dtype in (("float32", mx.float32), ("float16", mx.float16)):
        q, k, v = uniform((1, 4, 6, 8), dtype), uniform((1, 2, 6, 8), dtype), uniform((1, 2, 6, 8), dtype)
        sinks = uniform((4,), dtype)
        for mask in (None, "causal"):
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.35, mask=mask, sinks=sinks, stream=cpu)
            case(f"attention_sinks_{mask or 'none'}_{name}", "attention_sinks", name,
                 {"scale": 0.35, "mask": mask or "none"}, queries=q, keys=k, values=v, sinks=sinks, output=out)

    # Fourier transforms: complex outputs as their real and imaginary parts
    x = uniform((3, 16))
    for name, out in (("rfft", mx.fft.rfft(x)), ("rfft_12", mx.fft.rfft(x, n=12)),
                      ("fft", mx.fft.fft(x)), ("fft_ortho", mx.fft.fft(x, norm="ortho"))):
        case(name, "fft", f32, {"fn": name}, x=x, real=mx.real(out), imag=mx.imag(out))
    case("irfft", "fft_inverse", f32, {"fn": "irfft"}, x=x, output=mx.fft.irfft(mx.fft.rfft(x)))
    case("ifft", "fft_inverse", f32, {"fn": "ifft"}, x=x, output=mx.real(mx.fft.ifft(mx.fft.fft(x))))
    for name, window in (("hanning", np.hanning(16)), ("hamming", np.hamming(16)),
                         ("hanning_periodic", np.hanning(17)[:-1]), ("hamming_periodic", np.hamming(17)[:-1])):
        case(name, "window", f32, {"fn": name.split("_")[0], "periodic": name.endswith("periodic"), "length": 16},
             output=mx.array(window.astype(np.float32)))

    # activations
    activations = {"gelu": nn.gelu, "gelu_approx": nn.gelu_approx, "gelu_fast_approx": nn.gelu_fast_approx,
                   "silu": nn.silu, "relu": nn.relu, "relu_squared": nn.relu2, "softplus": nn.softplus,
                   "glu": nn.glu}
    for dtype_name, dtype in (("float32", mx.float32), ("bfloat16", mx.bfloat16)):
        x = (uniform((4, 32)) * 6).astype(dtype)
        for name, fn in activations.items():
            case(f"{name}_{dtype_name}", "activation", dtype_name, {"fn": name}, x=x, output=fn(x))

    # normalizations
    for dtype_name, dtype in (("float32", mx.float32), ("bfloat16", mx.bfloat16)):
        x = (uniform((2, 4, 4, 8)) * 3 + 1).astype(dtype)
        weight, bias = uniform((8,), dtype), uniform((8,), dtype)
        for compatible in (False, True):
            layer = nn.GroupNorm(4, 8, eps=1e-5, pytorch_compatible=compatible)
            layer.weight, layer.bias = weight, bias
            case(f"group_norm_{'pytorch' if compatible else 'mlx'}_{dtype_name}", "group_norm", dtype_name,
                 {"groups": 4, "eps": 1e-5, "pytorch_compatible": compatible}, x=x, weight=weight, bias=bias,
                 output=layer(x))
    x = uniform((2, 5, 5, 6)) * 3
    layer = nn.InstanceNorm(6, eps=1e-5, affine=True)
    layer.weight, layer.bias = uniform((6,)), uniform((6,))
    case("instance_norm", "instance_norm", f32, {"eps": 1e-5}, x=x, weight=layer.weight, bias=layer.bias,
         output=layer(x))
    layer = nn.BatchNorm(6, eps=1e-5)
    layer.running_mean, layer.running_var = uniform((6,)), mx.abs(uniform((6,))) + 0.5
    layer.weight, layer.bias = uniform((6,)), uniform((6,))
    layer.eval()
    case("batch_norm", "batch_norm", f32, {"eps": 1e-5}, x=x, mean=layer.running_mean, var=layer.running_var,
         weight=layer.weight, bias=layer.bias, output=layer(x))
    x = uniform((3, 16)) * 2
    case("layer_norm_plain", "layer_norm_plain", f32, {"eps": 1e-5}, x=x,
         output=mx.fast.layer_norm(x, None, None, 1e-5))

    # pooling
    pools = [
        ("1d", (2, 10, 3), [3], [2], [1], nn.MaxPool1d, nn.AvgPool1d),
        ("2d_tiled", (1, 8, 8, 2), [2, 2], [2, 2], [0, 0], nn.MaxPool2d, nn.AvgPool2d),
        ("2d", (1, 8, 7, 2), [3, 2], [2, 1], [1, 0], nn.MaxPool2d, nn.AvgPool2d),
        ("3d", (1, 4, 5, 4, 2), [2, 2, 2], [2, 1, 2], [0, 1, 0], nn.MaxPool3d, nn.AvgPool3d),
    ]
    for name, shape, kernel, stride, padding, max_pool, avg_pool in pools:
        x = uniform(shape)
        for kind, layer in (("max", max_pool), ("avg", avg_pool)):
            out = layer(kernel_size=tuple(kernel), stride=tuple(stride), padding=tuple(padding))(x)
            case(f"{kind}_pool_{name}", "pool", f32,
                 {"kind": kind, "kernel": kernel, "stride": stride, "padding": padding}, x=x, output=out)

    # upsampling
    from mlx.nn.layers.upsample import upsample_cubic, upsample_linear, upsample_nearest
    x4 = uniform((1, 4, 5, 2))
    x8 = uniform((1, 8, 8, 2))
    ups = [
        ("nearest_2", x4, "nearest", [2.0, 2.0], False, False),
        ("nearest_fraction", x4, "nearest", [1.5, 2.5], False, False),
        ("nearest_down", x8, "nearest", [0.5, 0.75], False, False),
        ("linear", x4, "linear", [2.0, 1.5], False, False),
        ("linear_corners", x4, "linear", [2.0, 1.5], True, False),
        ("linear_1d", uniform((1, 6, 3)), "linear", [2.5], False, False),
        ("cubic", x4, "cubic", [2.0, 1.5], False, False),
        ("cubic_corners", x4, "cubic", [2.0, 1.5], True, False),
        ("linear_antialias", x8, "linear", [0.5, 0.5], False, True),
        ("cubic_antialias", x8, "cubic", [0.5, 0.75], False, True),
        ("nearest_3d", uniform((1, 2, 3, 2, 2)), "nearest", [2.0, 1.0, 3.0], False, False),
    ]
    for name, x, mode, scale, corners, antialias in ups:
        if mode == "nearest":
            out = upsample_nearest(x, tuple(scale))
        elif mode == "linear":
            out = upsample_linear(x, tuple(scale), corners, antialias)
        else:
            out = upsample_cubic(x, tuple(scale), corners, antialias)
        case(f"upsample_{name}", "upsample", f32,
             {"mode": mode, "scale": scale, "align_corners": corners, "antialias": antialias}, x=x, output=out)
    x = uniform((1, 4, 5, 2), mx.bfloat16)
    case("upsample_linear_bfloat16", "upsample", "bfloat16",
         {"mode": "linear", "scale": [2.0, 2.0], "align_corners": False, "antialias": False}, x=x,
         output=upsample_linear(x, (2.0, 2.0)))

    vit_block()
    audio_front_end()


def vit_block():
    """A ViT layer on a 16 by 16 image: patch embedding by a convolution of stride 4, positions,
    then pre-norm attention and an MLP with the tanh GELU. Weights at the scale of an initialized
    model."""
    dims, heads = 32, 4
    image = uniform((1, 16, 16, 3))
    p = {
        "patch": normal((dims, 4, 4, 3)) * 0.1, "patch_bias": normal((dims,)) * 0.1,
        "positions": normal((16, dims)) * 0.1,
        "norm1": 1 + normal((dims,)) * 0.1, "norm1_bias": normal((dims,)) * 0.1,
        "qkv": normal((3 * dims, dims)) * 0.1, "qkv_bias": normal((3 * dims,)) * 0.1,
        "proj": normal((dims, dims)) * 0.1, "proj_bias": normal((dims,)) * 0.1,
        "norm2": 1 + normal((dims,)) * 0.1, "norm2_bias": normal((dims,)) * 0.1,
        "fc1": normal((4 * dims, dims)) * 0.1, "fc1_bias": normal((4 * dims,)) * 0.1,
        "fc2": normal((dims, 4 * dims)) * 0.1, "fc2_bias": normal((dims,)) * 0.1,
    }
    import mlx.nn as nn
    with mx.stream(mx.cpu):
        x = mx.conv2d(image, p["patch"], stride=4) + p["patch_bias"]
        x = x.reshape(1, 16, dims) + p["positions"]
        h = mx.fast.layer_norm(x, p["norm1"], p["norm1_bias"], 1e-6)
        qkv = h @ p["qkv"].T + p["qkv_bias"]
        q, k, v = [t.reshape(1, 16, heads, dims // heads).transpose(0, 2, 1, 3) for t in mx.split(qkv, 3, axis=-1)]
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(dims // heads) ** -0.5)
        a = a.transpose(0, 2, 1, 3).reshape(1, 16, dims)
        x = x + a @ p["proj"].T + p["proj_bias"]
        h = mx.fast.layer_norm(x, p["norm2"], p["norm2_bias"], 1e-6)
        h = nn.gelu_approx(h @ p["fc1"].T + p["fc1_bias"])
        out = x + h @ p["fc2"].T + p["fc2_bias"]
    case("vit_block", "vit_block", "float32", {"dims": dims, "heads": heads}, image=image, output=out,
         **{f"param_{k}": v for k, v in p.items()})


def audio_front_end():
    """A Whisper-style front end on 512 samples: a short-time Fourier transform (frames of 64 with
    a hop of 16, a periodic Hann window, reflected edges), power, a mel-like filter bank, the log,
    then two convolutions with GELU, the second of stride 2."""
    import numpy as np
    import mlx.nn as nn
    n_fft, hop, mels, dims = 64, 16, 8, 16
    audio = uniform((512,)) * 0.5
    filters = mx.abs(normal((n_fft // 2 + 1, mels))) * 0.1
    conv1, conv1_bias = normal((dims, 3, mels)) * 0.1, normal((dims,)) * 0.1
    conv2, conv2_bias = normal((dims, 3, dims)) * 0.1, normal((dims,)) * 0.1
    window = mx.array(np.hanning(n_fft + 1)[:-1].astype(np.float32))
    with mx.stream(mx.cpu):
        padded = mx.pad(audio, [(n_fft // 2, n_fft // 2)], mode="reflect")
        frames = (padded.size - n_fft) // hop + 1
        windows = mx.as_strided(padded, [frames, n_fft], [hop, 1]) * window
        spectrum = mx.fft.rfft(windows)
        power = mx.real(spectrum) ** 2 + mx.imag(spectrum) ** 2
        mel = mx.log(mx.maximum(power @ filters, 1e-10))[None]
        x = nn.gelu(mx.conv1d(mel, conv1, padding=1) + conv1_bias)
        out = nn.gelu(mx.conv1d(x, conv2, stride=2, padding=1) + conv2_bias)
    case("audio_front_end", "audio_front_end", "float32", {"n_fft": n_fft, "hop": hop}, audio=audio,
         filters=filters, conv1=conv1, conv1_bias=conv1_bias, conv2=conv2, conv2_bias=conv2_bias, mel=mel,
         output=out)


def signal():
    """Fourier transforms over several axes, shifts, frequencies, MLX's windows, and the short-time
    transform and its inverse (`mx.fft.stft`, `mx.fft.istft`). Complex results as their real and
    imaginary parts.

    The transforms are computed on the CPU, as the products of the other groups are: what the
    GPU's kernels give depends on its generation."""
    import numpy as np
    f32 = "float32"

    def parts(name, op, params, out, **roles):
        case(name, op, f32, params, real=mx.real(out), imag=mx.imag(out), **roles)

    with mx.stream(mx.cpu):
        x = uniform((3, 6, 8))
        parts("fft2", "fftn", {"fn": "fft2"}, mx.fft.fft2(x), x=x)
        parts("fft2_n", "fftn", {"fn": "fft2", "n": [4, 10]}, mx.fft.fft2(x, s=(4, 10)), x=x)
        parts("fft2_axes_ortho", "fftn", {"fn": "fft2", "axes": [0, 2], "norm": "ortho"},
              mx.fft.fft2(x, axes=(0, 2), norm="ortho"), x=x)
        parts("ifft2", "fftn", {"fn": "ifft2"}, mx.fft.ifft2(x), x=x)
        parts("rfft2", "fftn", {"fn": "rfft2"}, mx.fft.rfft2(x), x=x)
        parts("fftn", "fftn", {"fn": "fftn"}, mx.fft.fftn(x), x=x)
        parts("fftn_n", "fftn", {"fn": "fftn", "n": [5, 6], "axes": [1, 2]},
              mx.fft.fftn(x, s=(5, 6), axes=(1, 2)), x=x)
        parts("fftn_axes_forward", "fftn", {"fn": "fftn", "axes": [2, 0], "norm": "forward"},
              mx.fft.fftn(x, axes=(2, 0), norm="forward"), x=x)
        parts("ifftn", "fftn", {"fn": "ifftn"}, mx.fft.ifftn(x), x=x)
        parts("ifftn_n_axes", "fftn", {"fn": "ifftn", "n": [4, 4], "axes": [0, 1]},
              mx.fft.ifftn(x, s=(4, 4), axes=(0, 1)), x=x)
        parts("rfftn", "fftn", {"fn": "rfftn"}, mx.fft.rfftn(x), x=x)
        parts("rfftn_axes", "fftn", {"fn": "rfftn", "axes": [1, 2]}, mx.fft.rfftn(x, axes=(1, 2)), x=x)
        # back to real values, from the transform of a real signal
        case("irfft2", "fftn_inverse", f32, {"fn": "irfft2"}, x=x, output=mx.fft.irfft2(mx.fft.rfft2(x)))
        case("irfft2_n", "fftn_inverse", f32, {"fn": "irfft2", "n": [6, 7]}, x=x,
             output=mx.fft.irfft2(mx.fft.rfft2(x), s=(6, 7)))
        case("irfftn", "fftn_inverse", f32, {"fn": "irfftn"}, x=x, output=mx.fft.irfftn(mx.fft.rfftn(x)))
        case("irfftn_n_axes", "fftn_inverse", f32, {"fn": "irfftn", "n": [3, 9], "axes": [0, 2]}, x=x,
             output=mx.fft.irfftn(mx.fft.rfftn(x), s=(3, 9), axes=(0, 2)))

    x = uniform((5, 6))
    for name, fn, axes in (("fftshift", mx.fft.fftshift, None), ("fftshift_axis", mx.fft.fftshift, [0]),
                           ("ifftshift", mx.fft.ifftshift, None), ("ifftshift_axes", mx.fft.ifftshift, [-1, 0])):
        params = {"fn": name.split("_")[0]}
        if axes is not None:
            params["axes"] = axes
        case(name, "fftshift", f32, params, x=x, output=fn(x, axes=axes))

    for name, fn, n, d in (("fftfreq_8", mx.fft.fftfreq, 8, 0.5), ("fftfreq_9", mx.fft.fftfreq, 9, 1.0),
                           ("rfftfreq_8", mx.fft.rfftfreq, 8, 0.5), ("rfftfreq_9", mx.fft.rfftfreq, 9, 2.0)):
        case(name, "fftfreq", f32, {"fn": name.split("_")[0], "n": n, "d": d}, output=fn(n, d))

    for name, fn in (("bartlett", mx.bartlett), ("blackman", mx.blackman)):
        case(name, "mlx_window", f32, {"fn": name, "length": 16, "periodic": False}, output=fn(16))
        case(f"{name}_periodic", "mlx_window", f32, {"fn": name, "length": 16, "periodic": True},
             output=fn(17)[:-1])
        case(f"{name}_one", "mlx_window", f32, {"fn": name, "length": 1, "periodic": False}, output=fn(1))

    # short-time transforms: the signal, the transform, and the signal the inverse gives back
    hann = mx.array(np.hanning(65)[:-1].astype(np.float32))
    short = mx.array(np.hanning(49)[:-1].astype(np.float32))
    odd = mx.array(np.hanning(33).astype(np.float32))
    settings = [
        # name, signal shape, window, then the keywords of mx.fft.stft, and the length asked back
        ("stft_hann", (400,), hann, dict(n_fft=64, hop_length=16), 400),
        ("stft_defaults", (300,), None, dict(n_fft=64), None),
        ("stft_not_centered", (400,), None, dict(n_fft=64, hop_length=24, center=False, pad_mode="constant"), None),
        ("stft_edge", (400,), hann, dict(n_fft=64, hop_length=16, pad_mode="edge"), 400),
        ("stft_constant", (400,), hann, dict(n_fft=64, hop_length=16, pad_mode="constant"), 400),
        ("stft_symmetric", (400,), hann, dict(n_fft=64, hop_length=16, pad_mode="symmetric"), 400),
        ("stft_ortho", (400,), hann, dict(n_fft=64, hop_length=16, norm="ortho"), 400),
        ("stft_forward", (400,), hann, dict(n_fft=64, hop_length=16, norm="forward"), 400),
        ("stft_two_sided", (400,), hann, dict(n_fft=64, hop_length=16, onesided=False), 400),
        ("stft_short_window", (400,), short, dict(n_fft=64, hop_length=12), 400),
        ("stft_win_length", (400,), None, dict(n_fft=64, hop_length=16, win_length=40), None),
        ("stft_hop_not_dividing", (400,), hann, dict(n_fft=64, hop_length=20), None),
        ("stft_odd", (400,), odd, dict(n_fft=33, hop_length=8), 400),
        ("stft_batch", (2, 3, 200), hann, dict(n_fft=64, hop_length=16), 200),
        ("stft_longer", (400,), hann, dict(n_fft=64, hop_length=16), 450),
    ]
    with mx.stream(mx.cpu):
        for name, shape, window, keywords, length in settings:
            x = uniform(shape)
            spectrum = mx.fft.stft(x, window=window, **keywords)
            inverse = {k: v for k, v in keywords.items() if k != "pad_mode"}
            back = mx.fft.istft(spectrum, window=window, length=length, **inverse)
            params = dict(keywords)
            if length is not None:
                params["length"] = length
            roles = {} if window is None else {"window": window}
            case(name, "stft", f32, params, x=x, real=mx.real(spectrum), imag=mx.imag(spectrum), back=back, **roles)


def host():
    """Half-precision, bfloat16 and complex values as a host program reads and writes them: bit
    patterns and what they are worth in float32, float32 values and what they round to (NumPy for
    float16; MLX on the CPU for bfloat16, which NumPy does not have)."""
    import numpy as np
    rng = np.random.default_rng(7)
    # every 32nd pattern, and the ones around where the format changes its rules
    edges = [0x0000, 0x0001, 0x03ff, 0x0400, 0x3bff, 0x3c00, 0x3c01, 0x7bff, 0x7c00,
             0x8000, 0x8001, 0x83ff, 0x8400, 0xbc00, 0xfbff, 0xfc00]
    bits = np.array(sorted(set(range(0, 65536, 32)) | set(edges)), dtype=np.uint16)
    finite = bits[np.isfinite(bits.view(np.float16).astype(np.float32))]
    case("f16_widen", "widen", "float16", {}, bits=mx.array(finite),
         output=mx.array(finite.view(np.float16).astype(np.float32)))
    with mx.stream(mx.cpu):
        patterns = mx.array(bits)
        worth = patterns.view(mx.bfloat16).astype(mx.float32)
        keep = np.isfinite(np.array(worth))
        case("bf16_widen", "widen", "bfloat16", {}, bits=mx.array(bits[keep]), output=mx.array(np.array(worth)[keep]))

    # values to round: random ones over the range of float16 and a little beyond at both ends,
    # then halfway cases, the largest values, the subnormals and their edge
    values = (rng.uniform(1.0, 2.0, 1500) * 2.0 ** rng.integers(-28, 18, 1500) * rng.choice([-1.0, 1.0], 1500))
    special = [0.0, -0.0, 1.0, -1.0, 1.0 + 2.0 ** -11, 1.0 + 3 * 2.0 ** -11, 1.0 + 2.0 ** -11 + 2.0 ** -20,
               1.0 + 2.0 ** -10, 65504.0, 65519.0, 65520.0, 65536.0, -65520.0, 1e10, -1e10,
               2.0 ** -14, 2.0 ** -14 - 2.0 ** -25, 2.0 ** -15, 2.0 ** -24, 2.0 ** -25, 2.0 ** -25 + 2.0 ** -40,
               3 * 2.0 ** -25, 2.0 ** -26, 5 * 2.0 ** -26, 1e-30, -1e-30, 0.1, 0.2, 1 / 3, 3.14159274, 1e-5,
               float("inf"), float("-inf")]
    values = np.concatenate([values, special]).astype(np.float32)
    case("f16_narrow", "narrow", "float16", {}, x=mx.array(values), output=mx.array(values.astype(np.float16)))
    wide = (rng.uniform(1.0, 2.0, 1500) * 2.0 ** rng.integers(-130, 128, 1500) * rng.choice([-1.0, 1.0], 1500))
    special = [0.0, -0.0, 1.0, 1.0 + 2.0 ** -8, 1.0 + 3 * 2.0 ** -8, 1.0 + 2.0 ** -8 + 2.0 ** -20, 1.0 + 2.0 ** -7,
               3.4028234e38, 3.39e38, -3.4028234e38, 1e-45, 1e-40, 0.1, 1 / 3, float("inf"), float("-inf")]
    with np.errstate(over="ignore"):
        wide = np.concatenate([wide, special]).astype(np.float32)
    with mx.stream(mx.cpu):
        case("bf16_narrow", "narrow", "bfloat16", {}, x=mx.array(wide), output=mx.array(wide).astype(mx.bfloat16))

    # complex values, as MLX keeps them and as their parts
    re, im = uniform((3, 4)), uniform((3, 4))
    case("complex", "complex", "complex64", {}, re=re, im=im, output=re + 1j * im,
         spectrum=mx.fft.fft(re, stream=mx.cpu))
    # one value of each
    case("items", "items", "float32", {"value": 0.333251953125, "re": 1.5, "im": -2.25},
         half=mx.array(0.333251953125, dtype=mx.float16), brain=mx.array(0.333251953125).astype(mx.bfloat16),
         complex=mx.array(1.5 - 2.25j))


def linalg():
    """`mx.linalg` on the CPU: inverses, solving, decompositions, determinants and matrix norms of
    small well-conditioned matrices, single and in a batch."""
    f32 = "float32"
    cpu = mx.cpu
    la = mx.linalg
    with mx.stream(cpu):
        a = normal((2, 4, 4)) + 3 * mx.eye(4)
        spd = a @ a.swapaxes(-1, -2) + mx.eye(4)
        b, rows = normal((2, 4, 3)), normal((4,))
        tall, wide = normal((5, 3)), normal((2, 3, 5))
        case("inv", "inv", f32, {}, a=a, output=la.inv(a))
        case("pinv_tall", "pinv", f32, {}, a=tall, output=la.pinv(tall))
        case("pinv_wide", "pinv", f32, {}, a=wide, output=la.pinv(wide))
        for upper in (False, True):
            name = "upper" if upper else "lower"
            tri = mx.triu(a) if upper else mx.tril(a)
            case(f"tri_inv_{name}", "tri_inv", f32, {"upper": upper}, a=tri, output=la.tri_inv(tri, upper=upper))
            case(f"solve_triangular_{name}", "solve_triangular", f32, {"upper": upper}, a=tri, b=b,
                 output=la.solve_triangular(tri, b, upper=upper))
            factor = la.cholesky(spd, upper=upper)
            case(f"cholesky_{name}", "cholesky", f32, {"upper": upper}, a=spd, output=factor,
                 inverse=la.cholesky_inv(factor, upper=upper))
            w, v = la.eigh(spd, UPLO="U" if upper else "L")
            case(f"eigh_{name}", "eigh", f32, {"upper": upper}, a=spd, values=w, vectors=mx.abs(v),
                 values_only=la.eigvalsh(spd, UPLO="U" if upper else "L"))
        case("solve", "solve", f32, {}, a=a, b=b, output=la.solve(a, b))
        case("solve_vector", "solve", f32, {}, a=a[0], b=rows, output=la.solve(a[0], rows))
        for name, m in (("square", a), ("tall", tall), ("wide", wide)):
            q, r = la.qr(m)
            case(f"qr_{name}", "qr", f32, {}, a=m, q=mx.abs(q), r=mx.abs(r))
            u, s, vt = la.svd(m)
            case(f"svd_{name}", "svd", f32, {}, a=m, u=mx.abs(u), s=s, vt=mx.abs(vt),
                 values_only=la.svd(m, compute_uv=False))
            p, l, u = la.lu(m)
            lu, pivots = la.lu_factor(m)
            case(f"lu_{name}", "lu", f32, {}, a=m, p=p, l=l, u=u, lu=lu, pivots=pivots)
        # eigenvalues of a matrix that is not symmetric: two real ones and a conjugate pair
        turn = mx.array([[2.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.5, -1.5], [0.0, 0.0, 1.5, 0.5]])
        basis = normal((4, 4)) + 3 * mx.eye(4)
        m = basis @ turn @ la.inv(basis)
        w, v = la.eig(m)
        case("eig", "eig", f32, {}, a=m, values_real=mx.real(w), values_imag=mx.imag(w),
             only_real=mx.real(la.eigvals(m)), only_imag=mx.imag(la.eigvals(m)))
        sign, logabs = la.slogdet(a)
        case("det", "det", f32, {}, a=a, output=la.det(a), sign=sign, logabs=logabs)
        big = normal((6, 6)) * 40
        sign, logabs = la.slogdet(big)
        case("det_large", "det", f32, {}, a=big, output=la.det(big), sign=sign, logabs=logabs)
        x, y = normal((5, 3)), normal((5, 3))
        case("cross", "cross", f32, {"axis": -1}, a=x, b=y, output=la.cross(x, y))
        x, y = normal((2, 4)), normal((3, 4))
        case("cross_axis_0", "cross", f32, {"axis": 0}, a=x, b=y, output=la.cross(x, y, axis=0))
        m = normal((2, 3, 5))
        for name, ord in (("fro", "fro"), ("nuc", "nuc"), ("1", 1), ("-1", -1), ("inf", float("inf")),
                          ("-inf", float("-inf")), ("2", 2), ("-2", -2)):
            for keep in (False, True):
                params = {"ord": name, "axes": [-2, -1], "keep_dims": keep}
                case(f"matrix_norm_{name}{'_keep' if keep else ''}", "matrix_norm", f32, params, a=m,
                     output=la.norm(m, ord=ord, axis=(-2, -1), keepdims=keep))
        case("matrix_norm_axes", "matrix_norm", f32, {"ord": "nuc", "axes": [2, 0], "keep_dims": False}, a=m,
             output=la.norm(m, ord="nuc", axis=(2, 0)))
        # the same in float64, which the CPU computes. As numbers in the listing: MLX writes a
        # safetensors file through the GPU, which has no float64.
        d = (normal((3, 3)) + 3 * mx.eye(3)).astype(mx.float64)
        doubles = {"a": d, "inverse": la.inv(d), "det": la.det(d), "s": la.svd(d, compute_uv=False)}
        case("float64", "float64", "float64", {name: value.flatten().tolist() for name, value in doubles.items()})
    # one operation on each stream
    x, y = normal((4, 6)), normal((6, 5))
    case("on_cpu", "on_cpu", f32, {}, x=x, y=y, output=mx.matmul(x, y, stream=cpu),
         chain=mx.tanh(mx.matmul(x, y, stream=cpu) * 0.5, stream=cpu).sum(axis=0, stream=cpu))


def files():
    """NumPy's file formats as NumPy and MLX write them, in tests/reference/files/, and what they
    hold. The archives carry the time they were written at, so a second run changes their bytes
    and nothing else."""
    import io
    import zipfile
    import numpy as np
    out = OUT / "files"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(11)

    def held(name, op, value, **params):
        # float64 and complex values of NumPy's as numbers in the listing: see `linalg`
        if value.dtype == np.float64:
            params["values"] = value.flatten().tolist()
            case(name, op, "float64", {**params, "shape": list(value.shape)})
        else:
            case(name, op, str(value.dtype), params, output=mx.array(value))

    kinds = [np.bool_, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64,
             np.float16, np.float32, np.float64, np.complex64]
    for kind in kinds:
        value = (rng.uniform(-100, 100, (3, 4)) + (1j * rng.uniform(-1, 1, (3, 4)) if kind is np.complex64 else 0))
        value = (value > 0) if kind is np.bool_ else np.abs(value).astype(kind) if np.dtype(kind).kind == "u" \
            else value.astype(kind)
        name = f"numpy_{np.dtype(kind).name}"
        np.save(out / f"{name}.npy", value)
        held(name, "npy", value)
    f32 = rng.uniform(-1, 1, (2, 3, 4)).astype(np.float32)
    for name, value in (("scalar", np.float32(2.5).reshape(())), ("empty", np.zeros((0, 3), np.float32)),
                        ("vector", f32[0, 0]), ("fortran", np.asfortranarray(f32)),
                        ("big_endian", f32.astype(">f4")), ("view", f32[:, ::2, 1:])):
        np.save(out / f"{name}.npy", value)
        held(name, "npy", value.astype(np.float32, order="C"), fortran=name == "fortran")
    with open(out / "version_2.npy", "wb") as file:
        np.lib.format.write_array(file, f32, version=(2, 0))
    held("version_2", "npy", f32)
    # as MLX writes them: bfloat16 too, which NumPy has no type for
    wide = mx.array(f32)
    mx.save(str(out / "mlx_float32.npy"), wide)
    case("mlx_float32", "npy", "float32", {"mlx": True}, output=wide)
    brain = wide.astype(mx.bfloat16)
    mx.save(str(out / "mlx_bfloat16.npy"), brain)
    case("mlx_bfloat16", "npy", "bfloat16", {"mlx": True}, output=brain)
    # what MLX does not read
    np.save(out / "unread_complex128.npy", f32.astype(np.complex128))
    np.save(out / "unread_text.npy", np.array(["a", "bc"]))
    with open(out / "unread_version_3.npy", "wb") as file:
        np.lib.format.write_array(file, f32, version=(3, 0))

    weights = {"embed.weight": rng.uniform(-1, 1, (5, 4)).astype(np.float32),
               "ids": np.arange(7, dtype=np.int64), "mask": np.array([[True, False], [False, True]]),
               "half": rng.uniform(-1, 1, (2, 2)).astype(np.float16), "scale": np.float32(0.5).reshape(())}
    np.savez(out / "numpy.npz", **weights)
    np.savez_compressed(out / "numpy_compressed.npz", **weights)
    mx.savez(str(out / "mlx.npz"), **{name: mx.array(value) for name, value in weights.items()})
    mx.savez_compressed(str(out / "mlx_compressed.npz"), **{name: mx.array(value) for name, value in weights.items()})
    # an archive with something else in it, and a comment at its end
    with zipfile.ZipFile(out / "mixed.npz", "w") as archive:
        archive.writestr("README.txt", "not an array")
        for name, value in weights.items():
            buffer = io.BytesIO()
            np.save(buffer, value)
            archive.writestr(f"{name}.npy", buffer.getvalue())
        archive.comment = b"written by tools/make_reference.py"
    for name, value in weights.items():
        case(f"npz.{name}", "npz", str(value.dtype), {"key": name}, output=mx.array(value))


def functions():
    """Functions exported with `mx.export_function`, in tests/reference/files/, and what they give:
    one with a captured weight, one traced for two kinds of input, one shapeless, one with a
    keyword argument and two results.

    The functions are exported for the GPU; what they give is computed on the CPU, as the
    products of the other groups are."""
    out = OUT / "files"
    out.mkdir(exist_ok=True)

    def expected(function, *args, **named):
        with mx.stream(mx.cpu):
            results = function(*args, **named)
            mx.eval(results)
        return results

    weight, bias = normal((4, 3)), normal((3,))
    # as values: a captured array that is not evaluated yet goes into the file as its graph, and
    # the random numbers would be drawn again by whoever loads it
    mx.eval(weight, bias)

    def layer(x):
        return mx.tanh(x @ weight + bias)

    x = normal((2, 4))
    mx.export_function(str(out / "layer.mlxfn"), layer, x)
    case("layer", "function", "float32", {"file": "layer.mlxfn"}, x=x, output=expected(layer, x))

    def scaled(x, y):
        return mx.sum(x * y, axis=-1)

    a, b, wide_a, wide_b = normal((3, 5)), normal((3, 5)), normal((2, 3, 6)), normal((6,))
    with mx.exporter(str(out / "two_traces.mlxfn"), scaled) as exporter:
        exporter(a, b)
        exporter(wide_a, wide_b)
    case("two_traces_first", "function", "float32", {"file": "two_traces.mlxfn"}, x=a, y=b, output=expected(scaled, a, b))
    case("two_traces_second", "function", "float32", {"file": "two_traces.mlxfn"}, x=wide_a, y=wide_b,
         output=expected(scaled, wide_a, wide_b))

    def squashed(x):
        return x * mx.sigmoid(x)

    mx.export_function(str(out / "shapeless.mlxfn"), squashed, normal((2, 2)), shapeless=True)
    x = normal((3, 7))
    case("shapeless", "function", "float32", {"file": "shapeless.mlxfn"}, x=x, output=expected(squashed, x))

    def two(x, scale):
        return x * scale, mx.argmax(x, axis=-1)

    x, scale = normal((4, 6)), mx.array(0.25)
    mx.export_function(str(out / "keywords.mlxfn"), two, x, scale=scale)
    first, second = expected(two, x, scale)
    case("keywords", "function_named", "float32", {"file": "keywords.mlxfn"}, x=x, scale=scale, output=first,
         index=second)


GROUPS = {
    "reference": [attention, norms, rope, softmax, quantized, gated_delta],
    "kernels": [metal_kernels],
    "moe": [moe],
    "encoders": [encoders],
    "signal": [signal],
    "host": [host],
    "linalg": [linalg],
    "files": [files],
    "functions": [functions],
}


def main():
    global seeds
    version = mx.__version__
    if version != PINNED:
        print(f"warning: this is MLX {version}, the pinned core is {PINNED}", file=sys.stderr)
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = sys.argv[1:] or list(GROUPS)
    for group in chosen:
        makers = GROUPS[group]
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
