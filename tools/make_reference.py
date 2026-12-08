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
block and an audio front end: tests/encoders.rs), `quant` (mlx.nn's quantized linear and embedding
layers and `gather_qmm` at the bit widths and group sizes mixed-precision checkpoints use:
tests/quant.rs) and `moe_block` (a mixture-of-experts block of mlx-lm at the shapes of a large
checkpoint, its weights made by a formula instead of stored: tests/moe.rs). Every random input comes
from a fixed key, counted from 1 in each group, so a second run writes the same values and a new
group leaves the others as they were.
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


# The affine packings of public mixed-precision checkpoints (bits, group size): 3 bits for the
# bulk, 4 to 8 for the layers that need more, groups of 32 and 128 beside the usual 64. 1 and 2
# bits are the rest of what MLX packs.
PACKINGS = ((3, 64), (5, 64), (6, 64), (4, 32), (8, 128), (2, 128), (1, 32), (3, 32), (6, 128))


def quant():
    """mlx.nn's QuantizedLinear and QuantizedEmbedding, and gather_qmm, at each of PACKINGS.

    The products are computed on the CPU, as in `moe`. bfloat16 is what checkpoints store their
    scales and biases in; two packings have a case in it.
    """
    import mlx.nn as nn

    cpu = mx.cpu
    variants = [(bits, group, "float32") for bits, group in PACKINGS] + [(3, 64, "bfloat16"), (4, 32, "bfloat16")]
    for bits, group, dtype_name in variants:
        dtype = getattr(mx, dtype_name)
        width = 256 if group == 128 else 128
        how = {"group_size": group, "bits": bits}
        linear = nn.Linear(width, 4, bias=True)
        linear.weight, linear.bias = normal((4, width), dtype), normal((4,), dtype)
        layer = nn.QuantizedLinear.from_linear(linear, **how)
        x, x2 = normal((2, 3, width), dtype), normal((3, 4), dtype)
        packed, scales, biases = layer.weight, layer.scales, layer.biases
        embedding = nn.Embedding(6, width)
        embedding.weight = normal((6, width), dtype)
        table = nn.QuantizedEmbedding.from_embedding(embedding, **how)
        ids = mx.array([[5, 0, 3], [3, 4, 1]], dtype=mx.uint32)
        with mx.stream(cpu):
            output, head, rows = layer(x), table.as_linear(x), table(ids)
            plain = mx.quantized_matmul(x2, packed, scales, biases, transpose=False, **how)
            unpacked = mx.dequantize(packed, scales, biases, **how)
        case(f"packing_{bits}_bit_{group}_{dtype_name}", "packing", dtype_name, how,
             w=linear.weight, bias=linear.bias, x=x, packed=packed, scales=scales, biases=biases,
             unpacked=unpacked, output=output, x2=x2, output_plain=plain,
             table=embedding.weight, table_packed=table.weight, table_scales=table.scales,
             table_biases=table.biases, ids=ids, rows=rows, head=head)

    # six tokens, two experts each, out of five packed matrices; and the same pairs sorted by expert
    rhs = mx.random.randint(0, 5, (6, 2), key=mx.random.key(next(seeds))).astype(mx.uint32)
    flat = mx.sort(rhs.flatten())
    for bits, group in PACKINGS:
        width = 256 if group == 128 else 128
        how = {"group_size": group, "bits": bits}
        packed, scales, biases = mx.quantize(normal((5, 8, width)), **how)
        x = normal((6, 1, 1, width))
        out = mx.gather_qmm(x, packed, scales, biases, rhs_indices=rhs, transpose=True, stream=cpu, **how)
        case(f"gather_qmm_{bits}_bit_{group}", "gather_qmm", "float32",
             {**how, "sorted": False, "weights": f"gather_qmm_{bits}_bit_{group}"},
             x=x, packed=packed, scales=scales, biases=biases, rhs=rhs, output=out)
        x = normal((12, 1, width))
        out = mx.gather_qmm(x, packed, scales, biases, rhs_indices=flat, transpose=True, sorted_indices=True,
                            stream=cpu, **how)
        case(f"gather_qmm_{bits}_bit_{group}_sorted", "gather_qmm", "float32",
             {**how, "sorted": True, "weights": f"gather_qmm_{bits}_bit_{group}"}, x=x, rhs=flat, output=out)


def u32(value):
    """A uint32 scalar, put together from halves that fit an int32."""
    high, low = mx.array(value >> 16, dtype=mx.uint32), mx.array(value & 0xFFFF, dtype=mx.uint32)
    return mx.bitwise_or(mx.left_shift(high, mx.array(16, dtype=mx.uint32)), low)


def hashed(count, seed):
    """`count` uint32 words, each a function of its position and `seed` alone.

    Integer operations that wrap, so every device and every build gives the same words: weights
    made from them need not be stored, and the tests make them again (`hashed` in
    crates/mlx-rt/tests/support/mod.rs is this function).
    """
    h = mx.arange(count, dtype=mx.uint32) * u32(0x9E3779B1) + u32(seed)
    h = mx.bitwise_xor(h, mx.right_shift(h, u32(15))) * u32(0x85EBCA6B)
    h = mx.bitwise_xor(h, mx.right_shift(h, u32(13))) * u32(0xC2B2AE35)
    return mx.bitwise_xor(h, mx.right_shift(h, u32(16)))


def low_byte(count, seed):
    return mx.bitwise_and(hashed(count, seed), u32(0xFF)).astype(mx.float32)


def small(shape, seed, shift, dtype):
    """Values k * 2^-shift for whole k from -128 to 127: exact in bfloat16 and float32 alike."""
    return ((low_byte(math.prod(shape), seed) - 128.0) * 2.0 ** -shift).reshape(shape).astype(dtype)


def packed_weights(lead, inputs, bits, group, seed, shift, dtype):
    """A quantized matrix (or stack) of `lead + [inputs]` made in its packed form: every packed word
    from `hashed`, a scale of k * 2^-shift for odd k below 256 per group, and the bias that puts
    the middle level at zero."""
    words, groups = inputs * bits // 32, inputs // group
    rows = math.prod(lead)
    weight = hashed(rows * words, seed).reshape(*lead, words)
    k = mx.bitwise_or(mx.bitwise_and(hashed(rows * groups, seed + 1), u32(0xFF)), u32(1)).astype(mx.float32)
    scales = (k * 2.0 ** -shift).reshape(*lead, groups)
    biases = scales * -(2.0 ** (bits - 1))
    return weight, scales.astype(dtype), biases.astype(dtype)


# The mixture-of-experts block of `moe_block`: the shapes and packings of a large public
# checkpoint's feed-forward layer. `seed` and `shift` of each array are what the tests make it
# again from. The inputs are rows of a pool of `x.pool` tokens made the same way: the first of them
# whose router scores leave no doubt about the experts taken (`clear_rows`).
BLOCK = {
    "experts": 256, "per_token": 8, "hidden": 2048, "inner": 512, "shared": 512,
    "router": {"seed": 11, "shift": 12},
    "switch_mlp": {"bits": 3, "group_size": 64, "shift": 13, "seeds": {"gate_proj": 21, "up_proj": 31, "down_proj": 41}},
    "shared_expert": {"bits": 8, "group_size": 128, "shift": 18,
                      "seeds": {"gate_proj": 51, "up_proj": 61, "down_proj": 71}},
    "shared_expert_gate": {"bits": 8, "group_size": 64, "shift": 18, "seed": 81},
    "x": {"seed": 91, "shift": 6, "pool": 1024, "clear": 0.125},
}


def boundary_gap(gates, k):
    """Per token, how far the last score taken (the `k`th largest) is above the first one left,
    as a share of the former, from the scores as their element type holds them."""
    ranked = mx.sort(gates.astype(mx.float32), axis=-1)
    taken, left = ranked[..., -k], ranked[..., -k - 1]
    return (taken - left) / taken


def clear_rows(b):
    """The rows of the pool of inputs whose router scores, computed in float32 and in bfloat16,
    both have the `per_token`th score at least `x.clear` of itself above the next one.

    Among 256 scores of 8 bits of precision the 8th and 9th of a token are often equal or a unit
    in the last place apart, and which experts a partition then takes is an accident of the
    implementation; a reference must not have such tokens."""
    clear = None
    for dtype in (mx.float32, mx.bfloat16):
        router = small((b["experts"], b["hidden"]), b["router"]["seed"], b["router"]["shift"], dtype)
        pool = small((b["x"]["pool"], b["hidden"]), b["x"]["seed"], b["x"]["shift"], dtype)
        with mx.stream(mx.cpu):
            gap = boundary_gap(mx.softmax(pool @ router.T, axis=-1, precise=True), b["per_token"])
            ok = gap >= b["x"]["clear"]
            clear = ok if clear is None else mx.logical_and(clear, ok)
            mx.eval(clear)
    return [row for row, ok in enumerate(clear.tolist()) if ok]


def moe_block():
    """mlx-lm's Qwen2MoeSparseMoeBlock (a softmax router, the top experts of each token through
    SwitchGLU, and a shared expert behind a sigmoid gate) with 256 experts of 2048 to 512 to 2048
    features, 8 per token, the experts in 3 bits, the shared expert in 8 bits in groups of 128.

    The weights are 300 MB packed and are not stored: `packed_weights` and `small` make them from
    BLOCK, here and in the tests, and `check_*` holds samples of `hashed` for the tests to see
    that they make the same words. Computed on the CPU.
    """
    import types

    import mlx.nn as nn
    from mlx_lm.models.qwen2_moe import Qwen2MoeSparseMoeBlock

    b = BLOCK
    args = types.SimpleNamespace(hidden_size=b["hidden"], moe_intermediate_size=b["inner"],
                                 shared_expert_intermediate_size=b["shared"], num_experts=b["experts"],
                                 num_experts_per_tok=b["per_token"])
    cpu = mx.cpu
    count = 1 << 20
    at = mx.arange(0, count, 257)
    arrays["check_hashed"] = hashed(count, 7)[at]
    arrays["check_small"] = small((count,), 7, 6, mx.bfloat16)[at]
    # three sequences of eight tokens (a prompt chunk: 192 pairs, sorted by expert) and three of
    # one (a decode step: 24 pairs, unsorted)
    shapes = (("prompt", (3, 8, b["hidden"])), ("step", (3, 1, b["hidden"])))
    rows = clear_rows(b)
    assert len(rows) >= 27, len(rows)
    rows = {"prompt": rows[:24], "step": rows[24:27]}

    for dtype_name in ("float32", "bfloat16"):
        dtype = getattr(mx, dtype_name)
        block = Qwen2MoeSparseMoeBlock(args)

        def how(path, module):
            if not hasattr(module, "to_quantized"):
                return False
            for part in ("switch_mlp", "shared_expert_gate", "shared_expert"):
                if path.startswith(part):
                    return {"group_size": b[part]["group_size"], "bits": b[part]["bits"]}
            return False  # the router stays plain, as checkpoints keep it

        nn.quantize(block, class_predicate=how)
        block.gate.weight = small((b["experts"], b["hidden"]), b["router"]["seed"], b["router"]["shift"], dtype)
        for part in ("switch_mlp", "shared_expert"):
            for proj, seed in b[part]["seeds"].items():
                module = getattr(getattr(block, part), proj)
                *lead, _ = module.scales.shape
                inputs = module.scales.shape[-1] * module.group_size
                assert (module.bits, module.group_size) == (b[part]["bits"], b[part]["group_size"])
                module.weight, module.scales, module.biases = packed_weights(
                    lead, inputs, module.bits, module.group_size, seed, b[part]["shift"], dtype)
        gate = block.shared_expert_gate
        gate.weight, gate.scales, gate.biases = packed_weights(
            [1], b["hidden"], gate.bits, gate.group_size, b["shared_expert_gate"]["seed"],
            b["shared_expert_gate"]["shift"], dtype)
        mx.eval(block.parameters())

        pool = small((b["x"]["pool"], b["hidden"]), b["x"]["seed"], b["x"]["shift"], dtype)
        for label, shape in shapes:
            x = pool[mx.array(rows[label])].reshape(shape)
            with mx.stream(cpu):
                out = block(x)
                # the routing, as the block computes it
                gates = mx.softmax(block.gate(x), axis=-1, precise=True)
                k = b["per_token"]
                inds = mx.argpartition(-gates, kth=k - 1, axis=-1)[..., :k]
                scores = mx.take_along_axis(gates, inds, axis=-1)
                gap = mx.min(boundary_gap(gates, k)).item()
            # in this element type, the last expert taken of every token is ahead of the first
            # one left by far more than rounding: the experts are the same on every device
            assert gates.dtype == dtype and gap >= b["x"]["clear"], (label, dtype_name, gap)
            case(f"moe_block_{label}_{dtype_name}", "moe_block", dtype_name,
                 {"rows": rows[label], "shape": list(shape), "gap": gap, "block": b},
                 experts=inds.astype(mx.uint32), weights=scores, output=out)


GROUPS = {
    "reference": [attention, norms, rope, softmax, quantized, gated_delta],
    "kernels": [metal_kernels],
    "moe": [moe],
    "encoders": [encoders],
    "quant": [quant],
    "moe_block": [moe_block],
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
