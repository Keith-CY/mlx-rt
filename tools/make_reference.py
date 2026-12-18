#!/usr/bin/env python3
"""Writes the reference outputs the parity tests compare against.

Run it with the Python MLX of the version pinned in vendor/mlx:

    python -m venv ref && ref/bin/pip install mlx==0.33.0 mlx-lm==0.32.2 numpy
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
tests/quant.rs), `moe_block` (a mixture-of-experts block of mlx-lm at the shapes of a large
checkpoint, its weights made by a formula instead of stored: tests/moe.rs), `ops` (the array
operations beyond a forward pass, one function here per kind: tests/ops_reference.rs), `signal`
(Fourier transforms over several axes and short-time transforms: tests/signal.rs), `host`
(half-precision, bfloat16 and complex values read and written by the host: tests/host_types.rs),
`moe_layouts` (experts stored one layer each or with their gate and up projections in one array, and
the stacks mlx-lm makes of them: tests/moe.rs),
`lora` (mlx-lm's `LoRALinear` and `DoRALinear`, rows with different adapters, and adapter
directories as mlx-lm writes them, into tests/reference/lora/: tests/lora.rs),
`linalg` (`mx.linalg` and the CPU stream: tests/linalg.rs), `files` (`.npy` and `.npz` files, which
it also writes, into tests/reference/files/: tests/files.rs), `functions` (functions exported
with `mx.export_function`, there too: tests/export.rs), `products` (`block_masked_mm` and
`hadamard_transform`: tests/ops_reference.rs) and `written` (a safetensors file and an exported
function that the tests write again themselves: tests/files.rs, tests/export.rs; what the tests
wrote is read back in Python by tools/read_written.py). Every random input comes from a fixed key,
counted from 1 in each group, so a second run on the same machine writes the same values and a
new group leaves the others as they were.
"""
import json
import math
import pathlib
import sys

import mlx.core as mx

PINNED = "0.33.0"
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

def ops_indexing():
    """Writes at positions that are arrays or masks, and the rearrangements NumPy users expect."""
    f32 = "float32"
    a, picked = normal((4, 5)), uniform((4, 5)) > 0
    values = normal((int(picked.sum().item()),))
    out = mx.array(a)
    out[picked] = values
    case("masked_scatter", "masked_scatter", f32, {}, a=a, mask=picked, values=values, output=out)
    # a mask over the rows: whole rows are replaced
    a, rows = normal((4, 5)), mx.array([True, False, True, True])
    values = normal((3, 5))
    out = mx.array(a)
    out[rows] = values
    case("masked_scatter_rows", "masked_scatter", f32, {}, a=a, mask=rows, values=values, output=out)
    a = mx.arange(12).reshape(3, 4)
    picked = a % 3 == 0
    out = mx.array(a)
    out[picked] = -1
    case("masked_scatter_scalar", "masked_scatter", "int32", {}, a=a, mask=picked, values=mx.array(-1), output=out)

    a = normal((3, 6, 4))
    for name, start, axes, size in (
        ("slice_dynamic_one_axis", [2], [1], [3, 3, 4]),
        ("slice_dynamic_two_axes", [1, 3], [0, 1], [2, 2, 4]),
        ("slice_dynamic_last_axis", [1], [-1], [3, 6, 2]),
    ):
        at = mx.array(start)
        case(name, "slice_dynamic", f32, {"axes": axes, "slice_size": size}, a=a, start=at,
             output=mx.slice(a, at, axes, size))
    for name, start, axes, shape in (
        ("slice_update_dynamic_one_axis", [3], [1], (3, 2, 4)),
        ("slice_update_dynamic_two_axes", [1, 2], [0, 2], (2, 6, 2)),
        ("slice_update_dynamic_fewer_dims", [4], [1], (1, 4)),
    ):
        at, update = mx.array(start), normal(shape)
        case(name, "slice_update_dynamic", f32, {"axes": axes}, a=a, update=update, start=at,
             output=mx.slice_update(a, update, at, axes))

    a, update = normal((4, 6)), normal((2, 3))
    window = {"start": [1, 0], "stop": [3, 6], "step": [1, 2]}
    for fn, method in (("add", "add"), ("prod", "multiply"), ("max", "maximum"), ("min", "minimum")):
        case(f"slice_update_{fn}", "slice_update_with", f32, {"fn": fn, **window}, a=a, update=update,
             output=getattr(a.at[1:3, ::2], method)(update))

    a = normal((3, 4, 5))
    case("roll_flat", "roll", f32, {"shifts": [7], "axes": None}, a=a, output=mx.roll(a, 7))
    case("roll_axis", "roll", f32, {"shifts": [-2], "axes": [1]}, a=a, output=mx.roll(a, -2, axis=1))
    case("roll_axes", "roll", f32, {"shifts": [1, -3], "axes": [0, 2]}, a=a, output=mx.roll(a, (1, -3), axis=(0, 2)))
    v, m = normal((4,)), normal((4, 5))
    case("diag_of_vector", "diag", f32, {"k": 1}, a=v, output=mx.diag(v, 1))
    case("diag_of_matrix", "diag", f32, {"k": -1}, a=m, output=mx.diag(m, -1))
    case("diagonal_above", "diagonal", f32, {"offset": 1, "axis1": 0, "axis2": 2}, a=a,
         output=mx.diagonal(a, 1, 0, 2))
    case("diagonal_main", "diagonal", f32, {"offset": 0, "axis1": 1, "axis2": 2}, a=a,
         output=mx.diagonal(a, 0, 1, 2))
    parts = mx.unstack(a, axis=1)
    case("unstack", "unstack", f32, {"axis": 1, "count": len(parts)}, a=a,
         **{f"output_{i}": part for i, part in enumerate(parts)})
    x, y, z = normal((3, 1)), normal((1, 4)), normal((2, 1, 1))
    outs = mx.broadcast_arrays(x, y, z)
    case("broadcast_arrays", "broadcast_arrays", f32, {"count": 3}, a_0=x, a_1=y, a_2=z,
         **{f"output_{i}": out for i, out in enumerate(outs)})
    for rank, x in enumerate((mx.array(2.5), normal((3,)), normal((2, 3)), normal((2, 3, 4)))):
        case(f"atleast_rank_{rank}", "atleast", f32, {}, a=x, output_1=mx.atleast_1d(x), output_2=mx.atleast_2d(x),
             output_3=mx.atleast_3d(x))


def ops_elementwise():
    """The element-wise functions beyond those of a transformer's forward pass."""
    f32 = "float32"
    spread = uniform((4, 6)) * 3
    positive = mx.abs(uniform((4, 6))) * 4 + 0.01
    inside = uniform((4, 6)) * 0.98
    above_one = mx.abs(uniform((4, 6))) * 3 + 1.0
    small = uniform((4, 6)) * 1e-4
    inputs = {
        "log1p": positive - 0.9, "log2": positive, "log10": positive, "expm1": spread, "sign": spread,
        "reciprocal": positive, "trunc": spread * 2, "tan": spread * 0.4, "sinh": spread, "cosh": spread,
        "arcsin": inside, "arccos": inside, "arctan": spread, "arcsinh": spread, "arccosh": above_one,
        "arctanh": inside, "erfinv": inside,
    }
    for fn, x in inputs.items():
        case(f"unary_{fn}", "unary", f32, {"fn": fn}, x=x, output=getattr(mx, fn)(x))
    # near zero, where log1p and expm1 differ from log(1 + x) and exp(x) - 1
    case("unary_log1p_small", "unary", f32, {"fn": "log1p"}, x=small, output=mx.log1p(small))
    case("unary_expm1_small", "unary", f32, {"fn": "expm1"}, x=small, output=mx.expm1(small))
    half = spread.astype(mx.float16)
    case("unary_sinh_float16", "unary", "float16", {"fn": "sinh"}, x=half, output=mx.sinh(half))
    whole = mx.array([[-3, 0, 5], [7, -1, 0]])
    case("unary_sign_int32", "unary", "int32", {"fn": "sign"}, x=whole, output=mx.sign(whole))

    y, x = uniform((4, 6)), uniform((4, 6))
    case("arctan2", "binary", f32, {"fn": "arctan2"}, a=y, b=x, output=mx.arctan2(y, x))
    p, q = uniform((4, 6)) > 0, uniform((4, 6)) > 0
    case("logical_xor", "binary", "bool", {"fn": "logical_xor"}, a=p, b=q, output=mx.logical_xor(p, q))

    edge = mx.array([1.0, -2.5, float("inf"), float("-inf"), float("nan"), 0.0])
    for fn in ("isfinite", "isposinf", "isneginf"):
        case(f"special_{fn}", "special", f32, {"fn": fn}, x=edge, output=getattr(mx, fn)(edge))

    a = mx.array([1.0, 2.0, 100.0, float("inf"), float("-inf"), float("nan"), 0.0, 1e-9])
    b = mx.array([1.000001, 2.1, 100.0005, float("inf"), float("inf"), float("nan"), 1e-9, 0.0])
    for name, rtol, atol, equal_nan in (("default", 1e-5, 1e-8, False), ("loose", 1e-2, 1e-3, True)):
        params = {"rtol": rtol, "atol": atol, "equal_nan": equal_nan}
        case(f"isclose_{name}", "isclose", f32, params, a=a, b=b,
             output=mx.isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan),
             all=mx.allclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan))
    near, nearby = a[:3], a[:3] * 1.001
    case("isclose_all_close", "isclose", f32, {"rtol": 1e-2, "atol": 0.0, "equal_nan": False}, a=near, b=nearby,
         output=mx.isclose(near, nearby, rtol=1e-2, atol=0.0), all=mx.allclose(near, nearby, rtol=1e-2, atol=0.0))
    withnan = mx.array([[1.0, float("nan")], [3.0, 4.0]])
    for name, left, right in (
        ("same", spread, spread + 0), ("one_differs", spread, mx.roll(spread, 1)),
        ("other_shape", spread, spread.reshape(6, 4)), ("nan", withnan, withnan + 0),
    ):
        case(f"array_equal_{name}", "array_equal", f32, {}, a=left, b=right, output=mx.array_equal(left, right),
             output_equal_nan=mx.array_equal(left, right, equal_nan=True))

    n, d = spread * 4, mx.where(uniform((4, 6)) > 0, 1.5, -0.75)
    quotient, remainder = mx.divmod(n, d)
    case("divmod_float32", "divmod", f32, {}, a=n, b=d, quotient=quotient, remainder=remainder)
    n, d = mx.array([7, -7, 7, -7, 0, 9]), mx.array([2, 2, -2, -2, 5, 3])
    quotient, remainder = mx.divmod(n, d)
    case("divmod_int32", "divmod", "int32", {}, a=n, b=d, quotient=quotient, remainder=remainder)


def dtype_name(dtype):
    return str(dtype).split(".")[-1]


def ops_creation():
    """Arrays made from a rule."""
    f32 = "float32"
    for name, n, m, k, dtype in (("square", 4, 4, 0, mx.float32), ("wide_above", 3, 5, 1, mx.float32),
                                 ("tall_below", 5, 3, -2, mx.int32), ("half", 3, 3, 0, mx.float16)):
        params = {"n": n, "m": m, "k": k}
        case(f"eye_{name}", "eye", dtype_name(dtype), params, output=mx.eye(n, m, k, dtype=dtype))
        case(f"tri_{name}", "tri", dtype_name(dtype), params, output=mx.tri(n, m, k, dtype=dtype))
    case("identity", "identity", f32, {"n": 5}, output=mx.identity(5))
    for name, start, stop, num, endpoint, dtype in (
        ("unit", 0.0, 1.0, 11, True, mx.float32), ("down", 3.0, -2.5, 7, True, mx.float32),
        ("one", 2.0, 5.0, 1, True, mx.float32), ("ints", 0.0, 10.0, 5, True, mx.int32),
        ("half", -1.0, 1.0, 9, True, mx.float16), ("open", 0.0, 1.0, 7, False, mx.float32),
    ):
        params = {"start": start, "stop": stop, "num": num, "endpoint": endpoint}
        case(f"linspace_{name}", "linspace", dtype_name(dtype), params,
             output=mx.linspace(start, stop, num, endpoint=endpoint, dtype=dtype))
    x, y, z = normal((3,)), normal((4,)), normal((2,))
    for sparse in (False, True):
        for indexing in ("xy", "ij"):
            outs = mx.meshgrid(x, y, z, sparse=sparse, indexing=indexing)
            case(f"meshgrid_{indexing}{'_sparse' if sparse else ''}", "meshgrid", f32,
                 {"sparse": sparse, "indexing": indexing}, a_0=x, a_1=y, a_2=z,
                 **{f"output_{i}": out for i, out in enumerate(outs)})
    for name, a in (("float16", normal((2, 3), mx.float16)), ("int32", mx.arange(6).reshape(3, 2))):
        fill = mx.array(2.5)
        case(f"like_{name}", "like", name, {}, a=a, fill=fill, zeros=mx.zeros_like(a), ones=mx.ones_like(a),
             full=mx.full_like(a, fill))


def ops_reductions():
    """Scans, order statistics and searches."""
    f32 = "float32"
    a = uniform((3, 5)) + 1.2
    for fn in ("cumprod", "cummax", "cummin", "logcumsumexp"):
        python = getattr(mx, fn)
        for axis, reverse, inclusive in ((1, False, True), (0, True, True), (-1, False, False)):
            name = f"{fn}_axis_{axis % 2}{'_reverse' if reverse else ''}{'' if inclusive else '_exclusive'}"
            case(name, "scan", f32, {"fn": fn, "axis": axis, "reverse": reverse, "inclusive": inclusive}, a=a,
                 output=python(a, axis=axis, reverse=reverse, inclusive=inclusive))
    whole = mx.array([[3, 1, 2, 5], [4, 4, 0, 1]])
    case("cumprod_int32", "scan", "int32", {"fn": "cumprod", "axis": 1, "reverse": False, "inclusive": True}, a=whole,
         output=mx.cumprod(whole, axis=1))

    odd, even = normal((3, 5, 4)), normal((4, 6))
    for name, x, axes, keep in (
        ("all", odd, None, False), ("axis_1", odd, [1], False), ("axis_2_keep", odd, [2], True),
        ("axes_0_2", odd, [0, 2], False), ("even_axis_1", even, [1], False), ("even_all", even, None, True),
        ("int32", whole, [1], False),
    ):
        axis = None if axes is None else (axes[0] if len(axes) == 1 else axes)
        case(f"median_{name}", "median", dtype_name(x.dtype), {"axes": axes, "keep_dims": keep}, a=x,
             output=mx.median(x, axis=axis, keepdims=keep))
    withnan = mx.array([[1.0, float("nan"), 3.0], [2.0, 0.5, 4.0]])
    case("median_nan", "median_nan", f32, {}, a=withnan, output=mx.median(withnan, axis=1))

    sparse = mx.where(uniform((3, 4, 5)) > 0.2, uniform((3, 4, 5)), 0.0)
    for name, axes, keep in (("all", None, False), ("axis_1", [1], True), ("axes_0_2", [0, 2], False)):
        axis = None if axes is None else (axes[0] if len(axes) == 1 else axes)
        case(f"count_nonzero_{name}", "count_nonzero", f32, {"axes": axes, "keep_dims": keep}, a=sparse,
             output=mx.count_nonzero(sparse, axis=axis, keepdims=keep))

    for name, n, axis in (("first", 1, -1), ("second_axis_0", 2, 0), ("none", 0, 1)):
        case(f"diff_{name}", "diff", f32, {"n": n, "axis": axis}, a=odd, output=mx.diff(odd, n=n, axis=axis))
    case("diff_int32", "diff", "int32", {"n": 1, "axis": 1}, a=whole, output=mx.diff(whole, n=1, axis=1))
    for name, x, offset, axis1, axis2 in (("matrix", even, 0, 0, 1), ("above", even, 1, 0, 1),
                                          ("last_two", odd, -1, 1, 2), ("int32", whole, 0, 0, 1)):
        case(f"trace_{name}", "trace", dtype_name(x.dtype), {"offset": offset, "axis1": axis1, "axis2": axis2}, a=x,
             output=mx.trace(x, offset=offset, axis1=axis1, axis2=axis2))

    ordered = mx.sort(mx.round(uniform((12,)) * 5))
    wanted = mx.round(uniform((3, 4)) * 6)
    for side in ("left", "right"):
        case(f"searchsorted_{side}", "searchsorted", f32, {"right": side == "right"}, a=ordered, values=wanted,
             output=mx.searchsorted(ordered, wanted, side=side))
    # picking a token by a uniform draw: the cumulative probabilities, searched
    cumulative = mx.cumsum(mx.softmax(normal((16,))))
    draws = mx.abs(uniform((8,)))
    case("searchsorted_cdf", "searchsorted", f32, {"right": True}, a=cumulative, values=draws,
         output=mx.searchsorted(cumulative, draws, side="right"))

    tokens = mx.array([[5, 2, 9, 2], [7, 5, 5, 0], [9, 9, 2, 3]])
    for name, size, fill in (("exact", 6, None), ("padded", 9, None), ("padded_fill", 9, -1), ("cut", 4, None)):
        kwargs = {} if fill is None else {"fill_value": fill}
        values, index, inverse, counts = mx.unique(tokens, size, return_index=True, return_inverse=True,
                                                   return_counts=True, **kwargs)
        roles = {} if fill is None else {"fill": mx.array(fill)}
        case(f"unique_{name}", "unique", "int32", {"size": size}, a=tokens, values=values, index=index,
             inverse=inverse, counts=counts, **roles)
    reals = mx.round(normal((20,)) * 2) / 2
    values, index, inverse, counts = mx.unique(reals, 12, return_index=True, return_inverse=True, return_counts=True)
    case("unique_float32", "unique", f32, {"size": 12}, a=reals, values=values, index=index, inverse=inverse,
         counts=counts)


def ops_products():
    """Products beyond matmul and einsum. Computed on the CPU, as the products of `moe` are, except
    those with both sides quantized, which MLX computes in one piece only on the GPU: their
    reference is the product of the two sides unpacked, on the CPU."""
    f32 = "float32"
    cpu = mx.cpu
    a, b = normal((3, 4, 5)), normal((4, 5, 6))
    case("tensordot_two", "tensordot", f32, {"axes": 2}, a=a, b=b, output=mx.tensordot(a, b, 2, stream=cpu))
    b = normal((5, 2))
    case("tensordot_one", "tensordot", f32, {"axes": 1}, a=a, b=b, output=mx.tensordot(a, b, 1, stream=cpu))
    b = normal((2, 3))
    case("tensordot_none", "tensordot", f32, {"axes": 0}, a=a, b=b, output=mx.tensordot(a, b, 0, stream=cpu))
    b = normal((5, 3, 2))
    case("tensordot_axes", "tensordot_axes", f32, {"axes_a": [0, 2], "axes_b": [1, 0]}, a=a, b=b,
         output=mx.tensordot(a, b, ([0, 2], [1, 0]), stream=cpu))
    u, v = normal((5,)), normal((7,))
    case("outer", "outer", f32, {}, a=u, b=v, output=mx.outer(u, v, stream=cpu))
    u, v = normal((2, 3)), normal((4,))
    # MLX 0.33 takes vectors only; the library flattens first, as it always said it does
    case("outer_flattened", "outer", f32, {}, a=u, b=v, output=mx.outer(u.flatten(), v.flatten(), stream=cpu))
    u, v = normal((16,)), normal((16,))
    case("inner_vectors", "inner", f32, {}, a=u, b=v, output=mx.inner(u, v, stream=cpu))
    u, v = normal((3, 16)), normal((2, 4, 16))
    case("inner_batched", "inner", f32, {}, a=u, b=v, output=mx.inner(u, v, stream=cpu))
    u, v = normal((3, 16, 4)), normal((1, 16, 1))
    case("vecdot_axis_1", "vecdot", f32, {"axis": 1}, a=u, b=v, output=mx.vecdot(u, v, axis=1, stream=cpu))
    u, v = normal((3, 16)), normal((3, 16))
    case("vecdot_last", "vecdot", f32, {"axis": -1}, a=u, b=v, output=mx.vecdot(u, v, stream=cpu))
    c, a, b = normal((6,)), normal((4, 16)), normal((16, 6))
    case("addmm", "addmm", f32, {"alpha": 1.0, "beta": 1.0}, c=c, a=a, b=b, output=mx.addmm(c, a, b, stream=cpu))
    case("addmm_scaled", "addmm", f32, {"alpha": 0.5, "beta": -2.0}, c=c, a=a, b=b,
         output=mx.addmm(c, a, b, alpha=0.5, beta=-2.0, stream=cpu))
    half = [t.astype(mx.float16) for t in (c, a, b)]
    case("addmm_float16", "addmm", "float16", {"alpha": 1.0, "beta": 1.0}, c=half[0], a=half[1], b=half[2],
         output=mx.addmm(*half, stream=cpu))
    a, b = normal((2, 3)), normal((4, 2))
    case("kron", "kron", f32, {}, a=a, b=b, output=mx.kron(a, b, stream=cpu))
    a, b = normal((3,)), normal((2, 2, 2))
    case("kron_ranks", "kron", f32, {}, a=a, b=b, output=mx.kron(a, b, stream=cpu))

    # both sides quantized: 8 rows of 64 features times a matrix to 32
    for mode in ("nvfp4", "mxfp4", "mxfp8"):
        x, w = normal((8, 64)), normal((32, 64))
        packed, scales = mx.quantize(w, mode=mode)
        x_hat = mx.dequantize(*mx.quantize(x, mode=mode), mode=mode, dtype=mx.float32)
        w_hat = mx.dequantize(packed, scales, mode=mode, dtype=mx.float32)
        unpacked = mx.matmul(x_hat, w_hat.T, stream=cpu)
        case(f"qqmm_{mode}", "qqmm", f32, {"mode": mode, "global": False}, x=x, w=w, packed=packed, scales=scales,
             unpacked=unpacked, output=mx.qqmm(x, packed, scales, mode=mode),
             output_plain_w=mx.qqmm(x, w, mode=mode))
    x, w = normal((8, 64)), normal((32, 64))
    scale_x, scale_w = mx.max(mx.abs(x)), mx.max(mx.abs(w))
    packed, scales = mx.quantize(w, mode="nvfp4", global_scale=scale_w)
    x_hat = mx.dequantize(*mx.quantize(x, mode="nvfp4", global_scale=scale_x), mode="nvfp4", dtype=mx.float32,
                          global_scale=scale_x)
    w_hat = mx.dequantize(packed, scales, mode="nvfp4", dtype=mx.float32, global_scale=scale_w)
    case("qqmm_nvfp4_global", "qqmm", f32, {"mode": "nvfp4", "global": True}, x=x, w=w, packed=packed, scales=scales,
         scale_x=scale_x, scale_w=scale_w, unpacked=mx.matmul(x_hat, w_hat.T, stream=cpu),
         output=mx.qqmm(x, packed, scales, mode="nvfp4", global_scale_x=scale_x, global_scale_w=scale_w),
         output_plain_w=mx.qqmm(x, w, mode="nvfp4", global_scale_x=scale_x, global_scale_w=scale_w))

    # six tokens, each to one of three experts
    for mode in ("nvfp4", "mxfp8"):
        x, w = normal((6, 1, 64)), normal((3, 32, 64))
        rhs = mx.array([2, 0, 1, 1, 2, 0], dtype=mx.uint32)
        packed, scales = mx.quantize(w, mode=mode)
        x_hat = mx.dequantize(*mx.quantize(x, mode=mode), mode=mode, dtype=mx.float32)
        w_hat = mx.dequantize(packed, scales, mode=mode, dtype=mx.float32)
        unpacked = mx.matmul(x_hat, mx.swapaxes(w_hat, -1, -2)[rhs], stream=cpu)
        case(f"gather_qqmm_{mode}", "gather_qqmm", f32, {"mode": mode, "sorted": False}, x=x, packed=packed,
             scales=scales, rhs=rhs, unpacked=unpacked,
             output=mx.gather_qqmm(x, packed, scales, rhs_indices=rhs, mode=mode))
        # the rows put in the order of their experts, as moe::sort_by_expert does
        order = mx.argsort(rhs)
        rows, experts = x[order], rhs[order]
        case(f"gather_qqmm_{mode}_sorted", "gather_qqmm", f32, {"mode": mode, "sorted": True}, x=rows, packed=packed,
             scales=scales, rhs=experts, unpacked=unpacked[order],
             output=mx.gather_qqmm(rows, packed, scales, rhs_indices=experts, mode=mode, sorted_indices=True))


def ops_random():
    """Draws with a key: the same key gives the same values in Python and here."""
    for name, dtype in (("float32", mx.float32), ("float16", mx.float16)):
        seed = next(seeds)
        case(f"gumbel_{name}", "gumbel", name, {"seed": seed, "shape": [4, 5]},
             output=mx.random.gumbel((4, 5), dtype=dtype, key=mx.random.key(seed)))
        seed = next(seeds)
        case(f"truncated_normal_{name}", "truncated_normal", name,
             {"seed": seed, "shape": [6, 5], "lower": -0.5, "upper": 1.5},
             output=mx.random.truncated_normal(-0.5, 1.5, (6, 5), dtype=dtype, key=mx.random.key(seed)))
    seed = next(seeds)
    case("bernoulli", "bernoulli", "bool", {"seed": seed, "shape": [8, 8], "p": 0.3},
         output=mx.random.bernoulli(0.3, (8, 8), key=mx.random.key(seed)))
    seed, p = next(seeds), mx.abs(uniform((5, 6)))
    case("bernoulli_each", "bernoulli_each", "bool", {"seed": seed}, p=p,
         output=mx.random.bernoulli(p, key=mx.random.key(seed)))
    for name, low, high, dtype in (("int32", -5, 20, mx.int32), ("uint8", 0, 200, mx.uint8),
                                   ("int64", 0, 50000, mx.int64)):
        seed = next(seeds)
        case(f"randint_{name}", "randint", name, {"seed": seed, "shape": [6, 7], "low": low, "high": high},
             output=mx.random.randint(low, high, (6, 7), dtype=dtype, key=mx.random.key(seed)))
    seed = next(seeds)
    case("permutation", "permutation", "uint32", {"seed": seed, "count": 24},
         output=mx.random.permutation(24, key=mx.random.key(seed)))
    seed, x = next(seeds), normal((6, 4))
    for axis in (0, 1):
        case(f"shuffle_axis_{axis}", "shuffle", "float32", {"seed": seed, "axis": axis}, x=x,
             output=mx.random.permutation(x, axis=axis, key=mx.random.key(seed)))


def ops_nn():
    """The activations of mlx.nn beyond those of `encoders`, and the positional encodings that are
    computed rather than learned."""
    import mlx.nn as nn

    x32 = uniform((4, 9)) * 5
    xs = {"float32": x32, "float16": (uniform((4, 9)) * 5).astype(mx.float16),
          "bfloat16": (uniform((4, 9)) * 5).astype(mx.bfloat16)}
    plain = ("relu6", "mish", "hardswish", "selu", "log_sigmoid", "softsign")
    for name, x in xs.items():
        for fn in plain:
            case(f"{fn}_{name}", "activation", name, {"fn": fn}, x=x, output=getattr(nn, fn)(x))
    for name, x in xs.items():
        for fn, number in (("leaky_relu", 0.01), ("leaky_relu", 0.2), ("elu", 1.0), ("elu", 0.7), ("celu", 1.0),
                           ("celu", 1.6), ("softshrink", 0.5), ("softshrink", 1.25), ("hard_shrink", 0.5),
                           ("hard_shrink", 2.0), ("step", 0.0), ("step", 1.5)):
            case(f"{fn}_{number}_{name}", "activation_with", name, {"fn": fn, "number": number}, x=x,
                 output=getattr(nn, fn)(x, number))
        case(f"hard_tanh_{name}", "hard_tanh", name, {"min_val": -1.0, "max_val": 2.5}, x=x,
             output=nn.hard_tanh(x, -1.0, 2.5))
        for axis in (-1, 0):
            case(f"log_softmax_axis_{axis % 2}_{name}", "along_axis", name, {"fn": "log_softmax", "axis": axis}, x=x,
                 output=nn.log_softmax(x, axis=axis))
            case(f"softmin_axis_{axis % 2}_{name}", "along_axis", name, {"fn": "softmin", "axis": axis}, x=x,
                 output=nn.softmin(x, axis=axis))
    # a large element next to small ones, where x - logsumexp(x) would lose the normalizer
    steep = mx.array([[1000.0, 0.0, -1000.0, 999.5], [-30.0, -31.0, -29.5, -100.0]])
    case("log_softmax_steep", "along_axis", "float32", {"fn": "log_softmax", "axis": -1}, x=steep,
         output=nn.log_softmax(steep))
    whole = mx.array([[-7, -1, 0, 2, 9]])
    for fn in ("relu6", "hardswish", "softsign"):
        case(f"{fn}_int32", "activation", "int32", {"fn": fn}, x=whole, output=getattr(nn, fn)(whole))
    case("leaky_relu_int32", "activation_with", "int32", {"fn": "leaky_relu", "number": 0.5}, x=whole,
         output=nn.leaky_relu(whole, 0.5))
    for name, x in xs.items():
        one = mx.array([0.25]).astype(x.dtype)
        case(f"prelu_one_{name}", "prelu", name, {}, x=x, alpha=one, output=nn.prelu(x, one))
    per_channel = mx.abs(uniform((9,)))
    case("prelu_per_channel", "prelu", "float32", {}, x=x32, alpha=per_channel, output=nn.prelu(x32, per_channel))

    positions = mx.arange(12)
    times = mx.abs(uniform((3, 5))) * 100
    for name, x, dims, kwargs in (
        ("defaults", positions, 16, {}),
        ("times", times, 32, {}),
        ("two_dims", positions, 2, {}),
        ("cos_first", times, 8, {"cos_first": True}),
        ("full_turns", times, 8, {"full_turns": True, "scale": 1.0}),
        ("frequencies", positions, 64, {"min_freq": 1e-5, "max_freq": 10.0, "scale": 0.25}),
        ("float16_positions", times.astype(mx.float16), 8, {}),
    ):
        params = {"dims": dims, "min_freq": kwargs.get("min_freq", 0.0001), "max_freq": kwargs.get("max_freq", 1.0),
                  "scale": kwargs.get("scale"), "cos_first": kwargs.get("cos_first", False),
                  "full_turns": kwargs.get("full_turns", False)}
        case(f"sinusoidal_{name}", "sinusoidal", "float32", params, x=x,
             output=nn.SinusoidalPositionalEncoding(dims, **kwargs)(x))

    for name, queries, keys, heads, offset, dtype in (
        ("eight_heads", 6, 6, 8, 0, mx.float32), ("six_heads", 5, 7, 6, 0, mx.float32),
        ("one_head", 4, 4, 1, 0, mx.float32), ("offset", 9, 9, 4, 6, mx.float32),
        ("twelve_heads_float16", 6, 6, 12, 0, mx.float16),
    ):
        params = {"queries": queries, "keys": keys, "heads": heads, "offset": offset}
        case(f"alibi_{name}", "alibi", dtype_name(dtype), params,
             output=nn.ALiBi.create_alibi_matrix(queries, keys, heads, offset=offset, dtype=dtype))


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
    transform and its inverse (`mx.fft.stft`, `mx.fft.istft`), and the logarithm of a
    short-time transform's power as an audio front end takes it. Complex results as their real and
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

        # the front end of an audio encoder up to its mel filters: the power of the short-time
        # transform and its logarithm, above a floor that leaves out the bins whose power is
        # mostly rounding
        x = uniform((800,))
        spectrum = mx.fft.stft(x, n_fft=64, hop_length=16, window=hann)
        power = mx.square(mx.real(spectrum)) + mx.square(mx.imag(spectrum))
        floor = 1.0
        case("log_power", "log_power", f32, {"n_fft": 64, "hop_length": 16, "floor": floor}, x=x, window=hann,
             output=mx.log10(mx.maximum(power, floor)))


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


def block_products():
    """`block_masked_mm` and `hadamard_transform`, on the CPU as the other products are."""
    f32 = "float32"
    cpu = mx.cpu

    def mask(shape):
        return mx.random.bernoulli(0.6, shape, key=mx.random.key(next(seeds)))

    def masked(name, dtype, a, b, block, **masks):
        # on the CPU MLX has this product in float32 only: other types are computed there from
        # the same values as float32, and rounded
        wide = [t.astype(mx.float32) for t in (a, b)]
        out = mx.block_masked_mm(*wide, block, **masks, stream=cpu)
        # a mask that left nothing, or everything, would test nothing
        plain = mx.matmul(*wide, stream=cpu)
        assert mx.any(out != 0).item() and mx.abs(out - plain).max().item() > 0.1, name
        case(name, "block_masked_mm", dtype, {"block_size": block}, a=a, b=b, output=out.astype(a.dtype), **masks)

    # 32: the last block of every axis is a partial one (70 = 2 * 32 + 6, 100 = 3 * 32 + 4, 40 = 32 + 8)
    a, b = normal((70, 100)), normal((100, 40))
    masked("block_masked_mm_out", f32, a, b, 32, mask_out=mask((3, 2)))
    masked("block_masked_mm_lhs", f32, a, b, 32, mask_lhs=mask((3, 4)))
    masked("block_masked_mm_rhs", f32, a, b, 32, mask_rhs=mask((4, 2)))
    masked("block_masked_mm_operands", f32, a, b, 32, mask_lhs=mask((3, 4)), mask_rhs=mask((4, 2)))
    masked("block_masked_mm_all", f32, a, b, 32, mask_out=mask((3, 2)), mask_lhs=mask((3, 4)), mask_rhs=mask((4, 2)))
    # 64, two products at once, one mask shared by both and the others one per product
    a, b = normal((2, 130, 64)), normal((2, 64, 200))
    masked("block_masked_mm_batched", f32, a, b, 64, mask_out=mask((2, 3, 4)), mask_lhs=mask((3, 1)),
           mask_rhs=mask((2, 1, 4)))
    # masks that are numbers multiply their blocks; zeros among them
    a, b = normal((64, 96)), normal((96, 64))
    weights = [uniform(shape) * mask(shape) for shape in ((2, 2), (2, 3), (3, 2))]
    masked("block_masked_mm_weights", f32, a, b, 32, mask_out=weights[0], mask_lhs=weights[1], mask_rhs=weights[2])
    # a vector on the right: a matrix of one column, the masks without that axis
    a, v = normal((70, 100)), normal((100,))
    masked("block_masked_mm_vector", f32, a, v, 32, mask_lhs=mask((3, 4)), mask_rhs=mx.array([True, False, True, True]))
    a, b = normal((40, 64), mx.float16), normal((64, 70), mx.float16)
    masked("block_masked_mm_float16", "float16", a, b, 32, mask_out=mask((2, 3)), mask_lhs=mask((2, 2)))

    def hadamard(name, dtype, x, scale=None):
        out = mx.hadamard_transform(x, scale, stream=cpu)
        case(name, "hadamard_transform", dtype, {"scale": scale}, x=x, output=out)

    # powers of two, and the other lengths MLX has: 12, 20 and 28 times one
    for n in (2, 8, 64, 1024, 12, 48, 40, 224):
        hadamard(f"hadamard_{n}", f32, normal((3, n)))
    x = normal((2, 3, 16))
    hadamard("hadamard_unscaled", f32, x, 1.0)
    hadamard("hadamard_scaled", f32, x, 0.5)
    hadamard("hadamard_float16", "float16", normal((4, 32), mx.float16))
    hadamard("hadamard_bfloat16", "bfloat16", normal((4, 24), mx.bfloat16))
    # whole numbers are transformed as float32
    hadamard("hadamard_int32", f32, mx.arange(-8, 8, dtype=mx.int32).reshape(2, 8))
    hadamard("hadamard_one", f32, normal((5, 1)))


def written():
    """What the tests of writing files compare with, in tests/reference/files/: a safetensors file
    of one array (with one array the bytes of the file are a function of its contents), and a
    function with optional keyword arguments exported for four kinds of input with `mx.exporter`,
    which the tests export again themselves."""
    out = OUT / "files"
    out.mkdir(exist_ok=True)
    w = normal((2, 3))
    metadata = {"made": "by Python MLX"}
    mx.save_safetensors(str(out / "one.safetensors"), {"w": w}, metadata)
    case("one", "safetensors", "float32", {"file": "one.safetensors", "metadata": metadata}, w=w)

    bias = normal((3,))
    # as values, as in `functions`
    mx.eval(bias)

    def affine(x, scale=None, shift=None):
        y = x + bias
        if scale is not None:
            y = y * scale
        if shift is not None:
            y = y + shift
        return y

    x, wide = normal((2, 3)), normal((4, 2, 3))
    scale, shift, wide_shift = mx.array(0.5), normal((3,)), normal((2, 3))
    traces = (("plain", x, {}), ("scaled", x, {"scale": scale}), ("both", x, {"scale": scale, "shift": shift}),
              ("wide", wide, {"shift": wide_shift}))
    with mx.exporter(str(out / "named_traces.mlxfn"), affine) as exporter:
        for _, first, named in traces:
            exporter(first, **named)
    for name, first, named in traces:
        with mx.stream(mx.cpu):
            result = affine(first, **named)
            mx.eval(result)
        case(f"named_traces_{name}", "named_traces", "float32", {"file": "named_traces.mlxfn", "named": sorted(named)},
             x=first, bias=bias, output=result, **named)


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


def moe_layouts():
    """Experts as checkpoints store them when not as one stack per projection, and what mlx-lm
    makes of them when it loads the checkpoint.

    One layer each, as its checkpoint names the arrays, under `<case>.file.`; the stacks mlx-lm
    builds from them under `<case>.stacked.`; and the output of mlx-lm's `SwitchGLU` with those
    stacks, computed on the CPU as in `moe`.
    """
    import types
    import mlx.nn as nn
    import mlx.utils as mlx_utils
    from mlx_lm.models import mixtral
    from mlx_lm.models.switch_layers import SwitchGLU

    cpu = mx.cpu
    experts, hidden, inner, tokens = 4, 64, 64, 40
    PROJECTIONS = ("gate_proj", "down_proj", "up_proj")

    def run(name, layout, layer, file, stacked, **params):
        x = normal((tokens, layer.gate_proj.input_dims))
        inds = mx.random.randint(0, experts, (tokens, 2), key=mx.random.key(next(seeds))).astype(mx.uint32)
        with mx.stream(cpu):
            out = layer(x, inds)
        roles = {f"file.{k}": v for k, v in file.items()} | {f"stacked.{k}": v for k, v in stacked.items()}
        case(name, layout, "float32", {"experts": experts, **params}, x=x, experts=inds, output=out, **roles)

    def glu(stacked, hidden=hidden, inner=inner, how=None, bias=False):
        layer = SwitchGLU(hidden, inner, experts, bias=bias)
        if how:
            nn.quantize(layer, **how)
        layer.load_weights(list(stacked.items()), strict=True)
        return layer

    # One linear layer per expert, as conversions of Mixtral made before mlx-lm kept the experts
    # stacked name them: plain in float16, packed in 4 bits, and packed as mxfp4. mlx-lm's Mixtral
    # stacks them when it loads the checkpoint (`Model.sanitize`).
    model = types.SimpleNamespace(args=types.SimpleNamespace(
        tie_word_embeddings=False, num_hidden_layers=1, num_local_experts=experts))
    for label, how in (("plain", None), ("q4", {"group_size": 64, "bits": 4, "mode": "affine"}),
                       ("mxfp4", {"group_size": 32, "bits": 4, "mode": "mxfp4"})):
        file = {}
        for e in range(experts):
            for proj, (outs, ins) in (("w1", (inner, hidden)), ("w2", (hidden, inner)), ("w3", (inner, hidden))):
                linear = nn.Linear(ins, outs, bias=False)
                linear.weight = normal((outs, ins), mx.float16) * 0.25
                if how:
                    linear = nn.QuantizedLinear.from_linear(linear, **how)
                for key, value in linear.parameters().items():
                    file[f"experts.{e}.{proj}.{key}"] = value
        sanitized = mixtral.Model.sanitize(
            model, {f"model.layers.0.block_sparse_moe.{k}": v for k, v in file.items()})
        stacked = {k.removeprefix("model.layers.0.block_sparse_moe.switch_mlp."): v for k, v in sanitized.items()}
        assert len(stacked) == 3 * len(linear.parameters()), sorted(stacked)
        run(f"per_expert_{label}", "per_expert", glu(stacked, how=how), file, stacked,
            projections={"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}, **(how or {}))

    # the same with a bias vector for each expert's layers, stacked as the weights are
    small_hidden, small_inner = 32, 16
    file, stacked = {}, {}
    for proj in PROJECTIONS:
        outs, ins = (small_hidden, small_inner) if proj == "down_proj" else (small_inner, small_hidden)
        for e in range(experts):
            file[f"experts.{e}.{proj}.weight"] = normal((outs, ins)) * 0.25
            file[f"experts.{e}.{proj}.bias"] = normal((outs,))
        for key in ("weight", "bias"):
            stacked[f"{proj}.{key}"] = mx.stack([file[f"experts.{e}.{proj}.{key}"] for e in range(experts)])
    run("per_expert_bias", "per_expert", glu(stacked, small_hidden, small_inner, bias=True), file, stacked,
        projections={p: p for p in PROJECTIONS})

    # Packed as nvfp4 with a scale for each expert's matrix beside the scales of its groups, as
    # mlx-lm's conversion packs stacks of experts when asked to (`quantize_model` with
    # `global_scale`): each stack has a `global_scale` array, and the config an entry that says so.
    # The experts differ in size by powers of two, so that their scales do. MLX computes with such
    # scales on the GPU only; the reference output is the plain layer of the unpacked matrices on
    # the CPU, and mlx-lm's own output on the GPU is kept beside it.
    from mlx_lm.utils import quantize_model
    mx.random.seed(next(seeds))
    layer = SwitchGLU(hidden, inner, experts)
    sizes = (2.0 ** mx.arange(-2, experts - 2))[:, None, None]
    for proj in PROJECTIONS:
        module = getattr(layer, proj)
        module.weight = normal(module.weight.shape) * 0.25 * sizes
    _, config = quantize_model(layer, {}, group_size=16, bits=4, mode="nvfp4", global_scale=True)
    file = {f"experts.{k}": v for k, v in mlx_utils.tree_flatten(layer.parameters()) if v is not None}
    assert sorted(k.rpartition(".")[2] for k in file) == sorted(["weight", "scales", "global_scale"] * 3), sorted(file)
    unpacked = {}
    for proj in PROJECTIONS:
        module = getattr(layer, proj)
        unpacked[f"{proj}.weight"] = mx.stack([
            mx.dequantize(module.weight[e], module.scales[e], group_size=16, bits=4, mode="nvfp4",
                          global_scale=module.global_scale[e], dtype=mx.float32)
            for e in range(experts)])
    plain = glu(unpacked)
    for tokens_here in (4, 40):
        x = normal((tokens_here, hidden))
        inds = mx.random.randint(0, experts, (tokens_here, 2), key=mx.random.key(next(seeds))).astype(mx.uint32)
        with mx.stream(cpu):
            out = plain(x, inds)
        stored = {f"file.{k}": v for k, v in file.items()} if tokens_here == 4 else {}
        case(f"expert_scales_{tokens_here}", "expert_scales", "float32",
             {"experts": experts, "tokens": tokens_here, "weights": "expert_scales_4",
              "quantization": {f"experts.{k}" if isinstance(v, dict) else k: v
                               for k, v in config["quantization"].items()}},
             x=x, experts=inds, output=out, output_mlx_lm=layer(x, inds), **stored)

    # The gate and up projections of every expert in one array, the gate's rows first, beside a
    # stack of down projections: the layout of the checkpoints of Qwen3.5's and Gemma 4's
    # mixture-of-experts models as published. mlx-lm halves the array along its rows
    # (`gemma4_text.Model.sanitize`, `qwen3_5_moe.Model.sanitize`).
    file = {"experts.gate_up_proj": normal((experts, 2 * small_inner, small_hidden), mx.bfloat16) * 0.25,
            "experts.down_proj": normal((experts, small_hidden, small_inner), mx.bfloat16) * 0.25}
    gate, up = map(mx.contiguous, mx.split(file["experts.gate_up_proj"], 2, axis=-2))
    stacked = {"gate_proj.weight": gate, "up_proj.weight": up, "down_proj.weight": file["experts.down_proj"]}
    run("fused_rows", "fused", glu(stacked, small_hidden, small_inner), file, stacked)

    # The same two projections side by side along the last axis of matrices stored inputs first,
    # as Llama 4's checkpoints have them (`llama4.Model.sanitize`).
    file = {"experts.gate_up_proj": normal((experts, small_hidden, 2 * small_inner), mx.bfloat16) * 0.25,
            "experts.down_proj": normal((experts, small_inner, small_hidden), mx.bfloat16) * 0.25}
    gate, up = mx.split(file["experts.gate_up_proj"], 2, axis=-1)
    stacked = {"gate_proj.weight": mx.swapaxes(gate, 1, 2), "up_proj.weight": mx.swapaxes(up, 1, 2),
               "down_proj.weight": mx.swapaxes(file["experts.down_proj"], 1, 2)}
    run("fused_columns", "fused", glu(stacked, small_hidden, small_inner), file, stacked)


def lora():
    """mlx-lm's LoRALinear and DoRALinear over plain and quantized layers, rows of one batch with
    different adapters, and adapter directories as mlx-lm writes and loads them.

    The products are computed on the CPU, as in `moe`. The directories go to
    tests/reference/lora/: `<case>/` as `mlx_lm.lora` leaves one (the trainable parameters of a
    model whose layers `linear_to_lora_layers` converted, and the config), and `<case>_peft/` with
    the same adapter in PEFT's layout (matrices transposed, `lora_alpha` in place of the scale),
    written here by that rule and not by PEFT. The expected output of a directory is that of the
    model after mlx-lm's `load_adapters`.
    """
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.dora import DoRALinear
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters

    cpu = mx.cpu
    inputs, outputs = 64, 24

    def base(dtype, packing, bias=True):
        linear = nn.Linear(inputs, outputs, bias=bias)
        linear.weight = normal((outputs, inputs), dtype) / 4
        if bias:
            linear.bias = normal((outputs,), dtype)
        if packing is not None:
            linear = nn.QuantizedLinear.from_linear(linear, group_size=packing[1], bits=packing[0])
        return linear

    def adapted(linear, rank, scale, dora):
        layer = (DoRALinear if dora else LoRALinear).from_base(linear, r=rank, scale=scale)
        layer.lora_a = uniform((inputs, rank)) / 4
        layer.lora_b = uniform((rank, outputs)) / 4
        if dora:
            layer.m = layer.m * (1 + uniform((outputs,)) / 4)
        return layer

    def layer_arrays(prefix, linear):
        out = {f"{prefix}weight": linear.weight}
        if "bias" in linear:
            out[f"{prefix}bias"] = linear.bias
        if isinstance(linear, nn.QuantizedLinear):
            out[f"{prefix}scales"], out[f"{prefix}biases"] = linear.scales, linear.biases
        return out

    def adapter_arrays(prefix, layer):
        out = {f"{prefix}lora_a": layer.lora_a, f"{prefix}lora_b": layer.lora_b}
        if isinstance(layer, DoRALinear):
            out[f"{prefix}m"] = layer.m
        return out

    # one adapter for every row: the layer of mlx-lm itself
    variants = [("float32", None), ("bfloat16", None), ("float32", (4, 64)), ("float32", (8, 32)),
                ("bfloat16", (4, 64))]
    for dtype_name, packing in variants:
        dtype = getattr(mx, dtype_name)
        for dora in (False, True):
            linear = base(dtype, packing)
            layer = adapted(linear, 4, 2.5, dora)
            x, x3 = normal((5, inputs), dtype), normal((2, 3, inputs), dtype)
            with mx.stream(cpu):
                output, output3, plain = layer(x), layer(x3), linear(x)
            packed = "plain" if packing is None else f"{packing[0]}_bit_{packing[1]}"
            params = {"rank": 4, "scale": 2.5, "dora": dora,
                      "bits": packing and packing[0], "group_size": packing and packing[1]}
            case(f"{'dora' if dora else 'lora'}_{packed}_{dtype_name}", "adapted_linear", dtype_name, params,
                 x=x, x3=x3, output=output, output3=output3, plain=plain,
                 **layer_arrays("", linear), **adapter_arrays("", layer))

    # rows with different adapters, of different ranks, some with none: every row as mlx-lm's
    # layer of its adapter gives it alone
    for dtype_name, packing in (("float32", None), ("float32", (4, 64)), ("bfloat16", (4, 64))):
        dtype = getattr(mx, dtype_name)
        linear = base(dtype, packing)
        kinds = [(2, 1.5, False), (4, 20.0, False), (4, 0.5, False), (4, 2.0, True), (8, 1.0, True), (4, 3.0, True)]
        layers = [adapted(linear, rank, scale, dora) for rank, scale, dora in kinds]
        # -1: no adapter
        of_row = [1, -1, 3, 0, 2, -1, 1, 5, 4, 2, 0, 3]
        of_sequence = [2, -1, 4, 1]
        x, x3 = normal((len(of_row), inputs), dtype), normal((len(of_sequence), 3, inputs), dtype)

        def alone(x, picks):
            return mx.concatenate([(linear if a < 0 else layers[a])(x[r:r + 1]) for r, a in enumerate(picks)])

        with mx.stream(cpu):
            output, output3 = alone(x, of_row), alone(x3, of_sequence)
        roles = dict(x=x, x3=x3, output=output, output3=output3, **layer_arrays("", linear))
        for i, layer in enumerate(layers):
            roles.update(adapter_arrays(f"adapters.{i}.", layer))
        packed = "plain" if packing is None else f"{packing[0]}_bit_{packing[1]}"
        params = {"adapters": [{"rank": r, "scale": s, "dora": d} for r, s, d in kinds],
                  "rows": of_row, "sequences": of_sequence,
                  "bits": packing and packing[0], "group_size": packing and packing[1]}
        case(f"mixed_{packed}_{dtype_name}", "mixed_rows", dtype_name, params, **roles)

    # a small model, its adapters trained (here: drawn) and saved as mlx-lm does, and loaded again
    width = 32

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(width, width, bias=False)
            self.v_proj = nn.Linear(width, width, bias=True)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [Block() for _ in range(3)]

        def __call__(self, x):
            for layer in self.layers:
                x = x + layer.v_proj(mx.tanh(layer.q_proj(x)))
            return x

    def tiny(weights, quantized):
        model = Tiny()
        model.update(weights)
        if quantized:
            nn.quantize(model, group_size=32, bits=4)
        return model

    directory = OUT / "lora"
    for name, kind, quantized, num_layers, parameters in (
        ("tiny_lora", "lora", False, 2, {"rank": 4, "scale": 10.0, "dropout": 0.0}),
        ("tiny_dora_4_bit", "dora", True, 3, {"rank": 2, "scale": 4.0, "dropout": 0.0, "keys": ["v_proj"]}),
    ):
        weights = {"layers": [{"q_proj": {"weight": normal((width, width)) / 4},
                               "v_proj": {"weight": normal((width, width)) / 4, "bias": normal((width,))}}
                              for _ in range(3)]}
        model = tiny(weights, quantized)
        stored = dict(tree_flatten(model.parameters()))
        # as mlx_lm.lora trains: freeze, convert, and what is trainable is the adapter
        model.freeze()
        linear_to_lora_layers(model, num_layers, parameters, use_dora=(kind == "dora"))
        drawn = {}
        for path, value in tree_flatten(model.trainable_parameters()):
            leaf = path.rsplit(".", 1)[-1]
            drawn[path] = value * (1 + uniform(value.shape) / 4) if leaf == "m" else uniform(value.shape) / 4
        mx.eval(drawn)
        config = {"fine_tune_type": kind, "num_layers": num_layers, "lora_parameters": parameters}
        target = directory / name
        target.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(target / "adapters.safetensors"), drawn)
        (target / "adapter_config.json").write_text(json.dumps(config, indent=4) + "\n")

        # the same adapter as PEFT lays one out
        rank, scale = parameters["rank"], parameters["scale"]
        as_peft = {}
        for path, value in drawn.items():
            module, leaf = path.rsplit(".", 1)
            peft_leaf = {"lora_a": "lora_A.weight", "lora_b": "lora_B.weight", "m": "lora_magnitude_vector"}[leaf]
            as_peft[f"base_model.model.{module}.{peft_leaf}"] = value if leaf == "m" else value.T
        mx.eval(as_peft)
        peft_config = {"peft_type": "LORA", "r": rank, "lora_alpha": scale * rank, "use_dora": kind == "dora",
                       "use_rslora": False, "bias": "none", "fan_in_fan_out": False, "rank_pattern": {},
                       "alpha_pattern": {}, "target_modules": sorted({p.split(".")[-2] for p in drawn})}
        target = directory / f"{name}_peft"
        target.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(target / "adapter_model.safetensors"), as_peft, {"format": "pt"})
        (target / "adapter_config.json").write_text(json.dumps(peft_config, indent=4) + "\n")

        fresh = tiny(weights, quantized)
        x = normal((4, width))
        with mx.stream(cpu):
            plain = fresh(x)
            output = load_adapters(fresh, str(directory / name))(x)
        roles = {f"model.{path}": value for path, value in stored.items()}
        case(name, "adapter_directory", "float32",
             {"kind": kind, "quantized": quantized, "num_layers": num_layers, "modules": sorted({p.rsplit(".", 1)[0] for p in drawn}),
              **parameters},
             x=x, plain=plain, output=output, **roles)


GROUPS = {
    "reference": [attention, norms, rope, softmax, quantized, gated_delta],
    "kernels": [metal_kernels],
    "moe": [moe],
    "ops": [ops_indexing, ops_elementwise, ops_creation, ops_reductions, ops_products, ops_random, ops_nn],
    "encoders": [encoders],
    "signal": [signal],
    "host": [host],
    "linalg": [linalg],
    "files": [files],
    "functions": [functions],
    "quant": [quant],
    "products": [block_products],
    "written": [written],
    "moe_block": [moe_block],
    "moe_layouts": [moe_layouts],
    "lora": [lora],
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
