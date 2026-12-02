#!/usr/bin/env python3
"""Writes the reference outputs the parity tests compare against.

Run it with the Python MLX of the version pinned in vendor/mlx:

    python -m venv ref && ref/bin/pip install mlx==0.32.5 mlx-lm==0.32.2 numpy
    ref/bin/python tools/make_reference.py

It writes two files per group of cases to crates/mlx-rt/tests/reference/:

- <group>.safetensors: the inputs and the output of every case, named `<case>.<role>`.
- <group>.json: the cases, each with its operation, element type and parameters.

The groups: `reference` (the transformer pieces: tests/parity.rs), `kernels` (custom Metal
kernels: tests/kernel.rs) and `moe` (mixture-of-experts operations and a toy layer of mlx-lm's
`SwitchGLU`: tests/moe.rs). Every random input comes from a fixed key, counted from 1 in each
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

GROUPS = {
    "reference": [attention, norms, rope, softmax, quantized, gated_delta],
    "kernels": [metal_kernels],
    "moe": [moe],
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
