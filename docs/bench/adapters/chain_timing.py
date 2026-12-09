#!/usr/bin/env python3
"""The low-rank part of a decoding step's 248 layers one after another, as a step runs them: for
docs/bench.md, "Adapters". gather_timing.py times products side by side, which hides how long one
takes when the next waits for it; here each layer's input is the output of the one before. MLX's
Python package, no model: random arrays, 8 rows as a decoding step of 8 sequences has them, every
layer of 4096 inputs (and then of 12288), each row on adapter `row % different` of a stack of 8.

    chain_timing.py > chain_timing.txt

A layer is `h = h + (scale * (h A) B)`, with `h` of `[rows, inputs]` in bfloat16 and the
adapters' matrices in float32, as serve has them; the shrink and the expand are what the way
says. The time is that of evaluating the chain of 248, the median of 9, and a chain without the
low-rank part (`h = h + h * 0.001`, as many operations kept as cheap as possible) is subtracted
to leave the products' share.
"""

import statistics
import time

import mlx.core as mx

LAYERS = 248
ROWS = 8
LOADED = 8


def chain(step, h):
    for _ in range(LAYERS):
        h = step(h)
    return h


def timed(step, h):
    mx.eval(chain(step, h))
    times = []
    for _ in range(9):
        out = chain(step, h)
        start = time.perf_counter()
        mx.eval(out)
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def main():
    print(f"mlx {mx.__version__}; milliseconds for {LAYERS} layers one after another, {ROWS} rows")
    print("| inputs | rank | adapters in the rows | way | chain, ms | less the chain without, ms | per layer, us |")
    print("|---:|---:|---:|---|---:|---:|---:|")
    for inputs in (4096, 12288):
        h = mx.random.normal((ROWS, inputs)).astype(mx.bfloat16)
        mx.eval(h)
        bare = timed(lambda h: h + h * 0.001, h)
        print(f"| {inputs} | – | 0 | no low-rank part | {bare:.2f} | – | – |", flush=True)
        for rank in (8, 16, 64):
            a = mx.random.normal((LOADED, inputs, rank)) / inputs**0.5
            b = mx.random.normal((LOADED, rank, inputs)) * 1e-3
            a_t = mx.contiguous(a.transpose(0, 2, 1))
            mx.eval(a, b, a_t)
            for different in (1, 2, 8):
                index = mx.sort(mx.arange(ROWS) % different).astype(mx.uint32)
                mx.eval(index)

                def plain(h):
                    z = h.astype(mx.float32) @ a[0] @ b[0]
                    return h + (2.0 * z).astype(mx.bfloat16)

                def sorted_gather(h):
                    x = h.astype(mx.float32)[:, None, :]
                    z = mx.gather_mm(x, a, rhs_indices=index, sorted_indices=True)
                    z = mx.gather_mm(z, b, rhs_indices=index, sorted_indices=True)
                    return h + (2.0 * z[:, 0, :]).astype(mx.bfloat16)

                def left(h):
                    x = h.astype(mx.float32)[:, :, None]
                    z = mx.gather_mm(a_t, x, lhs_indices=index)  # [rows, rank, 1]
                    z = mx.gather_mm(z.transpose(0, 2, 1), b, rhs_indices=index, sorted_indices=True)
                    return h + (2.0 * z[:, 0, :]).astype(mx.bfloat16)

                ways = {"plain `matmul` by one adapter's matrices": plain} if different == 1 else {}
                ways["`gather_mm`, sorted indices"] = sorted_gather
                ways["shrink with the matrices on the left, expand sorted"] = left
                for name, step in ways.items():
                    t = timed(step, h)
                    print(
                        f"| {inputs} | {rank} | {different} | {name} | {t:.2f} | {t - bare:.2f} | {(t - bare) / LAYERS * 1e3:.1f} |",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
