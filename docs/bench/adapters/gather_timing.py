#!/usr/bin/env python3
"""The time of one low-rank product per layer, by the way each row's matrices are picked: for
docs/bench.md, "Adapters". MLX's Python package, no model: random arrays in the shapes of
Qwen3.5-9B's layers (4096 or 12288 inputs), rows as a decoding step of 8 sequences has them and
as a piece of 8 prompts has them.

    gather_timing.py > gather_timing.txt

For 8 rows each way is built 248 times in one graph (the model has 248 adapted layers) and
evaluated together; the time is that of the evaluation over 248, the median of 9. For 8192 rows,
8 times in one graph and the median of 3, and rank 16 only.
"""

import statistics
import time

import mlx.core as mx

LAYERS = 248


def per_op(build, rows):
    count, repeats = (LAYERS, 9) if rows <= 8 else (8, 3)
    mx.eval([build() for _ in range(count)])
    times = []
    for _ in range(repeats):
        outs = [build() for _ in range(count)]
        start = time.perf_counter()
        mx.eval(outs)
        times.append((time.perf_counter() - start) / count * 1e6)
        del outs
    return statistics.median(times)


def main():
    print(f"mlx {mx.__version__}; microseconds per product")
    print("| rows | adapters in the rows | inputs | rank | way | shrink (x A), us | expand (z B), us |")
    print("|---:|---:|---:|---:|---|---:|---:|")
    for rows, different in ((8, 1), (8, 2), (8, 8), (8192, 8)):
        for inputs, outputs in ((4096, 12288), (12288, 4096)):
            for rank in (8, 16, 64) if rows <= 8 else (16,):
                loaded = 8
                x = mx.random.normal((rows, inputs)).astype(mx.bfloat16)
                a = mx.random.normal((loaded, inputs, rank))
                b = mx.random.normal((loaded, rank, outputs))
                a_t = mx.contiguous(a.transpose(0, 2, 1))
                a_wide = mx.contiguous(a.transpose(1, 0, 2).reshape(inputs, loaded * rank))
                index = mx.sort(mx.arange(rows) % different).astype(mx.uint32)
                columns = index[:, None] * rank + mx.arange(rank)[None, :]
                z = mx.random.normal((rows, rank))
                mx.eval(x, a, b, a_t, a_wide, index, columns, z)
                x32 = x.astype(mx.float32)
                mx.eval(x32)
                ways = {
                    "matmul by one adapter's matrices": (
                        lambda: x32 @ a[0],
                        lambda: z @ b[0],
                    ),
                    "gather_mm, sorted indices": (
                        lambda: mx.gather_mm(x32[:, None, :], a, rhs_indices=index, sorted_indices=True),
                        lambda: mx.gather_mm(z[:, None, :], b, rhs_indices=index, sorted_indices=True),
                    ),
                    "gather_mm, the matrices on the left (matrix times vector)": (
                        lambda: mx.gather_mm(a_t, x32[:, :, None], lhs_indices=index),
                        None,
                    ),
                    "matmul by all the adapters' matrices side by side, then the row's columns": (
                        lambda: mx.take_along_axis(x32 @ a_wide, columns, axis=1),
                        None,
                    ),
                    "take the rows' matrices, then matmul": (
                        (lambda: x32[:, None, :] @ a[index]) if rows <= 8 else None,
                        (lambda: z[:, None, :] @ b[index]) if rows <= 8 else None,
                    ),
                }
                for name, (shrink, expand) in ways.items():
                    if different == 1 and not name.startswith("matmul by one"):
                        continue
                    if different > 1 and name.startswith("matmul by one"):
                        continue
                    cells = [f"{per_op(f, rows):.1f}" if f else "–" for f in (shrink, expand)]
                    print(f"| {rows} | {different} | {inputs} | {rank} | {name} | {cells[0]} | {cells[1]} |", flush=True)


if __name__ == "__main__":
    main()
