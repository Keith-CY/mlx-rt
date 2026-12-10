#!/usr/bin/env python3
"""The low-rank part of a decoding step's 248 layers one after another, as a step runs them: for
docs/bench.md, "Adapters". gather_timing.py times products side by side, which hides how long one
takes when the next waits for it; here each layer's input is the output of the one before. MLX's
Python package, no model: random arrays.

    chain_timing.py [--part ways] > chain_timing.txt
    chain_timing.py --part decode > chain_decode.txt     # and mixed, none, rows
    chain_timing.py --part rows --rank 64 > chain_rows_64.txt

A layer is `h = h + (scale * (h A) B)`, with `h` of `[rows, inputs]` in bfloat16 and the
adapters' matrices in float32, as serve has them; the shrink and the expand are what the way
says. The time is that of evaluating the chain of 248, the median of 9, and a chain without the
low-rank part (`h = h + h * 0.001`, as many operations kept as cheap as possible) is subtracted
to leave the products' share.

Parts:

- `ways` (the default; chain_timing.txt): 8 rows, as a decoding step of 8 sequences has them,
  every layer of 4096 inputs (and then of 12288), each row on adapter `row % different` of a
  stack of 8, with the rows sorted by adapter; every layer reads the same matrices.
- `decode`: the same rows in the order a batcher has them (row `i` on adapter `i % different`,
  so that two adapters take turns), every layer with matrices of its own (31 sets in turn, so
  that a layer does not find the last one's in the GPU's cache), by the way serve took before
  (one adapter: two `matmul`s; several: `gather_mm` with sorted indices, with the rows taken out
  and put back when they are not in order) and by the ways tried for decoding steps: each row
  times its adapter's matrices as vectors (MLX's gathered matrix-vector product; `A` laid
  `[rank, inputs]`, `B` as it is, `[rank, outputs]`, or laid `[outputs, rank]`), with the scale,
  the cast and the sum as three operations or compiled into one.
- `mixed`: 8 rows on 8 adapters of three ranks (8, 8, 8, 16, 16, 16, 64, 64): a stack per
  rank, each with its rows taken out and put back (serve's way before, and the same with the
  matrix-vector products), a stack per rank over all the rows with an entry of zeros for the rows
  of other ranks, one stack padded to the largest rank, or every rank in one buffer read through
  windows of the largest rank's rows (the scale, and zeros past each adapter's rank, between the
  two products).
- `none`: 8 rows of which four have an adapter (two adapters by turns) and four none: the rows
  with an adapter taken out and put back, or every row through the products with an entry of
  zeros for the rows without one, and those rows then picked from the layer's output as it was
  (`where`) or added to as well; or the rows without one on adapter 0, dropped by a `where`
  compiled with the scale, the cast and the sum.
- `rows`: by the number of rows per adapter, 8 to 2048 rows in all on 1, 2 or 8 adapters (each
  adapter's rows together, as a prompt's are): serve's way before, the matrix-vector products,
  and one plain product per adapter; and steps of 7 decoding rows on 7 adapters with a prompt's
  piece of 256 to 2048 rows on an eighth.
- `check`: that the ways give one result, each against the rows' products one by one.
"""

import argparse
import statistics
import time

import mlx.core as mx

LAYERS = 248
ROWS = 8
LOADED = 8
# the sets of matrices a chain of the new parts goes through in turn
DISTINCT = 31


def chain(step, h):
    for layer in range(LAYERS):
        h = step(h, layer)
    return h


def timed(step, h, repeats=9):
    mx.eval(chain(step, h))
    times = []
    for _ in range(repeats):
        out = chain(step, h)
        start = time.perf_counter()
        mx.eval(out)
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def bare(h):
    return timed(lambda h, _: h + h * 0.001, h)


def part_ways():
    print(f"mlx {mx.__version__}; milliseconds for {LAYERS} layers one after another, {ROWS} rows")
    print("| inputs | rank | adapters in the rows | way | chain, ms | less the chain without, ms | per layer, us |")
    print("|---:|---:|---:|---|---:|---:|---:|")
    for inputs in (4096, 12288):
        h = mx.random.normal((ROWS, inputs)).astype(mx.bfloat16)
        mx.eval(h)
        without = bare(h)
        print(f"| {inputs} | – | 0 | no low-rank part | {without:.2f} | – | – |", flush=True)
        for rank in (8, 16, 64):
            a = mx.random.normal((LOADED, inputs, rank)) / inputs**0.5
            b = mx.random.normal((LOADED, rank, inputs)) * 1e-3
            a_t = mx.contiguous(a.transpose(0, 2, 1))
            mx.eval(a, b, a_t)
            for different in (1, 2, 8):
                index = mx.sort(mx.arange(ROWS) % different).astype(mx.uint32)
                mx.eval(index)

                def plain(h, _):
                    z = h.astype(mx.float32) @ a[0] @ b[0]
                    return h + (2.0 * z).astype(mx.bfloat16)

                def sorted_gather(h, _):
                    x = h.astype(mx.float32)[:, None, :]
                    z = mx.gather_mm(x, a, rhs_indices=index, sorted_indices=True)
                    z = mx.gather_mm(z, b, rhs_indices=index, sorted_indices=True)
                    return h + (2.0 * z[:, 0, :]).astype(mx.bfloat16)

                def left(h, _):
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
                        f"| {inputs} | {rank} | {different} | {name} | {t:.2f} | {t - without:.2f} | {(t - without) / LAYERS * 1e3:.1f} |",
                        flush=True,
                    )


# ---------------------------------------------------------------------------------------------
# the other parts: matrices of their own per layer, rows in a batcher's order


class Stack:
    """The adapters of one rank, as a layer keeps them: `[adapters, inputs, rank]` and
    `[adapters, rank, outputs]`, and laid for the matrix-vector products, `[adapters, rank,
    inputs]` and `[adapters, outputs, rank]`; with `zero`, one more entry of zeros at the end;
    with `pad_to`, the rank padded with zeros to that."""

    def __init__(self, count, inputs, outputs, rank, zero=False, pad_to=None):
        a = mx.random.normal((count, inputs, rank)) / inputs**0.5
        b = mx.random.normal((count, rank, outputs)) * 1e-3
        if pad_to and pad_to > rank:
            a = mx.concatenate([a, mx.zeros((count, inputs, pad_to - rank))], axis=2)
            b = mx.concatenate([b, mx.zeros((count, pad_to - rank, outputs))], axis=1)
        if zero:
            a = mx.concatenate([a, mx.zeros((1, *a.shape[1:]))], axis=0)
            b = mx.concatenate([b, mx.zeros((1, *b.shape[1:]))], axis=0)
        self.a, self.b = mx.contiguous(a), mx.contiguous(b)
        self.a_t = mx.contiguous(a.transpose(0, 2, 1))
        self.b_t = mx.contiguous(b.transpose(0, 2, 1))
        mx.eval(self.a, self.b, self.a_t, self.b_t)


class Buffer:
    """The adapters of every rank in one buffer, rank after rank (the ranks ascending), `[sum of
    ranks, inputs]` for `A` laid `[rank, inputs]` and `[sum of ranks, outputs]` for `B`; read
    through windows of `width` rows that start at every row (`as_strided`, no copy), an adapter's
    window starting at its first row. With the ranks ascending, every window of an adapter fits in
    the buffer for widths up to the largest rank."""

    def __init__(self, ranks, inputs, outputs, width):
        a = [mx.random.normal((r, inputs)) / inputs**0.5 for r in ranks]
        b = [mx.random.normal((r, outputs)) * 1e-3 for r in ranks]
        self.a_t, self.b = mx.concatenate(a, axis=0), mx.concatenate(b, axis=0)
        total = sum(ranks)
        self.offsets = [sum(ranks[:i]) for i in range(len(ranks))]
        windows = total - width + 1
        self.a_w = mx.as_strided(self.a_t, (windows, width, inputs), (inputs, inputs, 1))
        self.b_w = mx.as_strided(self.b, (windows, width, outputs), (outputs, outputs, 1))
        mx.eval(self.a_t, self.b, self.a_w, self.b_w)


def window_low(x, buffer, starts, order, scaled):
    """Each row times the window of its adapter: the shrink, then `scaled` (each row's scale for
    the rows of its rank, zero past them), then the expand: `[n, outputs]` in float32."""
    n = x.shape[0]
    z = mx.gather_mm(buffer.a_w, x[:, :, None], lhs_indices=starts, rhs_indices=order)  # [n, width, 1]
    z = z.reshape(n, 1, -1) * scaled
    return mx.gather_mm(z, buffer.b_w, lhs_indices=order, rhs_indices=starts).reshape(n, -1)


def stacks(make):
    return [make() for _ in range(DISTINCT)]


def u32(values):
    array = mx.array(values, dtype=mx.uint32)
    mx.eval(array)
    return array


def i32(values):
    array = mx.array(values, dtype=mx.int32)
    mx.eval(array)
    return array


def f32_rows(values):
    """A scale per row, `[rows, 1]`, as serve takes it out of the stack's scales."""
    array = mx.array(values, dtype=mx.float32)[:, None]
    mx.eval(array)
    return array


def tail(h, z, scale):
    return h + (scale * z).astype(h.dtype)


tail_compiled = mx.compile(tail)


def add_cast(h, z):
    return h + z.astype(h.dtype)


add_cast_compiled = mx.compile(add_cast)


def where_tail(mask, h, z, scale):
    return mx.where(mask, h + (scale * z).astype(h.dtype), h)


where_tail_compiled = mx.compile(where_tail)


def gemv_low(x, stack, index, order, expand):
    """`x`, `[n, inputs]`, times each row's matrices as vectors: `[n, outputs]` in float32."""
    n = x.shape[0]
    z = mx.gather_mm(stack.a_t, x[:, :, None], lhs_indices=index, rhs_indices=order)  # [n, rank, 1]
    if expand == "b":
        # B as it is, [rank, outputs]: the vector on the left (MLX's gemv_t_gather)
        z = mx.gather_mm(z.reshape(n, 1, -1), stack.b, lhs_indices=order, rhs_indices=index)
    else:
        # B laid [outputs, rank]: the matrix on the left (gemv_gather)
        z = mx.gather_mm(stack.b_t, z, lhs_indices=index, rhs_indices=order)
    return z.reshape(n, -1)


def sorted_low(x, stack, index):
    """serve's way before for several adapters: gather_mm with sorted indices."""
    z = mx.gather_mm(x[:, None, :], stack.a, rhs_indices=index, sorted_indices=True)
    z = mx.gather_mm(z, stack.b, rhs_indices=index, sorted_indices=True)
    return z.reshape(x.shape[0], -1)


def serve_before(h, layer_stacks, groups, whole):
    """What AdaptedLinear::forward did before for flat tokens (the layer's own product stands as
    `h`): `groups` are (rows, index, scale, one) per stack, each group's rows sorted by adapter;
    `whole` when one group has all the rows in order."""
    if whole:
        _, index, scale, one = groups[0]
        stack = layer_stacks[0]
        if one is not None:
            return tail(h, h @ stack.a[one] @ stack.b[one], scale)
        return tail(h, sorted_low(h, stack, index), scale)
    changed, places = [], []
    for (rows, index, scale, one), stack in zip(groups, layer_stacks):
        x = h[rows]
        z = x @ stack.a[one] @ stack.b[one] if one is not None else sorted_low(x, stack, index)
        changed.append(tail(h[rows], z, scale))
        places.append(rows)
    changed = changed[0] if len(changed) == 1 else mx.concatenate(changed, axis=0)
    rows = places[0] if len(places) == 1 else mx.concatenate(places, axis=0)
    y = mx.array(h)
    y[rows] = changed
    return y


def report(label, t, without):
    print(f"| {label} | {t:.2f} | {t - without:.2f} | {(t - without) / LAYERS * 1e3:.1f} |", flush=True)


def header(what):
    print(f"mlx {mx.__version__}; milliseconds for {LAYERS} layers one after another, {DISTINCT} sets of matrices in turn; {what}")


def part_decode():
    header(f"{ROWS} rows, row i on adapter i % (adapters in the rows), {LOADED} loaded")
    print("| inputs | rank | adapters in the rows | way | chain, ms | less the chain without, ms | per layer, us |")
    print("|---:|---:|---:|---|---:|---:|---:|")
    order = u32(list(range(ROWS)))
    scale = f32_rows([2.0] * ROWS)
    for inputs in (4096, 12288):
        h = mx.random.normal((ROWS, inputs)).astype(mx.bfloat16)
        mx.eval(h)
        without = bare(h)
        print(f"| {inputs} | – | 0 | no low-rank part | {without:.2f} | – | – |", flush=True)
        for rank in (8, 16, 64):
            sets = stacks(lambda: Stack(LOADED, inputs, inputs, rank))
            for different in (1, 2, 8):
                natural = [row % different for row in range(ROWS)]
                index = u32(natural)
                # serve before: the rows sorted by adapter, which leaves them in order or not
                pairs = sorted((entry, row) for row, entry in enumerate(natural))
                rows_sorted = [row for _, row in pairs]
                whole = rows_sorted == list(range(ROWS))
                group = (i32(rows_sorted), u32([e for e, _ in pairs]), scale, 0 if different == 1 else None)
                ways = {
                    "serve before": lambda h, l: serve_before(h, [sets[l % DISTINCT]], [group], whole),
                    "vectors, B [rank, outputs]": lambda h, l: tail(
                        h, gemv_low(h, sets[l % DISTINCT], index, order, "b"), scale
                    ),
                    "vectors, B [rank, outputs], one compiled tail": lambda h, l: tail_compiled(
                        h, gemv_low(h, sets[l % DISTINCT], index, order, "b"), scale
                    ),
                    "vectors, B laid [outputs, rank]": lambda h, l: tail(
                        h, gemv_low(h, sets[l % DISTINCT], index, order, "bt"), scale
                    ),
                    "vectors, B laid [outputs, rank], one compiled tail": lambda h, l: tail_compiled(
                        h, gemv_low(h, sets[l % DISTINCT], index, order, "bt"), scale
                    ),
                }
                if different == 1:
                    ways["two `matmul`s, one compiled tail"] = lambda h, l: tail_compiled(
                        h, h @ sets[l % DISTINCT].a[0] @ sets[l % DISTINCT].b[0], scale
                    )
                for name, step in ways.items():
                    report(f"{inputs} | {rank} | {different} | {name}", timed(step, h), without)
            del sets


def part_mixed():
    ranks = [8, 8, 8, 16, 16, 16, 64, 64]
    header(f"{ROWS} rows, row i on adapter i, ranks {ranks}")
    print("| inputs | way | chain, ms | less the chain without, ms | per layer, us |")
    print("|---:|---|---:|---:|---:|")
    order = u32(list(range(ROWS)))
    scale = f32_rows([2.0] * ROWS)
    classes = sorted(set(ranks))
    counts = [ranks.count(r) for r in classes]
    orders = {c: u32(list(range(c))) for c in set(counts)}
    all_rows = i32(list(range(ROWS)))
    for inputs in (4096, 12288):
        h = mx.random.normal((ROWS, inputs)).astype(mx.bfloat16)
        mx.eval(h)
        without = bare(h)
        print(f"| {inputs} | no low-rank part | {without:.2f} | – | – |", flush=True)
        # a stack per rank, with an entry of zeros at the end of each
        per_rank = stacks(lambda: [Stack(c, inputs, inputs, r, zero=True) for r, c in zip(classes, counts)])
        padded = stacks(lambda: Stack(len(ranks), inputs, inputs, 8, pad_to=max(ranks)))
        buffers = stacks(lambda: Buffer(ranks, inputs, inputs, max(ranks)))
        starts = u32(buffers[0].offsets)
        scaled = mx.array([[2.0 if k < r else 0.0 for k in range(max(ranks))] for r in ranks])[:, None, :]
        mx.eval(scaled)
        groups, wholes = [], []
        start = 0
        for c in counts:
            rows = list(range(start, start + c))
            groups.append((i32(rows), u32(list(range(c))), f32_rows([2.0] * c), None))
            # over all the rows: the rows of other ranks on the entry of zeros (the last)
            wholes.append(u32([rows.index(i) if i in rows else c for i in range(ROWS)]))
            start += c

        def grouped_vectors(h, l):
            changed = []
            for (rows, index, s, _), stack in zip(groups, per_rank[l % DISTINCT]):
                x = h[rows]
                changed.append(tail(x, gemv_low(x, stack, index, orders[x.shape[0]], "b"), s))
            y = mx.array(h)
            y[all_rows] = mx.concatenate(changed, axis=0)
            return y

        def whole_vectors(h, l):
            low = None
            for index, stack in zip(wholes, per_rank[l % DISTINCT]):
                z = gemv_low(h, stack, index, order, "b")
                low = z if low is None else low + z
            return tail(h, low, scale)

        ways = {
            "serve before: a stack per rank, sorted gather, rows taken out and put back": lambda h, l: serve_before(
                h, per_rank[l % DISTINCT], groups, False
            ),
            "a stack per rank, vectors, rows taken out and put back": grouped_vectors,
            "a stack per rank over all the rows (zeros for the others), vectors": whole_vectors,
            "one stack padded to rank 64, vectors": lambda h, l: tail(
                h, gemv_low(h, padded[l % DISTINCT], order, order, "b"), scale
            ),
            "one stack padded to rank 64, vectors, one compiled tail": lambda h, l: tail_compiled(
                h, gemv_low(h, padded[l % DISTINCT], order, order, "b"), scale
            ),
            "one buffer of every rank, windows of 64 rows, the scale and zeros past each rank between the products, one compiled tail": lambda h, l: add_cast_compiled(
                h, window_low(h, buffers[l % DISTINCT], starts, order, scaled)
            ),
        }
        for name, step in ways.items():
            report(f"{inputs} | {name}", timed(step, h), without)
        del per_rank, padded, buffers


def part_none():
    header(f"{ROWS} rows: 0 and 4 on adapter 0, 2 and 6 on adapter 1, the others on none")
    print("| inputs | rank | way | chain, ms | less the chain without, ms | per layer, us |")
    print("|---:|---:|---|---:|---:|---:|")
    order = u32(list(range(ROWS)))
    scale = f32_rows([2.0] * ROWS)
    # serve before: the rows sorted by adapter, 0 4 2 6
    before = (i32([0, 4, 2, 6]), u32([0, 0, 1, 1]), f32_rows([2.0] * 4), None)
    rows = i32([0, 2, 4, 6])
    index4, order4, scale4 = u32([0, 1, 0, 1]), u32(list(range(4))), f32_rows([2.0] * 4)
    zeros = u32([0, 2, 1, 2, 0, 2, 1, 2])  # entry 2: zeros
    firsts = u32([0, 0, 1, 0, 0, 0, 1, 0])  # the rows without an adapter on entry 0, then dropped
    mask = mx.array([True, False] * 4)[:, None]
    mx.eval(mask)
    for inputs in (4096, 12288):
        h = mx.random.normal((ROWS, inputs)).astype(mx.bfloat16)
        mx.eval(h)
        without = bare(h)
        print(f"| {inputs} | – | no low-rank part | {without:.2f} | – | – |", flush=True)
        for rank in (16, 64):
            sets = stacks(lambda: Stack(2, inputs, inputs, rank, zero=True))

            def taken(h, l):
                x = h[rows]
                y = mx.array(h)
                y[rows] = tail(x, gemv_low(x, sets[l % DISTINCT], index4, order4, "b"), scale4)
                return y

            ways = {
                "serve before": lambda h, l: serve_before(h, [sets[l % DISTINCT]], [before], False),
                "vectors, the rows with an adapter taken out and put back": taken,
                "vectors over every row, zeros for none, then `where`": lambda h, l: mx.where(
                    mask, tail(h, gemv_low(h, sets[l % DISTINCT], zeros, order, "b"), scale), h
                ),
                "vectors over every row, zeros for none, added to all": lambda h, l: tail(
                    h, gemv_low(h, sets[l % DISTINCT], zeros, order, "b"), scale
                ),
                "vectors over every row, adapter 0 for none, then `where`, compiled into one": lambda h, l: where_tail_compiled(
                    mask, h, gemv_low(h, sets[l % DISTINCT], firsts, order, "b"), scale
                ),
            }
            for name, step in ways.items():
                report(f"{inputs} | {rank} | {name}", timed(step, h), without)
            del sets


def part_rows(rank=16):
    header(f"rows on 1, 2 or 8 adapters, each adapter's rows together, rank {rank}")
    print("| inputs | rows | adapters in the rows | rows per adapter | way | chain, ms | less the chain without, ms | per layer, us |")
    print("|---:|---:|---:|---:|---|---:|---:|---:|")
    for inputs in (4096, 12288):
        sets = stacks(lambda: Stack(LOADED, inputs, inputs, rank))
        for count in (8, 16, 32, 64, 128, 256, 512, 2048):
            h = mx.random.normal((count, inputs)).astype(mx.bfloat16)
            mx.eval(h)
            without = bare(h)
            print(f"| {inputs} | {count} | – | – | no low-rank part | {without:.2f} | – | – |", flush=True)
            order = u32(list(range(count)))
            scale = f32_rows([2.0] * count)
            for different in (1, 2, 8):
                per = count // different
                index = u32([row // per for row in range(count)])
                group = (i32(list(range(count))), index, scale, 0 if different == 1 else None)
                bounds = [(e * per, (e + 1) * per) for e in range(different)]

                def per_adapter(h, l):
                    stack = sets[l % DISTINCT]
                    parts = [h[lo:hi] @ stack.a[e] @ stack.b[e] for e, (lo, hi) in enumerate(bounds)]
                    return tail(h, mx.concatenate(parts, axis=0), scale)

                ways = {
                    "serve before": lambda h, l: serve_before(h, [sets[l % DISTINCT]], [group], True),
                    "vectors, B [rank, outputs]": lambda h, l: tail(
                        h, gemv_low(h, sets[l % DISTINCT], index, order, "b"), scale
                    ),
                }
                if different > 1:
                    ways["a plain product per adapter, joined"] = per_adapter
                for name, step in ways.items():
                    report(f"{inputs} | {count} | {different} | {per} | {name}", timed(step, h), without)
        # a step of 7 decoding rows on adapters 0 to 6 and a prompt's piece on adapter 7
        for length in (256, 1024, 2048):
            count = 7 + length
            h = mx.random.normal((count, inputs)).astype(mx.bfloat16)
            mx.eval(h)
            without = bare(h)
            entries = list(range(7)) + [7] * length
            index, order, scale = u32(entries), u32(list(range(count))), f32_rows([2.0] * count)
            index7, order7, scale7 = u32(list(range(7))), u32(list(range(7))), f32_rows([2.0] * 7)
            group = (i32(list(range(count))), index, scale, None)

            def split(h, l):
                stack = sets[l % DISTINCT]
                short = gemv_low(h[:7], stack, index7, order7, "b")
                long = h[7:] @ stack.a[7] @ stack.b[7]
                return tail(h, mx.concatenate([short, long], axis=0), scale)

            def per_adapter(h, l):
                stack = sets[l % DISTINCT]
                parts = [h[e : e + 1] @ stack.a[e] @ stack.b[e] for e in range(7)]
                parts.append(h[7:] @ stack.a[7] @ stack.b[7])
                return tail(h, mx.concatenate(parts, axis=0), scale)

            ways = {
                "serve before (sorted gather over all)": lambda h, l: serve_before(h, [sets[l % DISTINCT]], [group], True),
                "vectors over all": lambda h, l: tail(h, gemv_low(h, sets[l % DISTINCT], index, order, "b"), scale),
                "vectors for the 7, a plain product for the prompt, joined": split,
                "a plain product per adapter, joined": per_adapter,
            }
            for name, step in ways.items():
                report(f"{inputs} | {count} | 8 | 1 and {length} | {name}", timed(step, h), without)
        del sets


def part_check():
    """That the ways compute one thing: each against the rows' products one by one."""
    worst = 0.0
    for inputs, rank, count in ((4096, 16, 8), (12288, 64, 8), (4096, 8, 64)):
        stack = Stack(LOADED, inputs, inputs, rank, zero=True)
        h = mx.random.normal((count, inputs)).astype(mx.bfloat16)
        entries = [(row * 3) % (LOADED + 1) for row in range(count)]  # LOADED: the entry of zeros
        index, order = u32(entries), u32(list(range(count)))
        x = h.astype(mx.float32)
        want = mx.stack([x[r] @ stack.a[e] @ stack.b[e] for r, e in enumerate(entries)])
        pairs = sorted((e, r) for r, e in enumerate(entries))
        got_sorted = mx.zeros_like(want)
        got_sorted[mx.array([r for _, r in pairs])] = sorted_low(h[mx.array([r for _, r in pairs])], stack, u32([e for e, _ in pairs]))
        for name, got in (
            ("vectors, B as it is", gemv_low(h, stack, index, order, "b")),
            ("vectors, B laid [outputs, rank]", gemv_low(h, stack, index, order, "bt")),
            ("sorted gather", got_sorted),
        ):
            error = (mx.abs(got - want).max() / mx.abs(want).max()).item()
            worst = max(worst, error)
            print(f"{inputs} inputs, rank {rank}, {count} rows: {name}: largest difference {error:.2e} of the largest value")
    padded = Stack(2, 4096, 4096, 8, pad_to=64)
    h = mx.random.normal((4, 4096)).astype(mx.bfloat16)
    want = h.astype(mx.float32) @ padded.a[1][:, :8] @ padded.b[1][:8]
    got = gemv_low(h, padded, u32([1] * 4), u32(list(range(4))), "b")
    error = (mx.abs(got - want).max() / mx.abs(want).max()).item()
    print(f"padded to 64 against rank 8: largest difference {error:.2e} of the largest value")
    worst = max(worst, error)
    ranks = [8, 8, 16, 64]
    buffer = Buffer(ranks, 4096, 2048, 64)
    h = mx.random.normal((4, 4096)).astype(mx.bfloat16)
    x = h.astype(mx.float32)
    starts = u32(buffer.offsets)
    scaled = mx.array([[2.0 if k < r else 0.0 for k in range(64)] for r in ranks])[:, None, :]
    got = window_low(h, buffer, starts, u32(list(range(4))), scaled)
    want = mx.stack(
        [2.0 * (x[i] @ buffer.a_t[o : o + r].T @ buffer.b[o : o + r]) for i, (o, r) in enumerate(zip(buffer.offsets, ranks))]
    )
    error = (mx.abs(got - want).max() / mx.abs(want).max()).item()
    print(f"windows of 64 over ranks {ranks}: largest difference {error:.2e} of the largest value")
    worst = max(worst, error)
    assert worst < 1e-5, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--part", default="ways", choices=["ways", "decode", "mixed", "none", "rows", "check"])
    parser.add_argument("--rank", type=int, default=16, help="the rank of --part rows")
    args = parser.parse_args()
    parts = {"ways": part_ways, "decode": part_decode, "mixed": part_mixed, "none": part_none}
    parts["rows"] = lambda: part_rows(args.rank)
    parts["check"] = part_check
    parts[args.part]()


if __name__ == "__main__":
    main()
