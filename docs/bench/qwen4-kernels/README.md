# Hyper-connection kernels and selected groups read in place: measurements

Apple M6 32 GB, bfloat16. `hc.txt` is the output of `crates/mlx-rt/examples/hc_bench.rs` with the
prebuilt core. The other files are the output of `crates/mlx-rt/examples/groups_bench.rs` built
from source for macOS 26.2, where MLX uses its matrix kernels for dense attention: `check`
(with `MLX_ENABLE_TF32=0`, so that MLX's float32 attention is exact), `chunk 2048 even`,
`chunk 2048 recent` (`chunk-recent.txt`), `chunk 4096 even` (`chunk4096.txt`), `chunk 256 even`
(`chunk256.txt`), `chunk N even` for 16, 32, 64 and 128 (`chunk-small.txt`), `decode even` and
`decode recent`.

## Hyper-connection (4 streams of 2048), one instance, median ms

| | 1 position | 2,048 positions |
|---|---|---|
| norm: plain / compiled / `hc_norm` | 0.0153 / 0.0117 / 0.0034 | 4.55 / 3.66 / 0.39 |
| add-back and norm: plain / compiled / compiled add then `hc_norm` / `hc_add_norm` | 0.0193 / 0.0130 / 0.0070 / 0.0042 | 5.70 / 4.66 / 1.55 / 0.67 |
| mix: plain / compiled / `hc_mix` | 0.0077 / 0.0065 / 0.0031 | 1.36 / 1.36 / 0.49 |
| add-back, norm, mix: plain / compiled / kernels | 0.0285 / 0.0196 / 0.0071 | 7.25 / 6.19 / 1.19 |

Every kernel gives the bits of the plain operations: 0 differing elements in bfloat16, float16
and float32 at 1, 2, 5, 8, 9, 33 and 2,048 positions, on random inputs, inputs of large
magnitude, inputs with zeros and all-zero inputs.

## Selected groups (16 query heads, 2 key heads of 256, 512 groups of 4 and the unfinished group)

`CacheView::attend_groups`. A step's time includes the write of its keys and values; "context" is
the positions before the step; median ms.

A step of 2,048 queries, groups spread evenly over the context:

| context | every position | selected, masked | in place, by rows | in place, by matrices | `GroupRead::Auto` |
|---|---|---|---|---|---|
| 2,048 | 7.7 | 12.9 | 47.7 | 18.9 | 12.8 |
| 3,072 | 10.2 | 15.8 | 48.6 | 19.2 | 15.7 |
| 4,096 | 12.7 | 18.9 | 48.4 | 19.8 | 18.7 |
| 6,144 | 18.1 | 24.9 | 49.9 | 20.3 | 20.5 |
| 8,192 | 23.9 | 32.6 | 49.1 | 21.0 | 21.3 |
| 16,384 | 49.7 | 63.7 | 49.4 | 21.7 | 22.1 |
| 32,768 | 107.3 | 127.1 | 50.9 | 22.4 | 22.4 |

The same with most groups among the latest positions and the rest thinning out towards the start
(`recent`): in place by matrices 20.5 ms at 2,048, 26.4 at 8,192, 30.5 at 16,384 and 40.7 at
32,768 (the keys of distant groups are farther apart in memory); masked 13.0, 32.8, 64.6 and
128.3.

Other sizes of step, in place by matrices against the mask:

| queries | in place, any context | masked at 2,048 / 4,096 / 8,192 / 32,768 |
|---|---|---|
| 4,096 | 44.4 to 45.5 | – / 50.2 / 80.1 / 274.0 |
| 256 | 2.6 to 2.8 | 1.56 / 2.89 / 5.31 / 21.4 |
| 128 | 1.38 to 1.54 | 0.86 / 1.51 / 2.87 / 11.5 |
| 64 | 0.81 to 0.95 | 0.56 / 0.95 / 1.66 / 6.56 |
| 32 | 0.51 to 0.59 | 0.40 / 0.68 / 1.21 / 4.49 |
| 16 | 0.31 to 0.35 (list split over threadgroups) | 0.39 / 0.66 / 1.13 / 3.99 |

In place and under the mask meet where the positions before the step are about twice the
selection (2,051 positions here); `GroupRead::Auto` reads in place from there, and at any context
for steps of up to 16 tokens. At exactly twice it still takes the mask, which for steps of 64 to
4,096 queries at 4,096 positions is 4 to 14 % behind in place.

One query: in place 0.14 to 0.17 ms at any context up to 131,072, of which 0.145 ms is the write
of the step's keys and values; by rows 0.16 to 0.18 ms; gathered 0.31 to 0.33 ms; every position
0.16 ms at 1,024, 0.64 ms at 16,384 and 3.87 ms at 131,072.

Memory over the pools during a step of 2,048 queries: at most 16 MB in place, 70 to 130 MB under
the mask.

In float32 the kernels are within 1.7e-6 of the masked attention; in bfloat16 within 9.8e-4 on
these steps, on outputs of magnitude 0.1 to 0.3, and within 1.6e-2 over `check.txt`, on outputs
up to 3.25, which is one step of bfloat16 there (the masked path computes in bfloat16, the
kernels in float32 rounded once).

Layout of the kernel by matrices: all 8 query heads of a key head in a threadgroup and 64
features of the head to a simdgroup are the fastest for steps (4 simdgroups for heads of 256;
8 and 2 are behind, 1 is the slowest); a few queries' lists are split until there are a few
hundred threadgroups. Without the matrix primitive the kernel by rows is used: 48 to 51 ms for
2,048 queries at any context.
