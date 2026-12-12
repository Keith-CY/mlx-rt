# Kernel paths: which of MLX's kernels the hot operations run on

MLX has several kernels for most of the operations a language model spends its time in, and picks
one at every call from the shapes, the element types, the form of the mask and the GPU it runs
on. A call that looks the same to its caller can run on a kernel several times slower than the
best one for want of a detail: the tower of Gemma 4 lost about 150 ms of time to first token to an
additive mask of zeros and heads padded from 72 to 80 features
([bench.md](bench.md), "Where the time to first token goes: the tower's attention").

This document is the audit that followed. It has three parts:

1. [MLX's fast paths](#1-mlxs-fast-paths-and-their-conditions) and the exact conditions under
   which MLX takes each, read from MLX's source at the pinned version.
2. [Every hot call site](#2-call-sites) of the two example models, the batcher and the paged
   cache, with the path it takes on the two machines of milestone 11 and why.
3. [The candidates](#3-candidates-ranked): the call sites that a small change would move to a
   faster path, ranked by what they are worth, with what was measured and what is estimated.

MLX is 0.32.5 (`vendor/mlx`, cfc675e); file names below are under `mlx/backend/metal/` unless
they say otherwise. The machines are an Apple M6 32 GB (GPU architecture `applegpu_g18g`:
generation 18, the base class) and an Apple M3 Ultra 256 GB (`applegpu_g15d`: generation 15, the
Ultra class). MLX reads the generation and the class from that string, and both take part in its
choices. The paths on the M6 were checked by timing (section 3). Those on the M3 Ultra were read
from the source when this was written, its GPU being taken, and the operations were timed there
afterwards, on 2026-12-06: what that found, and what it corrects, is at the end of section 3.

## 1. MLX's fast paths and their conditions

### The kernels for the GPU's neural accelerators

MLX calls them NAX. `metal::is_nax_available()` (`device.cpp`) is true when all of these hold:

- MLX was built with Metal 4, a macOS SDK of 26.2 or later **and a deployment target of 26.2 or
  later** (`CMakeLists.txt` of the backend; otherwise `MLX_METAL_NO_NAX` is defined and the
  kernels are not compiled);
- the program runs on macOS 26.2 or later;
- the GPU's generation is 17 or later (18 for the phone class): Apple M5 and later.

Operations that have such a kernel: matrix products (`steel_gemm_*_nax`), quantized matrix
products (`qmv_nax`, `qmm_*_nax`, `gather_qmm_*_nax`), full attention (`steel_attention_nax`) and
the gated delta recurrence. They take float16 and bfloat16, and float32 unless
`MLX_ENABLE_TF32=0` (the few-row quantized kernel `qmv_nax` for affine weights takes only the two
half types).

The M6 has them; the M3 Ultra does not. `mlx-rt-sys` builds MLX for macOS 14.0 unless
`MACOSX_DEPLOYMENT_TARGET` says otherwise, and the prebuilt core is built for 14.0: such a build
has none of these kernels on any chip ([bench.md](bench.md), "The deployment target": 304 against
1155 tok/s of prefill on the M6). Everything below about the M6 is for a build with
`MACOSX_DEPLOYMENT_TARGET=26.2`.

### Scaled dot-product attention

`fast::scaled_dot_product_attention` (`mlx/fast.cpp`, `scaled_dot_product_attention.cpp`).
Queries `[B, H, Lq, D]`, keys and values `[B, Hkv, Lk, D]`; "half" is float16 or bfloat16; "rows"
is `Lq * H / Hkv`. When MLX does not use a fused kernel it computes the attention from plain
operations (a matrix product, the mask, a softmax in float32 precision, a matrix product):
"unfused" below. That is not always the slow path: for heads of 192, 256 and 512 MLX prefers it
on purpose for most shapes.

| Path | Taken when |
|---|---|
| **Vector kernel** (`sdpa_vector`, one or two passes) | `Lq <= 8`, `Lq <= Lk`, rows at most 32, `D` in {64, 96, 128, 256, 512} (192 is left unfused). `D = 512` only for one query, `H / Hkv = 8`, no array mask and at least 1024 keys (`MLX_SDPA_D512_MIN_KL`). Two passes when the GPU is of the Max or Ultra class and at least 1024 keys are visible, or `Hkv < H` and at least 4096. |
| **Split kernel** (`sdpa_split`) | `Lq <= 8`, rows in 33..128, `Lk >= 128`, `D` in {64, 72, 80, 96, 128, 192, 256}, no array mask, sinks or window, and `Hkv > 1` or (NAX and `D` a multiple of 32). |
| **Full kernel for the neural accelerators** (`steel_attention_nax`) | NAX, `Lq > 8`, and: `D` in {64, 96, 128}, any mask; or `D = 256` with a causal or array mask and (`Lq >= 1024`, or half and `Lq >= 512` and `B * H >= 8`); or `D = 512` with a causal or array mask, `Lq >= 1024` and `B * H * ceil(Lq / 32) >= 1024`. |
| The same kernel, heads of 72 or 80 padded to 96 inside MLX | NAX, half, `Lq > 8`, and by default only `Lq >= 512`, `Lk >= 512`, not causal, **no mask of any kind**, no sinks. `MLX_SDPA_PAD_HEAD_DIM=1` pads whatever the mask, `0` never. |
| **Ordinary full kernel** (`steel_attention`) | `Lq > 8`, `D` in {64, 72, 80, 96, 128} when the two rows above do not apply. Without NAX also: half, causal, `D = 256`, `Lq >= 2048` and `Lq = Lk`. |
| Blocked products for heads of 512 | no NAX, half, `D = 512`, causal, no array mask, `1024 <= Lq <= Lk`. |
| **Unfused** | everything else, in particular `Lq > 8` with `D` in {192, 256, 512} outside the rows above, and `D = 256` or `512` **without a mask** at any length. |
| A fused kernel regardless | the caller passes `force_fused` (an error where no fused kernel exists). |

The kernels need only the last axis contiguous: transposed heads are not copied. A causal mask
with more queries than keys has no fused kernel. `window_size` (MLX's own sliding window) is not
in mlx-c's signature yet (`patches/mlx-c/0001-sdpa-window-size-default.patch`), so a window is an
array mask here.

### Quantized matrix products

`quantized_matmul(x, w, transpose = true)`, as a `Linear` calls it (`quantized.cpp`,
`QuantizedMatmul::eval_gpu` and `dispatch_qmm_t`). `K` inputs, `N` outputs, and `M` rows: when `x`
is contiguous, every leading axis of `x` counts (`M = size / K`), whatever its rank; when it is
not, only the axis before the last, and the others become a batch of separate products.

Before any of this MLX promotes the rows to the common type of `x`, the scales and the biases
(`mlx/ops.cpp`). Scales in float32 with rows in bfloat16 make it a float32 product, which
`qmv_nax` does not take: the checkpoints of the two models store their scales in bfloat16, and
`quantize` of a float32 matrix returns float32 ones (section 3, "A few rows").

The first row of this table that applies is taken:

| Path | Taken when |
|---|---|
| `qmv_nax` (NAX) or `qmv_mma` | `4 <= M <= 16` for affine weights (3 on GPUs before generation 15 that are not Ultras; 6 for the float formats), `K` a multiple of 128, and: with NAX, bits in {3, 4, 5, 6, 8}, **`x` half**, `N >= 512`, `K >= 1024`, `N` a multiple of 32; on an Ultra of generation 15 or later, `N >= 4096` and `K >= 4096`; on other GPUs `N, K >= 512` and `N * K >= 2^20` (2^21 before generation 15). |
| `qmm_t_nax_splitk` | NAX, `8 <= M <` the row limit below, `M * N >= 16384`, `N` and `K` multiples of 64, at most 128 tiles of 64 outputs by 32 or 64 rows. |
| `qmm_t` (matrix kernel; `qmm_t_nax` with NAX and `K` a multiple of 64; split over `K` when there is no batch) | `M >=` the row limit: 33, 25 or 13 on generation 17 and later (for `K, N <= 2048`, `<= 4096`, larger); 13, 15, 13 on generation 15 and 16; 32, 18, 12 on every Ultra. |
| `qmv_quad` | `K` is 128 (or 64) |
| `qmv_wide` | `M >= 2`, and affine weights only from generation 15 |
| `qmv` | one row, or what is left |

The matrix kernels work on tiles of rows, and a product costs by the tile, not by the row:
`qmm_t` on tiles of 32 rows by 32 outputs (64 by 64 for 4-bit weights and half rows when the
rows fill an even number of 32-row tiles or are more than 2048, and the product has at least 160
tiles of 64, 1024 on an Ultra); `qmm_t_nax` on tiles of 32 rows up to 32 rows and of 64 above.
On the M6 the time of a product steps up at every multiple of 32 rows, more at the multiples of
64 (section 3, "A short pass"). `qmv_nax` works on 16 rows whatever it is given.

### Other operations

| Operation | Paths |
|---|---|
| Matrix product (`matmul.cpp`) | A vector on either side goes to `gemv` (from generation 15 a wide variant that reads the matrix once for up to 5 vectors). With NAX: a thin kernel when `N <= 64` or (`M <= 64` and the right side transposed) and the output is not float32; a split over `K` when `K >= 3 * max(M, N)`; the regular NAX kernel otherwise. Without NAX: a split over `K` for small outputs with `K >= max(M, N)`, else the regular kernel. A transposed operand is not copied. |
| Gated delta recurrence (`fast::gated_delta_update`, `gated_delta_update.cpp`) | A kernel only for key and value features of 128 and (key heads, value heads) in {(16, 16), (16, 32), (16, 48), (16, 64), (24, 24), (32, 32)}, without a mask; plain operations position by position otherwise. More than 8 positions run in chunks of 16 with NAX, of 8 without; gates per key feature run position by position. |
| RMS and layer norm (`normalization.cpp`) | One kernel, on the GPU always. It writes into its input when nothing else holds it; it copies the input first when the last axis is not contiguous. The sums are in float32 whatever the element type; the weight is multiplied after the result is rounded to the element type. |
| Rotary positions (`rope.cpp`) | One kernel. The input is copied first when fewer features turn than the head has (partial rotary) or when it has more than three axes and is not contiguous; a shorter kernel (`rope_single`) for one position, a contiguous input and one offset. |
| 1-D convolution (`conv.cpp`) | A depthwise kernel when groups = input channels = output channels, with stride 1, no dilation and no padding; unfolding and a matrix product otherwise. |
| Sort, argsort, partition, argpartition, top-k (`sort.cpp`) | All one full sort on the GPU. |
| Softmax (`softmax.cpp`) | One kernel; `precise` sums in float32 for half inputs; a looped variant above 4096 elements a row. |
| Element-wise chains | One kernel each when the caller wraps them in a compiled function (`mlx/compile.cpp`), one per operation otherwise. |

### Switches read from the environment

Read from the environment at the first use of each and kept (`mlx/config.cpp`):
`MLX_ENABLE_TF32` (1), `MLX_SDPA_PAD_HEAD_DIM`, `MLX_SDPA_BLOCKS`, `MLX_SDPA_D512_MIN_KL`
(1024), `MLX_GATED_DELTA_CHUNK`, `MLX_GATED_DELTA_FALLBACK`, `MLX_CONV_WINOGRAD` (1),
`MLX_DISABLE_COMPILE`, `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER` (how much a command
buffer takes before it is committed: 40 operations and 40 MB on the base and Pro classes, 50 and
50 on Max and Ultra, 20 and 40 on phones), and `MLX_METAL_GPU_ARCH`, which replaces the
architecture string all the choices above read.

## 2. Call sites

The two models are the ones milestone 11 measures: `mlx-community/Qwen3.5-9B-4bit` (hidden size
4096; 32 layers, of which 8 are attention with 16 heads of 256 on 4 key heads and 24 are gated
delta layers with 16 key heads and 32 value heads of 128; MLP of 12288; a vocabulary of 248,320)
and `mlx-community/gemma-4-26b-a4b-it-4bit` (hidden size 2816; 30 layers of 16 heads, sliding-window
layers with heads of 256 on 8 key heads and a window of 1024, global layers with heads of 512 on
2 key heads; MLP of 2112 and 128 experts of 704, 8 a token; a vocabulary of 262,144; a vision
tower of 27 layers with 16 heads of 72, hidden size 1152, MLP of 4304). Both are 4-bit affine
with groups of 64 and bfloat16 activations; the tower's weights are plain bfloat16.

`serve` runs both through the batcher: one forward pass a step over the flat tokens of the step,
`n` decoding sequences (one token each) and pieces of prompts. The batcher sizes a step by time
(300 ms by default), in units of 128 tokens: on both machines a prompt is read in pieces of 128
to 384 tokens.

"=" means the same path as on the M6. A path in **bold** is a candidate of section 3.

### Qwen3.5, a decoding step of `n` sequences

| Operation | Call | Apple M6 32 GB | Apple M3 Ultra 256 GB |
|---|---|---|---|
| Projections and MLP (4096 to 4096, 8192 and 12288, 12288 to 4096) | `Linear::forward` on `[n, 4096]` (or `[n, 1, 4096]`, contiguous: the same `n` rows) | `n = 1`: `qmv`. 2 and 3: `qmv_wide`. 4 to 16: `qmv_nax`, at one time whatever `n` (section 3, "A few rows"). From 17: the matrix kernels for the neural accelerators (`qmm_t_nax_splitk` where its tiles fit, `qmm_t_nax` for 4096 to 12288) | 1: `qmv`. 2 and 3: `qmv_wide`. 4 to 16: `qmv_mma` (every one of these has `N, K >= 4096`). 17: `qmv_wide` for 4096 to 4096, else `qmm_t`; from 18: `qmm_t` |
| The gated delta layers' two small projections (4096 to 32) | the same | `N < 512`: `qmv`, `qmv_wide` from 2 rows, `qmm_t_nax` from 25 | `qmv`, `qmv_wide`, `qmm_t` from 18 |
| Scores of the vocabulary (4096 to 248,320) | `Linear::forward` on `[n, 4096]` | as the first row: `qmv_nax` for 4 to 16 rows, `qmm_t_nax` from 17 (the tiles of the split do not fit) | as the first row |
| Attention | `CacheView::attend` | the library's paged kernel (`serve/paged.rs`), not MLX's attention: one query per sequence read through the block table | = |
| Rotary positions | `rope_dynamic` on `[n, heads, 1, 256]` with `n` offsets, 64 of 256 features turning | copy, then the general kernel (`rope_single` wants one offset, and a partial rotation copies anyway) | = |
| Norms | `rms_norm` | the kernel; in place where the input is not held elsewhere | = |
| Gated delta recurrence, one position | the example's `Recurrence::MlxLm` | mlx-lm's packed kernel through `MetalKernel`, not `fast::gated_delta_update`; equal at one position (0.13 ms each, section 3) | = (not measured) |
| The recurrence's convolution | `conv1d`, 8192 groups of one channel, kernel 4 | MLX's depthwise kernel | = |
| Element-wise chains (SiLU gates, the decay) | `Compiled::shapeless` | one kernel each | = |
| Picking the token | `argmax`; with top-k or top-p `sort` and `argsort` of the vocabulary | one reduction; a full sort each (0.36 ms on the M6 for 248,320 scores) | = |
| Writing keys and values | `scatter` into the pools | in place when the pool is held once | = |
| The recurrent state of the gated delta layers | `CacheView::state`, `set_state` | no pool: the step's state array is kept as it is, a row a sequence, and the next step of the same sequences reads it back without a slice or a copy; rows are gathered only when the sequences of a step change | = |

### Qwen3.5, a piece of a prompt of `L` tokens

| Operation | Call | Apple M6 32 GB | Apple M3 Ultra 256 GB |
|---|---|---|---|
| Projections, MLP | `Linear::forward`, `L` rows (and the step's decoding rows with them) | `qmm_t_nax`: **by tiles of 32 rows** | `qmm_t`: **by tiles of 32 rows** |
| Attention, 8 layers | `gathered` in `serve/cache.rs`: the sequence's blocks taken from the pool, then MLX's attention with the causal flag, 16 heads of 256 on 4, bfloat16 | **`L < 512`: unfused** (MLX's choice for heads of 256). `L >= 512`: the full kernel for the neural accelerators | unfused; the ordinary full kernel only for a first piece of 2048 tokens or more (`Lq = Lk`) |
| The keys and values of the context | `take` of the blocks, `transpose`, `reshape` | two copies of the whole context for each of the 8 layers, a piece | = |
| Gated delta recurrence | `Recurrence::MlxLm` | mlx-lm's packed kernel: about half the time of `fast::gated_delta_update` at 128 positions and more, also against its chunks of 16 for the neural accelerators (section 3) | = (the same kernel; MLX's would run in chunks of 8) |
| Convolution | `conv1d` | depthwise kernel | = |

The example's own engine (`Model::forward`, one sequence with a contiguous cache, as mlx-lm reads
and decodes) calls MLX's attention for decoding too: one query, 4 rows, heads of 256: the vector
kernel, in two passes from 4096 keys on the M6 and from 1024 on the M3 Ultra. Its prompt chunks
take the paths of the table above at their length.

### Gemma 4, text

| Operation | Call | Apple M6 32 GB | Apple M3 Ultra 256 GB |
|---|---|---|---|
| Projections, MLP, scores (2816 to between 1024 and 8192, and to 262,144) | `Linear::forward` | by rows as for Qwen3.5 (2816 is a multiple of 128 and of 64) | = by its own limits; the products narrower than 4096 stay on `qmv_wide` up to the row limit |
| Experts | `SwitchLinear::forward` (`gather_qmm`), sorted by expert from 8 tokens | fewer than 64 tokens: a `gather_qmv` a pair; from 64 tokens (4 pairs an expert) `gather_qmm_rhs`, its NAX kernel | = without NAX |
| Attention while decoding | `CacheView::attend` | the paged kernel (heads of 256 and of 512) | = |
| Attention, sliding-window layers, a piece of `L` tokens | `gathered`: a bool mask of the window and the causal order, heads of 256 on 8 | **`L < 512`: unfused**; from 512 the full kernel for the neural accelerators, **with the mask as an array even where the window does not bind** | unfused at every length (the ordinary kernel for heads of 256 wants the causal flag) |
| Attention, global layers, a piece of `L` tokens | `gathered`: the causal flag, heads of 512 on 2 | **unfused below about 2048 tokens** (`16 * ceil(L / 32) >= 1024`) | unfused; blocked products from 1024 |
| Norms, rotary positions, element-wise chains | as Qwen3.5 | | |

### Gemma 4, the vision tower (2,394 patches for the picture of workload 5)

| Operation | Call | Apple M6 32 GB | Apple M3 Ultra 256 GB |
|---|---|---|---|
| Attention, 27 layers | `scaled_dot_product_attention`, heads of 72, no mask | the full kernel for the neural accelerators, padded to 96 inside MLX (since the change of bench.md's tower section) | the ordinary full kernel |
| Projections and MLP | plain matrix products, bfloat16, 2,394 rows | the regular NAX kernel (4304 is not a multiple of 64: the kernel's unaligned variant) | the regular kernel |
| **Norms of queries, keys and values**, 81 a picture | `precise_rms_norm`: a cast, MLX's RMS norm and a cast back (before candidate 1 was merged: a cast, a square, a mean, an addition, a reciprocal root, one or two products and a cast) | MLX's RMS norm kernel between two casts, 3 kernels (8 or 9 element-wise kernels before) | = |
| Rotation in two dimensions | slices, products and concatenations | about 11 kernels a call, 22 a layer; MLX's rotary kernel turns by one position a row and has no path for two | = |

### The batcher and the paged cache

| Operation | Path |
|---|---|
| A step sent ahead | evaluated by its tokens and the recurrent state only, so that the pools are written in place (bench.md, "Decode: a step sent ahead copied the KV pools") |
| A prompt step | one evaluation a layer (a yield point after each); the prefill work in progress sends layers ahead instead |
| Sampling | greedy rows: one `argmax` for the batch. Other rows: one chain a row, with a full sort for top-k and another for top-p |
| Snapshots, the prefix cache | slices and copies of pool blocks; no kernel choice in them |

## 3. Candidates, ranked

Gains are for the Apple M6 32 GB at full power (`pmset`: `lowpowermode 0`) unless a line says
otherwise. "Measured" is a timing of this audit; "estimated" is a measured time of the operation
times the number of calls, not a timing of a whole request. A change that moves an operation to
another kernel changes the rounding of its sums, so it needs the correctness gate under
milestone 4's rule; "exact" means bit for bit the same numbers. The column of the Apple M3 Ultra
256 GB was read from the source, or said what serve was seen to do there; where it says
"measured", the operation was timed there afterwards
([Measured on the Apple M3 Ultra 256 GB](#measured-on-the-apple-m3-ultra-256-gb)). Nothing of
this audit was tried in serve on that machine but candidate 1.

| # | Operation, and where | Path now | Faster path, and its condition | Gain, Apple M6 32 GB | Gain, Apple M3 Ultra 256 GB | Answers | Status |
|---:|---|---|---|---|---|---|---|
| 1 | The norms of queries, keys and values in Gemma 4's tower, 81 a picture (`precise_rms_norm`, `crates/mlx-rt-models/src/gemma4/vision.rs`) | MLX's RMS norm kernel on the float32 cast, one kernel and two casts, since the change was merged (before: 8 or 9 element-wise kernels in float32) | taken | measured: 0.82 to 0.42 ms a norm; workload 5's time to first token 700.6 to 672.3 ms and 699.6 to 671.1 ms (28 ms, 4.0 %) | measured: 0.38 to 0.30 ms a norm, and no gain in the request: workload 5's time to first token 520.8 to 520.3 ms and 520.9 to 520.6 ms | rounding: 5 of 2,757,888 elements of a norm, by one bfloat16 step (13 on the M3 Ultra). The image gate passes under milestone 4's rule (two answers equal, one parting at a tie; on the M3 Ultra all three equal) | merged (pull request #53). Main measured again at full power: 700.7 to 671.5 ms and 699.8 to 673.7 ms, the gate the same |
| 2 | Attention over a piece of a prompt of 128 to 511 tokens, heads of 256: Qwen3.5's 8 attention layers, Gemma 4's 25 sliding-window layers (`fast::scaled_dot_product_attention`, from `gathered` in `serve/cache.rs`) | unfused below 512 queries (MLX's choice) | the fused kernel for the neural accelerators, asked for with `force_fused` | measured: the call 1.14 to 1.7 times faster (first table below). In serve, workload 1's prefill: +0.2, +1.2 and +0.9 % in three rounds whose own medians move by 2 % | measured, the call only. That GPU has no kernel for neural accelerators, but `force_fused` gets MLX's ordinary full kernel there, which takes heads of 256. It is 1.12 to 1.36 times faster where the queries are the whole context (128 to 1024 tokens: the first piece of a prompt), 1.05 to 1.30 times slower for 128 to 1024 queries over 4096 keys (every piece after the first), and faster again for 2048 over 4096 (second table below). Not tried in serve | rounding (most elements, by at most 0.004); the gate's three answers were the same with and without | measured, not proposed: the gain in serve is within the spread, and the open change that reads a prompt in longer pieces (512 tokens and more) gets this kernel from MLX itself |
| 3 | The same, heads of 512: Gemma 4's 5 global layers | unfused below about 2000 queries | the same kernel with `force_fused`, 128 to 1024 queries | measured: the call 1.2 to 1.8 times faster; estimated 1.4 ms of workload 5's prompt (5 layers at 344 tokens), 6 ms a piece of 1024 tokens | none, measured: MLX refuses `force_fused` there for heads of 512 (no fused kernel without neural accelerators) | rounding | listed |
| 4 | A pass of a number of tokens that is not a multiple of 32: the quantized products of every layer (`Linear::forward`) | MLX's matrix kernels work on tiles of 32 rows: 97 rows cost what 128 do | by the caller only: lengths that are multiples of 32. The batcher's pieces are (units of 128); what is left over is the last piece of a prompt and the pass of a resumed turn, whose length is given. Splitting the rows after the last full tile off to the few-row kernel does not pay: the extra call costs more than the tile on the M6 | measured: a pass of 96 tokens after 2340 takes 111.5 ms, of 97 121.1, of 128 130.4, of 129 158.0, of 132 157.7; all of the steps are in the layers' quantized products. A product of 100 rows as 96 and 4: 0.80 to 1.01 ms (4096 to 12288), slower | seen in serve: 117 to 125 ms for passes of 82 and 91 tokens, 152 to 155 ms for 100. The products step at the same rows there (4096 to 12288: 0.89 ms at 96 rows, 1.08 at 97 and at 128, 1.25 at 129). The split, measured since, is faster there: candidate 10 | exact for other lengths; rounding for a split | not a fault of the call: listed |
| 5 | The mask of a sliding-window layer whose window does not bind: the context is shorter than the window (`gathered`: a bool array) | the fused kernel reads the mask as an array | the causal flag: no mask to read | measured: 0.53 to 0.36 ms a call at 512 queries and keys, 0.92 to 0.72 at 512 over 1024; none below 512 queries (unfused either way). Estimated 4 to 5 ms a piece of 512 tokens or more, for the pieces inside the first 1024 tokens | none, measured: 0.60 and 0.61 ms at 512 queries and keys, 0.90 and 0.91 at 512 over 1024 (unfused either way) | exact: 0 elements differ at 344, 512 and 1024 tokens | listed |
| 6 | The keys and values a piece of a prompt attends over (`gathered`: `take`, `transpose`, `reshape` of the pool's blocks) | two copies of the whole context for every attention layer of every piece | pools laid out so that a sequence's blocks are one array, head first: no copy | not measured; the copies grow with the context, as the attention itself does | the same | exact | listed: a change of the pool's layout |
| 7 | The experts of a piece of fewer than 64 tokens (`SwitchLinear::forward`, sorted by expert from 8 tokens) | `gather_qmv`, a product a pair of token and expert | `gather_qmm_rhs` runs from 4 pairs an expert: 64 tokens of 8 experts among 128. Below that the unsorted call does the same work without the sort | not measured | not measured | exact | listed |
| 8 | The tower's rotation in two dimensions, 54 a picture (`crates/mlx-rt-models/src/gemma4/vision.rs`) | about 11 element-wise kernels a call (42 ms a picture in bench.md's stages) | none in MLX: its rotary kernel has no path for two position axes. A kernel of one's own (`MetalKernel`) would be one | not measured (MLX's compiled function around it was tried in bench.md: 483 ms against 487 to 491 for the tower) | the same | rounding | listed: a new kernel |
| 9 | How much a command buffer takes before it is committed (`MLX_MAX_OPS_PER_BUFFER`, `MLX_MAX_MB_PER_BUFFER`: 40 and 40 on the M6, 50 and 50 on the M3 Ultra) | MLX's defaults | larger buffers commit less often in a decoding step of about 1,400 operations | not measured | not measured | exact | listed: an environment switch to try, no code |
| 10 | On the M3 Ultra, the rows after the last full tile of 32 in a quantized product of Qwen3.5's sizes (`Linear::forward`): the pass of a resumed turn, the last piece of a prompt | one call of `qmm_t`: the 4 rows after 96 cost a whole tile | two calls joined: the full tiles to `qmm_t`, the 4 to 16 rows left to the few-row kernel (`qmv_mma` on that GPU, for products with `N` and `K` of 4096 and more) | none: slower for every shape (candidate 4) | measured, one product: 100 rows as 96 and 4 take 12 to 18 % less than 100 rows in one call (0.52 to 0.46 ms for 4096 to 4096, 1.16 to 0.95 for 12288 to 4096); 132 as 128 and 4, 6 to 10 % less; 140 as 128 and 12, 4 to 6 % less (third table below). Not tried in serve, where the pass of 100 tokens of a resumed turn takes 156 to 158 ms against 126 to 128 for 82 and 91 | rounding, not counted: the two kernels sum in different orders | listed: to try in serve on that GPU, with the correctness gate |

### Attention over a piece of a prompt (2, 3, 5)

One call of MLX's attention on the M6, bfloat16, the median of 5 rounds of 15 calls with the arms
in turns ([`m6-ops.jsonl`](bench/kernel-paths/m6-ops.jsonl),
[`m6-ops2.jsonl`](bench/kernel-paths/m6-ops2.jsonl)). Qwen3.5's shape: 16 heads of 256 on 4 key
heads, the causal flag.

| Queries over keys | MLX's choice, ms | `force_fused`, ms | |
|---|---:|---:|---|
| 16 over 2436 | 0.30 | 0.45 | unfused is faster |
| 32 over 2436 | 0.29 | 0.42 | unfused is faster |
| 64 over 2436 | 0.45 | 0.45 | |
| 100 over 2436 | 0.74 | 0.70 | |
| 132 over 2436 | 0.93 | 0.78 | |
| 128 over 4096 | 1.16 | 1.02 | |
| 256 over 1024 | 0.65 | 0.46 | |
| 256 over 4096 | 2.28 | 1.48 | |
| 384 over 2048 | 1.69 | 1.07 | |
| 384 over 4096 | 3.28 | 1.99 | |
| 448 over 4096 | 3.99 | 2.64 | |
| 511 over 4096 | 4.38 | 2.60 | |
| 512 over 4096 | 2.60 | 2.60 | MLX picks the fused kernel: the same numbers, bit for bit |
| 1024 over 4096 | 4.55 | 4.54 | the same |

Below 512 queries the two differ by rounding: 63 % of the elements, by at most 0.004. 511
queries cost 1.7 times what 512 do.

Gemma 4's shapes. Sliding-window layers, 16 heads of 256 on 8 key heads, with a bool mask that
says what the causal flag says:

| Queries over keys | bool mask, ms | causal flag, ms | bool mask, forced | causal flag, forced |
|---|---:|---:|---:|---:|
| 128 over 128 | 0.20 | 0.20 | 0.17 | 0.16 |
| 344 over 344 | 0.42 | 0.42 | 0.36 | 0.31 |
| 512 over 512 | 0.53 | 0.36 | 0.53 | 0.36 |
| 512 over 1024 | 0.92 | 0.72 | 0.93 | 0.73 |

The mask and the flag give the same numbers bit for bit (344, 512 and 1024 tokens). Global
layers, 16 heads of 512 on 2 key heads, the causal flag: 344 over 344, 0.67 ms as MLX chooses and
0.40 forced; 1024 over 1024, 2.95 and 1.67.

Candidate 2 in serve: the wrapper passing `force_fused` for 128 to 511 queries of heads of 256
(and to 1024 of heads of 512) with a causal or bool mask on a GPU with neural accelerators,
against main (2051f2e). Workload 1 on the M6 at full power, the two in turns, 5 runs each
([`bench/kernel-paths/fused/`](bench/kernel-paths/fused/)):

| Prefill of 4096 tokens, tok/s (median) | round 1 | round 2 | round 3 |
|---|---:|---:|---:|
| main | 1072.7 | 1056.9 | 1049.5 |
| with `force_fused` | 1074.8 | 1069.8 | 1058.9 |
| | +0.2 % | +1.2 % | +0.9 % |

The estimate was 1.4 to 2.8 % (8 layers a piece of 384 tokens, 0.6 to 1.3 ms a layer). Main's
own median moves by 2.2 % over the three rounds, so the gain is not told from the session's
drift. Decode is equal (30.1 to 30.4 tok/s in both). The gate's three answers are the same
strings with and without it (two equal to mlx-lm's, the third parting where bench.md's gate
does).

### A few rows (not a candidate for the two models)

A decoding step of `n` sequences is `n` rows in every quantized product. With the scales and
biases in bfloat16, as the two checkpoints store them, the M6 runs 4 to 16 rows on `qmv_nax` at
one time whatever `n`; adding rows of zeros up to 16 gives the same numbers bit for bit in the
same time. With the scales in float32, as `quantize` returns them for a float32 matrix, MLX
promotes the rows to float32, `qmv_nax` does not take them, and the time grows with the rows up
to the row limit of the matrix kernel (13 for these). One product on the M6, 4-bit in groups of
64, bfloat16 rows, the median of 5 rounds of 12 calls
([`m6-rows.jsonl`](bench/kernel-paths/m6-rows.jsonl), `rows.py`):

| Rows | 4096 to 248,320, bfloat16 scales, ms | float32 scales, ms | 4096 to 12288, bfloat16 scales, ms | float32 scales, ms |
|---:|---:|---:|---:|---:|
| 1 | 3.81 | 4.33 | 0.32 | 0.35 |
| 3 | 3.75 | 4.28 | 0.32 | 0.35 |
| 4 | 4.28 | 4.40 | 0.36 | 0.36 |
| 6 | 4.31 | 6.54 | 0.36 | 0.42 |
| 8 | 4.30 | 8.70 | 0.36 | 0.52 |
| 10 | 4.31 | 11.67 | 0.36 | 0.67 |
| 12 | 4.30 | 14.31 | 0.36 | 0.79 |
| 13 | 4.29 | 6.89 | 0.36 | 0.51 |
| 16 | 4.30 | 6.35 | 0.36 | 0.49 |
| 17 | 5.23 | 6.40 | 0.43 | 0.50 |
| 32 | 5.74 | 6.77 | 0.45 | 0.51 |

The models are on the left columns: nothing to gain. A caller that quantizes a matrix itself and
multiplies half rows by it is on the right ones, 3.3 times slower at 12 rows of a vocabulary;
casting the scales and biases to the type of the rows moves it to the left (the products then
differ by up to 0.04, the scales having fewer bits). `Linear` does not do that by itself: it
would change the numbers of callers that mean float32. The first two probes (`ops.py`,
`ops2.py`) took their matrices from `quantize` and so measured the right columns; their rows of
quantized products are superseded by `rows.py`.

### A short pass (4)

In serve a short pass over a long context was seen to step up at multiples of 32 tokens: on the
M3 Ultra 117 to 125 ms for passes of 82 and 91 tokens from position 2336 and 152 to 155 ms for
100; on the M6 121 ms for 128 tokens and 143 for 132. The steps are MLX's, not the batcher's (its
unit is 128 tokens, and the example's own engine, which has no batcher and no paged cache, steps
the same). The last piece of a prompt of 2436 tokens on the M6, every mixer and every MLP
evaluated on its own, the median of 3 runs
([`m6-pass-by-kind.txt`](bench/kernel-paths/m6-pass-by-kind.txt); `prefill_parts --only layers`
of the prefill work, built at 7cc7dfd):

| Tokens in the pass | 24 recurrent mixers, ms | 8 attention mixers, ms | 32 MLPs, ms | sum, ms | the recurrence alone, 24 times, ms |
|---:|---:|---:|---:|---:|---:|
| 82 | 30.1 | 14.2 | 62.5 | 106.8 | 2.8 |
| 91 | 30.9 | 14.7 | 63.4 | 109.0 | 3.1 |
| 96 | 31.7 | 14.8 | 65.0 | 111.5 | 3.3 |
| 97 | 34.2 | 16.4 | 70.5 | 121.1 | 3.4 |
| 100 | 35.4 | 16.8 | 73.1 | 125.3 | 3.4 |
| 128 | 37.1 | 17.5 | 75.8 | 130.4 | 4.3 |
| 129 | 43.3 | 20.5 | 94.2 | 158.0 | 4.4 |
| 132 | 43.2 | 20.6 | 93.9 | 157.7 | 4.4 |

One token more costs 10 ms at 96 and 28 ms at 128, in the MLPs and in the mixers' projections;
the recurrence itself (mlx-lm's kernel, a position at a time) and the attention do not step. The
products alone show the same in MLX's Python package ([`m6-rows.jsonl`](bench/kernel-paths/m6-rows.jsonl),
the groups named `piece`): 4096 to 12288 takes 0.50 ms at 64 rows and 0.70 at 65, 0.72 at 96 and
0.81 at 97, 0.85 at 128 and 1.01 at 129; 82, 91 and 96 rows cost the same, and so do 97, 100,
127 and 128. `qmm_t_nax` works on tiles of rows (section 1), and a tile costs the same full or
with one row in it. On the M3 Ultra the kernel is `qmm_t` with tiles of 32 rows (100 rows make
an even number of them, but too few tiles of 64 for its larger tiling): 82 and 91 tokens are 3
tiles and 100 are 4, which is the 117 to 125 against 152 to 155 ms seen there.

Nothing in how the product is called avoids the tile. The rows after the last full tile could
go to the few-row kernel in a call of their own; on the M6 that is slower for every shape
([`m6-split.jsonl`](bench/kernel-paths/m6-split.jsonl), `split.py`):

| Rows | 4096 to 4096, ms | 4096 to 8192, ms | 4096 to 12288, ms | 12288 to 4096, ms |
|---|---:|---:|---:|---:|
| 96 | 0.36 | 0.53 | 0.75 | 0.79 |
| 100 | 0.40 | 0.62 | 0.80 | 0.85 |
| 100 as 96 and 4 | 0.42 | 0.74 | 1.01 | 1.07 |
| 128 | 0.41 | 0.64 | 0.86 | 0.91 |
| 132 | 0.44 | 0.75 | 1.01 | 1.09 |
| 132 as 128 and 4 | 0.47 | 0.82 | 1.12 | 1.16 |

A call of 4 rows costs 0.17 to 0.38 ms on the M6 and a tile 0.03 to 0.18. On the M3 Ultra it is
the other way round: a tile costs 0.10 to 0.28 ms and 4 rows in a call of their own 0.04 to
0.07, so the split is faster for every shape (candidate 10,
[below](#measured-on-the-apple-m3-ultra-256-gb)). What the caller can
do on both machines is choose lengths: a pass costs by `ceil(tokens / 32)`, so tokens up to the
next multiple of 32 are free, and pieces cut at multiples of 32 waste nothing (the batcher's
are).

### Not candidates

- **The recurrent state of the gated delta layers.** The paged cache keeps no pool for it. A step's
  new state is one array with a row a sequence; each slot holds its row of it, and the next step
  of the same sequences in the same order reads that array as it is (`CacheView::state`): no
  slice, no slice update, no copy, and a step of one sequence never touches a pool. Rows are
  gathered and joined only in a step whose sequences changed. What a pool would cost is in the
  decode-step work's probe (`decode_parts`, built at f985209), on the M6
  ([`m6-decode-parts.txt`](bench/kernel-paths/m6-decode-parts.txt)): the 24 recurrent mixers
  through the cache take 7.27 ms a step with 1 slot and 7.26 with 16, against 7.23 on the
  example's engine, which keeps the state as an array. The probe's own rows for a pool, which
  serve does not have: a slice and a slice update of a pool of one slot 0.92 ms for the 24
  layers, the same as keeping the array; of a pool of 16 slots 12.36 ms (13.03 with `take` and
  `scatter`), because MLX writes in place only into an array nothing else in the step reads, and
  a step reads the state before it writes it: every step copies the pool.
- **The gated delta recurrence.** The example runs mlx-lm's packed kernel, not
  `fast::gated_delta_update`. On the M6 the two are equal at one position (0.13 and 0.14 ms) and
  mlx-lm's is the faster from there: 0.32 against 0.50 ms at 128 positions, 0.93 against 1.75 at
  512, 3.06 against 6.63 at 2048.
- **Picking the token.** `sort`, `argsort`, `argpartition` and `topk` of 248,320 scores all
  take 0.36 ms on the M6 (one full sort), `argmax` 0.16: a partition would not be faster than the
  sort top-k and top-p use.
- **Rotary positions while decoding.** `rope_single` wants one offset and a full rotation; the
  batch has `n` offsets and a partial one. The arrays are `n` rows: nothing worth it.
- **Attention while decoding.** The batcher's is the library's own paged kernel, not MLX's.
- **The convolution of the gated delta layers.** Already MLX's depthwise kernel.
- **The deployment target.** A build for macOS 14.0 has none of the kernels for the neural
  accelerators; bench.md has it ("The deployment target").

### Measured on the Apple M3 Ultra 256 GB

The scripts of this audit, run there on 2026-12-06 with MLX's Python package 0.32.5 in two holds
of its GPU (`ops2.py` and `rows.py` in one, `ops-guarded.py` and `split.py` in another):
[`m3-ultra-ops.jsonl`](bench/kernel-paths/m3-ultra-ops.jsonl) (`ops-guarded.py`: `ops.py` with
every arm tried once first, so that one MLX refuses is reported and left out),
[`m3-ultra-ops2.jsonl`](bench/kernel-paths/m3-ultra-ops2.jsonl),
[`m3-ultra-rows.jsonl`](bench/kernel-paths/m3-ultra-rows.jsonl) and
[`m3-ultra-split.jsonl`](bench/kernel-paths/m3-ultra-split.jsonl). Candidate 1 in serve there is
in bench.md ("Gemma 4 on the second machine").

**Candidate 1.** One norm of `[1, 2394, 16, 72]` in bfloat16: 0.38 ms element-wise in float32,
0.30 ms through MLX's kernel on the float32 cast (13 of 2,757,888 elements differ, by at most
0.008), 0.25 ms on the bfloat16 input (717,151 differ). The change saves 0.07 ms a norm where it
saves 0.40 on the M6, and workload 5's time to first token does not move there (520.8 to 520.3
ms and 520.9 to 520.6 ms).

**Candidates 2, 3 and 5.** The table above said of candidate 2 that this GPU has no such kernel.
It has none for neural accelerators, but `force_fused` is not an error there for heads of 256:
MLX's ordinary full kernel takes them when asked (unasked, only for 2048 queries and more over as
many keys). Qwen3.5's shape, 16 heads of 256 on 4 key heads, the causal flag, bfloat16:

| Queries over keys | MLX's choice, ms | `force_fused`, ms | |
|---|---:|---:|---|
| 128 over 128 | 0.27 | 0.25 | |
| 256 over 256 | 0.35 | 0.29 | |
| 384 over 384 | 0.49 | 0.38 | |
| 512 over 512 | 0.61 | 0.47 | |
| 1024 over 1024 | 1.55 | 1.13 | |
| 2048 over 2048 | 3.00 | 3.00 | MLX picks the fused kernel |
| 100 over 2436 | 0.84 | 1.01 | unfused is faster |
| 132 over 2436 | 0.96 | 1.02 | unfused is faster |
| 128 over 4096 | 1.11 | 1.44 | unfused is faster |
| 256 over 4096 | 1.50 | 1.89 | unfused is faster |
| 384 over 4096 | 2.28 | 2.43 | unfused is faster |
| 512 over 4096 | 2.61 | 2.90 | unfused is faster |
| 1024 over 4096 | 4.91 | 5.17 | unfused is faster |
| 2048 over 4096 | 9.48 | 8.11 | |

The fused kernel is the faster one where a piece is the whole context, which is the first piece
of a prompt, and the slower one for a piece of up to 1024 tokens over a longer context, which is
every piece after it; from 2048 queries it is faster over 4096 keys too. So on this GPU the
candidate is the first piece (0.03 to 0.41 ms a layer) and pieces of 2048 tokens, not every
piece of 128 to 511 tokens as on the M6; the two differ by rounding here as there (63 % of the
elements, by at most 0.004). Not tried in serve.

Gemma 4's sliding-window shape (16 heads of 256 on 8 key heads): unforced, the bool mask and the
causal flag take the same time (0.60 and 0.61 ms at 512 queries and keys, 0.90 and 0.91 at 512
over 1024) and give the same numbers bit for bit: candidate 5 gains nothing there, as read from
the source. Forced, the causal flag is faster than MLX's choice (0.47 against 0.61 ms at 512
over 512, 0.81 against 0.91 at 512 over 1024) and the bool mask slower (0.65 and 1.05). Its
global layers' heads of 512 (candidate 3): MLX refuses `force_fused`; unforced 0.62 ms at 344
queries and keys and 2.08 at 1024.

**Candidates 4 and 10.** The products step at multiples of 32 rows, as read from the source
(`qmm_t`, tiles of 32). 4-bit in groups of 64, bfloat16 rows and scales:

| Rows | 4096 to 4096, ms | 4096 to 8192, ms | 4096 to 12288, ms | 12288 to 4096, ms |
|---:|---:|---:|---:|---:|
| 64 | 0.37 | 0.52 | 0.70 | 0.74 |
| 65 | 0.43 | 0.72 | 0.88 | 0.93 |
| 96 | 0.43 | 0.73 | 0.89 | 0.94 |
| 97 | 0.52 | 0.83 | 1.08 | 1.22 |
| 128 | 0.51 | 0.83 | 1.08 | 1.21 |
| 129 | 0.58 | 0.95 | 1.25 | 1.37 |

The rows after the last full tile in a call of their own, which is slower on the M6, is faster
here for every shape and every count tried (`split.py`):

| Rows | 4096 to 4096, ms | 4096 to 8192, ms | 4096 to 12288, ms | 12288 to 4096, ms |
|---|---:|---:|---:|---:|
| 32 | 0.28 | 0.37 | 0.43 | 0.45 |
| 36 | 0.35 | 0.52 | 0.63 | 0.69 |
| 36 as 32 and 4 | 0.31 | 0.42 | 0.52 | 0.51 |
| 64 | 0.36 | 0.52 | 0.63 | 0.69 |
| 68 | 0.42 | 0.63 | 0.83 | 0.89 |
| 68 as 64 and 4 | 0.39 | 0.57 | 0.73 | 0.75 |
| 96 | 0.42 | 0.63 | 0.83 | 0.88 |
| 100 | 0.52 | 0.77 | 1.02 | 1.16 |
| 100 as 96 and 4 | 0.46 | 0.68 | 0.90 | 0.95 |
| 128 | 0.51 | 0.77 | 1.03 | 1.16 |
| 132 | 0.57 | 0.89 | 1.19 | 1.32 |
| 132 as 128 and 4 | 0.54 | 0.83 | 1.08 | 1.21 |
| 140 | 0.57 | 0.89 | 1.19 | 1.33 |
| 140 as 128 and 12 | 0.55 | 0.86 | 1.13 | 1.25 |

100 rows as 96 and 4 take 12, 12, 12 and 18 % less than 100 rows in one call; 132 as 128 and 4,
6 to 10 % less; 140 as 128 and 12, 4 to 6 %; 36 as 32 and 4, 12 to 26 %. The split still costs
more than the full tiles alone (0.04 to 0.07 ms over 96 rows, where the tile costs 0.10 to 0.28),
so lengths at multiples of 32 stay the best a caller can do. The probe does not count the
elements that differ between the split and the whole; two kernels sum in different orders, so
the split is a change of rounding. Not tried in serve: the pass it is for is the 100 tokens of a
resumed turn, 156 to 158 ms on this machine against 126 to 128 ms for 82 and 91.

**A few rows.** With the scales in bfloat16, 4096 to 12288 takes 0.20 ms for one row, 0.24 for
4 to 8, 0.29 to 0.30 for 9 to 16 and 0.40 to 0.41 for 17 to 32; the scores of the vocabulary (4096 to
248,320) 0.97, 1.28, 2.10 to 2.13 and 3.98 to 4.05. Section 2 has 4 to 16 rows on one kernel
(`qmv_mma`) on this GPU; the step between 8 and 9 rows is not in the conditions of section 1 and
was not looked into. Rows of zeros added up to 16 give the same numbers bit for bit for 4 rows
and more, at the time of 16. With the scales in float32 the times take the same steps, up to
13 % higher (but for 17 rows of 4096 to 4096, 0.49 ms against 0.28): they do not grow with the
rows as the M6's right-hand columns do, where float32 scales lose the kernel for the neural
accelerators.

**The recurrence and picking the token.** mlx-lm's packed kernel against
`fast::gated_delta_update`: 0.19 and 0.19 ms at one position, 0.28 against 0.35 at 128, 0.52
against 0.80 at 512, 1.43 against 2.61 at 2048, as on the M6. `sort`, `argsort`, `argpartition`
and `topk` of 248,320 scores take 0.38 ms each and `argmax` 0.27.

Left to do there: candidates 2 and 10 in serve, with the gate; candidates 6 to 9, which are
measured on neither machine.

## How it was measured

The operations were timed in MLX's Python package 0.32.5, the version `vendor/mlx` pins, whose
wheel has the kernels for the neural accelerators: the scripts in
[`bench/kernel-paths/`](bench/kernel-paths/) (`ops.py`, `ops2.py`, `rows.py`, `split.py`) build
one call at the model's shapes and element types, evaluate it and wait. Every group takes its
arms in turns, round by round in alternating order; a number is the median over 5 rounds of the
round's median of 12 or 15 calls, and the files have each arm's lowest and highest round. Where
two arms should give the same numbers the scripts count the elements that differ.

The paths of section 2 on the M6 follow from the conditions of section 1 and were checked
against these timings where a timing tells two paths apart (the fused and unfused attention at
511 and 512 queries, the few-row kernel at 4 to 16 rows and its absence with float32 scales, the
tiles of the matrix kernels). The paths on the M3 Ultra were read from the source; the same
scripts were run there afterwards
([Measured on the Apple M3 Ultra 256 GB](#measured-on-the-apple-m3-ultra-256-gb)), and section
2's column for it was not gone through again against them.

Whole requests were measured with `tools/bench/bench.py` against `serve` built with the `size`
profile and `MACOSX_DEPLOYMENT_TARGET=26.2`, the builds compared in turns in one session, with
the gate of bench.md in the same session. All of it on the Apple M6 32 GB (macOS 27.0.1) at full
power: `pmset -g` showed `lowpowermode 0` before and after every session. The later timings on
the Apple M3 Ultra 256 GB (macOS 26.4.1) are the operations alone, in two holds of its GPU on
2026-12-06, and candidate 1 in serve.
