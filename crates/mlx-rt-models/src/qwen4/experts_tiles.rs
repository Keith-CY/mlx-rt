//! Metal kernels for the picked experts of a piece of a prompt: the (token, expert) pairs in the
//! order of their experts, each expert's pairs multiplied by its packed matrix in tiles of 8
//! pairs.
//!
//! MLX's kernel for pairs sorted by their experts (`affine_gather_qmm_rhs` in `quantized.h` of
//! MLX, MIT license, Copyright Apple Inc.) computes a tile of 16 pairs by 32 outputs with two
//! groups of 32 threads: it unpacks 32 by 32 weights into the threadgroup's memory, copies 16
//! by 32 inputs there, and multiplies them as 8 by 8 matrices
//! (`simdgroup_multiply_accumulate`), whatever number of the 16 pairs the expert has. A piece
//! of 128 tokens has four pairs an expert, so three quarters of that work is on rows of zeros.
//!
//! The kernels here compute the same sums in the same order with tiles of 8 pairs by 32 outputs,
//! one group of 32 threads each: an expert with up to 8 pairs costs half as many products. Every
//! thread reads the two inputs and the weights of its own places of the matrices where they lie,
//! so nothing is copied to the threadgroup's memory and no thread waits for another. The gate
//! and up products of a tile are computed together, over the same inputs, with their
//! activation, and the inputs are read by the pairs' places in place of being gathered first.
//!
//! The values are those of MLX's kernel bit for bit: an input is read in its element type and
//! widened, a weight is unpacked by MLX's expression (`dequantize`) and rounded to the element
//! type before it is widened, and an output is the sum over the inputs in blocks of 8 that
//! `simdgroup_multiply_accumulate` adds in float32, rounded to the element type at the end. The
//! tiles are found as MLX finds them (`schedule_row_tile` of MLX's `utils.h`, which every kernel
//! includes).
use std::sync::OnceLock;

use mlx_rt::fast::{KernelSource, Launch, MetalKernel, TemplateArg};
use mlx_rt::{Array, Dtype, Error, Quantization, Result};

/// The most blocks of 8 pairs a tile has.
const BLOCKS: i32 = 2;

/// [`BLOCKS`], or what the environment asks for while the kernels are being measured.
fn blocks() -> i32 {
    std::env::var("QWEN4_TILES_TM").ok().and_then(|v| v.parse().ok()).unwrap_or(BLOCKS)
}

fn columns() -> i32 {
    std::env::var("QWEN4_TILES_BN").ok().and_then(|v| v.parse().ok()).unwrap_or(COLUMNS)
}

/// The outputs of a tile: four matrices of 8 by 8 a thread.
const COLUMNS: i32 = 32;

/// `silu(g) * u`, each operation rounded to the element type as the plain operations round
/// them, and one weight of a packed row: the value at `k` of the row at `p`, by MLX's
/// `dequantize`, rounded to the element type.
const HELPERS: &str = r#"
template <typename T>
inline T qwen4_tiles_swiglu(T g, T u) {
    #pragma METAL fp contract(off)
    auto e = 1 / (1 + metal::precise::exp(metal::abs(g)));
    const T gate = (g < 0) ? e : 1 - e;
    const T silu = g * gate;
    return silu * u;
}

// `p` is at the byte of the value, `shift` its first bit there, `wide` whether it goes on in
// the next byte; `odd` says which value of a byte of two it is
template <typename T, int BITS>
inline float qwen4_tiles_weight(const device uint8_t* p, int shift, bool wide, bool odd, float s, float b) {
    if (BITS == 8) {
        return static_cast<float>(static_cast<T>(s * p[0] + b));
    }
    if (BITS == 4) {
        if (odd) {
            const float sc = s / 16.0f;
            return static_cast<float>(static_cast<T>(sc * (p[0] & 0xf0) + b));
        }
        return static_cast<float>(static_cast<T>(s * (p[0] & 0x0f) + b));
    }
    int low = p[0];
    if (wide) {
        low |= int(p[1]) << 8;
    }
    const int q = (low >> shift) & ((1 << BITS) - 1);
    return static_cast<float>(static_cast<T>(q * s + b));
}
"#;

/// A threadgroup is one group of 32 threads: 8 pairs of one expert by `BN` outputs of one
/// matrix, or of two matrices over the same inputs (`DUAL`), whose outputs then go through the
/// activation. A thread holds two neighbouring values of a row of each 8 by 8 matrix: of the
/// inputs (pair by input), of the weights (input by output) and of the sums (pair by output).
const PRODUCT: &str = r#"
    constexpr int FRAGS = BN / 8;
    constexpr int SETS = DUAL ? 2 : 1;
    const uint lane = thread_index_in_simdgroup;
    const int M = order_shape[0];
    int row;
    int group;
    short rows;
    if (!schedule_row_tile<8 * TM>(offsets, E, M, int(threadgroup_position_in_grid.y), lane, row, group, rows)) {
        return;
    }
    // how many blocks of 8 pairs the tile has: the others are not computed
    const int blocks = (rows + 7) / 8;
    // the thread's place in an 8 by 8 matrix: row `fm`, columns `fn` and `fn + 1`
    const int fm = ((lane / 4) & 4) + ((lane / 2) % 4);
    const int fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    bool mine[TM];
    size_t pair[TM];
    const device T* xs[TM];
    for (int h = 0; h < TM; h++) {
        mine[h] = 8 * h + fm < rows;
        pair[h] = mine[h] ? size_t(row + 8 * h + fm) : size_t(row);
        const size_t source = INDEXED ? size_t(order[pair[h]] / PER) : pair[h];
        xs[h] = x + source * K + fn;
    }
    const int col = threadgroup_position_in_grid.x * BN;
    const int row_bytes = K * BITS / 8;
    const int row_groups = K / GS;
    // the weight at input `kk + fm` of a row: `kk` is a multiple of 8, whose bits fill bytes
    const int shift = (fm * BITS) & 7;
    const bool wide = shift + BITS > 8;
    const bool odd = (fm & 1) != 0;
    const size_t first = size_t(group) * N + col + fn;
    const size_t place = first * row_bytes + ((fm * BITS) >> 3);
    const device uint8_t* ws[2] = {(const device uint8_t*)w0 + place, (const device uint8_t*)w1 + place};
    const device T* scales[2] = {s0 + first * row_groups, s1 + first * row_groups};
    const device T* biases[2] = {b0 + first * row_groups, b1 + first * row_groups};
    simdgroup_matrix<float, 8, 8> a[TM];
    simdgroup_matrix<float, 8, 8> b;
    simdgroup_matrix<float, 8, 8> c[TM * 2 * FRAGS];
    for (int i = 0; i < TM * 2 * FRAGS; i++) {
        c[i].thread_elements()[0] = 0;
        c[i].thread_elements()[1] = 0;
    }
    float scale[2 * FRAGS * 2];
    float bias[2 * FRAGS * 2];
    for (int g = 0; g < row_groups; g++) {
        for (int set = 0; set < SETS; set++) {
            for (int i = 0; i < FRAGS * 2; i++) {
                const size_t at = size_t(8 * (i / 2) + (i % 2)) * row_groups + g;
                scale[set * FRAGS * 2 + i] = float(scales[set][at]);
                bias[set * FRAGS * 2 + i] = float(biases[set][at]);
            }
        }
        for (int kk = g * GS; kk < (g + 1) * GS; kk += 8) {
            simdgroup_barrier(mem_flags::mem_none);
            for (int h = 0; h < blocks; h++) {
                a[h].thread_elements()[0] = mine[h] ? float(xs[h][kk]) : 0.0f;
                a[h].thread_elements()[1] = mine[h] ? float(xs[h][kk + 1]) : 0.0f;
            }
            const int byte = kk * BITS / 8;
            for (int set = 0; set < SETS; set++) {
                for (int f = 0; f < FRAGS; f++) {
                    const int i = set * FRAGS * 2 + f * 2;
                    const device uint8_t* p = ws[set] + size_t(8 * f) * row_bytes + byte;
                    simdgroup_barrier(mem_flags::mem_none);
                    b.thread_elements()[0] = qwen4_tiles_weight<T, BITS>(p, shift, wide, odd, scale[i], bias[i]);
                    b.thread_elements()[1] =
                        qwen4_tiles_weight<T, BITS>(p + row_bytes, shift, wide, odd, scale[i + 1], bias[i + 1]);
                    simdgroup_barrier(mem_flags::mem_none);
                    for (int h = 0; h < blocks; h++) {
                        const int at = (h * 2 + set) * FRAGS + f;
                        simdgroup_multiply_accumulate(c[at], a[h], b, c[at]);
                    }
                }
            }
        }
    }
    for (int h = 0; h < blocks; h++) {
        if (mine[h]) {
            device T* out = y + pair[h] * N + col + fn;
            for (int f = 0; f < FRAGS; f++) {
                for (int j = 0; j < 2; j++) {
                    const T value = static_cast<T>(c[h * 2 * FRAGS + f].thread_elements()[j]);
                    out[8 * f + j] = DUAL
                        ? qwen4_tiles_swiglu(value, static_cast<T>(c[(h * 2 + 1) * FRAGS + f].thread_elements()[j]))
                        : value;
                }
            }
        }
    }
"#;

/// One thread an expert: the first of the sorted pairs that is not of an expert before it
/// (`gather_mm_offsets` of MLX).
const OFFSETS: &str = r#"
    const uint g = thread_position_in_grid.x;
    int lo = 0;
    int hi = experts_shape[0];
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (experts[mid] < g) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    offsets[g] = lo;
"#;

struct Kernels {
    product: MetalKernel,
    offsets: MetalKernel,
}

fn kernels() -> Result<&'static Kernels> {
    static KERNELS: OnceLock<std::result::Result<Kernels, Error>> = OnceLock::new();
    let made = KERNELS.get_or_init(|| {
        Ok(Kernels {
            product: MetalKernel::new(&KernelSource {
                header: HELPERS,
                ..KernelSource::new(
                    "qwen4_experts_tiles",
                    &["x", "order", "offsets", "w0", "s0", "b0", "w1", "s1", "b1"],
                    &["y"],
                    PRODUCT,
                )
            })?,
            offsets: MetalKernel::new(&KernelSource::new("qwen4_experts_offsets", &["experts"], &["offsets"], OFFSETS))?,
        })
    });
    made.as_ref().map_err(Clone::clone)
}

/// How many forms of the kernels were asked for so far ([`MetalKernel::compilations`]).
pub fn compilations() -> usize {
    kernels().map_or(0, |kernels| kernels.product.compilations() + kernels.offsets.compilations())
}

/// A stack of packed matrices as the kernels are given it: the first expert of the weight, the
/// scales and the biases, each a view of its stack's buffer, behind which a kernel reads the
/// other experts. Given whole, a stack of the size of a model's would end MLX's command buffer
/// at every call, which counts what a call binds.
#[derive(Clone)]
pub struct Stack {
    weight: Array,
    scales: Array,
    biases: Array,
    experts: i32,
    outputs: i32,
    inputs: i32,
    bits: i32,
    group_size: i32,
}

impl Stack {
    /// The view of the stack `weight`, `scales` and `biases`, `[experts, outputs, ...]` as MLX
    /// packs matrices of `inputs` columns by `scheme`. `None` for what the kernels do not
    /// compute: other packings than 3, 4, 5, 6 and 8 bits in groups by 32, inputs or outputs
    /// that are no multiple of 32, fewer than 8 experts, and arrays of other shapes or types.
    pub fn of(weight: &Array, scales: &Array, biases: &Array, scheme: Quantization) -> Result<Option<Stack>> {
        let Quantization::Affine { group_size, bits } = scheme else { return Ok(None) };
        let [experts, outputs, words] = weight.shape()[..] else { return Ok(None) };
        if !matches!(bits, 3 | 4 | 5 | 6 | 8) || group_size <= 0 || group_size % 32 != 0 {
            return Ok(None);
        }
        let inputs = words * 32 / bits;
        let groups = [experts, outputs, inputs / group_size];
        let fitting = weight.dtype() == Some(Dtype::Uint32)
            && inputs * bits == words * 32
            && inputs > 0
            && inputs % group_size == 0
            && outputs > 0
            && outputs % COLUMNS == 0
            && experts >= 8
            && scales.shape() == groups
            && biases.shape() == groups
            && scales.dtype() == biases.dtype()
            && matches!(scales.dtype(), Some(Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32));
        if !fitting {
            return Ok(None);
        }
        let first = |array: &Array| array.slice_axis(0, 0, 1, 1);
        Ok(Some(Stack {
            weight: first(weight)?,
            scales: first(scales)?,
            biases: first(biases)?,
            experts,
            outputs,
            inputs,
            bits,
            group_size,
        }))
    }

    fn dtype(&self) -> Option<Dtype> {
        self.scales.dtype()
    }

    /// How many experts the stack has.
    pub fn experts(&self) -> i32 {
        self.experts
    }
}

/// Whether the kernels compute the experts `gate`, `up` and `down` of a layer for inputs of
/// `dtype`: the gate and up matrices packed alike, the down matrix from their outputs back to
/// their inputs, everything of one element type.
pub fn fit(gate: &Stack, up: &Stack, down: &Stack, dtype: Dtype) -> bool {
    (gate.bits, gate.group_size) == (up.bits, up.group_size)
        && (gate.experts, gate.outputs, gate.inputs) == (up.experts, up.outputs, up.inputs)
        && (down.experts, down.outputs, down.inputs) == (gate.experts, gate.inputs, gate.outputs)
        && [gate, up, down].iter().all(|stack| stack.dtype() == Some(dtype))
}

/// Whether MLX computes `pairs` sorted (row, expert) pairs of a stack of `experts` matrices by
/// the kernel these follow: from 16 pairs and 4 pairs an expert on, and on a GPU without the
/// matrix hardware MLX has another kernel for (an Apple GPU before generation 17, or 18 of the
/// phone architecture). Elsewhere MLX computes other sums, and the kernels here are not taken.
pub fn follows(pairs: usize, experts: i32) -> bool {
    pairs >= 16 && experts > 0 && pairs / experts as usize >= 4 && plain_hardware()
}

/// Whether the GPU is one MLX has no kernels by matrix hardware for, whatever system it runs.
fn plain_hardware() -> bool {
    static PLAIN: OnceLock<bool> = OnceLock::new();
    *PLAIN.get_or_init(|| {
        let Ok(info) = mlx_rt::metal::device_info() else { return false };
        // `applegpu_g15d`: the generation, then a letter for the architecture
        let name = info.architecture;
        let Some(tail) = name.rsplit('_').next().and_then(|tail| tail.strip_prefix('g')) else { return false };
        let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
        let Ok(generation) = digits.parse::<i32>() else { return false };
        let least = if name.ends_with('p') { 18 } else { 17 };
        generation < least
    })
}

/// `values` as the kernels read them: uint32, one for each pair.
fn pairs_of(values: &Array) -> Result<Array> {
    let flat = values.reshape(&[-1])?;
    match flat.dtype() {
        Some(Dtype::Uint32) => Ok(flat),
        _ => flat.astype(Dtype::Uint32),
    }
}

/// Where each expert's pairs begin among the sorted pairs: `experts` is the expert of every
/// pair, ascending, each below `count`, and the result int32 `[count]`.
pub fn offsets(experts: &Array, count: i32) -> Result<Array> {
    let experts = pairs_of(experts)?;
    if experts.len() < 8 || count < 8 {
        return Err(Error::new(format!("experts tiles: {} pairs of {count} experts", experts.len())));
    }
    let launch = Launch {
        grid: [count, 1, 1],
        threadgroup: [count.min(256), 1, 1],
        outputs: &[(&[count], Dtype::Int32)],
        template: &[],
        init_value: None,
    };
    let mut out = kernels()?.offsets.call(&[&experts], &launch)?;
    out.pop().ok_or_else(|| Error::new("experts tiles: no offsets"))
}

/// One call of the product kernel: `x` by `first`, and by `second` too with the activation.
fn product(
    x: &Array,
    order: &Array,
    offsets: &Array,
    first: &Stack,
    second: Option<&Stack>,
    indexed: Option<i32>,
) -> Result<Array> {
    let dtype = x.dtype().ok_or_else(|| Error::new("experts tiles: no element type"))?;
    let pairs = order.len();
    let rows = x.shape().first().copied().unwrap_or(0);
    let fitting = pairs >= 8
        && pairs <= i32::MAX as usize / 2
        && x.shape() == [rows, first.inputs]
        && match indexed {
            Some(per) => per > 0 && pairs == rows as usize * per as usize,
            None => pairs == rows as usize,
        }
        && order.dtype() == Some(Dtype::Uint32)
        && offsets.shape() == [first.experts]
        && offsets.dtype() == Some(Dtype::Int32)
        && first.dtype() == Some(dtype)
        && second.is_none_or(|second| {
            (second.bits, second.group_size) == (first.bits, first.group_size)
                && (second.experts, second.outputs, second.inputs) == (first.experts, first.outputs, first.inputs)
                && second.dtype() == Some(dtype)
        });
    if !fitting {
        return Err(Error::new(format!(
            "experts tiles: inputs {:?} of {dtype:?}, {pairs} pairs, offsets {:?}, matrices of {} by {}",
            x.shape(),
            offsets.shape(),
            first.outputs,
            first.inputs
        )));
    }
    let pairs = pairs as i32;
    let rows = 8 * blocks();
    let tiles = pairs.min((pairs + rows - 1) / rows + first.experts - 1);
    let launch = Launch {
        grid: [32 * (first.outputs / columns()), tiles, 1],
        threadgroup: [32, 1, 1],
        outputs: &[(&[pairs, first.outputs], dtype)],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("GS", TemplateArg::Int(first.group_size)),
            ("BITS", TemplateArg::Int(first.bits)),
            ("K", TemplateArg::Int(first.inputs)),
            ("N", TemplateArg::Int(first.outputs)),
            ("E", TemplateArg::Int(first.experts)),
            ("BN", TemplateArg::Int(columns())),
            ("TM", TemplateArg::Int(blocks())),
            ("PER", TemplateArg::Int(indexed.unwrap_or(1))),
            ("INDEXED", TemplateArg::Bool(indexed.is_some())),
            ("DUAL", TemplateArg::Bool(second.is_some())),
        ],
        init_value: None,
    };
    let second = second.unwrap_or(first);
    let inputs = [
        x,
        order,
        offsets,
        &first.weight,
        &first.scales,
        &first.biases,
        &second.weight,
        &second.scales,
        &second.biases,
    ];
    let mut out = kernels()?.product.call(&inputs, &launch)?;
    out.pop().ok_or_else(|| Error::new("experts tiles: no output"))
}

/// `silu(x[t] @ gate[e]^T) * (x[t] @ up[e]^T)` for the sorted pairs of tokens `t` and experts
/// `e`: `x` is `[tokens, inputs]`; `order`, uint32 `[tokens * per]`, is the place of each
/// sorted pair among the pairs of the tokens, `per` a token
/// ([`mlx_rt::moe::Sorted::order`]); `offsets` is where each expert's pairs begin
/// ([`offsets`]). The result is `[tokens * per, outputs]` in `x`'s element type, in the order
/// of the sorted pairs. For stacks alike and of `x`'s element type.
pub fn gate_up(x: &Array, order: &Array, offsets: &Array, per: i32, gate: &Stack, up: &Stack) -> Result<Array> {
    product(x, &pairs_of(order)?, offsets, gate, Some(up), Some(per))
}

/// `x[p] @ down[e]^T` for the sorted pairs: `x` is `[pairs, inputs]` in the order of the
/// sorted pairs, as [`gate_up`] gives it, `experts` the expert of every sorted pair and
/// `offsets` where each expert's pairs begin. The result is `[pairs, outputs]` in `x`'s
/// element type.
pub fn down(x: &Array, experts: &Array, offsets: &Array, down: &Stack) -> Result<Array> {
    // the kernel takes the number of pairs from an array of one value a pair, and reads none
    product(x, &pairs_of(experts)?, offsets, down, None, None)
}
