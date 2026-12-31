//! Metal kernels for the picked experts of a piece of a prompt: the (token, expert) pairs in the
//! order of their experts, each expert's pairs multiplied by its packed matrix in tiles of up to
//! 32 pairs, of which only the blocks of 8 that have pairs are computed.
//!
//! MLX's kernel for pairs sorted by their experts (`affine_gather_qmm_rhs` in `quantized.h` of
//! MLX, MIT license, Copyright Apple Inc.) computes a tile of 16 pairs by 32 outputs with two
//! groups of 32 threads: for every 32 inputs it unpacks 32 by 32 weights into the threadgroup's
//! memory, copies 16 by 32 inputs there, and multiplies them as 8 by 8 matrices
//! (`simdgroup_multiply_accumulate`), whatever number of the 16 pairs the expert has. A piece
//! of 128 tokens of a model with 256 experts has four pairs an expert, so half of the products
//! are of rows of zeros; a piece of 2,048 has 64, and every expert's weights are unpacked four
//! times.
//!
//! The kernels here are that kernel with tiles of 8, 16, 24 or 32 pairs, as many as the expert
//! has left: the weights are unpacked once for the tile and multiplied by as many blocks of 8
//! pairs as it has. The gate and up products of a tile are computed together, over the same
//! copy of the inputs, with their activation, and the inputs are read by the pairs' places in
//! place of being gathered first.
//!
//! The values are those of MLX's kernel bit for bit: an input is copied in its element type and
//! widened, a weight is unpacked by MLX's expression (`dequantize`) and rounded to the element
//! type before it is widened, and an output is the sum over the inputs in blocks of 8 that
//! `simdgroup_multiply_accumulate` adds in float32, rounded to the element type at the end. The
//! tiles are found as MLX finds them (`schedule_row_tile` of MLX's `utils.h`, which every kernel
//! includes).
//!
//! MLX takes that kernel from 4 pairs an expert on and computes fewer pairs one by one, each by
//! a kernel that adds its products in another order ([`follows`]). The kernels here compute any
//! number of pairs, with the sums of a longer piece: for fewer than 4 pairs an expert they
//! differ from MLX's values in the last bits
//! ([`Config::experts_tiles_from`](super::config::Config::experts_tiles_from)).
use std::sync::OnceLock;

use mlx_rt::fast::{KernelSource, Launch, MetalKernel, TemplateArg};
use mlx_rt::trellis::Trellis;
use mlx_rt::{Array, Dtype, Error, Quantization, Result};

/// The most blocks of 8 pairs a tile has: with 8, a thread holds more sums than it has
/// registers for, and the kernel is slower than with 4.
const BLOCKS: i32 = 4;

/// The outputs of a tile.
const COLUMNS: i32 = 32;

/// `silu(g) * u`, each operation rounded to the element type as the plain operations round
/// them.
const HELPERS: &str = r#"
template <typename T>
inline T qwen4_tiles_swiglu(T g, T u) {
    #pragma METAL fp contract(off)
    auto e = 1 / (1 + metal::precise::exp(metal::abs(g)));
    const T gate = (g < 0) ? e : 1 - e;
    const T silu = g * gate;
    return silu * u;
}
"#;

/// MLX's `dequantize` for one pack of weights (`quantized.h` of MLX, MIT license, Copyright
/// Apple Inc.): the values of a pack at `w`, each rounded to the element type.
const UNPACK: &str = r#"
template <typename T, int BITS>
inline void qwen4_tiles_unpack(const device uint8_t* w, T scale, T bias, threadgroup T* w_local) {
    const float s = float(scale);
    const float b = float(bias);
    if (BITS == 3) {
        w_local[0] = static_cast<T>(((w[0] & 0x7) * s + b));
        w_local[1] = static_cast<T>((((w[0] & 0x38) >> 3) * s + b));
        w_local[2] = static_cast<T>(((((w[0] & 0xc0) >> 6) + ((w[1] & 0x1) << 2)) * s + b));
        w_local[3] = static_cast<T>((((w[1] & 0xe) >> 1) * s + b));
        w_local[4] = static_cast<T>((((w[1] & 0x70) >> 4) * s + b));
        w_local[5] = static_cast<T>(((((w[1] & 0x80) >> 7) + ((w[2] & 0x3) << 1)) * s + b));
        w_local[6] = static_cast<T>((((w[2] & 0x1c) >> 2) * s + b));
        w_local[7] = static_cast<T>((((w[2] & 0xe0) >> 5) * s + b));
    } else if (BITS == 4) {
        float sc[2] = {s, s / 16.0f};
        w_local[0] = static_cast<T>((sc[0] * (w[0] & 0x0f) + b));
        w_local[1] = static_cast<T>((sc[1] * (w[0] & 0xf0) + b));
    } else if (BITS == 5) {
        w_local[0] = static_cast<T>(((w[0] & 0x1f) * s + b));
        w_local[1] = static_cast<T>(((((w[0] & 0xe0) >> 5) + ((w[1] & 0x3) << 3)) * s + b));
        w_local[2] = static_cast<T>((((w[1] & 0x7c) >> 2) * s + b));
        w_local[3] = static_cast<T>(((((w[1] & 0x80) >> 7) + ((w[2] & 0xf) << 1)) * s + b));
        w_local[4] = static_cast<T>(((((w[2] & 0xf0) >> 4) + ((w[3] & 0x1) << 4)) * s + b));
        w_local[5] = static_cast<T>((((w[3] & 0x3e) >> 1) * s + b));
        w_local[6] = static_cast<T>(((((w[3] & 0xc0) >> 6) + ((w[4] & 0x7) << 2)) * s + b));
        w_local[7] = static_cast<T>((((w[4] & 0xf8) >> 3) * s + b));
    } else if (BITS == 6) {
        w_local[0] = static_cast<T>(((w[0] & 0x3f) * s + b));
        w_local[1] = static_cast<T>(((((w[0] >> 6) & 0x03) + ((w[1] & 0x0f) << 2)) * s + b));
        w_local[2] = static_cast<T>(((((w[1] >> 4) & 0x0f) + ((w[2] & 0x03) << 4)) * s + b));
        w_local[3] = static_cast<T>((((w[2] >> 2) & 0x3f) * s + b));
    } else {
        w_local[0] = static_cast<T>((s * w[0] + b));
    }
}
"#;

/// 16 weights of a row stored as trellis codes ([`mlx_rt::trellis`]), from step `step` of the
/// tile whose code begins at `code`: a step's state is 12 bits of the code, from the bit of the
/// step times twice the bits a weight on, around the ring, and its two weights are the float32
/// products of the tile's scale and the table's values, rounded to the element type.
const TRELLIS: &str = r#"
template <typename T, int BITS, typename L>
inline void qwen4_tiles_trellis(const device uint32_t* code, const device L* lut, float scale, int step, threadgroup T* w_local) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; i++) {
        const uint offset = uint(step + i) * (2 * BITS);
        const uint word = offset / 32;
        const uint shift = offset % 32;
        uint window = code[word] >> shift;
        if (shift > 20) {
            window |= code[(word + 1) % (8 * BITS)] << (32 - shift);
        }
        const uint state = window & 4095;
        w_local[2 * i] = static_cast<T>(scale * float(lut[2 * state]));
        w_local[2 * i + 1] = static_cast<T>(scale * float(lut[2 * state + 1]));
    }
}
"#;

/// A threadgroup is two groups of 32 threads, as in MLX's kernel: up to `8 * TM` pairs of one
/// expert by 32 outputs of one matrix, or of two matrices over the same inputs (`DUAL`), whose
/// outputs then go through the activation. For every 32 inputs each thread unpacks 16 weights
/// of each matrix into the threadgroup's memory. What follows this, one path for each number
/// of blocks of 8 pairs a tile may have, copies the tile's inputs there and multiplies.
const HEAD: &str = r#"
    constexpr int BM = 8 * TM;
    constexpr int BK = 32;
    constexpr int LD = BK + 16 / sizeof(T);
    constexpr int PF = (BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 8 / BITS);
    constexpr int BPP = (BITS == 3 || BITS == 6) ? 3 : (BITS == 5 ? 5 : 1);
    threadgroup T Xs[BM * LD];
    threadgroup T Ws0[32 * LD];
    threadgroup T Ws1[DUAL ? 32 * LD : 1];
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int M = order_shape[0];
    int row;
    int group;
    short rows;
    if (!schedule_row_tile<BM>(offsets, E, M, int(threadgroup_position_in_grid.y), lane, row, group, rows)) {
        return;
    }
    const int col = threadgroup_position_in_grid.x * 32;
    const int thread_idx = sg * 32 + lane;
    // the weights this thread unpacks: 16 of one output
    const int wi = thread_idx / 2;
    const int wj = (thread_idx % 2) * 16;
    const size_t wrow = size_t(group) * N + col + wi;
    const int row_bytes = K * BITS / 8;
    const int row_groups = K / GS;
    const device uint8_t* wsrc0 = (const device uint8_t*)w0 + wrow * row_bytes + wj * BITS / 8;
    const device uint8_t* wsrc1 = (const device uint8_t*)w1 + wrow * row_bytes + wj * BITS / 8;
    // of codes (`CODED`) these are not read: the scales are float16 and `b0` is the table
    const device T* sc0 = (const device T*)(s0 + wrow * row_groups);
    const device T* bi0 = (const device T*)(b0 + wrow * row_groups);
    const device T* sc1 = (const device T*)(s1 + wrow * row_groups);
    const device T* bi1 = (const device T*)(b1 + wrow * row_groups);
    threadgroup T* wdst0 = Ws0 + wi * LD + wj;
    threadgroup T* wdst1 = Ws1 + (DUAL ? wi * LD + wj : 0);
    // the thread's place in an 8 by 8 matrix: row `fm`, columns `fn` and `fn + 1`
    const int fm = ((lane / 4) & 4) + ((lane / 2) % 4);
    const int fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int tn = 8 * sg;
    const threadgroup T* as = Xs + fm * LD + fn;
    const threadgroup T* bs0 = Ws0 + (tn + fn) * LD + fm;
    const threadgroup T* bs1 = Ws1 + (DUAL ? (tn + fn) * LD + fm : 0);
"#;

/// The products of a tile of `blocks` blocks of 8 pairs, written out block by block: for every
/// 32 inputs the threads copy the tile's inputs to the threadgroup's memory, each thread those
/// of one pair, and each group of threads multiplies every block by 16 of the outputs, as 8 by
/// 8 matrices of which a thread holds two neighbouring values of a row.
fn path(blocks: usize) -> String {
    // the threads copy the inputs of a whole number of pairs' halves: of 4 blocks for 3
    let copied = if blocks == 3 { 4 } else { blocks };
    let mut text = format!(
        r#"
        // the inputs this thread copies: {each} of one pair
        const int xi = thread_idx * {each} / 32;
        const int xj = (thread_idx * {each}) % 32;
        const bool xmine = xi < rows;
        const size_t xpair = xmine ? size_t(row + xi) : size_t(row);
        const size_t source = INDEXED ? size_t(order[xpair] / PER) : xpair;
        const device T* xsrc = x + source * K + xj;
        threadgroup T* xdst = Xs + xi * LD + xj;
        simdgroup_matrix<float, 8, 8> p0;
        simdgroup_matrix<float, 8, 8> p1;
"#,
        each = 4 * copied
    );
    for h in 0..blocks {
        text += &format!("        simdgroup_matrix<float, 8, 8> a{h};\n");
        for name in ["c", "d"] {
            for j in 0..2 {
                text += &format!(
                    "        simdgroup_matrix<float, 8, 8> {name}{h}{j};\n        {name}{h}{j}.thread_elements()[0] = \
                     0;\n        {name}{h}{j}.thread_elements()[1] = 0;\n"
                );
            }
        }
    }
    text += &format!(
        r#"        for (int k = 0; k < K; k += BK) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (int i = 0; i < {each}; i++) {{
                xdst[i] = xmine ? xsrc[k + i] : T(0);
            }}
            if (CODED) {{
                // the tile of 256 inputs these 16 weights are in, and their first step in it
                const size_t tile = wrow * (K / 256) + (k + wj) / 256;
                const int step = ((k + wj) % 256) / 2;
                qwen4_tiles_trellis<T, BITS>((const device uint32_t*)w0 + tile * (8 * BITS), b0, float(s0[tile]), step, wdst0);
                if (DUAL) {{
                    qwen4_tiles_trellis<T, BITS>((const device uint32_t*)w1 + tile * (8 * BITS), b0, float(s1[tile]), step, wdst1);
                }}
            }} else {{
                const T scale = sc0[k / GS];
                const T bias = bi0[k / GS];
                const device uint8_t* w = wsrc0 + k * BITS / 8;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 16 / PF; i++) {{
                    qwen4_tiles_unpack<T, BITS>(w + i * BPP, scale, bias, wdst0 + i * PF);
                }}
            }}
            if (DUAL && !CODED) {{
                const T scale = sc1[k / GS];
                const T bias = bi1[k / GS];
                const device uint8_t* w = wsrc1 + k * BITS / 8;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 16 / PF; i++) {{
                    qwen4_tiles_unpack<T, BITS>(w + i * BPP, scale, bias, wdst1 + i * PF);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < BK; kk += 8) {{
                simdgroup_barrier(mem_flags::mem_none);
"#,
        each = 4 * copied
    );
    for h in 0..blocks {
        text += &format!(
            "                a{h}.thread_elements()[0] = static_cast<float>(as[{at} * LD + kk]);\n                \
             a{h}.thread_elements()[1] = static_cast<float>(as[{at} * LD + kk + 1]);\n",
            at = 8 * h
        );
    }
    for (source, sums, dual) in [("bs0", "c", false), ("bs1", "d", true)] {
        if dual {
            text += "                if (DUAL) {\n";
        }
        text += &format!(
            r#"                simdgroup_barrier(mem_flags::mem_none);
                p0.thread_elements()[0] = static_cast<float>({source}[kk]);
                p0.thread_elements()[1] = static_cast<float>({source}[LD + kk]);
                p1.thread_elements()[0] = static_cast<float>({source}[16 * LD + kk]);
                p1.thread_elements()[1] = static_cast<float>({source}[17 * LD + kk]);
                simdgroup_barrier(mem_flags::mem_none);
"#
        );
        for h in 0..blocks {
            // back and forth over the outputs, as MLX's kernel goes
            let (first, second) = if h % 2 == 0 { (0, 1) } else { (1, 0) };
            for j in [first, second] {
                text += &format!(
                    "                simdgroup_multiply_accumulate({sums}{h}{j}, a{h}, p{j}, {sums}{h}{j});\n"
                );
            }
        }
        if dual {
            text += "                }\n";
        }
    }
    text += "            }\n        }\n";
    for h in 0..blocks {
        text += &format!(
            "        if ({at} + fm < rows) {{\n            device T* out = y + size_t(row + {at} + fm) * N + col + tn + \
             fn;\n",
            at = 8 * h
        );
        for j in 0..2 {
            for e in 0..2 {
                text += &format!(
                    "            out[{place}] = DUAL ? qwen4_tiles_swiglu(static_cast<T>(c{h}{j}.thread_elements()[{e}]), \
                     static_cast<T>(d{h}{j}.thread_elements()[{e}])) : \
                     static_cast<T>(c{h}{j}.thread_elements()[{e}]);\n",
                    place = 16 * j + e
                );
            }
        }
        text += "        }\n";
    }
    text
}

/// [`HEAD`] and a path for tiles of 1, 2, 3 and 4 blocks of 8 pairs.
fn source() -> String {
    let mut text = String::from(HEAD);
    for blocks in 1..=BLOCKS as usize {
        text += &match blocks {
            1 => String::from("    if (rows <= 8) {"),
            _ if blocks == BLOCKS as usize => String::from(" else {"),
            _ => format!(" else if (rows <= {}) {{", 8 * blocks),
        };
        text += &path(blocks);
        text += "    }";
    }
    text.push('\n');
    text
}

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
                header: &[HELPERS, UNPACK, TRELLIS].concat(),
                ..KernelSource::new(
                    "qwen4_experts_tiles",
                    &["x", "order", "offsets", "w0", "s0", "b0", "w1", "s1", "b1"],
                    &["y"],
                    &source(),
                )
            })?,
            offsets: MetalKernel::new(&KernelSource::new(
                "qwen4_experts_offsets",
                &["experts"],
                &["offsets"],
                OFFSETS,
            ))?,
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
    /// Whether the stack is trellis codes: `weight` their words, `scales` the scales of the
    /// tiles of 256 inputs and `biases` the table
    coded: bool,
}

impl Stack {
    /// The view of a stack stored as trellis codes, whose weights the kernels decode a tile at a
    /// time in the rotated basis the codes are in. `None` for one matrix, fewer than 8 experts,
    /// and outputs that are no multiple of 32.
    pub fn coded(codes: &Trellis) -> Result<Option<Stack>> {
        let [experts, outputs, inputs] = codes.shape()[..] else { return Ok(None) };
        if experts < 8 || outputs % COLUMNS != 0 {
            return Ok(None);
        }
        Ok(Some(Stack {
            weight: codes.words().slice_axis(0, 0, 1, 1)?,
            scales: codes.scales().slice_axis(0, 0, 1, 1)?,
            biases: codes.lut().clone(),
            experts,
            outputs,
            inputs,
            bits: codes.bits(),
            group_size: 256,
            coded: true,
        }))
    }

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
            coded: false,
        }))
    }

    /// Whether the kernels compute the stack for inputs of `dtype`: packed weights have scales
    /// of that type, and codes are decoded to any.
    fn takes(&self, dtype: Dtype) -> bool {
        self.coded || self.scales.dtype() == Some(dtype)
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
    (gate.bits, gate.group_size, gate.coded) == (up.bits, up.group_size, up.coded)
        && (gate.experts, gate.outputs, gate.inputs) == (up.experts, up.outputs, up.inputs)
        && (down.experts, down.outputs, down.inputs) == (gate.experts, gate.inputs, gate.outputs)
        && [gate, up, down].iter().all(|stack| stack.takes(dtype))
}

/// Whether MLX computes `pairs` sorted (row, expert) pairs of a stack of `experts` matrices by
/// the kernel these follow: from 16 pairs and 4 pairs an expert on, and on a GPU without the
/// matrix hardware MLX has another kernel for (an Apple GPU before generation 17, or 18 of the
/// phone architecture). For fewer pairs MLX computes each pair by itself and adds its products in
/// another order: the kernels here then give other values in the last bits
/// ([`Config::experts_tiles_from`](super::config::Config::experts_tiles_from)).
pub fn follows(pairs: usize, experts: i32) -> bool {
    pairs >= 16 && experts > 0 && pairs / experts as usize >= 4 && plain_hardware()
}

/// Whether the kernels are taken on this GPU at all: on one MLX has kernels by matrix hardware
/// for, the experts are left to those.
pub fn runs() -> bool {
    plain_hardware()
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
        && first.takes(dtype)
        && second.is_none_or(|second| {
            (second.bits, second.group_size, second.coded) == (first.bits, first.group_size, first.coded)
                && (second.experts, second.outputs, second.inputs) == (first.experts, first.outputs, first.inputs)
                && second.takes(dtype)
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
    let rows = 8 * BLOCKS;
    let tiles = pairs.min((pairs + rows - 1) / rows + first.experts - 1);
    let launch = Launch {
        grid: [32 * (first.outputs / COLUMNS), 2 * tiles, 1],
        threadgroup: [32, 2, 1],
        outputs: &[(&[pairs, first.outputs], dtype)],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("GS", TemplateArg::Int(first.group_size)),
            ("BITS", TemplateArg::Int(first.bits)),
            ("K", TemplateArg::Int(first.inputs)),
            ("N", TemplateArg::Int(first.outputs)),
            ("E", TemplateArg::Int(first.experts)),
            ("TM", TemplateArg::Int(BLOCKS)),
            ("PER", TemplateArg::Int(indexed.unwrap_or(1))),
            ("INDEXED", TemplateArg::Bool(indexed.is_some())),
            ("DUAL", TemplateArg::Bool(second.is_some())),
            ("CODED", TemplateArg::Bool(first.coded)),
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
