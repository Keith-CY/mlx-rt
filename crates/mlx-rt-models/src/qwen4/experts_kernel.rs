//! One Metal kernel for the products of a step's experts read from their files: a row of inputs
//! times the packed weights of eight experts, each read where its row of the file lies. With
//! MLX's operation that is one product an expert and a matrix, so a step of one token asks the
//! device for 24 products a layer; with the kernel it asks for two calls, one for the gate and
//! up matrices of the eight experts and one for their down matrices.
//!
//! It computes what MLX's product of one row with an affine-packed matrix computes
//! (`affine_qmv_fast`: `qmv_fast_impl`, `load_vector` and `qdot` in `quantized.h` of MLX, MIT
//! license, Copyright Apple Inc.), bit for bit: the same threads read the same values and add
//! them in the same order. That kernel is the one MLX takes for one row when the inputs are a
//! multiple of its block (512 values at 3, 4 and 5 bits, 256 at 6 and 8) and the outputs a
//! multiple of 8, which is what [`fits`] asks for.
use std::sync::OnceLock;

use mlx_rt::fast::{KernelSource, Launch, MetalKernel, TemplateArg};
use mlx_rt::{Array, Dtype, Error, Quantization, Result};

use crate::packed_rows::rows_helpers;
pub(crate) use crate::packed_rows::{DOT, LOAD_X};

/// How many experts a call takes: the kernel names the row of each.
pub const EXPERTS: usize = 8;

/// A threadgroup is two groups of 32 threads, each group computing 4 outputs of one product of
/// one expert; every thread reads `VALUES` inputs of each block of `32 * VALUES`.
const HEAD: &str = r#"
    constexpr int VALUES = ((BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS)) * 2;
    constexpr int BLOCK = VALUES * 32;
    const uint lane = thread_index_in_simdgroup;
    const int pair = threadgroup_position_in_grid.x;
    const int expert = pair % 8;
    const int product = pair / 8;
    const int first = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
    const device uint8_t* row = expert == 0 ? r0 : expert == 1 ? r1 : expert == 2 ? r2 : expert == 3 ? r3
        : expert == 4 ? r4 : expert == 5 ? r5 : expert == 6 ? r6 : r7;
    const int row_bytes = K * BITS / 8;
    const int row_groups = K / GS;
    const device uint8_t* ws = row + (product == 0 ? W0 : W1) + size_t(first) * row_bytes + lane * (VALUES * BITS / 8);
    const device T* scales = (const device T*)(row + (product == 0 ? S0 : S1)) + first * row_groups + lane / (GS / VALUES);
    const device T* biases = (const device T*)(row + (product == 0 ? B0 : B1)) + first * row_groups + lane / (GS / VALUES);
    const device T* xs = x + (EACH ? expert * K : 0) + lane * VALUES;
    float x_thread[VALUES];
    float result[4] = {0};
    for (int k = 0; k < K; k += BLOCK) {
        float sum = 0;
"#;

pub(crate) const ROW: &str = r#"
        for (int r = 0; r < 4; r++) {
            const device uint8_t* w = ws + r * row_bytes;
            const float scale = scales[r * row_groups];
            const float bias = biases[r * row_groups];
            float accum = 0;
"#;

const TAIL: &str = r#"
            result[r] += scale * accum + sum * bias;
        }
        ws += BLOCK * BITS / 8;
        scales += BLOCK / GS;
        biases += BLOCK / GS;
        xs += BLOCK;
    }
    for (int r = 0; r < 4; r++) {
        result[r] = simd_sum(result[r]);
        if (lane == 0) {
            y[size_t(pair) * N + first + r] = static_cast<T>(result[r]);
        }
    }
"#;

/// Fused Apple Silicon Metal kernel for NVFP4 mapped on-demand MoE experts:
/// 8 experts × (1 or 2 projections) in a single dispatch, reading packed E2M1 nibbles (group_size=16),
/// E4M3 uint8 group scales, and per-(product, expert) FP32 multiplicative `weight_scale_2` inside
/// the FP32 accumulator before casting to `T`.
///
/// Each SIMD lane processes exactly 16 inputs = 1 NVFP4 group = 2 uint32 words + 1 uint8 scale,
/// so one 32-lane SIMD group sweeps `BLOCK = 512` inputs per K step (`K = 2048` -> 4 steps,
/// `K = 512` -> 1 step, exact match for Qwen4-35B-A3B).
const NVFP4_HEADER: &str = r#"
constant float NVFP4_E2M1_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
inline float nvfp4_e4m3_scale(uint8_t sb) {
    uint32_t s_sign = (uint32_t(sb) & 0x80u) << 24;
    uint32_t s_exp = (uint32_t(sb) >> 3) & 0x0Fu;
    uint32_t s_man = uint32_t(sb) & 0x07u;
    if (s_exp == 0u) {
        float mag = float(s_man) * (1.0f / 512.0f);
        return s_sign ? -mag : mag;
    }
    return as_type<float>(s_sign | ((s_exp + 120u) << 23) | (s_man << 20));
}
"#;

const NVFP4_BODY: &str = r#"
    constexpr int VALUES = 16;
    constexpr int BLOCK = 512;
    const uint lane = thread_index_in_simdgroup;
    const int pair = threadgroup_position_in_grid.x;
    const int expert = pair % 8;
    const int product = pair / 8;
    const int first = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
    const device uint8_t* row = expert == 0 ? r0 : expert == 1 ? r1 : expert == 2 ? r2 : expert == 3 ? r3
        : expert == 4 ? r4 : expert == 5 ? r5 : expert == 6 ? r6 : r7;
    const int row_words = K / 8;
    const int row_groups = K / 16;
    const device uint32_t* ws = (const device uint32_t*)(row + (product == 0 ? W0 : W1))
        + size_t(first) * row_words + lane * 2;
    const device uint8_t* scales = (const device uint8_t*)(row + (product == 0 ? S0 : S1))
        + size_t(first) * row_groups + lane;
    const device T* xs = x + (EACH ? expert * K : 0) + lane * VALUES;
    const float gscale = gs[pair];
    float x_thread[VALUES];
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < K; k += BLOCK) {
        #pragma unroll
        for (int i = 0; i < VALUES; i++) {
            x_thread[i] = static_cast<float>(xs[i]);
        }
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const uint2 wp = *(const device uint2*)(ws + r * row_words);
            const uint32_t w0 = wp.x;
            const uint32_t w1 = wp.y;
            const float scale = nvfp4_e4m3_scale(scales[r * row_groups]);
            float accum = 0.0f;
            accum = fma(NVFP4_E2M1_LUT[w0 & 0xFu], x_thread[0], accum);
            accum = fma(NVFP4_E2M1_LUT[(w0 >> 4) & 0xFu], x_thread[1], accum);
            accum = fma(NVFP4_E2M1_LUT[(w0 >> 8) & 0xFu], x_thread[2], accum);
            accum = fma(NVFP4_E2M1_LUT[(w0 >> 12) & 0xFu], x_thread[3], accum);
            accum = fma(NVFP4_E2M1_LUT[(w0 >> 16) & 0xFu], x_thread[4], accum);
            accum = fma(NVFP4_E2M1_LUT[(w0 >> 20) & 0xFu], x_thread[5], accum);
            accum = fma(NVFP4_E2M1_LUT[(w0 >> 24) & 0xFu], x_thread[6], accum);
            accum = fma(NVFP4_E2M1_LUT[(w0 >> 28) & 0xFu], x_thread[7], accum);
            accum = fma(NVFP4_E2M1_LUT[w1 & 0xFu], x_thread[8], accum);
            accum = fma(NVFP4_E2M1_LUT[(w1 >> 4) & 0xFu], x_thread[9], accum);
            accum = fma(NVFP4_E2M1_LUT[(w1 >> 8) & 0xFu], x_thread[10], accum);
            accum = fma(NVFP4_E2M1_LUT[(w1 >> 12) & 0xFu], x_thread[11], accum);
            accum = fma(NVFP4_E2M1_LUT[(w1 >> 16) & 0xFu], x_thread[12], accum);
            accum = fma(NVFP4_E2M1_LUT[(w1 >> 20) & 0xFu], x_thread[13], accum);
            accum = fma(NVFP4_E2M1_LUT[(w1 >> 24) & 0xFu], x_thread[14], accum);
            accum = fma(NVFP4_E2M1_LUT[(w1 >> 28) & 0xFu], x_thread[15], accum);
            result[r] += scale * accum;
        }
        ws += BLOCK / 8;
        scales += BLOCK / 16;
        xs += BLOCK;
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        result[r] = simd_sum(result[r]) * gscale;
        if (lane == 0) {
            y[size_t(pair) * N + first + r] = static_cast<T>(result[r]);
        }
    }
"#;

fn kernel_nvfp4() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, Error>> = OnceLock::new();
    let made = KERNEL.get_or_init(|| {
        let mut src = KernelSource::new(
            "qwen4_experts_products_nvfp4",
            &["x", "gs", "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"],
            &["y"],
            NVFP4_BODY,
        );
        src.header = NVFP4_HEADER;
        MetalKernel::new(&src)
    });
    made.as_ref().map_err(Clone::clone)
}

/// Whether [`products_nvfp4`] computes a product of `inputs` by `outputs` packed as NVFP4.
pub fn fits_nvfp4(inputs: i32, outputs: i32, scheme: Quantization) -> bool {
    scheme == Quantization::Nvfp4 && inputs > 0 && inputs % 512 == 0 && outputs > 0 && outputs % 8 == 0
}

/// Fused NVFP4 product of 1-token input `x` against 8 mapped expert row buffers (`rows`),
/// for 1 or 2 projections (`places`: `[weight_byte_offset, scales_byte_offset]` per projection),
/// with per-(product, expert) FP32 multiplicative `mul_scales` (`[products * 8]`).
pub fn products_nvfp4(
    x: &Array,
    rows: &[Array],
    places: &[[usize; 2]],
    mul_scales: &[f32],
    inputs: i32,
    outputs: i32,
    each: bool,
) -> Result<Array> {
    let dtype = x.dtype().ok_or_else(|| Error::new("nvfp4 experts products: unknown element type"))?;
    let expected_x = match each {
        true => vec![EXPERTS as i32, inputs],
        false => vec![1, inputs],
    };
    let ok = fits_nvfp4(inputs, outputs, Quantization::Nvfp4)
        && matches!(dtype, Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32)
        && x.shape() == expected_x
        && rows.len() == EXPERTS
        && matches!(places.len(), 1 | 2)
        && mul_scales.len() == places.len() * EXPERTS
        && rows.iter().all(|row| row.ndim() == 1 && row.dtype() == Some(Dtype::Uint8));
    if !ok {
        return Err(Error::new(format!(
            "nvfp4 experts products: inputs {:?} of {dtype:?}, {} rows, {} matrices of {outputs}x{inputs}",
            x.shape(),
            rows.len(),
            places.len()
        )));
    }
    let second = places.get(1).copied().unwrap_or(places[0]);
    let count = (places.len() * EXPERTS) as i32;
    let gs = Array::from_slice(mul_scales, &[count])?;
    let launch = Launch {
        grid: [32 * count, 2 * (outputs / 8), 1],
        threadgroup: [32, 2, 1],
        outputs: &[(&[count, outputs], dtype)],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("K", TemplateArg::Int(inputs)),
            ("N", TemplateArg::Int(outputs)),
            ("EACH", TemplateArg::Bool(each)),
            ("W0", TemplateArg::Int(places[0][0] as i32)),
            ("S0", TemplateArg::Int(places[0][1] as i32)),
            ("W1", TemplateArg::Int(second[0] as i32)),
            ("S1", TemplateArg::Int(second[1] as i32)),
        ],
        init_value: None,
    };
    let mut args: Vec<&Array> = Vec::with_capacity(EXPERTS + 2);
    args.push(x);
    args.push(&gs);
    args.extend(rows.iter());
    let mut out = kernel_nvfp4()?.call(&args, &launch)?;
    Ok(out.remove(0))
}

fn kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, Error>> = OnceLock::new();
    let made = KERNEL.get_or_init(|| {
        MetalKernel::new(&KernelSource::new(
            "qwen4_experts_products",
            &["x", "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"],
            &["y"],
            &[HEAD, LOAD_X, ROW, DOT, TAIL].concat(),
        ))
    });
    made.as_ref().map_err(Clone::clone)
}

/// How many forms of the kernel were asked for so far ([`MetalKernel::compilations`]): one
/// for each packing, sizes and element type it has run with, and none if it has not run.
pub fn compilations() -> usize {
    kernel().map_or(0, MetalKernel::compilations)
}

/// How many inputs a thread reads of each block: what MLX's kernel reads.
fn values(bits: i32) -> i32 {
    match bits {
        3..=5 => 16,
        _ => 8,
    }
}

/// Whether the kernel computes a product of `inputs` by `outputs` packed as `scheme`: the
/// products for which MLX takes the kernel this one follows, with nothing left over at the end
/// of a row of inputs or of the outputs.
pub fn fits(inputs: i32, outputs: i32, scheme: Quantization) -> bool {
    fits_inputs(inputs, scheme) && outputs > 0 && outputs % 8 == 0
}

/// [`fits`] for any number of outputs: a row of `inputs` values packed as `scheme` is one whose
/// product MLX computes block by block as the kernels here do.
pub fn fits_inputs(inputs: i32, scheme: Quantization) -> bool {
    let Quantization::Affine { group_size, bits } = scheme else { return false };
    let values = values(bits);
    matches!(bits, 3 | 4 | 5 | 6 | 8)
        && group_size > 0
        && group_size % values == 0
        && inputs > 0
        && inputs % (values * 32) == 0
        && inputs % group_size == 0
        // MLX takes other kernels for rows this short
        && inputs != 128
        && inputs != 64
}

/// Where the weight, the scales and the biases of one packed matrix start in the bytes of a row.
pub type Places = [usize; 3];

/// `x @ W^T` for the matrices at `places` of each of the [`EXPERTS`] `rows`:
/// `[places.len() * 8, outputs]` in `x`'s element type, the first matrix of the eight experts,
/// then the second.
///
/// `x` is one row of `inputs` values that every product takes, or, with `each`, eight rows of
/// which each expert takes its own. `rows` are the experts' rows of a file of rows as arrays of
/// uint8 (`MappedRows::bytes`); a matrix is `[outputs, inputs]` packed as `scheme`, with scales
/// and biases of `x`'s element type. One or two matrices an expert.
pub fn products(
    x: &Array,
    rows: &[Array],
    places: &[Places],
    inputs: i32,
    outputs: i32,
    scheme: Quantization,
    each: bool,
) -> Result<Array> {
    let dtype = x.dtype().ok_or_else(|| Error::new("experts products: no element type"))?;
    let Quantization::Affine { group_size, bits } = scheme else {
        return Err(Error::new("experts products: not packed with scales and biases"));
    };
    let taken = match each {
        true => EXPERTS,
        false => 1,
    };
    // what a matrix takes of a row: its packed weights, and a scale and a bias a group
    let item = dtype.size();
    let weight = outputs as usize * (inputs as usize * bits as usize / 8);
    let groups = outputs as usize * (inputs / group_size.max(1)) as usize * item;
    let within = |row: &Array| {
        row.dtype() == Some(Dtype::Uint8)
            && places.iter().all(|&[w, s, b]| {
                w + weight <= row.len()
                    && s + groups <= row.len()
                    && b + groups <= row.len()
                    && s % item == 0
                    && b % item == 0
            })
    };
    let fitting = fits(inputs, outputs, scheme)
        && matches!(dtype, Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32)
        && rows.len() == EXPERTS
        && matches!(places.len(), 1 | 2)
        && x.len() == taken * inputs as usize
        && rows.iter().all(within)
        && places.iter().flatten().all(|&place| place <= i32::MAX as usize);
    if !fitting {
        return Err(Error::new(format!(
            "experts products: inputs {:?} of {dtype:?}, {} rows, {} matrices of {outputs} by {inputs}, {scheme:?}",
            x.shape(),
            rows.len(),
            places.len()
        )));
    }
    let pairs = (places.len() * EXPERTS) as i32;
    let [w0, s0, b0] = places[0];
    let [w1, s1, b1] = places[places.len() - 1];
    let int = |value: usize| TemplateArg::Int(value as i32);
    let launch = Launch {
        grid: [32 * pairs, 2 * (outputs / 8), 1],
        threadgroup: [32, 2, 1],
        outputs: &[(&[pairs, outputs], dtype)],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("GS", TemplateArg::Int(group_size)),
            ("BITS", TemplateArg::Int(bits)),
            ("K", TemplateArg::Int(inputs)),
            ("N", TemplateArg::Int(outputs)),
            ("EACH", TemplateArg::Bool(each)),
            ("W0", int(w0)),
            ("S0", int(s0)),
            ("B0", int(b0)),
            ("W1", int(w1)),
            ("S1", int(s1)),
            ("B1", int(b1)),
        ],
        init_value: None,
    };
    let mut inputs_of: Vec<&Array> = vec![x];
    inputs_of.extend(rows);
    let mut out = kernel()?.call(&inputs_of, &launch)?;
    out.pop().ok_or_else(|| Error::new("experts products: no output"))
}

/// The experts' stacks in memory: two kernels for the picked experts of a step of a few tokens,
/// which read each expert where it lies in its stack. With MLX's operations a layer's picked
/// experts are three gathered products, an activation, and a product and a sum over the experts:
/// seven pieces of work, three of which bind a whole stack. The kernels are two: the gate and up
/// products with the activation, and the down products with the weighted sum.
///
/// Each product is the one [`products`] computes, so the values are those of the plain
/// operations bit for bit: the activation and the sum round where those round
/// ([`super::moe_kernel`] for the sum).
pub mod stacked {
    use super::*;

    /// `silu(gate) * up` and an output times its weight, each operation rounded to the element
    /// type as the plain operations round them.
    const HELPERS: &str = r#"
template <typename T>
inline T qwen4_experts_swiglu(T g, T u) {
    #pragma METAL fp contract(off)
    auto e = 1 / (1 + metal::precise::exp(metal::abs(g)));
    const T gate = (g < 0) ? e : 1 - e;
    const T silu = g * gate;
    return silu * u;
}

template <typename T>
inline T qwen4_experts_weighted(T y, T w) {
    #pragma METAL fp contract(off)
    return y * w;
}

// sigmoid(g) * d
template <typename T>
inline T qwen4_experts_gated(T g, T d) {
    #pragma METAL fp contract(off)
    auto e = 1 / (1 + metal::precise::exp(metal::abs(g)));
    const T gate = (g < 0) ? e : 1 - e;
    return gate * d;
}

template <typename T>
inline T qwen4_experts_added(T p, T s) {
    #pragma METAL fp contract(off)
    return p + s;
}
"#;

    /// A threadgroup is two groups of 32 threads, each computing 4 outputs of the gate and of
    /// the up matrix of one (token, expert) pair, and from them 4 inputs of the down matrix.
    const GATE_UP_HEAD: &str = r#"
    constexpr int VALUES = ((BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS)) * 2;
    constexpr int BLOCK = VALUES * 32;
    const uint lane = thread_index_in_simdgroup;
    const int pair = threadgroup_position_in_grid.x;
    const int first = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
    const int row_bytes = K * BITS / 8;
    const int row_groups = K / GS;
    const size_t at = size_t(picks[pair]) * N + first;
    const size_t within = lane / (GS / VALUES);
    const device uint8_t* gate_ws = (const device uint8_t*)gw + at * row_bytes + lane * (VALUES * BITS / 8);
    const device uint8_t* up_ws = (const device uint8_t*)uw + at * row_bytes + lane * (VALUES * BITS / 8);
    const device T* gate_scales = gs + at * row_groups + within;
    const device T* gate_biases = gb + at * row_groups + within;
    const device T* up_scales = us + at * row_groups + within;
    const device T* up_biases = ub + at * row_groups + within;
    const device T* xs = x + size_t(pair / PER) * K + lane * VALUES;
    float x_thread[VALUES];
    float gate[4] = {0};
    float up[4] = {0};
    for (int k = 0; k < K; k += BLOCK) {
        float sum = 0;
"#;

    const GATE_ROW: &str = r#"
        for (int r = 0; r < 4; r++) {
            const device uint8_t* w = gate_ws + r * row_bytes;
            const float scale = gate_scales[r * row_groups];
            const float bias = gate_biases[r * row_groups];
            float accum = 0;
"#;

    const UP_ROW: &str = r#"
            gate[r] += scale * accum + sum * bias;
        }
        for (int r = 0; r < 4; r++) {
            const device uint8_t* w = up_ws + r * row_bytes;
            const float scale = up_scales[r * row_groups];
            const float bias = up_biases[r * row_groups];
            float accum = 0;
"#;

    const GATE_UP_TAIL: &str = r#"
            up[r] += scale * accum + sum * bias;
        }
        gate_ws += BLOCK * BITS / 8;
        up_ws += BLOCK * BITS / 8;
        gate_scales += BLOCK / GS;
        gate_biases += BLOCK / GS;
        up_scales += BLOCK / GS;
        up_biases += BLOCK / GS;
        xs += BLOCK;
    }
    for (int r = 0; r < 4; r++) {
        gate[r] = simd_sum(gate[r]);
        up[r] = simd_sum(up[r]);
        if (lane == 0) {
            y[size_t(pair) * N + first + r] = qwen4_experts_swiglu(static_cast<T>(gate[r]), static_cast<T>(up[r]));
        }
    }
"#;

    /// A threadgroup is `PER` groups of 32 threads, one per expert of a token, each computing 4
    /// outputs of its expert's down matrix; the first group then adds the experts' outputs, each
    /// times its weight, from the first expert on.
    const DOWN_HEAD: &str = r#"
    constexpr int VALUES = ((BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS)) * 2;
    constexpr int BLOCK = VALUES * 32;
    threadgroup float terms[PER * 4];
    const uint lane = thread_index_in_simdgroup;
    const uint slot = simdgroup_index_in_threadgroup;
    const int token = threadgroup_position_in_grid.x;
    const int first = threadgroup_position_in_grid.y * 4;
    const int pair = token * PER + slot;
    const int row_bytes = K * BITS / 8;
    const int row_groups = K / GS;
    const size_t at = size_t(picks[pair]) * N + first;
    const device uint8_t* ws = (const device uint8_t*)dw + at * row_bytes + lane * (VALUES * BITS / 8);
    const device T* scales = ds + at * row_groups + lane / (GS / VALUES);
    const device T* biases = db + at * row_groups + lane / (GS / VALUES);
    const device T* xs = x + size_t(pair) * K + lane * VALUES;
    float x_thread[VALUES];
    float result[4] = {0};
    for (int k = 0; k < K; k += BLOCK) {
        float sum = 0;
"#;

    const DOWN_TAIL: &str = r#"
            result[r] += scale * accum + sum * bias;
        }
        ws += BLOCK * BITS / 8;
        scales += BLOCK / GS;
        biases += BLOCK / GS;
        xs += BLOCK;
    }
    for (int r = 0; r < 4; r++) {
        result[r] = simd_sum(result[r]);
        if (lane == 0) {
            terms[slot * 4 + r] = static_cast<float>(qwen4_experts_weighted(static_cast<T>(result[r]), weights[pair]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane == 0) {
        const T zero = static_cast<T>(0);
        for (int r = 0; r < 4; r++) {
            T total = zero;
            for (int e = 0; e < PER; e++) {
                // a product of -0 counts as +0: each expert's output is first added to a zero
                const T term = static_cast<T>(terms[e * 4 + r]) + zero;
                total = e == 0 ? term : term + total;
            }
            out[size_t(token) * N + first + r] = total;
        }
    }
"#;

    /// A threadgroup is two groups of 32 threads, each computing 4 outputs of the one down
    /// matrix for a token, times the sigmoid of the token's gate, and added to `p` with `ADD`.
    const GATED_HEAD: &str = r#"
    constexpr int VALUES = ((BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS)) * 2;
    constexpr int BLOCK = VALUES * 32;
    const uint lane = thread_index_in_simdgroup;
    const int token = threadgroup_position_in_grid.x;
    const int first = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
    const int row_bytes = K * BITS / 8;
    const int row_groups = K / GS;
    const device uint8_t* ws = (const device uint8_t*)dw + size_t(first) * row_bytes + lane * (VALUES * BITS / 8);
    const device T* scales = ds + first * row_groups + lane / (GS / VALUES);
    const device T* biases = db + first * row_groups + lane / (GS / VALUES);
    const device T* xs = x + size_t(token) * K + lane * VALUES;
    float x_thread[VALUES];
    float result[4] = {0};
    for (int k = 0; k < K; k += BLOCK) {
        float sum = 0;
"#;

    const GATED_TAIL: &str = r#"
            result[r] += scale * accum + sum * bias;
        }
        ws += BLOCK * BITS / 8;
        scales += BLOCK / GS;
        biases += BLOCK / GS;
        xs += BLOCK;
    }
    for (int r = 0; r < 4; r++) {
        result[r] = simd_sum(result[r]);
        if (lane == 0) {
            const size_t at = size_t(token) * N + first + r;
            const T shared = qwen4_experts_gated(g[token], static_cast<T>(result[r]));
            out[at] = ADD ? qwen4_experts_added(p[at], shared) : shared;
        }
    }
"#;

    /// What a layer's experts compute from their input before any expert is picked, in one
    /// kernel: the router's scores in float32, the shared expert's gate, and the shared
    /// expert's gate and up products with their activation. A threadgroup is two groups of 32
    /// threads; the first `NS / 8` threadgroups compute 4 outputs a group of the shared
    /// expert, the next `NR / 8` those of the router (`RBITS` 0 for a router that is not
    /// packed), and the first group of the last one the one output of the shared expert's
    /// gate.
    const FIRST: &str = r#"
    const uint lane = thread_index_in_simdgroup;
    const uint side = simdgroup_index_in_threadgroup;
    const int token = threadgroup_position_in_grid.x;
    const int group = threadgroup_position_in_grid.y;
    const device T* row = x + size_t(token) * K;
    if (group < NS / 8) {
        const size_t first = group * 8 + side * 4;
        float gate[4] = {0};
        float up[4] = {0};
        packed_rows<T, SBITS, SGS>(gw, gs, gb, row, K, first, 3, lane, gate);
        packed_rows<T, SBITS, SGS>(uw, us, ub, row, K, first, 3, lane, up);
        for (int r = 0; r < 4; r++) {
            gate[r] = simd_sum(gate[r]);
            up[r] = simd_sum(up[r]);
            if (lane == 0) {
                inner[size_t(token) * NS + first + r] =
                    qwen4_experts_swiglu(static_cast<T>(gate[r]), static_cast<T>(up[r]));
            }
        }
    } else if (group < NS / 8 + NR / 8) {
        const size_t first = (group - NS / 8) * 8 + side * 4;
        float result[4] = {0};
        if (RBITS == 0) {
            dense_rows<T>((const device T*)rw + first * K, row, K, lane, result);
        } else {
            packed_rows<T, RBITS == 0 ? 8 : RBITS, RGS>((const device uint32_t*)rw, rs, rb, row, K, first, 3, lane, result);
        }
        for (int r = 0; r < 4; r++) {
            if (RBITS != 0) {
                result[r] = simd_sum(result[r]);
            }
            if (lane == 0) {
                scores[size_t(token) * NR + first + r] = static_cast<float>(static_cast<T>(result[r]));
            }
        }
    } else if (side == 0) {
        float result[4] = {0};
        packed_rows<T, OBITS, OGS>(ow, os, ob, row, K, 0, 0, lane, result);
        result[0] = simd_sum(result[0]);
        if (lane == 0) {
            opened[token] = static_cast<T>(result[0]);
        }
    }
"#;

    /// [`DOWN_HEAD`]'s kernel with one more group of 32 threads in a threadgroup, which
    /// computes 4 outputs of the shared expert's down matrix times the sigmoid of the token's
    /// gate; the first group adds them to the picked experts' sum.
    const DOWN_ALL: &str = r#"
    threadgroup float terms[(PER + 1) * 4];
    const uint lane = thread_index_in_simdgroup;
    const uint slot = simdgroup_index_in_threadgroup;
    const int token = threadgroup_position_in_grid.x;
    const int first = threadgroup_position_in_grid.y * 4;
    float result[4] = {0};
    if (slot < PER) {
        const int pair = token * PER + slot;
        packed_rows<T, BITS, GS>(dw, ds, db, x + size_t(pair) * K, K, size_t(picks[pair]) * N + first, 3, lane, result);
        for (int r = 0; r < 4; r++) {
            result[r] = simd_sum(result[r]);
            if (lane == 0) {
                terms[slot * 4 + r] =
                    static_cast<float>(qwen4_experts_weighted(static_cast<T>(result[r]), weights[pair]));
            }
        }
    } else {
        packed_rows<T, SBITS, SGS>(sw, ss, sb, sx + size_t(token) * SK, SK, size_t(first), 3, lane, result);
        for (int r = 0; r < 4; r++) {
            result[r] = simd_sum(result[r]);
            if (lane == 0) {
                terms[PER * 4 + r] =
                    static_cast<float>(qwen4_experts_gated(opened[token], static_cast<T>(result[r])));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane == 0) {
        const T zero = static_cast<T>(0);
        for (int r = 0; r < 4; r++) {
            T total = zero;
            for (int e = 0; e < PER; e++) {
                // a product of -0 counts as +0: each expert's output is first added to a zero
                const T term = static_cast<T>(terms[e * 4 + r]) + zero;
                total = e == 0 ? term : term + total;
            }
            out[size_t(token) * N + first + r] = qwen4_experts_added(total, static_cast<T>(terms[PER * 4 + r]));
        }
    }
"#;

    struct Kernels {
        gate_up: MetalKernel,
        down: MetalKernel,
        gated: MetalKernel,
        first: MetalKernel,
        down_all: MetalKernel,
    }

    fn kernels() -> Result<&'static Kernels> {
        static KERNELS: OnceLock<std::result::Result<Kernels, Error>> = OnceLock::new();
        let made = KERNELS.get_or_init(|| {
            let gate_up = [GATE_UP_HEAD, LOAD_X, GATE_ROW, DOT, UP_ROW, DOT, GATE_UP_TAIL].concat();
            let down = [DOWN_HEAD, LOAD_X, ROW, DOT, DOWN_TAIL].concat();
            let with_rows = [HELPERS, &rows_helpers()].concat();
            Ok(Kernels {
                gate_up: MetalKernel::new(&KernelSource {
                    header: HELPERS,
                    ..KernelSource::new(
                        "qwen4_experts_gate_up",
                        &["x", "picks", "gw", "gs", "gb", "uw", "us", "ub"],
                        &["y"],
                        &gate_up,
                    )
                })?,
                down: MetalKernel::new(&KernelSource {
                    header: HELPERS,
                    ..KernelSource::new(
                        "qwen4_experts_down_sum",
                        &["x", "picks", "weights", "dw", "ds", "db"],
                        &["out"],
                        &down,
                    )
                })?,
                gated: MetalKernel::new(&KernelSource {
                    header: HELPERS,
                    ..KernelSource::new(
                        "qwen4_experts_down_gated",
                        &["x", "g", "p", "dw", "ds", "db"],
                        &["out"],
                        &[GATED_HEAD, LOAD_X, ROW, DOT, GATED_TAIL].concat(),
                    )
                })?,
                first: MetalKernel::new(&KernelSource {
                    header: &with_rows,
                    ..KernelSource::new(
                        "qwen4_experts_first",
                        &["x", "gw", "gs", "gb", "uw", "us", "ub", "rw", "rs", "rb", "ow", "os", "ob"],
                        &["inner", "scores", "opened"],
                        FIRST,
                    )
                })?,
                down_all: MetalKernel::new(&KernelSource {
                    header: &with_rows,
                    ..KernelSource::new(
                        "qwen4_experts_down_all",
                        &["x", "picks", "weights", "dw", "ds", "db", "sx", "opened", "sw", "ss", "sb"],
                        &["out"],
                        DOWN_ALL,
                    )
                })?,
            })
        });
        made.as_ref().map_err(Clone::clone)
    }

    /// How many forms of the two kernels were asked for so far
    /// ([`MetalKernel::compilations`]).
    pub fn compilations() -> usize {
        kernels().map_or(0, |kernels| {
            kernels.gate_up.compilations()
                + kernels.down.compilations()
                + kernels.gated.compilations()
                + kernels.first.compilations()
                + kernels.down_all.compilations()
        })
    }

    /// The first expert of a stack of packed matrices, as the kernels are given it: the weight,
    /// the scales and the biases of `[1, outputs, ...]`, each a view of its stack's buffer. A
    /// kernel reads the other experts behind it. Given whole, a stack of the size of a model's
    /// would end MLX's command buffer at every call, which counts what a call binds.
    #[derive(Clone)]
    pub struct Stack {
        weight: Array,
        scales: Array,
        biases: Array,
        experts: i32,
        outputs: i32,
        inputs: i32,
        scheme: Quantization,
        /// For a stack of one matrix: the pick of every token, zeros
        only: Option<Array>,
        /// A matrix that is not packed ([`Stack::plain`]): `weight` holds its values, and the
        /// scales and biases are not read
        plain: bool,
    }

    /// How many tokens [`gate_up_single`] takes at most.
    pub const SINGLE_TOKENS: i32 = 64;

    impl Stack {
        /// The view of the stack `weight`, `scales` and `biases`, `[experts, outputs, ...]` as
        /// MLX packs matrices of `inputs` columns by `scheme`. `None` for what the kernels do
        /// not compute ([`fits`](super::fits)) and for arrays of other shapes or types.
        pub fn of(weight: &Array, scales: &Array, biases: &Array, scheme: Quantization) -> Result<Option<Stack>> {
            let Quantization::Affine { group_size, bits } = scheme else { return Ok(None) };
            let [experts, outputs, words] = weight.shape()[..] else { return Ok(None) };
            if bits <= 0 || group_size <= 0 {
                return Ok(None);
            }
            let inputs = words * 32 / bits;
            let groups = [experts, outputs, inputs / group_size];
            let fitting = weight.dtype() == Some(Dtype::Uint32)
                && inputs * bits == words * 32
                && super::fits(inputs, outputs, scheme)
                && scales.shape() == groups
                && biases.shape() == groups
                && scales.dtype() == biases.dtype()
                && matches!(scales.dtype(), Some(Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32))
                && experts > 0;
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
                scheme,
                only: None,
                plain: false,
            }))
        }

        /// [`Stack::of`] for one matrix, `[outputs, ...]`: a stack of one expert, which
        /// [`gate_up_single`] computes for every token.
        pub fn single(weight: &Array, scales: &Array, biases: &Array, scheme: Quantization) -> Result<Option<Stack>> {
            let stacked = |array: &Array| -> Result<Array> {
                let mut shape = vec![1];
                shape.extend(array.shape());
                array.reshape(&shape)
            };
            if weight.ndim() != 2 || scales.ndim() != 2 || biases.ndim() != 2 {
                return Ok(None);
            }
            let Some(stack) = Stack::of(&stacked(weight)?, &stacked(scales)?, &stacked(biases)?, scheme)? else {
                return Ok(None);
            };
            Ok(Some(Stack { only: Some(Array::zeros(&[SINGLE_TOKENS], Dtype::Uint32)?), ..stack }))
        }

        /// [`Stack::single`] for a matrix of any number of rows, `[outputs, ...]`: what
        /// [`first`] reads a router and a gate of one output as.
        pub fn rows(weight: &Array, scales: &Array, biases: &Array, scheme: Quantization) -> Result<Option<Stack>> {
            let Quantization::Affine { group_size, bits } = scheme else { return Ok(None) };
            let [outputs, words] = weight.shape()[..] else { return Ok(None) };
            if bits <= 0 || group_size <= 0 {
                return Ok(None);
            }
            let inputs = words * 32 / bits;
            let groups = [outputs, inputs / group_size];
            let fitting = weight.dtype() == Some(Dtype::Uint32)
                && inputs * bits == words * 32
                && super::fits_inputs(inputs, scheme)
                && outputs > 0
                && scales.shape() == groups
                && biases.shape() == groups
                && scales.dtype() == biases.dtype()
                && matches!(scales.dtype(), Some(Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32));
            Ok(fitting.then(|| Stack {
                weight: weight.clone(),
                scales: scales.clone(),
                biases: biases.clone(),
                experts: 1,
                outputs,
                inputs,
                scheme,
                only: None,
                plain: false,
            }))
        }

        /// A matrix that is not packed, `[outputs, inputs]` of a floating-point type, as
        /// [`first`] reads a router: one whose product with one row MLX computes 4 columns a
        /// thread and 4 rows a group of threads, with nothing left over.
        pub fn plain(weight: &Array) -> Option<Stack> {
            let [outputs, inputs] = weight.shape()[..] else { return None };
            let fitting = matches!(weight.dtype(), Some(Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32))
                && outputs >= 4
                && outputs % 4 == 0
                && inputs > 64
                && inputs % 128 == 0
                && inputs < 16 * outputs;
            fitting.then(|| Stack {
                weight: weight.clone(),
                scales: weight.clone(),
                biases: weight.clone(),
                experts: 1,
                outputs,
                inputs,
                // no bits: the group size is not read
                scheme: Quantization::Affine { group_size: 64, bits: 0 },
                only: None,
                plain: true,
            })
        }

        fn dtype(&self) -> Option<Dtype> {
            self.scales.dtype()
        }

        /// The bits and the group size of the packing; zeros for a matrix that is not packed.
        fn packing(&self) -> Result<(i32, i32)> {
            match self.scheme {
                Quantization::Affine { group_size, bits } => Ok((bits, group_size)),
                _ => Err(Error::new("experts: not packed with scales and biases")),
            }
        }
    }

    /// Whether [`first`] computes the `router` ([`Stack::rows`] or [`Stack::plain`]), the shared
    /// expert's gate `opened` ([`Stack::rows`]) and the shared expert's `gate` and `up`
    /// ([`Stack::single`]) for inputs
    /// of `dtype`: all of that element type and of the same inputs, the router's outputs by 8,
    /// the gate of one output.
    pub fn fit_first(router: &Stack, opened: &Stack, gate: &Stack, up: &Stack, dtype: Dtype) -> bool {
        fit_pair(gate, up, dtype)
            && gate.only.is_some()
            && up.only.is_some()
            && router.dtype() == Some(dtype)
            && opened.dtype() == Some(dtype)
            && router.inputs == gate.inputs
            && opened.inputs == gate.inputs
            && router.outputs % 8 == 0
            && opened.outputs == 1
            && !opened.plain
    }

    /// From the input `x` of a layer's experts, `[tokens, inputs]`, in one kernel: the shared
    /// expert's `silu(x @ gate^T) * (x @ up^T)`, `[tokens, inner]`; the router's scores `x @
    /// router^T` in float32, `[tokens, experts]`; and the shared expert's gate `x @ opened^T`,
    /// `[tokens, 1]`. For matrices and an element type that [`fit_first`], and at most
    /// [`SINGLE_TOKENS`] tokens. For one token the values of the plain products, the
    /// activation and the cast bit for bit; every token of several is computed as one alone
    /// is.
    pub fn first(x: &Array, router: &Stack, opened: &Stack, gate: &Stack, up: &Stack) -> Result<(Array, Array, Array)> {
        let dtype = x.dtype().ok_or_else(|| Error::new("experts first: no element type"))?;
        let tokens = x.shape().first().copied().unwrap_or(0);
        let fitting = fit_first(router, opened, gate, up, dtype)
            && x.shape() == [tokens, gate.inputs]
            && (1..=SINGLE_TOKENS).contains(&tokens);
        if !fitting {
            return Err(Error::new(format!("experts first: inputs {:?} of {dtype:?}", x.shape())));
        }
        let ((sbits, sgs), (rbits, rgs), (obits, ogs)) = (gate.packing()?, router.packing()?, opened.packing()?);
        let launch = Launch {
            grid: [32 * tokens, 2 * (gate.outputs / 8 + router.outputs / 8 + 1), 1],
            threadgroup: [32, 2, 1],
            outputs: &[
                (&[tokens, gate.outputs], dtype),
                (&[tokens, router.outputs], Dtype::Float32),
                (&[tokens, 1], dtype),
            ],
            template: &[
                ("T", TemplateArg::Dtype(dtype)),
                ("K", TemplateArg::Int(gate.inputs)),
                ("NS", TemplateArg::Int(gate.outputs)),
                ("NR", TemplateArg::Int(router.outputs)),
                ("SBITS", TemplateArg::Int(sbits)),
                ("SGS", TemplateArg::Int(sgs)),
                ("RBITS", TemplateArg::Int(rbits)),
                ("RGS", TemplateArg::Int(rgs)),
                ("OBITS", TemplateArg::Int(obits)),
                ("OGS", TemplateArg::Int(ogs)),
            ],
            init_value: None,
        };
        let inputs = [
            x,
            &gate.weight,
            &gate.scales,
            &gate.biases,
            &up.weight,
            &up.scales,
            &up.biases,
            &router.weight,
            &router.scales,
            &router.biases,
            &opened.weight,
            &opened.scales,
            &opened.biases,
        ];
        let mut out = kernels()?.first.call(&inputs, &launch)?.into_iter();
        match (out.next(), out.next(), out.next()) {
            (Some(inner), Some(scores), Some(opened)) => Ok((inner, scores, opened)),
            _ => Err(Error::new("experts first: fewer than three outputs")),
        }
    }

    /// [`down_sum`] and [`down_gated`] in one kernel: the picked experts' weighted sum, and
    /// added to it the shared expert's `sigmoid(opened) * (inner @ shared^T)`, for `inner`
    /// `[tokens, shared inputs]` and `opened` `[tokens, 1]` as [`first`] gives them. The values
    /// of the two kernels one after the other, bit for bit.
    pub fn down_all(
        x: &Array,
        picks: &Array,
        weights: &Array,
        down: &Stack,
        inner: &Array,
        opened: &Array,
        shared: &Stack,
    ) -> Result<Array> {
        let dtype = x.dtype().ok_or_else(|| Error::new("experts down: no element type"))?;
        let &[tokens, per] = &picks.shape()[..] else {
            return Err(Error::new("experts down: picks of [tokens, per]"));
        };
        let fitting = tokens > 0
            && super::super::moe_kernel::fits(down.outputs, per)
            && x.shape() == [tokens * per, down.inputs]
            && weights.shape() == [tokens, per]
            && weights.dtype() == Some(dtype)
            && down.dtype() == Some(dtype)
            && shared.only.is_some()
            && shared.dtype() == Some(dtype)
            && shared.outputs == down.outputs
            && inner.shape() == [tokens, shared.inputs]
            && inner.dtype() == Some(dtype)
            && opened.shape() == [tokens, 1]
            && opened.dtype() == Some(dtype);
        if !fitting {
            return Err(Error::new(format!(
                "experts down: inputs {:?} of {dtype:?}, picks {:?}, weights {:?}, the shared expert's {:?} and {:?}",
                x.shape(),
                picks.shape(),
                weights.shape(),
                inner.shape(),
                opened.shape()
            )));
        }
        let ((bits, group_size), (sbits, sgs)) = (down.packing()?, shared.packing()?);
        let launch = Launch {
            grid: [32 * tokens, (per + 1) * (down.outputs / 4), 1],
            threadgroup: [32, per + 1, 1],
            outputs: &[(&[tokens, down.outputs], dtype)],
            template: &[
                ("T", TemplateArg::Dtype(dtype)),
                ("GS", TemplateArg::Int(group_size)),
                ("BITS", TemplateArg::Int(bits)),
                ("K", TemplateArg::Int(down.inputs)),
                ("N", TemplateArg::Int(down.outputs)),
                ("PER", TemplateArg::Int(per)),
                ("SGS", TemplateArg::Int(sgs)),
                ("SBITS", TemplateArg::Int(sbits)),
                ("SK", TemplateArg::Int(shared.inputs)),
            ],
            init_value: None,
        };
        let picks = pairs(picks, tokens, per)?;
        let weights = weights.reshape(&[tokens * per])?;
        let inputs = [
            x,
            &picks,
            &weights,
            &down.weight,
            &down.scales,
            &down.biases,
            inner,
            opened,
            &shared.weight,
            &shared.scales,
            &shared.biases,
        ];
        let mut out = kernels()?.down_all.call(&inputs, &launch)?;
        out.pop().ok_or_else(|| Error::new("experts down: no output"))
    }

    /// Whether the kernels compute the experts `gate`, `up` and `down` of a layer for inputs of
    /// `dtype`, `per` picked experts a token: the gate and up matrices packed alike, the down
    /// matrix from their outputs back to their inputs, everything of one element type, and a
    /// number of experts a token the sum's order of additions was checked for.
    pub fn fit(gate: &Stack, up: &Stack, down: &Stack, per: i32, dtype: Dtype) -> bool {
        gate.scheme == up.scheme
            && (gate.experts, gate.outputs, gate.inputs) == (up.experts, up.outputs, up.inputs)
            && (down.experts, down.outputs, down.inputs) == (gate.experts, gate.inputs, gate.outputs)
            && [gate, up, down].iter().all(|stack| stack.dtype() == Some(dtype))
            && super::super::moe_kernel::fits(down.outputs, per)
    }

    /// Whether [`gate_up`] and [`gate_up_single`] compute `gate` and `up` for inputs of `dtype`:
    /// packed alike, of one size and of that element type.
    pub fn fit_pair(gate: &Stack, up: &Stack, dtype: Dtype) -> bool {
        gate.scheme == up.scheme
            && (gate.experts, gate.outputs, gate.inputs) == (up.experts, up.outputs, up.inputs)
            && gate.dtype() == Some(dtype)
            && up.dtype() == Some(dtype)
    }

    /// Whether [`gate_up_single`] and [`down_gated`] compute the three matrices of one gated
    /// MLP for inputs of `dtype`: each a stack of one ([`Stack::single`]), the gate and up
    /// matrices alike, the down matrix from their outputs back to their inputs.
    pub fn fit_single(gate: &Stack, up: &Stack, down: &Stack, dtype: Dtype) -> bool {
        fit_pair(gate, up, dtype)
            && [gate, up, down].iter().all(|stack| stack.only.is_some())
            && (down.outputs, down.inputs) == (gate.inputs, gate.outputs)
            && down.dtype() == Some(dtype)
    }

    /// `picks` as the kernels read them: uint32, one for each (token, expert) pair.
    fn pairs(picks: &Array, tokens: i32, per: i32) -> Result<Array> {
        let flat = picks.reshape(&[tokens * per])?;
        match flat.dtype() {
            Some(Dtype::Uint32) => Ok(flat),
            _ => flat.astype(Dtype::Uint32),
        }
    }

    /// `silu(x @ gate[e]^T) * (x @ up[e]^T)` for the experts `picks` of every token: `x` is
    /// `[tokens, inputs]`, `picks` `[tokens, per]` with every pick below the stacks' number of
    /// experts, and the result `[tokens * per, outputs]` in `x`'s element type. For stacks and
    /// an element type that [`fit`].
    pub fn gate_up(x: &Array, picks: &Array, gate: &Stack, up: &Stack) -> Result<Array> {
        let (&[tokens, _], &[picking, per]) = (&x.shape()[..], &picks.shape()[..]) else {
            return Err(Error::new("experts gate and up: inputs of [tokens, inputs] and picks of [tokens, per]"));
        };
        if picking != tokens || tokens <= 0 || per <= 0 {
            return Err(Error::new(format!("experts gate and up: inputs {:?}, picks {:?}", x.shape(), picks.shape())));
        }
        gate_up_pairs(x, &pairs(picks, tokens, per)?, tokens, per, gate, up)
    }

    /// [`gate_up`] with the picks of the `tokens * per` pairs as the kernel reads them, uint32,
    /// in an array of at least as many values.
    fn gate_up_pairs(x: &Array, picks: &Array, tokens: i32, per: i32, gate: &Stack, up: &Stack) -> Result<Array> {
        let dtype = x.dtype().ok_or_else(|| Error::new("experts gate and up: no element type"))?;
        let Quantization::Affine { group_size, bits } = gate.scheme else {
            return Err(Error::new("experts gate and up: not packed with scales and biases"));
        };
        let fitting = tokens > 0
            && per > 0
            && x.shape() == [tokens, gate.inputs]
            && picks.dtype() == Some(Dtype::Uint32)
            && picks.len() >= (tokens * per) as usize
            && gate.scheme == up.scheme
            && (gate.experts, gate.outputs, gate.inputs) == (up.experts, up.outputs, up.inputs)
            && gate.dtype() == Some(dtype)
            && up.dtype() == Some(dtype);
        if !fitting {
            return Err(Error::new(format!(
                "experts gate and up: inputs {:?} of {dtype:?}, picks {:?}, matrices of {} by {}",
                x.shape(),
                picks.shape(),
                gate.outputs,
                gate.inputs
            )));
        }
        let pairs_count = tokens * per;
        let launch = Launch {
            grid: [32 * pairs_count, 2 * (gate.outputs / 8), 1],
            threadgroup: [32, 2, 1],
            outputs: &[(&[pairs_count, gate.outputs], dtype)],
            template: &[
                ("T", TemplateArg::Dtype(dtype)),
                ("GS", TemplateArg::Int(group_size)),
                ("BITS", TemplateArg::Int(bits)),
                ("K", TemplateArg::Int(gate.inputs)),
                ("N", TemplateArg::Int(gate.outputs)),
                ("PER", TemplateArg::Int(per)),
            ],
            init_value: None,
        };
        let inputs_of = [x, picks, &gate.weight, &gate.scales, &gate.biases, &up.weight, &up.scales, &up.biases];
        let mut out = kernels()?.gate_up.call(&inputs_of, &launch)?;
        out.pop().ok_or_else(|| Error::new("experts gate and up: no output"))
    }

    /// [`gate_up`] for two matrices that every token takes ([`Stack::single`]), a layer's shared
    /// expert: `silu(x @ gate^T) * (x @ up^T)`, `[tokens, outputs]`, for at most
    /// [`SINGLE_TOKENS`] tokens. For one token the values of the plain products and the
    /// activation bit for bit; every token of several is computed as one alone is, where MLX
    /// takes another kernel for several rows.
    pub fn gate_up_single(x: &Array, gate: &Stack, up: &Stack) -> Result<Array> {
        let tokens = x.shape().first().copied().unwrap_or(0);
        match &gate.only {
            Some(zeros) if x.ndim() == 2 && tokens <= SINGLE_TOKENS && up.only.is_some() => {
                gate_up_pairs(x, zeros, tokens, 1, gate, up)
            }
            _ => Err(Error::new(format!("experts gate and up: inputs {:?} for one matrix", x.shape()))),
        }
    }

    /// `sum over the experts e of a token of (x[pair] @ down[e]^T) * weights[pair]`: `x` is
    /// `[tokens * per, inputs]` as [`gate_up`] gives it, `picks` and `weights` `[tokens, per]`,
    /// the weights in `x`'s element type, and the result `[tokens, outputs]`.
    pub fn down_sum(x: &Array, picks: &Array, weights: &Array, down: &Stack) -> Result<Array> {
        let dtype = x.dtype().ok_or_else(|| Error::new("experts down: no element type"))?;
        let Quantization::Affine { group_size, bits } = down.scheme else {
            return Err(Error::new("experts down: not packed with scales and biases"));
        };
        let &[tokens, per] = &picks.shape()[..] else {
            return Err(Error::new("experts down: picks of [tokens, per]"));
        };
        let fitting = tokens > 0
            && super::super::moe_kernel::fits(down.outputs, per)
            && x.shape() == [tokens * per, down.inputs]
            && weights.shape() == [tokens, per]
            && weights.dtype() == Some(dtype)
            && down.dtype() == Some(dtype);
        if !fitting {
            return Err(Error::new(format!(
                "experts down: inputs {:?} of {dtype:?}, picks {:?}, weights {:?} of {:?}, matrices of {} by {}",
                x.shape(),
                picks.shape(),
                weights.shape(),
                weights.dtype(),
                down.outputs,
                down.inputs
            )));
        }
        let launch = Launch {
            grid: [32 * tokens, per * (down.outputs / 4), 1],
            threadgroup: [32, per, 1],
            outputs: &[(&[tokens, down.outputs], dtype)],
            template: &[
                ("T", TemplateArg::Dtype(dtype)),
                ("GS", TemplateArg::Int(group_size)),
                ("BITS", TemplateArg::Int(bits)),
                ("K", TemplateArg::Int(down.inputs)),
                ("N", TemplateArg::Int(down.outputs)),
                ("PER", TemplateArg::Int(per)),
            ],
            init_value: None,
        };
        let picks = pairs(picks, tokens, per)?;
        let weights = weights.reshape(&[tokens * per])?;
        let mut out =
            kernels()?.down.call(&[x, &picks, &weights, &down.weight, &down.scales, &down.biases], &launch)?;
        out.pop().ok_or_else(|| Error::new("experts down: no output"))
    }

    /// `sigmoid(gate) * (x @ down^T)` for the one matrix `down` ([`Stack::single`]), and with
    /// `added` that array added to it: `x` is `[tokens, inputs]`, `gate` `[tokens, 1]`, `added`
    /// and the result `[tokens, outputs]`, all of one element type. A layer's shared expert
    /// after [`gate_up_single`], through its gate and added to the picked experts' sum. For one
    /// token the values of the plain product, the gate and the addition bit for bit; every
    /// token of several is computed as one alone is.
    pub fn down_gated(x: &Array, gate: &Array, added: Option<&Array>, down: &Stack) -> Result<Array> {
        let dtype = x.dtype().ok_or_else(|| Error::new("experts shared down: no element type"))?;
        let Quantization::Affine { group_size, bits } = down.scheme else {
            return Err(Error::new("experts shared down: not packed with scales and biases"));
        };
        let tokens = x.shape().first().copied().unwrap_or(0);
        let fitting = down.only.is_some()
            && tokens > 0
            && x.shape() == [tokens, down.inputs]
            && gate.shape() == [tokens, 1]
            && gate.dtype() == Some(dtype)
            && down.dtype() == Some(dtype)
            && added.is_none_or(|added| added.shape() == [tokens, down.outputs] && added.dtype() == Some(dtype));
        if !fitting {
            return Err(Error::new(format!(
                "experts shared down: inputs {:?} of {dtype:?}, a gate {:?}, a matrix of {} by {}",
                x.shape(),
                gate.shape(),
                down.outputs,
                down.inputs
            )));
        }
        let launch = Launch {
            grid: [32 * tokens, 2 * (down.outputs / 8), 1],
            threadgroup: [32, 2, 1],
            outputs: &[(&[tokens, down.outputs], dtype)],
            template: &[
                ("T", TemplateArg::Dtype(dtype)),
                ("GS", TemplateArg::Int(group_size)),
                ("BITS", TemplateArg::Int(bits)),
                ("K", TemplateArg::Int(down.inputs)),
                ("N", TemplateArg::Int(down.outputs)),
                ("ADD", TemplateArg::Bool(added.is_some())),
            ],
            init_value: None,
        };
        // without an array to add, the kernel reads none
        let inputs = [x, gate, added.unwrap_or(gate), &down.weight, &down.scales, &down.biases];
        let mut out = kernels()?.gated.call(&inputs, &launch)?;
        out.pop().ok_or_else(|| Error::new("experts shared down: no output"))
    }
}
