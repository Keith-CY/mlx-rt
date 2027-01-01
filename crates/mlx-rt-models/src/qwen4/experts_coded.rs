//! Three Metal kernels for the picked experts of a decoding step whose stacks are in trellis
//! codes ([`mlx_rt::trellis`]): the rotation of a layer's input, the gate and up products of
//! every (token, expert) pair with their activation, and the down products with the sum over a
//! token's experts by their weights. They are to codes what [`stacked`](super::experts_kernel)'s
//! kernels are to packed stacks, and no weight is written to memory. The last of them also adds
//! the shared expert where that one's down matrix is packed ([`down_all`]), as the packed
//! stacks' kernel of that name does.
//!
//! With [`Trellis::products`] a layer's picked experts are some fifteen pieces of work: each
//! rotation four, three products, an activation, and a product and a sum over the experts. Here
//! they are four. The products are also cut finer. A thread of `Trellis::products` computes a
//! whole output, every step of every tile of its row one after the other; here 32 threads share
//! four outputs, each reading one 32nd of each row from the bit its first step begins at, which
//! the format lets it read without the steps before, and the group adds what its threads summed.
//! A thread reads its inputs once for all its rows and the words of each row's steps once, and
//! cuts every state from two words it holds.
//!
//! The values are those of the plain operations to the rounding of float32 sums added in another
//! order: a product is added a 32nd of a row at a time and not a tile at a time, and the rotation
//! adds the 256 terms of an output one after another where MLX's transform adds them in stages.
//! Both are rounded to the element type where the plain operations round.
use std::sync::OnceLock;

use mlx_rt::fast::{KernelSource, Launch, MetalKernel, TemplateArg};
use mlx_rt::trellis::Trellis;
use mlx_rt::{Array, Dtype, Error, Result, Rotation};

use super::experts_kernel::stacked::{self, HELPERS};
use super::moe_kernel;
use crate::packed_rows::rows_helpers;

/// The inputs a tile of the codes has, and a block of their rotation.
const TILE: i32 = 256;

/// The sum, over `STEPS` steps of a tile, of the table's two values for the step's state times
/// the step's two inputs, which the thread holds in `xs`. The steps begin at the bit `shift` of
/// the word `word` of the tile's code. The words they are in are read once, the first again
/// after the last, and every state is cut from two of them; a step's two values are one read of
/// the table.
const PART: &str = r#"
template <typename L, int BITS, int STEPS>
inline float qwen4_coded_part(const device uint32_t* code, const device L* lut, const thread float* xs, uint word, uint shift) {
    constexpr int WORDS = (31 + (STEPS - 1) * 2 * BITS) / 32 + 2;
    uint held[WORDS];
    #pragma clang loop unroll(full)
    for (int i = 0; i < WORDS; i++) {
        const uint at = word + i;
        held[i] = code[at >= 8 * BITS ? at - 8 * BITS : at];
    }
    float2 sum = float2(0);
    #pragma clang loop unroll(full)
    for (int step = 0; step < STEPS; step++) {
        const uint bit = shift + step * (2 * BITS);
        const uint i = bit >> 5;
        const uint s = bit & 31;
        // the next word's bits above this one's: shifted by 32 less `s`, in two shifts below 32
        const uint state = ((held[i] >> s) | ((held[i + 1] << 1) << (31 - s))) & 4095;
        const float2 pair = float2(*(const device packed_half2*)(lut + 2 * state));
        sum += pair * float2(xs[2 * step], xs[2 * step + 1]);
    }
    return sum.x + sum.y;
}
"#;

/// One thread per element of the result: the 256 elements of its block, each times its sign and
/// the sign the Hadamard matrix has for it, added in float32 in four sums, and the sum times
/// `1 / 16`.
const ROTATE: &str = r#"
    const uint column = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint block = column / 256;
    const uint within = column % 256;
    const device T* xs = x + size_t(row) * K + block * 256;
    const device float* ss = signs + block * 256;
    float sums[4] = {0, 0, 0, 0};
    for (uint i = 0; i < 256; i += 4) {
        for (uint j = 0; j < 4; j++) {
            const float value = float(xs[i + j]) * ss[i + j];
            sums[j] += (popcount((i + j) & within) & 1) ? -value : value;
        }
    }
    y[size_t(row) * K + column] = static_cast<T>(((sums[0] + sums[1]) + (sums[2] + sums[3])) * 0.0625f);
"#;

/// A threadgroup is two groups of 32 threads, each computing 4 outputs of the gate and of the up
/// matrix of one (token, expert) pair, and from them 4 inputs of the down matrix.
const GATE_UP: &str = r#"
    constexpr int SPAN = K / 32;
    const uint lane = thread_index_in_simdgroup;
    const int pair = threadgroup_position_in_grid.x;
    const int first = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
    const uint tile = (lane * SPAN) / 256;
    // where the thread's steps begin in the tile's code: on a word wherever their bits are whole words
    const uint begin = ((lane * SPAN) % 256) * BITS;
    const uint word = begin / 32;
    const uint shift = (SPAN * BITS) % 32 == 0 ? 0u : begin % 32;
    const size_t row = size_t(picks[pair]) * N + first;
    const device T* inputs = x + size_t(pair / PER) * K + lane * SPAN;
    float xs[SPAN];
    #pragma clang loop unroll(full)
    for (int i = 0; i < SPAN; i++) {
        xs[i] = float(inputs[i]);
    }
    float gate[4];
    float up[4];
    for (int r = 0; r < 4; r++) {
        const size_t at = (row + r) * (K / 256) + tile;
        gate[r] = float(gs[at]) * qwen4_coded_part<half, BITS, SPAN / 2>(gw + at * (8 * BITS), lut, xs, word, shift);
        up[r] = float(us[at]) * qwen4_coded_part<half, BITS, SPAN / 2>(uw + at * (8 * BITS), lut, xs, word, shift);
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
/// times its weight, from the first expert on, as [`moe_kernel::weighted_sum`] adds them
/// ([`DOWN_ADDED`]). `SHARED` is how many groups more a threadgroup has, none or one.
const DOWN_PICKED: &str = r#"
    constexpr int SPAN = K / 32;
    threadgroup float terms[(PER + SHARED) * 4];
    const uint lane = thread_index_in_simdgroup;
    const uint slot = simdgroup_index_in_threadgroup;
    const int token = threadgroup_position_in_grid.x;
    const int first = threadgroup_position_in_grid.y * 4;
    if (slot < PER) {
        const int pair = token * PER + slot;
        const uint tile = (lane * SPAN) / 256;
        const uint begin = ((lane * SPAN) % 256) * BITS;
        const uint word = begin / 32;
        const uint shift = (SPAN * BITS) % 32 == 0 ? 0u : begin % 32;
        const size_t row = size_t(picks[pair]) * N + first;
        const device T* inputs = x + size_t(pair) * K + lane * SPAN;
        float xs[SPAN];
        #pragma clang loop unroll(full)
        for (int i = 0; i < SPAN; i++) {
            xs[i] = float(inputs[i]);
        }
        float result[4];
        for (int r = 0; r < 4; r++) {
            const size_t at = (row + r) * (K / 256) + tile;
            result[r] = float(ds[at]) * qwen4_coded_part<half, BITS, SPAN / 2>(dw + at * (8 * BITS), lut, xs, word, shift);
        }
        for (int r = 0; r < 4; r++) {
            result[r] = simd_sum(result[r]);
            if (lane == 0) {
                terms[slot * 4 + r] = static_cast<float>(qwen4_experts_weighted(static_cast<T>(result[r]), weights[pair]));
            }
        }
    }
"#;

/// The group of 32 threads after the experts' in a threadgroup of [`down_all`]: 4 outputs of the
/// shared expert's packed down matrix times the sigmoid of the token's gate, as the packed
/// stacks' kernel of that name computes them.
const DOWN_SHARED: &str = r#"
    if (slot == PER) {
        float result[4] = {0};
        packed_rows<T, SBITS, SGS>(sw, ss, sb, sx + size_t(token) * SK, SK, size_t(first), 3, lane, result);
        for (int r = 0; r < 4; r++) {
            result[r] = simd_sum(result[r]);
            if (lane == 0) {
                terms[PER * 4 + r] = static_cast<float>(qwen4_experts_gated(opened[token], static_cast<T>(result[r])));
            }
        }
    }
"#;

/// The sum over a token's experts, where `RESULT` is what is written of `total`.
const DOWN_ADDED: &str = r#"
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
            out[size_t(token) * N + first + r] = RESULT;
        }
    }
"#;

struct Kernels {
    rotate: MetalKernel,
    gate_up: MetalKernel,
    down: MetalKernel,
    down_all: MetalKernel,
}

fn kernels() -> Result<&'static Kernels> {
    static KERNELS: OnceLock<std::result::Result<Kernels, Error>> = OnceLock::new();
    let made = KERNELS.get_or_init(|| {
        let header = [HELPERS, PART].concat();
        let with_rows = [HELPERS, &rows_helpers(), PART].concat();
        let down = [DOWN_PICKED, &DOWN_ADDED.replace("RESULT", "total")].concat();
        let added = "qwen4_experts_added(total, static_cast<T>(terms[PER * 4 + r]))";
        let down_all = [DOWN_PICKED, DOWN_SHARED, &DOWN_ADDED.replace("RESULT", added)].concat();
        Ok(Kernels {
            rotate: MetalKernel::new(&KernelSource::new("qwen4_coded_rotate", &["x", "signs"], &["y"], ROTATE))?,
            gate_up: MetalKernel::new(&KernelSource {
                header: &header,
                ..KernelSource::new(
                    "qwen4_coded_gate_up",
                    &["x", "picks", "gw", "gs", "uw", "us", "lut"],
                    &["y"],
                    GATE_UP,
                )
            })?,
            down: MetalKernel::new(&KernelSource {
                header: &header,
                ..KernelSource::new(
                    "qwen4_coded_down_sum",
                    &["x", "picks", "weights", "dw", "ds", "lut"],
                    &["out"],
                    &down,
                )
            })?,
            down_all: MetalKernel::new(&KernelSource {
                header: &with_rows,
                ..KernelSource::new(
                    "qwen4_coded_down_all",
                    &["x", "picks", "weights", "dw", "ds", "lut", "sx", "opened", "sw", "ss", "sb"],
                    &["out"],
                    &down_all,
                )
            })?,
        })
    });
    made.as_ref().map_err(Clone::clone)
}

/// A stack in trellis codes as the kernels read it: the words and scales of its first expert,
/// behind which the kernels read the others. Given whole, a stack of the size of a model's would
/// end MLX's command buffer at every call, which counts what a call binds.
#[derive(Clone)]
pub struct Stack {
    words: Array,
    scales: Array,
    lut: Array,
    rotation: Rotation,
    experts: i32,
    outputs: i32,
    inputs: i32,
    bits: i32,
}

impl Stack {
    /// The view of the stack `codes`. `None` for one matrix, for outputs that are no multiple of
    /// 8, and for inputs a thread's share of which is not a whole number of steps of one tile:
    /// the kernels take 256, 512, 1024, ... up to 8192 inputs.
    pub fn of(codes: &Trellis) -> Result<Option<Stack>> {
        let [experts, outputs, inputs] = codes.shape()[..] else { return Ok(None) };
        let tiles = inputs / TILE;
        if outputs % 8 != 0 || inputs % TILE != 0 || tiles > 32 || tiles & (tiles - 1) != 0 {
            return Ok(None);
        }
        Ok(Some(Stack {
            words: codes.words().slice_axis(0, 0, 1, 1)?,
            scales: codes.scales().slice_axis(0, 0, 1, 1)?,
            lut: codes.lut().clone(),
            rotation: codes.rotation().clone(),
            experts,
            outputs,
            inputs,
            bits: codes.bits(),
        }))
    }
}

/// Whether the kernels compute the experts `gate`, `up` and `down` of a layer for `per` picked
/// experts a token: the gate and up matrices alike, the down matrix from their outputs back to
/// their inputs, and a number of experts a token the sum's order of additions was checked for.
pub fn fit(gate: &Stack, up: &Stack, down: &Stack, per: i32) -> bool {
    (gate.experts, gate.outputs, gate.inputs, gate.bits) == (up.experts, up.outputs, up.inputs, up.bits)
        && (down.experts, down.outputs, down.inputs) == (gate.experts, gate.inputs, gate.outputs)
        && moe_kernel::fits(down.outputs, per)
}

fn floating(dtype: Option<Dtype>) -> bool {
    matches!(dtype, Some(Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32))
}

/// `R x` over the last axis of `x`, `[rows, inputs]`, for the rotation of `stack`'s input, in
/// `x`'s element type: what [`Rotation::apply`] gives, in one kernel.
pub fn rotate(x: &Array, stack: &Stack) -> Result<Array> {
    let dtype = x.dtype().ok_or_else(|| Error::new("experts in codes, rotation: no element type"))?;
    let (&[rows, inputs], Some(signs)) = (&x.shape()[..], stack.rotation.signs()) else {
        return stack.rotation.apply(x);
    };
    if rows <= 0 || inputs != stack.inputs || !floating(Some(dtype)) || signs.shape() != [inputs] {
        return Err(Error::new(format!(
            "experts in codes, rotation: inputs {:?} of {dtype:?} for a stack of {} inputs",
            x.shape(),
            stack.inputs
        )));
    }
    let launch = Launch {
        grid: [inputs, rows, 1],
        threadgroup: [TILE, 1, 1],
        outputs: &[(&[rows, inputs], dtype)],
        template: &[("T", TemplateArg::Dtype(dtype)), ("K", TemplateArg::Int(inputs))],
        init_value: None,
    };
    let mut out = kernels()?.rotate.call(&[x, signs], &launch)?;
    out.pop().ok_or_else(|| Error::new("experts in codes, rotation: no output"))
}

/// The signs of the stack's rotation as [`rotate`] reads them, float32, one for each input; none
/// for a rotation it leaves to the plain operations. For a kernel that rotates the stack's input
/// beside its own work ([`stacked::first_turned`]).
pub fn signs(stack: &Stack) -> Option<&Array> {
    stack.rotation.signs().filter(|signs| signs.shape() == [stack.inputs] && signs.dtype() == Some(Dtype::Float32))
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
/// `[tokens, inputs]`, already rotated ([`rotate`]), `picks` `[tokens, per]` with every pick below
/// the stacks' number of experts, and the result `[tokens * per, outputs]` in `x`'s element type.
/// For stacks that [`fit`].
pub fn gate_up(x: &Array, picks: &Array, gate: &Stack, up: &Stack) -> Result<Array> {
    let dtype = x.dtype().ok_or_else(|| Error::new("experts in codes, gate and up: no element type"))?;
    let (&[tokens, inputs], &[picking, per]) = (&x.shape()[..], &picks.shape()[..]) else {
        return Err(Error::new("experts in codes, gate and up: inputs of [tokens, inputs] and picks of [tokens, per]"));
    };
    let fitting = tokens > 0
        && per > 0
        && picking == tokens
        && inputs == gate.inputs
        && floating(Some(dtype))
        && (gate.experts, gate.outputs, gate.inputs, gate.bits) == (up.experts, up.outputs, up.inputs, up.bits);
    if !fitting {
        return Err(Error::new(format!(
            "experts in codes, gate and up: inputs {:?} of {dtype:?}, picks {:?}, matrices of {} by {}",
            x.shape(),
            picks.shape(),
            gate.outputs,
            gate.inputs
        )));
    }
    let count = tokens * per;
    let launch = Launch {
        grid: [32 * count, 2 * (gate.outputs / 8), 1],
        threadgroup: [32, 2, 1],
        outputs: &[(&[count, gate.outputs], dtype)],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("BITS", TemplateArg::Int(gate.bits)),
            ("K", TemplateArg::Int(gate.inputs)),
            ("N", TemplateArg::Int(gate.outputs)),
            ("PER", TemplateArg::Int(per)),
        ],
        init_value: None,
    };
    let picks = pairs(picks, tokens, per)?;
    let inputs_of = [x, &picks, &gate.words, &gate.scales, &up.words, &up.scales, &gate.lut];
    let mut out = kernels()?.gate_up.call(&inputs_of, &launch)?;
    out.pop().ok_or_else(|| Error::new("experts in codes, gate and up: no output"))
}

/// `sum over the experts e of a token of (x[pair] @ down[e]^T) * weights[pair]`: `x` is
/// `[tokens * per, inputs]`, what [`gate_up`] gave rotated for the down matrix ([`rotate`]),
/// `picks` and `weights` `[tokens, per]`, the weights in `x`'s element type, and the result
/// `[tokens, outputs]`.
pub fn down_sum(x: &Array, picks: &Array, weights: &Array, down: &Stack) -> Result<Array> {
    let dtype = x.dtype().ok_or_else(|| Error::new("experts in codes, down: no element type"))?;
    let &[tokens, per] = &picks.shape()[..] else {
        return Err(Error::new("experts in codes, down: picks of [tokens, per]"));
    };
    let fitting = tokens > 0
        && moe_kernel::fits(down.outputs, per)
        && x.shape() == [tokens * per, down.inputs]
        && floating(Some(dtype))
        && weights.shape() == [tokens, per]
        && weights.dtype() == Some(dtype);
    if !fitting {
        return Err(Error::new(format!(
            "experts in codes, down: inputs {:?} of {dtype:?}, picks {:?}, weights {:?} of {:?}, matrices of {} by {}",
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
            ("BITS", TemplateArg::Int(down.bits)),
            ("K", TemplateArg::Int(down.inputs)),
            ("N", TemplateArg::Int(down.outputs)),
            ("PER", TemplateArg::Int(per)),
            ("SHARED", TemplateArg::Int(0)),
        ],
        init_value: None,
    };
    let picks = pairs(picks, tokens, per)?;
    let weights = weights.reshape(&[tokens * per])?;
    let mut out = kernels()?.down.call(&[x, &picks, &weights, &down.words, &down.scales, &down.lut], &launch)?;
    out.pop().ok_or_else(|| Error::new("experts in codes, down: no output"))
}

/// Whether [`down_all`] adds the shared expert's down matrix `shared` to the sum of `down`'s
/// experts for inputs of `dtype`: one packed matrix of that element type
/// ([`stacked::Stack::single`]) with the outputs `down` has.
pub fn adds(down: &Stack, shared: &stacked::Stack, dtype: Dtype) -> bool {
    shared
        .single_packed()
        .is_some_and(|([_, scales, _], [outputs, ..])| outputs == down.outputs && scales.dtype() == Some(dtype))
}

/// [`down_sum`] and the packed stacks' `down_gated` in one kernel: the picked experts' weighted
/// sum, and added to it the shared expert's `sigmoid(opened) * (inner @ shared^T)`, for `inner`
/// `[tokens, shared inputs]` and `opened` `[tokens, 1]` as the packed stacks' `first` gives
/// them. The values of the two kernels one after the other, bit for bit.
pub fn down_all(
    x: &Array,
    picks: &Array,
    weights: &Array,
    down: &Stack,
    inner: &Array,
    opened: &Array,
    shared: &stacked::Stack,
) -> Result<Array> {
    let dtype = x.dtype().ok_or_else(|| Error::new("experts in codes, down: no element type"))?;
    let &[tokens, per] = &picks.shape()[..] else {
        return Err(Error::new("experts in codes, down: picks of [tokens, per]"));
    };
    let Some(([sw, ss, sb], [_, shared_inputs, sbits, sgs])) =
        shared.single_packed().filter(|_| adds(down, shared, dtype))
    else {
        return Err(Error::new(
            "experts in codes, down: a shared expert that is not one packed matrix of these outputs",
        ));
    };
    let fitting = tokens > 0
        && moe_kernel::fits(down.outputs, per)
        && x.shape() == [tokens * per, down.inputs]
        && floating(Some(dtype))
        && weights.shape() == [tokens, per]
        && weights.dtype() == Some(dtype)
        && inner.shape() == [tokens, shared_inputs]
        && inner.dtype() == Some(dtype)
        && opened.shape() == [tokens, 1]
        && opened.dtype() == Some(dtype);
    if !fitting {
        return Err(Error::new(format!(
            "experts in codes, down: inputs {:?} of {dtype:?}, picks {:?}, weights {:?}, the shared expert's {:?} and {:?}",
            x.shape(),
            picks.shape(),
            weights.shape(),
            inner.shape(),
            opened.shape()
        )));
    }
    let launch = Launch {
        grid: [32 * tokens, (per + 1) * (down.outputs / 4), 1],
        threadgroup: [32, per + 1, 1],
        outputs: &[(&[tokens, down.outputs], dtype)],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("BITS", TemplateArg::Int(down.bits)),
            ("K", TemplateArg::Int(down.inputs)),
            ("N", TemplateArg::Int(down.outputs)),
            ("PER", TemplateArg::Int(per)),
            ("SHARED", TemplateArg::Int(1)),
            ("SGS", TemplateArg::Int(sgs)),
            ("SBITS", TemplateArg::Int(sbits)),
            ("SK", TemplateArg::Int(shared_inputs)),
        ],
        init_value: None,
    };
    let picks = pairs(picks, tokens, per)?;
    let weights = weights.reshape(&[tokens * per])?;
    let inputs = [x, &picks, &weights, &down.words, &down.scales, &down.lut, inner, opened, sw, ss, sb];
    let mut out = kernels()?.down_all.call(&inputs, &launch)?;
    out.pop().ok_or_else(|| Error::new("experts in codes, down: no output"))
}

#[cfg(test)]
mod tests {
    use mlx_rt::{random, Quantization};

    use super::*;

    const EXPERTS: i32 = 6;
    const HIDDEN: i32 = 2048;
    const INNER: i32 = 512;

    /// A stack `[EXPERTS, rows, cols]` in codes of noise at `bits` bits a weight.
    fn codes(rows: i32, cols: i32, bits: i32, seed: u64, lut: &Array) -> Trellis {
        let mut state = seed;
        let mut word = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 32) as u32
        };
        let tiles = cols / TILE;
        let words: Vec<u32> = (0..EXPERTS * rows * tiles * 8 * bits).map(|_| word()).collect();
        let words = Array::from_slice(&words, &[EXPERTS, rows, tiles, 8 * bits]).unwrap();
        let key = random::key(seed).unwrap();
        let scales = random::uniform(&[EXPERTS, rows, tiles], Dtype::Float32, 0.01, 0.03, Some(&key)).unwrap();
        let signs: Vec<u32> = (0..cols / 32).map(|_| word()).collect();
        let signs = Array::from_slice(&signs, &[cols / 32]).unwrap();
        let scales = scales.astype(Dtype::Float16).unwrap();
        Trellis::new(words, scales, &signs, lut.clone(), bits, &[EXPERTS, rows, cols]).unwrap()
    }

    /// The largest difference of `got` from `want` over the largest magnitude of `want`.
    fn apart(want: &Array, got: &Array) -> f32 {
        let wide = |array: &Array| array.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
        let (want, got) = (wide(want), wide(got));
        assert_eq!(want.len(), got.len());
        let size = want.iter().fold(0f32, |size, v| size.max(v.abs()));
        assert!(size > 1e-3, "outputs of {size}");
        want.iter().zip(&got).fold(0f32, |apart, (a, b)| apart.max((a - b).abs())) / size
    }

    /// The three kernels give what the rotation, [`Trellis::products`] and the plain activation
    /// and sum give, at every width of the codes, for a model's sizes (a thread's share of a row
    /// is a quarter of a tile of the gate and up matrices and a sixteenth of one of the down
    /// matrix, which at 3 bits begins inside a word), for one token and for three: to the
    /// rounding of float32 sums in float32, and to that of bfloat16's 8 bits in bfloat16.
    #[test]
    fn the_kernels_give_what_the_products_from_the_codes_give() {
        let key = random::key(7).unwrap();
        let lut = random::normal(&[4096, 2], Dtype::Float32, 0.0, 1.0, Some(&key)).unwrap();
        let lut = lut.astype(Dtype::Float16).unwrap();
        for bits in [2, 3, 4] {
            let gate = codes(INNER, HIDDEN, bits, 11 + bits as u64, &lut);
            // the same rotation for the gate and up matrices, as a layer has
            let up = Trellis::new(
                codes(INNER, HIDDEN, bits, 21 + bits as u64, &lut).words().clone(),
                gate.scales().clone(),
                &{
                    let signs = gate.rotation().signs().unwrap();
                    // back to bits: a sign of -1 is a bit set
                    let bit = Array::scalar(1.0f32).unwrap().sub(signs).unwrap().mul(&Array::scalar(0.5f32).unwrap());
                    let bit = bit.unwrap().astype(Dtype::Uint32).unwrap().reshape(&[HIDDEN / 32, 32]).unwrap();
                    let place: Vec<u32> = (0..32).collect();
                    bit.left_shift(&Array::from_slice(&place, &[32]).unwrap()).unwrap().sum(Some(-1), false).unwrap()
                },
                lut.clone(),
                bits,
                &[EXPERTS, INNER, HIDDEN],
            )
            .unwrap();
            let down = codes(HIDDEN, INNER, bits, 31 + bits as u64, &lut);
            let stacks = [&gate, &up, &down].map(|codes| Stack::of(codes).unwrap().unwrap());
            let [gate_s, up_s, down_s] = &stacks;
            assert!(fit(gate_s, up_s, down_s, 2));
            for (dtype, most) in [(Dtype::Float32, 2e-4f32), (Dtype::Bfloat16, 3e-2)] {
                for tokens in [1, 3] {
                    let key = random::key(40 + tokens as u64).unwrap();
                    let x = random::normal(&[tokens, HIDDEN], Dtype::Float32, 0.0, 1.0, Some(&key)).unwrap();
                    let x = x.astype(dtype).unwrap();
                    let picks: Vec<u32> = (0..tokens as u32 * 2).map(|pair| (pair * 5 + 3) % EXPERTS as u32).collect();
                    let chosen = Array::from_slice(&picks, &[tokens * 2]).unwrap();
                    let picks = chosen.reshape(&[tokens, 2]).unwrap();
                    let weights: Vec<f32> = (0..tokens * 2).map(|pair| 0.3 + 0.1 * pair as f32).collect();
                    let weights = Array::from_slice(&weights, &[tokens, 2]).unwrap().astype(dtype).unwrap();

                    let rotated = gate.rotation().apply(&x).unwrap();
                    let ours = rotate(&x, gate_s).unwrap();
                    let same = apart(&rotated, &ours);
                    assert!(same <= most, "{bits} bits, {dtype:?}, {tokens} tokens: the rotation {same} apart");
                    // the packed stacks' first kernel rotates as this one does, bit for bit
                    let eight = Quantization::Affine { group_size: 64, bits: 8 };
                    let single = |outputs: i32, seed: u64| {
                        let key = random::key(seed).unwrap();
                        let plain = random::normal(&[outputs, HIDDEN], Dtype::Float32, 0.0, 0.05, Some(&key)).unwrap();
                        let (w, s, b) = mlx_rt::quantize(&plain.astype(dtype).unwrap(), eight).unwrap();
                        (w, s, b.unwrap())
                    };
                    let (first_gate, first_up, opened) = (single(INNER, 61), single(INNER, 62), single(1, 63));
                    let of =
                        |(w, s, b): &(Array, Array, Array)| stacked::Stack::single(w, s, b, eight).unwrap().unwrap();
                    let opened = stacked::Stack::rows(&opened.0, &opened.1, &opened.2, eight).unwrap().unwrap();
                    let router = single(8, 64);
                    let router = stacked::Stack::rows(&router.0, &router.1, &router.2, eight).unwrap().unwrap();
                    let with = signs(gate_s).unwrap();
                    let (.., turned) =
                        stacked::first_turned(&x, &router, &opened, &of(&first_gate), &of(&first_up), with).unwrap();
                    let same = apart(&ours, &turned);
                    assert!(
                        same == 0.0,
                        "{bits} bits, {dtype:?}, {tokens} tokens: the first kernel's rotation {same} apart"
                    );

                    let gated = gate.products(&chosen, &rotated, 2, dtype).unwrap();
                    let raised = up.products(&chosen, &rotated, 2, dtype).unwrap();
                    let want = gated.mul(&gated.sigmoid().unwrap()).unwrap().mul(&raised).unwrap();
                    let inner = gate_up(&rotated, &picks, gate_s, up_s).unwrap();
                    assert_eq!(inner.shape(), [tokens * 2, INNER]);
                    let same = apart(&want, &inner);
                    assert!(same <= most, "{bits} bits, {dtype:?}, {tokens} tokens: gate and up {same} apart");

                    let turned = down.rotation().apply(&inner).unwrap();
                    let want = down.products(&chosen, &turned, 1, dtype).unwrap();
                    let want = want.reshape(&[tokens, 2, HIDDEN]).unwrap();
                    let want = want.mul(&weights.expand_dims(-1).unwrap()).unwrap().sum(Some(-2), false).unwrap();
                    let got = down_sum(&turned, &picks, &weights, down_s).unwrap();
                    assert_eq!(got.shape(), [tokens, HIDDEN]);
                    let same = apart(&want, &got);
                    assert!(same <= most, "{bits} bits, {dtype:?}, {tokens} tokens: down {same} apart");

                    // with the shared expert: what the packed stacks' kernel adds to that sum
                    let scheme = Quantization::Affine { group_size: 64, bits: 4 };
                    let plain = random::normal(&[HIDDEN, INNER], Dtype::Float32, 0.0, 0.05, Some(&key)).unwrap();
                    let (sw, ss, sb) = mlx_rt::quantize(&plain.astype(dtype).unwrap(), scheme).unwrap();
                    let shared = stacked::Stack::single(&sw, &ss, &sb.unwrap(), scheme).unwrap().unwrap();
                    assert!(adds(down_s, &shared, dtype));
                    let started = random::normal(&[tokens, INNER], Dtype::Float32, 0.0, 1.0, Some(&key)).unwrap();
                    let started = started.astype(dtype).unwrap();
                    let opened: Vec<f32> = (0..tokens).map(|token| 0.8 * token as f32 - 0.5).collect();
                    let opened = Array::from_slice(&opened, &[tokens, 1]).unwrap().astype(dtype).unwrap();
                    let want = stacked::down_gated(&started, &opened, Some(&got), &shared).unwrap();
                    let all = down_all(&turned, &picks, &weights, down_s, &started, &opened, &shared).unwrap();
                    assert_eq!(all.shape(), [tokens, HIDDEN]);
                    let same = apart(&want, &all);
                    assert!(
                        same == 0.0,
                        "{bits} bits, {dtype:?}, {tokens} tokens: with the shared expert {same} apart"
                    );
                }
            }
        }
    }

    /// One matrix, outputs that are no multiple of 8 and inputs a thread's share of which is not
    /// a part of one tile are left to the other paths.
    #[test]
    fn stacks_the_kernels_do_not_take() {
        let key = random::key(9).unwrap();
        let lut = random::normal(&[4096, 2], Dtype::Float32, 0.0, 1.0, Some(&key)).unwrap();
        let lut = lut.astype(Dtype::Float16).unwrap();
        assert!(Stack::of(&codes(8, 256, 3, 1, &lut)).unwrap().is_some());
        assert!(Stack::of(&codes(12, 256, 3, 2, &lut)).unwrap().is_none());
        assert!(Stack::of(&codes(8, 768, 3, 3, &lut)).unwrap().is_none());
    }
}
