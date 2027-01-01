//! Three Metal kernels for the picked experts of a decoding step whose stacks are in trellis
//! codes ([`mlx_rt::trellis`]): the rotation of a layer's input, the gate and up products of
//! every (token, expert) pair with their activation, and the down products with the sum over a
//! token's experts by their weights. They are to codes what [`stacked`](super::experts_kernel)'s
//! kernels are to packed stacks, and no weight is written to memory.
//!
//! With [`Trellis::products`] a layer's picked experts are some fifteen pieces of work: each
//! rotation four, three products, an activation, and a product and a sum over the experts. Here
//! they are four. The products are also cut finer. A thread of `Trellis::products` computes a
//! whole output, every step of every tile of its row one after the other; here 32 threads share
//! four outputs, each reading one 32nd of each row from the bit its first step begins at, which
//! the format lets it read without the steps before, and the group adds what its threads summed.
//!
//! The values are those of the plain operations to the rounding of float32 sums added in another
//! order: a product is added a 32nd of a row at a time and not a tile at a time, and the rotation
//! adds the 256 terms of an output one after another where MLX's transform adds them in stages.
//! Both are rounded to the element type where the plain operations round.
use std::sync::OnceLock;

use mlx_rt::fast::{KernelSource, Launch, MetalKernel, TemplateArg};
use mlx_rt::trellis::Trellis;
use mlx_rt::{Array, Dtype, Error, Result, Rotation};

use super::experts_kernel::stacked::HELPERS;
use super::moe_kernel;

/// The inputs a tile of the codes has, and a block of their rotation.
const TILE: i32 = 256;

/// The sum, over `count` steps of a tile from its step `from`, of the table's two values for the
/// step's state times the step's two inputs, `x` being the first of them. The code is read in
/// order through 64 bits, refilled a word at a time, the first word again after the last.
const PART: &str = r#"
template <typename T, int BITS, typename L>
inline float qwen4_coded_part(const device uint32_t* code, const device L* lut, const device T* x, uint from, uint count) {
    const uint bit = from * (2 * BITS);
    const uint shift = bit % 32;
    uint next = bit / 32;
    ulong buffer = ulong(code[next]) >> shift;
    uint held = 32 - shift;
    next = next + 1 == 8 * BITS ? 0 : next + 1;
    float even = 0;
    float odd = 0;
    for (uint step = 0; step < count; step++) {
        if (held <= 32) {
            buffer |= ulong(code[next]) << held;
            held += 32;
            next = next + 1 == 8 * BITS ? 0 : next + 1;
        }
        const uint state = uint(buffer) & 4095;
        buffer >>= 2 * BITS;
        held -= 2 * BITS;
        even += float(lut[2 * state]) * float(x[2 * step]);
        odd += float(lut[2 * state + 1]) * float(x[2 * step + 1]);
    }
    return even + odd;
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
    const uint from = ((lane * SPAN) % 256) / 2;
    const size_t row = size_t(picks[pair]) * N + first;
    const device T* xs = x + size_t(pair / PER) * K + lane * SPAN;
    float gate[4];
    float up[4];
    for (int r = 0; r < 4; r++) {
        const size_t at = (row + r) * (K / 256) + tile;
        gate[r] = float(gs[at]) * qwen4_coded_part<T, BITS>(gw + at * (8 * BITS), lut, xs, from, SPAN / 2);
        up[r] = float(us[at]) * qwen4_coded_part<T, BITS>(uw + at * (8 * BITS), lut, xs, from, SPAN / 2);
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
/// times its weight, from the first expert on, as [`moe_kernel::weighted_sum`] adds them.
const DOWN: &str = r#"
    constexpr int SPAN = K / 32;
    threadgroup float terms[PER * 4];
    const uint lane = thread_index_in_simdgroup;
    const uint slot = simdgroup_index_in_threadgroup;
    const int token = threadgroup_position_in_grid.x;
    const int first = threadgroup_position_in_grid.y * 4;
    const int pair = token * PER + slot;
    const uint tile = (lane * SPAN) / 256;
    const uint from = ((lane * SPAN) % 256) / 2;
    const size_t row = size_t(picks[pair]) * N + first;
    const device T* xs = x + size_t(pair) * K + lane * SPAN;
    float result[4];
    for (int r = 0; r < 4; r++) {
        const size_t at = (row + r) * (K / 256) + tile;
        result[r] = float(ds[at]) * qwen4_coded_part<T, BITS>(dw + at * (8 * BITS), lut, xs, from, SPAN / 2);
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

struct Kernels {
    rotate: MetalKernel,
    gate_up: MetalKernel,
    down: MetalKernel,
}

fn kernels() -> Result<&'static Kernels> {
    static KERNELS: OnceLock<std::result::Result<Kernels, Error>> = OnceLock::new();
    let made = KERNELS.get_or_init(|| {
        let header = [HELPERS, PART].concat();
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
                    DOWN,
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
        ],
        init_value: None,
    };
    let picks = pairs(picks, tokens, per)?;
    let weights = weights.reshape(&[tokens * per])?;
    let mut out = kernels()?.down.call(&[x, &picks, &weights, &down.words, &down.scales, &down.lut], &launch)?;
    out.pop().ok_or_else(|| Error::new("experts in codes, down: no output"))
}

#[cfg(test)]
mod tests {
    use mlx_rt::random;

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
                    let same = apart(&rotated, &rotate(&x, gate_s).unwrap());
                    assert!(same <= most, "{bits} bits, {dtype:?}, {tokens} tokens: the rotation {same} apart");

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
