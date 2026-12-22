//! Three Metal kernels for a hyper-connection (the streams of the hyper state mixed into the one
//! stream a branch reads, and the branch's output added back to every stream), run through
//! [`MetalKernel`]. Each computes what a chain of plain operations computes, bit for bit, in one
//! pass over the state instead of one pass per operation.
//!
//! With `S` streams of width `d`, the state `H` is `[T, S * d]`:
//!
//! - [`norm`]: `N = H * rsqrt(mean(H^2 per stream) + eps) * scale`, computed in float32 and
//!   rounded once to the element type; `scale` is one plus the stored weight, float32.
//! - [`add_norm`]: `H' = H + b[:, None, :] * g[:, :, None]` in the element type (a branch's
//!   output `b`, `[T, d]`, added back with a weight per stream `g`, `[T, S]`), then the norm of
//!   `H'` with the next connection's scale, in one pass; returns both.
//! - [`mix`]: `x = mean over streams of sigmoid(U) * N`, `[T, d]`, in the element type.
//!
//! The kernels add in the order of MLX's reductions (`row_reduce_simple` and `row_reduce_looped`
//! for the sum of squares, `col_reduce_small` for the sum over streams; `reduce_row.h` and
//! `reduce_col.h` of MLX, MIT license, Copyright Apple Inc.) and round where the plain operations
//! round, with floating-point contraction off: the tests compare them with the plain operations
//! bit for bit.
use std::sync::OnceLock;

use mlx_rt::fast::{KernelSource, Launch, MetalKernel, TemplateArg};
use mlx_rt::{Array, Error, Result};

/// The grouped norm, with or without the add-back in front (`LOAD`).
///
/// One threadgroup of `TG` threads per group of `G` values. A thread reads 4 consecutive values
/// every `TG * 4`, squares each in float32 and adds it to its sum, first value first; the sums
/// are added by `simd_sum` within a simdgroup and then across simdgroups: what MLX's row
/// reductions do for a row of `G` values with a threadgroup of `TG`.
const NORM: &str = r#"
    #pragma METAL fp contract(off)
    constexpr int R = 4;
    constexpr int STEP = TG * R;
    constexpr int FULL = G / STEP;
    constexpr int REST = G - FULL * STEP;
    threadgroup float shared[32];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const size_t base = size_t(row) * G;
    const size_t scale_base = size_t(row % NG) * G;
    const int first = tid * R;
    SETUP
    float kept[(FULL + 1) * R];
    float acc = 0;
    for (int blk = 0; blk < FULL; blk++) {
        for (int i = 0; i < R; i++) {
            const size_t at = blk * STEP + first + i;
            LOAD
            kept[blk * R + i] = a;
            const float sq = a * a;
            acc = sq + acc;
        }
    }
    for (int i = 0; i < R && first + i < REST; i++) {
        const size_t at = FULL * STEP + first + i;
        LOAD
        kept[FULL * R + i] = a;
        const float sq = a * a;
        acc = sq + acc;
    }
    acc = simd_sum(acc);
    if (TG > 32) {
        if (lane == 0) {
            shared[sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float part = lane < (TG / 32) ? shared[lane] : 0.0f;
        acc = simd_sum(part);
    }
    const float mean = acc * inv_width[0];
    const float r = metal::precise::rsqrt(mean + eps[0]);
    for (int blk = 0; blk < FULL; blk++) {
        for (int i = 0; i < R; i++) {
            const size_t at = blk * STEP + first + i;
            float y = kept[blk * R + i] * r;
            y = y * scale[scale_base + at];
            out[base + at] = static_cast<T>(y);
        }
    }
    for (int i = 0; i < R && first + i < REST; i++) {
        const size_t at = FULL * STEP + first + i;
        float y = kept[FULL * R + i] * r;
        y = y * scale[scale_base + at];
        out[base + at] = static_cast<T>(y);
    }
"#;

/// `LOAD` of the plain norm.
const LOAD_PLAIN: &str = "const float a = static_cast<float>(x[base + at]);";

/// `LOAD` of the add-back: the product and the sum each rounded to the element type, as the
/// plain multiplication and addition round them; the sum is also the new state.
const LOAD_ADD: &str = r#"
            const T injected = b[branch_base + at] * gate;
            const T sum = h[base + at] + injected;
            state[base + at] = sum;
            const float a = static_cast<float>(sum);
"#;
const SETUP_ADD: &str = "const size_t branch_base = size_t(row / NG) * G; const T gate = g[row];";

/// One thread per 4 columns of one position: `sigmoid(u) * n` in the element type for each
/// stream, added from the first stream on, times `1 / S` (exact for a power of two).
const MIX: &str = r#"
    #pragma METAL fp contract(off)
    constexpr int R = 4;
    const size_t column = size_t(thread_position_in_grid.x) * R;
    const size_t position = thread_position_in_grid.y;
    const size_t base = position * S * D + column;
    const T zero = static_cast<T>(0);
    for (int i = 0; i < R; i++) {
        T total = zero;
        for (int s = 0; s < S; s++) {
            const T x = u[base + s * D + i];
            auto e = 1 / (1 + metal::precise::exp(metal::abs(x)));
            const T gate = (x < 0) ? e : 1 - e;
            const T product = gate * n[base + s * D + i];
            // MLX gives each stream's row to a thread of its own, which adds it to a zero before
            // the rows are added: a product of -0 counts as +0
            const T term = product + zero;
            total = s == 0 ? term : term + total;
        }
        out[position * D + column + i] = total * static_cast<T>(1.0f / S);
    }
"#;

struct Kernels {
    norm: MetalKernel,
    add_norm: MetalKernel,
    mix: MetalKernel,
}

fn kernels() -> Result<&'static Kernels> {
    static KERNELS: OnceLock<Kernels> = OnceLock::new();
    if let Some(kernels) = KERNELS.get() {
        return Ok(kernels);
    }
    let plain = NORM.replace("SETUP", "").replace("LOAD", LOAD_PLAIN);
    let adding = NORM.replace("SETUP", SETUP_ADD).replace("LOAD", LOAD_ADD);
    let made = Kernels {
        norm: MetalKernel::new(&KernelSource::new("hc_norm", &["x", "scale", "eps", "inv_width"], &["out"], &plain))?,
        add_norm: MetalKernel::new(&KernelSource::new(
            "hc_add_norm",
            &["h", "b", "g", "scale", "eps", "inv_width"],
            &["state", "out"],
            &adding,
        ))?,
        mix: MetalKernel::new(&KernelSource::new("hc_mix", &["u", "n"], &["out"], MIX))?,
    };
    Ok(KERNELS.get_or_init(|| made))
}

/// The threads MLX gives a row of `width` values in a row reduction
/// (`threadgroup_size_from_row_size`).
fn threads(width: i32) -> i32 {
    match width {
        ..=512 => 32,
        513..=1024 => 128,
        _ => (((width + 3) / 4 + 31) / 32 * 32).min(1024),
    }
}

/// Whether the kernels take `streams` streams of `width` values: streams read 4 values at a
/// time, longer than the 64 values under which MLX reduces a row another way, and short enough
/// for a thread to keep what it read; 2, 4 or 8 of them: a power of two, whose mean is an exact
/// product, and more than one, since MLX reduces an axis of one element another way.
pub fn fits(width: i32, streams: i32) -> bool {
    width % 4 == 0 && width > 64 && width <= 4096 && matches!(streams, 2 | 4 | 8)
}

/// What a norm is computed with: `scale`, float32 of `streams * width` values (one plus the
/// stored weight), and `eps` and `1 / width` as float32 arrays of one value.
pub struct Scale<'a> {
    pub scale: &'a Array,
    pub eps: &'a Array,
    pub inv_width: &'a Array,
    pub streams: i32,
    pub width: i32,
}

fn template(scale: &Scale<'_>, tg: i32, dtype: mlx_rt::Dtype) -> [(&'static str, TemplateArg); 4] {
    [
        ("T", TemplateArg::Dtype(dtype)),
        ("G", TemplateArg::Int(scale.width)),
        ("NG", TemplateArg::Int(scale.streams)),
        ("TG", TemplateArg::Int(tg)),
    ]
}

/// The state `x`, `[T, streams * width]`, normalized stream by stream, in its element type.
pub fn norm(x: &Array, scale: &Scale<'_>) -> Result<Array> {
    let dtype = x.dtype().ok_or_else(|| Error::new("hc_norm: no element type"))?;
    let shape = x.shape();
    let tg = threads(scale.width);
    let template = template(scale, tg, dtype);
    let grid = [tg, x.len() as i32 / scale.width, 1];
    let launch =
        Launch { grid, threadgroup: [tg, 1, 1], outputs: &[(&shape, dtype)], template: &template, init_value: None };
    let mut out = kernels()?.norm.call(&[x, scale.scale, scale.eps, scale.inv_width], &launch)?;
    out.pop().ok_or_else(|| Error::new("hc_norm: no output"))
}

/// `(H', norm(H'))` for `H' = h + b * g`: `h` is `[T, streams * width]`, `b` `[T, width]` and
/// `g` `[T, streams]`, all of one element type.
pub fn add_norm(h: &Array, b: &Array, g: &Array, scale: &Scale<'_>) -> Result<(Array, Array)> {
    let dtype = h.dtype().ok_or_else(|| Error::new("hc_add_norm: no element type"))?;
    let shape = h.shape();
    let tg = threads(scale.width);
    let template = template(scale, tg, dtype);
    let grid = [tg, h.len() as i32 / scale.width, 1];
    let launch = Launch {
        grid,
        threadgroup: [tg, 1, 1],
        outputs: &[(&shape, dtype), (&shape, dtype)],
        template: &template,
        init_value: None,
    };
    let mut out = kernels()?.add_norm.call(&[h, b, g, scale.scale, scale.eps, scale.inv_width], &launch)?.into_iter();
    match (out.next(), out.next()) {
        (Some(state), Some(normed)) => Ok((state, normed)),
        _ => Err(Error::new("hc_add_norm: fewer than two outputs")),
    }
}

/// The mean over the streams of `sigmoid(u) * n`: `u` and `n` are `[T, streams * width]` of one
/// element type, the result `[T, width]`.
pub fn mix(u: &Array, n: &Array, streams: i32, width: i32) -> Result<Array> {
    let dtype = u.dtype().ok_or_else(|| Error::new("hc_mix: no element type"))?;
    let positions = u.len() as i32 / (streams * width);
    let mut shape = u.shape();
    *shape.last_mut().ok_or_else(|| Error::new("hc_mix: a scalar"))? = width;
    let launch = Launch {
        grid: [width / 4, positions, 1],
        threadgroup: [(width / 4).min(256), 1, 1],
        outputs: &[(&shape, dtype)],
        template: &[("T", TemplateArg::Dtype(dtype)), ("D", TemplateArg::Int(width)), ("S", TemplateArg::Int(streams))],
        init_value: None,
    };
    let mut out = kernels()?.mix.call(&[u, n], &launch)?;
    out.pop().ok_or_else(|| Error::new("hc_mix: no output"))
}

/// Two kernels for what a hyper-connection computes between its norm and its branch, for a step
/// of a few positions: the down and inject projections with their activations in one, the up
/// projection with the mix in the other. With plain operations that is three packed products,
/// two activations and the mix: six pieces of work for the device.
///
/// A product is the one MLX computes for one row with an affine-packed matrix (`qmv_fast_impl`
/// and `qmv_impl` in `quantized.h` of MLX, MIT license, Copyright Apple Inc.; the pieces are
/// those of [`super::experts_kernel`]), and the activations and the mix round where the plain
/// operations round: for one position the values are those of the plain operations bit for
/// bit. Every position of several is computed as one alone is, where MLX takes another kernel
/// for several rows, whose sums run in another order.
pub mod projected {
    use mlx_rt::{Dtype, Linear, Quantization};

    use super::super::experts_kernel::{DOT, LOAD_X, ROW};
    use super::*;

    /// The activations, each operation rounded to the element type.
    const HELPERS: &str = r#"
template <typename T>
inline T qwen4_hc_sigmoid(T x) {
    #pragma METAL fp contract(off)
    auto e = 1 / (1 + metal::precise::exp(metal::abs(x)));
    const T gate = (x < 0) ? e : 1 - e;
    return gate;
}

// silu(v / streams)
template <typename T>
inline T qwen4_hc_low(T v, T streams) {
    #pragma METAL fp contract(off)
    const T q = v / streams;
    const T gate = qwen4_hc_sigmoid(q);
    return q * gate;
}

// 2 * sigmoid(v / streams)
template <typename T>
inline T qwen4_hc_back(T v, T streams) {
    #pragma METAL fp contract(off)
    const T q = v / streams;
    const T gate = qwen4_hc_sigmoid(q);
    return gate * static_cast<T>(2.0f);
}

// sigmoid(u) * n
template <typename T>
inline T qwen4_hc_gated(T u, T n) {
    #pragma METAL fp contract(off)
    const T gate = qwen4_hc_sigmoid(u);
    return gate * n;
}
"#;

    /// A threadgroup is two groups of 32 threads, each computing 4 outputs of the down
    /// projection; the threadgroup after the last of them computes the inject projection's
    /// outputs, one for each of 4 streams, with its first group.
    const PROJECT_HEAD: &str = r#"
    constexpr int VALUES = ((BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS)) * 2;
    constexpr int BLOCK = VALUES * 32;
    const uint lane = thread_index_in_simdgroup;
    const int token = threadgroup_position_in_grid.x;
    const bool injecting = threadgroup_position_in_grid.y == N / 8;
    if (injecting && simdgroup_index_in_threadgroup != 0) {
        return;
    }
    const int first = injecting ? 0 : threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
    const int row_bytes = K * BITS / 8;
    const int row_groups = K / GS;
    const device uint8_t* ws =
        (const device uint8_t*)(injecting ? iw : dw) + size_t(first) * row_bytes + lane * (VALUES * BITS / 8);
    const device T* scales = (injecting ? isc : dsc) + first * row_groups + lane / (GS / VALUES);
    const device T* biases = (injecting ? ibi : dbi) + first * row_groups + lane / (GS / VALUES);
    const device T* xs = n + size_t(token) * K + lane * VALUES;
    float x_thread[VALUES];
    float result[4] = {0};
    for (int k = 0; k < K; k += BLOCK) {
        float sum = 0;
"#;

    const PROJECT_TAIL: &str = r#"
            result[r] += scale * accum + sum * bias;
        }
        ws += BLOCK * BITS / 8;
        scales += BLOCK / GS;
        biases += BLOCK / GS;
        xs += BLOCK;
    }
    const T streams = static_cast<T>(float(S));
    for (int r = 0; r < 4; r++) {
        result[r] = simd_sum(result[r]);
        if (lane == 0) {
            const T value = static_cast<T>(result[r]);
            if (injecting) {
                back[size_t(token) * S + r] = qwen4_hc_back(value, streams);
            } else {
                low[size_t(token) * N + first + r] = qwen4_hc_low(value, streams);
            }
        }
    }
"#;

    /// A threadgroup is `S` groups of 32 threads, one per stream, each computing its stream's
    /// gates of 4 columns from the up projection and their products with the normalized state;
    /// the first group then adds the streams' products from the first stream on.
    const GATES_HEAD: &str = r#"
    constexpr int VALUES = ((BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS)) * PACKS;
    constexpr int BLOCK = VALUES * 32;
    threadgroup float terms[S * 4];
    const uint lane = thread_index_in_simdgroup;
    const uint stream = simdgroup_index_in_threadgroup;
    const int token = threadgroup_position_in_grid.x;
    const int column = threadgroup_position_in_grid.y * 4;
    const int first = stream * D + column;
    const int row_bytes = K * BITS / 8;
    const int row_groups = K / GS;
    const device uint8_t* ws = (const device uint8_t*)uw + size_t(first) * row_bytes + lane * (VALUES * BITS / 8);
    const device T* scales = usc + first * row_groups + lane / (GS / VALUES);
    const device T* biases = ubi + first * row_groups + lane / (GS / VALUES);
    const device T* xs = low + size_t(token) * K + lane * VALUES;
    float x_thread[VALUES];
    float result[4] = {0};
    for (int k = 0; k < K; k += BLOCK) {
        float sum = 0;
"#;

    const GATES_TAIL: &str = r#"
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
            const T gates = static_cast<T>(result[r]);
            terms[stream * 4 + r] = static_cast<float>(qwen4_hc_gated(gates, n[size_t(token) * S * D + first + r]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (stream == 0 && lane == 0) {
        const T zero = static_cast<T>(0);
        for (int r = 0; r < 4; r++) {
            T total = zero;
            for (int s = 0; s < S; s++) {
                // a product of -0 counts as +0: each stream's row is first added to a zero
                const T term = static_cast<T>(terms[s * 4 + r]) + zero;
                total = s == 0 ? term : term + total;
            }
            out[size_t(token) * D + column + r] = total * static_cast<T>(1.0f / S);
        }
    }
"#;

    struct Kernels {
        project: MetalKernel,
        gates: MetalKernel,
    }

    fn kernels() -> Result<&'static Kernels> {
        static KERNELS: OnceLock<std::result::Result<Kernels, Error>> = OnceLock::new();
        let made = KERNELS.get_or_init(|| {
            let project = [PROJECT_HEAD, LOAD_X, ROW, DOT, PROJECT_TAIL].concat();
            let gates = [GATES_HEAD, LOAD_X, ROW, DOT, GATES_TAIL].concat();
            Ok(Kernels {
                project: MetalKernel::new(&KernelSource {
                    header: HELPERS,
                    ..KernelSource::new(
                        "qwen4_hc_project",
                        &["n", "dw", "dsc", "dbi", "iw", "isc", "ibi"],
                        &["low", "back"],
                        &project,
                    )
                })?,
                gates: MetalKernel::new(&KernelSource {
                    header: HELPERS,
                    ..KernelSource::new("qwen4_hc_gates_mix", &["low", "n", "uw", "usc", "ubi"], &["out"], &gates)
                })?,
            })
        });
        made.as_ref().map_err(Clone::clone)
    }

    /// How many forms of the two kernels were asked for so far.
    pub fn compilations() -> usize {
        kernels().map_or(0, |kernels| kernels.project.compilations() + kernels.gates.compilations())
    }

    /// A packed matrix as the kernels read it.
    #[derive(Clone)]
    struct Packed {
        weight: Array,
        scales: Array,
        biases: Array,
        outputs: i32,
        inputs: i32,
        group_size: i32,
        bits: i32,
        dtype: Dtype,
    }

    impl Packed {
        /// The matrix of `linear`, if it is packed with scales and biases of one floating-point
        /// element type, in a width the kernels read.
        fn of(linear: &Linear) -> Option<Packed> {
            let (weight, scales, Some(biases)) = linear.packed()? else { return None };
            let Some(Quantization::Affine { group_size, bits }) = linear.quantization() else { return None };
            let [outputs, words] = weight.shape()[..] else { return None };
            let dtype =
                scales.dtype().filter(|dtype| matches!(dtype, Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32))?;
            if !matches!(bits, 3 | 4 | 5 | 6 | 8) || group_size <= 0 || outputs <= 0 {
                return None;
            }
            let inputs = words * 32 / bits;
            let groups = [outputs, inputs / group_size];
            let fitting = weight.dtype() == Some(Dtype::Uint32)
                && inputs * bits == words * 32
                && inputs % group_size == 0
                && scales.shape() == groups
                && biases.shape() == groups
                && biases.dtype() == Some(dtype);
            fitting.then(|| Packed {
                weight: weight.clone(),
                scales: scales.clone(),
                biases: biases.clone(),
                outputs,
                inputs,
                group_size,
                bits,
                dtype,
            })
        }

        /// How many of the packs MLX's kernel for one row gives a thread of this matrix: 2 where
        /// the inputs fill its blocks of two packs a thread, 1 where they fill those of one, and
        /// none where MLX takes a kernel the pieces here do not follow.
        fn packs(&self) -> Option<i32> {
            let pack = match self.bits {
                3 | 5 => 8,
                6 => 4,
                bits => 32 / bits,
            };
            if self.inputs == 128 || self.inputs == 64 {
                return None;
            }
            [2, 1].into_iter().find(|packs| {
                let values = pack * packs;
                self.inputs % (values * 32) == 0 && self.group_size % values == 0
            })
        }
    }

    /// The projections of one hyper-connection as the kernels read them.
    #[derive(Clone)]
    pub struct Projections {
        down: Packed,
        inject: Packed,
        up: Packed,
        up_packs: i32,
        streams: i32,
        width: i32,
    }

    impl Projections {
        /// The projections `down`, `inject` and `up` of a connection of `streams` streams of
        /// `width` values, if the kernels compute them: the three packed with scales and
        /// biases, the down and inject projections alike and by blocks MLX's fast kernel for
        /// one row takes whole, one inject output for each of 4 streams, and streams the mix
        /// takes ([`fits`](super::fits)).
        pub fn of(down: &Linear, inject: &Linear, up: &Linear, streams: i32, width: i32) -> Option<Projections> {
            let (down, inject, up) = (Packed::of(down)?, Packed::of(inject)?, Packed::of(up)?);
            let up_packs = up.packs()?;
            let fitting = super::fits(width, streams)
                && streams == 4
                && down.inputs == streams * width
                && down.outputs % 8 == 0
                && down.packs() == Some(2)
                && (inject.inputs, inject.outputs) == (down.inputs, streams)
                && (inject.bits, inject.group_size) == (down.bits, down.group_size)
                && (up.inputs, up.outputs) == (down.outputs, streams * width)
                && down.dtype == inject.dtype
                && down.dtype == up.dtype;
            fitting.then_some(Projections { down, inject, up, up_packs, streams, width })
        }

        /// The element type the kernels compute in: that of the scales.
        pub fn dtype(&self) -> Dtype {
            self.down.dtype
        }
    }

    /// From the normalized state `normed`, `[tokens, streams * width]` ([`norm`](super::norm)):
    /// `silu(down(normed) / streams)`, `[tokens, low rank]`, and `2 * sigmoid(inject(normed) /
    /// streams)`, `[tokens, streams]`, in the element type of `normed`, which is the
    /// projections'.
    pub fn project(normed: &Array, of: &Projections) -> Result<(Array, Array)> {
        let dtype = normed.dtype().ok_or_else(|| Error::new("hc_project: no element type"))?;
        let [tokens, wide] = normed.shape()[..] else {
            return Err(Error::new("hc_project: the state is [tokens, streams * width]"));
        };
        if dtype != of.dtype() || wide != of.down.inputs || tokens == 0 {
            return Err(Error::new(format!("hc_project: a state {:?} of {dtype:?}", normed.shape())));
        }
        let rank = of.down.outputs;
        let launch = Launch {
            grid: [32 * tokens, 2 * (rank / 8 + 1), 1],
            threadgroup: [32, 2, 1],
            outputs: &[(&[tokens, rank], dtype), (&[tokens, of.streams], dtype)],
            template: &[
                ("T", TemplateArg::Dtype(dtype)),
                ("GS", TemplateArg::Int(of.down.group_size)),
                ("BITS", TemplateArg::Int(of.down.bits)),
                ("K", TemplateArg::Int(wide)),
                ("N", TemplateArg::Int(rank)),
                ("S", TemplateArg::Int(of.streams)),
            ],
            init_value: None,
        };
        let (down, inject) = (&of.down, &of.inject);
        let inputs = [normed, &down.weight, &down.scales, &down.biases, &inject.weight, &inject.scales, &inject.biases];
        let mut out = kernels()?.project.call(&inputs, &launch)?.into_iter();
        match (out.next(), out.next()) {
            (Some(low), Some(back)) => Ok((low, back)),
            _ => Err(Error::new("hc_project: fewer than two outputs")),
        }
    }

    /// The stream a branch reads, `[tokens, width]`: the mean over the streams of
    /// `sigmoid(up(low)) * normed`, for `low` as [`project`] gives it.
    pub fn gates_mix(low: &Array, normed: &Array, of: &Projections) -> Result<Array> {
        let dtype = normed.dtype().ok_or_else(|| Error::new("hc_gates_mix: no element type"))?;
        let [tokens, wide] = normed.shape()[..] else {
            return Err(Error::new("hc_gates_mix: the state is [tokens, streams * width]"));
        };
        let fitting = dtype == of.dtype()
            && low.dtype() == Some(dtype)
            && wide == of.up.outputs
            && low.shape() == [tokens, of.up.inputs]
            && tokens > 0;
        if !fitting {
            return Err(Error::new(format!(
                "hc_gates_mix: a state {:?} of {dtype:?}, gates from {:?} of {:?}",
                normed.shape(),
                low.shape(),
                low.dtype()
            )));
        }
        let launch = Launch {
            grid: [32 * tokens, of.streams * (of.width / 4), 1],
            threadgroup: [32, of.streams, 1],
            outputs: &[(&[tokens, of.width], dtype)],
            template: &[
                ("T", TemplateArg::Dtype(dtype)),
                ("GS", TemplateArg::Int(of.up.group_size)),
                ("BITS", TemplateArg::Int(of.up.bits)),
                ("K", TemplateArg::Int(of.up.inputs)),
                ("D", TemplateArg::Int(of.width)),
                ("S", TemplateArg::Int(of.streams)),
                ("PACKS", TemplateArg::Int(of.up_packs)),
            ],
            init_value: None,
        };
        let up = &of.up;
        let mut out = kernels()?.gates.call(&[low, normed, &up.weight, &up.scales, &up.biases], &launch)?;
        out.pop().ok_or_else(|| Error::new("hc_gates_mix: no output"))
    }
}
