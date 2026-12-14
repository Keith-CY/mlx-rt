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
