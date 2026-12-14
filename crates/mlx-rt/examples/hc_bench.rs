//! Three kernels for a hyper-connection (several residual streams mixed into one branch input,
//! and the branch's output added back to every stream), against the plain operations they
//! replace: time, and whether the bits are the same.
//!
//! ```sh
//! cargo run --release -p mlx-rt --example hc_bench            # 4 streams of 2048, bfloat16
//! cargo run --release -p mlx-rt --example hc_bench -- 4 2048 check
//! ```
//!
//! With `S` streams of width `d`, the state `H` is `[T, S * d]`:
//!
//! - `hc_norm`: `N = H * rsqrt(mean(H^2 per stream) + eps) * scale`, computed in float32 and
//!   rounded once to the element type; `scale` is `1 + weight` in float32, `[S * d]`.
//! - `hc_add_norm`: `H' = H + b[:, None, :] * g[:, :, None]` in the element type (the add-back of
//!   a branch output `b` `[T, d]` with a gate per stream `g` `[T, S]`), then `hc_norm(H')`, in
//!   one pass; returns both.
//! - `hc_mix`: `x = mean over streams of sigmoid(U) * N`, `[T, d]`, in the element type.
//!
//! The kernels add in the order of MLX's reductions (`row_reduce_simple` and `row_reduce_looped`
//! for the sum of squares, `col_reduce_small` for the sum over streams; `reduce_row.h` and
//! `reduce_col.h` of MLX, MIT license, Copyright Apple Inc.) and round where the plain operations
//! round, so that the results can be compared bit for bit.
use std::time::Instant;

use mlx_rt::fast::{KernelSource, Launch, MetalKernel, TemplateArg};
use mlx_rt::{eval_all, random, Array, Compiled, Dtype, Error, Result};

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

impl Kernels {
    fn new() -> Result<Kernels> {
        let plain = NORM.replace("SETUP", "").replace("LOAD", LOAD_PLAIN);
        let adding = NORM.replace("SETUP", SETUP_ADD).replace("LOAD", LOAD_ADD);
        Ok(Kernels {
            norm: MetalKernel::new(&KernelSource::new(
                "hc_norm",
                &["x", "scale", "eps", "inv_width"],
                &["out"],
                &plain,
            ))?,
            add_norm: MetalKernel::new(&KernelSource::new(
                "hc_add_norm",
                &["h", "b", "g", "scale", "eps", "inv_width"],
                &["state", "out"],
                &adding,
            ))?,
            mix: MetalKernel::new(&KernelSource::new("hc_mix", &["u", "n"], &["out"], MIX))?,
        })
    }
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

/// What the kernels take: groups read 4 values at a time, longer than the 64 values under which
/// MLX reduces a row another way, and short enough for a thread to keep what it read.
fn fits(width: i32, streams: i32) -> bool {
    width % 4 == 0 && width > 64 && width <= 4096 && (1..=8).contains(&streams) && streams & (streams - 1) == 0
}

/// The norm's constants: `scale` `[S * d]` float32, `eps` and `1 / d` as float32 arrays of one.
struct Norm {
    scale: Array,
    eps: Array,
    inv_width: Array,
    streams: i32,
    width: i32,
}

impl Kernels {
    fn hc_norm(&self, x: &Array, norm: &Norm) -> Result<Array> {
        let dtype = x.dtype().ok_or_else(|| Error::new("hc_norm: no element type"))?;
        let shape = x.shape();
        let tg = threads(norm.width);
        let launch = Launch {
            grid: [tg, x.len() as i32 / norm.width, 1],
            threadgroup: [tg, 1, 1],
            outputs: &[(&shape, dtype)],
            template: &[
                ("T", TemplateArg::Dtype(dtype)),
                ("G", TemplateArg::Int(norm.width)),
                ("NG", TemplateArg::Int(norm.streams)),
                ("TG", TemplateArg::Int(tg)),
            ],
            init_value: None,
        };
        let mut out = self.norm.call(&[x, &norm.scale, &norm.eps, &norm.inv_width], &launch)?;
        out.pop().ok_or_else(|| Error::new("hc_norm: no output"))
    }

    /// `(H', norm(H'))` for `H' = h + b * g`.
    fn hc_add_norm(&self, h: &Array, b: &Array, g: &Array, norm: &Norm) -> Result<(Array, Array)> {
        let dtype = h.dtype().ok_or_else(|| Error::new("hc_add_norm: no element type"))?;
        let shape = h.shape();
        let tg = threads(norm.width);
        let launch = Launch {
            grid: [tg, h.len() as i32 / norm.width, 1],
            threadgroup: [tg, 1, 1],
            outputs: &[(&shape, dtype), (&shape, dtype)],
            template: &[
                ("T", TemplateArg::Dtype(dtype)),
                ("G", TemplateArg::Int(norm.width)),
                ("NG", TemplateArg::Int(norm.streams)),
                ("TG", TemplateArg::Int(tg)),
            ],
            init_value: None,
        };
        let mut out = self.add_norm.call(&[h, b, g, &norm.scale, &norm.eps, &norm.inv_width], &launch)?.into_iter();
        match (out.next(), out.next()) {
            (Some(state), Some(normed)) => Ok((state, normed)),
            _ => Err(Error::new("hc_add_norm: fewer than two outputs")),
        }
    }

    fn hc_mix(&self, u: &Array, n: &Array, streams: i32, width: i32) -> Result<Array> {
        let dtype = u.dtype().ok_or_else(|| Error::new("hc_mix: no element type"))?;
        let positions = u.len() as i32 / (streams * width);
        let mut shape = u.shape();
        *shape.last_mut().ok_or_else(|| Error::new("hc_mix: a scalar"))? = width;
        let launch = Launch {
            grid: [width / 4, positions, 1],
            threadgroup: [(width / 4).min(256), 1, 1],
            outputs: &[(&shape, dtype)],
            template: &[
                ("T", TemplateArg::Dtype(dtype)),
                ("D", TemplateArg::Int(width)),
                ("S", TemplateArg::Int(streams)),
            ],
            init_value: None,
        };
        let mut out = self.mix.call(&[u, n], &launch)?;
        out.pop().ok_or_else(|| Error::new("hc_mix: no output"))
    }
}

// The plain operations, as the public implementations of this layer write them.

fn plain_norm(x: &Array, scale: &Array, eps: &Array, streams: i32, width: i32) -> Result<Array> {
    let dtype = x.dtype().ok_or_else(|| Error::new("no element type"))?;
    let tokens = x.shape()[0];
    let y = x.astype(Dtype::Float32)?.reshape(&[tokens, streams, width])?;
    let r = y.square()?.mean(Some(-1), true)?.add(eps)?.rsqrt()?;
    y.mul(&r)?.mul(&scale.reshape(&[streams, width])?)?.reshape(&[tokens, streams * width])?.astype(dtype)
}

fn plain_add(h: &Array, b: &Array, g: &Array, streams: i32, width: i32) -> Result<Array> {
    let tokens = h.shape()[0];
    let injected = b.reshape(&[tokens, 1, width])?.mul(&g.reshape(&[tokens, streams, 1])?)?;
    h.add(&injected.reshape(&[tokens, streams * width])?)
}

fn plain_mix(u: &Array, n: &Array, streams: i32, width: i32) -> Result<Array> {
    let tokens = u.shape()[0];
    let gates = u.sigmoid()?.reshape(&[tokens, streams, width])?;
    gates.mul(&n.reshape(&[tokens, streams, width])?)?.mean(Some(-2), false)
}

fn normal(shape: &[i32], dtype: Dtype, scale: f32, seed: u64) -> Result<Array> {
    random::normal(shape, Dtype::Float32, 0.0, scale, Some(&random::key(seed)?))?.astype(dtype)
}

/// The number of elements whose bits differ (NaNs count as equal to themselves only by bits, and
/// there are none here: checked).
fn differing(a: &Array, b: &Array) -> Result<i64> {
    if a.shape() != b.shape() || a.dtype() != b.dtype() {
        return Err(Error::new(format!("{:?} {:?} against {:?} {:?}", a.shape(), a.dtype(), b.shape(), b.dtype())));
    }
    let (a, b) = (a.astype(Dtype::Float32)?, b.astype(Dtype::Float32)?);
    let nans = a.isnan()?.astype(Dtype::Int32)?.sum(None, false)?.item_i32()?;
    if nans > 0 {
        return Err(Error::new(format!("{nans} NaNs in a result")));
    }
    // 0.0 and -0.0 compare equal: compare the reciprocals' signs through 1 / x where x is zero
    let unequal = a.ne(&b)?.astype(Dtype::Int32)?.sum(None, false)?.item_i32()? as i64;
    let zero_signs = a
        .eq(&Array::scalar(0.0f32)?)?
        .logical_and(&a.reciprocal()?.ne(&b.reciprocal()?)?)?
        .astype(Dtype::Int32)?
        .sum(None, false)?
        .item_i32()? as i64;
    Ok(unequal + zero_signs)
}

struct Timing {
    min: f64,
    median: f64,
    max: f64,
}

/// The time of one instance in milliseconds: `build` makes the arrays of `repeats` instances,
/// evaluated together; the median, least and most of `rounds` evaluations after 3 unmeasured.
fn time(repeats: usize, rounds: usize, build: &dyn Fn() -> Result<Vec<Array>>) -> Result<Timing> {
    let run = || -> Result<f64> {
        let start = Instant::now();
        let mut arrays = Vec::new();
        for _ in 0..repeats {
            arrays.extend(build()?);
        }
        eval_all(&arrays.iter().collect::<Vec<_>>())?;
        Ok(start.elapsed().as_secs_f64() * 1e3 / repeats as f64)
    };
    for _ in 0..3 {
        run()?;
    }
    let mut times = (0..rounds).map(|_| run()).collect::<Result<Vec<_>>>()?;
    times.sort_by(f64::total_cmp);
    Ok(Timing { min: times[0], median: times[times.len() / 2], max: times[times.len() - 1] })
}

fn show(what: &str, tokens: i32, t: &Timing) {
    println!("{what:44} | {tokens:5} | {:9.4} | {:9.4} | {:9.4}", t.median, t.min, t.max);
}

struct Inputs {
    h: Array,
    b: Array,
    g: Array,
    u: Array,
    n: Array,
}

fn inputs(tokens: i32, streams: i32, width: i32, dtype: Dtype, kind: &str, seed: u64) -> Result<Inputs> {
    let wide = [tokens, streams * width];
    let magnitude = if kind == "large" { 40.0 } else { 1.0 };
    let mut made = Inputs {
        h: normal(&wide, dtype, magnitude, seed)?,
        b: normal(&[tokens, width], dtype, magnitude, seed + 1)?,
        g: normal(&[tokens, streams], dtype, 1.0, seed + 2)?,
        u: normal(&wide, dtype, 3.0 * magnitude, seed + 3)?,
        n: normal(&wide, dtype, 1.0, seed + 4)?,
    };
    if kind == "zeros" {
        // every third element zero, a whole stream of the state zero, some gates and branch
        // elements zero
        let sparse = |x: &Array, seed: u64| -> Result<Array> {
            let keep = random::uniform(&x.shape(), Dtype::Float32, 0.0, 1.0, Some(&random::key(seed)?))?
                .gt(&Array::scalar(0.33f32)?)?;
            x.mul(&keep.astype(dtype)?)
        };
        let streams_kept: Vec<f32> =
            (0..streams).flat_map(|s| vec![if s == 1 { 0.0 } else { 1.0 }; width as usize]).collect();
        let streams_kept = Array::from_f32(&streams_kept, &[1, streams * width])?.astype(dtype)?;
        made.h = sparse(&made.h, seed + 10)?.mul(&streams_kept)?;
        made.b = sparse(&made.b, seed + 11)?;
        made.g = sparse(&made.g, seed + 12)?;
        made.u = sparse(&made.u, seed + 13)?;
        made.n = sparse(&made.n, seed + 14)?;
    }
    if kind == "allzero" {
        made.h = Array::zeros(&wide, dtype)?;
        made.b = Array::zeros(&[tokens, width], dtype)?;
        made.u = Array::zeros(&wide, dtype)?;
        made.n = Array::zeros(&wide, dtype)?;
    }
    eval_all(&[&made.h, &made.b, &made.g, &made.u, &made.n])?;
    Ok(made)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let streams: i32 = args.first().and_then(|a| a.parse().ok()).unwrap_or(4);
    let width: i32 = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(2048);
    let only_check = args.get(2).is_some_and(|a| a == "check");
    if !fits(width, streams) {
        return Err(Error::new(format!("{streams} streams of {width}: not a shape the kernels take")));
    }
    let kernels = Kernels::new()?;
    let eps = Array::from_f32(&[1e-6], &[1])?;
    let inv_width = Array::from_f32(&[1.0 / width as f32], &[1])?;

    println!("# bits: elements that differ between the kernel and the plain operations");
    println!("kernel       | type     | positions | input   | differing | of");
    let mut wrong = 0i64;
    for dtype in [Dtype::Bfloat16, Dtype::Float16, Dtype::Float32] {
        // the weight as a checkpoint has it, centred at zero, and `1 + weight` in float32
        let weight = normal(&[streams * width], dtype, 0.05, 7)?;
        let scale = weight.astype(Dtype::Float32)?.add_scalar(1.0)?;
        let norm = Norm { scale: scale.clone(), eps: eps.clone(), inv_width: inv_width.clone(), streams, width };
        for tokens in [1, 2, 5, 8, 9, 33, 2048] {
            for kind in ["random", "large", "zeros", "allzero"] {
                let x = inputs(tokens, streams, width, dtype, kind, 1000 + tokens as u64)?;
                let name = format!("{dtype:?}");
                let total = (tokens * streams * width) as i64;
                let d = differing(&kernels.hc_norm(&x.h, &norm)?, &plain_norm(&x.h, &scale, &eps, streams, width)?)?;
                println!("hc_norm      | {name:8} | {tokens:9} | {kind:7} | {d:9} | {total}");
                wrong += d;
                let (state, normed) = kernels.hc_add_norm(&x.h, &x.b, &x.g, &norm)?;
                let plain_state = plain_add(&x.h, &x.b, &x.g, streams, width)?;
                let d = differing(&state, &plain_state)?
                    + differing(&normed, &plain_norm(&plain_state, &scale, &eps, streams, width)?)?;
                println!("hc_add_norm  | {name:8} | {tokens:9} | {kind:7} | {d:9} | {}", 2 * total);
                wrong += d;
                let d =
                    differing(&kernels.hc_mix(&x.u, &x.n, streams, width)?, &plain_mix(&x.u, &x.n, streams, width)?)?;
                println!("hc_mix       | {name:8} | {tokens:9} | {kind:7} | {d:9} | {}", tokens * width);
                if d > 0 {
                    let (k, p) = (kernels.hc_mix(&x.u, &x.n, streams, width)?, plain_mix(&x.u, &x.n, streams, width)?);
                    let (k, p) = (k.astype(Dtype::Float32)?.to_vec_f32()?, p.astype(Dtype::Float32)?.to_vec_f32()?);
                    let (u, n) = (x.u.astype(Dtype::Float32)?.to_vec_f32()?, x.n.astype(Dtype::Float32)?.to_vec_f32()?);
                    for (i, (a, b)) in
                        k.iter().zip(&p).enumerate().filter(|(_, (a, b))| a.to_bits() != b.to_bits()).take(4)
                    {
                        let (position, column) = (i / width as usize, i % width as usize);
                        let at = |s: usize| position * (streams * width) as usize + s * width as usize + column;
                        let streams_of = |v: &[f32]| (0..streams as usize).map(|s| v[at(s)]).collect::<Vec<_>>();
                        println!(
                            "  at {position},{column}: kernel {a:e} plain {b:e}; u {:?} n {:?}",
                            streams_of(&u),
                            streams_of(&n)
                        );
                    }
                }
                wrong += d;
            }
        }
    }
    println!("# differing elements in all: {wrong}");
    if only_check {
        return match wrong {
            0 => Ok(()),
            _ => Err(Error::new("the kernels and the plain operations differ")),
        };
    }

    let dtype = Dtype::Bfloat16;
    let weight = normal(&[streams * width], dtype, 0.05, 7)?;
    let scale = weight.astype(Dtype::Float32)?.add_scalar(1.0)?;
    scale.eval()?;
    let norm = Norm { scale: scale.clone(), eps: eps.clone(), inv_width: inv_width.clone(), streams, width };
    println!("# time of one instance, ms ({streams} streams of {width}, bfloat16)");
    println!("{:44} | {:5} | {:>9} | {:>9} | {:>9}", "what", "T", "median", "least", "most");
    for (tokens, repeats, rounds) in [(1, 81, 40), (2048, 4, 20)] {
        let x = inputs(tokens, streams, width, dtype, "random", 5)?;
        let (s, e) = (scale.clone(), eps.clone());
        let compiled_norm = Compiled::new(move |a| Ok(vec![plain_norm(&a[0], &s, &e, streams, width)?]))?;
        let compiled_add = Compiled::new(move |a| Ok(vec![plain_add(&a[0], &a[1], &a[2], streams, width)?]))?;
        let compiled_mix = Compiled::new(move |a| Ok(vec![plain_mix(&a[0], &a[1], streams, width)?]))?;
        let (s, e) = (scale.clone(), eps.clone());
        let compiled_add_norm = Compiled::new(move |a| {
            let state = plain_add(&a[0], &a[1], &a[2], streams, width)?;
            let normed = plain_norm(&state, &s, &e, streams, width)?;
            Ok(vec![state, normed])
        })?;

        show(
            "norm: plain operations",
            tokens,
            &time(repeats, rounds, &|| Ok(vec![plain_norm(&x.h, &scale, &eps, streams, width)?]))?,
        );
        show("norm: plain operations, compiled", tokens, &time(repeats, rounds, &|| compiled_norm.call(&[&x.h]))?);
        show("norm: hc_norm", tokens, &time(repeats, rounds, &|| Ok(vec![kernels.hc_norm(&x.h, &norm)?]))?);

        show(
            "add-back, norm: plain operations",
            tokens,
            &time(repeats, rounds, &|| {
                let state = plain_add(&x.h, &x.b, &x.g, streams, width)?;
                let normed = plain_norm(&state, &scale, &eps, streams, width)?;
                Ok(vec![state, normed])
            })?,
        );
        show(
            "add-back, norm: plain operations, compiled",
            tokens,
            &time(repeats, rounds, &|| compiled_add_norm.call(&[&x.h, &x.b, &x.g]))?,
        );
        show(
            "add-back, norm: compiled add, then hc_norm",
            tokens,
            &time(repeats, rounds, &|| {
                let mut state = compiled_add.call(&[&x.h, &x.b, &x.g])?;
                let normed = kernels.hc_norm(&state[0], &norm)?;
                state.push(normed);
                Ok(state)
            })?,
        );
        show(
            "add-back, norm: hc_add_norm",
            tokens,
            &time(repeats, rounds, &|| {
                let (state, normed) = kernels.hc_add_norm(&x.h, &x.b, &x.g, &norm)?;
                Ok(vec![state, normed])
            })?,
        );

        show(
            "mix: plain operations",
            tokens,
            &time(repeats, rounds, &|| Ok(vec![plain_mix(&x.u, &x.n, streams, width)?]))?,
        );
        show("mix: plain operations, compiled", tokens, &time(repeats, rounds, &|| compiled_mix.call(&[&x.u, &x.n]))?);
        show("mix: hc_mix", tokens, &time(repeats, rounds, &|| Ok(vec![kernels.hc_mix(&x.u, &x.n, streams, width)?]))?);

        // one hyper-connection's element-wise work, without its two matrix products: the
        // add-back of the branch before it, the norm, and the mix
        show(
            "add-back, norm, mix: plain operations",
            tokens,
            &time(repeats, rounds, &|| {
                let state = plain_add(&x.h, &x.b, &x.g, streams, width)?;
                let normed = plain_norm(&state, &scale, &eps, streams, width)?;
                let mixed = plain_mix(&x.u, &normed, streams, width)?;
                Ok(vec![state, mixed])
            })?,
        );
        show(
            "add-back, norm, mix: compiled pieces",
            tokens,
            &time(repeats, rounds, &|| {
                let mut out = compiled_add_norm.call(&[&x.h, &x.b, &x.g])?;
                let mixed = compiled_mix.call(&[&x.u, &out[1]])?;
                out.truncate(1);
                out.extend(mixed);
                Ok(out)
            })?,
        );
        show(
            "add-back, norm, mix: hc_add_norm, hc_mix",
            tokens,
            &time(repeats, rounds, &|| {
                let (state, normed) = kernels.hc_add_norm(&x.h, &x.b, &x.g, &norm)?;
                let mixed = kernels.hc_mix(&x.u, &normed, streams, width)?;
                Ok(vec![state, mixed])
            })?,
        );
    }
    println!(
        "# kernel instantiations: norm {}, add_norm {}, mix {}",
        kernels.norm.compilations(),
        kernels.add_norm.compilations(),
        kernels.mix.compilations()
    );
    Ok(())
}
