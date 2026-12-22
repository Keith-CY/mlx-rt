//! One Metal kernel for the end of the picked experts: their outputs, each times its router
//! weight, summed per token. With plain operations that is a gather that puts the outputs back
//! in the order of the tokens (for a prompt chunk, whose pairs are computed in the order of
//! their experts), a product and a sum: three passes over `[tokens, k, hidden]`. The kernel reads
//! each output where it is.
//!
//! It computes what those operations compute, bit for bit: every product rounded to the element
//! type, and the products of a token added in the order of MLX's reduction over a short axis
//! (`col_reduce_small` in `reduce_col.h` of MLX, MIT license, Copyright Apple Inc.), which gives
//! each expert's row to a thread of its own that adds it to a zero, then adds the threads' sums
//! from the first on.
use std::sync::OnceLock;

use mlx_rt::fast::{KernelSource, Launch, MetalKernel, TemplateArg};
use mlx_rt::{Array, Dtype, Error, Result};

/// One thread per 4 columns of one token.
const SOURCE: &str = r#"
    #pragma METAL fp contract(off)
    constexpr int R = 4;
    const size_t column = size_t(thread_position_in_grid.x) * R;
    const size_t token = thread_position_in_grid.y;
    const T zero = static_cast<T>(0);
    T totals[R];
    for (int k = 0; k < K; k++) {
        const size_t pair = token * K + k;
        const size_t row = INDEXED ? size_t(place[pair]) : pair;
        const T weight = w[pair];
        for (int i = 0; i < R; i++) {
            const T product = y[row * D + column + i] * weight;
            // a product of -0 counts as +0: each row is first added to a zero
            const T term = product + zero;
            totals[i] = k == 0 ? term : term + totals[i];
        }
    }
    for (int i = 0; i < R; i++) {
        out[token * D + column + i] = totals[i];
    }
"#;

fn kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, Error>> = OnceLock::new();
    let made = KERNEL.get_or_init(|| {
        MetalKernel::new(&KernelSource::new("qwen4_experts_sum", &["y", "w", "place"], &["out"], SOURCE))
    });
    made.as_ref().map_err(Clone::clone)
}

/// Whether the kernel takes `k` experts a token of `width` values: 4 values at a time, and 2, 4
/// or 8 experts, the numbers of rows its order of additions was checked for.
pub fn fits(width: i32, k: i32) -> bool {
    width % 4 == 0 && width > 0 && matches!(k, 2 | 4 | 8)
}

/// `sum over k of y[place[t, k]] * w[t, k]`, `[tokens, width]` in the element type of `y`.
///
/// `y` has the outputs of the (token, expert) pairs, `tokens * k` rows of `width` values in any
/// shape; `w` their weights, `[tokens, k]` in `y`'s element type; `place`, uint32 of `tokens * k`
/// values, says which row of `y` is the pair's (as [`mlx_rt::moe::Sorted::inverse`] does), and
/// without it the rows are in the order of the pairs.
pub fn weighted_sum(y: &Array, w: &Array, place: Option<&Array>, width: i32) -> Result<Array> {
    let dtype = y.dtype().ok_or_else(|| Error::new("experts sum: no element type"))?;
    let [tokens, k] = w.shape()[..] else { return Err(Error::new("experts sum: the weights are [tokens, k]")) };
    let pairs = tokens as usize * k as usize;
    let fitting = fits(width, k)
        && w.dtype() == Some(dtype)
        && y.len() == pairs * width as usize
        && place.is_none_or(|place| place.dtype() == Some(Dtype::Uint32) && place.len() == pairs);
    if !fitting || tokens == 0 {
        return Err(Error::new(format!(
            "experts sum: outputs {:?}, weights {:?} of {:?}, rows of {width}",
            y.shape(),
            w.shape(),
            w.dtype()
        )));
    }
    let launch = Launch {
        grid: [width / 4, tokens, 1],
        threadgroup: [(width / 4).min(256), 1, 1],
        outputs: &[(&[tokens, width], dtype)],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("D", TemplateArg::Int(width)),
            ("K", TemplateArg::Int(k)),
            ("INDEXED", TemplateArg::Bool(place.is_some())),
        ],
        init_value: None,
    };
    // without places the kernel reads none
    let none = match place {
        Some(_) => None,
        None => Some(Array::zeros(&[1], Dtype::Uint32)?),
    };
    let place = place.or(none.as_ref()).ok_or_else(|| Error::new("experts sum: no places"))?;
    let mut out = kernel()?.call(&[y, w, place], &launch)?;
    out.pop().ok_or_else(|| Error::new("experts sum: no output"))
}

/// One threadgroup per token, one thread per expert: a thread counts the experts that come
/// before its own (a higher probability, or the same and a lower index), and those of the first
/// `K` places write their index and probability there. The first `K` threads then divide each
/// probability by the sum of the `K`, added from the first on.
const ROUTE: &str = r#"
    threadgroup float top[K];
    const uint mine = thread_position_in_threadgroup.x;
    const size_t token = threadgroup_position_in_grid.y;
    const device float* row = p + token * COUNT;
    const float probability = row[mine];
    int before = 0;
    for (uint other = 0; other < COUNT; other++) {
        const float theirs = row[other];
        before += (theirs > probability || (theirs == probability && other < mine)) ? 1 : 0;
    }
    if (before < K) {
        top[before] = probability;
        picks[token * K + before] = mine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (mine < K) {
        float weight = top[mine];
        if (NORMALIZE) {
            float total = 0;
            for (int k = 0; k < K; k++) {
                total = top[k] + total;
            }
            weight = weight / total;
        }
        weights[token * K + mine] = static_cast<T>(weight);
    }
"#;

/// [`ROUTE`] from the router's scores: the first `COUNT / 4` threads of the threadgroup first
/// compute the probabilities as MLX's softmax of one row does (`softmax_single_row` in
/// `softmax.h` of MLX, MIT license, Copyright Apple Inc.): 4 scores a thread, the largest and
/// the sum of the exponentials found within each group of 32 threads and then across the
/// groups.
const ROUTE_SCORES: &str = r#"
    constexpr int READS = 4;
    threadgroup float local_max[32];
    threadgroup float local_normalizer[32];
    threadgroup float row[COUNT];
    threadgroup float top[K];
    const uint mine = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint group = simdgroup_index_in_threadgroup;
    const size_t token = threadgroup_position_in_grid.y;
    const bool reading = mine * READS < COUNT;
    const float lowest = -metal::numeric_limits<float>::infinity();
    float ld[READS];
    for (int i = 0; i < READS; i++) {
        ld[i] = reading ? scores[token * COUNT + mine * READS + i] : lowest;
    }
    if (group == 0) {
        local_max[lane] = lowest;
        local_normalizer[lane] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maxval = -metal::numeric_limits<float>::max();
    for (int i = 0; i < READS; i++) {
        maxval = (maxval < ld[i]) ? ld[i] : maxval;
    }
    maxval = simd_max(maxval);
    if (reading && lane == 0) {
        local_max[group] = maxval;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        maxval = simd_max(local_max[lane]);
        if (lane == 0) {
            local_max[0] = maxval;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = local_max[0];
    float normalizer = 0;
    for (int i = 0; i < READS; i++) {
        float exp_x = metal::fast::exp(ld[i] - maxval);
        ld[i] = exp_x;
        normalizer += exp_x;
    }
    normalizer = simd_sum(normalizer);
    if (reading && lane == 0) {
        local_normalizer[group] = normalizer;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        normalizer = simd_sum(local_normalizer[lane]);
        if (lane == 0) {
            local_normalizer[0] = normalizer;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = 1 / local_normalizer[0];
    if (reading) {
        for (int i = 0; i < READS; i++) {
            row[mine * READS + i] = ld[i] * normalizer;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float probability = row[mine];
    int before = 0;
    for (uint other = 0; other < COUNT; other++) {
        const float theirs = row[other];
        before += (theirs > probability || (theirs == probability && other < mine)) ? 1 : 0;
    }
    if (before < K) {
        top[before] = probability;
        picks[token * K + before] = mine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (mine < K) {
        float weight = top[mine];
        if (NORMALIZE) {
            float total = 0;
            for (int k = 0; k < K; k++) {
                total = top[k] + total;
            }
            weight = weight / total;
        }
        weights[token * K + mine] = static_cast<T>(weight);
    }
"#;

fn route_scores_kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, Error>> = OnceLock::new();
    let made = KERNEL.get_or_init(|| {
        MetalKernel::new(&KernelSource::new(
            "qwen4_experts_route_scores",
            &["scores"],
            &["picks", "weights"],
            ROUTE_SCORES,
        ))
    });
    made.as_ref().map_err(Clone::clone)
}

/// Whether [`route_scores`] picks `k` of `count` experts: [`routes`], and scores that fill
/// whole groups of 32 threads at 4 a thread.
pub fn routes_scores(count: i32, k: i32) -> bool {
    routes(count, k) && count % 128 == 0
}

/// [`route`] from the router's float32 `scores`, `[tokens, count]`, in place of their
/// probabilities: the softmax over the experts in the same kernel. What MLX's softmax and
/// [`route`] compute, bit for bit.
pub fn route_scores(scores: &Array, k: i32, normalize: bool, dtype: Dtype) -> Result<(Array, Array)> {
    let [tokens, count] = scores.shape()[..] else {
        return Err(Error::new("experts route: the scores are [tokens, experts]"));
    };
    if !routes_scores(count, k) || tokens == 0 || scores.dtype() != Some(Dtype::Float32) {
        return Err(Error::new(format!("experts route: {k} of scores {:?} of {:?}", scores.shape(), scores.dtype())));
    }
    let launch = Launch {
        grid: [count, tokens, 1],
        threadgroup: [count, 1, 1],
        outputs: &[(&[tokens, k], Dtype::Uint32), (&[tokens, k], dtype)],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("COUNT", TemplateArg::Int(count)),
            ("K", TemplateArg::Int(k)),
            ("NORMALIZE", TemplateArg::Bool(normalize)),
        ],
        init_value: None,
    };
    let mut out = route_scores_kernel()?.call(&[scores], &launch)?.into_iter();
    match (out.next(), out.next()) {
        (Some(picks), Some(weights)) => Ok((picks, weights)),
        _ => Err(Error::new("experts route: fewer than two outputs")),
    }
}

fn route_kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, Error>> = OnceLock::new();
    let made = KERNEL.get_or_init(|| {
        MetalKernel::new(&KernelSource::new("qwen4_experts_route", &["p"], &["picks", "weights"], ROUTE))
    });
    made.as_ref().map_err(Clone::clone)
}

/// Whether [`route`] picks `k` of `count` experts: a threadgroup has a thread an expert.
pub fn routes(count: i32, k: i32) -> bool {
    (1..=64).contains(&k) && k <= count && count <= 1024
}

/// The `k` most probable experts of each token and their weights, from the float32
/// `probabilities`, `[tokens, count]`: the experts in the order of their probabilities, the
/// higher first and of two equal ones the one of lower index, uint32 `[tokens, k]`; and their
/// probabilities, divided by their sum if `normalize`, `[tokens, k]` in `dtype`.
///
/// What a stable partition of the negated probabilities, a gather, a sum over the picked, a
/// division and a cast compute, bit for bit: the sum adds from the first pick on, in float32
/// (`thread_reduce` in `reduce_row.h` of MLX, MIT license, Copyright Apple Inc.). Probabilities
/// that are not numbers leave picks unwritten.
pub fn route(probabilities: &Array, k: i32, normalize: bool, dtype: Dtype) -> Result<(Array, Array)> {
    let [tokens, count] = probabilities.shape()[..] else {
        return Err(Error::new("experts route: the probabilities are [tokens, experts]"));
    };
    if !routes(count, k) || tokens == 0 || probabilities.dtype() != Some(Dtype::Float32) {
        return Err(Error::new(format!(
            "experts route: {k} of probabilities {:?} of {:?}",
            probabilities.shape(),
            probabilities.dtype()
        )));
    }
    let launch = Launch {
        grid: [count, tokens, 1],
        threadgroup: [count, 1, 1],
        outputs: &[(&[tokens, k], Dtype::Uint32), (&[tokens, k], dtype)],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("COUNT", TemplateArg::Int(count)),
            ("K", TemplateArg::Int(k)),
            ("NORMALIZE", TemplateArg::Bool(normalize)),
        ],
        init_value: None,
    };
    let mut out = route_kernel()?.call(&[probabilities], &launch)?.into_iter();
    match (out.next(), out.next()) {
        (Some(picks), Some(weights)) => Ok((picks, weights)),
        _ => Err(Error::new("experts route: fewer than two outputs")),
    }
}
