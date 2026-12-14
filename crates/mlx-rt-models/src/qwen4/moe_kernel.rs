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
