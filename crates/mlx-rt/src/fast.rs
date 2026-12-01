//! MLX's fused implementations of the pieces of a transformer layer. Each computes what a handful
//! of plain operations would, in one kernel.
use mlx_rt_sys as sys;

use crate::array::Array;
use crate::error::Result;

/// Which positions attention may look at.
#[derive(Debug, Clone, Copy)]
pub enum Mask<'a> {
    /// Every query sees every key.
    None,
    /// Query `i` sees the keys up to and including its own position. With more keys than queries,
    /// the queries are taken to be the last positions.
    Causal,
    /// A bool array, true where a query may look, or a float array added to the scores before the
    /// softmax. It broadcasts against the scores, whose shape is `[..., heads, queries, keys]`.
    Array(&'a Array),
}

/// `softmax(scale * queries @ keys^T + mask) @ values` over the last two axes.
///
/// The three inputs have shape `[batch, heads, length, dims]`; queries and keys may differ in
/// length, and keys and values may have fewer heads than the queries as long as the number divides
/// (grouped-query attention). `scale` is usually `1 / sqrt(dims)`.
pub fn scaled_dot_product_attention(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: Mask<'_>,
) -> Result<Array> {
    let (mode, mask) = match mask {
        Mask::None => (c"", None),
        Mask::Causal => (c"causal", None),
        Mask::Array(mask) => (c"array", Some(mask)),
    };
    Array::build(|res, s| unsafe {
        sys::mlx_fast_scaled_dot_product_attention(
            res,
            queries.raw,
            keys.raw,
            values.raw,
            scale,
            mode.as_ptr(),
            Array::raw_or_null(mask),
            Array::raw_or_null(None), // no attention sinks
            false,                    // MLX picks the fused kernel when it applies
            s,
        )
    })
}

/// Root-mean-square normalization over the last axis: `x / sqrt(mean(x^2) + eps)`, times `weight`
/// when one is given. `weight` has one dimension, as long as the last axis of `x`.
pub fn rms_norm(x: &Array, weight: Option<&Array>, eps: f32) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_fast_rms_norm(res, x.raw, Array::raw_or_null(weight), eps, s) })
}

/// Layer normalization over the last axis: `(x - mean) / sqrt(variance + eps)`, then times `weight`
/// and plus `bias` for those that are given.
pub fn layer_norm(x: &Array, weight: Option<&Array>, bias: Option<&Array>, eps: f32) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_fast_layer_norm(res, x.raw, Array::raw_or_null(weight), Array::raw_or_null(bias), eps, s)
    })
}

/// Rotary position encoding of `x`, whose shape is `[..., length, dims]` with at least three
/// dimensions.
///
/// Pair `i` of the `dims` features at position `p` is turned by the angle
/// `(p + offset) * scale * base^(-2i / dims)`. `offset` is the position of the first element along
/// the length axis: the number of tokens already in the cache. With `traditional` the pairs are
/// neighbouring features, as in the original paper; without it feature `i` is paired with feature
/// `i + dims / 2`, which is faster and what most checkpoints trained with MLX expect.
pub fn rope(x: &Array, dims: i32, traditional: bool, base: f32, scale: f32, offset: i32) -> Result<Array> {
    let base = sys::mlx_optional_float { value: base, has_value: true };
    Array::build(|res, s| unsafe {
        sys::mlx_fast_rope(res, x.raw, dims, traditional, base, scale, offset, Array::raw_or_null(None), s)
    })
}
