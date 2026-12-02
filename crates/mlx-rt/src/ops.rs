//! Arithmetic: element-wise functions, comparisons and reductions.
use mlx_rt_sys as sys;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{c_string, Error, Result};
use crate::shape::ArrayList;

type Unary = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, sys::mlx_stream) -> i32;
type Binary = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, sys::mlx_array, sys::mlx_stream) -> i32;
type ReduceAll = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, bool, sys::mlx_stream) -> i32;
type ReduceAxis = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, i32, bool, sys::mlx_stream) -> i32;

impl Array {
    fn unary(&self, op: Unary) -> Result<Array> {
        Array::build(|res, s| unsafe { op(res, self.raw, s) })
    }

    fn binary(&self, other: &Array, op: Binary) -> Result<Array> {
        Array::build(|res, s| unsafe { op(res, self.raw, other.raw, s) })
    }

    /// A reduction over one axis, or over all of them when `axis` is `None`.
    fn reduce(&self, axis: Option<i32>, keep_dims: bool, all: ReduceAll, one: ReduceAxis) -> Result<Array> {
        Array::build(|res, s| unsafe {
            match axis {
                Some(axis) => one(res, self.raw, axis, keep_dims, s),
                None => all(res, self.raw, keep_dims, s),
            }
        })
    }

    // The two-array operations broadcast their arguments against each other.

    /// Element-wise sum.
    pub fn add(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_add)
    }

    /// Element-wise difference.
    pub fn sub(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_subtract)
    }

    /// Element-wise product.
    pub fn mul(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_multiply)
    }

    /// Element-wise quotient. Integers divide to a float32 result.
    pub fn div(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_divide)
    }

    /// Element-wise quotient rounded down: integers stay integers.
    pub fn floor_divide(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_floor_divide)
    }

    /// Element-wise remainder of the division rounded down, with the sign of the divisor.
    pub fn remainder(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_remainder)
    }

    /// `log(exp(a) + exp(b))` per element, computed without overflow. With `b` zero this is the
    /// softplus function, `log(1 + exp(a))`.
    pub fn logaddexp(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_logaddexp)
    }

    /// Every element times `factor`, in this array's element type. [`Array::mul`] with a float32
    /// scalar turns a float16 or bfloat16 array into float32; here the factor is converted to the
    /// array's type first, so a model that runs in half precision stays there.
    pub fn mul_scalar(&self, factor: f32) -> Result<Array> {
        self.mul(&self.scalar_like(factor)?)
    }

    /// Every element plus `amount`, in this array's element type; see [`Array::mul_scalar`].
    pub fn add_scalar(&self, amount: f32) -> Result<Array> {
        self.add(&self.scalar_like(amount)?)
    }

    /// `value` as a zero-dimensional array of this array's element type.
    fn scalar_like(&self, value: f32) -> Result<Array> {
        let scalar = Array::scalar(value)?;
        match self.dtype() {
            Some(dtype) => scalar.astype(dtype),
            None => Err(Error::new("scalar arithmetic on an array of an element type that is not listed")),
        }
    }

    /// Matrix product.
    pub fn matmul(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_matmul)
    }

    /// Each element raised to the power given by the matching element of `exponent`.
    pub fn power(&self, exponent: &Array) -> Result<Array> {
        self.binary(exponent, sys::mlx_power)
    }

    /// The larger of each pair of elements.
    pub fn maximum(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_maximum)
    }

    /// The smaller of each pair of elements.
    pub fn minimum(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_minimum)
    }

    // The comparisons give a bool array.

    /// Where the elements are equal.
    pub fn eq(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_equal)
    }

    /// Where this array's element is less than the other's.
    pub fn lt(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_less)
    }

    /// Where this array's element is less than or equal to the other's.
    pub fn le(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_less_equal)
    }

    /// Where this array's element is greater than the other's.
    pub fn gt(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_greater)
    }

    /// Where this array's element is greater than or equal to the other's.
    pub fn ge(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_greater_equal)
    }

    /// Every element negated. Not defined for bool arrays.
    pub fn neg(&self) -> Result<Array> {
        self.unary(sys::mlx_negative)
    }

    /// Every element multiplied by itself.
    pub fn square(&self) -> Result<Array> {
        self.unary(sys::mlx_square)
    }

    /// Absolute value.
    pub fn abs(&self) -> Result<Array> {
        self.unary(sys::mlx_abs)
    }

    /// Every element brought into the range from `min` to `max`. One of the two ends may be left
    /// open with `None`; leaving both open is an error.
    pub fn clip(&self, min: Option<&Array>, max: Option<&Array>) -> Result<Array> {
        Array::build(|res, s| unsafe {
            sys::mlx_clip(res, self.raw, Array::raw_or_null(min), Array::raw_or_null(max), s)
        })
    }

    /// e to the power of each element.
    pub fn exp(&self) -> Result<Array> {
        self.unary(sys::mlx_exp)
    }

    /// Natural logarithm.
    pub fn log(&self) -> Result<Array> {
        self.unary(sys::mlx_log)
    }

    /// Square root.
    pub fn sqrt(&self) -> Result<Array> {
        self.unary(sys::mlx_sqrt)
    }

    /// One over the square root.
    pub fn rsqrt(&self) -> Result<Array> {
        self.unary(sys::mlx_rsqrt)
    }

    /// Hyperbolic tangent.
    pub fn tanh(&self) -> Result<Array> {
        self.unary(sys::mlx_tanh)
    }

    /// The logistic function, `1 / (1 + exp(-x))`.
    pub fn sigmoid(&self) -> Result<Array> {
        self.unary(sys::mlx_sigmoid)
    }

    /// The error function.
    pub fn erf(&self) -> Result<Array> {
        self.unary(sys::mlx_erf)
    }

    // The reductions work over one axis, or over the whole array when `axis` is `None`. With
    // `keep_dims` the reduced axes stay in the result with length one.

    /// Sum of the elements.
    pub fn sum(&self, axis: Option<i32>, keep_dims: bool) -> Result<Array> {
        self.reduce(axis, keep_dims, sys::mlx_sum, sys::mlx_sum_axis)
    }

    /// Mean of the elements.
    pub fn mean(&self, axis: Option<i32>, keep_dims: bool) -> Result<Array> {
        self.reduce(axis, keep_dims, sys::mlx_mean, sys::mlx_mean_axis)
    }

    /// Largest element.
    pub fn max(&self, axis: Option<i32>, keep_dims: bool) -> Result<Array> {
        self.reduce(axis, keep_dims, sys::mlx_max, sys::mlx_max_axis)
    }

    /// Smallest element.
    pub fn min(&self, axis: Option<i32>, keep_dims: bool) -> Result<Array> {
        self.reduce(axis, keep_dims, sys::mlx_min, sys::mlx_min_axis)
    }

    /// Position of the largest element, as uint32: along `axis`, or in the flattened array when
    /// `axis` is `None`.
    pub fn argmax(&self, axis: Option<i32>, keep_dims: bool) -> Result<Array> {
        self.reduce(axis, keep_dims, sys::mlx_argmax, sys::mlx_argmax_axis)
    }

    /// The logarithm of the sum of the exponentials, computed without overflow.
    pub fn logsumexp(&self, axis: Option<i32>, keep_dims: bool) -> Result<Array> {
        self.reduce(axis, keep_dims, sys::mlx_logsumexp, sys::mlx_logsumexp_axis)
    }

    /// Running sum along `axis`: each position holds the sum of the elements up to and including
    /// it. With `reverse` the sum runs from the end; with `inclusive` false the element at the
    /// position itself is left out.
    pub fn cumsum(&self, axis: i32, reverse: bool, inclusive: bool) -> Result<Array> {
        let same_type = sys::mlx_optional_dtype { value: sys::mlx_dtype::MLX_FLOAT32, has_value: false };
        Array::build(|res, s| unsafe { sys::mlx_cumsum_axis(res, self.raw, axis, reverse, inclusive, same_type, s) })
    }

    /// The elements along `axis` in ascending order.
    pub fn sort(&self, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_sort_axis(res, self.raw, axis, s) })
    }

    /// The positions, as uint32, that would put the elements along `axis` in ascending order.
    pub fn argsort(&self, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_argsort_axis(res, self.raw, axis, s) })
    }

    /// The `k` largest elements along `axis`, in no particular order.
    pub fn topk(&self, k: i32, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_topk_axis(res, self.raw, k, axis, s) })
    }

    /// The positions, as uint32, that would put the element of rank `kth` along `axis` in its
    /// sorted place, with the smaller ones (in no order) before it and the larger ones after it.
    /// A negative `kth` counts from the end: the last `k` positions of `argpartition(-k, axis)`
    /// are those of the `k` largest elements, which is how a router picks its experts without a
    /// full sort.
    pub fn argpartition(&self, kth: i32, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_argpartition_axis(res, self.raw, kth, axis, s) })
    }

    /// The elements along `axis` arranged as [`Array::argpartition`] says.
    pub fn partition(&self, kth: i32, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_partition_axis(res, self.raw, kth, axis, s) })
    }

    // Bit operations, for integer and bool arrays: what unpacking a packing format of one's own
    // takes.

    /// Bitwise and.
    pub fn bitwise_and(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_bitwise_and)
    }

    /// Bitwise or.
    pub fn bitwise_or(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_bitwise_or)
    }

    /// Bitwise exclusive or.
    pub fn bitwise_xor(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_bitwise_xor)
    }

    /// Every bit flipped.
    pub fn bitwise_invert(&self) -> Result<Array> {
        self.unary(sys::mlx_bitwise_invert)
    }

    /// Each element's bits moved left by the matching element of `shift`.
    pub fn left_shift(&self, shift: &Array) -> Result<Array> {
        self.binary(shift, sys::mlx_left_shift)
    }

    /// Each element's bits moved right by the matching element of `shift`: arithmetic for signed
    /// types, logical for unsigned ones.
    pub fn right_shift(&self, shift: &Array) -> Result<Array> {
        self.binary(shift, sys::mlx_right_shift)
    }

    /// The same bytes read as another element type, without converting the values. The last axis
    /// grows or shrinks by the ratio of the element sizes: a uint32 array of shape `[2]` viewed as
    /// uint8 has shape `[8]`.
    pub fn view(&self, dtype: Dtype) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_view(res, self.raw, dtype.raw(), s) })
    }

    /// The values encoded as 8-bit floats (E4M3, the format of 8-bit float checkpoints), one per
    /// byte of a uint8 array.
    pub fn to_fp8(&self) -> Result<Array> {
        self.unary(sys::mlx_to_fp8)
    }

    /// The values of a uint8 array of 8-bit floats (E4M3), decoded into `dtype`, a floating type.
    pub fn from_fp8(&self, dtype: Dtype) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_from_fp8(res, self.raw, dtype.raw(), s) })
    }

    /// Exponentials along `axis` scaled to sum to one.
    pub fn softmax(&self, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_softmax_axis(res, self.raw, axis, false, s) })
    }
}

/// `x` where `condition` is true and `y` elsewhere; the three broadcast against each other.
pub fn where_(condition: &Array, x: &Array, y: &Array) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_where(res, condition.raw, x.raw, y.raw, s) })
}

/// Sums of products of the operands' elements, written in Einstein notation: `"ij,jk->ik"` is a
/// matrix product, `"ii->"` a trace.
pub fn einsum(subscripts: &str, operands: &[&Array]) -> Result<Array> {
    let subscripts = c_string(subscripts)?;
    let list = ArrayList::of(operands);
    Array::build(|res, s| unsafe { sys::mlx_einsum(res, subscripts.as_ptr(), list.raw, s) })
}

/// One-dimensional convolution of `input`, shaped `[batch, length, channels]`, with `weight`,
/// shaped `[out_channels, kernel, channels / groups]`. The channels are the last axis, not the
/// second as in PyTorch.
///
/// `padding` zeros are added at both ends of the length axis. With `groups` the channels are cut
/// into that many runs, each convolved with its own share of the output channels; `groups` equal
/// to the number of channels is a depthwise convolution.
pub fn conv1d(input: &Array, weight: &Array, stride: i32, padding: i32, dilation: i32, groups: i32) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_conv1d(res, input.raw, weight.raw, stride, padding, dilation, groups, s) })
}

/// Matrix products in which each matrix of a batch is picked by index: `a[lhs_indices] @
/// b[rhs_indices]`, without copying the picked matrices out first.
///
/// `a` is `[..., M, K]` and `b` `[..., K, N]`; their batch axes (all but the last two), flattened,
/// are what the indices pick from. An index array that is `None` stands for the batch positions
/// in order. The two index arrays broadcast against each other, and the result has their shape
/// followed by `[M, N]`.
///
/// This is the product of a mixture-of-experts layer: `b` holds the experts' matrices, stacked,
/// and `rhs_indices` names the expert of each token. `sorted_indices` says that `rhs_indices` is in
/// ascending order, which lets MLX read each expert's matrix once for all its tokens (see
/// [`moe::sort_by_expert`](crate::moe::sort_by_expert)); it must not be set for indices that are
/// not sorted.
pub fn gather_mm(
    a: &Array,
    b: &Array,
    lhs_indices: Option<&Array>,
    rhs_indices: Option<&Array>,
    sorted_indices: bool,
) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_gather_mm(
            res,
            a.raw,
            b.raw,
            Array::raw_or_null(lhs_indices),
            Array::raw_or_null(rhs_indices),
            sorted_indices,
            s,
        )
    })
}

/// Matrix products over segments of the inner axis: for each row `[start, end)` of `segments`,
/// `a[..., :, start:end] @ b[..., start:end, :]`.
///
/// `a` is `[M, K]` and `b` `[K, N]`; `segments` is an integer array of shape `[..., 2]`, and the
/// result has shape `segments.shape[:-1]` followed by `[M, N]`.
pub fn segmented_mm(a: &Array, b: &Array, segments: &Array) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_segmented_mm(res, a.raw, b.raw, segments.raw, s) })
}
