//! Arithmetic: element-wise functions, comparisons and reductions.
use mlx_rt_sys as sys;

use crate::array::Array;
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
pub fn conv1d(
    input: &Array,
    weight: &Array,
    stride: i32,
    padding: i32,
    dilation: i32,
    groups: i32,
) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_conv1d(res, input.raw, weight.raw, stride, padding, dilation, groups, s)
    })
}
