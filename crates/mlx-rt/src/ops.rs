//! Arithmetic: element-wise functions, comparisons and reductions.
use mlx_rt_sys as sys;

use crate::array::Array;
use crate::error::Result;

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

    /// Matrix product.
    pub fn matmul(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_matmul)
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

    /// Exponentials along `axis` scaled to sum to one.
    pub fn softmax(&self, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_softmax_axis(res, self.raw, axis, false, s) })
    }
}

/// `x` where `condition` is true and `y` elsewhere; the three broadcast against each other.
pub fn where_(condition: &Array, x: &Array, y: &Array) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_where(res, condition.raw, x.raw, y.raw, s) })
}
