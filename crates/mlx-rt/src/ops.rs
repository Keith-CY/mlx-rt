//! Arithmetic: element-wise functions, comparisons and reductions.
use mlx_rt_sys as sys;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{c_string, check, Error, Result};
use crate::shape::ArrayList;

type Unary = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, sys::mlx_stream) -> i32;
type Binary = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, sys::mlx_array, sys::mlx_stream) -> i32;
type ReduceAll = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, bool, sys::mlx_stream) -> i32;
type ReduceAxis = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, i32, bool, sys::mlx_stream) -> i32;
type ReduceAxes =
    unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, *const i32, usize, bool, sys::mlx_stream) -> i32;
type Scan = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, i32, bool, bool, sys::mlx_stream) -> i32;
type Spread = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, bool, i32, sys::mlx_stream) -> i32;
type SpreadAxis = unsafe extern "C" fn(*mut sys::mlx_array, sys::mlx_array, i32, bool, i32, sys::mlx_stream) -> i32;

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
    pub(crate) fn scalar_like(&self, value: f32) -> Result<Array> {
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

    /// Sine, of radians.
    pub fn sin(&self) -> Result<Array> {
        self.unary(sys::mlx_sin)
    }

    /// Cosine, of radians.
    pub fn cos(&self) -> Result<Array> {
        self.unary(sys::mlx_cos)
    }

    /// The largest integer not above each element, in the same element type.
    pub fn floor(&self) -> Result<Array> {
        self.unary(sys::mlx_floor)
    }

    /// The smallest integer not below each element, in the same element type.
    pub fn ceil(&self) -> Result<Array> {
        self.unary(sys::mlx_ceil)
    }

    /// Each element rounded to `decimals` decimal places, halves to even.
    pub fn round(&self, decimals: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_round(res, self.raw, decimals, s) })
    }

    /// Where the elements differ.
    pub fn ne(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_not_equal)
    }

    /// Element-wise and of two arrays taken as truth values.
    pub fn logical_and(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_logical_and)
    }

    /// Element-wise or of two arrays taken as truth values.
    pub fn logical_or(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_logical_or)
    }

    /// Element-wise not, as a bool array.
    pub fn logical_not(&self) -> Result<Array> {
        self.unary(sys::mlx_logical_not)
    }

    /// Where the elements are not a number.
    pub fn isnan(&self) -> Result<Array> {
        self.unary(sys::mlx_isnan)
    }

    /// Where the elements are infinite, of either sign.
    pub fn isinf(&self) -> Result<Array> {
        self.unary(sys::mlx_isinf)
    }

    /// The array with not-a-number replaced by `nan` and the infinities by `posinf` and `neginf`;
    /// `None` for those stands for the largest and the lowest finite value of the element type.
    pub fn nan_to_num(&self, nan: f32, posinf: Option<f32>, neginf: Option<f32>) -> Result<Array> {
        let optional = |v: Option<f32>| sys::mlx_optional_float { value: v.unwrap_or(0.0), has_value: v.is_some() };
        Array::build(|res, s| unsafe { sys::mlx_nan_to_num(res, self.raw, nan, optional(posinf), optional(neginf), s) })
    }

    /// The real parts of a complex array, as float32.
    pub fn real(&self) -> Result<Array> {
        self.unary(sys::mlx_real)
    }

    /// The imaginary parts of a complex array, as float32.
    pub fn imag(&self) -> Result<Array> {
        self.unary(sys::mlx_imag)
    }

    /// `log(1 + x)`, for `x` near zero. On the GPU MLX computes `x * log(1 + x) / ((1 + x) - 1)`,
    /// which is as exact as that GPU's `log` is next to 1: for `x` about 1e-4, within 2e-7 of the
    /// result on an Apple M6 and within 5e-3 on a virtual GPU. Below 6e-8 the result is `x`.
    pub fn log1p(&self) -> Result<Array> {
        self.unary(sys::mlx_log1p)
    }

    /// Logarithm to base 2.
    pub fn log2(&self) -> Result<Array> {
        self.unary(sys::mlx_log2)
    }

    /// Logarithm to base 10.
    pub fn log10(&self) -> Result<Array> {
        self.unary(sys::mlx_log10)
    }

    /// `exp(x) - 1`, accurate for `x` near zero.
    pub fn expm1(&self) -> Result<Array> {
        self.unary(sys::mlx_expm1)
    }

    /// -1, 0 or 1 by the sign of each element, in the same element type.
    pub fn sign(&self) -> Result<Array> {
        self.unary(sys::mlx_sign)
    }

    /// One over each element.
    pub fn reciprocal(&self) -> Result<Array> {
        self.unary(sys::mlx_reciprocal)
    }

    /// Each element with its fraction dropped (rounded towards zero), in the same element type.
    pub fn trunc(&self) -> Result<Array> {
        self.unary(sys::mlx_trunc)
    }

    /// Tangent, of radians.
    pub fn tan(&self) -> Result<Array> {
        self.unary(sys::mlx_tan)
    }

    /// Hyperbolic sine.
    pub fn sinh(&self) -> Result<Array> {
        self.unary(sys::mlx_sinh)
    }

    /// Hyperbolic cosine.
    pub fn cosh(&self) -> Result<Array> {
        self.unary(sys::mlx_cosh)
    }

    /// Inverse sine, in radians.
    pub fn arcsin(&self) -> Result<Array> {
        self.unary(sys::mlx_arcsin)
    }

    /// Inverse cosine, in radians.
    pub fn arccos(&self) -> Result<Array> {
        self.unary(sys::mlx_arccos)
    }

    /// Inverse tangent, in radians.
    pub fn arctan(&self) -> Result<Array> {
        self.unary(sys::mlx_arctan)
    }

    /// Inverse hyperbolic sine.
    pub fn arcsinh(&self) -> Result<Array> {
        self.unary(sys::mlx_arcsinh)
    }

    /// Inverse hyperbolic cosine.
    pub fn arccosh(&self) -> Result<Array> {
        self.unary(sys::mlx_arccosh)
    }

    /// Inverse hyperbolic tangent.
    pub fn arctanh(&self) -> Result<Array> {
        self.unary(sys::mlx_arctanh)
    }

    /// The inverse of the error function: [`Array::erf`] of the result is the element.
    pub fn erfinv(&self) -> Result<Array> {
        self.unary(sys::mlx_erfinv)
    }

    /// Where the elements are neither infinite nor not a number.
    pub fn isfinite(&self) -> Result<Array> {
        self.unary(sys::mlx_isfinite)
    }

    /// Where the elements are positive infinity.
    pub fn isposinf(&self) -> Result<Array> {
        self.unary(sys::mlx_isposinf)
    }

    /// Where the elements are negative infinity.
    pub fn isneginf(&self) -> Result<Array> {
        self.unary(sys::mlx_isneginf)
    }

    /// The angle, in radians, of the point whose vertical coordinate is this array's element and
    /// whose horizontal coordinate is `other`'s: `atan(self / other)` in the right quadrant.
    pub fn arctan2(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_arctan2)
    }

    /// Element-wise exclusive or of two arrays taken as truth values.
    pub fn logical_xor(&self, other: &Array) -> Result<Array> {
        self.binary(other, sys::mlx_logical_xor)
    }

    /// The quotient rounded down and the remainder, as [`Array::floor_divide`] and
    /// [`Array::remainder`] give them, from one operation.
    pub fn divmod(&self, other: &Array) -> Result<(Array, Array)> {
        let mut out = ArrayList::empty();
        let stream = crate::array::Stream::current();
        check(unsafe { sys::mlx_divmod(&mut out.raw, self.raw, other.raw, stream.raw) })?;
        let mut parts = out.arrays()?.into_iter();
        match (parts.next(), parts.next()) {
            (Some(quotient), Some(remainder)) => Ok((quotient, remainder)),
            _ => Err(Error::new("MLX returned fewer than two arrays from divmod")),
        }
    }

    /// Where the elements are equal within a tolerance: `|a - b| <= atol + rtol * |b|`, as a
    /// bool array. Python's defaults are `rtol` 1e-5 and `atol` 1e-8. Infinities of the same
    /// sign are close; two values that are not numbers are close only with `equal_nan`.
    pub fn isclose(&self, other: &Array, rtol: f64, atol: f64, equal_nan: bool) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_isclose(res, self.raw, other.raw, rtol, atol, equal_nan, s) })
    }

    /// Whether all elements are close, as [`Array::isclose`] defines it: one bool.
    pub fn allclose(&self, other: &Array, rtol: f64, atol: f64, equal_nan: bool) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_allclose(res, self.raw, other.raw, rtol, atol, equal_nan, s) })
    }

    /// Whether the two arrays have the same shape and equal elements: one bool. Nothing is
    /// broadcast, and arrays of different shapes are unequal rather than an error. With
    /// `equal_nan`, values that are not numbers count as equal to each other.
    pub fn array_equal(&self, other: &Array, equal_nan: bool) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_array_equal(res, self.raw, other.raw, equal_nan, s) })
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

    /// [`Array::sum`] over several axes at once.
    pub fn sum_axes(&self, axes: &[i32], keep_dims: bool) -> Result<Array> {
        self.reduce_axes(axes, keep_dims, sys::mlx_sum_axes)
    }

    /// [`Array::mean`] over several axes at once.
    pub fn mean_axes(&self, axes: &[i32], keep_dims: bool) -> Result<Array> {
        self.reduce_axes(axes, keep_dims, sys::mlx_mean_axes)
    }

    /// [`Array::max`] over several axes at once.
    pub fn max_axes(&self, axes: &[i32], keep_dims: bool) -> Result<Array> {
        self.reduce_axes(axes, keep_dims, sys::mlx_max_axes)
    }

    /// [`Array::min`] over several axes at once.
    pub fn min_axes(&self, axes: &[i32], keep_dims: bool) -> Result<Array> {
        self.reduce_axes(axes, keep_dims, sys::mlx_min_axes)
    }

    fn reduce_axes(&self, axes: &[i32], keep_dims: bool, op: ReduceAxes) -> Result<Array> {
        Array::build(|res, s| unsafe { op(res, self.raw, axes.as_ptr(), axes.len(), keep_dims, s) })
    }

    /// Whether every element is true (non-zero), as a bool array.
    pub fn all(&self, axis: Option<i32>, keep_dims: bool) -> Result<Array> {
        self.reduce(axis, keep_dims, sys::mlx_all, sys::mlx_all_axis)
    }

    /// Whether any element is true (non-zero), as a bool array.
    pub fn any(&self, axis: Option<i32>, keep_dims: bool) -> Result<Array> {
        self.reduce(axis, keep_dims, sys::mlx_any, sys::mlx_any_axis)
    }

    /// Position of the smallest element, as uint32; see [`Array::argmax`].
    pub fn argmin(&self, axis: Option<i32>, keep_dims: bool) -> Result<Array> {
        self.reduce(axis, keep_dims, sys::mlx_argmin, sys::mlx_argmin_axis)
    }

    /// Product of the elements.
    pub fn prod(&self, axis: Option<i32>, keep_dims: bool) -> Result<Array> {
        self.reduce(axis, keep_dims, sys::mlx_prod, sys::mlx_prod_axis)
    }

    /// Variance of the elements: the mean square distance from their mean, divided by
    /// `n - ddof` rather than `n` (`ddof` 0 for the population's, 1 for a sample's).
    pub fn var(&self, axis: Option<i32>, keep_dims: bool, ddof: i32) -> Result<Array> {
        self.spread(axis, keep_dims, ddof, sys::mlx_var, sys::mlx_var_axis)
    }

    /// Standard deviation: the square root of [`Array::var`].
    pub fn std(&self, axis: Option<i32>, keep_dims: bool, ddof: i32) -> Result<Array> {
        self.spread(axis, keep_dims, ddof, sys::mlx_std, sys::mlx_std_axis)
    }

    fn spread(&self, axis: Option<i32>, keep_dims: bool, ddof: i32, all: Spread, one: SpreadAxis) -> Result<Array> {
        Array::build(|res, s| unsafe {
            match axis {
                Some(axis) => one(res, self.raw, axis, keep_dims, ddof, s),
                None => all(res, self.raw, keep_dims, ddof, s),
            }
        })
    }

    /// The norm of the vectors along one axis, as in `mx.linalg.norm(x, ord, axis)`: `ord` 2 for
    /// the Euclidean length, 1 for the sum of absolute values, `f64::INFINITY` for the largest.
    /// Over two axes it is the matrix norm of the same order, which for `ord` 2 (the largest
    /// singular value) MLX computes only on the CPU stream; [`Array::l2_norm`] is the Frobenius
    /// norm.
    pub fn norm(&self, ord: f64, axes: Option<&[i32]>, keep_dims: bool) -> Result<Array> {
        let (pointer, count) = match axes {
            Some(axes) => (axes.as_ptr(), axes.len()),
            None => (std::ptr::null(), 0),
        };
        Array::build(|res, s| unsafe { sys::mlx_linalg_norm(res, self.raw, ord, pointer, count, keep_dims, s) })
    }

    /// The square root of the sum of squares over `axes` (all of them when `None`): the Euclidean
    /// length of vectors, the Frobenius norm of matrices.
    pub fn l2_norm(&self, axes: Option<&[i32]>, keep_dims: bool) -> Result<Array> {
        let (pointer, count) = match axes {
            Some(axes) => (axes.as_ptr(), axes.len()),
            None => (std::ptr::null(), 0),
        };
        Array::build(|res, s| unsafe { sys::mlx_linalg_norm_l2(res, self.raw, pointer, count, keep_dims, s) })
    }

    /// Running sum along `axis`: each position holds the sum of the elements up to and including
    /// it. With `reverse` the sum runs from the end; with `inclusive` false the element at the
    /// position itself is left out.
    pub fn cumsum(&self, axis: i32, reverse: bool, inclusive: bool) -> Result<Array> {
        let same_type = sys::mlx_optional_dtype { value: sys::mlx_dtype::MLX_FLOAT32, has_value: false };
        Array::build(|res, s| unsafe { sys::mlx_cumsum_axis(res, self.raw, axis, reverse, inclusive, same_type, s) })
    }

    /// Running product along `axis`; `reverse` and `inclusive` as for [`Array::cumsum`].
    pub fn cumprod(&self, axis: i32, reverse: bool, inclusive: bool) -> Result<Array> {
        let same_type = sys::mlx_optional_dtype { value: sys::mlx_dtype::MLX_FLOAT32, has_value: false };
        Array::build(|res, s| unsafe { sys::mlx_cumprod_axis(res, self.raw, axis, reverse, inclusive, same_type, s) })
    }

    /// Running maximum along `axis`; `reverse` and `inclusive` as for [`Array::cumsum`].
    pub fn cummax(&self, axis: i32, reverse: bool, inclusive: bool) -> Result<Array> {
        self.scan(axis, reverse, inclusive, sys::mlx_cummax_axis)
    }

    /// Running minimum along `axis`; `reverse` and `inclusive` as for [`Array::cumsum`].
    pub fn cummin(&self, axis: i32, reverse: bool, inclusive: bool) -> Result<Array> {
        self.scan(axis, reverse, inclusive, sys::mlx_cummin_axis)
    }

    /// Running [`Array::logsumexp`] along `axis`: the logarithm of the running sum of the
    /// exponentials, computed without overflow; `reverse` and `inclusive` as for
    /// [`Array::cumsum`].
    pub fn logcumsumexp(&self, axis: i32, reverse: bool, inclusive: bool) -> Result<Array> {
        self.scan(axis, reverse, inclusive, sys::mlx_logcumsumexp_axis)
    }

    fn scan(&self, axis: i32, reverse: bool, inclusive: bool, op: Scan) -> Result<Array> {
        Array::build(|res, s| unsafe { op(res, self.raw, axis, reverse, inclusive, s) })
    }

    /// The median of the elements: the middle one in sorted order, or the mean of the two in the
    /// middle of an even number. The result is float32 for integer arrays. Not a number where any
    /// element is.
    pub fn median(&self, axis: Option<i32>, keep_dims: bool) -> Result<Array> {
        self.reduce(axis, keep_dims, sys::mlx_median, sys::mlx_median_axis)
    }

    /// [`Array::median`] over several axes at once.
    pub fn median_axes(&self, axes: &[i32], keep_dims: bool) -> Result<Array> {
        self.reduce_axes(axes, keep_dims, sys::mlx_median_axes)
    }

    /// How many elements are not zero, as int32.
    pub fn count_nonzero(&self, axis: Option<i32>, keep_dims: bool) -> Result<Array> {
        self.reduce(axis, keep_dims, sys::mlx_count_nonzero, sys::mlx_count_nonzero_axis)
    }

    /// [`Array::count_nonzero`] over several axes at once.
    pub fn count_nonzero_axes(&self, axes: &[i32], keep_dims: bool) -> Result<Array> {
        self.reduce_axes(axes, keep_dims, sys::mlx_count_nonzero_axes)
    }

    /// The differences between neighbouring elements along `axis`, `a[i + 1] - a[i]`, taken `n`
    /// times over; the axis gets shorter by `n`.
    pub fn diff(&self, n: i32, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_diff(res, self.raw, n, axis, s) })
    }

    /// The sum of diagonal `offset` of the matrices that `axis1` and `axis2` span, in this
    /// array's element type; `a.trace(0, 0, 1)` is the trace of a matrix.
    pub fn trace(&self, offset: i32, axis1: i32, axis2: i32) -> Result<Array> {
        let Some(dtype) = self.dtype() else {
            return Err(Error::new("trace of an array of an element type that is not listed"));
        };
        Array::build(|res, s| unsafe { sys::mlx_trace_axes(res, self.raw, offset, axis1, axis2, dtype.raw(), s) })
    }

    /// For each element of `values`, the position in this array, a one-dimensional array in
    /// ascending order, at which it would be inserted to keep the order, as uint32 in the shape of
    /// `values`. Among elements equal to the value the position is before them, or after them
    /// with `right`: the number of elements less than the value, or not greater than it.
    pub fn searchsorted(&self, values: &Array, right: bool) -> Result<Array> {
        let side = if right { c"right" } else { c"left" };
        Array::build(|res, s| unsafe { sys::mlx_searchsorted(res, self.raw, values.raw, side.as_ptr(), s) })
    }

    /// The distinct values of the flattened array in ascending order, in a result of `size`
    /// elements.
    ///
    /// The number of distinct values is only known once the array is computed, and a shape cannot
    /// wait for that: the caller gives the size. When there are fewer distinct values the rest is
    /// `fill_value` (the smallest value of the array when `None`); when there are more, the
    /// largest are left out. [`Array::unique_all`] also gives the counts, which say how many
    /// entries are real.
    pub fn unique(&self, size: i32, fill_value: Option<&Array>) -> Result<Array> {
        let mut parts = self.unique_parts(size, fill_value, false)?.into_iter();
        parts.next().ok_or_else(|| Error::new("MLX returned no array from unique"))
    }

    /// [`Array::unique`] with, for each value, where it first occurs and how often, and for each
    /// element of the array, which of the values it is.
    pub fn unique_all(&self, size: i32, fill_value: Option<&Array>) -> Result<Unique> {
        let mut parts = self.unique_parts(size, fill_value, true)?.into_iter();
        match (parts.next(), parts.next(), parts.next(), parts.next()) {
            (Some(values), Some(index), Some(inverse), Some(counts)) => Ok(Unique { values, index, inverse, counts }),
            _ => Err(Error::new("MLX returned fewer than four arrays from unique")),
        }
    }

    fn unique_parts(&self, size: i32, fill_value: Option<&Array>, all: bool) -> Result<Vec<Array>> {
        let mut out = ArrayList::empty();
        let stream = crate::array::Stream::current();
        check(unsafe {
            sys::mlx_unique(&mut out.raw, self.raw, size, all, all, all, Array::raw_or_null(fill_value), stream.raw)
        })?;
        out.arrays()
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

    /// [`Array::softmax`] computed in float32 for float16 and bfloat16 inputs, and given back in
    /// their type: what routers and attention over many positions use (`precise=True` in Python).
    pub fn softmax_precise(&self, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_softmax_axis(res, self.raw, axis, true, s) })
    }
}

/// What [`Array::unique_all`] gives: the distinct values of an array and how they relate to it.
#[derive(Debug, Clone)]
pub struct Unique {
    /// The distinct values in ascending order, padded or cut to the size asked for
    pub values: Array,
    /// For each value, the position in the flattened array where it first occurs, as uint32; for
    /// padding, the position of the smallest value
    pub index: Array,
    /// For each element of the array, the position of its value in `values`, as uint32 in the
    /// array's shape; elements whose value was cut off point at the last entry
    pub inverse: Array,
    /// How often each value occurs, as int32; 0 for padding
    pub counts: Array,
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

/// The product of two arrays summed over the last `axes` axes of `a` and the first `axes` of `b`,
/// in order: 0 is the outer product, 1 the matrix product for matrices, 2 (Python's default) sums
/// over two pairs of axes.
pub fn tensordot(a: &Array, b: &Array, axes: i32) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_tensordot_axis(res, a.raw, b.raw, axes, s) })
}

/// The product of two arrays summed over the pairs of axes `axes_a[i]` of `a` and `axes_b[i]` of
/// `b`, which must have equal lengths. The result has the remaining axes of `a` followed by those
/// of `b`.
pub fn tensordot_axes(a: &Array, b: &Array, axes_a: &[i32], axes_b: &[i32]) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_tensordot(res, a.raw, b.raw, axes_a.as_ptr(), axes_a.len(), axes_b.as_ptr(), axes_b.len(), s)
    })
}

/// The outer product of two vectors: element `[i, j]` is `a[i] * b[j]`. Arrays of more dimensions
/// are flattened first.
pub fn outer(a: &Array, b: &Array) -> Result<Array> {
    // MLX takes vectors only since 0.33
    let (a, b) = (a.reshape(&[-1])?, b.reshape(&[-1])?);
    Array::build(|res, s| unsafe { sys::mlx_outer(res, a.raw, b.raw, s) })
}

/// The inner product: of two vectors, the sum of the products of their elements; of arrays of more
/// dimensions, that sum over their last axes, for every combination of the others.
pub fn inner(a: &Array, b: &Array) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_inner(res, a.raw, b.raw, s) })
}

/// The dot product of the vectors along `axis`: the sum over that axis of the products of the
/// elements, the other axes broadcast against each other. The first array's elements are
/// conjugated when they are complex.
pub fn vecdot(a: &Array, b: &Array, axis: i32) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_vecdot(res, a.raw, b.raw, axis, s) })
}

/// `alpha * (a @ b) + beta * c` as one operation: a linear layer's product and bias.
pub fn addmm(c: &Array, a: &Array, b: &Array, alpha: f32, beta: f32) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_addmm(res, c.raw, a.raw, b.raw, alpha, beta, s) })
}

/// The Kronecker product: every element of `a` times the whole of `b`, laid out as blocks. For
/// matrices `[m, n]` and `[p, q]` the result is `[m * p, n * q]`.
pub fn kron(a: &Array, b: &Array) -> Result<Array> {
    Array::build(|res, s| unsafe { sys::mlx_kron(res, a.raw, b.raw, s) })
}

/// The matrix product `a @ b` with whole blocks of `block_size` by `block_size` elements left
/// out, for matrices that are sparse by blocks: `mx.block_masked_mm`.
///
/// For `a` of shape `[.., m, k]` and `b` of shape `[.., k, n]`, a mask has one element per block,
/// the last block of an axis being the smaller one when the axis is not a multiple of
/// `block_size`:
///
/// - `mask_lhs`, `[.., ceil(m / block_size), ceil(k / block_size)]`: the blocks of `a` that are
///   read; the others count as zero.
/// - `mask_rhs`, `[.., ceil(k / block_size), ceil(n / block_size)]`: the same for `b`.
/// - `mask_out`, `[.., ceil(m / block_size), ceil(n / block_size)]`: the blocks of the result
///   that are computed; the others are zero.
///
/// A bool mask keeps the blocks where it is true. A mask of another element type is converted to
/// the result's and multiplies its blocks. Masks broadcast over the leading axes. Without any
/// mask this is [`Array::matmul`].
///
/// `block_size` has to be 32 or 64, and the product a real floating-point type; a vector on
/// either side is a matrix of one row or one column, as in `matmul`, and its masks have that
/// axis left out.
pub fn block_masked_mm(
    a: &Array,
    b: &Array,
    block_size: i32,
    mask_out: Option<&Array>,
    mask_lhs: Option<&Array>,
    mask_rhs: Option<&Array>,
) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_block_masked_mm(
            res,
            a.raw,
            b.raw,
            block_size,
            Array::raw_or_null(mask_out),
            Array::raw_or_null(mask_lhs),
            Array::raw_or_null(mask_rhs),
            s,
        )
    })
}

impl Array {
    /// The Walsh-Hadamard transform along the last axis: the array times the Hadamard matrix of
    /// that axis's length `n` (Sylvester's, as `scipy.linalg.hadamard` builds it, for a power of
    /// two), times `scale`. `None` is `1 / sqrt(n)`, which makes the transform orthonormal and
    /// its own inverse.
    ///
    /// The result is float32 unless the array is float16 or bfloat16, which are kept. MLX has the
    /// transform for `n = m * 2^k` with `m` of 1, 12, 20 or 28; another length, or a float64
    /// array, is an error when the result is evaluated, and an empty array is one here.
    pub fn hadamard_transform(&self, scale: Option<f32>) -> Result<Array> {
        let scale = sys::mlx_optional_float { value: scale.unwrap_or(0.0), has_value: scale.is_some() };
        Array::build(|res, s| unsafe { sys::mlx_hadamard_transform(res, self.raw, scale, s) })
    }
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

/// Two-dimensional convolution of `input`, `[batch, height, width, channels]`, with `weight`,
/// `[out_channels, kernel_height, kernel_width, channels / groups]`. Channels last, as everywhere
/// in MLX. `stride`, `padding` (zeros on both sides) and `dilation` are per spatial axis.
pub fn conv2d(
    input: &Array,
    weight: &Array,
    stride: [i32; 2],
    padding: [i32; 2],
    dilation: [i32; 2],
    groups: i32,
) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_conv2d(
            res,
            input.raw,
            weight.raw,
            stride[0],
            stride[1],
            padding[0],
            padding[1],
            dilation[0],
            dilation[1],
            groups,
            s,
        )
    })
}

/// Three-dimensional convolution of `input`, `[batch, depth, height, width, channels]`, with
/// `weight`, `[out_channels, kd, kh, kw, channels / groups]`: a patch embedding over video
/// frames, for instance.
pub fn conv3d(
    input: &Array,
    weight: &Array,
    stride: [i32; 3],
    padding: [i32; 3],
    dilation: [i32; 3],
    groups: i32,
) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_conv3d(
            res,
            input.raw,
            weight.raw,
            stride[0],
            stride[1],
            stride[2],
            padding[0],
            padding[1],
            padding[2],
            dilation[0],
            dilation[1],
            dilation[2],
            groups,
            s,
        )
    })
}

/// What [`conv_general`] takes besides its arrays, per spatial axis. Empty slices mean the
/// defaults (stride 1, no padding, no dilation).
#[derive(Debug, Clone, Copy, Default)]
pub struct ConvOptions<'a> {
    pub stride: &'a [i32],
    /// Zeros before each spatial axis
    pub padding_low: &'a [i32],
    /// Zeros after each spatial axis
    pub padding_high: &'a [i32],
    /// Spacing between the kernel's taps
    pub kernel_dilation: &'a [i32],
    /// Spacing put between the input's elements (zeros in between), as a transposed convolution
    /// does
    pub input_dilation: &'a [i32],
    pub groups: i32,
    /// Correlation when false (what the other convolutions compute), convolution with the kernel
    /// flipped when true
    pub flip: bool,
}

/// A convolution over any number of spatial axes, with every option: different padding before
/// and after, kernel and input dilation, groups, a flipped kernel.
pub fn conv_general(input: &Array, weight: &Array, options: &ConvOptions<'_>) -> Result<Array> {
    let spatial = input.ndim().saturating_sub(2);
    let or = |given: &[i32], default: i32| if given.is_empty() { vec![default; spatial] } else { given.to_vec() };
    let (stride, low, high) = (or(options.stride, 1), or(options.padding_low, 0), or(options.padding_high, 0));
    let (kernel, dilation) = (or(options.kernel_dilation, 1), or(options.input_dilation, 1));
    let groups = options.groups.max(1);
    Array::build(|res, s| unsafe {
        sys::mlx_conv_general(
            res,
            input.raw,
            weight.raw,
            stride.as_ptr(),
            stride.len(),
            low.as_ptr(),
            low.len(),
            high.as_ptr(),
            high.len(),
            kernel.as_ptr(),
            kernel.len(),
            dilation.as_ptr(),
            dilation.len(),
            groups,
            options.flip,
            s,
        )
    })
}

/// Transposed one-dimensional convolution (the gradient of [`conv1d`]), for upsampling: `input`
/// `[batch, length, channels]`, `weight` `[out_channels, kernel, channels / groups]`.
/// `output_padding` adds positions at the end of the output, to reach a length a stride does not.
pub fn conv_transpose1d(
    input: &Array,
    weight: &Array,
    stride: i32,
    padding: i32,
    dilation: i32,
    output_padding: i32,
    groups: i32,
) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_conv_transpose1d(res, input.raw, weight.raw, stride, padding, dilation, output_padding, groups, s)
    })
}

/// Transposed two-dimensional convolution; see [`conv_transpose1d`] and [`conv2d`].
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose2d(
    input: &Array,
    weight: &Array,
    stride: [i32; 2],
    padding: [i32; 2],
    dilation: [i32; 2],
    output_padding: [i32; 2],
    groups: i32,
) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_conv_transpose2d(
            res,
            input.raw,
            weight.raw,
            stride[0],
            stride[1],
            padding[0],
            padding[1],
            dilation[0],
            dilation[1],
            output_padding[0],
            output_padding[1],
            groups,
            s,
        )
    })
}

/// Transposed three-dimensional convolution; see [`conv_transpose1d`] and [`conv3d`].
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose3d(
    input: &Array,
    weight: &Array,
    stride: [i32; 3],
    padding: [i32; 3],
    dilation: [i32; 3],
    output_padding: [i32; 3],
    groups: i32,
) -> Result<Array> {
    Array::build(|res, s| unsafe {
        sys::mlx_conv_transpose3d(
            res,
            input.raw,
            weight.raw,
            stride[0],
            stride[1],
            stride[2],
            padding[0],
            padding[1],
            padding[2],
            dilation[0],
            dilation[1],
            dilation[2],
            output_padding[0],
            output_padding[1],
            output_padding[2],
            groups,
            s,
        )
    })
}
