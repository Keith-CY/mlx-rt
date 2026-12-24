use mlx_rt_sys as sys;

use crate::array::Array;
use crate::error::{check, Result};

/// Element types.
///
/// Complex64 (two float32 per element) is what the Fourier transforms ([`crate::fft`]) give;
/// [`Array::real`] and [`Array::imag`] read its parts, and [`Complex`] is its host type.
/// [`F16`] and [`Bf16`] are the host types of float16 and bfloat16.
///
/// Float64 exists but only on the CPU: creating and reading such an array works, computing with one
/// on the GPU is an error, and inside [`on_cpu`](crate::on_cpu) it is computed with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bool,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    Int8,
    Int16,
    Int32,
    Int64,
    Float16,
    Bfloat16,
    Float32,
    Float64,
    Complex64,
}

impl Dtype {
    pub(crate) fn raw(self) -> sys::mlx_dtype {
        use sys::mlx_dtype::*;
        match self {
            Dtype::Bool => MLX_BOOL,
            Dtype::Uint8 => MLX_UINT8,
            Dtype::Uint16 => MLX_UINT16,
            Dtype::Uint32 => MLX_UINT32,
            Dtype::Uint64 => MLX_UINT64,
            Dtype::Int8 => MLX_INT8,
            Dtype::Int16 => MLX_INT16,
            Dtype::Int32 => MLX_INT32,
            Dtype::Int64 => MLX_INT64,
            Dtype::Float16 => MLX_FLOAT16,
            Dtype::Bfloat16 => MLX_BFLOAT16,
            Dtype::Float32 => MLX_FLOAT32,
            Dtype::Float64 => MLX_FLOAT64,
            Dtype::Complex64 => MLX_COMPLEX64,
        }
    }

    pub(crate) fn from_raw(raw: sys::mlx_dtype) -> Option<Dtype> {
        use sys::mlx_dtype::*;
        Some(match raw {
            MLX_BOOL => Dtype::Bool,
            MLX_UINT8 => Dtype::Uint8,
            MLX_UINT16 => Dtype::Uint16,
            MLX_UINT32 => Dtype::Uint32,
            MLX_UINT64 => Dtype::Uint64,
            MLX_INT8 => Dtype::Int8,
            MLX_INT16 => Dtype::Int16,
            MLX_INT32 => Dtype::Int32,
            MLX_INT64 => Dtype::Int64,
            MLX_FLOAT16 => Dtype::Float16,
            MLX_BFLOAT16 => Dtype::Bfloat16,
            MLX_FLOAT32 => Dtype::Float32,
            MLX_FLOAT64 => Dtype::Float64,
            MLX_COMPLEX64 => Dtype::Complex64,
        })
    }

    /// The element type a safetensors header names (`F32`, `BF16`, `U32`), if it is one MLX
    /// reads from a file.
    pub fn from_safetensors(name: &str) -> Option<Dtype> {
        crate::table::dtype_of(name)
    }

    /// The name a safetensors header has for this element type, if it has one.
    pub fn safetensors_name(self) -> Option<&'static str> {
        Some(crate::table::name_of(self)).filter(|name| !name.is_empty())
    }

    /// Bytes one element takes.
    pub fn size(self) -> usize {
        match self {
            Dtype::Bool | Dtype::Uint8 | Dtype::Int8 => 1,
            Dtype::Uint16 | Dtype::Int16 | Dtype::Float16 | Dtype::Bfloat16 => 2,
            Dtype::Uint32 | Dtype::Int32 | Dtype::Float32 => 4,
            Dtype::Uint64 | Dtype::Int64 | Dtype::Float64 | Dtype::Complex64 => 8,
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A Rust type that is the element type of some [`Dtype`], so slices of it can go into an array and
/// come back out: `bool`, the 8 to 64 bit integers, `f32` and `f64`, and this library's [`F16`],
/// [`Bf16`] and [`Complex`] for the element types Rust has no type of its own for.
///
/// With the `half` cargo feature, `half::f16` and `half::bf16` are elements too (of float16 and
/// bfloat16), and with the `num-complex` feature `num_complex::Complex<f32>` (of complex64), so
/// that slices of those crates' types go in and come out as they are.
pub trait Element: Copy + sealed::Sealed + 'static {
    const DTYPE: Dtype;

    /// The values of an evaluated array of this type, or null.
    #[doc(hidden)]
    fn data(array: &Array) -> *const Self;

    /// The value of a one-element array of this type.
    #[doc(hidden)]
    fn item(array: &Array) -> Result<Self>;
}

/// One `Element` implementation per type: they differ only in the names of the mlx-c accessors.
macro_rules! element {
    ($type:ty, $dtype:ident, $data:ident, $item:ident) => {
        impl sealed::Sealed for $type {}
        impl Element for $type {
            const DTYPE: Dtype = Dtype::$dtype;

            fn data(array: &Array) -> *const Self {
                unsafe { sys::$data(array.raw) }
            }

            fn item(array: &Array) -> Result<Self> {
                let mut value = <$type>::default();
                check(unsafe { sys::$item(&mut value, array.raw) })?;
                Ok(value)
            }
        }
    };
}

/// The element types whose mlx-c accessors are declared with a C type that Rust does not have
/// (`__fp16`, `__bf16`, `float _Complex`): the Rust type has the same size and layout, and the
/// pointers are cast.
macro_rules! element_as {
    ($type:ty, $dtype:ident, $data:ident, $item:ident, $zero:expr) => {
        impl sealed::Sealed for $type {}
        impl Element for $type {
            const DTYPE: Dtype = Dtype::$dtype;

            fn data(array: &Array) -> *const Self {
                unsafe { sys::$data(array.raw) }.cast()
            }

            fn item(array: &Array) -> Result<Self> {
                let mut value: $type = $zero;
                check(unsafe { sys::$item((&mut value as *mut $type).cast(), array.raw) })?;
                Ok(value)
            }
        }
    };
}

/// A half-precision number (IEEE 754 binary16: [`Dtype::Float16`]) as its 16 bits, for creating
/// float16 arrays from host values and reading them back. Rust has no stable type for it; this
/// one holds a value and converts, and does no arithmetic.
///
/// ```
/// use mlx_rt::{Array, Dtype, F16};
///
/// let halves = [F16::from_f32(0.5), F16::from_f32(-2.0)];
/// let x = Array::from_slice(&halves, &[2]).unwrap();
/// assert_eq!(x.dtype(), Some(Dtype::Float16));
/// let doubled = x.add(&x).unwrap().to_vec::<F16>().unwrap();
/// assert_eq!(doubled[1].to_f32(), -4.0);
/// ```
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct F16(u16);

impl F16 {
    /// The number with these bits: sign, five bits of exponent, ten of mantissa.
    pub const fn from_bits(bits: u16) -> F16 {
        F16(bits)
    }

    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// The half-precision number nearest to `value`, ties to the even one, as the processor and
    /// MLX round: above 65520 in magnitude it is infinite, below 2^-25 zero.
    pub fn from_f32(value: f32) -> F16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xff) as i32 - 127;
        let mantissa = bits & 0x007f_ffff;
        if exponent == 128 {
            // infinite, or not a number: made quiet, with the top of what it carried
            let carried = if mantissa == 0 { 0 } else { 0x0200 | (mantissa >> 13) as u16 };
            return F16(sign | 0x7c00 | carried);
        }
        if exponent > 15 {
            return F16(sign | 0x7c00);
        }
        if exponent < -25 {
            return F16(sign);
        }
        // what is kept, in units of the last place of the result, and what is dropped below it
        let (kept, dropped, tie) = if exponent >= -14 {
            ((((exponent + 15) as u32) << 10) | (mantissa >> 13), mantissa & 0x1fff, 0x1000)
        } else {
            // subnormal: the leading one is written out, in units of 2^-24
            let whole = mantissa | 0x0080_0000;
            let shift = (-exponent - 1) as u32;
            (whole >> shift, whole & ((1 << shift) - 1), 1 << (shift - 1))
        };
        // rounding up carries into the exponent, up to infinity, as it should
        let up = dropped > tie || (dropped == tie && kept & 1 == 1);
        F16(sign | (kept + up as u32) as u16)
    }

    /// The same number in single precision; every half-precision number has one.
    pub fn to_f32(self) -> f32 {
        let bits = self.0 as u32;
        let sign = (bits & 0x8000) << 16;
        let (exponent, mantissa) = ((bits >> 10) & 0x1f, bits & 0x3ff);
        let magnitude = match exponent {
            // zero and the subnormals: whole multiples of 2^-24
            0 => (mantissa as f32 * (1.0 / 16_777_216.0)).to_bits(),
            0x1f => 0x7f80_0000 | (mantissa << 13),
            _ => ((exponent + 112) << 23) | (mantissa << 13),
        };
        f32::from_bits(sign | magnitude)
    }
}

/// A bfloat16 number ([`Dtype::Bfloat16`]: the upper 16 bits of an `f32`) as its bits, for
/// creating bfloat16 arrays from host values and reading them back; see [`F16`].
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct Bf16(u16);

impl Bf16 {
    /// The number with these bits: sign, eight bits of exponent, seven of mantissa.
    pub const fn from_bits(bits: u16) -> Bf16 {
        Bf16(bits)
    }

    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// The bfloat16 number nearest to `value`, ties to the even one, as MLX rounds.
    pub fn from_f32(value: f32) -> Bf16 {
        if value.is_nan() {
            return Bf16(0x7fc0);
        }
        let bits = value.to_bits();
        Bf16(((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16)
    }

    /// The same number in single precision.
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }
}

/// What the two 16-bit types share: they compare and print as the numbers they hold.
macro_rules! sixteen_bits {
    ($type:ident) => {
        impl From<$type> for f32 {
            fn from(value: $type) -> f32 {
                value.to_f32()
            }
        }

        impl From<$type> for f64 {
            fn from(value: $type) -> f64 {
                value.to_f32() as f64
            }
        }

        impl PartialEq for $type {
            /// As numbers: zero equals negative zero, and what is not a number equals nothing.
            fn eq(&self, other: &Self) -> bool {
                self.to_f32() == other.to_f32()
            }
        }

        impl PartialOrd for $type {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                self.to_f32().partial_cmp(&other.to_f32())
            }
        }

        impl std::fmt::Debug for $type {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                std::fmt::Debug::fmt(&self.to_f32(), f)
            }
        }

        impl std::fmt::Display for $type {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                std::fmt::Display::fmt(&self.to_f32(), f)
            }
        }
    };
}

sixteen_bits!(F16);
sixteen_bits!(Bf16);

/// A complex number of two `f32` ([`Dtype::Complex64`]), for creating complex arrays from host
/// values and reading them back, such as what the Fourier transforms give.
///
/// ```
/// use mlx_rt::{fft, Array, Complex};
///
/// let x = Array::from_f32(&[1.0, 0.0, -1.0, 0.0], &[4]).unwrap();
/// let spectrum = fft::fft(&x, None, -1, fft::Norm::Backward).unwrap().to_vec::<Complex>().unwrap();
/// assert_eq!(spectrum[1], Complex::new(2.0, 0.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Complex {
    /// The real part
    pub re: f32,
    /// The imaginary part
    pub im: f32,
}

impl Complex {
    pub const fn new(re: f32, im: f32) -> Complex {
        Complex { re, im }
    }
}

element_as!(F16, Float16, mlx_array_data_float16, mlx_array_item_float16, F16(0));
element_as!(Bf16, Bfloat16, mlx_array_data_bfloat16, mlx_array_item_bfloat16, Bf16(0));
element_as!(Complex, Complex64, mlx_array_data_complex64, mlx_array_item_complex64, Complex::new(0.0, 0.0));
// the same bits under the types of the crates most programs already use for them
#[cfg(feature = "half")]
element_as!(half::f16, Float16, mlx_array_data_float16, mlx_array_item_float16, half::f16::ZERO);
#[cfg(feature = "half")]
element_as!(half::bf16, Bfloat16, mlx_array_data_bfloat16, mlx_array_item_bfloat16, half::bf16::ZERO);
#[cfg(feature = "num-complex")]
element_as!(
    num_complex::Complex<f32>,
    Complex64,
    mlx_array_data_complex64,
    mlx_array_item_complex64,
    num_complex::Complex::new(0.0, 0.0)
);

element!(bool, Bool, mlx_array_data_bool, mlx_array_item_bool);
element!(u8, Uint8, mlx_array_data_uint8, mlx_array_item_uint8);
element!(u16, Uint16, mlx_array_data_uint16, mlx_array_item_uint16);
element!(u32, Uint32, mlx_array_data_uint32, mlx_array_item_uint32);
element!(u64, Uint64, mlx_array_data_uint64, mlx_array_item_uint64);
element!(i8, Int8, mlx_array_data_int8, mlx_array_item_int8);
element!(i16, Int16, mlx_array_data_int16, mlx_array_item_int16);
element!(i32, Int32, mlx_array_data_int32, mlx_array_item_int32);
element!(i64, Int64, mlx_array_data_int64, mlx_array_item_int64);
element!(f32, Float32, mlx_array_data_float32, mlx_array_item_float32);
element!(f64, Float64, mlx_array_data_float64, mlx_array_item_float64);
