use mlx_rt_sys as sys;

use crate::array::Array;
use crate::error::{check, Result};

/// Element types.
///
/// Complex64 (two float32 per element) is what the Fourier transforms ([`crate::fft`]) give;
/// [`Array::real`] and [`Array::imag`] read its parts.
///
/// Float64 exists but only on the CPU: creating and reading such an array works, computing with one
/// on the GPU is an error.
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
/// come back out: `bool`, the 8 to 64 bit integers, `f32` and `f64`.
///
/// Float16 and bfloat16 have no Rust type; convert with [`Array::astype`] to read them.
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
