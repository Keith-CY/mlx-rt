use std::marker::PhantomData;

use crate::error::{check, install_handler, Error, Result};

/// Element types. Only the ones the first cut needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Float32,
    Int32,
}

/// An n-dimensional array on the default device.
///
/// Dropping it releases MLX's reference, and with the last reference the memory behind it. Cloning
/// shares the data. Computation is lazy: nothing runs until [`Array::eval`] or a read such as
/// [`Array::to_vec_f32`].
pub struct Array {
    raw: mlx_rt_sys::mlx_array,
    /// MLX arrays belong to the thread that built them
    _not_send: PhantomData<*const ()>,
}

impl Array {
    fn wrap(raw: mlx_rt_sys::mlx_array) -> Self {
        Array { raw, _not_send: PhantomData }
    }

    fn empty() -> Self {
        install_handler();
        Array::wrap(unsafe { mlx_rt_sys::mlx_array_new() })
    }

    /// A float32 array of the given shape holding a copy of `data`.
    pub fn from_f32(data: &[f32], shape: &[i32]) -> Result<Self> {
        install_handler();
        let count: i64 = shape.iter().map(|&d| d as i64).product();
        if shape.iter().any(|&d| d < 0) || count != data.len() as i64 {
            return Err(Error::new(format!("{} values do not fill shape {:?}", data.len(), shape)));
        }
        let raw = unsafe {
            mlx_rt_sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as i32,
                mlx_rt_sys::mlx_dtype::MLX_FLOAT32,
            )
        };
        Ok(Array::wrap(raw))
    }

    pub fn shape(&self) -> Vec<i32> {
        let n = unsafe { mlx_rt_sys::mlx_array_ndim(self.raw) };
        (0..n).map(|axis| unsafe { mlx_rt_sys::mlx_array_dim(self.raw, axis as i32) }).collect()
    }

    pub fn len(&self) -> usize {
        unsafe { mlx_rt_sys::mlx_array_size(self.raw) }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dtype(&self) -> Option<Dtype> {
        match unsafe { mlx_rt_sys::mlx_array_dtype(self.raw) } {
            mlx_rt_sys::mlx_dtype::MLX_FLOAT32 => Some(Dtype::Float32),
            mlx_rt_sys::mlx_dtype::MLX_INT32 => Some(Dtype::Int32),
            _ => None,
        }
    }

    /// Element-wise sum, with broadcasting.
    pub fn add(&self, other: &Array) -> Result<Array> {
        self.binary(other, mlx_rt_sys::mlx_add)
    }

    /// Matrix product.
    pub fn matmul(&self, other: &Array) -> Result<Array> {
        self.binary(other, mlx_rt_sys::mlx_matmul)
    }

    fn binary(
        &self,
        other: &Array,
        op: unsafe extern "C" fn(*mut mlx_rt_sys::mlx_array, mlx_rt_sys::mlx_array, mlx_rt_sys::mlx_array, mlx_rt_sys::mlx_stream) -> i32,
    ) -> Result<Array> {
        let mut out = Array::empty();
        let stream = Stream::default_gpu();
        check(unsafe { op(&mut out.raw, self.raw, other.raw, stream.raw) })?;
        Ok(out)
    }

    /// Runs the computation this array stands for.
    pub fn eval(&self) -> Result<()> {
        check(unsafe { mlx_rt_sys::mlx_array_eval(self.raw) })
    }

    /// Evaluates and copies the values out. The array must be float32.
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        if self.dtype() != Some(Dtype::Float32) {
            return Err(Error::new("to_vec_f32 on an array that is not float32"));
        }
        self.eval()?;
        let data = unsafe { mlx_rt_sys::mlx_array_data_float32(self.raw) };
        if data.is_null() {
            return Err(Error::new("MLX returned no data for an evaluated array"));
        }
        Ok(unsafe { std::slice::from_raw_parts(data, self.len()) }.to_vec())
    }
}

impl Clone for Array {
    /// Another handle to the same data; no values are copied.
    fn clone(&self) -> Self {
        let mut out = Array::empty();
        // setting a fresh handle from a live one cannot fail
        unsafe { mlx_rt_sys::mlx_array_set(&mut out.raw, self.raw) };
        out
    }
}

impl Drop for Array {
    fn drop(&mut self) {
        unsafe { mlx_rt_sys::mlx_array_free(self.raw) };
    }
}

impl std::fmt::Debug for Array {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Array(shape {:?}, {:?})", self.shape(), self.dtype())
    }
}

/// The default GPU stream of the calling thread, freed on drop.
struct Stream {
    raw: mlx_rt_sys::mlx_stream,
}

impl Stream {
    fn default_gpu() -> Self {
        Stream { raw: unsafe { mlx_rt_sys::mlx_default_gpu_stream_new() } }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { mlx_rt_sys::mlx_stream_free(self.raw) };
    }
}
