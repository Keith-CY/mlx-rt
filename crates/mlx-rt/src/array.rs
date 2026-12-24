use std::marker::PhantomData;

use mlx_rt_sys as sys;

use crate::dtype::{Dtype, Element};
use crate::error::{check, install_handler, Error, Result};

/// An n-dimensional array on the default device.
///
/// Operations are built on the calling thread's GPU stream, except inside [`crate::on_cpu`].
///
/// Dropping it releases MLX's reference, and with the last reference the memory behind it. Cloning
/// shares the data. Computation is lazy: nothing runs until [`Array::eval`] or a read such as
/// [`Array::to_vec`] or [`Array::item`].
///
/// The operations are in three groups: construction and reading (here), shapes (`reshape`, `slice`,
/// `concatenate`, ...) and arithmetic (`add`, `sum`, `softmax`, ...).
pub struct Array {
    pub(crate) raw: sys::mlx_array,
    /// MLX arrays belong to the thread that built them
    _not_send: PhantomData<*const ()>,
}

impl Array {
    fn wrap(raw: sys::mlx_array) -> Self {
        Array { raw, _not_send: PhantomData }
    }

    pub(crate) fn empty() -> Self {
        install_handler();
        Array::wrap(unsafe { sys::mlx_array_new() })
    }

    /// Runs one mlx-c operation that writes its result through a pointer, on the stream the
    /// calling thread builds on: its GPU stream, or inside [`crate::on_cpu`] its CPU stream.
    pub(crate) fn build(op: impl FnOnce(*mut sys::mlx_array, sys::mlx_stream) -> i32) -> Result<Array> {
        Array::build_on(Stream::current(), op)
    }

    /// Runs one mlx-c operation that writes its result through a pointer, on `stream`.
    pub(crate) fn build_on(
        stream: Stream,
        op: impl FnOnce(*mut sys::mlx_array, sys::mlx_stream) -> i32,
    ) -> Result<Array> {
        let mut out = Array::empty();
        check(op(&mut out.raw, stream.raw))?;
        Ok(out)
    }

    /// The handle of an argument mlx-c lets be absent: the array's own, or the null handle.
    pub(crate) fn raw_or_null(array: Option<&Array>) -> sys::mlx_array {
        match array {
            Some(array) => array.raw,
            None => sys::mlx_array { ctx: std::ptr::null_mut() },
        }
    }

    /// An array of the given shape holding a copy of `data`, with the element type of `T`.
    pub fn from_slice<T: Element>(data: &[T], shape: &[i32]) -> Result<Self> {
        install_handler();
        let count: i64 = shape.iter().map(|&d| d as i64).product();
        if shape.iter().any(|&d| d < 0) || count != data.len() as i64 {
            return Err(Error::new(format!("{} values do not fill shape {:?}", data.len(), shape)));
        }
        let raw = unsafe {
            sys::mlx_array_new_data(data.as_ptr().cast(), shape.as_ptr(), shape.len() as i32, T::DTYPE.raw())
        };
        if raw.ctx.is_null() {
            // mlx-c reported why through the handler and handed back nothing
            check(1)?;
        }
        Ok(Array::wrap(raw))
    }

    /// An array of the given shape and element type holding a copy of `bytes`, the values as they
    /// lie in memory (and in a safetensors file): how values of a type without a Rust type, such
    /// as bfloat16, come from a file read by hand.
    pub(crate) fn from_bytes(bytes: &[u8], shape: &[i32], dtype: Dtype) -> Result<Self> {
        install_handler();
        let count: i64 = shape.iter().map(|&d| d as i64).product();
        if shape.iter().any(|&d| d < 0) || count * dtype.size() as i64 != bytes.len() as i64 {
            return Err(Error::new(format!("{} bytes do not fill shape {shape:?} of {dtype:?}", bytes.len())));
        }
        if bytes.as_ptr() as usize % dtype.size() != 0 {
            return Err(Error::new(format!("bytes that do not start where a {dtype:?} can")));
        }
        let raw =
            unsafe { sys::mlx_array_new_data(bytes.as_ptr().cast(), shape.as_ptr(), shape.len() as i32, dtype.raw()) };
        if raw.ctx.is_null() {
            check(1)?;
        }
        Ok(Array::wrap(raw))
    }

    /// A float32 array of the given shape holding a copy of `data`.
    pub fn from_f32(data: &[f32], shape: &[i32]) -> Result<Self> {
        Array::from_slice(data, shape)
    }

    /// An int32 array of the given shape holding a copy of `data`.
    pub fn from_i32(data: &[i32], shape: &[i32]) -> Result<Self> {
        Array::from_slice(data, shape)
    }

    /// A zero-dimensional array holding one value.
    pub fn scalar<T: Element>(value: T) -> Result<Self> {
        Array::from_slice(&[value], &[])
    }

    /// An array of zeros.
    pub fn zeros(shape: &[i32], dtype: Dtype) -> Result<Self> {
        Array::build(|res, s| unsafe { sys::mlx_zeros(res, shape.as_ptr(), shape.len(), dtype.raw(), s) })
    }

    /// An array of ones.
    pub fn ones(shape: &[i32], dtype: Dtype) -> Result<Self> {
        Array::build(|res, s| unsafe { sys::mlx_ones(res, shape.as_ptr(), shape.len(), dtype.raw(), s) })
    }

    /// An array with every element equal to `value`, of the element type of `T`.
    pub fn full<T: Element>(shape: &[i32], value: T) -> Result<Self> {
        let value = Array::scalar(value)?;
        Array::build(|res, s| unsafe { sys::mlx_full(res, shape.as_ptr(), shape.len(), value.raw, T::DTYPE.raw(), s) })
    }

    /// `start`, `start + step`, ... up to but not including `stop`, as a one-dimensional array.
    pub fn arange(start: f64, stop: f64, step: f64, dtype: Dtype) -> Result<Self> {
        Array::build(|res, s| unsafe { sys::mlx_arange(res, start, stop, step, dtype.raw(), s) })
    }

    pub fn shape(&self) -> Vec<i32> {
        let n = unsafe { sys::mlx_array_ndim(self.raw) };
        (0..n).map(|axis| unsafe { sys::mlx_array_dim(self.raw, axis as i32) }).collect()
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        unsafe { sys::mlx_array_ndim(self.raw) }
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        unsafe { sys::mlx_array_size(self.raw) }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The element type; `None` for a type [`Dtype`] does not list.
    pub fn dtype(&self) -> Option<Dtype> {
        Dtype::from_raw(unsafe { sys::mlx_array_dtype(self.raw) })
    }

    /// The same values converted to another element type.
    pub fn astype(&self, dtype: Dtype) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_astype(res, self.raw, dtype.raw(), s) })
    }

    /// Runs the computation this array stands for.
    pub fn eval(&self) -> Result<()> {
        crate::eval::probe::mark(b'i');
        let out = check(unsafe { sys::mlx_array_eval(self.raw) });
        crate::eval::probe::mark(b'I');
        out
    }

    /// Evaluates and copies the values out in row-major order. The array's element type must be the
    /// one of `T`; use [`Array::astype`] first if it is not.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        if self.dtype() != Some(T::DTYPE) {
            return Err(Error::new(format!("reading {:?} values from an array of {:?}", T::DTYPE, self.dtype())));
        }
        self.eval()?;
        // A transpose, a strided slice or a broadcast is a view: it shares the buffer of the array
        // it was made from and its elements are not laid out one after another. Copy those first.
        let mut packed = false;
        check(unsafe { sys::_mlx_array_is_row_contiguous(&mut packed, self.raw) })?;
        if !packed {
            // float64 is computed on the CPU alone, so its copy is made there wherever the caller is
            let stream = match T::DTYPE == Dtype::Float64 && crate::cpu::available() {
                true => Stream::default_cpu(),
                false => Stream::current(),
            };
            let copy = Array::build_on(stream, |res, s| unsafe { sys::mlx_contiguous(res, self.raw, false, s) })?;
            copy.eval()?;
            return copy.read();
        }
        self.read()
    }

    /// Copies out the values of an evaluated array whose elements are laid out in order.
    fn read<T: Element>(&self) -> Result<Vec<T>> {
        if self.is_empty() {
            return Ok(Vec::new());
        }
        let data = T::data(self);
        if data.is_null() {
            check(1)?;
            return Err(Error::new("MLX returned no data for an evaluated array"));
        }
        Ok(unsafe { std::slice::from_raw_parts(data, self.len()) }.to_vec())
    }

    /// The bytes of the array's values in row-major order, where MLX keeps them: the array that
    /// holds them (this one's bytes viewed as uint8, or a copy when its elements are not laid out
    /// in order), their address and their number. Evaluates. The bytes stay where they are, and
    /// unchanged, for as long as the array returned is kept and nothing is computed from it: what
    /// lets another thread read them while this one keeps the array.
    pub(crate) fn bytes(&self) -> Result<(Array, *const u8, usize)> {
        let mut bytes = self.view(Dtype::Uint8)?;
        bytes.eval()?;
        let mut packed = false;
        check(unsafe { sys::_mlx_array_is_row_contiguous(&mut packed, bytes.raw) })?;
        if !packed {
            let copy = Array::build(|res, s| unsafe { sys::mlx_contiguous(res, bytes.raw, false, s) })?;
            copy.eval()?;
            bytes = copy;
        }
        let len = bytes.len();
        if len == 0 {
            return Ok((bytes, std::ptr::NonNull::<u8>::dangling().as_ptr().cast_const(), 0));
        }
        let data = <u8 as Element>::data(&bytes);
        if data.is_null() {
            check(1)?;
            return Err(Error::new("MLX returned no data for an evaluated array"));
        }
        Ok((bytes, data, len))
    }

    /// [`Array::to_vec`] for float32.
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        self.to_vec()
    }

    /// [`Array::to_vec`] for int32.
    pub fn to_vec_i32(&self) -> Result<Vec<i32>> {
        self.to_vec()
    }

    /// Evaluates an array of exactly one element and returns it. Unlike [`Array::to_vec`] the value
    /// is converted, as by [`Array::astype`], when the array has another element type.
    pub fn item<T: Element>(&self) -> Result<T> {
        // mlx-c reads the element's bytes as the type asked for, whatever the array holds
        crate::eval::probe::mark(b'i');
        let out = if self.dtype() == Some(T::DTYPE) { T::item(self) } else { T::item(&self.astype(T::DTYPE)?) };
        crate::eval::probe::mark(b'I');
        out
    }

    /// [`Array::item`] as `f32`.
    pub fn item_f32(&self) -> Result<f32> {
        self.item()
    }

    /// [`Array::item`] as `i32`.
    pub fn item_i32(&self) -> Result<i32> {
        self.item()
    }
}

impl Clone for Array {
    /// Another handle to the same data; no values are copied.
    fn clone(&self) -> Self {
        let mut out = Array::empty();
        // setting a fresh handle from a live one cannot fail
        unsafe { sys::mlx_array_set(&mut out.raw, self.raw) };
        out
    }
}

impl Drop for Array {
    fn drop(&mut self) {
        unsafe { sys::mlx_array_free(self.raw) };
    }
}

impl std::fmt::Debug for Array {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Array(shape {:?}, {:?})", self.shape(), self.dtype())
    }
}

/// One of the calling thread's default streams, freed on drop.
pub(crate) struct Stream {
    pub(crate) raw: sys::mlx_stream,
}

impl Stream {
    /// The stream the calling thread builds its operations on: its GPU stream, or inside
    /// [`crate::on_cpu`] its CPU stream.
    pub(crate) fn current() -> Self {
        match crate::cpu::scoped() {
            true => Stream::default_cpu(),
            false => Stream::default_gpu(),
        }
    }

    /// The default GPU stream of the calling thread. The first one made in the process is MLX's
    /// first use of the GPU, which loads the shader library: the embedded one has to be with MLX
    /// by then, so this goes through `install_handler` like every other entry point.
    pub(crate) fn default_gpu() -> Self {
        install_handler();
        Stream { raw: unsafe { sys::mlx_default_gpu_stream_new() } }
    }

    /// The default CPU stream of the calling thread, for the operations MLX has only there.
    #[cfg(feature = "cpu")]
    pub(crate) fn default_cpu() -> Self {
        install_handler();
        Stream { raw: unsafe { sys::mlx_default_cpu_stream_new() } }
    }

    /// Without MLX's CPU backend MLX counts no CPU device and has no default CPU stream, but a
    /// CPU stream can still be made, and reading a file on it needs no CPU kernel. One per
    /// thread, made at its first use and kept, as MLX keeps its default streams: MLX's CPU
    /// streams belong to the thread that made them.
    #[cfg(not(feature = "cpu"))]
    pub(crate) fn default_cpu() -> Self {
        install_handler();
        thread_local! {
            static CPU: Stream = Stream {
                raw: unsafe {
                    let device = sys::mlx_device_new_type(sys::mlx_device_type::MLX_CPU, 0);
                    let stream = sys::mlx_stream_new_device(device);
                    sys::mlx_device_free(device);
                    stream
                },
            };
        }
        CPU.with(|cpu| {
            let mut copy = unsafe { sys::mlx_stream_new() };
            unsafe { sys::mlx_stream_set(&mut copy, cpu.raw) };
            Stream { raw: copy }
        })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { sys::mlx_stream_free(self.raw) };
    }
}
