//! Operations that rearrange, select or join elements without computing new values.
use mlx_rt_sys as sys;

use crate::array::Array;
use crate::error::{check, Error, Result};

impl Array {
    /// The same elements in row-major order under another shape. One dimension may be -1 and is
    /// then worked out from the others.
    pub fn reshape(&self, shape: &[i32]) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_reshape(res, self.raw, shape.as_ptr(), shape.len(), s) })
    }

    /// The axes in reverse order.
    pub fn transpose(&self) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_transpose(res, self.raw, s) })
    }

    /// The axes in the given order: axis `i` of the result is axis `axes[i]` of this array.
    pub fn transpose_axes(&self, axes: &[i32]) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_transpose_axes(res, self.raw, axes.as_ptr(), axes.len(), s) })
    }

    /// Two axes exchanged.
    pub fn swap_axes(&self, axis1: i32, axis2: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_swapaxes(res, self.raw, axis1, axis2, s) })
    }

    /// A new axis of length one at position `axis` of the result.
    pub fn expand_dims(&self, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_expand_dims(res, self.raw, axis, s) })
    }

    /// Every axis of length one removed.
    pub fn squeeze(&self) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_squeeze(res, self.raw, s) })
    }

    /// The given axes removed; each must have length one.
    pub fn squeeze_axes(&self, axes: &[i32]) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_squeeze_axes(res, self.raw, axes.as_ptr(), axes.len(), s) })
    }

    /// `parts` pieces of equal length along `axis`; the length of that axis must divide evenly.
    pub fn split(&self, parts: i32, axis: i32) -> Result<Vec<Array>> {
        let mut out = ArrayList::empty();
        let stream = crate::array::Stream::default_gpu();
        check(unsafe { sys::mlx_split(&mut out.raw, self.raw, parts, axis, stream.raw) })?;
        out.arrays()
    }

    /// Pieces along `axis` cut at the given positions: `[2, 5]` gives elements 0..2, 2..5 and 5 to
    /// the end.
    pub fn split_at(&self, positions: &[i32], axis: i32) -> Result<Vec<Array>> {
        let mut out = ArrayList::empty();
        let stream = crate::array::Stream::default_gpu();
        check(unsafe {
            sys::mlx_split_sections(&mut out.raw, self.raw, positions.as_ptr(), positions.len(), axis, stream.raw)
        })?;
        out.arrays()
    }

    /// Elements `start[i], start[i] + step[i], ...` before `stop[i]` along every axis `i`, as in
    /// Python's `a[start:stop:step]`. Each of the three slices needs one entry per axis. Negative
    /// positions count from the end; positions past the end are clamped.
    pub fn slice(&self, start: &[i32], stop: &[i32], step: &[i32]) -> Result<Array> {
        Array::build(|res, s| unsafe {
            sys::mlx_slice(
                res,
                self.raw,
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                step.as_ptr(),
                step.len(),
                s,
            )
        })
    }

    /// [`Array::slice`] along one axis, with every other axis kept whole.
    pub fn slice_axis(&self, axis: i32, start: i32, stop: i32, step: i32) -> Result<Array> {
        let shape = self.shape();
        let rank = shape.len() as i32;
        let at = if axis < 0 { axis + rank } else { axis };
        if at < 0 || at >= rank {
            return Err(Error::new(format!("axis {axis} is out of range for shape {shape:?}")));
        }
        let mut starts = vec![0; shape.len()];
        let mut stops = shape;
        let mut steps = vec![1; starts.len()];
        starts[at as usize] = start;
        stops[at as usize] = stop;
        steps[at as usize] = step;
        self.slice(&starts, &stops, &steps)
    }

    /// The entries of this array along `axis` picked by an integer array: the result has the shape
    /// of this array with that axis replaced by the shape of `indices`.
    pub fn take(&self, indices: &Array, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_take_axis(res, self.raw, indices.raw, axis, s) })
    }

    /// One element per position of `indices`, which has the rank of this array: along `axis` the
    /// index comes from `indices`, along the other axes it is the position itself.
    pub fn take_along_axis(&self, indices: &Array, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_take_along_axis(res, self.raw, indices.raw, axis, s) })
    }

    /// Every element repeated `repeats` times in a row along `axis`: `[1, 2]` twice is
    /// `[1, 1, 2, 2]`.
    pub fn repeat(&self, repeats: i32, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_repeat_axis(res, self.raw, repeats, axis, s) })
    }

    /// The whole array laid out `reps[i]` times along axis `i`: `[1, 2]` twice is `[1, 2, 1, 2]`.
    /// When `reps` is shorter than the rank it applies to the last axes; when longer, axes of
    /// length one are added in front.
    pub fn tile(&self, reps: &[i32]) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_tile(res, self.raw, reps.as_ptr(), reps.len(), s) })
    }

    /// The array with `widths[i].0` elements added before and `widths[i].1` after along axis `i`,
    /// all holding `value`. `widths` needs one pair per axis.
    pub fn pad(&self, widths: &[(i32, i32)], value: &Array) -> Result<Array> {
        if widths.len() != self.ndim() {
            return Err(Error::new(format!(
                "{} pairs of pad widths for an array of {} dimensions",
                widths.len(),
                self.ndim()
            )));
        }
        let axes: Vec<i32> = (0..widths.len() as i32).collect();
        let before: Vec<i32> = widths.iter().map(|w| w.0).collect();
        let after: Vec<i32> = widths.iter().map(|w| w.1).collect();
        Array::build(|res, s| unsafe {
            sys::mlx_pad(
                res,
                self.raw,
                axes.as_ptr(),
                axes.len(),
                before.as_ptr(),
                before.len(),
                after.as_ptr(),
                after.len(),
                value.raw,
                c"constant".as_ptr(),
                s,
            )
        })
    }

    /// The matrix with the elements above diagonal `k` set to zero; `k` is 0 for the main
    /// diagonal, positive above it. On an array of more dimensions, each matrix of the last two.
    pub fn tril(&self, k: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_tril(res, self.raw, k, s) })
    }

    /// The matrix with the elements below diagonal `k` set to zero.
    pub fn triu(&self, k: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_triu(res, self.raw, k, s) })
    }

    /// The same values in a buffer of their own, laid out in row-major order. A slice shares the
    /// buffer of the array it was cut from and keeps all of it alive; a cache that holds on to the
    /// last few positions of a long array copies them out with this.
    pub fn contiguous(&self) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_contiguous(res, self.raw, false, s) })
    }

    /// This array repeated to fill a larger shape, by the usual broadcasting rules. No values are
    /// copied.
    pub fn broadcast_to(&self, shape: &[i32]) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_broadcast_to(res, self.raw, shape.as_ptr(), shape.len(), s) })
    }
}

/// The arrays joined along an existing axis; their other dimensions must agree.
pub fn concatenate(arrays: &[&Array], axis: i32) -> Result<Array> {
    let list = ArrayList::of(arrays);
    Array::build(|res, s| unsafe { sys::mlx_concatenate_axis(res, list.raw, axis, s) })
}

/// Arrays of one shape joined along a new axis at position `axis`.
pub fn stack(arrays: &[&Array], axis: i32) -> Result<Array> {
    let list = ArrayList::of(arrays);
    Array::build(|res, s| unsafe { sys::mlx_stack_axis(res, list.raw, axis, s) })
}

/// mlx-c's list of arrays, for the calls that take or return several. It holds its own references
/// and is freed on drop.
pub(crate) struct ArrayList {
    pub(crate) raw: sys::mlx_vector_array,
}

impl ArrayList {
    pub(crate) fn empty() -> Self {
        crate::error::install_handler();
        ArrayList { raw: unsafe { sys::mlx_vector_array_new() } }
    }

    pub(crate) fn of(arrays: &[&Array]) -> Self {
        let handles: Vec<sys::mlx_array> = arrays.iter().map(|a| a.raw).collect();
        ArrayList { raw: unsafe { sys::mlx_vector_array_new_data(handles.as_ptr(), handles.len()) } }
    }

    pub(crate) fn arrays(&self) -> Result<Vec<Array>> {
        let count = unsafe { sys::mlx_vector_array_size(self.raw) };
        let mut out = Vec::with_capacity(count);
        for index in 0..count {
            let mut array = Array::empty();
            check(unsafe { sys::mlx_vector_array_get(&mut array.raw, self.raw, index) })?;
            out.push(array);
        }
        Ok(out)
    }
}

impl Drop for ArrayList {
    fn drop(&mut self) {
        unsafe { sys::mlx_vector_array_free(self.raw) };
    }
}
