//! Operations that rearrange, select or join elements without computing new values.
use std::ops::{Bound, RangeBounds};

use mlx_rt_sys as sys;

use crate::array::Array;
use crate::error::{check, Error, Result};

type Scatter = unsafe extern "C" fn(
    *mut sys::mlx_array,
    sys::mlx_array,
    sys::mlx_vector_array,
    sys::mlx_array,
    *const i32,
    usize,
    sys::mlx_stream,
) -> i32;

type SliceWrite = unsafe extern "C" fn(
    *mut sys::mlx_array,
    sys::mlx_array,
    sys::mlx_array,
    *const i32,
    usize,
    *const i32,
    usize,
    *const i32,
    usize,
    sys::mlx_stream,
) -> i32;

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
        let (starts, stops, steps) = self.along(axis, start, stop, step)?;
        self.slice(&starts, &stops, &steps)
    }

    /// The elements `range` along `axis`, every other axis kept whole: `a.range(1, 2..5)` is
    /// Python's `a[:, 2:5]`, `a.range(-1, ..3)` is `a[..., :3]`. Negative positions count from the
    /// end and positions past the end are clamped, as in [`Array::slice`].
    pub fn range(&self, axis: i32, range: impl RangeBounds<i32>) -> Result<Array> {
        let (start, stop) = ends(&range);
        match stop {
            Some(stop) => self.slice_axis(axis, start, stop, 1),
            None => self.slice_axis(axis, start, self.axis_len(axis)?, 1),
        }
    }

    /// The one element at `index` along `axis`, with that axis removed: `a.at(0, 2)` is Python's
    /// `a[2]`, `a.at(1, -1)` is `a[:, -1]`. Unlike a range, an index past either end is an error.
    pub fn at(&self, axis: i32, index: i32) -> Result<Array> {
        let length = self.axis_len(axis)?;
        let position = if index < 0 { index + length } else { index };
        if position < 0 || position >= length {
            return Err(Error::new(format!(
                "index {index} is out of range for axis {axis} of shape {:?}",
                self.shape()
            )));
        }
        self.slice_axis(axis, position, position + 1, 1)?.squeeze_axes(&[axis])
    }

    /// This array with the elements `start[i], start[i] + step[i], ...` before `stop[i]` replaced
    /// by `update`: Python's `a[start:stop:step] = update`, as a new array. The three slices need
    /// one entry per axis and are read as in [`Array::slice`]. `update` is converted to this
    /// array's element type and broadcast to the shape of the slice.
    ///
    /// Arrays are values here as everywhere: this array is not changed, and a clone of it made
    /// before still sees the old elements. What makes the write cheap is that MLX reuses the
    /// buffer instead of copying it when nothing else refers to this array by the time the result
    /// is computed. So a cache that grows in place replaces its array by the result and lets the
    /// old handle go before it evaluates:
    ///
    /// ```
    /// use mlx_rt::{Array, Dtype};
    ///
    /// let mut buffer = Array::zeros(&[2, 4], Dtype::Int32).unwrap();
    /// let column = Array::from_i32(&[7, 8], &[2, 1]).unwrap();
    /// // assigning drops the old handle: the write below happens in the buffer that is there
    /// buffer = buffer.slice_update(&column, &[0, 1], &[2, 2], &[1, 1]).unwrap();
    /// assert_eq!(buffer.to_vec_i32().unwrap(), vec![0, 7, 0, 0, 0, 8, 0, 0]);
    /// ```
    ///
    /// GPU work that has only just finished refers to the buffers it read and to the results it
    /// was evaluated for, until a moment after the evaluation has returned: see
    /// [`synchronize`](crate::synchronize). A write computed within that moment copies the
    /// buffer. The result is the same; a caller that must not have the copy, because the buffer
    /// is large or because it measures memory, calls `synchronize` between the evaluation of the
    /// array and the write.
    pub fn slice_update(&self, update: &Array, start: &[i32], stop: &[i32], step: &[i32]) -> Result<Array> {
        self.slice_write(update, start, stop, step, sys::mlx_slice_update)
    }

    /// [`Array::slice_update`] that adds `update` to the elements of the slice instead of
    /// replacing them: Python's `a[start:stop:step] += update`, as a new array.
    pub fn slice_update_add(&self, update: &Array, start: &[i32], stop: &[i32], step: &[i32]) -> Result<Array> {
        self.slice_write(update, start, stop, step, sys::mlx_slice_update_add)
    }

    /// [`Array::slice_update`] that multiplies the elements of the slice by `update`.
    pub fn slice_update_prod(&self, update: &Array, start: &[i32], stop: &[i32], step: &[i32]) -> Result<Array> {
        self.slice_write(update, start, stop, step, sys::mlx_slice_update_prod)
    }

    /// [`Array::slice_update`] that keeps the larger of each element of the slice and of `update`.
    pub fn slice_update_max(&self, update: &Array, start: &[i32], stop: &[i32], step: &[i32]) -> Result<Array> {
        self.slice_write(update, start, stop, step, sys::mlx_slice_update_max)
    }

    /// [`Array::slice_update`] that keeps the smaller of each element of the slice and of `update`.
    pub fn slice_update_min(&self, update: &Array, start: &[i32], stop: &[i32], step: &[i32]) -> Result<Array> {
        self.slice_write(update, start, stop, step, sys::mlx_slice_update_min)
    }

    fn slice_write(&self, update: &Array, start: &[i32], stop: &[i32], step: &[i32], op: SliceWrite) -> Result<Array> {
        Array::build(|res, s| unsafe {
            op(
                res,
                self.raw,
                update.raw,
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

    /// A slice of fixed size at a position that is itself an array: along each axis of `axes` it
    /// starts at the matching element of `start`, along every other axis at 0, and it has the
    /// lengths `slice_size`, one per axis of this array.
    ///
    /// `start` is an integer array with one element per entry of `axes` (a scalar for one axis).
    /// Because the position is a value and not part of the graph, a [`Compiled`](crate::Compiled)
    /// function that takes it as an input is traced once and reads at any position afterwards,
    /// where [`Array::slice`] with a new number would be traced again.
    ///
    /// A size larger than the array is an error. The position is not checked, since it is only
    /// known when the slice is computed: negative positions do not count from the end, and a
    /// slice that runs past the end of the array reads memory that is not the array's.
    pub fn slice_dynamic(&self, start: &Array, axes: &[i32], slice_size: &[i32]) -> Result<Array> {
        Array::build(|res, s| unsafe {
            sys::mlx_slice_dynamic(
                res,
                self.raw,
                start.raw,
                axes.as_ptr(),
                axes.len(),
                slice_size.as_ptr(),
                slice_size.len(),
                s,
            )
        })
    }

    /// This array with `update` written at a position that is itself an array, as a new array:
    /// the counterpart of [`Array::slice_dynamic`]. Along each axis of `axes` the write starts at
    /// the matching element of `start`, along every other axis at 0; its extent is the shape of
    /// `update`, which is converted to this array's element type. An `update` of fewer dimensions
    /// is repeated along the leading axes it lacks (along those of `axes`, it is one position
    /// long).
    ///
    /// This is how a compiled decoding step appends to a cache it was given whole: the step takes
    /// the offset as an input and is traced once, not once per position. The buffer is reused as
    /// for [`Array::slice_update`]. The position is not checked: a write that runs past the end of
    /// the array writes to memory that is not the array's.
    ///
    /// ```
    /// use mlx_rt::{Array, Dtype};
    ///
    /// let buffer = Array::zeros(&[2, 4], Dtype::Int32).unwrap();
    /// let column = Array::from_i32(&[7, 8], &[2, 1]).unwrap();
    /// let at = Array::from_i32(&[2], &[1]).unwrap();
    /// let buffer = buffer.slice_update_dynamic(&column, &at, &[1]).unwrap();
    /// assert_eq!(buffer.to_vec_i32().unwrap(), vec![0, 0, 7, 0, 0, 0, 8, 0]);
    /// ```
    pub fn slice_update_dynamic(&self, update: &Array, start: &Array, axes: &[i32]) -> Result<Array> {
        Array::build(|res, s| unsafe {
            sys::mlx_slice_update_dynamic(res, self.raw, update.raw, start.raw, axes.as_ptr(), axes.len(), s)
        })
    }

    /// This array with the elements where `mask` is true replaced by the elements of `values`, in
    /// row-major order: Python's `a[mask] = values`, as a new array.
    ///
    /// `mask` is a bool array whose shape is the beginning of this array's shape (all of it, to
    /// pick single elements). `values` is converted to this array's element type; it has one entry
    /// per true position of the mask, followed by the axes the mask does not cover, or broadcasts
    /// to that. Entries of `values` beyond the number of true positions are not used.
    pub fn masked_scatter(&self, mask: &Array, values: &Array) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_masked_scatter(res, self.raw, mask.raw, values.raw, s) })
    }

    /// [`Array::slice_update`] along one axis, with every other axis written whole: the
    /// counterpart of [`Array::slice_axis`].
    pub fn slice_update_axis(&self, update: &Array, axis: i32, start: i32, stop: i32, step: i32) -> Result<Array> {
        let (starts, stops, steps) = self.along(axis, start, stop, step)?;
        self.slice_update(update, &starts, &stops, &steps)
    }

    /// This array with the elements `range` along `axis` replaced by `update`: the counterpart of
    /// [`Array::range`], Python's `a[:, 2:5] = update` for `a.with_range(1, 2..5, &update)`, as a
    /// new array. See [`Array::slice_update`] for when the buffer is reused.
    pub fn with_range(&self, axis: i32, range: impl RangeBounds<i32>, update: &Array) -> Result<Array> {
        let (start, stop) = ends(&range);
        match stop {
            Some(stop) => self.slice_update_axis(update, axis, start, stop, 1),
            None => self.slice_update_axis(update, axis, start, self.axis_len(axis)?, 1),
        }
    }

    /// The length of one axis, which may be counted from the end.
    fn axis_len(&self, axis: i32) -> Result<i32> {
        let rank = self.ndim() as i32;
        let at = if axis < 0 { axis + rank } else { axis };
        if at < 0 || at >= rank {
            return Err(Error::new(format!("axis {axis} is out of range for shape {:?}", self.shape())));
        }
        Ok(unsafe { sys::mlx_array_dim(self.raw, at) })
    }

    /// Start, stop and step for every axis that select `start..stop` by `step` along `axis` and
    /// the whole of every other.
    fn along(&self, axis: i32, start: i32, stop: i32, step: i32) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>)> {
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
        Ok((starts, stops, steps))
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

    /// The array with the elements at `indices` along `axis` replaced by `values`: the inverse of
    /// [`Array::take_along_axis`]. `indices` has the rank of this array, and `values` broadcasts
    /// against `indices`. Where an index appears twice, one of the values is kept.
    pub fn put_along_axis(&self, indices: &Array, values: &Array, axis: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_put_along_axis(res, self.raw, indices.raw, values.raw, axis, s) })
    }

    /// Slices of this array picked by several index arrays at once, one per axis of `axes`.
    ///
    /// The index arrays broadcast against each other to a shape `I`. For every position of `I` the
    /// slice starts at the indices there along `axes` and at 0 along the other axes, and has the
    /// sizes `slice_sizes` (one per axis of this array; 1 along the indexed axes picks single
    /// elements). The result has shape `I` followed by `slice_sizes`. With one index array this is
    /// [`Array::take`] with the indexed axis kept, of length one.
    pub fn gather(&self, indices: &[&Array], axes: &[i32], slice_sizes: &[i32]) -> Result<Array> {
        if indices.len() != axes.len() {
            return Err(Error::new(format!("gather: {} index arrays for {} axes", indices.len(), axes.len())));
        }
        let list = ArrayList::of(indices);
        Array::build(|res, s| unsafe {
            sys::mlx_gather(
                res,
                self.raw,
                list.raw,
                axes.as_ptr(),
                axes.len(),
                slice_sizes.as_ptr(),
                slice_sizes.len(),
                s,
            )
        })
    }

    /// The array with `updates` written at the positions that `indices` name along `axes`: what
    /// [`Array::gather`] reads, written back.
    ///
    /// The index arrays broadcast against each other to a shape `I`; `updates` has shape `I`
    /// followed by the shape of one slice, which has the rank of this array (length one along the
    /// indexed axes is usual). Where two positions name the same element, one of the updates is
    /// kept; [`Array::scatter_add`] and the other forms combine them instead.
    pub fn scatter(&self, indices: &[&Array], updates: &Array, axes: &[i32]) -> Result<Array> {
        self.scatter_with(indices, updates, axes, sys::mlx_scatter)
    }

    /// [`Array::scatter`] that adds the updates to what is there, all of them where positions
    /// repeat.
    pub fn scatter_add(&self, indices: &[&Array], updates: &Array, axes: &[i32]) -> Result<Array> {
        self.scatter_with(indices, updates, axes, sys::mlx_scatter_add)
    }

    /// [`Array::scatter`] that keeps the largest of what is there and the updates.
    pub fn scatter_max(&self, indices: &[&Array], updates: &Array, axes: &[i32]) -> Result<Array> {
        self.scatter_with(indices, updates, axes, sys::mlx_scatter_max)
    }

    /// [`Array::scatter`] that keeps the smallest of what is there and the updates.
    pub fn scatter_min(&self, indices: &[&Array], updates: &Array, axes: &[i32]) -> Result<Array> {
        self.scatter_with(indices, updates, axes, sys::mlx_scatter_min)
    }

    /// [`Array::scatter`] that multiplies what is there by the updates.
    pub fn scatter_prod(&self, indices: &[&Array], updates: &Array, axes: &[i32]) -> Result<Array> {
        self.scatter_with(indices, updates, axes, sys::mlx_scatter_prod)
    }

    fn scatter_with(&self, indices: &[&Array], updates: &Array, axes: &[i32], op: Scatter) -> Result<Array> {
        if indices.len() != axes.len() {
            return Err(Error::new(format!("scatter: {} index arrays for {} axes", indices.len(), axes.len())));
        }
        let list = ArrayList::of(indices);
        Array::build(|res, s| unsafe { op(res, self.raw, list.raw, updates.raw, axes.as_ptr(), axes.len(), s) })
    }

    /// The axes from `start` to `end` (both included; negative counts from the end) merged into
    /// one.
    pub fn flatten(&self, start: i32, end: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_flatten(res, self.raw, start, end, s) })
    }

    /// Axis `axis` split into axes of `shape`, whose product is its length (one entry may be -1).
    pub fn unflatten(&self, axis: i32, shape: &[i32]) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_unflatten(res, self.raw, axis, shape.as_ptr(), shape.len(), s) })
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
        self.pad_mode(widths, value, Pad::Constant)
    }

    /// [`Array::pad`] with the added elements chosen by `mode`; `value` is used only by
    /// [`Pad::Constant`]. A reflected or symmetric pad wider than the axis goes on mirroring, as
    /// NumPy's does.
    pub fn pad_mode(&self, widths: &[(i32, i32)], value: &Array, mode: Pad) -> Result<Array> {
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
                mode.name().as_ptr(),
                s,
            )
        })
    }

    /// [`Array::pad_mode`] with `width` elements before and after along every axis.
    pub fn pad_symmetric(&self, width: i32, value: &Array, mode: Pad) -> Result<Array> {
        Array::build(|res, s| unsafe {
            sys::mlx_pad_symmetric(res, self.raw, width, value.raw, mode.name().as_ptr(), s)
        })
    }

    /// A view of this array's elements (in row-major order, as [`Array::contiguous`] lays them
    /// out) with another shape and other strides: element `[i, j, ...]` of the result is element
    /// `offset + i * strides[0] + j * strides[1] + ...` of the flattened array. Strides count
    /// elements, and may make windows that overlap, which is how pooling looks at its windows.
    /// Nothing is checked against the array's size: a view past its end reads other memory, so
    /// this is for shapes worked out from the array's own.
    pub fn as_strided(&self, shape: &[i32], strides: &[i64], offset: usize) -> Result<Array> {
        if shape.len() != strides.len() {
            return Err(Error::new(format!("{} strides for a shape of {} dimensions", strides.len(), shape.len())));
        }
        Array::build(|res, s| unsafe {
            sys::mlx_as_strided(res, self.raw, shape.as_ptr(), shape.len(), strides.as_ptr(), strides.len(), offset, s)
        })
    }

    /// The array with axis `source` moved to position `destination`, the others keeping their
    /// order.
    pub fn moveaxis(&self, source: i32, destination: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_moveaxis(res, self.raw, source, destination, s) })
    }

    /// The array with the order of the elements along each of `axes` reversed.
    pub fn flip(&self, axes: &[i32]) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_flip_axes(res, self.raw, axes.as_ptr(), axes.len(), s) })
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

    /// The elements moved `shift` positions along `axis`, those pushed off one end coming back
    /// at the other; a negative shift moves them towards the start. With `axis` `None` the array
    /// is rolled as if flattened, and keeps its shape.
    pub fn roll(&self, shift: i32, axis: Option<i32>) -> Result<Array> {
        Array::build(|res, s| unsafe {
            match axis {
                Some(axis) => sys::mlx_roll_axis(res, self.raw, &shift, 1, axis, s),
                None => sys::mlx_roll(res, self.raw, &shift, 1, s),
            }
        })
    }

    /// [`Array::roll`] along several axes at once, by `shifts[i]` along `axes[i]`.
    pub fn roll_axes(&self, shifts: &[i32], axes: &[i32]) -> Result<Array> {
        if shifts.len() != axes.len() {
            return Err(Error::new(format!("roll: {} shifts for {} axes", shifts.len(), axes.len())));
        }
        Array::build(|res, s| unsafe {
            sys::mlx_roll_axes(res, self.raw, shifts.as_ptr(), shifts.len(), axes.as_ptr(), axes.len(), s)
        })
    }

    /// Of a vector, the square matrix that has it on diagonal `k` and zeros elsewhere; of a
    /// matrix, its diagonal `k` as a vector. `k` is 0 for the main diagonal, positive above it.
    pub fn diag(&self, k: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_diag(res, self.raw, k, s) })
    }

    /// The diagonal `offset` of the matrices that `axis1` and `axis2` span, as a new last axis;
    /// the two axes are removed. `offset` is 0 for the main diagonal, positive above it.
    pub fn diagonal(&self, offset: i32, axis1: i32, axis2: i32) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_diagonal(res, self.raw, offset, axis1, axis2, s) })
    }

    /// The slices along `axis`, each without that axis: the inverse of [`stack`].
    pub fn unstack(&self, axis: i32) -> Result<Vec<Array>> {
        let mut out = ArrayList::empty();
        let stream = crate::array::Stream::default_gpu();
        check(unsafe { sys::mlx_unstack_axis(&mut out.raw, self.raw, axis, stream.raw) })?;
        out.arrays()
    }

    /// The array with at least one dimension: a scalar becomes shape `[1]`.
    pub fn atleast_1d(&self) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_atleast_1d(res, self.raw, s) })
    }

    /// The array with at least two dimensions: a scalar becomes `[1, 1]`, a vector of `n`
    /// elements `[1, n]`.
    pub fn atleast_2d(&self) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_atleast_2d(res, self.raw, s) })
    }

    /// The array with at least three dimensions: a scalar becomes `[1, 1, 1]`, a vector of `n`
    /// elements `[1, n, 1]`, a matrix `[m, n]` becomes `[m, n, 1]`.
    pub fn atleast_3d(&self) -> Result<Array> {
        Array::build(|res, s| unsafe { sys::mlx_atleast_3d(res, self.raw, s) })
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

/// A Rust range as the first position and the one after the last; `None` when it runs to the end
/// of the axis.
fn ends(range: &impl RangeBounds<i32>) -> (i32, Option<i32>) {
    let start = match range.start_bound() {
        Bound::Included(&start) => start,
        Bound::Excluded(&start) => start + 1,
        Bound::Unbounded => 0,
    };
    let stop = match range.end_bound() {
        Bound::Excluded(&stop) => Some(stop),
        // `..=-1` includes the last element, and the position after it has no negative name
        Bound::Included(&-1) | Bound::Unbounded => None,
        Bound::Included(&stop) => Some(stop + 1),
    };
    (start, stop)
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

/// The arrays, each repeated to the shape they broadcast to together. No values are copied.
pub fn broadcast_arrays(arrays: &[&Array]) -> Result<Vec<Array>> {
    let list = ArrayList::of(arrays);
    let mut out = ArrayList::empty();
    let stream = crate::array::Stream::default_gpu();
    check(unsafe { sys::mlx_broadcast_arrays(&mut out.raw, list.raw, stream.raw) })?;
    out.arrays()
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

/// What [`Array::pad_mode`] puts in the added elements. For `[1, 2, 3]` padded by two on each
/// side:
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pad {
    /// The given value: `[v, v, 1, 2, 3, v, v]`
    Constant,
    /// Copies of the element at the edge: `[1, 1, 1, 2, 3, 3, 3]`
    Edge,
    /// The elements next to the edge mirrored, the edge itself not repeated: `[3, 2, 1, 2, 3, 2, 1]`
    /// (`reflect` in NumPy and PyTorch, for audio frames)
    Reflect,
    /// The elements mirrored with the edge repeated: `[2, 1, 1, 2, 3, 3, 2]`
    Symmetric,
}

impl Pad {
    fn name(self) -> &'static std::ffi::CStr {
        match self {
            Pad::Constant => c"constant",
            Pad::Edge => c"edge",
            Pad::Reflect => c"reflect",
            Pad::Symmetric => c"symmetric",
        }
    }
}
