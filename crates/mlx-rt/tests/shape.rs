use mlx_rt::{concatenate, stack, Array, Dtype};

/// [[1, 2, 3], [4, 5, 6]]
fn two_by_three() -> Array {
    Array::from_i32(&[1, 2, 3, 4, 5, 6], &[2, 3]).unwrap()
}

#[test]
fn reshape_keeps_the_order_of_the_elements() {
    let a = two_by_three();
    let b = a.reshape(&[3, 2]).unwrap();
    assert_eq!(b.shape(), vec![3, 2]);
    assert_eq!(b.to_vec_i32().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(a.reshape(&[-1]).unwrap().shape(), vec![6]);
    assert_eq!(a.reshape(&[1, -1, 2]).unwrap().shape(), vec![1, 3, 2]);
    assert!(a.reshape(&[4, 2]).is_err());
}

#[test]
fn transpose_reverses_or_reorders_the_axes() {
    let a = two_by_three();
    let t = a.transpose().unwrap();
    assert_eq!(t.shape(), vec![3, 2]);
    // [[1, 4], [2, 5], [3, 6]]
    assert_eq!(t.to_vec_i32().unwrap(), vec![1, 4, 2, 5, 3, 6]);

    // shape [2, 1, 3]: [[[0, 1, 2]], [[3, 4, 5]]]; result[i][j][k] = source[j][k][i]
    let b = Array::from_i32(&[0, 1, 2, 3, 4, 5], &[2, 1, 3]).unwrap();
    let moved = b.transpose_axes(&[2, 0, 1]).unwrap();
    assert_eq!(moved.shape(), vec![3, 2, 1]);
    assert_eq!(moved.to_vec_i32().unwrap(), vec![0, 3, 1, 4, 2, 5]);
    assert!(b.transpose_axes(&[0, 1]).is_err());
}

#[test]
fn swap_axes_exchanges_two() {
    let b = Array::from_i32(&[0, 1, 2, 3, 4, 5], &[2, 1, 3]).unwrap();
    let swapped = b.swap_axes(0, 2).unwrap();
    assert_eq!(swapped.shape(), vec![3, 1, 2]);
    assert_eq!(swapped.to_vec_i32().unwrap(), vec![0, 3, 1, 4, 2, 5]);
    assert_eq!(b.swap_axes(-1, 0).unwrap().shape(), vec![3, 1, 2]);
    assert!(b.swap_axes(0, 3).is_err());
}

#[test]
fn expand_dims_and_squeeze_add_and_remove_axes_of_length_one() {
    let a = two_by_three();
    assert_eq!(a.expand_dims(0).unwrap().shape(), vec![1, 2, 3]);
    assert_eq!(a.expand_dims(1).unwrap().shape(), vec![2, 1, 3]);
    assert_eq!(a.expand_dims(-1).unwrap().shape(), vec![2, 3, 1]);
    assert!(a.expand_dims(4).is_err());

    let wide = a.reshape(&[1, 2, 1, 3]).unwrap();
    let squeezed = wide.squeeze().unwrap();
    assert_eq!(squeezed.shape(), vec![2, 3]);
    assert_eq!(squeezed.to_vec_i32().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(wide.squeeze_axes(&[0]).unwrap().shape(), vec![2, 1, 3]);
    assert_eq!(wide.squeeze_axes(&[0, 2]).unwrap().shape(), vec![2, 3]);
    // axis 1 has length two
    assert!(wide.squeeze_axes(&[1]).is_err());
}

#[test]
fn concatenate_joins_along_an_axis() {
    let a = two_by_three();
    let b = Array::from_i32(&[7, 8, 9], &[1, 3]).unwrap();
    let rows = concatenate(&[&a, &b], 0).unwrap();
    assert_eq!(rows.shape(), vec![3, 3]);
    assert_eq!(rows.to_vec_i32().unwrap(), vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);

    let c = Array::from_i32(&[10, 20], &[2, 1]).unwrap();
    let columns = concatenate(&[&c, &a, &c], 1).unwrap();
    assert_eq!(columns.shape(), vec![2, 5]);
    assert_eq!(columns.to_vec_i32().unwrap(), vec![10, 1, 2, 3, 10, 20, 4, 5, 6, 20]);

    assert!(concatenate(&[&a, &b], 1).is_err());
}

#[test]
fn stack_joins_along_a_new_axis() {
    let x = Array::from_i32(&[1, 2], &[2]).unwrap();
    let y = Array::from_i32(&[3, 4], &[2]).unwrap();
    let rows = stack(&[&x, &y], 0).unwrap();
    assert_eq!(rows.shape(), vec![2, 2]);
    assert_eq!(rows.to_vec_i32().unwrap(), vec![1, 2, 3, 4]);
    let columns = stack(&[&x, &y], 1).unwrap();
    assert_eq!(columns.shape(), vec![2, 2]);
    assert_eq!(columns.to_vec_i32().unwrap(), vec![1, 3, 2, 4]);
    let three = Array::from_i32(&[1, 2, 3], &[3]).unwrap();
    assert!(stack(&[&x, &three], 0).is_err());
}

#[test]
fn split_cuts_into_pieces() {
    let a = two_by_three();
    let columns = a.split(3, 1).unwrap();
    assert_eq!(columns.len(), 3);
    assert_eq!(columns[0].shape(), vec![2, 1]);
    assert_eq!(columns[0].to_vec_i32().unwrap(), vec![1, 4]);
    assert_eq!(columns[1].to_vec_i32().unwrap(), vec![2, 5]);
    assert_eq!(columns[2].to_vec_i32().unwrap(), vec![3, 6]);
    // three columns do not split in two
    assert!(a.split(2, 1).is_err());

    let pieces = a.split_at(&[1], 1).unwrap();
    assert_eq!(pieces.len(), 2);
    assert_eq!(pieces[0].shape(), vec![2, 1]);
    assert_eq!(pieces[0].to_vec_i32().unwrap(), vec![1, 4]);
    assert_eq!(pieces[1].shape(), vec![2, 2]);
    assert_eq!(pieces[1].to_vec_i32().unwrap(), vec![2, 3, 5, 6]);

    let rows = a.split_at(&[1], 0).unwrap();
    assert_eq!(rows[0].to_vec_i32().unwrap(), vec![1, 2, 3]);
    assert_eq!(rows[1].to_vec_i32().unwrap(), vec![4, 5, 6]);
}

#[test]
fn slice_takes_start_stop_step_per_axis() {
    let a = two_by_three();
    let right = a.slice(&[0, 1], &[2, 3], &[1, 1]).unwrap();
    assert_eq!(right.shape(), vec![2, 2]);
    assert_eq!(right.to_vec_i32().unwrap(), vec![2, 3, 5, 6]);
    let corners = a.slice(&[1, 0], &[2, 3], &[1, 2]).unwrap();
    assert_eq!(corners.shape(), vec![1, 2]);
    assert_eq!(corners.to_vec_i32().unwrap(), vec![4, 6]);
    // one entry per axis is required
    assert!(a.slice(&[0], &[1], &[1]).is_err());

    let ten = Array::arange(0.0, 10.0, 1.0, Dtype::Int32).unwrap();
    assert_eq!(ten.slice(&[1], &[8], &[3]).unwrap().to_vec_i32().unwrap(), vec![1, 4, 7]);
    // negative positions count from the end, and a stop past the end is clamped
    assert_eq!(ten.slice(&[-3], &[100], &[1]).unwrap().to_vec_i32().unwrap(), vec![7, 8, 9]);
    // a negative step walks backwards
    assert_eq!(ten.slice(&[4], &[0], &[-2]).unwrap().to_vec_i32().unwrap(), vec![4, 2]);
}

#[test]
fn slice_axis_leaves_the_other_axes_whole() {
    let a = two_by_three();
    let last_two = a.slice_axis(1, 1, 3, 1).unwrap();
    assert_eq!(last_two.shape(), vec![2, 2]);
    assert_eq!(last_two.to_vec_i32().unwrap(), vec![2, 3, 5, 6]);
    let outer = a.slice_axis(-1, 0, 3, 2).unwrap();
    assert_eq!(outer.to_vec_i32().unwrap(), vec![1, 3, 4, 6]);
    let second_row = a.slice_axis(0, 1, 2, 1).unwrap();
    assert_eq!(second_row.shape(), vec![1, 3]);
    assert_eq!(second_row.to_vec_i32().unwrap(), vec![4, 5, 6]);
    assert!(a.slice_axis(2, 0, 1, 1).is_err());
}

#[test]
fn take_picks_entries_along_an_axis() {
    let a = two_by_three();
    let picks = Array::from_i32(&[2, 0], &[2]).unwrap();
    let columns = a.take(&picks, 1).unwrap();
    assert_eq!(columns.shape(), vec![2, 2]);
    assert_eq!(columns.to_vec_i32().unwrap(), vec![3, 1, 6, 4]);
    // rows 1, 1, 0, as an embedding lookup does
    let rows = a.take(&Array::from_i32(&[1, 1, 0], &[3]).unwrap(), 0).unwrap();
    assert_eq!(rows.shape(), vec![3, 3]);
    assert_eq!(rows.to_vec_i32().unwrap(), vec![4, 5, 6, 4, 5, 6, 1, 2, 3]);
    assert!(a.take(&picks, 2).is_err());
}

#[test]
fn take_along_axis_picks_one_element_per_position() {
    let a = two_by_three();
    // column 0 of the first row, column 2 of the second
    let picks = Array::from_i32(&[0, 2], &[2, 1]).unwrap();
    let chosen = a.take_along_axis(&picks, 1).unwrap();
    assert_eq!(chosen.shape(), vec![2, 1]);
    assert_eq!(chosen.to_vec_i32().unwrap(), vec![1, 6]);
    // row 1, 0, 1 for the three columns
    let rows = Array::from_i32(&[1, 0, 1], &[1, 3]).unwrap();
    assert_eq!(a.take_along_axis(&rows, 0).unwrap().to_vec_i32().unwrap(), vec![4, 2, 6]);
}

#[test]
fn broadcast_to_repeats_without_copying() {
    let row = Array::from_i32(&[1, 2, 3], &[3]).unwrap();
    let rows = row.broadcast_to(&[2, 3]).unwrap();
    assert_eq!(rows.shape(), vec![2, 3]);
    assert_eq!(rows.to_vec_i32().unwrap(), vec![1, 2, 3, 1, 2, 3]);
    let column = Array::from_i32(&[1, 2], &[2, 1]).unwrap();
    assert_eq!(column.broadcast_to(&[2, 3]).unwrap().to_vec_i32().unwrap(), vec![1, 1, 1, 2, 2, 2]);
    assert!(row.broadcast_to(&[2, 2]).is_err());
}

#[test]
fn repeat_repeats_each_element() {
    let a = two_by_three();
    let wide = a.repeat(2, 1).unwrap();
    assert_eq!(wide.shape(), vec![2, 6]);
    assert_eq!(wide.to_vec_i32().unwrap(), vec![1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]);
    let tall = a.repeat(2, 0).unwrap();
    assert_eq!(tall.shape(), vec![4, 3]);
    assert_eq!(tall.to_vec_i32().unwrap(), vec![1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6]);
    assert!(a.repeat(2, 2).is_err());
}

#[test]
fn tile_lays_the_whole_array_out_again() {
    let a = two_by_three();
    let wide = a.tile(&[1, 2]).unwrap();
    assert_eq!(wide.shape(), vec![2, 6]);
    assert_eq!(wide.to_vec_i32().unwrap(), vec![1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6]);
    // one count applies to the last axis
    assert_eq!(a.tile(&[2]).unwrap().to_vec_i32().unwrap(), wide.to_vec_i32().unwrap());
    // more counts than axes add axes in front
    assert_eq!(a.tile(&[2, 1, 1]).unwrap().shape(), vec![2, 2, 3]);
}

#[test]
fn pad_adds_a_value_around() {
    let a = two_by_three();
    let zero = Array::scalar(0i32).unwrap();
    let padded = a.pad(&[(0, 1), (2, 0)], &zero).unwrap();
    assert_eq!(padded.shape(), vec![3, 5]);
    assert_eq!(padded.to_vec_i32().unwrap(), vec![0, 0, 1, 2, 3, 0, 0, 4, 5, 6, 0, 0, 0, 0, 0]);
    let nines = a.pad(&[(0, 0), (1, 1)], &Array::scalar(9i32).unwrap()).unwrap();
    assert_eq!(nines.to_vec_i32().unwrap(), vec![9, 1, 2, 3, 9, 9, 4, 5, 6, 9]);
    // one pair for two axes
    assert!(a.pad(&[(1, 1)], &zero).is_err());
    assert!(a.pad(&[(0, 0), (-1, 0)], &zero).is_err());
}

#[test]
fn tril_and_triu_keep_one_side_of_a_diagonal() {
    let a = Array::from_i32(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &[3, 3]).unwrap();
    assert_eq!(a.tril(0).unwrap().to_vec_i32().unwrap(), vec![1, 0, 0, 4, 5, 0, 7, 8, 9]);
    assert_eq!(a.tril(-1).unwrap().to_vec_i32().unwrap(), vec![0, 0, 0, 4, 0, 0, 7, 8, 0]);
    assert_eq!(a.tril(1).unwrap().to_vec_i32().unwrap(), vec![1, 2, 0, 4, 5, 6, 7, 8, 9]);
    assert_eq!(a.triu(0).unwrap().to_vec_i32().unwrap(), vec![1, 2, 3, 0, 5, 6, 0, 0, 9]);
    assert_eq!(a.triu(1).unwrap().to_vec_i32().unwrap(), vec![0, 2, 3, 0, 0, 6, 0, 0, 0]);
    // each matrix of a stack
    let stacked = stack(&[&a, &a], 0).unwrap().triu(1).unwrap();
    assert_eq!(stacked.shape(), vec![2, 3, 3]);
    assert_eq!(stacked.to_vec_i32().unwrap()[9..], [0, 2, 3, 0, 0, 6, 0, 0, 0]);
    // one dimension is not a matrix
    assert!(Array::from_i32(&[1, 2], &[2]).unwrap().tril(0).is_err());
}

#[test]
fn contiguous_copies_a_view_into_its_own_buffer() {
    let a = two_by_three();
    // the last column of the transpose: a view with a stride and an offset into the buffer of `a`
    let view = a.transpose().unwrap().slice_axis(0, 1, 3, 1).unwrap();
    let copy = view.contiguous().unwrap();
    assert_eq!(copy.shape(), vec![2, 2]);
    assert_eq!(copy.dtype(), Some(Dtype::Int32));
    assert_eq!(copy.to_vec_i32().unwrap(), vec![2, 5, 3, 6]);
    assert_eq!(copy.to_vec_i32().unwrap(), view.to_vec_i32().unwrap());
}

#[test]
fn range_selects_along_one_axis() {
    // [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    let a = Array::arange(0.0, 12.0, 1.0, Dtype::Int32).unwrap().reshape(&[3, 4]).unwrap();
    let middle = a.range(1, 1..3).unwrap();
    assert_eq!(middle.shape(), vec![3, 2]);
    assert_eq!(middle.to_vec_i32().unwrap(), vec![1, 2, 5, 6, 9, 10]);
    assert_eq!(a.range(0, ..2).unwrap().to_vec_i32().unwrap(), vec![0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(a.range(0, 2..).unwrap().to_vec_i32().unwrap(), vec![8, 9, 10, 11]);
    assert_eq!(a.range(-1, -2..).unwrap().to_vec_i32().unwrap(), vec![2, 3, 6, 7, 10, 11]);
    assert_eq!(a.range(1, ..-1).unwrap().shape(), vec![3, 3]);
    assert_eq!(a.range(1, 1..=2).unwrap().to_vec_i32().unwrap(), vec![1, 2, 5, 6, 9, 10]);
    assert_eq!(a.range(1, ..=-1).unwrap().shape(), vec![3, 4]);
    assert_eq!(a.range(1, ..).unwrap().to_vec_i32().unwrap(), a.to_vec_i32().unwrap());
    // past the end: clamped, as in Python
    assert_eq!(a.range(1, 2..9).unwrap().shape(), vec![3, 2]);
    assert_eq!(a.range(1, 2..2).unwrap().shape(), vec![3, 0]);
    assert!(a.range(2, 0..1).is_err());
}

#[test]
fn at_picks_one_index_and_removes_the_axis() {
    let a = Array::arange(0.0, 12.0, 1.0, Dtype::Int32).unwrap().reshape(&[3, 4]).unwrap();
    let row = a.at(0, 1).unwrap();
    assert_eq!(row.shape(), vec![4]);
    assert_eq!(row.to_vec_i32().unwrap(), vec![4, 5, 6, 7]);
    let last_column = a.at(1, -1).unwrap();
    assert_eq!(last_column.shape(), vec![3]);
    assert_eq!(last_column.to_vec_i32().unwrap(), vec![3, 7, 11]);
    assert_eq!(a.at(-1, 0).unwrap().to_vec_i32().unwrap(), vec![0, 4, 8]);
    assert_eq!(a.at(0, 2).unwrap().at(0, 3).unwrap().item_i32().unwrap(), 11);
    // an index is not clamped
    assert!(a.at(0, 3).is_err());
    assert!(a.at(0, -4).is_err());
    assert!(a.at(2, 0).is_err());
}

#[test]
fn slice_update_writes_a_slice_into_a_new_array() {
    let a = Array::zeros(&[3, 4], Dtype::Int32).unwrap();
    let block = Array::from_i32(&[1, 2, 3, 4], &[2, 2]).unwrap();
    let b = a.slice_update(&block, &[1, 1], &[3, 3], &[1, 1]).unwrap();
    assert_eq!(b.shape(), vec![3, 4]);
    assert_eq!(b.to_vec_i32().unwrap(), vec![0, 0, 0, 0, 0, 1, 2, 0, 0, 3, 4, 0]);
    // the array written into is as it was
    assert_eq!(a.to_vec_i32().unwrap(), vec![0; 12]);

    // with a step, and an update that broadcasts
    let c = a.slice_update(&Array::scalar(9i32).unwrap(), &[0, 0], &[3, 4], &[2, 3]).unwrap();
    assert_eq!(c.to_vec_i32().unwrap(), vec![9, 0, 0, 9, 0, 0, 0, 0, 9, 0, 0, 9]);
    // negative positions count from the end
    let d = a.slice_update(&Array::from_i32(&[5, 6, 7, 8], &[1, 4]).unwrap(), &[-1, 0], &[3, 4], &[1, 1]).unwrap();
    assert_eq!(d.to_vec_i32().unwrap(), vec![0, 0, 0, 0, 0, 0, 0, 0, 5, 6, 7, 8]);
    // the update takes the element type of the array
    let e = a.slice_update(&Array::from_f32(&[2.75], &[1]).unwrap(), &[0, 0], &[1, 1], &[1, 1]).unwrap();
    assert_eq!(e.dtype(), Some(Dtype::Int32));
    assert_eq!(e.to_vec_i32().unwrap()[0], 2);
    // the whole array replaced
    let whole = Array::arange(0.0, 12.0, 1.0, Dtype::Int32).unwrap().reshape(&[3, 4]).unwrap();
    let f = a.slice_update(&whole, &[0, 0], &[3, 4], &[1, 1]).unwrap();
    assert_eq!(f.to_vec_i32().unwrap(), whole.to_vec_i32().unwrap());

    // an update that does not fit the slice, and slices of the wrong rank
    assert!(a.slice_update(&block, &[0, 0], &[3, 3], &[1, 1]).is_err());
    assert!(a.slice_update(&block, &[0], &[2], &[1]).is_err());
}

#[test]
fn slice_update_axis_and_with_range_write_along_one_axis() {
    let a = Array::zeros(&[2, 5], Dtype::Int32).unwrap();
    let columns = Array::from_i32(&[1, 2, 3, 4], &[2, 2]).unwrap();
    let b = a.slice_update_axis(&columns, 1, 1, 3, 1).unwrap();
    assert_eq!(b.to_vec_i32().unwrap(), vec![0, 1, 2, 0, 0, 0, 3, 4, 0, 0]);
    assert_eq!(a.with_range(1, 1..3, &columns).unwrap().to_vec_i32().unwrap(), b.to_vec_i32().unwrap());
    let stepped = a.slice_update_axis(&columns, -1, 0, 4, 2).unwrap();
    assert_eq!(stepped.to_vec_i32().unwrap(), vec![1, 0, 2, 0, 0, 3, 0, 4, 0, 0]);

    assert_eq!(a.with_range(1, 3.., &columns).unwrap().to_vec_i32().unwrap(), vec![0, 0, 0, 1, 2, 0, 0, 0, 3, 4]);
    assert_eq!(a.with_range(-1, ..2, &columns).unwrap().to_vec_i32().unwrap(), vec![1, 2, 0, 0, 0, 3, 4, 0, 0, 0]);
    let row = Array::from_i32(&[7, 7, 7, 7, 7], &[5]).unwrap();
    assert_eq!(a.with_range(0, 1..=1, &row).unwrap().to_vec_i32().unwrap(), vec![0, 0, 0, 0, 0, 7, 7, 7, 7, 7]);
    // what range reads is what with_range wrote
    assert_eq!(b.range(1, 1..3).unwrap().to_vec_i32().unwrap(), vec![1, 2, 3, 4]);

    assert!(a.with_range(1, 0..3, &columns).is_err());
    assert!(a.with_range(2, 0..1, &columns).is_err());
    assert!(a.slice_update_axis(&columns, 2, 0, 1, 1).is_err());
}

#[test]
fn filling_a_buffer_step_by_step_keeps_what_was_written() {
    // the way a cache grows: room for eight positions, one written per step
    let mut buffer = Array::zeros(&[1, 8, 2], Dtype::Float32).unwrap();
    let mut expected = vec![0.0f32; 16];
    for step in 0..8 {
        let values = [step as f32 + 0.5, -(step as f32)];
        let position = Array::from_f32(&values, &[1, 1, 2]).unwrap();
        buffer = buffer.with_range(1, step..step + 1, &position).unwrap();
        expected[step as usize * 2..step as usize * 2 + 2].copy_from_slice(&values);
        // evaluated on some steps and left lazy on others
        if step % 3 == 0 {
            buffer.eval().unwrap();
        }
        assert_eq!(buffer.range(1, ..step + 1).unwrap().to_vec_f32().unwrap(), expected[..(step as usize + 1) * 2]);
    }
    assert_eq!(buffer.to_vec_f32().unwrap(), expected);
}

#[test]
fn a_clone_made_before_a_write_keeps_the_old_values() {
    let mut buffer = Array::from_i32(&[1, 2, 3, 4], &[4]).unwrap();
    buffer.eval().unwrap();
    let before = buffer.clone();
    buffer = buffer.with_range(0, 1..3, &Array::from_i32(&[20, 30], &[2]).unwrap()).unwrap();
    assert_eq!(buffer.to_vec_i32().unwrap(), vec![1, 20, 30, 4]);
    assert_eq!(before.to_vec_i32().unwrap(), vec![1, 2, 3, 4]);
    // and in the other order of reading
    let again = buffer.clone();
    buffer = buffer.with_range(0, ..1, &Array::scalar(-1i32).unwrap()).unwrap();
    assert_eq!(again.to_vec_i32().unwrap(), vec![1, 20, 30, 4]);
    assert_eq!(buffer.to_vec_i32().unwrap(), vec![-1, 20, 30, 4]);
}
