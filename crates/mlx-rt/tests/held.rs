//! `memory::held`: the bytes behind the arrays a value holds.
use mlx_rt::{memory, Array, Parameters};

/// An evaluated array of `count` float32 values of its own.
fn real(count: usize, value: f32) -> Array {
    // copied in from a slice: `Array::full` would be one value broadcast
    let array = Array::from_f32(&vec![value; count], &[count as i32]).unwrap();
    array.eval().unwrap();
    array
}

#[test]
fn a_buffer_is_counted_once_and_separate_buffers_add_up() {
    let a = real(1 << 16, 1.0);
    let b = real(1 << 18, 2.0);
    let (bytes_a, bytes_b) = (memory::held(&a).unwrap(), memory::held(&b).unwrap());
    // the allocator may round a buffer up, never down
    assert!(bytes_a >= a.bytes(), "{bytes_a} bytes for an array of {}", a.bytes());
    assert!(bytes_b >= b.bytes(), "{bytes_b} bytes for an array of {}", b.bytes());
    assert!(bytes_b > bytes_a);

    assert_eq!(memory::held(&[a.clone(), b.clone()]).unwrap(), bytes_a + bytes_b);
    // a clone shares the buffer of the array it was made from
    assert_eq!(memory::held(&vec![a.clone(), a.clone(), b.clone()]).unwrap(), bytes_a + bytes_b);
    // nothing held, nothing counted
    assert_eq!(memory::held(&None::<Array>).unwrap(), 0);
    assert_eq!(memory::held(&Vec::<Array>::new()).unwrap(), 0);
}

#[test]
fn an_array_that_was_not_evaluated_is_an_error() {
    let a = real(16, 1.0);
    let lazy = a.add(&a).unwrap();
    let error = memory::held(&lazy).unwrap_err();
    assert!(error.message().contains("evaluated"), "{}", error.message());
    lazy.eval().unwrap();
    assert!(memory::held(&lazy).unwrap() >= lazy.bytes());
}
