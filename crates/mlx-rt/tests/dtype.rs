use mlx_rt::{Array, Dtype};

#[test]
fn every_readable_type_goes_in_and_comes_back() {
    let bools = Array::from_slice(&[true, false, true], &[3]).unwrap();
    assert_eq!(bools.dtype(), Some(Dtype::Bool));
    assert_eq!(bools.to_vec::<bool>().unwrap(), vec![true, false, true]);

    let a = Array::from_slice(&[0u8, 255], &[2]).unwrap();
    assert_eq!(a.dtype(), Some(Dtype::Uint8));
    assert_eq!(a.to_vec::<u8>().unwrap(), vec![0, 255]);
    let a = Array::from_slice(&[0u16, 65535], &[2]).unwrap();
    assert_eq!(a.dtype(), Some(Dtype::Uint16));
    assert_eq!(a.to_vec::<u16>().unwrap(), vec![0, 65535]);
    let a = Array::from_slice(&[0u32, u32::MAX], &[2]).unwrap();
    assert_eq!(a.dtype(), Some(Dtype::Uint32));
    assert_eq!(a.to_vec::<u32>().unwrap(), vec![0, u32::MAX]);
    let a = Array::from_slice(&[0u64, u64::MAX], &[2]).unwrap();
    assert_eq!(a.dtype(), Some(Dtype::Uint64));
    assert_eq!(a.to_vec::<u64>().unwrap(), vec![0, u64::MAX]);

    let a = Array::from_slice(&[-128i8, 127], &[2]).unwrap();
    assert_eq!(a.dtype(), Some(Dtype::Int8));
    assert_eq!(a.to_vec::<i8>().unwrap(), vec![-128, 127]);
    let a = Array::from_slice(&[-32768i16, 32767], &[2]).unwrap();
    assert_eq!(a.dtype(), Some(Dtype::Int16));
    assert_eq!(a.to_vec::<i16>().unwrap(), vec![-32768, 32767]);
    let a = Array::from_i32(&[i32::MIN, 7], &[2]).unwrap();
    assert_eq!(a.dtype(), Some(Dtype::Int32));
    assert_eq!(a.to_vec_i32().unwrap(), vec![i32::MIN, 7]);
    let a = Array::from_slice(&[i64::MIN, i64::MAX], &[2]).unwrap();
    assert_eq!(a.dtype(), Some(Dtype::Int64));
    assert_eq!(a.to_vec::<i64>().unwrap(), vec![i64::MIN, i64::MAX]);

    let a = Array::from_slice(&[1.5f64, -2.25], &[2]).unwrap();
    assert_eq!(a.dtype(), Some(Dtype::Float64));
    assert_eq!(a.to_vec::<f64>().unwrap(), vec![1.5, -2.25]);
}

#[test]
fn reading_as_the_wrong_type_is_an_error() {
    let a = Array::from_i32(&[1, 2], &[2]).unwrap();
    assert!(a.to_vec_f32().is_err());
    assert!(a.to_vec::<i64>().is_err());
    assert_eq!(a.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(), vec![1.0, 2.0]);
}

#[test]
fn astype_converts_between_the_types() {
    let a = Array::from_f32(&[1.7, -2.2, 0.0, 300.0], &[4]).unwrap();
    // float to integer drops the fraction
    let ints = a.astype(Dtype::Int32).unwrap();
    assert_eq!(ints.dtype(), Some(Dtype::Int32));
    assert_eq!(ints.to_vec_i32().unwrap(), vec![1, -2, 0, 300]);
    assert_eq!(a.astype(Dtype::Int64).unwrap().to_vec::<i64>().unwrap(), vec![1, -2, 0, 300]);
    assert_eq!(a.astype(Dtype::Int16).unwrap().to_vec::<i16>().unwrap(), vec![1, -2, 0, 300]);
    // anything that is not zero is true
    assert_eq!(a.astype(Dtype::Bool).unwrap().to_vec::<bool>().unwrap(), vec![true, true, false, true]);

    let small = Array::from_i32(&[0, 1, 200], &[3]).unwrap();
    assert_eq!(small.astype(Dtype::Uint8).unwrap().to_vec::<u8>().unwrap(), vec![0, 1, 200]);
    assert_eq!(small.astype(Dtype::Int8).unwrap().to_vec::<i8>().unwrap()[..2], [0, 1]);
    assert_eq!(small.astype(Dtype::Uint16).unwrap().to_vec::<u16>().unwrap(), vec![0, 1, 200]);
    assert_eq!(small.astype(Dtype::Uint32).unwrap().to_vec::<u32>().unwrap(), vec![0, 1, 200]);
    assert_eq!(small.astype(Dtype::Uint64).unwrap().to_vec::<u64>().unwrap(), vec![0, 1, 200]);
}

#[test]
fn the_half_precision_types_hold_values_they_can_represent() {
    // 1.5 and -2 are exact in 16 bits in both formats
    let a = Array::from_f32(&[1.5, -2.0], &[2]).unwrap();
    for half in [Dtype::Float16, Dtype::Bfloat16] {
        let narrow = a.astype(half).unwrap();
        assert_eq!(narrow.dtype(), Some(half));
        assert_eq!(half.size(), 2);
        // no Rust type to read them as
        assert!(narrow.to_vec_f32().is_err());
        let doubled = narrow.add(&narrow).unwrap();
        assert_eq!(doubled.dtype(), Some(half));
        assert_eq!(doubled.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(), vec![3.0, -4.0]);
    }
}

#[test]
fn float64_computation_on_the_gpu_is_an_error_not_an_exit() {
    let a = Array::from_slice(&[1.0f64, 2.0], &[2]).unwrap();
    let failed = a.add(&a).and_then(|sum| sum.to_vec::<f64>());
    assert!(!failed.unwrap_err().message().is_empty());
    // the thread still works afterwards
    let b = Array::from_f32(&[1.0], &[1]).unwrap();
    assert_eq!(b.add(&b).unwrap().to_vec_f32().unwrap(), vec![2.0]);
}

#[test]
fn zeros_ones_and_full_fill_a_shape() {
    let z = Array::zeros(&[2, 3], Dtype::Float32).unwrap();
    assert_eq!(z.shape(), vec![2, 3]);
    assert_eq!(z.to_vec_f32().unwrap(), vec![0.0; 6]);

    let o = Array::ones(&[3], Dtype::Int32).unwrap();
    assert_eq!(o.dtype(), Some(Dtype::Int32));
    assert_eq!(o.to_vec_i32().unwrap(), vec![1, 1, 1]);

    let f = Array::full(&[2, 2], 7i32).unwrap();
    assert_eq!(f.shape(), vec![2, 2]);
    assert_eq!(f.dtype(), Some(Dtype::Int32));
    assert_eq!(f.to_vec_i32().unwrap(), vec![7, 7, 7, 7]);
    assert_eq!(Array::full(&[2], 0.5f32).unwrap().to_vec_f32().unwrap(), vec![0.5, 0.5]);

    assert!(Array::zeros(&[-1], Dtype::Float32).is_err());
}

#[test]
fn arange_counts() {
    let ints = Array::arange(0.0, 5.0, 1.0, Dtype::Int32).unwrap();
    assert_eq!(ints.shape(), vec![5]);
    assert_eq!(ints.to_vec_i32().unwrap(), vec![0, 1, 2, 3, 4]);
    let quarters = Array::arange(0.0, 1.0, 0.25, Dtype::Float32).unwrap();
    assert_eq!(quarters.to_vec_f32().unwrap(), vec![0.0, 0.25, 0.5, 0.75]);
    let down = Array::arange(3.0, 0.0, -1.0, Dtype::Int32).unwrap();
    assert_eq!(down.to_vec_i32().unwrap(), vec![3, 2, 1]);
}

#[test]
fn item_reads_one_value_and_converts_it() {
    let scalar = Array::scalar(2.5f32).unwrap();
    assert_eq!(scalar.shape(), Vec::<i32>::new());
    assert_eq!(scalar.ndim(), 0);
    assert_eq!(scalar.item_f32().unwrap(), 2.5);
    assert_eq!(scalar.item_i32().unwrap(), 2);
    let one = Array::from_i32(&[41], &[1, 1]).unwrap();
    assert_eq!(one.item_i32().unwrap(), 41);
    assert_eq!(one.item_f32().unwrap(), 41.0);
    assert_eq!(one.add(&one).unwrap().item::<i64>().unwrap(), 82);
    // more than one element has no single value
    let two = Array::from_i32(&[1, 2], &[2]).unwrap();
    assert!(two.item_i32().is_err());
}
