use mlx_rt::{Array, Dtype};

#[test]
fn adds_on_the_gpu_and_reads_back() {
    let a = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let b = Array::from_f32(&[10.0, 20.0], &[2]).unwrap();
    let sum = a.add(&b).unwrap();
    assert_eq!(sum.shape(), vec![2, 2]);
    assert_eq!(sum.dtype(), Some(Dtype::Float32));
    assert_eq!(sum.to_vec_f32().unwrap(), vec![11.0, 22.0, 13.0, 24.0]);
}

#[test]
fn a_clone_shares_the_data_and_outlives_the_original() {
    let a = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    let kept = a.clone();
    drop(a);
    assert_eq!(kept.to_vec_f32().unwrap(), vec![1.0, 2.0]);
}

#[test]
fn a_failed_operation_is_an_error_not_an_exit() {
    let a = Array::from_f32(&[1.0, 2.0, 3.0], &[3]).unwrap();
    let b = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    let err = a.add(&b).unwrap_err();
    assert!(!err.message().is_empty());
    // the thread still works afterwards
    assert_eq!(a.add(&a).unwrap().to_vec_f32().unwrap(), vec![2.0, 4.0, 6.0]);
    assert!(Array::from_f32(&[1.0], &[2]).is_err());
}

#[test]
fn matmul_multiplies() {
    let a = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let identity = Array::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
    assert_eq!(a.matmul(&identity).unwrap().to_vec_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn many_arrays_come_and_go() {
    // each iteration drops what it made; the test passing under a memory limit is the point
    let base = Array::from_f32(&vec![1.0; 1 << 16], &[1 << 16]).unwrap();
    for _ in 0..2000 {
        let next = base.add(&base).unwrap();
        next.eval().unwrap();
    }
}
