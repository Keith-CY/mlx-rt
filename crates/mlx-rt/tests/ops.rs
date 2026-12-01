use mlx_rt::{where_, Array, Dtype};

fn floats(values: &[f32]) -> Array {
    Array::from_f32(values, &[values.len() as i32]).unwrap()
}

/// [[1, 2, 3], [4, 5, 6]]
fn two_by_three() -> Array {
    Array::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap()
}

/// The GPU's float32 functions agree with the exact value to a few units in the last place.
fn assert_close(array: &Array, expected: &[f32]) {
    let got = array.to_vec_f32().unwrap();
    assert_eq!(got.len(), expected.len(), "{got:?} against {expected:?}");
    for (g, e) in got.iter().zip(expected) {
        assert!((g - e).abs() <= 1e-5, "{got:?} against {expected:?}");
    }
}

#[test]
fn subtracts_multiplies_and_divides() {
    let a = floats(&[6.0, 8.0, -3.0]);
    let b = floats(&[2.0, 4.0, 2.0]);
    assert_eq!(a.sub(&b).unwrap().to_vec_f32().unwrap(), vec![4.0, 4.0, -5.0]);
    assert_eq!(a.mul(&b).unwrap().to_vec_f32().unwrap(), vec![12.0, 32.0, -6.0]);
    assert_eq!(a.div(&b).unwrap().to_vec_f32().unwrap(), vec![3.0, 2.0, -1.5]);
    // broadcasting against a scalar
    let two = Array::scalar(2.0f32).unwrap();
    assert_eq!(a.mul(&two).unwrap().to_vec_f32().unwrap(), vec![12.0, 16.0, -6.0]);
    // integers stay integers except under division
    let i = Array::from_i32(&[7, 9], &[2]).unwrap();
    let j = Array::from_i32(&[2, 3], &[2]).unwrap();
    assert_eq!(i.sub(&j).unwrap().to_vec_i32().unwrap(), vec![5, 6]);
    assert_eq!(i.mul(&j).unwrap().to_vec_i32().unwrap(), vec![14, 27]);
    let quotient = i.div(&j).unwrap();
    assert_eq!(quotient.dtype(), Some(Dtype::Float32));
    assert_eq!(quotient.to_vec_f32().unwrap(), vec![3.5, 3.0]);
    assert!(a.sub(&floats(&[1.0, 2.0])).is_err());
}

#[test]
fn neg_negates() {
    assert_eq!(floats(&[1.0, -2.5, 0.0]).neg().unwrap().to_vec_f32().unwrap(), vec![-1.0, 2.5, 0.0]);
    assert_eq!(Array::from_i32(&[3, -4], &[2]).unwrap().neg().unwrap().to_vec_i32().unwrap(), vec![-3, 4]);
    // there is no negative of a bool
    assert!(Array::from_slice(&[true], &[1]).unwrap().neg().is_err());
}

#[test]
fn exp_and_log() {
    assert_close(&floats(&[0.0, 1.0, -1.0]).exp().unwrap(), &[1.0, 2.7182818, 0.36787944]);
    assert_close(&floats(&[1.0, 2.0, 0.5]).log().unwrap(), &[0.0, 0.6931472, -0.6931472]);
}

#[test]
fn sqrt_and_rsqrt() {
    assert_close(&floats(&[4.0, 9.0, 2.0]).sqrt().unwrap(), &[2.0, 3.0, 1.4142135]);
    assert_close(&floats(&[4.0, 16.0, 0.25]).rsqrt().unwrap(), &[0.5, 0.25, 2.0]);
}

#[test]
fn tanh_sigmoid_and_erf() {
    assert_close(&floats(&[0.0, 1.0, -1.0]).tanh().unwrap(), &[0.0, 0.7615942, -0.7615942]);
    // 1 / (1 + e^-2) = 0.880797; at ln 3 the value is exactly 3/4
    assert_close(&floats(&[0.0, 2.0, 1.0986123]).sigmoid().unwrap(), &[0.5, 0.8807971, 0.75]);
    assert_close(&floats(&[0.0, 1.0, -0.5]).erf().unwrap(), &[0.0, 0.8427008, -0.5204999]);
}

#[test]
fn maximum_and_minimum_pick_per_element() {
    let a = floats(&[1.0, 5.0, -2.0]);
    let b = floats(&[3.0, 4.0, -7.0]);
    assert_eq!(a.maximum(&b).unwrap().to_vec_f32().unwrap(), vec![3.0, 5.0, -2.0]);
    assert_eq!(a.minimum(&b).unwrap().to_vec_f32().unwrap(), vec![1.0, 4.0, -7.0]);
    // against a scalar: what a ReLU is
    let zero = Array::scalar(0.0f32).unwrap();
    assert_eq!(a.maximum(&zero).unwrap().to_vec_f32().unwrap(), vec![1.0, 5.0, 0.0]);
}

#[test]
fn comparisons_give_bools() {
    let a = floats(&[1.0, 2.0, 3.0]);
    let b = floats(&[2.0, 2.0, 2.0]);
    let equal = a.eq(&b).unwrap();
    assert_eq!(equal.dtype(), Some(Dtype::Bool));
    assert_eq!(equal.to_vec::<bool>().unwrap(), vec![false, true, false]);
    assert_eq!(a.lt(&b).unwrap().to_vec::<bool>().unwrap(), vec![true, false, false]);
    assert_eq!(a.le(&b).unwrap().to_vec::<bool>().unwrap(), vec![true, true, false]);
    assert_eq!(a.gt(&b).unwrap().to_vec::<bool>().unwrap(), vec![false, false, true]);
    assert_eq!(a.ge(&b).unwrap().to_vec::<bool>().unwrap(), vec![false, true, true]);
    assert!(a.lt(&floats(&[1.0, 2.0])).is_err());
}

#[test]
fn where_chooses_by_a_condition() {
    let condition = Array::from_slice(&[true, false, true], &[3]).unwrap();
    let x = floats(&[1.0, 2.0, 3.0]);
    let y = floats(&[10.0, 20.0, 30.0]);
    assert_eq!(where_(&condition, &x, &y).unwrap().to_vec_f32().unwrap(), vec![1.0, 20.0, 3.0]);
    // a mask built by a comparison, filled with a scalar
    let masked = where_(&x.gt(&floats(&[1.5, 1.5, 1.5])).unwrap(), &x, &Array::scalar(-1.0f32).unwrap()).unwrap();
    assert_eq!(masked.to_vec_f32().unwrap(), vec![-1.0, 2.0, 3.0]);
    assert!(where_(&condition, &x, &floats(&[1.0, 2.0])).is_err());
}

#[test]
fn sum_and_mean() {
    let a = two_by_three();
    let total = a.sum(None, false).unwrap();
    assert_eq!(total.shape(), Vec::<i32>::new());
    assert_eq!(total.item_f32().unwrap(), 21.0);
    assert_eq!(a.sum(None, true).unwrap().shape(), vec![1, 1]);
    assert_eq!(a.sum(Some(0), false).unwrap().to_vec_f32().unwrap(), vec![5.0, 7.0, 9.0]);
    let rows = a.sum(Some(1), true).unwrap();
    assert_eq!(rows.shape(), vec![2, 1]);
    assert_eq!(rows.to_vec_f32().unwrap(), vec![6.0, 15.0]);
    assert_eq!(a.sum(Some(-1), false).unwrap().to_vec_f32().unwrap(), vec![6.0, 15.0]);
    assert!(a.sum(Some(2), false).is_err());

    assert_eq!(a.mean(None, false).unwrap().item_f32().unwrap(), 3.5);
    assert_eq!(a.mean(Some(1), false).unwrap().to_vec_f32().unwrap(), vec![2.0, 5.0]);
    let columns = a.mean(Some(0), true).unwrap();
    assert_eq!(columns.shape(), vec![1, 3]);
    assert_eq!(columns.to_vec_f32().unwrap(), vec![2.5, 3.5, 4.5]);
}

#[test]
fn max_and_min() {
    // [[1, 9, 3], [7, 5, 6]]
    let a = Array::from_f32(&[1.0, 9.0, 3.0, 7.0, 5.0, 6.0], &[2, 3]).unwrap();
    assert_eq!(a.max(None, false).unwrap().item_f32().unwrap(), 9.0);
    assert_eq!(a.max(Some(0), false).unwrap().to_vec_f32().unwrap(), vec![7.0, 9.0, 6.0]);
    let rows = a.max(Some(1), true).unwrap();
    assert_eq!(rows.shape(), vec![2, 1]);
    assert_eq!(rows.to_vec_f32().unwrap(), vec![9.0, 7.0]);

    assert_eq!(a.min(None, false).unwrap().item_f32().unwrap(), 1.0);
    assert_eq!(a.min(None, true).unwrap().shape(), vec![1, 1]);
    assert_eq!(a.min(Some(0), false).unwrap().to_vec_f32().unwrap(), vec![1.0, 5.0, 3.0]);
    assert_eq!(a.min(Some(1), false).unwrap().to_vec_f32().unwrap(), vec![1.0, 5.0]);
}

#[test]
fn argmax_gives_positions() {
    // [[1, 9, 3], [7, 5, 6]]
    let a = Array::from_f32(&[1.0, 9.0, 3.0, 7.0, 5.0, 6.0], &[2, 3]).unwrap();
    let overall = a.argmax(None, false).unwrap();
    assert_eq!(overall.dtype(), Some(Dtype::Uint32));
    assert_eq!(overall.shape(), Vec::<i32>::new());
    assert_eq!(overall.item_i32().unwrap(), 1);
    assert_eq!(a.argmax(None, true).unwrap().shape(), vec![1, 1]);
    assert_eq!(a.argmax(Some(1), false).unwrap().to_vec::<u32>().unwrap(), vec![1, 0]);
    let columns = a.argmax(Some(0), true).unwrap();
    assert_eq!(columns.shape(), vec![1, 3]);
    assert_eq!(columns.to_vec::<u32>().unwrap(), vec![1, 0, 1]);
    assert!(a.argmax(Some(2), false).is_err());
}

#[test]
fn softmax_sums_to_one_along_the_axis() {
    // rows [0, ln 3] and [0, 0]: e^0 : e^(ln 3) is 1 : 3
    let a = Array::from_f32(&[0.0, 1.0986123, 0.0, 0.0], &[2, 2]).unwrap();
    assert_close(&a.softmax(-1).unwrap(), &[0.25, 0.75, 0.5, 0.5]);
    // along the columns: [0, 0] and [ln 3, 0]
    assert_close(&a.softmax(0).unwrap(), &[0.5, 0.75, 0.5, 0.25]);
    assert!(a.softmax(2).is_err());
}
