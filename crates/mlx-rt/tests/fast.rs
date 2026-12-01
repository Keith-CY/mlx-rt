use mlx_rt::fast::{self, Mask};
use mlx_rt::{where_, Array, Dtype};

/// Float32 values between -1 and 1 that do not repeat in a short pattern.
fn values(shape: &[i32], salt: i32) -> Array {
    let count: i32 = shape.iter().product();
    let data: Vec<f32> = (0..count).map(|i| ((i * 7 + salt * 3) % 11 - 5) as f32 / 5.0).collect();
    Array::from_f32(&data, shape).unwrap()
}

fn assert_close(array: &Array, expected: &[f32]) {
    let got = array.to_vec_f32().unwrap();
    assert_eq!(got.len(), expected.len(), "{got:?} against {expected:?}");
    for (g, e) in got.iter().zip(expected) {
        assert!((g - e).abs() <= 1e-5, "{got:?} against {expected:?}");
    }
}

fn assert_same(a: &Array, b: &Array) {
    assert_eq!(a.shape(), b.shape());
    assert_close(a, &b.to_vec_f32().unwrap());
}

/// Attention written out with plain operations; `mask` is added to the scores.
fn attention_by_hand(q: &Array, k: &Array, v: &Array, scale: f32, mask: Option<&Array>) -> Array {
    let mut scores = q.mul(&Array::scalar(scale).unwrap()).unwrap().matmul(&k.swap_axes(-1, -2).unwrap()).unwrap();
    if let Some(mask) = mask {
        scores = scores.add(mask).unwrap();
    }
    scores.softmax(-1).unwrap().matmul(v).unwrap()
}

/// 0 where query `i` may see key `j` (`j <= i`), a large negative number elsewhere.
fn causal_scores_mask(length: i32) -> Array {
    Array::full(&[length, length], -1e9f32).unwrap().triu(1).unwrap()
}

#[test]
fn attention_without_a_mask_is_softmax_of_the_scores_times_the_values() {
    // one batch, two heads, three positions, four features
    let q = values(&[1, 2, 3, 4], 0);
    let k = values(&[1, 2, 3, 4], 1);
    let v = values(&[1, 2, 3, 4], 2);
    let out = fast::scaled_dot_product_attention(&q, &k, &v, 0.5, Mask::None).unwrap();
    assert_eq!(out.shape(), vec![1, 2, 3, 4]);
    assert_eq!(out.dtype(), Some(Dtype::Float32));
    assert_same(&out, &attention_by_hand(&q, &k, &v, 0.5, None));

    // five keys for three queries
    let k = values(&[1, 2, 5, 4], 3);
    let v = values(&[1, 2, 5, 4], 4);
    let out = fast::scaled_dot_product_attention(&q, &k, &v, 0.5, Mask::None).unwrap();
    assert_eq!(out.shape(), vec![1, 2, 3, 4]);
    assert_same(&out, &attention_by_hand(&q, &k, &v, 0.5, None));

    // keys of another width than the queries
    assert!(fast::scaled_dot_product_attention(&q, &values(&[1, 2, 3, 2], 0), &v, 0.5, Mask::None).is_err());
}

#[test]
fn causal_attention_does_not_look_ahead() {
    let q = values(&[1, 2, 4, 4], 0);
    let k = values(&[1, 2, 4, 4], 1);
    let v = values(&[1, 2, 4, 4], 2);
    let out = fast::scaled_dot_product_attention(&q, &k, &v, 0.5, Mask::Causal).unwrap();
    assert_same(&out, &attention_by_hand(&q, &k, &v, 0.5, Some(&causal_scores_mask(4))));
    // the first position sees only itself, so it gets its own value back
    let first = out.slice_axis(2, 0, 1, 1).unwrap();
    assert_same(&first, &v.slice_axis(2, 0, 1, 1).unwrap());
}

#[test]
fn attention_takes_a_mask_as_an_array() {
    let q = values(&[1, 2, 4, 4], 0);
    let k = values(&[1, 2, 4, 4], 1);
    let v = values(&[1, 2, 4, 4], 2);
    let causal = fast::scaled_dot_product_attention(&q, &k, &v, 0.5, Mask::Causal).unwrap();

    // numbers added to the scores
    let added = causal_scores_mask(4);
    let out = fast::scaled_dot_product_attention(&q, &k, &v, 0.5, Mask::Array(&added)).unwrap();
    assert_same(&out, &causal);

    // bools: true where a query may look
    let allowed = added.eq(&Array::scalar(0.0f32).unwrap()).unwrap();
    assert_eq!(allowed.dtype(), Some(Dtype::Bool));
    let out = fast::scaled_dot_product_attention(&q, &k, &v, 0.5, Mask::Array(&allowed)).unwrap();
    assert_same(&out, &causal);

    // a mask that hides the last key from everyone, which no causal mask does
    let hide_last = Array::from_slice(&[true, true, true, false], &[4]).unwrap();
    let out = fast::scaled_dot_product_attention(&q, &k, &v, 0.5, Mask::Array(&hide_last)).unwrap();
    let scores_mask = where_(&hide_last, &Array::scalar(0.0f32).unwrap(), &Array::scalar(-1e9f32).unwrap()).unwrap();
    assert_same(&out, &attention_by_hand(&q, &k, &v, 0.5, Some(&scores_mask)));

    // a mask that does not broadcast against [4, 4]
    let wrong = Array::from_slice(&[true, false, true], &[3]).unwrap();
    let out = fast::scaled_dot_product_attention(&q, &k, &v, 0.5, Mask::Array(&wrong));
    assert!(out.and_then(|o| o.eval()).is_err());
}

#[test]
fn rms_norm_divides_by_the_root_mean_square() {
    // rows [3, 4, 0, 0] and [2, 2, 2, 2]: root mean squares 2.5 and 2
    let x = Array::from_f32(&[3.0, 4.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0], &[2, 4]).unwrap();
    assert_close(&fast::rms_norm(&x, None, 0.0).unwrap(), &[1.2, 1.6, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    let weight = Array::from_f32(&[1.0, 2.0, 3.0, -1.0], &[4]).unwrap();
    assert_close(&fast::rms_norm(&x, Some(&weight), 0.0).unwrap(), &[1.2, 3.2, 0.0, 0.0, 1.0, 2.0, 3.0, -1.0]);
    // eps goes under the root: [2, 2, 2, 2] with eps 5 is 2 / sqrt(4 + 5)
    let padded = fast::rms_norm(&x, None, 5.0).unwrap().to_vec_f32().unwrap();
    assert!((padded[4] - 2.0 / 3.0).abs() <= 1e-5, "{padded:?}");
    // a weight of the wrong length
    let short = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    assert!(fast::rms_norm(&x, Some(&short), 0.0).is_err());
}

#[test]
fn layer_norm_centres_and_scales() {
    // mean 2.5, variance 1.25
    let x = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]).unwrap();
    let unit = [-1.3416408, -0.4472136, 0.4472136, 1.3416408];
    assert_close(&fast::layer_norm(&x, None, None, 0.0).unwrap(), &unit);
    let weight = Array::from_f32(&[2.0, 2.0, 2.0, 2.0], &[4]).unwrap();
    let bias = Array::from_f32(&[1.0, 1.0, 1.0, 1.0], &[4]).unwrap();
    let scaled: Vec<f32> = unit.iter().map(|u| 2.0 * u + 1.0).collect();
    assert_close(&fast::layer_norm(&x, Some(&weight), Some(&bias), 0.0).unwrap(), &scaled);
    let doubled: Vec<f32> = unit.iter().map(|u| 2.0 * u).collect();
    assert_close(&fast::layer_norm(&x, Some(&weight), None, 0.0).unwrap(), &doubled);
    let shifted: Vec<f32> = unit.iter().map(|u| u + 1.0).collect();
    assert_close(&fast::layer_norm(&x, None, Some(&bias), 0.0).unwrap(), &shifted);
    let short = Array::from_f32(&[1.0, 2.0], &[2]).unwrap();
    assert!(fast::layer_norm(&x, Some(&short), None, 0.0).is_err());
}

#[test]
fn rope_turns_each_pair_by_its_position() {
    // three positions of the pair (1, 0): position p turns it to (cos p, sin p)
    let x = Array::from_f32(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0], &[1, 3, 2]).unwrap();
    let (c1, s1) = (1.0f32.cos(), 1.0f32.sin());
    let (c2, s2) = (2.0f32.cos(), 2.0f32.sin());
    let (c3, s3) = (3.0f32.cos(), 3.0f32.sin());
    let out = fast::rope(&x, 2, false, 10000.0, 1.0, 0).unwrap();
    assert_eq!(out.shape(), vec![1, 3, 2]);
    assert_close(&out, &[1.0, 0.0, c1, s1, c2, s2]);
    // an offset moves every position along
    assert_close(&fast::rope(&x, 2, false, 10000.0, 1.0, 1).unwrap(), &[c1, s1, c2, s2, c3, s3]);
    // the scale multiplies the positions
    assert_close(&fast::rope(&x, 2, false, 10000.0, 2.0, 0).unwrap(), &[1.0, 0.0, c2, s2, 4.0f32.cos(), 4.0f32.sin()]);
    // with one pair the two layouts are the same
    assert_close(&fast::rope(&x, 2, true, 10000.0, 1.0, 0).unwrap(), &[1.0, 0.0, c1, s1, c2, s2]);
    // fewer than three dimensions
    assert!(fast::rope(&x.reshape(&[3, 2]).unwrap(), 2, false, 10000.0, 1.0, 0).is_err());
}

#[test]
fn rope_pairs_features_in_two_layouts_and_slows_down_with_the_base() {
    // the second pair turns by p * base^(-1/2): with base 4, half the angle of the first
    let x = Array::from_f32(&[1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], &[1, 2, 4]).unwrap();
    let out = fast::rope(&x, 4, false, 4.0, 1.0, 1).unwrap();
    let (c1, s1, ch, sh) = (1.0f32.cos(), 1.0f32.sin(), 0.5f32.cos(), 0.5f32.sin());
    let (c2, s2) = (2.0f32.cos(), 2.0f32.sin());
    // features (0, 2) and (1, 3) are the pairs
    assert_close(&out, &[c1, ch, s1, sh, c2, c1, s2, s1]);

    // the traditional layout pairs (0, 1) and (2, 3): the same turn on reordered features
    let y = values(&[2, 3, 4], 5);
    let reorder = Array::from_i32(&[0, 2, 1, 3], &[4]).unwrap();
    let traditional = fast::rope(&y, 4, true, 100.0, 1.0, 2).unwrap();
    let split = fast::rope(&y.take(&reorder, -1).unwrap(), 4, false, 100.0, 1.0, 2).unwrap();
    assert_same(&traditional, &split.take(&reorder, -1).unwrap());

    // a turn keeps the length of every pair, so the sum of squares stays
    let before = y.square().unwrap().sum(Some(-1), false).unwrap();
    let after = traditional.square().unwrap().sum(Some(-1), false).unwrap();
    assert_same(&after, &before);

    // only the first `dims` features are turned
    let partial = fast::rope(&y, 2, false, 100.0, 1.0, 2).unwrap();
    assert_same(&partial.slice_axis(-1, 2, 4, 1).unwrap(), &y.slice_axis(-1, 2, 4, 1).unwrap());
}
