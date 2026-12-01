use mlx_rt::fast::{self, Mask};
use mlx_rt::{random, stack, where_, Array, Dtype};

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

/// Requires two float32 arrays of one shape to agree within `tolerance` everywhere.
fn assert_near(a: &Array, b: &Array, tolerance: f32) {
    assert_eq!(a.shape(), b.shape());
    let off = a.sub(b).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap();
    // written so that a NaN fails
    assert!(off <= tolerance, "off by {off}, more than {tolerance}");
}

/// The gated delta rule written out with matrix products, one position after another, in float32.
/// Returns the outputs and the memory after the last position.
fn gated_delta_by_hand(q: &Array, k: &Array, v: &Array, gates: &Array, beta: &Array, state: &Array) -> (Array, Array) {
    let (length, shared) = (q.shape()[1], v.shape()[2] / q.shape()[2]);
    // position `at` of `[batch, length, heads, ...]`, as `[batch, heads, ...]`
    let at = |x: &Array, at: i32| x.slice_axis(1, at, at + 1, 1).unwrap().squeeze_axes(&[1]).unwrap();
    let mut memory = state.clone();
    let mut outputs = Vec::new();
    for position in 0..length {
        // [batch, value_heads, key_dim, 1]: every value head with the key of its key head
        let key = at(k, position).repeat(shared, 1).unwrap().expand_dims(-1).unwrap();
        let query = at(q, position).repeat(shared, 1).unwrap().expand_dims(-1).unwrap();
        let value = at(v, position).expand_dims(-1).unwrap();
        let gate = at(gates, position).expand_dims(-1).unwrap().expand_dims(-1).unwrap();
        let rate = at(beta, position).expand_dims(-1).unwrap().expand_dims(-1).unwrap();

        memory = memory.mul(&gate).unwrap();
        let error = value.sub(&memory.matmul(&key).unwrap()).unwrap().mul(&rate).unwrap();
        memory = memory.add(&error.matmul(&key.swap_axes(-1, -2).unwrap()).unwrap()).unwrap();
        outputs.push(memory.matmul(&query).unwrap().squeeze_axes(&[-1]).unwrap());
    }
    let outputs: Vec<&Array> = outputs.iter().collect();
    (stack(&outputs, 1).unwrap(), memory)
}

/// Inputs of the size the Metal kernel takes: five positions, two key heads of 64 features, four
/// value heads of 16. Queries and keys have a length near one, as a model's normalized ones do.
fn gated_delta_inputs() -> [Array; 6] {
    let normal = |shape: &[i32], seed: u64, scale: f32| {
        random::normal(shape, Dtype::Float32, 0.0, scale, Some(&random::key(seed).unwrap())).unwrap()
    };
    let uniform = |shape: &[i32], seed: u64, low: f32| {
        random::uniform(shape, Dtype::Float32, low, 1.0, Some(&random::key(seed).unwrap())).unwrap()
    };
    [
        normal(&[1, 5, 2, 64], 1, 0.125),
        normal(&[1, 5, 2, 64], 2, 0.125),
        normal(&[1, 5, 4, 16], 3, 1.0),
        uniform(&[1, 5, 4], 4, 0.5),
        uniform(&[1, 5, 4], 5, 0.0),
        normal(&[1, 4, 16, 64], 6, 0.5),
    ]
}

#[test]
fn gated_delta_fades_corrects_and_reads_the_memory() {
    // one head, keys of two features, values of one, two positions
    let q = Array::from_f32(&[1.0, 0.0, 1.0, 1.0], &[1, 2, 1, 2]).unwrap();
    let k = Array::from_f32(&[1.0, 0.0, 0.0, 1.0], &[1, 2, 1, 2]).unwrap();
    let v = Array::from_f32(&[2.0, 3.0], &[1, 2, 1, 1]).unwrap();
    let gates = Array::from_f32(&[0.5, 0.5], &[1, 2, 1]).unwrap();
    let beta = Array::from_f32(&[1.0, 0.5], &[1, 2, 1]).unwrap();
    let (out, state) = fast::gated_delta_update(&q, &k, &v, &gates, &beta, None, None).unwrap();
    // Position 0: the empty memory learns key (1, 0) -> 2 in full and reads 2 back.
    // Position 1: it fades to (1, 0), learns half of key (0, 1) -> 3, and query (1, 1) reads 1 + 1.5.
    assert_eq!(out.shape(), vec![1, 2, 1, 1]);
    assert_close(&out, &[2.0, 2.5]);
    assert_eq!(state.shape(), vec![1, 1, 1, 2]);
    assert_close(&state, &[1.0, 1.5]);

    // a masked position gives zero and leaves the memory as it was
    let mask = Array::from_slice(&[true, false], &[1, 2]).unwrap();
    let (out, state) = fast::gated_delta_update(&q, &k, &v, &gates, &beta, None, Some(&mask)).unwrap();
    assert_close(&out, &[2.0, 0.0]);
    assert_close(&state, &[2.0, 0.0]);
}

#[test]
fn the_gated_delta_kernel_computes_the_recurrence() {
    let [q, k, v, gates, beta, state] = gated_delta_inputs();
    let (out, memory) = fast::gated_delta_update(&q, &k, &v, &gates, &beta, Some(&state), None).unwrap();
    assert_eq!(out.shape(), vec![1, 5, 4, 16]);
    assert_eq!(memory.shape(), vec![1, 4, 16, 64]);
    let (by_hand, memory_by_hand) = gated_delta_by_hand(&q, &k, &v, &gates, &beta, &state);
    // sums of 64 products of values around one, added in another order
    assert_near(&out, &by_hand, 1e-4);
    assert_near(&memory, &memory_by_hand, 1e-4);

    // without a state to start from the memory is zeros
    let zeros = Array::zeros(&[1, 4, 16, 64], Dtype::Float32).unwrap();
    let (out, _) = fast::gated_delta_update(&q, &k, &v, &gates, &beta, None, None).unwrap();
    assert_near(&out, &gated_delta_by_hand(&q, &k, &v, &gates, &beta, &zeros).0, 1e-4);

    // three positions and then two, the memory handed on, are the five at once
    let cut = |x: &Array| x.split_at(&[3], 1).unwrap();
    let (q2, k2, v2, g2, b2) = (cut(&q), cut(&k), cut(&v), cut(&gates), cut(&beta));
    let (first, carried) =
        fast::gated_delta_update(&q2[0], &k2[0], &v2[0], &g2[0], &b2[0], Some(&state), None).unwrap();
    let (second, last) =
        fast::gated_delta_update(&q2[1], &k2[1], &v2[1], &g2[1], &b2[1], Some(&carried), None).unwrap();
    let (whole, memory) = fast::gated_delta_update(&q, &k, &v, &gates, &beta, Some(&state), None).unwrap();
    assert_near(&mlx_rt::concatenate(&[&first, &second], 1).unwrap(), &whole, 1e-5);
    assert_near(&last, &memory, 1e-5);
}

#[test]
fn gated_delta_keeps_half_precision_outputs_and_a_float32_memory() {
    let [q, k, v, gates, beta, state] = gated_delta_inputs();
    let half = |x: &Array| x.astype(Dtype::Bfloat16).unwrap();
    let (out, memory) =
        fast::gated_delta_update(&half(&q), &half(&k), &half(&v), &gates, &half(&beta), Some(&state), None).unwrap();
    assert_eq!(out.dtype(), Some(Dtype::Bfloat16));
    assert_eq!(memory.dtype(), Some(Dtype::Float32));
    // the same numbers as in float32, to what bfloat16 inputs and outputs can hold
    let (full, _) = fast::gated_delta_update(&q, &k, &v, &gates, &beta, Some(&state), None).unwrap();
    let off = out.astype(Dtype::Float32).unwrap().sub(&full).unwrap().abs().unwrap();
    let off = off.max(None, false).unwrap().item_f32().unwrap();
    assert!(off > 0.0 && off <= 0.1, "bfloat16 is off by {off}");
}

#[test]
fn gated_delta_checks_the_shapes() {
    let [q, k, v, gates, beta, state] = gated_delta_inputs();
    let run = |q: &Array, k: &Array, v: &Array, gates: &Array, beta: &Array, state: Option<&Array>| {
        fast::gated_delta_update(q, k, v, gates, beta, state, None)
    };
    assert!(run(&q, &k, &v, &gates, &beta, Some(&state)).is_ok());
    let failed = |result: mlx_rt::Result<(Array, Array)>, what: &str| {
        let message = result.unwrap_err().message().to_string();
        assert!(message.contains(what), "{message}");
    };
    // three value heads on two key heads
    let three = v.slice_axis(2, 0, 3, 1).unwrap();
    failed(run(&q, &k, &three, &gates, &beta, None), "not a multiple");
    // keys of another width than the queries
    failed(run(&q, &k.slice_axis(3, 0, 32, 1).unwrap(), &v, &gates, &beta, None), "the keys");
    // values, gates and beta of four positions against queries of five
    failed(run(&q, &k, &v.slice_axis(1, 0, 4, 1).unwrap(), &gates, &beta, None), "the values");
    failed(run(&q, &k, &v, &gates.slice_axis(1, 0, 4, 1).unwrap(), &beta, None), "the gates");
    failed(run(&q, &k, &v, &gates, &beta.slice_axis(2, 0, 2, 1).unwrap(), None), "beta");
    // a memory with keys and values the other way around
    failed(run(&q, &k, &v, &gates, &beta, Some(&state.swap_axes(2, 3).unwrap())), "the state");
    failed(run(&q.reshape(&[5, 2, 64]).unwrap(), &k, &v, &gates, &beta, None), "four dimensions");
    let mask = Array::from_slice(&[true; 4], &[1, 4]).unwrap();
    failed(fast::gated_delta_update(&q, &k, &v, &gates, &beta, None, Some(&mask)), "the mask");
    // a gate for every key feature is a shape MLX takes
    let wide = gates.expand_dims(-1).unwrap().broadcast_to(&[1, 5, 4, 64]).unwrap();
    let (out, _) = run(&q, &k, &v, &wide, &beta, None).unwrap();
    assert_near(&out, &run(&q, &k, &v, &gates, &beta, None).unwrap().0, 1e-5);
}
