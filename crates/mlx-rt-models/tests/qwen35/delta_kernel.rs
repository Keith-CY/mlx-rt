//! mlx-lm's gated delta kernels, run through `MetalKernel`, against MLX's own
//! `fast::gated_delta_update`: the same recurrence, summed in another order, so equal within
//! float32 rounding. Every variant: the packed kernel, the generic one with gates per head or per
//! key feature, with and without a mask, in float32 and bfloat16.
use mlx_rt::fast::gated_delta_update;
use mlx_rt::{random, Array, Dtype};
use mlx_rt_models::qwen35::delta_kernel::gated_delta_kernel;

struct Inputs {
    q: Array,
    k: Array,
    v: Array,
    g: Array,
    beta: Array,
    state: Array,
    mask: Array,
}

/// Inputs of `batch` sequences of `length` positions, two key heads of `dk` and four value heads of
/// 16, with queries and keys near unit length and gates near one, as a model's are.
fn inputs(seed: u64, batch: i32, length: i32, dk: i32, vectorized: bool, dtype: Dtype) -> Inputs {
    let key = |i: u64| random::key(seed * 16 + i).unwrap();
    let normal =
        |i: u64, shape: &[i32], scale: f32| random::normal(shape, Dtype::Float32, 0.0, scale, Some(&key(i))).unwrap();
    let uniform = |i: u64, shape: &[i32], low: f32, high: f32| {
        random::uniform(shape, Dtype::Float32, low, high, Some(&key(i))).unwrap()
    };
    let scale = 1.0 / (dk as f32).sqrt();
    let gates: &[i32] = if vectorized { &[batch, length, 4, dk] } else { &[batch, length, 4] };
    // every third position left out
    let kept: Vec<bool> = (0..batch * length).map(|p| p % 3 != 1).collect();
    Inputs {
        q: normal(0, &[batch, length, 2, dk], scale).astype(dtype).unwrap(),
        k: normal(1, &[batch, length, 2, dk], scale).astype(dtype).unwrap(),
        v: normal(2, &[batch, length, 4, 16], 1.0).astype(dtype).unwrap(),
        g: uniform(3, gates, 0.5, 1.0),
        beta: uniform(4, &[batch, length, 4], 0.0, 1.0).astype(dtype).unwrap(),
        state: normal(5, &[batch, 4, 16, dk], 0.5),
        mask: Array::from_slice(&kept, &[batch, length]).unwrap(),
    }
}

fn worst(a: &Array, b: &Array) -> f32 {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    let (a, b) = (a.astype(Dtype::Float32).unwrap(), b.astype(Dtype::Float32).unwrap());
    a.sub(&b).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap()
}

fn compare(label: &str, x: &Inputs, masked: bool, state: bool, tolerance: f32) {
    let mask = masked.then_some(&x.mask);
    let state = state.then_some(&x.state);
    let (y, s) = gated_delta_kernel(&x.q, &x.k, &x.v, &x.g, &x.beta, state, mask).unwrap();
    let (y_ref, s_ref) = gated_delta_update(&x.q, &x.k, &x.v, &x.g, &x.beta, state, mask).unwrap();
    let (dy, ds) = (worst(&y, &y_ref), worst(&s, &s_ref));
    println!("delta kernel | {label} | output {dy:e} | state {ds:e}");
    assert!(dy <= tolerance && ds <= tolerance, "{label}: output off by {dy}, state by {ds}");
}

#[test]
fn every_variant_agrees_with_mlx() {
    for (dtype, tolerance) in [(Dtype::Float32, 1e-4), (Dtype::Bfloat16, 3e-2)] {
        let name = format!("{dtype:?}");
        // the packed kernel: key dimension 128, gates per head, no mask
        compare(&format!("{name} packed"), &inputs(1, 1, 7, 128, false, dtype), false, true, tolerance);
        compare(&format!("{name} packed, no state"), &inputs(2, 2, 3, 128, false, dtype), false, false, tolerance);
        // the generic kernel: another key dimension, or a mask, or gates per key feature
        compare(&format!("{name} generic"), &inputs(3, 1, 7, 64, false, dtype), false, true, tolerance);
        compare(&format!("{name} masked"), &inputs(4, 2, 6, 128, false, dtype), true, true, tolerance);
        compare(&format!("{name} vectorized"), &inputs(5, 1, 7, 64, true, dtype), false, true, tolerance);
        compare(&format!("{name} vectorized, masked"), &inputs(6, 2, 6, 64, true, dtype), true, true, tolerance);
    }
}

#[test]
fn a_masked_position_leaves_the_state_alone_and_gives_zeros() {
    let x = inputs(7, 1, 3, 64, false, Dtype::Float32);
    let none = Array::from_slice(&[false, false, false], &[1, 3]).unwrap();
    let (y, s) = gated_delta_kernel(&x.q, &x.k, &x.v, &x.g, &x.beta, Some(&x.state), Some(&none)).unwrap();
    assert_eq!(y.abs().unwrap().max(None, false).unwrap().item_f32().unwrap(), 0.0);
    assert_eq!(worst(&s, &x.state), 0.0);
}
