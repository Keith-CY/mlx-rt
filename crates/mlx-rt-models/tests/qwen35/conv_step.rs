//! The convolution's decoding step as one kernel against the operations it replaces: the kept
//! inputs and the new one concatenated, MLX's depthwise `conv1d`, SiLU compiled as the model
//! compiles it, and the last inputs kept. Equal bit for bit, in bfloat16 and float32, with the
//! kept inputs in the input's type or in float32.
use mlx_rt::{concatenate, conv1d, random, Array, Compiled, Dtype};
use mlx_rt_models::qwen35::conv_step::conv_step;

fn reference(state: &Array, x: &Array, weight: &Array) -> (Array, Array) {
    let dtype = x.dtype().unwrap();
    let silu = Compiled::shapeless(|inputs| Ok(vec![inputs[0].mul(&inputs[0].sigmoid()?)?])).unwrap();
    let (taps, channels) = (weight.shape()[1], x.shape()[2]);
    let input = concatenate(&[&state.astype(dtype).unwrap(), x], 1).unwrap();
    let conv = conv1d(&input, weight, 1, 0, 1, channels).unwrap();
    let y = silu.call(&[&conv]).unwrap().pop().unwrap();
    let kept = input.slice_axis(1, -(taps - 1), taps, 1).unwrap().contiguous().unwrap();
    (y, kept.astype(state.dtype().unwrap()).unwrap())
}

fn bits(a: &Array) -> Vec<u32> {
    a.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn one_kernel_computes_what_the_operations_do() {
    for (dtype, state_type) in [
        (Dtype::Bfloat16, Dtype::Bfloat16),
        (Dtype::Bfloat16, Dtype::Float32),
        (Dtype::Float16, Dtype::Float32),
        (Dtype::Float32, Dtype::Float32),
    ] {
        for (sequences, channels, taps) in [(1, 300, 4), (3, 8192, 4), (2, 64, 2)] {
            let key = |i: u64| random::key(i + 7 * sequences as u64).unwrap();
            let normal = |i: u64, shape: &[i32], scale: f32| {
                random::normal(shape, Dtype::Float32, 0.0, scale, Some(&key(i))).unwrap().astype(dtype).unwrap()
            };
            // kept inputs that are values of the input's type, stored in the state's
            let state = normal(0, &[sequences, taps - 1, channels], 3.0).astype(state_type).unwrap();
            let x = normal(1, &[sequences, 1, channels], 3.0);
            let weight = normal(2, &[channels, taps, 1], 0.5);
            let (y, kept) = conv_step(&state, &x, &weight).unwrap();
            let (y_ref, kept_ref) = reference(&state, &x, &weight);
            assert_eq!(y.shape(), y_ref.shape());
            assert_eq!(y.dtype(), Some(dtype));
            assert_eq!(kept.dtype(), Some(state_type));
            let label = format!("{dtype:?}, kept in {state_type:?}, {sequences} x {channels}, {taps} taps");
            assert_eq!(bits(&y), bits(&y_ref), "{label}: output");
            assert_eq!(bits(&kept), bits(&kept_ref), "{label}: kept inputs");
        }
    }
}
