//! The kernels for the picked experts of a piece of a prompt (`qwen4::experts_tiles`) against
//! MLX's gathered packed product of pairs sorted by their experts: the same values bit for bit,
//! for every packing the kernels take and whatever number of pairs an expert has, where MLX
//! computes the pairs in tiles; the same up to rounding where it computes them one by one.
use mlx_rt::moe::{sort_by_expert, SwitchLinear};
use mlx_rt::{quantize, random, Array, Dtype, Quantization};
use mlx_rt_models::qwen4::experts_tiles::{down, fit, follows, gate_up, offsets, Stack};

fn normal(shape: &[i32], seed: u64) -> Array {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed).unwrap())).unwrap()
}

fn bits(array: &Array) -> Vec<u32> {
    let floats: Vec<f32> = array.astype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap().to_vec().unwrap();
    floats.iter().map(|value| value.to_bits()).collect()
}

/// A stack of `experts` packed matrices of `outputs` by `inputs`, as MLX's operation and as the
/// kernels take it.
fn stack(
    experts: i32,
    outputs: i32,
    inputs: i32,
    scheme: Quantization,
    dtype: Dtype,
    seed: u64,
) -> (SwitchLinear, Stack) {
    let plain = normal(&[experts * outputs, inputs], seed);
    let (weight, scales, biases) = quantize(&plain, scheme).unwrap();
    let stacked = |array: &Array, dtype: Option<Dtype>| {
        let width = array.shape()[1];
        let array = array.reshape(&[experts, outputs, width]).unwrap();
        dtype.map_or(array.clone(), |dtype| array.astype(dtype).unwrap())
    };
    let weight = stacked(&weight, None);
    let scales = stacked(&scales, Some(dtype));
    let biases = stacked(&biases.unwrap(), Some(dtype));
    let view = Stack::of(&weight, &scales, &biases, scheme).unwrap().expect("a stack the kernels take");
    (SwitchLinear::quantized(weight, scales, Some(biases), None, scheme).unwrap(), view)
}

/// The experts of `tokens` tokens, `per` each: every token's are different, and over the tokens
/// the experts have very different numbers of pairs, some none, so that the tiles are of every
/// size.
fn picks(tokens: i32, per: i32, experts: i32, seed: u64) -> Array {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut all = Vec::new();
    for _ in 0..tokens {
        let mut mine: Vec<u32> = Vec::new();
        while mine.len() < per as usize {
            // the square crowds the picks on the first experts
            let draw = (next() % 1000) as f64 / 1000.0;
            let mut expert = (draw * draw * experts as f64) as u32;
            // the last expert of three is never picked
            if expert % 3 == 2 {
                expert -= 1;
            }
            if !mine.contains(&expert) {
                mine.push(expert);
            }
        }
        all.extend(mine);
    }
    Array::from_slice(&all, &[tokens, per]).unwrap()
}

#[test]
fn the_products_are_those_of_mlx_bit_for_bit() {
    let cases = [
        (3, 64, Dtype::Bfloat16),
        (3, 32, Dtype::Float32),
        (3, 64, Dtype::Float16),
        (4, 64, Dtype::Bfloat16),
        (4, 32, Dtype::Float16),
        (5, 64, Dtype::Bfloat16),
        (6, 64, Dtype::Bfloat16),
        (6, 128, Dtype::Float32),
        (8, 64, Dtype::Bfloat16),
        (8, 32, Dtype::Float16),
    ];
    let (experts, per, hidden, inner) = (24, 4, 256, 96);
    let mut compared = 0;
    for (case, (bit_count, group_size, dtype)) in cases.into_iter().enumerate() {
        let scheme = Quantization::Affine { group_size, bits: bit_count };
        let seed = 10 * case as u64;
        let (gate, gate_view) = stack(experts, inner, hidden, scheme, dtype, seed);
        let (up, up_view) = stack(experts, inner, hidden, scheme, dtype, seed + 1);
        // the down matrices packed in groups that divide their inputs
        let down_scheme = Quantization::Affine { group_size: 32, bits: bit_count };
        let (down_stack, down_view) = stack(experts, hidden, inner, down_scheme, dtype, seed + 2);
        assert!(fit(&gate_view, &up_view, &down_view, dtype));
        for tokens in [24, 37, 150] {
            let at = format!("{bit_count} bits in groups of {group_size}, {dtype:?}, {tokens} tokens");
            if !follows((tokens * per) as usize, experts) {
                // MLX computes these pairs by another kernel on this machine
                continue;
            }
            let x = normal(&[tokens, hidden], 100 + seed).astype(dtype).unwrap();
            let sorted = sort_by_expert(&picks(tokens, per, experts, seed + tokens as u64)).unwrap();

            let rows = sorted.rows(&x.expand_dims(-2).unwrap().expand_dims(-3).unwrap()).unwrap();
            let gated = gate.forward(&rows, &sorted.experts, true).unwrap();
            let raised = up.forward(&rows, &sorted.experts, true).unwrap();
            let theirs_inner = gated.mul(&gated.sigmoid().unwrap()).unwrap().mul(&raised).unwrap();
            let theirs = down_stack.forward(&theirs_inner, &sorted.experts, true).unwrap();

            let starts = offsets(&sorted.experts, experts).unwrap();
            let ours_inner = gate_up(&x, &sorted.order, &starts, per, &gate_view, &up_view).unwrap();
            assert_eq!((ours_inner.shape(), ours_inner.dtype()), (vec![tokens * per, inner], Some(dtype)), "{at}");
            assert_eq!(bits(&ours_inner), bits(&theirs_inner), "{at}: gate and up");
            let ours = down(&ours_inner, &sorted.experts, &starts, &down_view).unwrap();
            assert_eq!(ours.shape(), [tokens * per, hidden], "{at}");
            assert_eq!(bits(&ours), bits(&theirs), "{at}: down");
            compared += 1;
        }
    }
    // on a GPU for which MLX has other kernels nothing was compared
    let architecture = mlx_rt::metal::device_info().map(|info| info.architecture).unwrap_or_default();
    eprintln!("{compared} cases compared on {architecture}");
    assert!(compared == 30 || compared == 0, "{compared} cases compared on {architecture}");
}

/// Where MLX computes the pairs one by one (fewer than 4 pairs an expert), the kernels give its
/// values up to the rounding of another order of the sums: in float32 within a few last bits of
/// the largest value.
#[test]
fn few_pairs_an_expert_are_the_same_products() {
    let (experts, per, hidden, inner) = (24, 4, 256, 96);
    let dtype = Dtype::Float32;
    for (case, bit_count) in [3, 4, 5, 6, 8].into_iter().enumerate() {
        let scheme = Quantization::Affine { group_size: 32, bits: bit_count };
        let seed = 1000 + 10 * case as u64;
        let (gate, gate_view) = stack(experts, inner, hidden, scheme, dtype, seed);
        let (up, up_view) = stack(experts, inner, hidden, scheme, dtype, seed + 1);
        let (down_stack, down_view) = stack(experts, hidden, inner, scheme, dtype, seed + 2);
        for tokens in [2, 5, 17, 23] {
            assert!(!follows((tokens * per) as usize, experts));
            let x = normal(&[tokens, hidden], 100 + seed);
            let sorted = sort_by_expert(&picks(tokens, per, experts, seed + tokens as u64)).unwrap();
            let rows = sorted.rows(&x.expand_dims(-2).unwrap().expand_dims(-3).unwrap()).unwrap();
            let gated = gate.forward(&rows, &sorted.experts, true).unwrap();
            let raised = up.forward(&rows, &sorted.experts, true).unwrap();
            let theirs_inner = gated.mul(&gated.sigmoid().unwrap()).unwrap().mul(&raised).unwrap();
            let theirs = down_stack.forward(&theirs_inner, &sorted.experts, true).unwrap();

            let starts = offsets(&sorted.experts, experts).unwrap();
            let ours_inner = gate_up(&x, &sorted.order, &starts, per, &gate_view, &up_view).unwrap();
            let ours = down(&ours_inner, &sorted.experts, &starts, &down_view).unwrap();
            for (what, ours, theirs) in [("gate and up", &ours_inner, &theirs_inner), ("down", &ours, &theirs)] {
                let (ours, theirs): (Vec<f32>, Vec<f32>) =
                    (ours.reshape(&[-1]).unwrap().to_vec().unwrap(), theirs.reshape(&[-1]).unwrap().to_vec().unwrap());
                assert_eq!(ours.len(), theirs.len());
                let largest = theirs.iter().fold(0.0f32, |most, value| most.max(value.abs()));
                let apart = ours.iter().zip(&theirs).fold(0.0f32, |most, (a, b)| most.max((a - b).abs()));
                assert!(
                    apart <= 1e-4 * largest,
                    "{bit_count} bits, {tokens} tokens, {what}: {apart} apart of {largest}"
                );
            }
        }
    }
}

#[test]
fn what_the_kernels_do_not_compute_is_refused() {
    let dtype = Dtype::Bfloat16;
    let packed = |outputs: i32, inputs: i32, scheme: Quantization, experts: i32| {
        let plain = normal(&[experts * outputs, inputs], 1);
        let (weight, scales, biases) = quantize(&plain, scheme).unwrap();
        let stacked = |array: &Array| array.reshape(&[experts, outputs, array.shape()[1]]).unwrap();
        let scales = stacked(&scales).astype(dtype).unwrap();
        let biases = stacked(&biases.unwrap()).astype(dtype).unwrap();
        Stack::of(&stacked(&weight), &scales, &biases, scheme).unwrap()
    };
    let scheme = Quantization::Affine { group_size: 64, bits: 3 };
    assert!(packed(64, 128, scheme, 8).is_some());
    // outputs that are no multiple of 32, fewer than 8 experts, 2 bits
    assert!(packed(40, 128, scheme, 8).is_none());
    assert!(packed(64, 128, scheme, 4).is_none());
    assert!(packed(64, 128, Quantization::Affine { group_size: 64, bits: 2 }, 8).is_none());
    // MLX takes its kernel for sorted pairs from 16 pairs and 4 an expert on
    assert!(!follows(8, 1));
    assert!(!follows(1023, 256));
}
