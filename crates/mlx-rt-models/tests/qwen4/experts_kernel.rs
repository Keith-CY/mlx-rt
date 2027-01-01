//! The kernel that computes the products of eight experts read from their files in one call
//! (`qwen4::experts_kernel`) against MLX's product of one row with each packed matrix: the same
//! values bit for bit, for every packing the kernel takes.
use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rt::{
    quantize, quantized_matmul, random, save_safetensors, Array, Dtype, MappedPool, Quantization, StoredArrays,
};
use mlx_rt_models::qwen4::experts_kernel::{fits, products, EXPERTS};

/// A directory of this test's own under the system's temporary one, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mlx-rt-experts-kernel-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn normal(shape: &[i32], seed: u64) -> Array {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed).unwrap())).unwrap()
}

fn bits(array: &Array) -> Vec<u32> {
    let floats: Vec<f32> = array.astype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap().to_vec().unwrap();
    floats.iter().map(|value| value.to_bits()).collect()
}

/// How many experts the file of a case has.
const ROWS: i32 = 12;

/// The matrices of an expert: outputs by inputs.
const MATRICES: [(&str, i32, i32); 3] = [("gate", 24, 1024), ("up", 24, 1024), ("down", 40, 512)];

#[test]
fn the_products_are_those_of_mlx_bit_for_bit() {
    let cases = [
        (3, 64, Dtype::Bfloat16),
        (3, 32, Dtype::Float32),
        (4, 64, Dtype::Bfloat16),
        (4, 32, Dtype::Float16),
        (5, 64, Dtype::Bfloat16),
        (6, 64, Dtype::Bfloat16),
        (6, 128, Dtype::Float32),
        (8, 64, Dtype::Bfloat16),
        (8, 32, Dtype::Float16),
    ];
    for (case, (bit_count, group_size, dtype)) in cases.into_iter().enumerate() {
        let scheme = Quantization::Affine { group_size, bits: bit_count };
        let at = format!("{bit_count} bits in groups of {group_size}, {dtype:?}");
        let scratch = Scratch::new(&format!("case-{case}"));
        // every expert's matrices packed, and stacked by expert
        let mut arrays = HashMap::new();
        let mut names = Vec::new();
        for (index, (name, outputs, inputs)) in MATRICES.into_iter().enumerate() {
            assert!(fits(inputs, outputs, scheme), "{at}: {name}");
            let plain = normal(&[ROWS * outputs, inputs], 10 * case as u64 + index as u64);
            let (weight, scales, biases) = quantize(&plain, scheme).unwrap();
            let stacked = |array: &Array, dtype: Option<Dtype>| {
                let width = array.shape()[1];
                let array = array.reshape(&[ROWS, outputs, width]).unwrap();
                dtype.map_or(array.clone(), |dtype| array.astype(dtype).unwrap())
            };
            arrays.insert(format!("{name}.weight"), stacked(&weight, None));
            arrays.insert(format!("{name}.scales"), stacked(&scales, Some(dtype)));
            arrays.insert(format!("{name}.biases"), stacked(&biases.unwrap(), Some(dtype)));
            for piece in ["weight", "scales", "biases"] {
                names.push(format!("{name}.{piece}"));
            }
        }
        let checkpoint = scratch.0.join("model.safetensors");
        save_safetensors(&checkpoint, &arrays, &HashMap::new()).unwrap();
        let file = scratch.0.join("experts.rows");
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        StoredArrays::open(&[&checkpoint]).unwrap().pack_rows(&names, &file).unwrap();
        let rows = MappedPool::new(u64::MAX).open(&file).unwrap();
        let places = rows.places();
        let place = |matrix: usize| [places[3 * matrix], places[3 * matrix + 1], places[3 * matrix + 2]];

        // eight experts in no order
        let picks = [7usize, 2, 11, 0, 5, 9, 3, 4];
        assert_eq!(picks.len(), EXPERTS);
        let pieces: Vec<_> = picks.iter().map(|&expert| rows.row(expert).unwrap()).collect();
        let Some(bytes) = picks.iter().map(|&expert| rows.bytes(expert)).collect::<Option<Vec<Array>>>() else {
            // MLX copied the rows: there is no kernel for the device to run either
            assert!(rows.bytes(picks[0]).is_none());
            continue;
        };
        let theirs = |x: &Array, expert: usize, matrix: usize| {
            let piece = |i: usize| &pieces[expert][3 * matrix + i];
            quantized_matmul(x, piece(0), piece(1), Some(piece(2)), true, scheme).unwrap()
        };

        // one row of inputs for two matrices of every expert
        let x = normal(&[1, 1024], 100 + case as u64).astype(dtype).unwrap();
        let both = products(&x, &bytes, &[place(0), place(1)], 1024, 24, scheme, false).unwrap();
        assert_eq!((both.shape(), both.dtype()), (vec![16, 24], Some(dtype)), "{at}");
        for matrix in 0..2 {
            for expert in 0..EXPERTS {
                let ours = both.at(0, (matrix * EXPERTS + expert) as i32).unwrap();
                assert_eq!(bits(&ours), bits(&theirs(&x, expert, matrix)), "{at}: matrix {matrix} of pick {expert}");
            }
        }
        // a row of inputs of its own for one matrix of every expert
        let xs = normal(&[8, 512], 200 + case as u64).astype(dtype).unwrap();
        let down = products(&xs, &bytes, &[place(2)], 512, 40, scheme, true).unwrap();
        assert_eq!(down.shape(), [8, 40], "{at}");
        for expert in 0..EXPERTS {
            let x = xs.slice_axis(0, expert as i32, expert as i32 + 1, 1).unwrap();
            assert_eq!(
                bits(&down.at(0, expert as i32).unwrap()),
                bits(&theirs(&x, expert, 2)),
                "{at}: down of pick {expert}"
            );
        }
        // inputs that are computed by the device before, as a step's are
        let scaled = xs.mul_scalar(0.5).unwrap().add(&xs).unwrap();
        let again = products(&scaled, &bytes, &[place(2)], 512, 40, scheme, true).unwrap();
        let x = scaled.slice_axis(0, 3, 4, 1).unwrap();
        assert_eq!(bits(&again.at(0, 3).unwrap()), bits(&theirs(&x, 3, 2)), "{at}: after other work");
    }
}

#[test]
fn what_the_kernel_does_not_compute_is_refused() {
    let scheme = Quantization::Affine { group_size: 64, bits: 3 };
    // rows of inputs that leave a rest, outputs that are no multiple of 8, a packing without a
    // kernel to follow, rows MLX takes another kernel for
    assert!(fits(2048, 512, scheme));
    assert!(!fits(2048 + 64, 512, scheme));
    assert!(!fits(2048, 510, scheme));
    assert!(!fits(2048, 512, Quantization::Affine { group_size: 64, bits: 2 }));
    assert!(!fits(128, 512, Quantization::Affine { group_size: 64, bits: 4 }));
    assert!(fits(256, 8, Quantization::Affine { group_size: 32, bits: 8 }));
    assert!(!fits(256, 8, scheme));
    let x = Array::zeros(&[1, 512], Dtype::Float32).unwrap();
    let row = Array::zeros(&[1 << 16], Dtype::Uint8).unwrap();
    let rows = vec![row; EXPERTS];
    // too few rows, a matrix that does not lie within its row, inputs of another size
    assert!(products(&x, &rows[..7], &[[0, 0, 0]], 512, 8, scheme, false).is_err());
    assert!(products(&x, &rows, &[[1 << 16, 0, 0]], 512, 8, scheme, false).is_err());
    assert!(products(&x, &rows, &[[0, 0, 0]], 512, 8, scheme, true).is_err());
    assert!(products(&x, &rows, &[[0, 4096, 8192]], 512, 8, scheme, false).is_ok());
}

/// The kernels for stacks in memory (`experts_kernel::stacked`) against the plain operations of
/// a layer's picked experts: gathered products, the activation as one compiled function, and a
/// product and a sum over the experts. The same values bit for bit, for one token and several,
/// with picks that repeat between tokens.
#[test]
fn the_stacked_kernels_are_the_plain_operations_bit_for_bit() {
    use mlx_rt::moe::SwitchLinear;
    use mlx_rt::Compiled;
    use mlx_rt_models::qwen4::experts_kernel::stacked::{down_sum, fit, gate_up, Stack};

    let swiglu =
        Compiled::shapeless(|inputs| Ok(vec![inputs[0].mul(&inputs[0].sigmoid()?)?.mul(&inputs[1])?])).unwrap();
    let cases = [
        (3, 64, Dtype::Bfloat16, 8),
        (3, 64, Dtype::Float32, 8),
        (4, 64, Dtype::Bfloat16, 8),
        (4, 32, Dtype::Float16, 4),
        (5, 64, Dtype::Bfloat16, 8),
        (6, 64, Dtype::Bfloat16, 2),
        (8, 64, Dtype::Bfloat16, 8),
        (8, 32, Dtype::Float16, 8),
    ];
    let (hidden, inner) = (1024, 512);
    for (case, (bit_count, group_size, dtype, per)) in cases.into_iter().enumerate() {
        let scheme = Quantization::Affine { group_size, bits: bit_count };
        let at = format!("{bit_count} bits in groups of {group_size}, {dtype:?}, {per} experts a token");
        let packed = |outputs: i32, inputs: i32, seed: u64| {
            let plain = normal(&[ROWS * outputs, inputs], seed).mul_scalar(0.05).unwrap();
            let (weight, scales, biases) = quantize(&plain, scheme).unwrap();
            let stacked = |array: &Array, dtype: Option<Dtype>| {
                let array = array.reshape(&[ROWS, outputs, array.shape()[1]]).unwrap();
                let array = dtype.map_or(array.clone(), |dtype| array.astype(dtype).unwrap());
                array.eval().unwrap();
                array
            };
            (stacked(&weight, None), stacked(&scales, Some(dtype)), stacked(&biases.unwrap(), Some(dtype)))
        };
        let arrays = [
            packed(inner, hidden, 1000 + 10 * case as u64),
            packed(inner, hidden, 1001 + 10 * case as u64),
            packed(hidden, inner, 1002 + 10 * case as u64),
        ];
        let layers: Vec<SwitchLinear> = arrays
            .iter()
            .map(|(w, s, b)| SwitchLinear::quantized(w.clone(), s.clone(), Some(b.clone()), None, scheme).unwrap())
            .collect();
        let views: Vec<Stack> = arrays
            .iter()
            .map(|(w, s, b)| Stack::of(w, s, b, scheme).unwrap().expect("a stack the kernels take"))
            .collect();
        assert!(fit(&views[0], &views[1], &views[2], per, dtype), "{at}");
        assert!(!fit(&views[0], &views[2], &views[2], per, dtype), "{at}: a down matrix in place of the up one");

        for tokens in [1, 2, 5] {
            let x = normal(&[tokens, hidden], 2000 + case as u64 + tokens as u64).astype(dtype).unwrap();
            // picks in no order, some shared between the tokens, the last expert among them
            let picks: Vec<i32> = (0..tokens * per).map(|pair| (pair * 7 + pair / per * 3 + 11) % ROWS).collect();
            let picks = Array::from_i32(&picks, &[tokens, per]).unwrap().astype(Dtype::Uint32).unwrap();
            let weights = normal(&[tokens, per], 3000 + case as u64).abs().unwrap().astype(dtype).unwrap();

            let wide = x.expand_dims(-2).unwrap().expand_dims(-3).unwrap();
            let gated = layers[0].forward(&wide, &picks, false).unwrap();
            let raised = layers[1].forward(&wide, &picks, false).unwrap();
            let plain_inner = swiglu.call(&[&gated, &raised]).unwrap().pop().unwrap();
            let outputs = layers[2].forward(&plain_inner, &picks, false).unwrap();
            let plain = outputs
                .squeeze_axes(&[-2])
                .unwrap()
                .mul(&weights.expand_dims(-1).unwrap())
                .unwrap()
                .sum(Some(-2), false)
                .unwrap();

            let ours_inner = gate_up(&x, &picks, &views[0], &views[1]).unwrap();
            assert_eq!((ours_inner.shape(), ours_inner.dtype()), (vec![tokens * per, inner], Some(dtype)), "{at}");
            assert_eq!(bits(&ours_inner), bits(&plain_inner), "{at}: gate and up of {tokens} tokens");
            let ours = down_sum(&ours_inner, &picks, &weights, &views[2]).unwrap();
            assert_eq!((ours.shape(), ours.dtype()), (vec![tokens, hidden], Some(dtype)), "{at}");
            assert_eq!(bits(&ours), bits(&plain), "{at}: down and sum of {tokens} tokens");
        }
    }
    // what the kernels do not compute: plain shapes, another packing, another element type
    let scheme = Quantization::Affine { group_size: 64, bits: 3 };
    let weight = Array::zeros(&[4, 8, 1024 * 3 / 32], Dtype::Uint32).unwrap();
    let groups = Array::zeros(&[4, 8, 16], Dtype::Bfloat16).unwrap();
    assert!(Stack::of(&weight, &groups, &groups, scheme).unwrap().is_some());
    assert!(Stack::of(&weight, &groups, &groups, Quantization::Affine { group_size: 64, bits: 2 }).unwrap().is_none());
    assert!(Stack::of(&weight, &groups.astype(Dtype::Int32).unwrap(), &groups, scheme).unwrap().is_none());
    assert!(Stack::of(&weight.reshape(&[32, 96]).unwrap(), &groups, &groups, scheme).unwrap().is_none());
}

/// The kernel that picks the experts (`moe_kernel::route`) against the plain operations
/// (`moe::route`, then the weights cast): the same experts in the same order and the same
/// weights bit for bit, for scores with many equal values and for scores without.
#[test]
fn the_route_kernel_is_the_plain_route_bit_for_bit() {
    use mlx_rt_models::qwen4::moe::route;
    use mlx_rt_models::qwen4::moe_kernel;

    for (case, tokens) in [1i32, 3, 64, 500].into_iter().enumerate() {
        let tied: Vec<f32> =
            (0..tokens * 256).map(|i| ((i as u64 * 2654435761 + 12345) >> 7 & 15) as f32 * 0.25 - 2.0).collect();
        let tied = Array::from_f32(&tied, &[tokens, 256]).unwrap();
        let spread = normal(&[tokens, 256], 4000 + case as u64).mul_scalar(3.0).unwrap();
        for (scores, name) in [(&tied, "tied"), (&spread, "spread")] {
            for dtype in [Dtype::Bfloat16, Dtype::Float16, Dtype::Float32] {
                for (k, normalize) in [(8, true), (8, false), (2, true), (1, true)] {
                    let at =
                        format!("{name} scores of {tokens} tokens, {k} experts, {dtype:?}, normalized {normalize}");
                    let logits = scores.astype(Dtype::Bfloat16).unwrap();
                    let plain = route(&logits, k, normalize).unwrap();
                    let probabilities = logits.astype(Dtype::Float32).unwrap().softmax_precise(-1).unwrap();
                    assert!(moe_kernel::routes(256, k));
                    let (experts, weights) = moe_kernel::route(&probabilities, k, normalize, dtype).unwrap();
                    assert_eq!((experts.shape(), experts.dtype()), (vec![tokens, k], Some(Dtype::Uint32)), "{at}");
                    assert_eq!(weights.dtype(), Some(dtype), "{at}");
                    let ours: Vec<u32> = experts.reshape(&[-1]).unwrap().to_vec().unwrap();
                    let theirs: Vec<u32> =
                        plain.experts.astype(Dtype::Uint32).unwrap().reshape(&[-1]).unwrap().to_vec().unwrap();
                    assert_eq!(ours, theirs, "{at}: the experts");
                    assert_eq!(bits(&weights), bits(&plain.weights.astype(dtype).unwrap()), "{at}: the weights");
                }
            }
        }
    }
    assert!(!moe_kernel::routes(2048, 8));
    assert!(!moe_kernel::routes(4, 8));
}

/// The shared expert in two kernels (`stacked::gate_up_single`, `stacked::down_gated`) against
/// three packed products, the compiled activation and gate, and the addition to the picked
/// experts' sum: for one token the same values bit for bit, and every token of several as it is
/// alone.
#[test]
fn the_single_kernels_are_the_plain_operations_for_one_token() {
    use mlx_rt::{Compiled, Linear};
    use mlx_rt_models::qwen4::experts_kernel::stacked::{down_gated, fit_single, gate_up_single, Stack};

    let swiglu =
        Compiled::shapeless(|inputs| Ok(vec![inputs[0].mul(&inputs[0].sigmoid()?)?.mul(&inputs[1])?])).unwrap();
    let gated = Compiled::shapeless(|inputs| Ok(vec![inputs[0].sigmoid()?.mul(&inputs[1])?])).unwrap();
    let (hidden, inner) = (1024, 512);
    for (case, (bit_count, group_size, dtype)) in
        [(8, 128, Dtype::Bfloat16), (8, 64, Dtype::Float16), (5, 64, Dtype::Bfloat16), (6, 64, Dtype::Float32)]
            .into_iter()
            .enumerate()
    {
        let scheme = Quantization::Affine { group_size, bits: bit_count };
        let at = format!("{bit_count} bits in groups of {group_size}, {dtype:?}");
        let packed = |outputs: i32, inputs: i32, seed: u64| {
            let plain = normal(&[outputs, inputs], seed).mul_scalar(0.05).unwrap();
            let (weight, scales, biases) = quantize(&plain, scheme).unwrap();
            (weight, scales.astype(dtype).unwrap(), biases.unwrap().astype(dtype).unwrap())
        };
        let seed = 5000 + 10 * case as u64;
        let arrays = [packed(inner, hidden, seed), packed(inner, hidden, seed + 1), packed(hidden, inner, seed + 2)];
        let linear = |(w, s, b): &(Array, Array, Array)| {
            Linear::quantized(w.clone(), s.clone(), Some(b.clone()), None, scheme).unwrap()
        };
        let view = |(w, s, b): &(Array, Array, Array)| {
            Stack::single(w, s, b, scheme).unwrap().expect("a matrix the kernels take")
        };
        let [gate_linear, up_linear, down_linear] = [linear(&arrays[0]), linear(&arrays[1]), linear(&arrays[2])];
        let [gate, up, down] = [view(&arrays[0]), view(&arrays[1]), view(&arrays[2])];
        assert!(fit_single(&gate, &up, &down, dtype), "{at}");
        assert!(!fit_single(&gate, &up, &up, dtype), "{at}: an up matrix in place of the down one");
        for tokens in [1, 4] {
            let x = normal(&[tokens, hidden], seed + 3 + tokens as u64).astype(dtype).unwrap();
            let gates = normal(&[tokens, 1], seed + 4).astype(dtype).unwrap();
            let picked = normal(&[tokens, hidden], seed + 5).astype(dtype).unwrap();
            let ours = gate_up_single(&x, &gate, &up).unwrap();
            assert_eq!((ours.shape(), ours.dtype()), (vec![tokens, inner], Some(dtype)), "{at}");
            let alone = down_gated(&ours, &gates, None, &down).unwrap();
            let added = down_gated(&ours, &gates, Some(&picked), &down).unwrap();
            assert_eq!((added.shape(), added.dtype()), (vec![tokens, hidden], Some(dtype)), "{at}");
            for token in 0..tokens {
                let row = |a: &Array| a.slice_axis(0, token, token + 1, 1).unwrap();
                let plain_inner = swiglu
                    .call(&[&gate_linear.forward(&row(&x)).unwrap(), &up_linear.forward(&row(&x)).unwrap()])
                    .unwrap()
                    .pop()
                    .unwrap();
                assert_eq!(bits(&row(&ours)), bits(&plain_inner), "{at}: gate and up, token {token} of {tokens}");
                let plain_shared =
                    gated.call(&[&row(&gates), &down_linear.forward(&plain_inner).unwrap()]).unwrap().pop().unwrap();
                assert_eq!(bits(&row(&alone)), bits(&plain_shared), "{at}: down, token {token} of {tokens}");
                let plain_added = row(&picked).add(&plain_shared).unwrap();
                assert_eq!(bits(&row(&added)), bits(&plain_added), "{at}: added, token {token} of {tokens}");
            }
        }
    }
}

/// A layer's experts in four kernels (`stacked::first`, `moe_kernel::route_scores`,
/// `stacked::gate_up`, `stacked::down_all`) against the operations they replace: the router's
/// product, the cast and MLX's softmax before `moe_kernel::route`; the shared expert's gate; the
/// shared expert and the picked experts' sum by the kernels of each. The same picks and the same
/// values bit for bit for one token, and every token of several as it is alone; the matrices
/// packed each its own way.
#[test]
fn the_fused_experts_are_the_kernels_they_replace_bit_for_bit() {
    use mlx_rt::Linear;
    use mlx_rt_models::qwen4::experts_kernel::stacked::first_turned;
    use mlx_rt_models::qwen4::experts_kernel::stacked::{
        down_all, down_gated, down_sum, first, fit_first, gate_up, gate_up_single, Stack,
    };
    use mlx_rt_models::qwen4::moe_kernel;

    let (hidden, inner, experts, per) = (1024, 512, 256, 8);
    // the packing of the shared expert, the router, the shared expert's gate, the experts
    let cases = [
        ((8, 64), (8, 64), (8, 64), (3, 64), Dtype::Bfloat16),
        ((5, 64), (8, 32), (6, 64), (3, 64), Dtype::Bfloat16),
        ((6, 64), (5, 64), (8, 128), (4, 64), Dtype::Float16),
        ((8, 128), (4, 32), (5, 64), (3, 32), Dtype::Float32),
        ((4, 64), (6, 64), (4, 64), (8, 64), Dtype::Bfloat16),
        // a router that is not packed
        ((8, 128), (0, 0), (8, 64), (3, 64), Dtype::Bfloat16),
        ((8, 128), (0, 0), (8, 64), (3, 64), Dtype::Float16),
        ((5, 64), (0, 0), (6, 64), (4, 64), Dtype::Float32),
    ];
    for (case, (shared, routing, opening, picked, dtype)) in cases.into_iter().enumerate() {
        let at = format!("case {case}, {dtype:?}");
        let scheme = |(bits, group_size): (i32, i32)| Quantization::Affine { group_size, bits };
        let seed = 7000 + 20 * case as u64;
        let packed = |outputs: i32, inputs: i32, of: (i32, i32), scale: f32, seed: u64| {
            let plain = normal(&[outputs, inputs], seed).mul_scalar(scale).unwrap();
            let (weight, scales, biases) = quantize(&plain, scheme(of)).unwrap();
            let (scales, biases) = (scales.astype(dtype).unwrap(), biases.unwrap().astype(dtype).unwrap());
            mlx_rt::eval_all(&[&weight, &scales, &biases]).unwrap();
            (weight, scales, biases)
        };
        let linear = |(w, s, b): &(Array, Array, Array), of: (i32, i32)| {
            Linear::quantized(w.clone(), s.clone(), Some(b.clone()), None, scheme(of)).unwrap()
        };
        let shared_arrays = [
            packed(inner, hidden, shared, 0.05, seed),
            packed(inner, hidden, shared, 0.05, seed + 1),
            packed(hidden, inner, shared, 0.05, seed + 2),
        ];
        let opened_arrays = packed(1, hidden, opening, 0.05, seed + 4);
        let single = |(w, s, b): &(Array, Array, Array)| Stack::single(w, s, b, scheme(shared)).unwrap().unwrap();
        let [gate, up, down] = [single(&shared_arrays[0]), single(&shared_arrays[1]), single(&shared_arrays[2])];
        let rows =
            |(w, s, b): &(Array, Array, Array), of: (i32, i32)| Stack::rows(w, s, b, scheme(of)).unwrap().unwrap();
        let (router, router_linear) = match routing.0 {
            0 => {
                let weight = normal(&[experts, hidden], seed + 3).mul_scalar(0.2).unwrap().astype(dtype).unwrap();
                weight.eval().unwrap();
                (Stack::plain(&weight).expect("a router the kernel takes"), Linear::new(weight, None))
            }
            _ => {
                let arrays = packed(experts, hidden, routing, 0.2, seed + 3);
                (rows(&arrays, routing), linear(&arrays, routing))
            }
        };
        let opened = rows(&opened_arrays, opening);
        assert!(fit_first(&router, &opened, &gate, &up, dtype), "{at}");
        assert!(!fit_first(&opened, &opened, &gate, &up, dtype), "{at}: a router of one output");
        assert!(!fit_first(&router, &router, &gate, &up, dtype), "{at}: a gate of many outputs");
        let opened_linear = linear(&opened_arrays, opening);
        // the picked experts' stacks
        let stack = |outputs: i32, inputs: i32, seed: u64| {
            let (w, s, b) = packed(ROWS * outputs, inputs, picked, 0.05, seed);
            let stacked = |array: &Array| {
                let array = array.reshape(&[ROWS, outputs, array.shape()[1]]).unwrap();
                array.eval().unwrap();
                array
            };
            Stack::of(&stacked(&w), &stacked(&s), &stacked(&b), scheme(picked)).unwrap().unwrap()
        };
        let (expert_gate, expert_up, expert_down) =
            (stack(inner, hidden, seed + 5), stack(inner, hidden, seed + 6), stack(hidden, inner, seed + 7));

        for tokens in [1, 2, 4, 8] {
            let x = normal(&[tokens, hidden], seed + 8 + tokens as u64).astype(dtype).unwrap();
            let (ours_inner, scores, ours_opened) = first(&x, &router, &opened, &gate, &up).unwrap();
            assert_eq!((scores.shape(), scores.dtype()), (vec![tokens, experts], Some(Dtype::Float32)), "{at}");
            assert_eq!((ours_opened.shape(), ours_opened.dtype()), (vec![tokens, 1], Some(dtype)), "{at}");
            assert_eq!((ours_inner.shape(), ours_inner.dtype()), (vec![tokens, inner], Some(dtype)), "{at}");
            // with the rotation of experts in codes in the same kernel: what `first` gives, and
            // the input in the rotation's basis
            let signs: Vec<f32> =
                (0..hidden as u64).map(|i| if (i * 2654435761 + seed) >> 9 & 1 == 1 { -1.0 } else { 1.0 }).collect();
            let with = Array::from_f32(&signs, &[hidden]).unwrap();
            let (same_inner, same_scores, same_opened, turned) =
                first_turned(&x, &router, &opened, &gate, &up, &with).unwrap();
            assert_eq!(bits(&same_inner), bits(&ours_inner), "{at}: the shared expert beside the rotation");
            assert_eq!(bits(&same_scores), bits(&scores), "{at}: the scores beside the rotation");
            assert_eq!(bits(&same_opened), bits(&ours_opened), "{at}: the gate beside the rotation");
            assert_eq!((turned.shape(), turned.dtype()), (vec![tokens, hidden], Some(dtype)), "{at}");
            let floats =
                |a: &Array| -> Vec<f32> { a.astype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap().to_vec().unwrap() };
            let (values, got) = (floats(&x), floats(&turned));
            // float32 sums in another order, then the element type's own rounding
            let most = if dtype == Dtype::Float32 { 1e-5 } else { 6e-3 };
            for token in 0..(tokens * hidden) as usize / hidden as usize {
                let want: Vec<f64> = (0..hidden as usize)
                    .map(|column| {
                        let (block, within) = (column / 256 * 256, column % 256);
                        let sum: f64 = (0..256)
                            .map(|i| {
                                let value = (values[token * hidden as usize + block + i] * signs[block + i]) as f64;
                                if (i & within).count_ones() & 1 == 1 {
                                    -value
                                } else {
                                    value
                                }
                            })
                            .sum();
                        sum / 16.0
                    })
                    .collect();
                let size = want.iter().fold(0f64, |size, v| size.max(v.abs()));
                for (column, want) in want.iter().enumerate() {
                    let apart = (got[token * hidden as usize + column] as f64 - want).abs();
                    assert!(
                        apart <= most * size,
                        "{at}: token {token}, input {column} rotated is {apart} apart of {size}"
                    );
                }
            }
            assert!(first_turned(&x, &router, &opened, &gate, &up, &with.slice_axis(0, 0, 256, 1).unwrap()).is_err());
            let (picks, weights) = moe_kernel::route_scores(&scores, per, true, dtype).unwrap();
            assert_eq!((picks.shape(), picks.dtype()), (vec![tokens, per], Some(Dtype::Uint32)), "{at}");
            // the picks are of 256 experts; the stacks here have fewer
            let few = picks.remainder(&Array::scalar(ROWS as u32).unwrap()).unwrap().astype(Dtype::Uint32).unwrap();
            let expert_inner = gate_up(&x, &few, &expert_gate, &expert_up).unwrap();
            let ours = down_all(&expert_inner, &few, &weights, &expert_down, &ours_inner, &ours_opened, &down).unwrap();
            assert_eq!((ours.shape(), ours.dtype()), (vec![tokens, hidden], Some(dtype)), "{at}");
            for token in 0..tokens {
                let row = |a: &Array| a.slice_axis(0, token, token + 1, 1).unwrap();
                let here = format!("{at}: token {token} of {tokens}");
                let logits = router_linear.forward(&row(&x)).unwrap().astype(Dtype::Float32).unwrap();
                assert_eq!(bits(&row(&scores)), bits(&logits), "{here}: the router's scores");
                let probabilities = logits.softmax_precise(-1).unwrap();
                let (plain_picks, plain_weights) = moe_kernel::route(&probabilities, per, true, dtype).unwrap();
                let ids = |a: &Array| -> Vec<u32> { a.reshape(&[-1]).unwrap().to_vec().unwrap() };
                assert_eq!(ids(&row(&picks)), ids(&plain_picks), "{here}: the picks");
                assert_eq!(bits(&row(&weights)), bits(&plain_weights), "{here}: the weights");
                let plain_opened = opened_linear.forward(&row(&x)).unwrap();
                assert_eq!(bits(&row(&ours_opened)), bits(&plain_opened), "{here}: the shared expert's gate");
                let plain_inner = gate_up_single(&row(&x), &gate, &up).unwrap();
                assert_eq!(bits(&row(&ours_inner)), bits(&plain_inner), "{here}: the shared expert's gate and up");
                let few = row(&few);
                let alone = gate_up(&row(&x), &few, &expert_gate, &expert_up).unwrap();
                let summed = down_sum(&alone, &few, &plain_weights, &expert_down).unwrap();
                let plain = down_gated(&plain_inner, &plain_opened, Some(&summed), &down).unwrap();
                assert_eq!(bits(&row(&ours)), bits(&plain), "{here}: the layer's output");
            }
        }
    }
    // scores with many equal values: ties go to the lower index, as in the softmax's probabilities
    for tokens in [1i32, 3] {
        let tied: Vec<f32> =
            (0..tokens * 256).map(|i| ((i as u64 * 2654435761 + 12345) >> 7 & 15) as f32 * 0.25 - 2.0).collect();
        let tied = Array::from_f32(&tied, &[tokens, 256]).unwrap();
        for (k, normalize) in [(8, true), (8, false), (1, true)] {
            let (picks, weights) = moe_kernel::route_scores(&tied, k, normalize, Dtype::Bfloat16).unwrap();
            let probabilities = tied.softmax_precise(-1).unwrap();
            let (plain_picks, plain_weights) =
                moe_kernel::route(&probabilities, k, normalize, Dtype::Bfloat16).unwrap();
            let ids = |a: &Array| -> Vec<u32> { a.reshape(&[-1]).unwrap().to_vec().unwrap() };
            assert_eq!(ids(&picks), ids(&plain_picks), "tied scores of {tokens} tokens, {k} experts");
            assert_eq!(bits(&weights), bits(&plain_weights), "tied scores of {tokens} tokens, {k} experts");
        }
    }
    assert!(moe_kernel::routes_scores(256, 8));
    assert!(!moe_kernel::routes_scores(96, 8));
}
