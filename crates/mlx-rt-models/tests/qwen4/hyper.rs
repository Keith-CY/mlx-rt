//! The model's Metal kernels (those of the hyper-connections, and the sum of the picked experts'
//! outputs) against the plain operations they replace, bit for bit:
//! on random values, large ones, values with zeros in every place a zero can be (a whole stream
//! of the state, elements of the branch, gates), nothing but zeros, and values that repeat (ties
//! in every sum), for one position and for many, in the three floating-point element types.
use mlx_rt::{eval_all, random, Array, Dtype, Result};
use mlx_rt_models::qwen4::hyper_kernel::{self, Scale};
use mlx_rt_models::qwen4::moe_kernel;

fn plain_norm(x: &Array, scale: &Array, eps: &Array, streams: i32, width: i32) -> Result<Array> {
    let dtype = x.dtype().unwrap();
    let tokens = x.shape()[0];
    let y = x.astype(Dtype::Float32)?.reshape(&[tokens, streams, width])?;
    let r = y.square()?.mean(Some(-1), true)?.add(eps)?.rsqrt()?;
    y.mul(&r)?.mul(&scale.reshape(&[streams, width])?)?.reshape(&[tokens, streams * width])?.astype(dtype)
}

fn plain_add(h: &Array, b: &Array, g: &Array, streams: i32, width: i32) -> Result<Array> {
    let tokens = h.shape()[0];
    let injected = b.reshape(&[tokens, 1, width])?.mul(&g.reshape(&[tokens, streams, 1])?)?;
    h.add(&injected.reshape(&[tokens, streams * width])?)
}

fn plain_mix(u: &Array, n: &Array, streams: i32, width: i32) -> Result<Array> {
    let tokens = u.shape()[0];
    let gates = u.sigmoid()?.reshape(&[tokens, streams, width])?;
    gates.mul(&n.reshape(&[tokens, streams, width])?)?.mean(Some(-2), false)
}

fn normal(shape: &[i32], dtype: Dtype, scale: f32, seed: u64) -> Result<Array> {
    random::normal(shape, Dtype::Float32, 0.0, scale, Some(&random::key(seed)?))?.astype(dtype)
}

/// The number of elements whose bits differ; a zero and a negative zero differ.
fn differing(a: &Array, b: &Array) -> i64 {
    assert_eq!((a.shape(), a.dtype()), (b.shape(), b.dtype()));
    let (a, b) = (
        a.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(),
        b.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(),
    );
    assert!(a.iter().all(|x| !x.is_nan()), "NaNs in a result");
    a.iter().zip(&b).filter(|(a, b)| a.to_bits() != b.to_bits()).count() as i64
}

struct Inputs {
    h: Array,
    b: Array,
    g: Array,
    u: Array,
    n: Array,
}

fn inputs(tokens: i32, streams: i32, width: i32, dtype: Dtype, kind: &str, seed: u64) -> Result<Inputs> {
    let wide = [tokens, streams * width];
    let magnitude = if kind == "large" { 40.0 } else { 1.0 };
    let mut made = Inputs {
        h: normal(&wide, dtype, magnitude, seed)?,
        b: normal(&[tokens, width], dtype, magnitude, seed + 1)?,
        g: normal(&[tokens, streams], dtype, 1.0, seed + 2)?,
        u: normal(&wide, dtype, 3.0 * magnitude, seed + 3)?,
        n: normal(&wide, dtype, 1.0, seed + 4)?,
    };
    let sparse = |x: &Array, seed: u64| -> Result<Array> {
        let keep = random::uniform(&x.shape(), Dtype::Float32, 0.0, 1.0, Some(&random::key(seed)?))?
            .gt(&Array::scalar(0.33f32)?)?;
        x.mul(&keep.astype(dtype)?)
    };
    match kind {
        "zeros" => {
            let kept: Vec<f32> =
                (0..streams).flat_map(|s| vec![if s == 1 { 0.0 } else { 1.0 }; width as usize]).collect();
            let kept = Array::from_f32(&kept, &[1, streams * width])?.astype(dtype)?;
            made.h = sparse(&made.h, seed + 10)?.mul(&kept)?;
            made.b = sparse(&made.b, seed + 11)?;
            made.g = sparse(&made.g, seed + 12)?;
            made.u = sparse(&made.u, seed + 13)?;
            made.n = sparse(&made.n, seed + 14)?;
        }
        "allzero" => {
            made.h = Array::zeros(&wide, dtype)?;
            made.b = Array::zeros(&[tokens, width], dtype)?;
            made.u = Array::zeros(&wide, dtype)?;
            made.n = Array::zeros(&wide, dtype)?;
        }
        // few distinct values, of both signs: equal terms in every sum, products that cancel
        "ties" => {
            let coarse = |x: &Array| -> Result<Array> { x.astype(Dtype::Float32)?.round(0)?.astype(dtype) };
            made.h = coarse(&made.h)?;
            made.b = coarse(&made.b)?;
            made.g = coarse(&made.g)?;
            made.u = coarse(&made.u)?;
            made.n = coarse(&made.n)?;
        }
        _ => {}
    }
    eval_all(&[&made.h, &made.b, &made.g, &made.u, &made.n])?;
    Ok(made)
}

fn check(streams: i32, width: i32, positions: &[i32]) {
    assert!(hyper_kernel::fits(width, streams));
    let eps = Array::from_f32(&[1e-6], &[1]).unwrap();
    let inv_width = Array::from_f32(&[1.0 / width as f32], &[1]).unwrap();
    for dtype in [Dtype::Bfloat16, Dtype::Float16, Dtype::Float32] {
        // the weight as a checkpoint has it, near zero, and one plus it in float32
        let weight = normal(&[streams * width], dtype, 0.05, 7).unwrap();
        let scale = weight.astype(Dtype::Float32).unwrap().add(&Array::scalar(1.0f32).unwrap()).unwrap();
        let consts = Scale { scale: &scale, eps: &eps, inv_width: &inv_width, streams, width };
        for &tokens in positions {
            for kind in ["random", "large", "zeros", "allzero", "ties"] {
                let x = inputs(tokens, streams, width, dtype, kind, 1000 + tokens as u64).unwrap();
                let at = format!("{dtype:?}, {streams} streams of {width}, {tokens} positions, {kind}");
                let normed = hyper_kernel::norm(&x.h, &consts).unwrap();
                assert_eq!(
                    differing(&normed, &plain_norm(&x.h, &scale, &eps, streams, width).unwrap()),
                    0,
                    "norm: {at}"
                );
                let (state, normed) = hyper_kernel::add_norm(&x.h, &x.b, &x.g, &consts).unwrap();
                let plain_state = plain_add(&x.h, &x.b, &x.g, streams, width).unwrap();
                assert_eq!(differing(&state, &plain_state), 0, "add: {at}");
                let plain_normed = plain_norm(&plain_state, &scale, &eps, streams, width).unwrap();
                assert_eq!(differing(&normed, &plain_normed), 0, "add, norm: {at}");
                let mixed = hyper_kernel::mix(&x.u, &x.n, streams, width).unwrap();
                assert_eq!(differing(&mixed, &plain_mix(&x.u, &x.n, streams, width).unwrap()), 0, "mix: {at}");
            }
        }
    }
}

/// The shape of the published checkpoints: 4 streams of 2,048.
#[test]
fn the_kernels_are_the_plain_operations_at_the_models_width() {
    check(4, 2048, &[1, 2, 5, 9, 33, 300]);
}

/// Other shapes the kernels take: the narrowest, the threadgroup sizes MLX changes at (512 and
/// 1,024 values a row), a width that is no multiple of the threads' reach, two streams, eight.
#[test]
fn the_kernels_are_the_plain_operations_at_other_widths() {
    for (streams, width) in [(4, 68), (4, 128), (2, 512), (4, 516), (2, 1024), (8, 1028), (2, 4096)] {
        check(streams, width, &[1, 3, 33]);
    }
}

#[test]
fn shapes_the_kernels_do_not_take() {
    for (streams, width) in [(4, 64), (4, 66), (1, 128), (3, 128), (16, 128), (4, 4100), (0, 128)] {
        assert!(!hyper_kernel::fits(width, streams), "{streams} streams of {width}");
    }
}

/// The sum of the picked experts' outputs: rows in the order of the pairs and in another order,
/// for 2, 4 and 8 experts a token.
#[test]
fn the_experts_sum_is_the_plain_operations() {
    for (k, width) in [(8, 2048), (8, 128), (4, 516), (2, 64), (8, 4)] {
        assert!(moe_kernel::fits(width, k));
        for dtype in [Dtype::Bfloat16, Dtype::Float16, Dtype::Float32] {
            for tokens in [1, 2, 9, 300] {
                for kind in ["random", "large", "zeros", "allzero", "ties"] {
                    let at = format!("{dtype:?}, {k} experts of {width}, {tokens} tokens, {kind}");
                    // the outputs as the streams of a hyper state, the weights as its gates
                    let x = inputs(tokens, k, width, dtype, kind, 2000 + tokens as u64).unwrap();
                    let (y, w) = (&x.h, &x.g);
                    let plain = |rows: &Array| -> Result<Array> {
                        rows.reshape(&[tokens, k, width])?.mul(&w.reshape(&[tokens, k, 1])?)?.sum(Some(-2), false)
                    };
                    let summed = moe_kernel::weighted_sum(y, w, None, width).unwrap();
                    assert_eq!(differing(&summed, &plain(y).unwrap()), 0, "in order: {at}");
                    // the rows shuffled, and where each pair's row went
                    let pairs = tokens * k;
                    let noise =
                        random::uniform(&[pairs], Dtype::Float32, 0.0, 1.0, Some(&random::key(5).unwrap())).unwrap();
                    let order = noise.argsort(0).unwrap();
                    let place = order.argsort(0).unwrap();
                    let moved = y.reshape(&[pairs, width]).unwrap().take(&order, 0).unwrap();
                    let summed = moe_kernel::weighted_sum(&moved, w, Some(&place), width).unwrap();
                    assert_eq!(differing(&summed, &plain(y).unwrap()), 0, "out of order: {at}");
                }
            }
        }
    }
    for (k, width) in [(3, 128), (16, 128), (8, 6), (1, 128)] {
        assert!(!moe_kernel::fits(width, k), "{k} experts of {width}");
    }
}

/// The kernels for a hyper-connection's projections (`hyper_kernel::projected`) against the
/// plain operations: three packed products, the two activations as compiled functions, and the
/// mix. For one position the same values bit for bit; every position of several is computed as
/// it is alone.
#[test]
fn the_projection_kernels_are_the_plain_operations_for_one_position() {
    use mlx_rt::{quantize, Compiled, Linear, Quantization};
    use mlx_rt_models::qwen4::hyper_kernel::projected::{gates_mix, project, Projections};

    let (streams, width, rank) = (4, 512, 256);
    let wide = streams * width;
    // the down projection, the inject projection and the up projection, each packed its own way
    let cases = [
        (5, 64, 5, 64, 5, 64, Dtype::Bfloat16),
        (6, 64, 6, 64, 6, 64, Dtype::Bfloat16),
        (5, 64, 5, 64, 6, 64, Dtype::Bfloat16),
        (6, 64, 6, 64, 5, 64, Dtype::Float16),
        (8, 64, 8, 64, 8, 64, Dtype::Float32),
        (4, 64, 4, 64, 4, 32, Dtype::Bfloat16),
        (3, 64, 3, 64, 3, 64, Dtype::Bfloat16),
        (8, 128, 8, 128, 4, 64, Dtype::Bfloat16),
        (5, 64, 6, 64, 5, 64, Dtype::Bfloat16),
        (6, 64, 5, 64, 6, 64, Dtype::Bfloat16),
        (4, 32, 8, 64, 3, 64, Dtype::Float16),
        (3, 64, 6, 128, 8, 64, Dtype::Float32),
    ];
    for (case, (bits, group_size, inject_bits, inject_group, up_bits, up_group, dtype)) in cases.into_iter().enumerate()
    {
        let at = format!(
            "down in {bits} bits by {group_size}, inject in {inject_bits} by {inject_group}, up in {up_bits} by \
             {up_group}, {dtype:?}"
        );
        let seed = 7000 + 10 * case as u64;
        let packed = |outputs: i32, inputs: i32, bits: i32, group_size: i32, seed: u64| {
            let scheme = Quantization::Affine { group_size, bits };
            let plain = normal(&[outputs, inputs], Dtype::Float32, 0.05, seed).unwrap();
            let (weight, scales, biases) = quantize(&plain, scheme).unwrap();
            let biases = biases.unwrap().astype(dtype).unwrap();
            Linear::quantized(weight, scales.astype(dtype).unwrap(), Some(biases), None, scheme).unwrap()
        };
        let down = packed(rank, wide, bits, group_size, seed);
        let inject = packed(streams, wide, inject_bits, inject_group, seed + 1);
        let up = packed(wide, rank, up_bits, up_group, seed + 2);
        let of = Projections::of(&down, &inject, &up, streams, width).expect("projections the kernels take");
        assert_eq!(of.dtype(), dtype, "{at}");

        let constant = move |value: f32| Array::scalar(value)?.astype(dtype);
        let low = Compiled::shapeless(move |inputs| {
            let x = inputs[0].div(&constant(streams as f32)?)?;
            Ok(vec![x.mul(&x.sigmoid()?)?])
        })
        .unwrap();
        let back = Compiled::shapeless(move |inputs| {
            Ok(vec![inputs[0].div(&constant(streams as f32)?)?.sigmoid()?.mul(&constant(2.0)?)?])
        })
        .unwrap();
        let plain = |normed: &Array| -> (Array, Array, Array) {
            let lowered = low.call(&[&down.forward(normed).unwrap()]).unwrap().pop().unwrap();
            let weights = back.call(&[&inject.forward(normed).unwrap()]).unwrap().pop().unwrap();
            let mixed = plain_mix(&up.forward(&lowered).unwrap(), normed, streams, width).unwrap();
            (lowered, weights, mixed)
        };
        for tokens in [1, 3] {
            let normed = normal(&[tokens, wide], dtype, 1.0, seed + 3 + tokens as u64).unwrap();
            let (lowered, weights) = project(&normed, &of).unwrap();
            let mixed = gates_mix(&lowered, &normed, &of).unwrap();
            assert_eq!(lowered.shape(), [tokens, rank], "{at}");
            assert_eq!(weights.shape(), [tokens, streams], "{at}");
            assert_eq!(mixed.shape(), [tokens, width], "{at}");
            for token in 0..tokens {
                let row = |a: &Array| a.slice_axis(0, token, token + 1, 1).unwrap();
                let (plain_low, plain_back, plain_mixed) = plain(&row(&normed));
                assert_eq!(differing(&row(&lowered), &plain_low), 0, "{at}: the low rank, token {token} of {tokens}");
                assert_eq!(differing(&row(&weights), &plain_back), 0, "{at}: the weights, token {token} of {tokens}");
                assert_eq!(differing(&row(&mixed), &plain_mixed), 0, "{at}: the mix, token {token} of {tokens}");
            }
        }
    }
    // what the kernels do not compute: plain matrices, another number of streams
    let scheme = |bits: i32| Quantization::Affine { group_size: 64, bits };
    let packed = |outputs: i32, inputs: i32, bits: i32| {
        let plain = normal(&[outputs, inputs], Dtype::Float32, 0.05, 1).unwrap();
        let (weight, scales, biases) = quantize(&plain, scheme(bits)).unwrap();
        Linear::quantized(weight, scales, biases, None, scheme(bits)).unwrap()
    };
    let (down, inject, up) = (packed(rank, wide, 5), packed(streams, wide, 5), packed(wide, rank, 5));
    assert!(Projections::of(&down, &inject, &up, streams, width).is_some());
    assert!(Projections::of(&down, &packed(streams, wide, 6), &up, streams, width).is_some());
    let plain = Linear::new(normal(&[streams, wide], Dtype::Float32, 0.05, 2).unwrap(), None);
    assert!(Projections::of(&down, &plain, &up, streams, width).is_none());
    assert!(Projections::of(
        &packed(rank, 2 * width, 5),
        &packed(2, 2 * width, 5),
        &packed(2 * width, rank, 5),
        2,
        width
    )
    .is_none());
}
