use mlx_rt::{dequantize, quantize, quantized_matmul, random, Array, Dtype, Quantization};

/// The largest absolute difference between two float32 arrays of one shape.
fn worst(a: &Array, b: &Array) -> f32 {
    assert_eq!(a.shape(), b.shape());
    a.sub(b).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap()
}

fn normal(shape: &[i32], seed: u64) -> Array {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed).unwrap())).unwrap()
}

/// Packs a random matrix with MLX's own `quantize` and checks the packed product against a plain
/// one with the unpacked matrix. `error` is how far an unpacked element may be from the original.
fn round_trip(bits: i32, error: f32) {
    let scheme = Quantization::Affine { group_size: 64, bits };
    // a linear layer from 128 features to 6
    let w = normal(&[6, 128], 1);
    let (packed, scales, biases) = quantize(&w, scheme).unwrap();
    let biases = biases.expect("affine quantization has biases");
    assert_eq!(packed.dtype(), Some(Dtype::Uint32));
    assert_eq!(packed.shape(), vec![6, 128 * bits / 32]);
    // one scale and one bias for each group of 64
    assert_eq!(scales.shape(), vec![6, 2]);
    assert_eq!(biases.shape(), vec![6, 2]);

    let unpacked = dequantize(&packed, &scales, Some(&biases), scheme).unwrap();
    assert_eq!(unpacked.shape(), vec![6, 128]);
    assert_eq!(unpacked.dtype(), Some(Dtype::Float32));
    let off = worst(&unpacked, &w);
    assert!(off > 0.0 && off <= error, "{bits} bits: unpacked elements are off by up to {off}");

    // x @ W^T, as a linear layer computes it
    let x = normal(&[3, 128], 2);
    let product = quantized_matmul(&x, &packed, &scales, Some(&biases), true, scheme).unwrap();
    assert_eq!(product.shape(), vec![3, 6]);
    let plain = x.matmul(&unpacked.transpose().unwrap()).unwrap();
    let off = worst(&product, &plain);
    assert!(off <= 1e-4, "{bits} bits: x @ W^T is off by {off}");

    // x @ W
    let x = normal(&[3, 6], 3);
    let product = quantized_matmul(&x, &packed, &scales, Some(&biases), false, scheme).unwrap();
    assert_eq!(product.shape(), vec![3, 128]);
    let off = worst(&product, &x.matmul(&unpacked).unwrap());
    assert!(off <= 1e-4, "{bits} bits: x @ W is off by {off}");
}

#[test]
fn four_bit_weights_multiply_like_the_unpacked_matrix() {
    // 16 levels across a group's range of about six standard deviations
    round_trip(4, 0.5);
}

#[test]
fn eight_bit_weights_multiply_like_the_unpacked_matrix() {
    round_trip(8, 0.05);
}

#[test]
fn quantizing_checks_its_arguments() {
    let scheme = Quantization::Affine { group_size: 64, bits: 4 };
    // 100 is not a multiple of the group size
    assert!(quantize(&normal(&[2, 100], 1), scheme).is_err());
    // one dimension is not a matrix
    assert!(quantize(&normal(&[64], 1), scheme).is_err());
    // integers cannot be quantized
    assert!(quantize(&Array::ones(&[2, 64], Dtype::Int32).unwrap(), scheme).is_err());
    assert!(quantize(&normal(&[2, 64], 1), Quantization::Affine { group_size: 64, bits: 0 }).is_err());

    let (packed, scales, biases) = quantize(&normal(&[2, 64], 1), scheme).unwrap();
    // affine needs its biases
    assert!(dequantize(&packed, &scales, None, scheme).is_err());
    let x = normal(&[3, 64], 2);
    assert!(quantized_matmul(&x, &packed, &scales, None, true, scheme).is_err());
    // 32 features against a matrix of 64
    let narrow = normal(&[3, 32], 2);
    assert!(quantized_matmul(&narrow, &packed, &scales, biases.as_ref(), true, scheme).is_err());
}

#[test]
fn the_float_formats_have_no_biases() {
    let w = normal(&[4, 64], 1);
    let (packed, scales, biases) = quantize(&w, Quantization::Mxfp4).unwrap();
    assert!(biases.is_none());
    let unpacked = dequantize(&packed, &scales, None, Quantization::Mxfp4).unwrap();
    assert_eq!(unpacked.shape(), vec![4, 64]);
    assert_eq!(unpacked.dtype(), Some(Dtype::Bfloat16));
    // 4-bit floats: coarse, but every element lands near the original
    let off = worst(&unpacked.astype(Dtype::Float32).unwrap(), &w);
    assert!(off <= 1.0, "unpacked elements are off by up to {off}");

    let x = normal(&[3, 64], 2);
    let product = quantized_matmul(&x, &packed, &scales, None, true, Quantization::Mxfp4).unwrap();
    assert_eq!(product.shape(), vec![3, 4]);
    let plain = x.matmul(&unpacked.astype(Dtype::Float32).unwrap().transpose().unwrap()).unwrap();
    let off = worst(&product.astype(Dtype::Float32).unwrap(), &plain);
    assert!(off <= 1e-2, "x @ W^T is off by {off}");
}
