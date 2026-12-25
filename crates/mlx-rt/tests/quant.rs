use mlx_rt::{
    dequantize, gather_qmm, quantize, quantized_matmul, random, version, Array, Dtype, Embedding, Linear, Quantization,
};

mod support;

use support::Reference;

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
fn round_trip(bits: i32, group_size: i32, error: f32) {
    let scheme = Quantization::Affine { group_size, bits };
    let what = format!("{bits} bits in groups of {group_size}");
    // a linear layer from 256 features to 6
    let w = normal(&[6, 256], 1);
    let (packed, scales, biases) = quantize(&w, scheme).unwrap();
    let biases = biases.expect("affine quantization has biases");
    assert_eq!(packed.dtype(), Some(Dtype::Uint32));
    assert_eq!(packed.shape(), vec![6, 256 * bits / 32], "{what}");
    // one scale and one bias for each group
    assert_eq!(scales.shape(), vec![6, 256 / group_size], "{what}");
    assert_eq!(biases.shape(), vec![6, 256 / group_size], "{what}");

    let unpacked = dequantize(&packed, &scales, Some(&biases), scheme).unwrap();
    assert_eq!(unpacked.shape(), vec![6, 256]);
    assert_eq!(unpacked.dtype(), Some(Dtype::Float32));
    let off = worst(&unpacked, &w);
    assert!(off > 0.0 && off <= error, "{what}: unpacked elements are off by up to {off}");

    // x @ W^T, as a linear layer computes it
    let x = normal(&[3, 256], 2);
    let product = quantized_matmul(&x, &packed, &scales, Some(&biases), true, scheme).unwrap();
    assert_eq!(product.shape(), vec![3, 6]);
    let plain = x.matmul(&unpacked.transpose().unwrap()).unwrap();
    let off = worst(&product, &plain);
    assert!(off <= 2e-4, "{what}: x @ W^T is off by {off}");

    // x @ W
    let x = normal(&[3, 6], 3);
    let product = quantized_matmul(&x, &packed, &scales, Some(&biases), false, scheme).unwrap();
    assert_eq!(product.shape(), vec![3, 256]);
    let off = worst(&product, &x.matmul(&unpacked).unwrap());
    assert!(off <= 2e-4, "{what}: x @ W is off by {off}");

    // the layers over the same arrays: a linear layer, and a table that gives rows and serves as
    // a head
    let layer = Linear::quantized(packed.clone(), scales.clone(), Some(biases.clone()), None, scheme).unwrap();
    let x = normal(&[2, 3, 256], 4);
    let off = worst(&layer.forward(&x).unwrap(), &x.matmul(&unpacked.transpose().unwrap()).unwrap());
    assert!(off <= 2e-4, "{what}: the layer is off by {off}");
    let table = Embedding::quantized(packed, scales, Some(biases), scheme).unwrap();
    let ids = Array::from_slice(&[5u32, 0, 5, 2], &[2, 2]).unwrap();
    let rows = table.rows(&ids).unwrap();
    assert_eq!(rows.shape(), vec![2, 2, 256]);
    assert_eq!(worst(&rows, &unpacked.take(&ids, 0).unwrap()), 0.0, "{what}: rows");
}

#[test]
fn four_bit_weights_multiply_like_the_unpacked_matrix() {
    // 16 levels across a group's range of about six standard deviations
    round_trip(4, 64, 0.5);
}

#[test]
fn eight_bit_weights_multiply_like_the_unpacked_matrix() {
    round_trip(8, 64, 0.05);
}

/// Every bit width and group size MLX packs. An unpacked element is within a level of the
/// original, and a group of normal values spans less than eight standard deviations.
#[test]
fn every_bit_width_and_group_size_multiplies_like_the_unpacked_matrix() {
    for group_size in [32, 64, 128] {
        for bits in [1, 2, 3, 4, 5, 6, 8] {
            let levels = (1 << bits) as f32 - 1.0;
            round_trip(bits, group_size, 8.0 / levels);
        }
    }
}

/// `Linear::outputs`: the layer of some outputs gives those outputs of the whole layer, packed
/// or plain, with a bias vector or without, for rows in any order and repeated.
#[test]
fn a_layer_of_some_outputs_gives_those_outputs() {
    let w = normal(&[40, 256], 5);
    let bias = normal(&[40], 6);
    let x = normal(&[3, 256], 7);
    let rows = Array::from_i32(&[7, 0, 39, 7, 12, 3, 30, 21], &[8]).unwrap();
    let scheme = Quantization::Affine { group_size: 64, bits: 8 };
    let (packed, scales, biases) = quantize(&w, scheme).unwrap();
    let layers = [
        ("plain", Linear::new(w.clone(), None)),
        ("plain with a bias", Linear::new(w.clone(), Some(bias.clone()))),
        ("packed", Linear::quantized(packed.clone(), scales.clone(), biases.clone(), None, scheme).unwrap()),
        ("packed with a bias", Linear::quantized(packed, scales, biases, Some(bias), scheme).unwrap()),
    ];
    for (what, layer) in layers {
        let some = layer.outputs(&rows).unwrap();
        assert_eq!(some.quantization(), layer.quantization(), "{what}");
        let got = some.forward(&x).unwrap();
        assert_eq!(got.shape(), vec![3, 8], "{what}");
        let whole = layer.forward(&x).unwrap().take(&rows, 1).unwrap();
        let off = worst(&got, &whole);
        assert!(off <= 1e-5, "{what}: off by {off}");
    }
}

#[test]
fn what_mlx_does_not_pack_is_an_error() {
    let w = normal(&[2, 256], 1);
    for (group_size, bits) in [(64, 7), (64, 9), (64, 0), (16, 4), (256, 4)] {
        let error = quantize(&w, Quantization::Affine { group_size, bits }).unwrap_err();
        assert!(error.message().contains("not supported"), "{group_size} {bits}: {error}");
    }
    // three words of 32 bits are 96 bits: not a whole number of 5-bit elements in a group of 64
    let (packed, scales, biases) = quantize(&w, Quantization::Affine { group_size: 64, bits: 3 }).unwrap();
    let other = Quantization::Affine { group_size: 64, bits: 5 };
    assert!(dequantize(&packed, &scales, biases.as_ref(), other).is_err());
    assert!(Linear::quantized(packed, scales, biases, None, other).is_err());
}

#[test]
fn the_packings_of_mixed_precision_checkpoints_match_python() {
    let reference = Reference::load("quant");
    assert_eq!(reference.listing["mlx_version"].as_str().unwrap(), version().unwrap());
    let mut seen = Vec::new();
    for case in reference.cases("packing") {
        let scheme = Quantization::Affine { group_size: case.int("group_size"), bits: case.int("bits") };
        let exact = case.dtype == "float32";
        // sums of up to 256 products of values of the order of one; in bfloat16, which has 8
        // bits, a result of that size is rounded to a sixteenth
        let (element, product) = if exact { (1e-5, 2e-4) } else { (2e-2, 0.5) };
        let (packed, scales, biases) = (case.array("packed"), case.array("scales"), case.array("biases"));

        // packing here gives the integers Python got, and unpacking them the same matrix
        let (our_packed, our_scales, our_biases) = quantize(case.array("w"), scheme).unwrap();
        assert_eq!(our_packed.to_vec::<u32>().unwrap(), packed.to_vec::<u32>().unwrap(), "{}", case.name);
        case.compare("scales", &our_scales, element);
        case.compare("biases", &our_biases.unwrap(), element);
        case.compare("unpacked", &dequantize(packed, scales, Some(biases), scheme).unwrap(), element);

        // mlx.nn's QuantizedLinear, with its bias vector
        let layer = Linear::quantized(
            packed.clone(),
            scales.clone(),
            Some(biases.clone()),
            Some(case.array("bias").clone()),
            scheme,
        )
        .unwrap();
        case.compare("output", &layer.forward(case.array("x")).unwrap(), product);
        let plain = quantized_matmul(case.array("x2"), packed, scales, Some(biases), false, scheme).unwrap();
        case.compare("output_plain", &plain, product);

        // mlx.nn's QuantizedEmbedding: rows, and the table as a head
        let table = Embedding::quantized(
            case.array("table_packed").clone(),
            case.array("table_scales").clone(),
            Some(case.array("table_biases").clone()),
            scheme,
        )
        .unwrap();
        case.compare("rows", &table.rows(case.array("ids")).unwrap(), element);
        case.compare("head", &table.as_linear(case.array("x")).unwrap(), product);
        seen.push((scheme.bits(), scheme.group_size(), exact));
    }
    seen.sort();
    let expected = [
        (1, 32, true),
        (2, 128, true),
        (3, 32, true),
        (3, 64, false),
        (3, 64, true),
        (4, 32, false),
        (4, 32, true),
        (5, 64, true),
        (6, 64, true),
        (6, 128, true),
        (8, 128, true),
    ];
    assert_eq!(seen, expected);
}

#[test]
fn gather_qmm_matches_python_at_every_packing() {
    let reference = Reference::load("quant");
    let mut seen = Vec::new();
    for case in reference.cases("gather_qmm") {
        let scheme = Quantization::Affine { group_size: case.int("group_size"), bits: case.int("bits") };
        let weights = case.params["weights"].as_str().unwrap();
        let get = |role: &str| reference.arrays.get(&format!("{weights}.{role}")).unwrap();
        let out = gather_qmm(
            case.array("x"),
            get("packed"),
            get("scales"),
            Some(get("biases")),
            None,
            Some(case.array("rhs")),
            true,
            scheme,
            case.flag("sorted"),
        )
        .unwrap();
        case.compare("output", &out, 2e-4);
        seen.push((scheme.bits(), scheme.group_size(), case.flag("sorted")));
    }
    assert_eq!(seen.len(), 18);
    for packing in [(3, 64), (5, 64), (6, 64), (4, 32), (8, 128)] {
        assert!(seen.contains(&(packing.0, packing.1, false)) && seen.contains(&(packing.0, packing.1, true)));
    }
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
