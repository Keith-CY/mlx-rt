//! The same inputs through this library and through the Python MLX of the pinned version.
//!
//! `tools/make_reference.py` wrote the inputs and the outputs Python computed to
//! `tests/reference/`. Each test here recomputes the outputs and compares. Run with `--nocapture`
//! to see the worst difference of every case.
use mlx_rt::fast::{self, Mask};
use mlx_rt::{dequantize, quantize, quantized_matmul, version, Quantization};

mod support;

use support::Reference;

#[test]
fn the_reference_was_made_with_the_pinned_core() {
    let reference = Reference::load("reference");
    assert_eq!(reference.listing["mlx_version"].as_str().unwrap(), version().unwrap());
    // every case is of an operation one of the tests below goes through
    let known = ["attention", "rms_norm", "layer_norm", "rope", "softmax", "quantized_matmul", "gated_delta"];
    for case in reference.listing["cases"].as_array().unwrap() {
        let op = case["op"].as_str().unwrap();
        assert!(known.contains(&op), "no test for {op}");
    }
}

#[test]
fn attention_matches_python() {
    let reference = Reference::load("reference");
    let mut masks = Vec::new();
    for case in reference.cases("attention") {
        let mask = match case.params["mask"].as_str().unwrap() {
            "causal" => Mask::Causal,
            "array" => Mask::Array(case.array("mask")),
            other => panic!("{}: mask {other}", case.name),
        };
        let out = fast::scaled_dot_product_attention(
            case.array("queries"),
            case.array("keys"),
            case.array("values"),
            case.float("scale"),
            mask,
        )
        .unwrap();
        case.compare("output", &out, case.tolerance());
        masks.push((case.dtype.to_string(), matches!(mask, Mask::Causal)));
    }
    // both mask modes in both element types
    for dtype in ["float32", "float16"] {
        for causal in [true, false] {
            assert!(masks.contains(&(dtype.to_string(), causal)), "no {dtype} case with causal {causal}");
        }
    }
}

#[test]
fn the_norms_match_python() {
    let reference = Reference::load("reference");
    for case in reference.cases("rms_norm") {
        let out = fast::rms_norm(case.array("x"), Some(case.array("weight")), case.float("eps")).unwrap();
        case.compare("output", &out, case.tolerance());
    }
    for case in reference.cases("layer_norm") {
        let (weight, bias) = (case.array("weight"), case.array("bias"));
        let out = fast::layer_norm(case.array("x"), Some(weight), Some(bias), case.float("eps")).unwrap();
        case.compare("output", &out, case.tolerance());
    }
}

#[test]
fn rope_matches_python() {
    let reference = Reference::load("reference");
    let mut offsets = Vec::new();
    for case in reference.cases("rope") {
        let out = fast::rope(
            case.array("x"),
            case.int("dims"),
            case.flag("traditional"),
            case.float("base"),
            case.float("scale"),
            case.int("offset"),
        )
        .unwrap();
        case.compare("output", &out, case.tolerance());
        offsets.push(case.int("offset"));
    }
    offsets.sort();
    offsets.dedup();
    assert!(offsets.len() >= 3, "offsets {offsets:?}");
}

#[test]
fn the_comparison_notices_a_wrong_parameter() {
    let reference = Reference::load("reference");
    for case in reference.cases("rope") {
        let (dims, traditional) = (case.int("dims"), case.flag("traditional"));
        let (base, scale, offset) = (case.float("base"), case.float("scale"), case.int("offset"));
        // one position further along
        let moved = fast::rope(case.array("x"), dims, traditional, base, scale, offset + 1).unwrap();
        let worst = case.worst("output", &moved);
        assert!(worst > 0.05, "{}: a wrong offset is off by only {worst}", case.name);
    }
    for case in reference.cases("rms_norm") {
        let out = fast::rms_norm(case.array("x"), Some(case.array("weight")), 0.5).unwrap();
        let worst = case.worst("output", &out);
        assert!(worst > 0.05, "{}: a wrong eps is off by only {worst}", case.name);
    }
}

#[test]
fn softmax_matches_python() {
    let reference = Reference::load("reference");
    for case in reference.cases("softmax") {
        let out = case.array("x").softmax(case.int("axis")).unwrap();
        case.compare("output", &out, case.tolerance());
    }
}

#[test]
fn quantized_matmul_matches_python() {
    let reference = Reference::load("reference");
    let mut bits = Vec::new();
    for case in reference.cases("quantized_matmul") {
        let scheme = Quantization::Affine { group_size: case.int("group_size"), bits: case.int("bits") };
        let (packed, scales, biases) = (case.array("packed"), case.array("scales"), case.array("biases"));

        // the product with the weights Python packed; its values are sums of 128 products and
        // reach the tens, where a float32 has a tenth of the precision it has at 1
        let out =
            quantized_matmul(case.array("x"), packed, scales, Some(biases), case.flag("transpose"), scheme).unwrap();
        case.compare("output", &out, 1e-4);

        // packing here gives the integers Python got, and unpacking them the same matrix
        let (our_packed, our_scales, our_biases) = quantize(case.array("w"), scheme).unwrap();
        assert_eq!(our_packed.to_vec::<u32>().unwrap(), packed.to_vec::<u32>().unwrap(), "{}", case.name);
        case.compare("scales", &our_scales, case.tolerance());
        case.compare("biases", &our_biases.unwrap(), case.tolerance());
        let unpacked = dequantize(packed, scales, Some(biases), scheme).unwrap();
        case.compare("unpacked", &unpacked, case.tolerance());
        bits.push(case.int("bits"));
    }
    bits.sort();
    assert_eq!(bits, vec![4, 8]);
}

#[test]
fn gated_delta_matches_python() {
    let reference = Reference::load("reference");
    for case in reference.cases("gated_delta") {
        let (out, memory) = fast::gated_delta_update(
            case.array("q"),
            case.array("k"),
            case.array("v"),
            case.array("gates"),
            case.array("beta"),
            Some(case.array("state")),
            None,
        )
        .unwrap();
        case.compare("output", &out, case.tolerance());
        case.compare("memory", &memory, case.tolerance());
    }
}
