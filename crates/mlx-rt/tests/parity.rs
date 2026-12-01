//! The same inputs through this library and through the Python MLX of the pinned version.
//!
//! `tools/make_reference.py` wrote the inputs and the outputs Python computed to
//! `tests/reference/`. Each test here recomputes the outputs and compares. Run with `--nocapture`
//! to see the worst difference of every case.
use std::collections::HashMap;

use mlx_rt::fast::{self, Mask};
use mlx_rt::{dequantize, load_safetensors, quantize, quantized_matmul, version, Array, Dtype, Quantization};
use serde_json::Value;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference");

/// What the reference files hold.
struct Reference {
    /// Inputs and outputs, named `<case>.<role>`.
    arrays: HashMap<String, Array>,
    listing: Value,
}

/// One case of the listing.
struct Case<'a> {
    reference: &'a Reference,
    name: &'a str,
    dtype: &'a str,
    params: &'a Value,
}

impl Reference {
    fn load() -> Reference {
        let (arrays, _) = load_safetensors(format!("{DIR}/reference.safetensors")).unwrap();
        let text = std::fs::read_to_string(format!("{DIR}/reference.json")).unwrap();
        Reference { arrays, listing: serde_json::from_str(&text).unwrap() }
    }

    /// The cases of one operation; there has to be at least one.
    fn cases(&self, op: &str) -> Vec<Case<'_>> {
        let cases: Vec<Case<'_>> = self.listing["cases"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|case| case["op"] == op)
            .map(|case| Case {
                reference: self,
                name: case["name"].as_str().unwrap(),
                dtype: case["dtype"].as_str().unwrap(),
                params: &case["params"],
            })
            .collect();
        assert!(!cases.is_empty(), "the listing has no {op} case");
        cases
    }
}

impl Case<'_> {
    fn array(&self, role: &str) -> &Array {
        let key = format!("{}.{role}", self.name);
        self.reference.arrays.get(&key).unwrap_or_else(|| panic!("the reference has no {key}"))
    }

    fn float(&self, param: &str) -> f32 {
        self.params[param].as_f64().unwrap_or_else(|| panic!("{}: no number {param}", self.name)) as f32
    }

    fn int(&self, param: &str) -> i32 {
        self.params[param].as_i64().unwrap_or_else(|| panic!("{}: no integer {param}", self.name)) as i32
    }

    fn flag(&self, param: &str) -> bool {
        self.params[param].as_bool().unwrap_or_else(|| panic!("{}: no flag {param}", self.name))
    }

    /// The largest difference between `got` and the array Python stored under `role`, which must
    /// have the same shape and element type.
    fn worst(&self, role: &str, got: &Array) -> f32 {
        let expected = self.array(role);
        assert_eq!(got.shape(), expected.shape(), "{}.{role}", self.name);
        assert_eq!(got.dtype(), expected.dtype(), "{}.{role}", self.name);
        got.astype(Dtype::Float32)
            .unwrap()
            .sub(&expected.astype(Dtype::Float32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max(None, false)
            .unwrap()
            .item_f32()
            .unwrap()
    }

    /// Requires `got` to differ from the array Python stored under `role` by no more than
    /// `tolerance` anywhere.
    fn compare(&self, role: &str, got: &Array, tolerance: f32) {
        let worst = self.worst(role, got);
        println!("parity | {}.{role} | {} | {tolerance:e} | {worst:e}", self.name, self.dtype);
        // written so that a NaN fails
        assert!(worst <= tolerance, "{}.{role} is off by {worst}, more than {tolerance}", self.name);
    }

    /// The largest difference allowed for an output of this case's element type whose values are
    /// of the order of one: ten units in the last place of a float32 at 1, two of a float16 at 2
    /// to 4, the largest values the normalizations and RoPE give here.
    fn tolerance(&self) -> f32 {
        match self.dtype {
            "float32" => 1e-5,
            "float16" => 4e-3,
            other => panic!("{}: no tolerance for {other}", self.name),
        }
    }
}

#[test]
fn the_reference_was_made_with_the_pinned_core() {
    let reference = Reference::load();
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
    let reference = Reference::load();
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
    let reference = Reference::load();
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
    let reference = Reference::load();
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
    let reference = Reference::load();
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
    let reference = Reference::load();
    for case in reference.cases("softmax") {
        let out = case.array("x").softmax(case.int("axis")).unwrap();
        case.compare("output", &out, case.tolerance());
    }
}

#[test]
fn quantized_matmul_matches_python() {
    let reference = Reference::load();
    let mut bits = Vec::new();
    for case in reference.cases("quantized_matmul") {
        let scheme = Quantization::Affine { group_size: case.int("group_size"), bits: case.int("bits") };
        let (packed, scales, biases) = (case.array("packed"), case.array("scales"), case.array("biases"));

        // the product with the weights Python packed; its values are sums of 128 products and
        // reach the tens, where a float32 has a tenth of the precision it has at 1
        let out = quantized_matmul(case.array("x"), packed, scales, Some(biases), case.flag("transpose"), scheme)
            .unwrap();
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
    let reference = Reference::load();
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
