//! The reference files of tools/make_reference.py: inputs, and the outputs the Python MLX of the
//! pinned version computed from them, for the tests to recompute and compare.
#![allow(dead_code)]

use std::collections::HashMap;

use mlx_rt::{load_safetensors, Array, Dtype};
use serde_json::Value;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference");

/// What the reference files hold.
pub struct Reference {
    /// Inputs and outputs, named `<case>.<role>`.
    pub arrays: HashMap<String, Array>,
    pub listing: Value,
}

/// One case of the listing.
pub struct Case<'a> {
    pub reference: &'a Reference,
    pub name: &'a str,
    pub dtype: &'a str,
    pub params: &'a Value,
}

impl Reference {
    /// The cases of one group: `<group>.safetensors` and `<group>.json`.
    pub fn load(group: &str) -> Reference {
        let (arrays, _) = load_safetensors(format!("{DIR}/{group}.safetensors")).unwrap();
        let text = std::fs::read_to_string(format!("{DIR}/{group}.json")).unwrap();
        Reference { arrays, listing: serde_json::from_str(&text).unwrap() }
    }

    /// The cases of one operation; there has to be at least one.
    pub fn cases(&self, op: &str) -> Vec<Case<'_>> {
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
    pub fn array(&self, role: &str) -> &Array {
        let key = format!("{}.{role}", self.name);
        self.reference.arrays.get(&key).unwrap_or_else(|| panic!("the reference has no {key}"))
    }

    pub fn float(&self, param: &str) -> f32 {
        self.params[param].as_f64().unwrap_or_else(|| panic!("{}: no number {param}", self.name)) as f32
    }

    pub fn int(&self, param: &str) -> i32 {
        self.params[param].as_i64().unwrap_or_else(|| panic!("{}: no integer {param}", self.name)) as i32
    }

    pub fn flag(&self, param: &str) -> bool {
        self.params[param].as_bool().unwrap_or_else(|| panic!("{}: no flag {param}", self.name))
    }

    /// The largest difference between `got` and the array Python stored under `role`, which must
    /// have the same shape and element type.
    pub fn worst(&self, role: &str, got: &Array) -> f32 {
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
    pub fn compare(&self, role: &str, got: &Array, tolerance: f32) {
        let worst = self.worst(role, got);
        println!("parity | {}.{role} | {} | {tolerance:e} | {worst:e}", self.name, self.dtype);
        // written so that a NaN fails
        assert!(worst <= tolerance, "{}.{role} is off by {worst}, more than {tolerance}", self.name);
    }

    /// The largest difference allowed for an output of this case's element type whose values are
    /// of the order of one: ten units in the last place of a float32 at 1, two of a float16 at 2
    /// to 4, the largest values the normalizations and RoPE give here.
    pub fn tolerance(&self) -> f32 {
        match self.dtype {
            "float32" => 1e-5,
            "float16" => 4e-3,
            other => panic!("{}: no tolerance for {other}", self.name),
        }
    }
}
