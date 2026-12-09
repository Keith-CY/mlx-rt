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

/// Leaves `bytes` under `name` in the directory the environment variable `MLX_RT_WRITTEN_DIR`
/// names, when it names one: the files the tests wrote, for tools/read_written.py to have
/// Python MLX and NumPy read back.
pub fn keep(name: &str, bytes: &[u8]) {
    if let Some(dir) = std::env::var_os("MLX_RT_WRITTEN_DIR") {
        std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
    }
}

/// `count` uint32 words, each a function of its position and `seed` alone: `hashed` of
/// tools/make_reference.py, in integer operations that wrap, so that weights the reference made
/// from them are made again here instead of stored.
pub fn hashed(count: usize, seed: u32) -> Array {
    let u = |value: u32| Array::scalar(value).unwrap();
    let mix = |h: &Array, shift: u32, by: u32| {
        h.bitwise_xor(&h.right_shift(&u(shift)).unwrap()).unwrap().mul(&u(by)).unwrap()
    };
    let h = Array::arange(0.0, count as f64, 1.0, Dtype::Uint32).unwrap();
    let h = h.mul(&u(0x9E37_79B1)).unwrap().add(&u(seed)).unwrap();
    let h = mix(&mix(&h, 15, 0x85EB_CA6B), 13, 0xC2B2_AE35);
    h.bitwise_xor(&h.right_shift(&u(16)).unwrap()).unwrap()
}

/// The low byte of each word of [`hashed`], as float32.
fn low_byte(count: usize, seed: u32) -> Array {
    hashed(count, seed).bitwise_and(&Array::scalar(0xFFu32).unwrap()).unwrap().astype(Dtype::Float32).unwrap()
}

/// 2 to the power of `-shift`.
fn step(shift: i32) -> Array {
    Array::scalar(2f32.powi(-shift)).unwrap()
}

/// Values `k * 2^-shift` for whole `k` from -128 to 127, exact in bfloat16 and float32 alike:
/// `small` of tools/make_reference.py.
pub fn small(shape: &[i32], seed: u32, shift: i32, dtype: Dtype) -> Array {
    let count = shape.iter().map(|&n| n as usize).product();
    let k = low_byte(count, seed).sub(&Array::scalar(128f32).unwrap()).unwrap();
    k.mul(&step(shift)).unwrap().reshape(shape).unwrap().astype(dtype).unwrap()
}

/// A quantized matrix, or a stack of them, of shape `lead + [inputs]` made in its packed form:
/// the packed words, the scales and the biases, as `packed_weights` of tools/make_reference.py
/// makes them.
pub fn packed_weights(
    lead: &[i32],
    inputs: i32,
    bits: i32,
    group: i32,
    seed: u32,
    shift: i32,
    dtype: Dtype,
) -> (Array, Array, Array) {
    let (words, groups) = (inputs * bits / 32, inputs / group);
    let rows: usize = lead.iter().map(|&n| n as usize).product();
    let shaped = |last: i32| [lead, &[last]].concat();
    let weight = hashed(rows * words as usize, seed).reshape(&shaped(words)).unwrap();
    let odd = hashed(rows * groups as usize, seed + 1)
        .bitwise_and(&Array::scalar(0xFFu32).unwrap())
        .unwrap()
        .bitwise_or(&Array::scalar(1u32).unwrap())
        .unwrap();
    let scales = odd.astype(Dtype::Float32).unwrap().mul(&step(shift)).unwrap().reshape(&shaped(groups)).unwrap();
    let biases = scales.mul(&Array::scalar(-(2f32.powi(bits - 1))).unwrap()).unwrap();
    (weight, scales.astype(dtype).unwrap(), biases.astype(dtype).unwrap())
}
