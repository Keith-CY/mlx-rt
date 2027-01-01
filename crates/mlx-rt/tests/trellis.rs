use std::collections::HashMap;

use mlx_rt::trellis::{Manifest, Trellis};
use mlx_rt::{Array, Dtype, Params, F16};

/// Numbers that look random, the same on every run.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    /// In [-1, 1)
    fn unit(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 31) as f32 - 1.0
    }
}

/// The codes of a stack `[experts, rows, cols]`, made of noise: the words, the scales, the signs
/// as bits and the table.
struct Codes {
    shape: [i32; 3],
    bits: i32,
    words: Vec<u32>,
    scales: Vec<F16>,
    signs: Vec<u32>,
    lut: Vec<F16>,
}

impl Codes {
    fn noise(shape: [i32; 3], bits: i32, seed: u64) -> Codes {
        let mut noise = Noise(seed);
        let tiles = (shape[0] * shape[1] * shape[2] / 256) as usize;
        Codes {
            shape,
            bits,
            words: (0..tiles * 8 * bits as usize).map(|_| noise.next()).collect(),
            scales: (0..tiles).map(|_| F16::from_f32(0.01 + noise.unit().abs())).collect(),
            signs: (0..shape[2] / 32).map(|_| noise.next()).collect(),
            lut: (0..4096 * 2).map(|_| F16::from_f32(3.0 * noise.unit())).collect(),
        }
    }

    fn arrays(&self) -> [Array; 4] {
        let [experts, rows, cols] = self.shape;
        let tiles = cols / 256;
        [
            Array::from_slice(&self.words, &[experts, rows, tiles, 8 * self.bits]).unwrap(),
            Array::from_slice(&self.scales, &[experts, rows, tiles]).unwrap(),
            Array::from_slice(&self.signs, &[cols / 32]).unwrap(),
            Array::from_slice(&self.lut, &[4096, 2]).unwrap(),
        ]
    }

    fn trellis(&self) -> Trellis {
        let [words, scales, signs, lut] = self.arrays();
        Trellis::new(words, scales, &signs, lut, self.bits, &self.shape).unwrap()
    }

    /// The matrix in the rotated basis as the format defines it, read bit by bit from the code:
    /// the state of step `t` is 12 bits from bit `t * 2 * bits` of the tile's code on, around
    /// the ring, and its two weights are the float32 products of the scale and the table.
    fn decoded(&self) -> Vec<f32> {
        let per = 8 * self.bits as usize;
        let mut out = Vec::new();
        for (tile, scale) in self.words.chunks(per).zip(&self.scales) {
            let bit = |at: usize| tile[at % (32 * per) / 32] >> (at % 32) & 1;
            for step in 0..128 {
                let state =
                    (0..12).fold(0usize, |state, k| state | (bit(step * 2 * self.bits as usize + k) as usize) << k);
                for value in &self.lut[2 * state..2 * state + 2] {
                    out.push(scale.to_f32() * value.to_f32());
                }
            }
        }
        out
    }

    fn sign(&self, channel: usize) -> f64 {
        if self.signs[channel / 32] >> (channel % 32) & 1 == 1 {
            -1.0
        } else {
            1.0
        }
    }

    /// [`Codes::decoded`] with the rotation undone, in float64: `w <- s * (H w) / 16` over every
    /// run of 256, `H` Sylvester's Hadamard matrix.
    fn plain(&self) -> Vec<f64> {
        let mut out: Vec<f64> = self.decoded().iter().map(|&v| v as f64).collect();
        for (index, block) in out.chunks_mut(256).enumerate() {
            let mut half = 1;
            while half < 256 {
                for start in (0..256).step_by(2 * half) {
                    for at in start..start + half {
                        let (a, b) = (block[at], block[at + half]);
                        block[at] = a + b;
                        block[at + half] = a - b;
                    }
                }
                half *= 2;
            }
            let first = index * 256 % self.shape[2] as usize;
            for (offset, value) in block.iter_mut().enumerate() {
                *value *= self.sign(first + offset) / 16.0;
            }
        }
        out
    }
}

#[test]
fn decodes_every_weight_as_the_format_defines_it() {
    for bits in [2, 3, 4] {
        let codes = Codes::noise([3, 5, 512], bits, 10 + bits as u64);
        let decoded = codes.trellis().decode().unwrap();
        assert_eq!(decoded.shape(), [3, 5, 512]);
        assert_eq!(decoded.dtype(), Some(Dtype::Float32));
        let (got, want) = (decoded.to_vec_f32().unwrap(), codes.decoded());
        let differing = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(differing, 0, "{bits} bits: {differing} of {} weights differ", want.len());
    }
}

#[test]
fn a_matrix_without_experts_decodes_as_a_stack_of_one() {
    let codes = Codes::noise([1, 6, 256], 3, 5);
    let [words, scales, signs, lut] = codes.arrays();
    let (words, scales) = (words.reshape(&[6, 1, 24]).unwrap(), scales.reshape(&[6, 1]).unwrap());
    let matrix = Trellis::new(words, scales, &signs, lut, 3, &[6, 256]).unwrap();
    assert_eq!(matrix.decode().unwrap().to_vec_f32().unwrap(), codes.decoded());
}

#[test]
fn picked_experts_decode_as_their_part_of_the_stack() {
    let codes = Codes::noise([5, 3, 256], 4, 9);
    let trellis = codes.trellis();
    let picked = trellis.picked(&Array::from_slice(&[4u32, 1, 1], &[3]).unwrap()).unwrap();
    assert_eq!(picked.shape(), [3, 3, 256]);
    let (whole, per) = (codes.decoded(), 3 * 256);
    let want: Vec<f32> = [4, 1, 1].iter().flat_map(|expert| whole[expert * per..(expert + 1) * per].to_vec()).collect();
    assert_eq!(picked.decode().unwrap().to_vec_f32().unwrap(), want);
    // one matrix has no experts to pick
    let [words, scales, signs, lut] = Codes::noise([1, 6, 256], 3, 5).arrays();
    let (words, scales) = (words.reshape(&[6, 1, 24]).unwrap(), scales.reshape(&[6, 1]).unwrap());
    let matrix = Trellis::new(words, scales, &signs, lut, 3, &[6, 256]).unwrap();
    assert!(matrix.picked(&Array::from_slice(&[0u32], &[1]).unwrap()).is_err());
}

#[test]
fn the_kernel_decodes_what_the_operations_do() {
    for bits in [2, 3, 4] {
        let codes = Codes::noise([6, 3, 512], bits, 40 + bits as u64);
        let trellis = codes.trellis();
        let whole = trellis.decoded(None, Dtype::Float32).unwrap();
        assert_eq!(whole.shape(), [6, 3, 512]);
        assert_eq!(whole.to_vec_f32().unwrap(), codes.decoded(), "{bits} bits");
        // picked experts, some twice, and few enough for the picks to be passed by value
        for picks in [vec![5u32, 0, 5, 2], vec![3; 9], vec![1]] {
            let picks = Array::from_slice(&picks, &[picks.len() as i32]).unwrap();
            let want = trellis.picked(&picks).unwrap().decode().unwrap();
            let got = trellis.decoded(Some(&picks), Dtype::Float32).unwrap();
            assert_eq!(got.shape(), want.shape());
            assert_eq!(got.to_vec_f32().unwrap(), want.to_vec_f32().unwrap(), "{bits} bits");
        }
        // rounded as a change of element type rounds
        for dtype in [Dtype::Bfloat16, Dtype::Float16] {
            let got = trellis.decoded(None, dtype).unwrap();
            assert_eq!(got.dtype(), Some(dtype));
            let want = trellis.decode().unwrap().astype(dtype).unwrap();
            let (got, want) = (got.astype(Dtype::Float32).unwrap(), want.astype(Dtype::Float32).unwrap());
            assert_eq!(got.to_vec_f32().unwrap(), want.to_vec_f32().unwrap(), "{bits} bits, {dtype:?}");
        }
    }
    // one matrix has no experts to pick
    let [words, scales, signs, lut] = Codes::noise([1, 6, 256], 3, 5).arrays();
    let (words, scales) = (words.reshape(&[6, 1, 24]).unwrap(), scales.reshape(&[6, 1]).unwrap());
    let matrix = Trellis::new(words, scales, &signs, lut, 3, &[6, 256]).unwrap();
    assert_eq!(matrix.decoded(None, Dtype::Float32).unwrap().shape(), [6, 256]);
    assert!(matrix.decoded(Some(&Array::from_slice(&[0u32], &[1]).unwrap()), Dtype::Float32).is_err());
}

#[test]
fn products_from_the_codes_are_those_of_the_decoded_weights() {
    for bits in [2, 3, 4] {
        let codes = Codes::noise([6, 5, 512], bits, 70 + bits as u64);
        let trellis = codes.trellis();
        let weights = codes.decoded();
        let mut noise = Noise(7 + bits as u64);
        // two rows of inputs, three experts each, one of them twice
        let picks = [5u32, 0, 5, 2, 3, 1];
        let x: Vec<f32> = (0..2 * 512).map(|_| noise.unit()).collect();
        let experts = Array::from_slice(&picks, &[6]).unwrap();
        let inputs = Array::from_slice(&x, &[2, 512]).unwrap();
        let got = trellis.products(&experts, &inputs, 3, Dtype::Float32).unwrap();
        assert_eq!(got.shape(), [6, 5]);
        let got = got.to_vec_f32().unwrap();
        for (pair, &expert) in picks.iter().enumerate() {
            for row in 0..5 {
                let w = &weights[(expert as usize * 5 + row) * 512..][..512];
                let x = &x[pair / 3 * 512..][..512];
                let want: f64 = w.iter().zip(x).map(|(&w, &x)| w as f64 * x as f64).sum();
                let size: f64 = w.iter().zip(x).map(|(&w, &x)| (w as f64 * x as f64).abs()).sum();
                let apart = (got[pair * 5 + row] as f64 - want).abs();
                assert!(apart <= 1e-5 * size, "{bits} bits, pair {pair}, row {row}: {apart} of {size}");
            }
        }
        // an input row a pair, in another element type
        let six = Array::from_slice(&[x.as_slice(), &x, &x].concat(), &[6, 512]).unwrap();
        let half = trellis.products(&experts, &six.astype(Dtype::Bfloat16).unwrap(), 1, Dtype::Bfloat16).unwrap();
        assert_eq!((half.shape(), half.dtype()), (vec![6, 5], Some(Dtype::Bfloat16)));
        // inputs that are not a row for every `per` pairs, and picks of another type
        assert!(trellis.products(&experts, &inputs, 2, Dtype::Float32).is_err());
        assert!(trellis.products(&experts, &inputs, 4, Dtype::Float32).is_err());
        let signed = Array::from_slice(&[1i32, 2], &[2]).unwrap();
        assert!(trellis.products(&signed, &inputs, 1, Dtype::Float32).is_err());
    }
}

#[test]
fn matrices_say_whether_they_share_a_rotation() {
    let first = Codes::noise([2, 4, 512], 3, 61);
    let same = Codes { signs: first.signs.clone(), ..Codes::noise([2, 4, 512], 3, 62) };
    let mut flipped = first.signs.clone();
    flipped[7] ^= 1 << 5;
    let other = Codes { signs: flipped, ..Codes::noise([2, 4, 512], 3, 62) };
    let narrower = Codes::noise([2, 4, 256], 3, 63);
    assert!(first.trellis().shares_rotation(&same.trellis()).unwrap());
    assert!(!first.trellis().shares_rotation(&other.trellis()).unwrap());
    assert!(!first.trellis().shares_rotation(&narrower.trellis()).unwrap());
}

#[test]
fn plain_weights_undo_the_rotation() {
    let codes = Codes::noise([2, 4, 512], 3, 77);
    let trellis = codes.trellis();
    let dense = trellis.dense(Dtype::Float32).unwrap();
    assert_eq!(dense.shape(), [2, 4, 512]);
    let (got, want) = (dense.to_vec_f32().unwrap(), codes.plain());
    let worst = got.iter().zip(&want).fold(0f64, |worst, (&a, &b)| worst.max((a as f64 - b).abs()));
    let largest = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    assert!(worst < 1e-5 * largest, "off by {worst} of {largest}");
    // and the layer's own rotation takes them back to what was decoded
    let again = trellis.rotation().apply(&dense).unwrap().to_vec_f32().unwrap();
    let worst = again.iter().zip(codes.decoded()).fold(0f32, |worst, (a, b)| worst.max((a - b).abs()));
    assert!((worst as f64) < 1e-5 * largest, "off by {worst}");
    assert_eq!(trellis.dense(Dtype::Bfloat16).unwrap().dtype(), Some(Dtype::Bfloat16));
}

#[test]
fn arrays_of_another_type_or_shape_are_refused() {
    let codes = Codes::noise([2, 4, 512], 3, 1);
    let make = |change: &dyn Fn(&mut [Array; 4]), bits: i32, shape: &[i32]| {
        let mut arrays = codes.arrays();
        change(&mut arrays);
        let [words, scales, signs, lut] = arrays;
        Trellis::new(words, scales, &signs, lut, bits, shape)
    };
    assert!(make(&|_| (), 3, &[2, 4, 512]).is_ok());
    assert!(make(&|_| (), 4, &[2, 4, 512]).is_err());
    assert!(make(&|_| (), 5, &[2, 4, 512]).is_err());
    assert!(make(&|_| (), 3, &[2, 4, 500]).is_err());
    assert!(make(&|_| (), 3, &[8, 512]).is_err());
    assert!(make(&|a| a[1] = a[1].astype(Dtype::Float32).unwrap(), 3, &[2, 4, 512]).is_err());
    assert!(make(&|a| a[2] = a[2].astype(Dtype::Float32).unwrap(), 3, &[2, 4, 512]).is_err());
    assert!(make(&|a| a[3] = a[3].reshape(&[2, 4096]).unwrap(), 3, &[2, 4, 512]).is_err());
}

const MANIFEST: &str = r#"{
  "format": "mlxrt.trellis", "version": 1, "profile": "row256-v2-l12-le", "requires": [],
  "lut": "shared.trellis_lut", "model_type": "toy", "something_new": 3,
  "tensors": {
    "gate": {"logical_shape": [2, 4, 512], "encoding": "trellis", "bits": 3,
             "words": "mlp.gate_proj.tq_words", "scales": "mlp.gate_proj.tq_scale",
             "rotation": "mlp.gate_up.tq_sign", "source": "experts.gate_up", "source_rows": [0, 4],
             "target": "mlp.gate_proj.weight"},
    "up": {"logical_shape": [2, 4, 512], "encoding": "trellis", "bits": 3,
           "words": "mlp.up_proj.tq_words", "scales": "mlp.up_proj.tq_scale",
           "rotation": "mlp.gate_up.tq_sign", "source": "experts.gate_up", "source_rows": [4, 8],
           "target": "mlp.up_proj.weight"}
  }
}"#;

#[test]
fn a_manifest_of_another_kind_is_refused() {
    let manifest = Manifest::from_json(MANIFEST).unwrap();
    let mut targets: Vec<&str> = manifest.targets().collect();
    targets.sort();
    assert_eq!(targets, ["mlp.gate_proj.weight", "mlp.up_proj.weight"]);
    for (from, to) in [
        ("\"version\": 1", "\"version\": 2"),
        ("mlxrt.trellis", "mlxrt.other"),
        ("row256-v2-l12-le", "row512-v2-l12-le"),
        ("\"requires\": []", "\"requires\": [\"entropy\"]"),
        (
            "\"encoding\": \"trellis\", \"bits\": 3,\n             \"words\"",
            "\"encoding\": \"affine\", \"bits\": 3,\n             \"words\"",
        ),
        (
            "[2, 4, 512], \"encoding\": \"trellis\", \"bits\": 3,\n           ",
            "[2, 4, 500], \"encoding\": \"trellis\", \"bits\": 3,\n           ",
        ),
        ("\"bits\": 3,\n           ", "\"bits\": 5,\n           "),
        ("\"target\": \"mlp.up_proj.weight\"", "\"target\": \"mlp.gate_proj.weight\""),
    ] {
        assert!(MANIFEST.contains(from), "{from}");
        assert!(Manifest::from_json(&MANIFEST.replacen(from, to, 1)).is_err(), "{to} was read");
    }
}

#[test]
fn a_checkpoint_hands_out_the_codes_of_a_declared_layer() {
    let (gate, up) = (Codes::noise([2, 4, 512], 3, 21), Codes::noise([2, 4, 512], 3, 22));
    let [gate_words, gate_scales, signs, lut] = gate.arrays();
    let [up_words, up_scales, ..] = up.arrays();
    let up = Codes { signs: gate.signs.clone(), lut: gate.lut.clone(), ..up };
    let arrays = HashMap::from([
        (String::from("mlp.gate_proj.tq_words"), gate_words),
        (String::from("mlp.gate_proj.tq_scale"), gate_scales),
        (String::from("mlp.up_proj.tq_words"), up_words),
        (String::from("mlp.up_proj.tq_scale"), up_scales),
        (String::from("mlp.gate_up.tq_sign"), signs),
        (String::from("shared.trellis_lut"), lut),
        // the matrix the codes stand for, still beside them
        (String::from("mlp.up_proj.weight"), Array::from_slice(&[0f32; 4], &[4]).unwrap()),
        (String::from("mlp.down_proj.weight"), Array::from_slice(&[0f32; 4], &[4]).unwrap()),
    ]);
    let params = Params::new(arrays).with_trellis(Manifest::from_json(MANIFEST).unwrap());
    let mlp = params.sub("mlp");
    assert!(mlp.sub("down_proj").trellis().unwrap().is_none());
    // the two share the signs and the table
    let first = mlp.sub("gate_proj").trellis().unwrap().unwrap();
    let second = mlp.sub("up_proj").trellis().unwrap().unwrap();
    assert_eq!(first.decode().unwrap().to_vec_f32().unwrap(), gate.decoded());
    assert_eq!(second.decode().unwrap().to_vec_f32().unwrap(), up.decoded());
    assert_eq!(second.bits(), 3);
    assert_eq!(second.shape(), [2, 4, 512]);
    // codes are taken once
    assert!(mlp.sub("gate_proj").trellis().is_err());
    // what is left: the plain matrix nobody declared
    let error = params.sub("mlp").finish().unwrap_err();
    assert!(error.message().contains("1 array was not used: mlp.down_proj.weight"), "{error}");
}
