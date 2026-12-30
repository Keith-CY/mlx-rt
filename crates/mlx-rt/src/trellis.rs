//! Matrices stored as trellis codes: the format `mlxrt.trellis`, version 1, profile
//! `row256-v2-l12-le`.
//!
//! A matrix `[rows, cols]`, or a stack of them `[experts, rows, cols]`, is stored row by row in
//! tiles of 256 weights along the input axis, in a rotated basis: every row is `w R` for the
//! rotation `R` of the layer's input ([`Rotation`] in blocks of 256 with signs), so the layer
//! computes `(w R)(R x)`. A tile is 128 steps of 2 weights. Its code is `128 * 2 * bits` bits
//! for `bits` of 2, 3 or 4 a weight, stored as `8 * bits` little-endian uint32 words; the state of
//! step `t` is the 12 bits of the code from bit `t * 2 * bits` on, a window past the end of the
//! code going on at its start, and the weights `2t` and `2t + 1` are the tile's scale (float16)
//! times the two values the shared table (float16, `[4096, 2]`) has for that state. Any window of
//! a code can be read without the steps before it.
//!
//! A checkpoint's `mlxrt_quant.json` ([`Manifest`]) names the matrices stored this way and the
//! arrays of each: the words `[.., rows, cols / 256, 8 * bits]`, the scales `[.., rows, cols /
//! 256]`, the signs of the rotation as bits, `[cols / 32]` uint32 (bit `c % 32` of word `c / 32`
//! set for a channel whose sign is -1), and the table. [`Params::from_dir`](crate::Params) reads
//! it, and [`Params::trellis`](crate::Params::trellis) gives the codes of a layer's matrix.
//!
//! What is here decodes matrices to plain weights: a whole one in the basis of the layer's input
//! ([`Trellis::dense`]), the reference the format is defined by, at the matrix's full size in
//! memory; or the experts a pass picks, in the rotated basis ([`Trellis::picked`] and
//! [`Trellis::decode`]), with the codes alone kept in memory. A product computed from the codes
//! without decoding them first is not here yet.
use std::collections::HashMap;

use serde_json::Value;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::params::Parameters;
use crate::rotation::Rotation;

/// The name of the manifest in a checkpoint's directory.
pub const MANIFEST: &str = "mlxrt_quant.json";
const FORMAT: &str = "mlxrt.trellis";
const VERSION: u64 = 1;
const PROFILE: &str = "row256-v2-l12-le";

/// The weights of a tile, and the block of the rotation.
const TILE: i32 = 256;
const STEPS: i32 = TILE / 2;
/// The bits of a state, and the states of the table.
const WINDOW: u32 = 12;
const STATES: i32 = 1 << WINDOW;

/// The arrays of one matrix, by their names in the checkpoint.
#[derive(Clone, Debug)]
struct Entry {
    shape: Vec<i32>,
    bits: i32,
    words: String,
    scales: String,
    rotation: String,
}

/// What a checkpoint's `mlxrt_quant.json` declares: the matrices stored as trellis codes, by the
/// name each has in the model (`….weight`), and the shared table.
#[derive(Clone, Debug)]
pub struct Manifest {
    lut: String,
    tensors: HashMap<String, Entry>,
}

impl Manifest {
    /// The manifest of this text. A manifest of another format, version or profile, one that
    /// requires a feature (`requires`: none is known here), or a matrix in another encoding is
    /// an error; keys that are not known are passed over.
    pub fn from_json(text: &str) -> Result<Manifest> {
        let bad = |what: String| Error::new(format!("{MANIFEST}: {what}"));
        let root: Value = serde_json::from_str(text).map_err(|e| bad(e.to_string()))?;
        if root["format"].as_str() != Some(FORMAT) {
            return Err(bad(format!("the format is {}, not {FORMAT:?}", root["format"])));
        }
        if root["version"].as_u64() != Some(VERSION) {
            return Err(bad(format!("version {} is not read, only {VERSION}", root["version"])));
        }
        if root["profile"].as_str() != Some(PROFILE) {
            return Err(bad(format!("the profile is {}, not {PROFILE:?}", root["profile"])));
        }
        match &root["requires"] {
            Value::Null => {}
            Value::Array(features) if features.is_empty() => {}
            features => return Err(bad(format!("it requires {features}, which is not known here"))),
        }
        let lut = root["lut"].as_str().ok_or_else(|| bad(String::from("no lut")))?.to_string();
        let listed = root["tensors"].as_object().ok_or_else(|| bad(String::from("no tensors")))?;
        let mut tensors = HashMap::new();
        for (id, entry) in listed {
            let bad = |what: String| bad(format!("{id}: {what}"));
            let name = |key: &str| entry[key].as_str().map(String::from).ok_or_else(|| bad(format!("no {key}")));
            if entry["encoding"].as_str() != Some("trellis") {
                return Err(bad(format!("the encoding is {}, not \"trellis\"", entry["encoding"])));
            }
            let bits = entry["bits"].as_u64().filter(|bits| (2..=4).contains(bits));
            let bits = bits.ok_or_else(|| bad(format!("{} bits a weight, not 2, 3 or 4", entry["bits"])))? as i32;
            let shape: Option<Vec<i32>> = entry["logical_shape"].as_array().and_then(|shape| {
                shape.iter().map(|n| n.as_u64().and_then(|n| i32::try_from(n).ok()).filter(|&n| n > 0)).collect()
            });
            let shape = shape.filter(|shape| matches!(shape.len(), 2 | 3) && shape[shape.len() - 1] % TILE == 0);
            let shape = shape.ok_or_else(|| {
                bad(format!(
                    "the shape {} is not [rows, cols] or [experts, rows, cols] with whole tiles of {TILE}",
                    entry["logical_shape"]
                ))
            })?;
            let entry =
                Entry { shape, bits, words: name("words")?, scales: name("scales")?, rotation: name("rotation")? };
            if tensors.insert(name("target")?, entry).is_some() {
                return Err(bad(format!("a second matrix for {}", name("target")?)));
            }
        }
        Ok(Manifest { lut, tensors })
    }

    /// The names of the matrices it declares, as the model names them.
    pub fn targets(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// The names of the arrays of the matrix `target` (words, scales, signs) and of the table,
    /// with the bits a weight and the matrix's shape, if it is declared.
    pub(crate) fn arrays(&self, target: &str) -> Option<([&str; 4], i32, &[i32])> {
        let entry = self.tensors.get(target)?;
        Some(([&entry.words, &entry.scales, &entry.rotation, &self.lut], entry.bits, &entry.shape))
    }
}

/// A matrix, or a stack of matrices, in trellis codes.
///
/// A clone is another handle to the same arrays.
#[derive(Clone)]
pub struct Trellis {
    words: Array,
    scales: Array,
    lut: Array,
    rotation: Rotation,
    bits: i32,
    shape: Vec<i32>,
}

impl Trellis {
    /// The codes of a matrix of `shape`, `[rows, cols]` or `[experts, rows, cols]`, at `bits` bits
    /// a weight: `words`, uint32 `[.., rows, cols / 256, 8 * bits]`; `scales`, float16 `[.., rows,
    /// cols / 256]`; `signs`, the rotation's signs as bits, uint32 `[cols / 32]`; `lut`, the
    /// table, float16 `[4096, 2]`. Checked by their types and shapes; no value is read.
    pub fn new(words: Array, scales: Array, signs: &Array, lut: Array, bits: i32, shape: &[i32]) -> Result<Trellis> {
        if !(2..=4).contains(&bits) {
            return Err(Error::new(format!("trellis codes of {bits} bits a weight, not 2, 3 or 4")));
        }
        let Some((&cols, outer)) =
            shape.split_last().filter(|(cols, outer)| matches!(outer.len(), 1 | 2) && *cols % TILE == 0)
        else {
            return Err(Error::new(format!(
                "trellis codes of shape {shape:?}, not [rows, cols] or [experts, rows, cols] with whole tiles of {TILE}"
            )));
        };
        let held = |what: &str, array: &Array, dtype: Dtype, shape: &[i32]| match array.dtype() == Some(dtype)
            && array.shape() == shape
        {
            true => Ok(()),
            false => Err(Error::new(format!(
                "the {what} of trellis codes are {:?} of shape {:?}, not {dtype:?} of shape {shape:?}",
                array.dtype(),
                array.shape()
            ))),
        };
        let tiled = [outer, &[cols / TILE]].concat();
        held("words", &words, Dtype::Uint32, &[tiled.as_slice(), &[8 * bits]].concat())?;
        held("scales", &scales, Dtype::Float16, &tiled)?;
        held("signs", signs, Dtype::Uint32, &[cols / 32])?;
        held("table", &lut, Dtype::Float16, &[STATES, 2])?;
        // bit `c % 32` of word `c / 32`, as +1 or -1
        let channels: Vec<u32> = (0..cols as u32).collect();
        let word: Vec<u32> = channels.iter().map(|c| c / 32).collect();
        let place: Vec<u32> = channels.iter().map(|c| c % 32).collect();
        let bit = signs
            .take(&Array::from_slice(&word, &[cols])?, 0)?
            .right_shift(&Array::from_slice(&place, &[cols])?)?
            .bitwise_and(&Array::scalar(1u32)?)?
            .astype(Dtype::Float32)?;
        let signs = Array::scalar(1.0f32)?.sub(&bit.mul(&Array::scalar(2.0f32)?)?)?;
        let rotation = Rotation::hadamard(TILE, Some(signs))?;
        Ok(Trellis { words, scales, lut, rotation, bits, shape: shape.to_vec() })
    }

    /// The shape of the matrix: `[rows, cols]` or `[experts, rows, cols]`.
    pub fn shape(&self) -> &[i32] {
        &self.shape
    }

    /// The bits a weight.
    pub fn bits(&self) -> i32 {
        self.bits
    }

    /// The rotation of the layer's input the rows are stored in.
    pub fn rotation(&self) -> &Rotation {
        &self.rotation
    }

    /// The codes of the experts `experts` (uint32, `[n]`) of a stack, in that order: a stack
    /// `[n, rows, cols]` with the same rotation.
    pub fn picked(&self, experts: &Array) -> Result<Trellis> {
        if self.shape.len() != 3 || experts.ndim() != 1 {
            return Err(Error::new(format!(
                "experts {:?} picked from trellis codes of shape {:?}",
                experts.shape(),
                self.shape
            )));
        }
        Ok(Trellis {
            words: self.words.take(experts, 0)?,
            scales: self.scales.take(experts, 0)?,
            lut: self.lut.clone(),
            rotation: self.rotation.clone(),
            bits: self.bits,
            shape: vec![experts.shape()[0], self.shape[1], self.shape[2]],
        })
    }

    /// The matrix in the rotated basis, float32: every weight the float32 product of its tile's
    /// scale and its value of the table, as the format defines it.
    pub fn decode(&self) -> Result<Array> {
        // The state of step t: 12 bits from bit t * 2 * bits of the tile's words on, around the
        // ring. They are in the word the bit is in and, past its end, in the next one.
        let count = 8 * self.bits as u32;
        let offsets: Vec<u32> = (0..STEPS as u32).map(|step| step * 2 * self.bits as u32).collect();
        let pick = |of: &dyn Fn(u32) -> u32| -> Result<Array> {
            Array::from_slice(&offsets.iter().map(|&offset| of(offset)).collect::<Vec<u32>>(), &[STEPS])
        };
        let low = self.words.take(&pick(&|offset| offset / 32)?, -1)?.right_shift(&pick(&|offset| offset % 32)?)?;
        // shifted left by 32 less the offset in the word, in two shifts, each below 32
        let high = self
            .words
            .take(&pick(&|offset| (offset / 32 + 1) % count)?, -1)?
            .left_shift(&pick(&|offset| 31 - offset % 32)?)?
            .left_shift(&Array::scalar(1u32)?)?;
        let states = low.bitwise_or(&high)?.bitwise_and(&Array::scalar((1u32 << WINDOW) - 1)?)?;
        let pairs = self.lut.astype(Dtype::Float32)?.take(&states, 0)?;
        let tiled = self.scales.shape();
        let weights = pairs
            .reshape(&[tiled.as_slice(), &[TILE]].concat())?
            .mul(&self.scales.astype(Dtype::Float32)?.expand_dims(-1)?)?;
        weights.reshape(&self.shape)
    }

    /// The matrix as plain weights of the element type `dtype`, in the basis of the layer's
    /// input: [`Trellis::decode`] with the rotation undone, every row `(w R) R^-1`, in float32
    /// and then rounded to `dtype`. A layer with these weights computes what the codes say
    /// without rotating its input.
    pub fn dense(&self, dtype: Dtype) -> Result<Array> {
        self.rotation.invert(&self.decode()?)?.astype(dtype)
    }
}

/// The words and the scales; the table and the signs, which matrices share, are not visited.
impl Parameters for Trellis {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        visit("tq_words", &self.words);
        visit("tq_scale", &self.scales);
    }
}

impl std::fmt::Debug for Trellis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Trellis({:?}, {} bits)", self.shape, self.bits)
    }
}
