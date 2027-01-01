//! A checkpoint's arrays as a tree, and a model's arrays as a list with names.
//!
//! [`Params`] is for building a model: the arrays of one or more safetensors files, addressed by
//! dotted path, taken out one by one, with an account at the end of what nobody took.
//! [`Parameters`] is for a model once built: one method that visits every array it holds, from
//! which evaluating them all, listing their names and counting their bytes follow.
//!
//! Neither is a module system. There is no training state and no registry of layers; a model is
//! the engine author's own structs, and these two save writing each array's name twice.
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Display;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::array::Array;
use crate::error::{Error, Result};
use crate::eval::eval_all;
use crate::io::{load_safetensors, read_header, safetensors_files};
use crate::quant::Quantization;
use crate::trellis::{Manifest, Trellis, MANIFEST};

/// What all the views of one checkpoint share.
struct Store {
    arrays: BTreeMap<String, Array>,
    /// The names taken so far, to tell "taken twice" from "never there"
    taken: BTreeSet<String>,
    /// Paths whose arrays are left alone on purpose
    ignored: Vec<String>,
    quantization: QuantizationConfig,
    /// The layers declared rotated, by path, with the block size of their rotation
    rotations: HashMap<String, i32>,
    /// Whether plain matrices of ternary groups are packed as they are taken
    pack_ternary: bool,
    /// The files the arrays were read from, if they were
    files: Vec<PathBuf>,
    /// Of the arrays of `files`, the plain matrices whose first 32 elements are ternary, read from
    /// the files the first time it is asked
    ternary_heads: Option<HashSet<String>>,
    /// The matrices declared stored as trellis codes, if any are
    trellis: Option<Manifest>,
    /// The arrays several of those matrices share (the table, the signs of a rotation), once
    /// the first of them has taken them
    shared: HashMap<String, Array>,
}

/// The arrays of a checkpoint as a tree addressed by dotted path.
///
/// A name such as `model.layers.3.mlp.up_proj.weight` is a path through the tree. [`Params::sub`]
/// gives the part of the tree below a path, [`Params::take`] removes one array and hands it over,
/// and [`Params::finish`] is an error if arrays are left that nobody took. A layer's loader is
/// given its own subtree and asks for `weight`, not for a formatted name; an array that is missing
/// is reported by its full path.
///
/// ```
/// use mlx_rt::{Array, Params};
/// use std::collections::HashMap;
///
/// let mut arrays = HashMap::new();
/// arrays.insert("model.layers.0.norm.weight".to_string(), Array::from_f32(&[1.0, 1.0], &[2]).unwrap());
/// arrays.insert("model.head.weight".to_string(), Array::from_f32(&[1.0, 2.0], &[1, 2]).unwrap());
/// let params = Params::new(arrays);
///
/// let layer = params.sub("model").sub("layers").sub(0);
/// let norm = layer.take("norm.weight").unwrap();
/// assert_eq!(norm.shape(), vec![2]);
/// let missing = layer.take("norm.bias").unwrap_err();
/// assert!(missing.message().contains("model.layers.0.norm.bias"));
/// // model.head.weight is still there
/// assert!(params.finish().unwrap_err().message().contains("model.head.weight"));
/// ```
///
/// Every view made by `sub` reads and takes from the same checkpoint, so the views can be handed
/// to loaders freely and the root still knows at the end what is left. Like the arrays, a `Params`
/// stays on the thread that made it.
///
/// Nothing is read from disk when an array is taken: the values of an array from a file are read
/// when it is first evaluated. What is never taken, or ignored, is never read.
pub struct Params {
    store: Rc<RefCell<Store>>,
    /// The path of this view in the tree; empty for the root
    path: String,
}

/// `parent.child`, where either may be empty.
fn join(parent: &str, child: &str) -> String {
    match (parent.is_empty(), child.is_empty()) {
        (true, _) => child.to_string(),
        (_, true) => parent.to_string(),
        _ => format!("{parent}.{child}"),
    }
}

/// Whether `name` is `path` itself or below it in the tree.
fn is_under(name: &str, path: &str) -> bool {
    path.is_empty() || name == path || (name.starts_with(path) && name.as_bytes()[path.len()] == b'.')
}

/// The names of the arrays in `files` that are matrices of float16, bfloat16 or float32 with a
/// whole number of 32-element groups to a row, and whose first 32 elements hold only `-s`, `0` and
/// `+s`: read from the files, 128 bytes at most for each.
fn ternary_heads(files: &[PathBuf]) -> Result<HashSet<String>> {
    let mut heads = HashSet::new();
    for file in files {
        let header = read_header(file)?;
        for (name, start, end, entry) in &header.arrays {
            let shape: Vec<u64> =
                entry["shape"].as_array().map_or(Vec::new(), |s| s.iter().filter_map(|d| d.as_u64()).collect());
            let size = match entry["dtype"].as_str() {
                Some("F16" | "BF16") => 2,
                Some("F32") => 4,
                _ => continue,
            };
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 || shape[1] % 32 != 0 || end - start < 32 * size {
                continue;
            }
            let mut bytes = vec![0u8; 32 * size as usize];
            header
                .handle
                .read_exact_at(&mut bytes, *start)
                .map_err(|e| Error::new(format!("{}: {e}", file.display())))?;
            let values: Vec<f32> = match entry["dtype"].as_str() {
                Some("F32") => bytes.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
                Some("BF16") => {
                    bytes.chunks(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect()
                }
                _ => bytes.chunks(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
            };
            let largest = values.iter().fold(0f32, |m, v| m.max(v.abs()));
            if values.iter().all(|v| *v == 0.0 || v.abs() == largest) {
                heads.insert(name.clone());
            }
        }
    }
    Ok(heads)
}

/// A float16 number's value, exactly.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let fraction = (bits & 0x3ff) as f32;
    sign * match exponent {
        0 => fraction * 2f32.powi(-24),
        31 if fraction == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + fraction / 1024.0) * 2f32.powi(exponent - 15),
    }
}

impl Params {
    /// A tree over arrays by name, as [`load_safetensors`] returns them. No quantization is
    /// declared; see [`Params::with_quantization`].
    pub fn new(arrays: HashMap<String, Array>) -> Params {
        let store = Store {
            arrays: arrays.into_iter().collect(),
            taken: BTreeSet::new(),
            ignored: Vec::new(),
            quantization: QuantizationConfig::none(),
            rotations: HashMap::new(),
            pack_ternary: false,
            files: Vec::new(),
            ternary_heads: None,
            trellis: None,
            shared: HashMap::new(),
        };
        Params { store: Rc::new(RefCell::new(store)), path: String::new() }
    }

    /// The arrays of several safetensors files as one tree. A name that is in two of the files is
    /// an error.
    pub fn load<P: AsRef<Path>>(files: &[P]) -> Result<Params> {
        let mut arrays: HashMap<String, Array> = HashMap::new();
        for file in files {
            let file = file.as_ref();
            for (name, array) in load_safetensors(file)?.0 {
                if arrays.insert(name.clone(), array).is_some() {
                    return Err(Error::new(format!("{name} is in {} and in a file read before it", file.display())));
                }
            }
        }
        let params = Params::new(arrays);
        params.store.borrow_mut().files = files.iter().map(|file| file.as_ref().to_path_buf()).collect();
        Ok(params)
    }

    /// The checkpoint of a model directory: every `.safetensors` file in it, the quantization
    /// that its `config.json` declares, if there is such a file (see
    /// [`QuantizationConfig::from_config_json`]), and the matrices its `mlxrt_quant.json` declares
    /// stored as trellis codes, if there is such a file ([`Params::with_trellis`]). A directory
    /// without a `.safetensors` file is an error.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Params> {
        let dir = dir.as_ref();
        let files = safetensors_files(dir)?;
        let mut params = Params::load(&files)?;
        let manifest = dir.join(MANIFEST);
        if manifest.exists() {
            let text =
                std::fs::read_to_string(&manifest).map_err(|e| Error::new(format!("{}: {e}", manifest.display())))?;
            params = params.with_trellis(Manifest::from_json(&text)?);
        }
        let config = dir.join("config.json");
        if !config.exists() {
            return Ok(params);
        }
        let text = std::fs::read_to_string(&config).map_err(|e| Error::new(format!("{}: {e}", config.display())))?;
        Ok(params.with_quantization(QuantizationConfig::from_config_json(&text)?))
    }

    /// Declares how the quantized layers of this checkpoint are packed. It holds for every view
    /// of the checkpoint, those made before included.
    pub fn with_quantization(self, quantization: QuantizationConfig) -> Params {
        self.store.borrow_mut().quantization = quantization;
        self
    }

    /// Declares that the layer at `path` (from the root) has a blockwise Hadamard rotation of
    /// `block` elements folded into its matrix ([`Rotation`](crate::Rotation)), with the
    /// rotation's signs, if it has any, as the layer's `signs` array.
    /// [`Linear::load`](crate::Linear::load) and [`Embedding::load`](crate::Embedding::load) of
    /// that path read it. Holds for every view of the checkpoint.
    pub fn with_rotation(self, path: &str, block: i32) -> Params {
        self.store.borrow_mut().rotations.insert(path.to_string(), block);
        self
    }

    /// Asks [`Linear::load`](crate::Linear::load) and [`Embedding::load`](crate::Embedding::load)
    /// to pack a plain matrix whose groups along a row hold only `-s`, `0` and `+s` (a ternary
    /// layer stored unpacked) as [`pack_ternary`](crate::pack_ternary) does: exactly, in 2 bits an
    /// element and a scale and a bias a group. Off by default. For arrays read from files
    /// ([`Params::load`], [`Params::from_dir`]), the first 32 elements of every plain matrix are
    /// read from its file, a few bytes each, the first time a layer is loaded: a matrix that is
    /// not ternary there is left as it is, and is read when it is first used, as without this.
    /// An array given in memory ([`Params::new`]) is looked at on the GPU, which reads it whole.
    pub fn with_ternary_packing(self, pack: bool) -> Params {
        self.store.borrow_mut().pack_ternary = pack;
        self
    }

    /// Declares the matrices of this checkpoint that are stored as trellis codes
    /// ([`trellis`](crate::trellis)). Holds for every view of the checkpoint.
    pub fn with_trellis(self, manifest: Manifest) -> Params {
        self.store.borrow_mut().trellis = Some(manifest);
        self
    }

    /// The codes of the matrix of the layer at this view's path, its `weight`, if the checkpoint
    /// declares it stored as trellis codes: the arrays the manifest names for it are taken, the
    /// table and the signs of a rotation, which several matrices share, by each of them. A plain
    /// `weight` beside the codes is left alone ([`Params::ignore`]). `None` for a layer that is
    /// not declared; an error if a declared array is not there or is not of the type and shape
    /// the manifest gives.
    pub fn trellis(&self) -> Result<Option<Trellis>> {
        let target = join(&self.path, "weight");
        let mut store = self.store.borrow_mut();
        let Some((names, bits, shape)) = store.trellis.as_ref().and_then(|manifest| manifest.arrays(&target)) else {
            return Ok(None);
        };
        let (names, shape) = (names.map(String::from), shape.to_vec());
        let mut take = |name: &String, shared: bool| -> Result<Array> {
            if let Some(array) = store.shared.get(name) {
                return Ok(array.clone());
            }
            let array = store.arrays.remove(name).ok_or_else(|| {
                Error::new(format!("the checkpoint has no array named {name}, which {target} is stored in"))
            })?;
            store.taken.insert(name.clone());
            if shared {
                store.shared.insert(name.clone(), array.clone());
            }
            Ok(array)
        };
        let [words, scales, signs, lut] = &names;
        let codes = Trellis::new(
            take(words, false)?,
            take(scales, false)?,
            &take(signs, true)?,
            take(lut, true)?,
            bits,
            &shape,
        )?;
        store.ignored.push(target);
        Ok(Some(codes))
    }

    /// The block size of the rotation declared for the layer at this view's path, if any.
    pub fn declared_rotation(&self) -> Option<i32> {
        self.store.borrow().rotations.get(&self.path).copied()
    }

    /// Whether plain ternary matrices are packed as they are taken
    /// ([`Params::with_ternary_packing`]).
    pub fn packs_ternary(&self) -> bool {
        self.store.borrow().pack_ternary
    }

    /// Whether the plain matrix `name`, relative to this view, may be of ternary groups: for an
    /// array read from a file, whether its first 32 elements there are (the files' headers and
    /// those elements are read the first time this is asked); for any other, `true`.
    pub(crate) fn may_be_ternary(&self, name: &str) -> Result<bool> {
        let full = join(&self.path, name);
        let mut store = self.store.borrow_mut();
        if store.files.is_empty() {
            return Ok(true);
        }
        if store.ternary_heads.is_none() {
            store.ternary_heads = Some(ternary_heads(&store.files)?);
        }
        Ok(store.ternary_heads.as_ref().is_some_and(|heads| heads.contains(&full)))
    }

    /// The part of the tree below `name`, which is a path relative to this view: `sub("mlp")`,
    /// `sub("model.layers")`, `sub(3)`. No check is made that anything is there; taking from an
    /// empty subtree is what fails, with the full path.
    pub fn sub(&self, name: impl Display) -> Params {
        Params { store: Rc::clone(&self.store), path: join(&self.path, &name.to_string()) }
    }

    /// The path of this view from the root of the checkpoint; empty for the root.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Whether an array of this name, relative to this view, is there to be taken.
    pub fn contains(&self, name: &str) -> bool {
        self.store.borrow().arrays.contains_key(&join(&self.path, name))
    }

    /// Removes the array of this name, relative to this view, and returns it. The error for a
    /// name that is not there gives the full path, and says so if the array was taken before.
    pub fn take(&self, name: &str) -> Result<Array> {
        let full = join(&self.path, name);
        let mut store = self.store.borrow_mut();
        match store.arrays.remove(&full) {
            Some(array) => {
                store.taken.insert(full);
                Ok(array)
            }
            None if store.taken.contains(&full) => Err(Error::new(format!("{full} was already taken"))),
            None => Err(Error::new(format!("the checkpoint has no array named {full}"))),
        }
    }

    /// [`Params::take`] for an array a layer may or may not have, such as a bias vector.
    pub fn take_optional(&self, name: &str) -> Option<Array> {
        let full = join(&self.path, name);
        let mut store = self.store.borrow_mut();
        let array = store.arrays.remove(&full)?;
        store.taken.insert(full);
        Some(array)
    }

    /// Declares that the arrays at and below `name`, relative to this view, are left alone on
    /// purpose, such as a vision tower a text model does not use. [`Params::finish`] does not
    /// report them. They can still be taken.
    pub fn ignore(&self, name: &str) {
        self.store.borrow_mut().ignored.push(join(&self.path, name));
    }

    /// The full names of the arrays at and below this view that have not been taken, in order,
    /// the ignored ones included.
    pub fn names(&self) -> Vec<String> {
        self.store.borrow().arrays.keys().filter(|name| is_under(name, &self.path)).cloned().collect()
    }

    /// How the config declares the layer at this view's path to be packed: its own entry if it has
    /// one, the checkpoint's default otherwise, `None` if the config declares no quantization. An
    /// error if the entry asks for something this library does not read.
    pub fn quantization(&self) -> Result<Option<Quantization>> {
        self.store.borrow().quantization.for_path(&self.path)
    }

    /// [`Params::quantization`] with what else the config declares for the layer.
    pub(crate) fn declared(&self) -> Result<Option<Declared>> {
        self.store.borrow().quantization.declared_for(&self.path)
    }

    /// Ends the loading of this view's part of the tree: an error that lists the arrays at and
    /// below it that were neither taken nor ignored. A weight the model's code misnames, or one
    /// the code does not know about, fails here by name instead of being silently left out.
    pub fn finish(self) -> Result<()> {
        let store = self.store.borrow();
        let left: Vec<&String> = store
            .arrays
            .keys()
            .filter(|name| is_under(name, &self.path))
            .filter(|name| !store.ignored.iter().any(|ignored| is_under(name, ignored)))
            .collect();
        if left.is_empty() {
            return Ok(());
        }
        const SHOWN: usize = 20;
        let mut listed = left.iter().take(SHOWN).map(|name| name.as_str()).collect::<Vec<_>>().join(", ");
        if left.len() > SHOWN {
            listed.push_str(&format!(" and {} more", left.len() - SHOWN));
        }
        let (count, were) = (left.len(), if left.len() == 1 { "array was" } else { "arrays were" });
        Err(Error::new(format!("{count} {were} not used: {listed}")))
    }
}

impl std::fmt::Debug for Params {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Params({:?}, {} arrays left)", self.path, self.names().len())
    }
}

/// What a config declares for a layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Declared {
    pub(crate) scheme: Quantization,
    /// The layer has a `global_scale` array as well: one scale for each matrix of a stack
    pub(crate) global_scale: bool,
}

impl From<Quantization> for Declared {
    fn from(scheme: Quantization) -> Declared {
        Declared { scheme, global_scale: false }
    }
}

/// One entry of a [`QuantizationConfig`]: what it declares, or why the entry cannot be used.
type Entry = std::result::Result<Declared, String>;

/// How the quantized layers of a checkpoint are packed: a default and the layers that differ
/// from it, by path.
///
/// This is the `quantization` entry of the `config.json` that mlx-lm writes
/// (`mlx_lm/utils.py`, `quantize_model` and `load_model`, version 0.32.2; MIT license, Copyright
/// Apple Inc., https://github.com/ml-explore/mlx-lm):
///
/// ```json
/// "quantization": {
///     "group_size": 64, "bits": 4, "mode": "affine",
///     "model.layers.0.mlp.down_proj": { "group_size": 64, "bits": 8 }
/// }
/// ```
///
/// The numbers at the top are the default; every other key is the path of a layer with an entry
/// of its own, as a mixed-precision conversion writes them. Some conversions (earlier versions of
/// mlx-lm's mixed-precision and AWQ conversions) write `true` or `false` for a path instead: `true`
/// is the default, and `false` declares that the layer is not quantized, so that the default does
/// not apply to it. `mode` is `affine` when absent. A
/// group size or bit width that is absent is the mode's own, as in MLX's `nn.quantize`: 64 and 4
/// for `affine`, 32 and 4 for `mxfp4`, 32 and 8 for `mxfp8`, 16 and 4 for `nvfp4`.
///
/// Whether a layer is quantized at all is not decided here but by the checkpoint: a layer with a
/// `scales` array is, as in mlx-lm. The config only says how.
///
/// Not read, and an error when a layer that would need it is loaded, rather than at parse time
/// (the layer may be in a part of the checkpoint the model ignores): a mode other than the four
/// above; `mxfp4`, `mxfp8` or `nvfp4` with a group size or bit width other than their own;
/// `global_scale` with a mode other than `nvfp4`; `quantize_input` on a layer, or
/// `quantize_activations` at the top of the config (layers that quantize their input as well).
///
/// `global_scale` on an `nvfp4` entry declares that the layer was packed with one scale for each
/// of its matrices beside the scales of their groups, kept in a `global_scale` array of the
/// layer: a stack of experts has them ([`SwitchLinear::load`](crate::moe::SwitchLinear::load)
/// reads the array); for a dense layer it is an error.
/// The older `quantization_config` entry of checkpoints not written by MLX tools (AWQ, bitnet,
/// compressed-tensors), which mlx-lm converts while loading, is not read either: such a
/// checkpoint declares no quantization here, and loading a layer of it that has `scales` fails.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct QuantizationConfig {
    default: Option<Entry>,
    layers: HashMap<String, Entry>,
    /// The paths the config declares not quantized
    plain: BTreeSet<String>,
}

impl QuantizationConfig {
    /// No quantization declared: a checkpoint of plain weights.
    pub fn none() -> QuantizationConfig {
        QuantizationConfig::default()
    }

    /// Every quantized layer packed the same way.
    pub fn uniform(scheme: Quantization) -> QuantizationConfig {
        QuantizationConfig { default: Some(Ok(scheme.into())), ..QuantizationConfig::default() }
    }

    /// Gives the layer at `path`, a full path from the root of the checkpoint, a scheme of its
    /// own.
    pub fn with_layer(mut self, path: &str, scheme: Quantization) -> QuantizationConfig {
        self.plain.remove(path);
        self.layers.insert(path.to_string(), Ok(scheme.into()));
        self
    }

    /// Reads the `quantization` entry from the text of a `config.json`. A config without the
    /// entry declares no quantization.
    pub fn from_config_json(text: &str) -> Result<QuantizationConfig> {
        let root: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::new(format!("config.json: {e}")))?;
        let entry = match root.get("quantization") {
            None | Some(serde_json::Value::Null) => return Ok(QuantizationConfig::none()),
            Some(serde_json::Value::Object(entry)) => entry,
            Some(other) => return Err(Error::new(format!("config.json: quantization is {other}, not an object"))),
        };
        let mut default = read_entry(entry)?;
        let mut layers = HashMap::new();
        let mut plain = BTreeSet::new();
        for (key, value) in entry {
            if ENTRY_KEYS.contains(&key.as_str()) {
                continue;
            }
            let layer = match value {
                serde_json::Value::Object(layer) => layer,
                // the layer's own answer to "is it quantized": yes, as the default says, or no
                serde_json::Value::Bool(true) => continue,
                serde_json::Value::Bool(false) => {
                    plain.insert(key.clone());
                    continue;
                }
                _ => {
                    return Err(Error::new(format!(
                        "config.json: quantization.{key} is {value}, not the entry of a layer"
                    )))
                }
            };
            let scheme =
                read_entry(layer).map_err(|e| Error::new(format!("{} (in the entry of {key})", e.message())))?;
            layers.insert(key.clone(), scheme);
        }
        if root.get("quantize_activations").and_then(|v| v.as_bool()).unwrap_or(false) {
            let why = Err(String::from("quantize_activations is set: layers that quantize their input are not read"));
            default = why.clone();
            layers.values_mut().for_each(|scheme| *scheme = why.clone());
        }
        Ok(QuantizationConfig { default: Some(default), layers, plain })
    }

    /// The scheme of the layer at `path`: its own entry, or the default, or `None` when no
    /// quantization is declared, for the checkpoint or (with `false` as its entry) for this
    /// layer. An error if the entry that applies is one this library does not read.
    pub fn for_path(&self, path: &str) -> Result<Option<Quantization>> {
        Ok(self.declared_for(path)?.map(|declared| declared.scheme))
    }

    /// [`QuantizationConfig::for_path`] with what else the entry declares.
    pub(crate) fn declared_for(&self, path: &str) -> Result<Option<Declared>> {
        if self.plain.contains(path) {
            return Ok(None);
        }
        match self.layers.get(path).or(self.default.as_ref()) {
            None => Ok(None),
            Some(Ok(declared)) => Ok(Some(*declared)),
            Some(Err(why)) => Err(Error::new(format!("the quantization of {path}: {why}"))),
        }
    }
}

/// The keys of an entry that describe a scheme; any other key at the top is a layer's path.
const ENTRY_KEYS: [&str; 5] = ["group_size", "bits", "mode", "global_scale", "quantize_input"];

/// One entry, at the top or of a layer. `Err` is a config that is malformed; `Ok(Err(..))` one
/// that is well formed and asks for what is not read here.
fn read_entry(entry: &serde_json::Map<String, serde_json::Value>) -> Result<Entry> {
    let number = |key: &str| -> Result<Option<i32>> {
        match entry.get(key) {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(value) => match value.as_i64().and_then(|n| i32::try_from(n).ok()) {
                Some(n) if n > 0 => Ok(Some(n)),
                _ => Err(Error::new(format!("config.json: quantization {key} is {value}, not a positive integer"))),
            },
        }
    };
    let flag = |key: &str| entry.get(key).is_some_and(|value| value.as_bool() != Some(false) && !value.is_null());
    let (group_size, bits) = (number("group_size")?, number("bits")?);
    let mode = match entry.get("mode") {
        None | Some(serde_json::Value::Null) => "affine",
        Some(serde_json::Value::String(mode)) => mode.as_str(),
        Some(other) => return Err(Error::new(format!("config.json: quantization mode is {other}, not a name"))),
    };
    let global_scale = flag("global_scale");
    if global_scale && mode != "nvfp4" {
        return Ok(Err(format!("global_scale is set with mode {mode}, and only nvfp4 has a scale for a whole matrix")));
    }
    if flag("quantize_input") {
        return Ok(Err(String::from("quantize_input is set, and layers that quantize their input are not read")));
    }
    // the float formats have one group size and bit width each
    let fixed = |scheme: Quantization| -> std::result::Result<Quantization, String> {
        let (own_group, own_bits) = (scheme.group_size(), scheme.bits());
        if group_size.unwrap_or(own_group) != own_group || bits.unwrap_or(own_bits) != own_bits {
            return Err(format!(
                "mode {mode} with group size {} and {} bits; it has group size {own_group} and {own_bits} bits",
                group_size.unwrap_or(own_group),
                bits.unwrap_or(own_bits)
            ));
        }
        Ok(scheme)
    };
    let scheme = match mode {
        "affine" => Ok(Quantization::Affine { group_size: group_size.unwrap_or(64), bits: bits.unwrap_or(4) }),
        "mxfp4" => fixed(Quantization::Mxfp4),
        "mxfp8" => fixed(Quantization::Mxfp8),
        "nvfp4" => fixed(Quantization::Nvfp4),
        other => Err(format!("mode {other:?} is not one of affine, mxfp4, mxfp8, nvfp4")),
    };
    Ok(scheme.map(|scheme| Declared { scheme, global_scale }))
}

/// What holds arrays and can show each of them with its name.
///
/// The one method to write is [`Parameters::parameters`]; the rest comes from it. A model's
/// struct lists its fields once, each with the name it has in the checkpoint:
///
/// ```
/// use mlx_rt::{Array, Linear, Parameters};
///
/// struct Block {
///     norm: Array,
///     proj: Linear,
///     /// only some blocks have one
///     gate: Option<Linear>,
/// }
///
/// impl Parameters for Block {
///     fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
///         self.norm.parameters_under("norm.weight", visit);
///         self.proj.parameters_under("proj", visit);
///         self.gate.parameters_under("gate", visit);
///     }
/// }
///
/// let weight = Array::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
/// let norm = Array::from_f32(&[1.0, 1.0], &[2]).unwrap();
/// let block = Block { norm, proj: Linear::new(weight, None), gate: None };
/// assert_eq!(block.names(), ["norm.weight", "proj.weight"]);
/// assert_eq!(block.bytes(), 2 * 4 + 4 * 4);
/// block.eval().unwrap();
/// ```
///
/// It is implemented for [`Array`] (one array with an empty name), for `Option`, `Box`, slices,
/// arrays and `Vec` of anything that implements it (the elements of a list are named by their
/// index), and for this library's [`Linear`](crate::Linear) and [`Embedding`](crate::Embedding).
/// Despite the name it serves anything that holds arrays, a KV cache as much as weights.
pub trait Parameters {
    /// Calls `visit` once for every array this value holds, with the array's name relative to the
    /// value. The order is the same on every call.
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array));

    /// [`Parameters::parameters`] with `name` put in front of every name: how a struct passes the
    /// visit on to a field.
    fn parameters_under<'a>(&'a self, name: &str, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.parameters(&mut |inner, array| visit(&join(name, inner), array));
    }

    /// Every array, in the order of the visit.
    fn arrays(&self) -> Vec<&Array> {
        let mut out = Vec::new();
        self.parameters(&mut |_, array| out.push(array));
        out
    }

    /// Every array's name, in the order of the visit.
    fn names(&self) -> Vec<String> {
        let mut out = Vec::new();
        self.parameters(&mut |name, _| out.push(name.to_string()));
        out
    }

    /// Runs the computation behind every array in one pass and waits for it. For a model just
    /// built from a checkpoint this is what reads the weights from disk.
    fn eval(&self) -> Result<()> {
        eval_all(&self.arrays())
    }

    /// The size of the arrays' values together, in bytes. An array that is held twice is counted
    /// twice.
    fn bytes(&self) -> usize {
        let mut total = 0;
        self.parameters(&mut |_, array| total += array.len() * array.dtype().map_or(0, |dtype| dtype.size()));
        total
    }
}

impl Parameters for Array {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        visit("", self);
    }
}

impl<T: Parameters> Parameters for Option<T> {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        if let Some(inner) = self {
            inner.parameters(visit);
        }
    }
}

impl<T: Parameters + ?Sized> Parameters for Box<T> {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        (**self).parameters(visit);
    }
}

impl<T: Parameters> Parameters for [T] {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        for (index, item) in self.iter().enumerate() {
            item.parameters_under(&index.to_string(), visit);
        }
    }
}

impl<T: Parameters, const N: usize> Parameters for [T; N] {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.as_slice().parameters(visit);
    }
}

impl<T: Parameters> Parameters for Vec<T> {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.as_slice().parameters(visit);
    }
}
