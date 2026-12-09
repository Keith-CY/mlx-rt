//! Low-rank adapters (LoRA, DoRA) beside a model's weights, a different one for every row of a
//! batch.
//!
//! An adapter adds a product of two small matrices to the output of some of a model's linear
//! layers: `y = W x + scale * B (A x)`. Here the adapters stay apart from the weights. A model is
//! loaded once; adapters are loaded beside it into an [`AdapterSet`], and every row of a forward
//! pass says which adapter it uses, or none. One pass computes `W x` for all rows together and
//! the low-rank part for the rows that have an adapter, each with its own matrices, picked out of
//! a stack by index ([`gather_mm`]): nothing is merged into the weights, and there is no pass per
//! adapter.
//!
//! - [`Adapter`]: the arrays of one adapter by the path of the layer they belong to, read from a
//!   directory as mlx-lm writes it (`adapters.safetensors` and `adapter_config.json`) or as PEFT
//!   does (`adapter_model.safetensors` and `adapter_config.json`), or built from arrays.
//! - [`AdapterSet`]: the adapters loaded for one model. The model's layers that can be adapted
//!   are made with [`AdapterSet::linear`], each under its path in the checkpoint;
//!   [`AdapterSet::insert`] checks an adapter against them and returns an [`AdapterRef`], which is
//!   what a request names its adapter by ([`Request::adapter`](crate::serve::Request)).
//! - [`AdaptedLinear`]: a [`Linear`] and the adapters loaded for it. [`AdaptedLinear::forward`]
//!   takes the rows' adapters as an [`AdapterRows`].
//!
//! The layers follow `LoRALinear` and `DoRALinear` of mlx-lm 0.32.2 (`mlx_lm/tuner/lora.py`,
//! `dora.py`, and `utils.py` for the files; MIT license, Copyright Apple Inc.,
//! https://github.com/ml-explore/mlx-lm), without dropout, which is for training. The key names,
//! shapes and scaling of PEFT's files are those of PEFT 0.22.0 (`src/peft/tuners/lora/`, Apache
//! license 2.0, https://github.com/huggingface/peft). Picking each row's matrices out of a stack
//! by index is how Punica (Chen et al., arXiv:2310.18547), S-LoRA (Sheng et al.,
//! arXiv:2311.03285) and vLLM batch adapters.
//!
//! ```no_run
//! # use mlx_rt::lora::{Adapter, AdapterSet};
//! # use mlx_rt::{Array, Linear, Params, Result};
//! # fn example(params: &Params, x: &Array) -> Result<Array> {
//! let adapters = AdapterSet::new();
//! // the model's layers, each under its path in the checkpoint
//! let q = params.sub("model.layers.0.self_attn.q_proj");
//! let q_proj = adapters.linear(q.path(), Linear::load(&q)?)?;
//! // adapters, beside the weights
//! let french = adapters.insert(Adapter::from_dir("adapters/french")?)?;
//! let legal = adapters.insert(Adapter::from_dir("adapters/legal")?)?;
//! // four rows: two adapters and two rows of the model as it is
//! let rows = adapters.rows(&[Some(french.id()), None, Some(legal.id()), None])?;
//! q_proj.forward(x, &rows) // x: [4, inputs]
//! # }
//! ```
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::eval::eval_all;
use crate::io::load_safetensors;
use crate::layers::Linear;
use crate::ops::gather_mm;
use crate::params::Parameters;
use crate::serve::siphash128;
use crate::shape::concatenate;

/// The arrays an adapter has for one layer.
struct Module {
    /// `[inputs, rank]`
    a: Array,
    /// `[rank, outputs]`
    b: Array,
    /// `[outputs]`: the magnitudes of a DoRA adapter
    m: Option<Array>,
    scale: f32,
}

/// One adapter: for each layer it changes, the layer's path in the checkpoint and two matrices,
/// `lora_a` of `[inputs, rank]` and `lora_b` of `[rank, outputs]`, a scale, and for DoRA a vector
/// of magnitudes `m` of `[outputs]`.
///
/// The layer's output becomes `W x + scale * (x @ lora_a) @ lora_b` (LoRA: Hu et al.,
/// arXiv:2106.09685), and for DoRA (Liu et al., arXiv:2402.09353) that, without the layer's bias,
/// times `m / norm(W + scale * (lora_a @ lora_b)^T)` per output feature, the norm over each row of
/// the adapted matrix. Layers may have different ranks, and layers the adapter does not name are
/// left as they are.
pub struct Adapter {
    /// What names the adapter's values, before the layers' paths and scales are hashed in
    content: [u8; 16],
    modules: BTreeMap<String, Module>,
}

/// The key of the hash of an adapter's contents.
const KEY: [u64; 2] = [0x6d6c_782d_7274_2d6c, 0x6f72_612d_6b65_7973];

fn shape_error(tensor: &str, shape: &[i32], expected: &str) -> Error {
    Error::new(format!("{tensor} has shape {shape:?}, not {expected}"))
}

/// The numbers of loaded adapters: one sequence for every set of the process, so that a number is
/// an adapter of one set only, and a request that names an adapter of another model's set is
/// refused by [`AdapterSet::rows`] and not run with whatever that number is here.
static NEXT_ID: AtomicU32 = AtomicU32::new(0);

/// The element types an adapter's arrays may have.
fn floating(tensor: &str, array: &Array) -> Result<()> {
    match array.dtype() {
        Some(Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32) => Ok(()),
        Some(other) => {
            Err(Error::new(format!("{tensor} has element type {other:?}, not Float32, Float16 or Bfloat16")))
        }
        None => Err(Error::new(format!("{tensor} has no usable element type"))),
    }
}

impl Adapter {
    /// An adapter without layers, to be given them with [`Adapter::lora`] and [`Adapter::dora`].
    /// `key` names the values: it is hashed into the names of the cache blocks of requests that
    /// use the adapter, so two adapters with different values must not be given the same key.
    pub fn new(key: [u8; 16]) -> Adapter {
        Adapter { content: key, modules: BTreeMap::new() }
    }

    /// Adds the LoRA matrices of the layer at `module`, its path from the root of the checkpoint:
    /// `lora_a` of `[inputs, rank]` and `lora_b` of `[rank, outputs]`.
    pub fn lora(self, module: &str, lora_a: Array, lora_b: Array, scale: f32) -> Result<Adapter> {
        self.with(module, Module { a: lora_a, b: lora_b, m: None, scale })
    }

    /// Adds the DoRA arrays of the layer at `module`: the matrices as for [`Adapter::lora`] and
    /// the magnitudes `m` of `[outputs]`.
    pub fn dora(self, module: &str, lora_a: Array, lora_b: Array, m: Array, scale: f32) -> Result<Adapter> {
        self.with(module, Module { a: lora_a, b: lora_b, m: Some(m), scale })
    }

    fn with(mut self, module: &str, arrays: Module) -> Result<Adapter> {
        let (a, b) = (arrays.a.shape(), arrays.b.shape());
        if a.len() != 2 || a[1] < 1 {
            return Err(shape_error(&format!("{module}.lora_a"), &a, "[inputs, rank]"));
        }
        if b.len() != 2 {
            return Err(shape_error(&format!("{module}.lora_b"), &b, "[rank, outputs]"));
        }
        if a[1] != b[0] {
            return Err(Error::new(format!(
                "{module}.lora_a has shape {a:?} and {module}.lora_b has shape {b:?}: ranks {} and {}",
                a[1], b[0]
            )));
        }
        floating(&format!("{module}.lora_a"), &arrays.a)?;
        floating(&format!("{module}.lora_b"), &arrays.b)?;
        if let Some(m) = &arrays.m {
            if m.shape() != [b[1]] {
                return Err(shape_error(&format!("{module}.m"), &m.shape(), &format!("[{}], the outputs", b[1])));
            }
            floating(&format!("{module}.m"), m)?;
        }
        if self.modules.insert(module.to_string(), arrays).is_some() {
            return Err(Error::new(format!("the adapter has two sets of arrays for {module}")));
        }
        Ok(self)
    }

    /// The adapter of a directory, in either of the two layouts: mlx-lm's if the directory has an
    /// `adapters.safetensors` ([`Adapter::from_mlx_lm_dir`]), PEFT's if it has an
    /// `adapter_model.safetensors` ([`Adapter::from_peft_dir`]).
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Adapter> {
        let dir = dir.as_ref();
        if dir.join("adapters.safetensors").exists() {
            Adapter::from_mlx_lm_dir(dir)
        } else if dir.join("adapter_model.safetensors").exists() {
            Adapter::from_peft_dir(dir)
        } else {
            Err(Error::new(format!(
                "{} has neither adapters.safetensors (mlx-lm) nor adapter_model.safetensors (PEFT)",
                dir.display()
            )))
        }
    }

    /// An adapter as mlx-lm's `mlx_lm.lora` writes it: `adapters.safetensors`, with the arrays
    /// `<layer>.lora_a` of `[inputs, rank]`, `<layer>.lora_b` of `[rank, outputs]` and for DoRA
    /// `<layer>.m`, and `adapter_config.json`, of which `fine_tune_type` (`lora` when absent, or
    /// `dora`) and `lora_parameters.scale` are read. The scale multiplies the low-rank product as
    /// it is; mlx-lm has no `alpha`.
    ///
    /// Errors, each naming the array: an array that is none of the three, or whose elements are
    /// not floating-point numbers of 16 or 32 bits; a layer with one matrix and not the other; magnitudes in a LoRA adapter, or none in a DoRA adapter; a matrix that
    /// is not two-dimensional (the adapters mlx-lm trains over stacks of experts are not read); a
    /// rank other than `lora_parameters.rank` when the config gives one. `fine_tune_type: full`
    /// is an error: such a file holds whole weights, not an adapter.
    ///
    /// A file of an adapter fused into its model (`mlx_lm.fuse`) is a checkpoint like any other
    /// and is read as one, with [`Params`](crate::Params).
    pub fn from_mlx_lm_dir(dir: impl AsRef<Path>) -> Result<Adapter> {
        let dir = dir.as_ref();
        let config = read_config(dir)?;
        let kind = match config.get("fine_tune_type") {
            None | Some(serde_json::Value::Null) => "lora",
            Some(value) => value.as_str().unwrap_or(""),
        };
        let dora = match kind {
            "lora" => false,
            "dora" => true,
            "full" => {
                return Err(Error::new(format!(
                    "{}: fine_tune_type is full: the file holds whole weights, not an adapter",
                    dir.display()
                )))
            }
            other => return Err(Error::new(format!("{}: fine_tune_type {other:?} is not read", dir.display()))),
        };
        let parameters = config.get("lora_parameters");
        let scale =
            parameters.and_then(|p| p.get("scale")).and_then(|s| s.as_f64()).ok_or_else(|| {
                Error::new(format!("{}: adapter_config.json has no lora_parameters.scale", dir.display()))
            })? as f32;
        let rank = parameters.and_then(|p| p.get("rank")).and_then(|r| r.as_i64());
        let file = dir.join("adapters.safetensors");
        let mut parts: BTreeMap<String, [Option<Array>; 3]> = BTreeMap::new();
        for (name, array) in load_safetensors(&file)?.0 {
            let (module, leaf) = name.rsplit_once('.').unwrap_or(("", name.as_str()));
            let slot = match leaf {
                "lora_a" => 0,
                "lora_b" => 1,
                "m" => 2,
                _ => {
                    return Err(Error::new(format!(
                        "{name} in {} is not an array of an adapter (lora_a, lora_b or m)",
                        file.display()
                    )))
                }
            };
            parts.entry(module.to_string()).or_default()[slot] = Some(array);
        }
        let mut adapter = Adapter::new(file_hash(&file)?);
        for (module, [a, b, m]) in parts {
            let missing = |leaf: &str| Error::new(format!("{} has no {module}.{leaf}", file.display()));
            let (a, b) = (a.ok_or_else(|| missing("lora_a"))?, b.ok_or_else(|| missing("lora_b"))?);
            match (dora, m.is_some()) {
                (true, false) => return Err(missing("m, and fine_tune_type is dora")),
                (false, true) => {
                    return Err(Error::new(format!(
                        "{module}.m in {}: magnitudes in an adapter whose fine_tune_type is lora",
                        file.display()
                    )))
                }
                _ => {}
            }
            if let (Some(rank), Some(&found)) = (rank, a.shape().get(1)) {
                if a.ndim() == 2 && found as i64 != rank {
                    return Err(Error::new(format!(
                        "{module}.lora_a has shape {:?}, rank {found}, and adapter_config.json gives rank {rank}",
                        a.shape()
                    )));
                }
            }
            adapter = adapter.with(&module, Module { a, b, m, scale })?;
        }
        if adapter.modules.is_empty() {
            return Err(Error::new(format!("{} has no arrays", file.display())));
        }
        Ok(adapter)
    }

    /// A LoRA or DoRA adapter as PEFT saves it: `adapter_model.safetensors` and
    /// `adapter_config.json` (`peft_type` `LORA`).
    ///
    /// PEFT keeps the matrices the other way round: `<layer>.lora_A.weight` of `[rank, inputs]`
    /// and `<layer>.lora_B.weight` of `[outputs, rank]`, which are transposed here, and with
    /// `use_dora` the magnitudes `<layer>.lora_magnitude_vector` of `[outputs]` (the name PEFT
    /// writes from 0.9 to 0.22; with `.weight` after it, as PEFT holds it in memory since 0.12, it
    /// is read too). Every name starts with `base_model.model.`, which is taken off: what
    /// is left is the layer's path in the model as the `transformers` library names it. Where the
    /// model's paths differ from those (a prefix in front, say), [`Adapter::rename`] maps them.
    ///
    /// The scale of a layer is `lora_alpha / rank`, or with `use_rslora` `lora_alpha /
    /// sqrt(rank)`, the rank being that of the layer's matrices; an entry of `alpha_pattern` whose
    /// key is the layer's path or the end of it after a dot replaces `lora_alpha` for that layer
    /// (keys that are regular expressions are not matched).
    ///
    /// Errors: another `peft_type`; `fan_in_fan_out` set (weights stored transposed); `bias`
    /// other than `none`; and by name any array that is not one of the three above, which is how
    /// adapters with trained embeddings (`lora_embedding_A`), a low-rank bias (`lora_bias`), whole
    /// layers saved with them (`modules_to_save`) or matrices for convolutions are refused.
    pub fn from_peft_dir(dir: impl AsRef<Path>) -> Result<Adapter> {
        let dir = dir.as_ref();
        let config = read_config(dir)?;
        let wrong = |why: String| Error::new(format!("{}: adapter_config.json: {why}", dir.display()));
        let kind = config.get("peft_type").and_then(|v| v.as_str()).unwrap_or("");
        if !kind.eq_ignore_ascii_case("lora") {
            return Err(wrong(format!("peft_type is {kind:?}, and only LORA is read")));
        }
        let flag = |key: &str| config.get(key).and_then(|v| v.as_bool()).unwrap_or(false);
        if flag("fan_in_fan_out") {
            return Err(wrong(String::from("fan_in_fan_out is set: weights stored transposed are not read")));
        }
        match config.get("bias").and_then(|v| v.as_str()) {
            None | Some("none") => {}
            Some(other) => return Err(wrong(format!("bias is {other:?}: trained biases are not read"))),
        }
        let alpha =
            config.get("lora_alpha").and_then(|v| v.as_f64()).ok_or_else(|| wrong(String::from("no lora_alpha")))?;
        let (rslora, dora) = (flag("use_rslora"), flag("use_dora"));
        let patterns: Vec<(String, f64)> = match config.get("alpha_pattern").and_then(|v| v.as_object()) {
            Some(entries) => entries.iter().filter_map(|(k, v)| Some((k.clone(), v.as_f64()?))).collect(),
            None => Vec::new(),
        };
        let file = dir.join("adapter_model.safetensors");
        let mut parts: BTreeMap<String, [Option<Array>; 3]> = BTreeMap::new();
        for (name, array) in load_safetensors(&file)?.0 {
            let path = name.strip_prefix("base_model.model.").unwrap_or(&name);
            let leaves = [
                (".lora_A.weight", 0),
                (".lora_B.weight", 1),
                (".lora_magnitude_vector.weight", 2),
                (".lora_magnitude_vector", 2),
            ];
            let Some((module, slot)) = leaves.iter().find_map(|(leaf, slot)| Some((path.strip_suffix(leaf)?, *slot)))
            else {
                return Err(Error::new(format!(
                    "{name} in {} is not an array of a LoRA adapter for a linear layer \
                     (lora_A.weight, lora_B.weight or lora_magnitude_vector)",
                    file.display()
                )));
            };
            parts.entry(module.to_string()).or_default()[slot] = Some(array);
        }
        let mut adapter = Adapter::new(file_hash(&file)?);
        for (module, [a, b, m]) in parts {
            let missing = |leaf: &str| Error::new(format!("{} has no {module}.{leaf}", file.display()));
            let (a, b) = (a.ok_or_else(|| missing("lora_A.weight"))?, b.ok_or_else(|| missing("lora_B.weight"))?);
            if a.ndim() != 2 || a.shape()[0] < 1 {
                return Err(shape_error(&format!("{module}.lora_A.weight"), &a.shape(), "[rank, inputs]"));
            }
            if b.ndim() != 2 {
                return Err(shape_error(&format!("{module}.lora_B.weight"), &b.shape(), "[outputs, rank]"));
            }
            match (dora, m.is_some()) {
                (true, false) => return Err(missing("lora_magnitude_vector, and use_dora is set")),
                (false, true) => {
                    return Err(Error::new(format!(
                        "{module}.lora_magnitude_vector in {}: magnitudes in an adapter without use_dora",
                        file.display()
                    )))
                }
                _ => {}
            }
            let rank = a.shape()[0] as f64;
            let alpha = patterns
                .iter()
                .find(|(key, _)| module == *key || module.ends_with(&format!(".{key}")))
                .map_or(alpha, |(_, alpha)| *alpha);
            let scale = (alpha / if rslora { rank.sqrt() } else { rank }) as f32;
            let m = match m {
                Some(m) => Some(m.reshape(&[-1])?),
                None => None,
            };
            adapter = adapter.with(&module, Module { a: a.transpose()?, b: b.transpose()?, m, scale })?;
        }
        if adapter.modules.is_empty() {
            return Err(Error::new(format!("{} has no arrays", file.display())));
        }
        Ok(adapter)
    }

    /// The adapter with every layer's path replaced by what `path` gives for it: for files whose
    /// names are not the model's (PEFT's files name layers as `transformers` does). Two layers
    /// mapped to one path are an error.
    pub fn rename(self, path: impl Fn(&str) -> String) -> Result<Adapter> {
        let mut modules = BTreeMap::new();
        for (module, arrays) in self.modules {
            let renamed = path(&module);
            if modules.insert(renamed.clone(), arrays).is_some() {
                return Err(Error::new(format!("two layers of the adapter were renamed to {renamed}")));
            }
        }
        Ok(Adapter { content: self.content, modules })
    }

    /// The paths of the layers the adapter changes, in order.
    pub fn modules(&self) -> Vec<String> {
        self.modules.keys().cloned().collect()
    }

    /// The rank of the adapter's matrices for the layer at `module`.
    pub fn rank(&self, module: &str) -> Option<i32> {
        self.modules.get(module).map(|arrays| arrays.a.shape()[1])
    }

    /// The scale of the layer at `module`.
    pub fn scale(&self, module: &str) -> Option<f32> {
        self.modules.get(module).map(|arrays| arrays.scale)
    }

    /// Whether the adapter has magnitudes (DoRA) for the layer at `module`.
    pub fn is_dora(&self, module: &str) -> Option<bool> {
        self.modules.get(module).map(|arrays| arrays.m.is_some())
    }

    /// What names the adapter in the names of cache blocks: a hash of the bytes of its file (or
    /// the key given to [`Adapter::new`]) and of every layer's path, scale and kind. The same
    /// files give the same key in every process.
    pub fn key(&self) -> [u8; 16] {
        let mut bytes = self.content.to_vec();
        for (module, arrays) in &self.modules {
            bytes.extend_from_slice(&(module.len() as u32).to_le_bytes());
            bytes.extend_from_slice(module.as_bytes());
            bytes.extend_from_slice(&arrays.scale.to_bits().to_le_bytes());
            bytes.push(arrays.m.is_some() as u8);
        }
        siphash128(KEY, &bytes)
    }
}

impl std::fmt::Debug for Adapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Adapter({} layers)", self.modules.len())
    }
}

fn read_config(dir: &Path) -> Result<serde_json::Value> {
    let file = dir.join("adapter_config.json");
    let text = std::fs::read_to_string(&file).map_err(|e| Error::new(format!("{}: {e}", file.display())))?;
    serde_json::from_str(&text).map_err(|e| Error::new(format!("{}: {e}", file.display())))
}

/// A hash of all the bytes of a file.
fn file_hash(file: &Path) -> Result<[u8; 16]> {
    let bytes = std::fs::read(file).map_err(|e| Error::new(format!("{}: {e}", file.display())))?;
    Ok(siphash128(KEY, &bytes))
}

/// A loaded adapter, as a request names it: [`AdapterSet::insert`] returns it. It can be cloned
/// and sent to other threads. The adapter's arrays stay loaded while any copy is alive, whether
/// or not [`AdapterSet::remove`] was called for it.
#[derive(Clone, Debug)]
pub struct AdapterRef {
    id: u32,
    key: [u8; 16],
    alive: Arc<()>,
}

impl AdapterRef {
    /// The adapter's number, as [`AdapterSet::rows`] of its set takes it. Numbers are not used
    /// again, and no two sets of a process give the same one: the number of an adapter of another
    /// set is not loaded in this one.
    pub fn id(&self) -> u32 {
        self.id
    }

    /// [`Adapter::key`] of the adapter.
    pub fn key(&self) -> [u8; 16] {
        self.key
    }
}

impl PartialEq for AdapterRef {
    fn eq(&self, other: &AdapterRef) -> bool {
        Arc::ptr_eq(&self.alive, &other.alive)
    }
}

impl Eq for AdapterRef {}

/// The adapters of one kind loaded for a layer, as one stack: those of one rank and element
/// type, with or without magnitudes.
#[derive(Clone)]
struct Class {
    rank: i32,
    dtype: Option<Dtype>,
    dora: bool,
    /// The adapter of each entry of the stacks
    ids: Vec<u32>,
    /// `[adapters, inputs, rank]`
    a: Array,
    /// `[adapters, rank, outputs]`
    b: Array,
    /// `[adapters, 1, 1]`
    scale: Array,
    /// `[adapters, 1, outputs]`, float32: `m / norm(W + scale * (a @ b)^T)`
    gain: Option<Array>,
}

impl Class {
    fn arrays(&self) -> Vec<&Array> {
        [&self.a, &self.b, &self.scale].into_iter().chain(self.gain.as_ref()).collect()
    }

    fn of(parts: &[&Class]) -> Result<Class> {
        let join = |pick: &dyn Fn(&Class) -> &Array| -> Result<Array> {
            match parts {
                [one] => Ok(pick(one).clone()),
                _ => concatenate(&parts.iter().map(|p| pick(p)).collect::<Vec<_>>(), 0),
            }
        };
        let first = parts[0];
        Ok(Class {
            rank: first.rank,
            dtype: first.dtype,
            dora: first.dora,
            ids: parts.iter().flat_map(|p| p.ids.iter().copied()).collect(),
            a: join(&|c| &c.a)?,
            b: join(&|c| &c.b)?,
            scale: join(&|c| &c.scale)?,
            gain: match first.gain {
                Some(_) => Some(concatenate(&parts.iter().filter_map(|p| p.gain.as_ref()).collect::<Vec<_>>(), 0)?),
                None => None,
            },
        })
    }

    /// The stack without the entry of adapter `id`; `None` if nothing is left.
    fn without(&self, id: u32) -> Result<Option<Class>> {
        let keep: Vec<i32> = (0..self.ids.len() as i32).filter(|&i| self.ids[i as usize] != id).collect();
        if keep.is_empty() {
            return Ok(None);
        }
        let index = Array::from_i32(&keep, &[keep.len() as i32])?;
        Ok(Some(Class {
            rank: self.rank,
            dtype: self.dtype,
            dora: self.dora,
            ids: keep.iter().map(|&i| self.ids[i as usize]).collect(),
            a: self.a.take(&index, 0)?,
            b: self.b.take(&index, 0)?,
            scale: self.scale.take(&index, 0)?,
            gain: match &self.gain {
                Some(gain) => Some(gain.take(&index, 0)?),
                None => None,
            },
        }))
    }
}

/// How one kind of adapter is applied to the rows of a pass.
struct Group {
    class: usize,
    /// The rows that use an adapter of the class, in the order of their adapters in the stack;
    /// `None` when they are all the rows, in order
    rows: Option<Array>,
    /// `[rows]`, uint32: each row's entry of the stacks, ascending; `None` when the rows all use
    /// the one adapter of `one`
    index: Option<Array>,
    /// The matrices to multiply by when all the rows use one adapter: `[inputs, rank]` and
    /// `[rank, outputs]`
    one: Option<(Array, Array)>,
    /// `[1, 1]` or `[rows, 1, 1]`
    scale: Array,
    /// `[1, outputs]` or `[rows, 1, outputs]`
    gain: Option<Array>,
}

/// What a layer does for the rows of one [`AdapterRows`].
struct Plan {
    groups: Vec<Group>,
    /// One group over all the rows in order: nothing to pick out or put back
    whole: bool,
    /// The rows of every group, one group after the other, `[adapted rows]`
    rows: Option<Array>,
}

/// A layer's adapters, shared between the [`AdapterSet`] and the [`AdaptedLinear`].
struct Layer {
    inputs: i32,
    outputs: i32,
    /// The layer's weights, for the norms DoRA needs
    base: Linear,
    classes: Vec<Class>,
    /// The plans of the rows seen last, the latest first
    plans: Vec<(RowIds, Rc<Plan>)>,
}

/// The adapter of every row, as interned by [`AdapterSet::rows`].
type RowIds = Rc<Vec<Option<u32>>>;

/// The plans a layer keeps: a step of a batcher asks for the same few again and again.
const PLANS: usize = 8;

impl Layer {
    fn place(&self, id: u32) -> Option<(usize, usize)> {
        self.classes.iter().enumerate().find_map(|(c, class)| Some((c, class.ids.iter().position(|&i| i == id)?)))
    }

    fn plan(&mut self, ids: &Rc<Vec<Option<u32>>>) -> Result<Rc<Plan>> {
        if let Some(at) = self.plans.iter().position(|(known, _)| Rc::ptr_eq(known, ids)) {
            let found = self.plans.remove(at);
            let plan = found.1.clone();
            self.plans.insert(0, found);
            return Ok(plan);
        }
        let mut per_class: Vec<Vec<(usize, i32)>> = vec![Vec::new(); self.classes.len()];
        for (row, id) in ids.iter().enumerate() {
            if let Some((class, entry)) = id.and_then(|id| self.place(id)) {
                per_class[class].push((entry, row as i32));
            }
        }
        let mut groups = Vec::new();
        let mut all_rows: Vec<i32> = Vec::new();
        for (class, mut pairs) in per_class.into_iter().enumerate() {
            if pairs.is_empty() {
                continue;
            }
            // by adapter, the rows of each in their order: sorted indices let MLX read each
            // adapter's matrices once for all its rows
            pairs.sort();
            let stack = &self.classes[class];
            let rows: Vec<i32> = pairs.iter().map(|&(_, row)| row).collect();
            let in_order = rows.len() == ids.len() && rows.windows(2).all(|pair| pair[0] < pair[1]);
            let single = pairs.iter().all(|&(entry, _)| entry == pairs[0].0);
            let (index, one, scale, gain) = if single {
                let entry = pairs[0].0 as i32;
                let gain = match &stack.gain {
                    Some(gain) => Some(gain.at(0, entry)?),
                    None => None,
                };
                (None, Some((stack.a.at(0, entry)?, stack.b.at(0, entry)?)), stack.scale.at(0, entry)?, gain)
            } else {
                let entries: Vec<u32> = pairs.iter().map(|&(entry, _)| entry as u32).collect();
                let index = Array::from_slice(&entries, &[entries.len() as i32])?;
                let gain = match &stack.gain {
                    Some(gain) => Some(gain.take(&index, 0)?),
                    None => None,
                };
                let scale = stack.scale.take(&index, 0)?;
                (Some(index), None, scale, gain)
            };
            all_rows.extend_from_slice(&rows);
            let rows = match in_order {
                true => None,
                false => Some(Array::from_i32(&rows, &[rows.len() as i32])?),
            };
            groups.push(Group { class, rows, index, one, scale, gain });
        }
        let whole = groups.len() == 1 && groups[0].rows.is_none();
        let rows = match whole || groups.is_empty() {
            true => None,
            false => Some(Array::from_i32(&all_rows, &[all_rows.len() as i32])?),
        };
        let plan = Rc::new(Plan { groups, whole, rows });
        self.plans.insert(0, (ids.clone(), plan.clone()));
        self.plans.truncate(PLANS);
        Ok(plan)
    }
}

/// A [`Linear`] layer and the adapters loaded for it: made by [`AdapterSet::linear`].
///
/// With no adapter among the rows it is the layer itself, by the same operations: a model built
/// of these gives, for rows without an adapter, what the model built of [`Linear`] gives, to the
/// bit.
pub struct AdaptedLinear {
    base: Linear,
    layer: Rc<RefCell<Layer>>,
}

impl AdaptedLinear {
    /// The layer without adapters.
    pub fn base(&self) -> &Linear {
        &self.base
    }

    /// `x @ W^T + b`, and for each row with an adapter that has matrices for this layer the
    /// low-rank part: `+ scale * (x @ lora_a) @ lora_b`, in the element type of the matrices and
    /// then cast to that of `x`, as mlx-lm's `LoRALinear` computes it; for a DoRA adapter the
    /// product and the low-rank part times the adapter's gain per output, then the bias, as
    /// mlx-lm's `DoRALinear`.
    ///
    /// `x` is `[rows, ..., inputs]`, its first axis the rows of `rows`: flat tokens `[tokens,
    /// inputs]` with an adapter per token, or `[sequences, length, inputs]` with one per
    /// sequence. The rows of one adapter are multiplied by its matrices together; rows of
    /// different adapters of one rank pick theirs out of a stack by index. Rows without an
    /// adapter are the layer's own output, untouched: when no row has one, nothing is computed
    /// besides the layer.
    pub fn forward(&self, x: &Array, rows: &AdapterRows) -> Result<Array> {
        let Some(ids) = &rows.ids else {
            return self.base.forward(x);
        };
        let mut layer = self.layer.borrow_mut();
        if layer.classes.is_empty() {
            return self.base.forward(x);
        }
        let plan = layer.plan(ids)?;
        if plan.groups.is_empty() {
            return self.base.forward(x);
        }
        let shape = x.shape();
        if shape.len() < 2 || shape[0] as usize != ids.len() || shape[shape.len() - 1] != layer.inputs {
            return Err(Error::new(format!(
                "an adapted layer of {} inputs was given x of shape {shape:?} for {} rows",
                layer.inputs,
                ids.len()
            )));
        }
        let dtype = x.dtype().ok_or_else(|| Error::new("x has no usable element type"))?;
        let product = self.base.product(x)?;
        let with_bias = |product: Array| match self.base.bias() {
            Some(bias) => product.add(bias),
            None => Ok(product),
        };
        // the low-rank part of a group for its rows `x`, `[rows, ..., inputs]`
        let low_rank = |group: &Group, x: &Array| -> Result<Array> {
            let class = &layer.classes[group.class];
            let z = match (&group.one, &group.index) {
                (Some((a, b)), _) => x.matmul(a)?.matmul(b)?,
                (None, Some(index)) => {
                    gather_mm(&gather_mm(x, &class.a, None, Some(index), true)?, &class.b, None, Some(index), true)?
                }
                (None, None) => return Err(Error::new("a group of adapted rows without matrices")),
            };
            z.mul(&group.scale)?.astype(dtype)
        };
        // a group's rows from what the layer gave them (`product`, without the bias, for DoRA)
        let adapted = |group: &Group, base: Array, z: &Array| -> Result<Array> {
            match &group.gain {
                Some(gain) => with_bias(base.add(z)?.mul(&gain.astype(dtype)?)?),
                None => base.add(z),
            }
        };
        if plan.whole {
            let group = &plan.groups[0];
            if group.one.is_some() {
                // every row with the same adapter: two plain products, in the shape of `x`
                let base = if group.gain.is_some() { product } else { with_bias(product)? };
                return adapted(group, base, &low_rank(group, x)?);
            }
        }
        // as [rows, M, features], which is what the gathered product takes
        let rows_of = |array: &Array, features: i32| array.reshape(&[shape[0], -1, features]);
        let x3 = rows_of(x, layer.inputs)?;
        let product3 = rows_of(&product, layer.outputs)?;
        let mut out_shape = shape.clone();
        out_shape[shape.len() - 1] = layer.outputs;
        if plan.whole {
            let group = &plan.groups[0];
            let base = if group.gain.is_some() { product3 } else { with_bias(product3)? };
            return adapted(group, base, &low_rank(group, &x3)?)?.reshape(&out_shape);
        }
        let y3 = with_bias(product3.clone())?;
        let mut changed = Vec::with_capacity(plan.groups.len());
        for group in &plan.groups {
            let pick = |array: &Array| match &group.rows {
                Some(rows) => array.take(rows, 0),
                None => Ok(array.clone()),
            };
            let base = pick(if group.gain.is_some() { &product3 } else { &y3 })?;
            changed.push(adapted(group, base, &low_rank(group, &pick(&x3)?)?)?);
        }
        let changed = match changed.len() {
            1 => changed.remove(0),
            _ => concatenate(&changed.iter().collect::<Vec<_>>(), 0)?,
        };
        let rows = plan.rows.as_ref().ok_or_else(|| Error::new("adapted rows without their places"))?;
        // the rows with an adapter replaced, the others left as the layer gave them
        y3.scatter(&[rows], &changed.expand_dims(1)?, &[0])?.reshape(&out_shape)
    }
}

impl Parameters for AdaptedLinear {
    /// The layer's own arrays: adapters are not part of the model.
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.base.parameters(visit);
    }
}

/// The adapter of each row of a forward pass, or none: what [`AdaptedLinear::forward`] takes.
/// Made by [`AdapterSet::rows`].
#[derive(Clone, Debug)]
pub struct AdapterRows {
    ids: Option<Rc<Vec<Option<u32>>>>,
}

impl AdapterRows {
    /// No row has an adapter: every layer computes what it computes without adapters.
    pub fn none() -> AdapterRows {
        AdapterRows { ids: None }
    }

    /// Whether no row has an adapter.
    pub fn is_none(&self) -> bool {
        self.ids.is_none()
    }
}

struct Loaded {
    id: u32,
    alive: Arc<()>,
    removed: bool,
    bytes: usize,
    modules: Vec<String>,
}

struct Set {
    layers: BTreeMap<String, Rc<RefCell<Layer>>>,
    loaded: Vec<Loaded>,
    /// The rows asked for last, the latest first, so that equal rows are one object and the
    /// layers find their plans again
    rows: Vec<Rc<Vec<Option<u32>>>>,
}

/// The lists of rows a set remembers.
const ROWS: usize = 32;

/// The adapters loaded beside one model, and the model's layers they can change.
///
/// A set belongs to the thread of the model's arrays (a [`Worker`](crate::Worker)); what leaves
/// that thread is the [`AdapterRef`] of each adapter. Adapters can be inserted and removed
/// between any two forward passes; with a [`Batcher`](crate::serve::Batcher), from a job on its
/// worker, which runs between two steps.
///
/// Memory: an adapter takes its matrices, `rank * (inputs + outputs)` elements per layer in the
/// element type they are stored in, and nothing else per layer but a scale (and for DoRA a float32
/// per output). The adapters of one rank are kept in one array per layer, so inserting or
/// removing one copies the others of its rank once.
#[derive(Clone)]
pub struct AdapterSet {
    set: Rc<RefCell<Set>>,
}

impl Default for AdapterSet {
    fn default() -> AdapterSet {
        AdapterSet::new()
    }
}

impl AdapterSet {
    /// A set without layers or adapters.
    pub fn new() -> AdapterSet {
        let set = Set { layers: BTreeMap::new(), loaded: Vec::new(), rows: Vec::new() };
        AdapterSet { set: Rc::new(RefCell::new(set)) }
    }

    /// Makes `base` a layer that adapters can change, under `path`: its path from the root of the
    /// checkpoint, which is how adapters name it ([`Params::path`](crate::Params::path) of the
    /// subtree it was loaded from). A path given twice is an error.
    pub fn linear(&self, path: &str, base: Linear) -> Result<AdaptedLinear> {
        let (outputs, inputs) = base.dims()?;
        let mut set = self.set.borrow_mut();
        if set.layers.contains_key(path) {
            return Err(Error::new(format!("{path} is a layer of the adapter set already")));
        }
        if !set.loaded.is_empty() {
            return Err(Error::new(format!("{path}: layers are added to an adapter set before its adapters")));
        }
        let layer = Rc::new(RefCell::new(Layer {
            inputs,
            outputs,
            base: base.clone(),
            classes: Vec::new(),
            plans: Vec::new(),
        }));
        set.layers.insert(path.to_string(), layer.clone());
        Ok(AdaptedLinear { base, layer })
    }

    /// The paths of the set's layers.
    pub fn layers(&self) -> Vec<String> {
        self.set.borrow().layers.keys().cloned().collect()
    }

    /// Loads an adapter: checks it against the layers, puts its matrices with those of the
    /// adapters already loaded, and evaluates them (which reads them from the file).
    ///
    /// Errors, each naming the array, and nothing is loaded: a layer of the adapter that is not a
    /// layer of the set (`... is not an adapted layer of the model`); `lora_a` whose first axis is
    /// not the layer's inputs, or `lora_b` whose second is not its outputs.
    pub fn insert(&self, adapter: Adapter) -> Result<AdapterRef> {
        self.sweep()?;
        let key = adapter.key();
        let mut set = self.set.borrow_mut();
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let mut bytes = 0;
        let mut changes = Vec::new();
        for (path, module) in &adapter.modules {
            let Some(layer) = set.layers.get(path) else {
                return Err(Error::new(format!(
                    "{path}.lora_a: {path} is not an adapted layer of the model{}",
                    nearest(path, &set.layers)
                )));
            };
            let state = layer.borrow();
            let (a, b) = (module.a.shape(), module.b.shape());
            if a[0] != state.inputs {
                return Err(shape_error(
                    &format!("{path}.lora_a"),
                    &a,
                    &format!("[{}, rank] for a layer of {} inputs", state.inputs, state.inputs),
                ));
            }
            if b[1] != state.outputs {
                return Err(shape_error(
                    &format!("{path}.lora_b"),
                    &b,
                    &format!("[rank, {}] for a layer of {} outputs", state.outputs, state.outputs),
                ));
            }
            let dtype = module.a.dtype();
            let b_same = match dtype {
                Some(dtype) if module.b.dtype() != Some(dtype) => module.b.astype(dtype)?,
                _ => module.b.clone(),
            };
            let scale = Array::from_f32(&[module.scale], &[1, 1, 1])?;
            let scale = match dtype {
                Some(dtype) => scale.astype(dtype)?,
                None => scale,
            };
            let gain = match &module.m {
                Some(m) => {
                    // mlx-lm's DoRALinear: the norm of each row of the adapted matrix
                    let weight = state.base.plain_weight()?;
                    let low = module.b.transpose()?.mul_scalar(module.scale)?.matmul(&module.a.transpose()?)?;
                    let norm = weight.add(&low)?.l2_norm(Some(&[1]), false)?;
                    Some(m.astype(Dtype::Float32)?.div(&norm.astype(Dtype::Float32)?)?.reshape(&[1, 1, -1])?)
                }
                None => None,
            };
            let single = Class {
                rank: a[1],
                dtype,
                dora: gain.is_some(),
                ids: vec![id],
                // in buffers of their own: a transposed view would be copied by every product
                a: module.a.expand_dims(0)?.contiguous()?,
                b: b_same.expand_dims(0)?.contiguous()?,
                scale,
                gain,
            };
            bytes +=
                single.arrays().iter().map(|array| array.len() * array.dtype().map_or(0, Dtype::size)).sum::<usize>();
            let mut classes = state.classes.clone();
            let same = |c: &Class| c.rank == single.rank && c.dtype == single.dtype && c.dora == single.dora;
            match classes.iter().position(same) {
                Some(at) => classes[at] = Class::of(&[&classes[at], &single])?,
                None => classes.push(single),
            }
            changes.push((layer.clone(), classes));
        }
        eval_all(&changes.iter().flat_map(|(_, classes)| classes.iter().flat_map(Class::arrays)).collect::<Vec<_>>())?;
        for (layer, classes) in changes {
            let mut layer = layer.borrow_mut();
            layer.classes = classes;
            layer.plans.clear();
        }
        let alive = Arc::new(());
        set.loaded.push(Loaded { id, alive: alive.clone(), removed: false, bytes, modules: adapter.modules() });
        Ok(AdapterRef { id, key, alive })
    }

    /// Unloads an adapter once nothing uses it: its arrays are released when the last copy of
    /// its [`AdapterRef`] is gone (requests hold one while they run), at the latest at the next
    /// call of [`AdapterSet::rows`] after that. Returns whether they were released here. A
    /// request that runs with the adapter is not disturbed.
    pub fn remove(&self, adapter: AdapterRef) -> Result<bool> {
        {
            let mut set = self.set.borrow_mut();
            let Some(loaded) = set.loaded.iter_mut().find(|l| Arc::ptr_eq(&l.alive, &adapter.alive)) else {
                return Err(Error::new(format!("adapter {} is not loaded in this set", adapter.id)));
            };
            loaded.removed = true;
        }
        let id = adapter.id;
        drop(adapter);
        self.sweep()?;
        Ok(!self.set.borrow().loaded.iter().any(|l| l.id == id))
    }

    /// Releases the removed adapters that nothing refers to any more.
    fn sweep(&self) -> Result<()> {
        let mut set = self.set.borrow_mut();
        if !set.loaded.iter().any(|l| l.removed) {
            return Ok(());
        }
        let gone: Vec<usize> = (0..set.loaded.len())
            .filter(|&i| set.loaded[i].removed && Arc::strong_count(&set.loaded[i].alive) == 1)
            .collect();
        for at in gone.into_iter().rev() {
            let loaded = set.loaded.remove(at);
            let mut changes = Vec::new();
            for path in &loaded.modules {
                let Some(layer) = set.layers.get(path) else { continue };
                let mut classes = Vec::new();
                for class in &layer.borrow().classes {
                    match class.ids.contains(&loaded.id) {
                        true => classes.extend(class.without(loaded.id)?),
                        false => classes.push(class.clone()),
                    }
                }
                changes.push((layer.clone(), classes));
            }
            eval_all(
                &changes.iter().flat_map(|(_, classes)| classes.iter().flat_map(Class::arrays)).collect::<Vec<_>>(),
            )?;
            for (layer, classes) in changes {
                let mut layer = layer.borrow_mut();
                layer.classes = classes;
                layer.plans.clear();
            }
            set.rows.clear();
        }
        Ok(())
    }

    /// The adapters of the rows of a forward pass: `ids[r]` is [`AdapterRef::id`] of row `r`'s
    /// adapter, or `None`. An id that is not loaded in this set is an error: one that was removed,
    /// or the id of an adapter of another set.
    pub fn rows(&self, ids: &[Option<u32>]) -> Result<AdapterRows> {
        self.sweep()?;
        if ids.iter().all(Option::is_none) {
            return Ok(AdapterRows::none());
        }
        let mut set = self.set.borrow_mut();
        if let Some(at) = set.rows.iter().position(|known| known.as_slice() == ids) {
            let known = set.rows.remove(at);
            set.rows.insert(0, known.clone());
            return Ok(AdapterRows { ids: Some(known) });
        }
        if let Some(unknown) = ids.iter().flatten().find(|&&id| !set.loaded.iter().any(|l| l.id == id)) {
            return Err(Error::new(format!("adapter {unknown} is not loaded")));
        }
        let rows = Rc::new(ids.to_vec());
        set.rows.insert(0, rows.clone());
        set.rows.truncate(ROWS);
        Ok(AdapterRows { ids: Some(rows) })
    }

    /// How many adapters are loaded, those removed and still in use included.
    pub fn len(&self) -> usize {
        self.set.borrow().loaded.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bytes of one adapter's arrays, by its shapes; `None` if it is not loaded.
    pub fn bytes_of(&self, adapter: &AdapterRef) -> Option<usize> {
        self.set.borrow().loaded.iter().find(|l| Arc::ptr_eq(&l.alive, &adapter.alive)).map(|l| l.bytes)
    }

    /// The bytes of all the loaded adapters' arrays, by their shapes.
    pub fn bytes(&self) -> usize {
        self.set.borrow().loaded.iter().map(|l| l.bytes).sum()
    }

    /// The memory the loaded adapters' arrays hold, as [`memory::held`](crate::memory::held)
    /// counts it.
    pub fn held(&self) -> Result<usize> {
        let set = self.set.borrow();
        let mut arrays: Vec<Array> = Vec::new();
        for layer in set.layers.values() {
            for class in &layer.borrow().classes {
                arrays.extend(class.arrays().into_iter().cloned());
            }
        }
        crate::memory::held(&arrays)
    }
}

impl std::fmt::Debug for AdapterSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let set = self.set.borrow();
        write!(f, "AdapterSet({} layers, {} adapters)", set.layers.len(), set.loaded.len())
    }
}

/// For the error of an unknown layer: a layer of the set that ends as the unknown path does, which
/// is what a missing prefix looks like.
fn nearest(path: &str, layers: &BTreeMap<String, Rc<RefCell<Layer>>>) -> String {
    let by_end: HashMap<&str, &String> =
        layers.keys().filter_map(|known| Some((known.rsplit_once('.')?.1, known))).collect();
    let found =
        layers.keys().find(|known| known.ends_with(&format!(".{path}")) || path.ends_with(&format!(".{known}")));
    match found.or_else(|| path.rsplit_once('.').and_then(|(_, leaf)| by_end.get(leaf).copied())) {
        Some(known) => format!(" (it has {known})"),
        None => String::new(),
    }
}
