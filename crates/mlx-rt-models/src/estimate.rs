//! What a checkpoint takes once loaded, told before it is loaded from the headers of its files.
//!
//! [`CheckpointFiles`] is a checkpoint as its `config.json` and the headers of its `.safetensors`
//! files describe it: no array's bytes are read and nothing is computed, so opening one costs
//! milliseconds whatever the size of the model and can be done on any thread. An
//! architecture's estimator sorts the arrays by what its loader does with them and gives a
//! [`LoadEstimate`]; the [`Registry`](crate::Registry) has one for each `model_type`
//! ([`Registry::estimate`](crate::Registry::estimate)), and an architecture with options of its
//! own has a function that takes them (`qwen4::estimate_with`, beside `qwen4::load_with`).
//!
//! # What is counted
//!
//! The weights: every array of the checkpoint, at the bytes it has in the files, in one of three
//! places ([`Held`]).
//!
//! - **In memory** once the model is loaded: the arrays the loader takes and evaluates. The
//!   loaders keep a stored matrix as it is stored (a quantized layer stays packed, nothing is
//!   unpacked or copied in another type), so the bytes in the files are the bytes in memory;
//!   see [`LoadEstimate::resident_bytes`] for how close that is to what MLX then reports.
//! - **In the files**, read by parts when they are used: a table read by row, experts read where
//!   they lie. Of those, at most [`Held::Files::kept`] bytes are held at a time.
//! - **Unread**: what the loader leaves alone, such as a tower it was asked not to build.
//!
//! # What is not counted
//!
//! Everything that is not weights. The blocks of the KV cache and the states of the sequences,
//! the memory a step needs while it runs, and the buffers MLX keeps for reuse after a
//! computation ([`mlx_rt::memory::cache`]) depend on the requests, not on the checkpoint: they
//! are what a [`MemoryBudget`](mlx_rt::serve::MemoryBudget) accounts and bounds. Nor what a
//! process holds that is no array: once it has computed something with MLX its footprint is
//! about 0.3 GB over its arrays, whatever the model. A program that asks whether a model fits
//! compares [`LoadEstimate::held_bytes`] with the memory it has and leaves room for those;
//! this module reports and does not decide.
//!
//! # The check
//!
//! An estimator refuses, with a [`CheckError`], what its loader would refuse or misread: a
//! `model_type` without a loader, an element type that is not read, a quantized layer whose
//! declared scheme is not read or whose arrays are not packed that way (the loader's own checks,
//! [`mlx_rt::Quantization::stored_fault`]), an embedding table or a number of layers that is not
//! the configuration's. It is not a proof that the checkpoint loads: an array that is missing
//! inside a layer is found by the loader.
use std::fmt;
use std::path::{Path, PathBuf};

use mlx_rt::{safetensors_headers, Dtype, QuantizationConfig};
use serde_json::Value;

/// An array as a checkpoint's files store it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct StoredArray {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    /// The file it is in
    pub file: PathBuf,
    /// Its first byte, from the start of the file
    pub offset: u64,
    /// The bytes it has in the file
    pub bytes: u64,
}

/// What is wrong with a checkpoint, found from its configuration and the headers of its files.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CheckError {
    /// The weight files cannot be read as loading reads them: there is none, a header is not
    /// one, an array's bytes are not those of its shape, a name is in two files
    Files { path: PathBuf, reason: String },
    /// `config.json` cannot be read, or is not what the architecture's loader reads
    Config { reason: String },
    /// The configuration names no `model_type`
    NoModelType,
    /// There is no loader for the `model_type`; `known` are those there is one for
    UnknownModelType { model_type: String, known: Vec<String> },
    /// The `model_type` has a loader and nothing that estimates what it loads
    /// ([`Registry::register_estimator`](crate::Registry::register_estimator))
    NoEstimator { model_type: String },
    /// An array of an element type that is not read from a file
    ElementType { array: String, file: PathBuf, element_type: String },
    /// A quantized layer the loader does not read: the scheme `config.json` declares for it is
    /// not one that is read, none is declared, or its arrays are not packed as declared
    Quantization { layer: String, reason: String },
    /// An array whose shape is not the one the configuration gives
    Shape { array: String, shape: Vec<u64>, expected: String },
    /// An array, or a part of the model, that the configuration has and the files have not
    Missing { array: String },
    /// Arrays the loader has no use for and does not leave alone: the first of them
    Unused { arrays: Vec<String> },
    /// What the loader refuses for a reason of its own, such as adapters for an architecture
    /// that takes none
    Refused { reason: String },
}

impl CheckError {
    /// A configuration the architecture's own reading refused.
    pub fn config(error: mlx_rt::Error) -> CheckError {
        CheckError::Config { reason: error.message().to_string() }
    }

    /// What the loader refuses for a reason of its own.
    pub fn refused(reason: impl Into<String>) -> CheckError {
        CheckError::Refused { reason: reason.into() }
    }
}

impl fmt::Display for CheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CheckError::Files { path, reason } => write!(f, "{}: {reason}", path.display()),
            CheckError::Config { reason } => write!(f, "{reason}"),
            CheckError::NoModelType => write!(f, "the configuration has no model_type"),
            CheckError::UnknownModelType { model_type, known } => {
                write!(f, "no loader for model_type {model_type} (there are loaders for: {})", known.join(", "))
            }
            CheckError::NoEstimator { model_type } => write!(f, "no estimator for model_type {model_type}"),
            CheckError::ElementType { array, file, element_type } => {
                write!(f, "{}: {array}: element type {element_type:?} is not read", file.display())
            }
            CheckError::Quantization { layer, reason } => write!(f, "{layer}: {reason}"),
            CheckError::Shape { array, shape, expected } => write!(f, "{array} has shape {shape:?}, not {expected}"),
            CheckError::Missing { array } => write!(f, "the checkpoint has no {array}"),
            CheckError::Unused { arrays } => write!(f, "arrays the model has no use for: {}", arrays.join(", ")),
            CheckError::Refused { reason } => write!(f, "{reason}"),
        }
    }
}

impl std::error::Error for CheckError {}

impl From<CheckError> for mlx_rt::Error {
    fn from(error: CheckError) -> mlx_rt::Error {
        mlx_rt::Error::new(error.to_string())
    }
}

/// Whether `name` is `path` itself or below it in the tree of dotted names, as
/// [`mlx_rt::Params`] has it: `a.b.weight` is under `a.b` and under `a`, not under `a.bc`. Every
/// name is under the empty path.
pub fn is_under(name: &str, path: &str) -> bool {
    path.is_empty() || name == path || (name.starts_with(path) && name.as_bytes()[path.len()] == b'.')
}

/// A checkpoint as its configuration and the headers of its weight files describe it. See the
/// [module](self).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CheckpointFiles {
    /// The directory, or the one `.safetensors` file
    pub path: PathBuf,
    /// The text of `config.json`, or of the file's `config` metadata entry
    pub config: String,
    /// The configuration's `model_type`; empty if it has none
    pub model_type: String,
    /// The arrays of the files, in the order of their names
    pub arrays: Vec<StoredArray>,
    /// The bytes of the weight files together, their headers included
    pub file_bytes: u64,
    /// The quantization the configuration declares
    pub quantization: QuantizationConfig,
}

impl CheckpointFiles {
    /// The checkpoint at `path`, as [`Checkpoint::open`](crate::Checkpoint::open) takes it: a
    /// directory with `config.json` and the `.safetensors` files, or one `.safetensors` file
    /// with its configuration in its metadata under `config` (whose arrays named `ref.*` are
    /// left out). Reads the configuration and the files' headers, nothing else.
    pub fn open(path: impl AsRef<Path>) -> Result<CheckpointFiles, CheckError> {
        let path = path.as_ref();
        let files = |reason: String| CheckError::Files { path: path.to_path_buf(), reason };
        let headers = safetensors_headers(path).map_err(|e| files(e.message().to_string()))?;
        let directory = path.is_dir();
        let config = match directory {
            true => {
                let file = path.join("config.json");
                std::fs::read_to_string(&file)
                    .map_err(|e| CheckError::Config { reason: format!("{}: {e}", file.display()) })?
            }
            false => headers
                .first()
                .and_then(|header| header.metadata.get("config").cloned())
                .ok_or_else(|| CheckError::Config { reason: String::from("the file has no configuration") })?,
        };
        let mut arrays: Vec<StoredArray> = Vec::new();
        for header in &headers {
            for entry in &header.entries {
                if !directory && entry.name.starts_with("ref.") {
                    continue;
                }
                let dtype = Dtype::from_safetensors(&entry.dtype).ok_or_else(|| CheckError::ElementType {
                    array: entry.name.clone(),
                    file: header.path.clone(),
                    element_type: entry.dtype.clone(),
                })?;
                let bytes = entry.end - entry.begin;
                let sized = entry.shape.iter().try_fold(dtype.size() as u64, |bytes, &n| bytes.checked_mul(n));
                if sized != Some(bytes) {
                    return Err(CheckError::Files {
                        path: header.path.clone(),
                        reason: format!("{}: {bytes} bytes for shape {:?} of {dtype:?}", entry.name, entry.shape),
                    });
                }
                arrays.push(StoredArray {
                    name: entry.name.clone(),
                    dtype,
                    shape: entry.shape.clone(),
                    file: header.path.clone(),
                    offset: header.data + entry.begin,
                    bytes,
                });
            }
        }
        arrays.sort_by(|a, b| a.name.cmp(&b.name));
        if let Some(pair) = arrays.windows(2).find(|pair| pair[0].name == pair[1].name) {
            return Err(CheckError::Files {
                path: pair[1].file.clone(),
                reason: format!("{} is in {} as well", pair[1].name, pair[0].file.display()),
            });
        }
        let root: Value =
            serde_json::from_str(&config).map_err(|e| CheckError::Config { reason: format!("config.json: {e}") })?;
        let model_type = root["model_type"].as_str().unwrap_or("").to_string();
        let quantization = QuantizationConfig::from_config_json(&config).map_err(CheckError::config)?;
        Ok(CheckpointFiles {
            path: path.to_path_buf(),
            config,
            model_type,
            arrays,
            file_bytes: headers.iter().map(|header| header.bytes).sum(),
            quantization,
        })
    }

    /// The array of this name, if the files have it.
    pub fn get(&self, name: &str) -> Option<&StoredArray> {
        let at = self.arrays.binary_search_by(|array| array.name.as_str().cmp(name)).ok()?;
        Some(&self.arrays[at])
    }

    /// Whether the files have an array of this name.
    pub fn has(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// The arrays at and below `path` ([`is_under`]).
    pub fn under<'a>(&'a self, path: &'a str) -> impl Iterator<Item = &'a StoredArray> {
        self.arrays.iter().filter(move |array| is_under(&array.name, path))
    }

    /// Every array sorted into the part `place` gives for its name: the estimate of a loader
    /// that does with each array what `place` says. Parts of one kind held the same way are
    /// one; a part in the files comes out with nothing kept ([`LoadEstimate::keep`] sets it).
    pub fn sorted(&self, place: impl Fn(&str) -> (PartKind, Held)) -> LoadEstimate {
        let mut estimate = LoadEstimate::new(&self.model_type, self.file_bytes);
        for array in &self.arrays {
            let (kind, held) = place(&array.name);
            estimate.add(Part::new(kind, held, 1, array.bytes));
        }
        estimate
    }

    /// Checks every quantized layer the loader reads (`read` says of a layer's `scales` whether
    /// it does): a layer has `scales`, as in the loader, and is then one whose declared scheme
    /// is read and whose `weight`, `scales` and `biases` can be packed that way.
    pub fn check_packed(&self, read: impl Fn(&str) -> bool) -> Result<(), CheckError> {
        for scales in &self.arrays {
            let Some(layer) = scales.name.strip_suffix(".scales").filter(|_| read(&scales.name)) else { continue };
            let wrong = |reason: String| CheckError::Quantization { layer: layer.to_string(), reason };
            let weight = self
                .get(&format!("{layer}.weight"))
                .ok_or_else(|| CheckError::Missing { array: format!("{layer}.weight") })?;
            let scheme = match self.quantization.for_path(layer) {
                Ok(Some(scheme)) => scheme,
                Ok(None) => {
                    return Err(wrong(String::from(
                        "it has scales, so it is quantized, but no quantization was declared for it",
                    )))
                }
                Err(error) => return Err(wrong(error.message().to_string())),
            };
            let biases = self.has(&format!("{layer}.biases"));
            let fault = scheme.stored_fault((weight.dtype, &weight.shape), (scales.dtype, &scales.shape), biases);
            if let Some(why) = fault {
                return Err(wrong(format!("not packed as {scheme:?}: {why}")));
            }
        }
        Ok(())
    }

    /// Checks that the embedding table at `path` has `rows` rows of `width` values, plain or
    /// packed.
    pub fn check_embedding(&self, path: &str, rows: i32, width: i32) -> Result<(), CheckError> {
        let name = format!("{path}.weight");
        let weight = self.get(&name).ok_or_else(|| CheckError::Missing { array: name.clone() })?;
        let stored_width = match self.get(&format!("{path}.scales")) {
            // a packed table: its scales count the groups of a row
            Some(scales) => match self.quantization.for_path(path) {
                Ok(Some(scheme)) => scales.shape.last().map(|&groups| groups * scheme.group_size() as u64),
                // what check_packed reports
                _ => return Ok(()),
            },
            None => weight.shape.get(1).copied(),
        };
        if weight.shape.len() != 2 || weight.shape[0] != rows as u64 || stored_width != Some(width as u64) {
            return Err(CheckError::Shape {
                array: name,
                shape: weight.shape.clone(),
                expected: format!("{rows} rows of {width} values, as the configuration has them"),
            });
        }
        Ok(())
    }

    /// Checks that the files have the layers `path.0` to `path.{layers - 1}` and none after
    /// them.
    pub fn check_layers(&self, path: &str, layers: usize) -> Result<(), CheckError> {
        let mut found = vec![false; layers];
        let mut beyond = Vec::new();
        for array in self.under(path) {
            let rest = array.name[path.len()..].trim_start_matches('.');
            let Some(index) = rest.split('.').next().and_then(|index| index.parse::<usize>().ok()) else { continue };
            match found.get_mut(index) {
                Some(found) => *found = true,
                None => beyond.push(array.name.clone()),
            }
        }
        if let Some(index) = found.iter().position(|found| !found) {
            return Err(CheckError::Missing { array: format!("{path}.{index}") });
        }
        if !beyond.is_empty() {
            beyond.truncate(SHOWN);
            return Err(CheckError::Unused { arrays: beyond });
        }
        Ok(())
    }

    /// An error if the files have arrays under any of `paths`, which the loader neither takes
    /// nor leaves alone.
    pub fn check_unused(&self, paths: &[&str]) -> Result<(), CheckError> {
        let arrays: Vec<String> = self
            .arrays
            .iter()
            .filter(|array| paths.iter().any(|path| is_under(&array.name, path)))
            .take(SHOWN)
            .map(|array| array.name.clone())
            .collect();
        match arrays.is_empty() {
            true => Ok(()),
            false => Err(CheckError::Unused { arrays }),
        }
    }
}

/// The most names an error lists.
const SHOWN: usize = 20;

/// What a part of a checkpoint is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PartKind {
    /// The model itself: what is not one of the others
    Model,
    VisionTower,
    AudioTower,
    /// The stacks of a mixture of experts, where a loader can leave them in files
    Experts,
    /// A table whose rows are read from the files, such as Qwen4's n-gram table
    RowTable,
    /// A head that proposes tokens, such as Qwen4's multi-token-prediction head
    ProposalHead,
    /// A draft model, of files of its own
    DraftModel,
    /// Adapters loaded beside the model, of files of their own
    Adapters,
    /// Anything else the files have
    Other,
}

impl fmt::Display for PartKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            PartKind::Model => "model",
            PartKind::VisionTower => "vision tower",
            PartKind::AudioTower => "audio tower",
            PartKind::Experts => "experts",
            PartKind::RowTable => "row table",
            PartKind::ProposalHead => "proposal head",
            PartKind::DraftModel => "draft model",
            PartKind::Adapters => "adapters",
            PartKind::Other => "other",
        })
    }
}

/// Where a part of a checkpoint is once the model is loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Held {
    /// Read into memory by the loader, and there for as long as the model is
    Memory,
    /// Left in the files and read by parts when they are used. `kept` is the most of it that is
    /// held at a time once it has been used: the rows a table's cache keeps, the experts in use
    /// under their limit. Nothing of it is held when the loader returns.
    Files { kept: u64 },
    /// Left in the files and never read
    Unread,
}

/// A part of a checkpoint: arrays of one kind held one way.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Part {
    pub kind: PartKind,
    pub held: Held,
    /// How many arrays
    pub arrays: usize,
    /// The bytes they have in the files
    pub bytes: u64,
}

impl Part {
    pub fn new(kind: PartKind, held: Held, arrays: usize, bytes: u64) -> Part {
        Part { kind, held, arrays, bytes }
    }

    /// The arrays of the `.safetensors` files of another directory (or of one file), read into
    /// memory as they are stored: a draft model, an adapter.
    pub fn of_files(kind: PartKind, path: &Path) -> Result<Part, CheckError> {
        let headers = safetensors_headers(path)
            .map_err(|e| CheckError::Files { path: path.to_path_buf(), reason: e.message().to_string() })?;
        let entries = headers.iter().flat_map(|header| &header.entries);
        Ok(Part::new(kind, Held::Memory, entries.clone().count(), entries.map(|entry| entry.end - entry.begin).sum()))
    }
}

/// What a checkpoint takes once it is loaded with given options, by part. See the
/// [module](self) for what is counted and what is not.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LoadEstimate {
    pub model_type: String,
    /// The bytes of the checkpoint's weight files together, their headers included
    pub file_bytes: u64,
    /// The parts, in the order they were first met
    pub parts: Vec<Part>,
}

impl LoadEstimate {
    /// An estimate without parts.
    pub fn new(model_type: impl Into<String>, file_bytes: u64) -> LoadEstimate {
        LoadEstimate { model_type: model_type.into(), file_bytes, parts: Vec::new() }
    }

    /// Adds a part; to the part of its kind held the same way, if there is one.
    pub fn add(&mut self, part: Part) {
        let same = |held: &Held| std::mem::discriminant(held) == std::mem::discriminant(&part.held);
        match self.parts.iter_mut().find(|known| known.kind == part.kind && same(&known.held)) {
            Some(known) => {
                known.arrays += part.arrays;
                known.bytes += part.bytes;
                if let (Held::Files { kept }, Held::Files { kept: more }) = (&mut known.held, part.held) {
                    *kept = kept.saturating_add(more);
                }
            }
            None => self.parts.push(part),
        }
    }

    /// Says how much of the parts of `kind` that are left in the files is held at a time: `kept`
    /// bytes, or all of a part that is shorter.
    pub fn keep(&mut self, kind: PartKind, kept: u64) {
        for part in self.parts.iter_mut().filter(|part| part.kind == kind) {
            if let Held::Files { kept: held } = &mut part.held {
                *held = kept.min(part.bytes);
            }
        }
    }

    /// The part of `kind` held as `held` is (whatever a part in the files keeps), if there is
    /// one.
    pub fn part(&self, kind: PartKind, held: Held) -> Option<&Part> {
        self.parts
            .iter()
            .find(|part| part.kind == kind && std::mem::discriminant(&part.held) == std::mem::discriminant(&held))
    }

    /// The bytes of weights in memory when the loader returns, and for as long as the model is
    /// loaded: the parts held in [`Held::Memory`], at the bytes they have in the files.
    ///
    /// The loaders keep a stored matrix as it is stored, so this is what the model's arrays
    /// take but for vectors: the constants a model computes when it is built, which are in no
    /// file, and the weights of Qwen4's norms, which are kept in float32 whatever the files
    /// have (megabytes of Qwen4-35B-A3B together). On
    /// the published checkpoints measured it is within 0.1 % of what MLX then holds for live
    /// arrays ([`mlx_rt::memory::active`]) and of the buffers
    /// [`BatchModel::weight_bytes`](mlx_rt::serve::BatchModel::weight_bytes) counts, in every
    /// mode of the loaders; the target is 0.5 % (`docs/design.md`, 9e, has the table).
    pub fn resident_bytes(&self) -> u64 {
        self.parts.iter().filter(|part| part.held == Held::Memory).map(|part| part.bytes).sum()
    }

    /// The bytes left in the files and read by parts when they are used.
    pub fn in_files_bytes(&self) -> u64 {
        self.parts.iter().filter(|part| matches!(part.held, Held::Files { .. })).map(|part| part.bytes).sum()
    }

    /// The most of [`LoadEstimate::in_files_bytes`] that is held at a time once the model has
    /// been used. None of it is held when the loader returns.
    pub fn kept_bytes(&self) -> u64 {
        self.parts
            .iter()
            .map(|part| match part.held {
                Held::Files { kept } => kept.min(part.bytes),
                _ => 0,
            })
            .sum()
    }

    /// The bytes left in the files and never read.
    pub fn unread_bytes(&self) -> u64 {
        self.parts.iter().filter(|part| part.held == Held::Unread).map(|part| part.bytes).sum()
    }

    /// The most the weights hold: [`LoadEstimate::resident_bytes`] and
    /// [`LoadEstimate::kept_bytes`]. What a program compares with the memory it has, leaving
    /// room for what is not weights (see the [module](self)).
    pub fn held_bytes(&self) -> u64 {
        self.resident_bytes().saturating_add(self.kept_bytes())
    }
}

/// Bytes as GiB with two decimals.
fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// A line for the total and one for each part.
impl fmt::Display for LoadEstimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: weights of {} in files; {} in memory once loaded",
            self.model_type,
            gib(self.file_bytes),
            gib(self.resident_bytes())
        )?;
        if self.in_files_bytes() > 0 {
            write!(
                f,
                ", {} left in the files and read when used (at most {} of it held)",
                gib(self.in_files_bytes()),
                gib(self.kept_bytes())
            )?;
        }
        if self.unread_bytes() > 0 {
            write!(f, ", {} unread", gib(self.unread_bytes()))?;
        }
        for part in &self.parts {
            let held = match part.held {
                Held::Memory => String::from("in memory"),
                Held::Files { kept } => format!("in the files, at most {} held", gib(kept.min(part.bytes))),
                Held::Unread => String::from("unread"),
            };
            write!(f, "\n  {}: {} in {} arrays, {held}", part.kind, gib(part.bytes), part.arrays)?;
        }
        Ok(())
    }
}
