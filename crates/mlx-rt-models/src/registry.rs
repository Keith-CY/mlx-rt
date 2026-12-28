//! Checkpoints to models by their `model_type`: the [`Registry`], and what a loader takes and
//! gives back.
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use mlx_rt::lora::AdapterRef;
use mlx_rt::serve::{Ask, Batch, BatchModel, CacheView, DraftRow, LayerCache, MediaPlaces, Pick};
use mlx_rt::{load_safetensors, Array, Cx, Error, Params, QuantizationConfig, Result};
use serde_json::Value;

use crate::estimate::{CheckError, CheckpointFiles, LoadEstimate};

/// A checkpoint as a loader reads it. Its arrays are not read from the disk until they are
/// evaluated ([`Params`]), and they stay on the thread that opened it.
pub struct Checkpoint {
    /// The directory, or the one `.safetensors` file
    pub path: PathBuf,
    /// The text of `config.json`, or of the file's `config` metadata entry
    pub config: String,
    /// The configuration's `model_type`, which picks the loader; empty if it has none
    pub model_type: String,
    /// The arrays, with the quantization the configuration declares
    pub params: Params,
}

impl Checkpoint {
    /// A directory in MLX's format (`config.json` and the `.safetensors` files), or one
    /// `.safetensors` file whose metadata has the configuration under `config`, as the small test
    /// models of this crate do (their arrays named `ref.*`, the references of a test, are left
    /// out).
    ///
    /// A checkpoint whose configuration declares no quantization (no `quantization` and no
    /// `quantization_config`) has its plain matrices looked at as they are loaded: one of ternary
    /// groups, a ternary model stored unpacked, is packed exactly as 2-bit affine groups
    /// ([`Params::with_ternary_packing`]). A checkpoint that declares a quantization is read as
    /// it declares, a ternary one in MLX's 2-bit format included.
    pub fn open(path: impl AsRef<Path>) -> Result<Checkpoint> {
        let path = path.as_ref();
        let (config, params) = if path.is_dir() {
            let file = path.join("config.json");
            let text = std::fs::read_to_string(&file).map_err(|e| Error::new(format!("{}: {e}", file.display())))?;
            (text, Params::from_dir(path)?)
        } else {
            let (mut arrays, mut metadata) = load_safetensors(path)?;
            arrays.retain(|name, _| !name.starts_with("ref."));
            let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
            let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config)?);
            (config, params)
        };
        let root: Value = serde_json::from_str(&config).map_err(|e| Error::new(format!("config.json: {e}")))?;
        let model_type = root["model_type"].as_str().unwrap_or("").to_string();
        // A checkpoint that declares no quantization may be a ternary model stored unpacked:
        // its plain matrices of ternary groups are packed, exactly, as they are loaded.
        let declared = ["quantization", "quantization_config"].iter().any(|key| !root[*key].is_null());
        let params = params.with_ternary_packing(!declared);
        Ok(Checkpoint { path: path.to_path_buf(), config, model_type, params })
    }
}

/// What a loader is asked for beside the weights.
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// Adapters (LoRA, DoRA) to load beside the weights ([`mlx_rt::lora`]): a name for each and
    /// its directory, as mlx-lm or PEFT writes it. A loader whose architecture takes no adapters
    /// refuses any.
    pub adapters: Vec<(String, PathBuf)>,
}

/// An adapter loaded beside the model, by the name it was asked for under.
pub struct NamedAdapter {
    pub name: String,
    pub dir: PathBuf,
    pub adapter: AdapterRef,
    /// The bytes of its arrays
    pub bytes: usize,
}

/// What a loader gives back: the model as the batcher takes it, its vision tower if it has one,
/// and the adapters of [`LoadOptions::adapters`], loaded.
pub struct Loaded {
    pub model: AnyModel,
    pub vision: Option<Vision>,
    pub adapters: Vec<NamedAdapter>,
}

impl Loaded {
    /// A model with no vision tower and no adapters.
    pub fn new(model: impl BatchModel) -> Loaded {
        Loaded { model: AnyModel::new(model), vision: None, adapters: Vec::new() }
    }
}

/// A model of any architecture, as [`mlx_rt::serve::Batcher::spawn`] takes it: every method of
/// [`BatchModel`] goes to the model inside, those with a default included.
pub struct AnyModel(Box<dyn BatchModel>);

impl AnyModel {
    pub fn new(model: impl BatchModel) -> AnyModel {
        AnyModel(Box::new(model))
    }
}

impl BatchModel for AnyModel {
    fn layers(&self) -> Vec<LayerCache> {
        self.0.layers()
    }

    fn fingerprint(&self) -> [u8; 16] {
        self.0.fingerprint()
    }

    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        self.0.forward(cx, batch, cache)
    }

    fn weight_bytes(&self) -> usize {
        self.0.weight_bytes()
    }

    fn keeps_state_inside(&self) -> bool {
        self.0.keeps_state_inside()
    }

    fn settles_state(&self) -> bool {
        self.0.settles_state()
    }

    fn settle_state(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>, stay: &Array) -> Result<()> {
        self.0.settle_state(cx, batch, cache, stay)
    }

    fn reads_token_ids(&self) -> bool {
        self.0.reads_token_ids()
    }

    fn history(&self) -> usize {
        self.0.history()
    }

    fn admitted(&self, tokens: &[u32], cached: usize) {
        self.0.admitted(tokens, cached)
    }

    fn proposes(&self) -> bool {
        self.0.proposes()
    }

    fn propose(
        &self,
        cx: &mut Cx<'_>,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        picked: &Array,
        wanted: &[usize],
    ) -> Result<Option<Array>> {
        self.0.propose(cx, batch, cache, picked, wanted)
    }

    fn proposes_further(&self) -> bool {
        self.0.proposes_further()
    }

    fn proposal_state(&self, cache: &CacheView<'_>) -> Option<Array> {
        self.0.proposal_state(cache)
    }

    fn propose_further(
        &self,
        cx: &mut Cx<'_>,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        state: &Array,
        depth: usize,
    ) -> Result<Option<(Array, Array)>> {
        self.0.propose_further(cx, batch, cache, state, depth)
    }

    fn drafts(&self) -> bool {
        self.0.drafts()
    }

    fn draft(&self, cx: &mut Cx<'_>, asks: &[Ask<'_>], rows: &[DraftRow], pick: Pick<'_>) -> Result<Vec<Vec<u32>>> {
        self.0.draft(cx, asks, rows, pick)
    }

    fn idle_work_helps(&self) -> bool {
        self.0.idle_work_helps()
    }
}

/// The tokens that stand for an image in a prompt. The chat template writes `image` once where an
/// image goes; the prompt then has, in its place, `begin`, `image` once for each of the image's
/// soft tokens (whose embeddings the vision tower makes), and `end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageTokens {
    pub image: u32,
    pub begin: u32,
    pub end: u32,
}

/// An image as a vision tower takes it.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedImage {
    pub height: usize,
    pub width: usize,
    /// `[3, height, width]`: the channels first
    pub pixels: Vec<f32>,
    /// The tokens the tower makes of it
    pub soft_tokens: usize,
    /// Where the model's rotary encoding has those tokens, for a model that places an image's
    /// tokens on several axes ([`mlx_rt::serve::Media::places`]); `None` for a model that counts
    /// them one after another as it does text
    pub places: Option<MediaPlaces>,
}

/// How a model with a vision tower reads image files, on any thread: what can be done before the
/// tower, which stays with the model.
pub trait ImageReader: Send + Sync {
    /// A PNG or JPEG file, decoded and prepared as the model's processor prepares it.
    fn prepare(&self, file: &[u8]) -> Result<PreparedImage>;

    /// Whether an image's tokens attend to one another in both directions
    /// ([`mlx_rt::serve::Media::bidirectional`]). They do not, unless a model says so.
    fn bidirectional(&self) -> bool {
        false
    }

    /// The tokens that stand for an image in a prompt.
    fn tokens(&self) -> ImageTokens;
}

/// A vision tower, on the thread that holds the model: an image in, the embeddings of its soft
/// tokens out, `[soft tokens, hidden]` in the text model's width.
pub trait ImageEncoder: 'static {
    fn encode(&self, image: &PreparedImage) -> Result<Array>;
}

/// A model's vision tower and how it reads images. Its weights count in the model's
/// [`BatchModel::weight_bytes`].
pub struct Vision {
    pub encoder: Box<dyn ImageEncoder>,
    pub reader: Arc<dyn ImageReader>,
}

/// Builds the model of a checkpoint, on the thread that is to hold its arrays (the batcher's
/// [`mlx_rt::Worker`]).
pub type Loader = Arc<dyn Fn(Checkpoint, &LoadOptions) -> Result<Loaded> + Send + Sync>;

/// Tells what a loader would hold of a checkpoint, from the headers of its files
/// ([`crate::estimate`]): on any thread, without MLX.
pub type Estimator =
    Arc<dyn Fn(&CheckpointFiles, &LoadOptions) -> std::result::Result<LoadEstimate, CheckError> + Send + Sync>;

/// A loader for each `model_type`, and an estimator of what the loader holds. See the crate's
/// documentation.
#[derive(Clone, Default)]
pub struct Registry {
    loaders: BTreeMap<String, Loader>,
    estimators: BTreeMap<String, Estimator>,
}

impl Registry {
    /// A registry without any architecture.
    pub fn new() -> Registry {
        Registry::default()
    }

    /// The architectures of this crate that its features compiled in, by every `model_type` each
    /// reads. The encoder's `model_type` ([`crate::embedding_gemma2`]) has a loader that fails,
    /// saying that the model is not one the batcher runs. Qwen3-ASR's is its text decoder
    /// ([`crate::qwen3_asr::load`]).
    pub fn builtin() -> Registry {
        #[allow(unused_mut)]
        let mut registry = Registry::new();
        #[cfg(feature = "qwen35")]
        for model_type in crate::qwen35::MODEL_TYPES {
            registry.register(*model_type, crate::qwen35::load);
            registry.register_estimator(*model_type, crate::qwen35::estimate);
        }
        #[cfg(feature = "qwen4")]
        for model_type in crate::qwen4::MODEL_TYPES {
            registry.register(*model_type, crate::qwen4::load);
            registry.register_estimator(*model_type, crate::qwen4::estimate);
        }
        #[cfg(feature = "gemma4")]
        for model_type in crate::gemma4::MODEL_TYPES {
            registry.register(*model_type, crate::gemma4::load);
            registry.register_estimator(*model_type, crate::gemma4::estimate);
        }
        #[cfg(feature = "embedding_gemma2")]
        for model_type in crate::embedding_gemma2::MODEL_TYPES {
            registry.register(*model_type, crate::embedding_gemma2::load);
            registry.register_estimator(*model_type, crate::embedding_gemma2::estimate);
        }
        #[cfg(feature = "qwen3_asr")]
        for model_type in crate::qwen3_asr::MODEL_TYPES {
            registry.register(*model_type, crate::qwen3_asr::load);
            registry.register_estimator(*model_type, crate::qwen3_asr::estimate);
        }
        registry
    }

    /// Makes `estimator` the one for checkpoints of `model_type`, and returns the one it
    /// replaces. A program that registers a loader with options of its own registers the
    /// estimator with the same options beside it, so that the two agree:
    ///
    /// ```
    /// # #[cfg(feature = "qwen4")] {
    /// use mlx_rt_models::{qwen4, LoadOptions, Registry};
    ///
    /// let options = qwen4::Options::new().mtp(true).text_only(true);
    /// let mut registry = Registry::builtin();
    /// for model_type in qwen4::MODEL_TYPES {
    ///     let (load, estimate) = (options.clone(), options.clone());
    ///     registry.register(*model_type, move |checkpoint, o: &LoadOptions| qwen4::load_with(checkpoint, o, &load));
    ///     registry.register_estimator(*model_type, move |files, o| qwen4::estimate_with(files, o, &estimate));
    /// }
    /// # }
    /// ```
    pub fn register_estimator<F>(&mut self, model_type: impl Into<String>, estimator: F) -> Option<Estimator>
    where
        F: Fn(&CheckpointFiles, &LoadOptions) -> std::result::Result<LoadEstimate, CheckError> + Send + Sync + 'static,
    {
        self.estimators.insert(model_type.into(), Arc::new(estimator))
    }

    /// The estimator for checkpoints of `model_type`.
    pub fn estimator(&self, model_type: &str) -> Option<&Estimator> {
        self.estimators.get(model_type)
    }

    /// What loading the checkpoint `files` with `options` would hold, by the estimator of its
    /// `model_type`; an error for a checkpoint the loader would refuse or misread
    /// ([`crate::estimate`]). A `model_type` nothing was registered for is
    /// [`CheckError::UnknownModelType`]; one with a loader alone, [`CheckError::NoEstimator`].
    pub fn estimate_files(
        &self,
        files: &CheckpointFiles,
        options: &LoadOptions,
    ) -> std::result::Result<LoadEstimate, CheckError> {
        let model_type = files.model_type.as_str();
        match self.estimators.get(model_type) {
            Some(estimator) => estimator(files, options),
            None if model_type.is_empty() => Err(CheckError::NoModelType),
            None if self.loaders.contains_key(model_type) => {
                Err(CheckError::NoEstimator { model_type: model_type.to_string() })
            }
            None => Err(CheckError::UnknownModelType {
                model_type: model_type.to_string(),
                known: self.model_types().map(String::from).collect(),
            }),
        }
    }

    /// [`Registry::estimate_files`] of a checkpoint directory or file
    /// ([`CheckpointFiles::open`]): what [`Registry::load`] of the same path with the same
    /// options would hold, told from the configuration and the headers of the weight files. On
    /// any thread; no weight is read.
    pub fn estimate(
        &self,
        path: impl AsRef<Path>,
        options: &LoadOptions,
    ) -> std::result::Result<LoadEstimate, CheckError> {
        self.estimate_files(&CheckpointFiles::open(path)?, options)
    }

    /// Makes `loader` the one for checkpoints of `model_type`, and returns the one it replaces.
    pub fn register<F>(&mut self, model_type: impl Into<String>, loader: F) -> Option<Loader>
    where
        F: Fn(Checkpoint, &LoadOptions) -> Result<Loaded> + Send + Sync + 'static,
    {
        self.loaders.insert(model_type.into(), Arc::new(loader))
    }

    /// The loader for checkpoints of `model_type`.
    pub fn loader(&self, model_type: &str) -> Option<&Loader> {
        self.loaders.get(model_type)
    }

    /// The `model_type`s there is a loader for, in order.
    pub fn model_types(&self) -> impl Iterator<Item = &str> {
        self.loaders.keys().map(String::as_str)
    }

    /// The model of a checkpoint opened already, by the loader of its `model_type`.
    pub fn load_checkpoint(&self, checkpoint: Checkpoint, options: &LoadOptions) -> Result<Loaded> {
        let Some(loader) = self.loaders.get(&checkpoint.model_type) else {
            let path = checkpoint.path.display();
            let known = self.model_types().collect::<Vec<_>>().join(", ");
            return Err(Error::new(match checkpoint.model_type.as_str() {
                "" => format!("{path}: the configuration has no model_type"),
                other => format!("{path}: no loader for model_type {other} (there are loaders for: {known})"),
            }));
        };
        loader(checkpoint, options)
    }

    /// The model of a checkpoint directory or file ([`Checkpoint::open`]), by the loader of its
    /// `model_type`. Called on the thread that is to hold the model's arrays.
    pub fn load(&self, path: impl AsRef<Path>, options: &LoadOptions) -> Result<Loaded> {
        self.load_checkpoint(Checkpoint::open(path)?, options)
    }
}

impl fmt::Debug for Registry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Registry").field("model_types", &self.loaders.keys().collect::<Vec<_>>()).finish()
    }
}
