//! Qwen4 from a checkpoint, as the [`Registry`](crate::Registry) loads it, and the two layouts of
//! names a checkpoint in MLX's format comes in.
use std::path::PathBuf;

use mlx_rt::{weights_fingerprint, Dtype, Error, Parameters, Params, Result, StoredArrays};

use super::config::Config;
use super::dflash::Dflash;
use super::hash::NgramHash;
use super::image::{ImageOptions, Reader};
use super::mapped::ExpertFiles;
use super::model::Model;
use super::ple::TableOptions;
use super::served::Served;
use super::vision::{Vision as Tower, VisionConfig};
use crate::{Checkpoint, LoadOptions, Loaded, Vision};

/// The `model_type`s of the checkpoints [`load`] reads: one text model under three names.
pub const MODEL_TYPES: &[&str] = &["qwen4_moe", "qwen4_moe_text", "qwen4_exp"];

/// How a checkpoint names and stores the model's arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// mlx-vlm's: `language_model.model.layers...`; a hyper-connection's inject projection under
    /// `block_inject_weight`; the n-gram table in equal parts, `ngram_embedding.shards.{i}`; a
    /// norm's weight stored as its difference from one
    Vlm,
    /// mlx-lm's: `model.layers...`; the inject projection's rows after the down projection's; one
    /// table per hash head, `ngram_embedding.{head}`; a norm's weight stored as it multiplies
    Lm,
}

impl Layout {
    /// The layout of the checkpoint `params`, by where its embedding table is.
    pub fn of(params: &Params) -> Result<Layout> {
        let has = |path: &str| ["weight", "scales"].iter().any(|name| params.sub(path).contains(name));
        if has("language_model.model.embed_tokens") {
            Ok(Layout::Vlm)
        } else if has("model.embed_tokens") {
            Ok(Layout::Lm)
        } else {
            Err(Error::new(
                "the checkpoint has neither language_model.model.embed_tokens nor model.embed_tokens: \
                 not a layout of Qwen4 this crate reads",
            ))
        }
    }

    /// The part of the checkpoint the text model's `model` and `lm_head` are under.
    pub(crate) fn root(self, params: &Params) -> Params {
        match self {
            Layout::Vlm => params.sub("language_model"),
            Layout::Lm => params.sub(""),
        }
    }

    /// Declares what a published checkpoint has beside the text model left alone: the vision
    /// tower and the multi-token-prediction head, neither of which is read into memory.
    pub(crate) fn ignore_unused(self, params: &Params) {
        for name in ["vision_tower", "mtp", "model.vision_tower", "model.visual", "model.mtp", "language_model.mtp"] {
            params.ignore(name);
        }
    }

    /// The path of the table of the n-gram layer at `ple`, and its arrays declared left alone:
    /// they stay in the files.
    pub(crate) fn table_path(self, ple: &Params) -> String {
        let table = ple.sub("ple_embedding").sub("ngram_embedding");
        ple.sub("ple_embedding").ignore("ngram_embedding");
        table.path().to_string()
    }

    /// Checks the constants of the hash a checkpoint stores beside its table against those
    /// computed from the configuration, where it stores them: the multipliers, and each head's
    /// number of rows and first row.
    pub(crate) fn check_hash(self, ple: &Params, hash: &NgramHash) -> Result<()> {
        let stored = ple.sub("ple_embedding");
        let checks: [(&str, &[u64]); 3] = [
            ("layer_multipliers", hash.multipliers()),
            ("ngram_heads_vocab_sizes", hash.sizes()),
            ("ngram_heads_offsets", hash.offsets()),
        ];
        for (name, computed) in checks {
            let Some(array) = stored.take_optional(name) else { continue };
            let values: Vec<i64> = array.astype(Dtype::Int64)?.reshape(&[-1])?.to_vec()?;
            if values.len() != computed.len() || values.iter().zip(computed).any(|(&a, &b)| a as u64 != b) {
                return Err(Error::new(format!(
                    "{}.{name} is {values:?}, and the configuration gives {computed:?}",
                    stored.path()
                )));
            }
        }
        Ok(())
    }
}

/// What [`load_with`] is asked for beside [`LoadOptions`].
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Options {
    /// Reads the checkpoint's multi-token-prediction head, where it has one, and proposes
    /// tokens with it ([`super::mtp`]): of use in a batcher whose speculation takes a model's
    /// proposals ([`mlx_rt::serve::ModelProposer`]). The head's weights are in memory then
    /// (about 0.5 GB for Qwen4-35B-A3B), and the cache has three more entries. Off by default.
    pub mtp: bool,
    /// How the n-gram table is read from the files: its row cache, its readers, a file of
    /// records in place of the checkpoint's arrays.
    pub table: TableOptions,
    /// The directory of a DFlash2 draft model made for this checkpoint ([`super::dflash`]): the
    /// model then guesses several tokens of a sequence at once, of use in a batcher whose
    /// speculation takes a model's proposals ([`mlx_rt::serve::ModelProposer`]). The draft's
    /// weights are in memory then (about 0.8 GB for Qwen4-35B-A3B's). None by default.
    pub draft: Option<PathBuf>,
    /// With a draft model: its guesses end where its own chance that they all hold falls below
    /// this ([`super::dflash::Dflash::set_floor`]). 0, the default, ends none.
    pub draft_floor: f32,
    /// With a draft model: a sequence whose drafts of late held fewer than this many guesses
    /// goes without drafts for some steps ([`super::dflash::Dflash::set_rest`]). 0, the default,
    /// never rests.
    pub draft_rest: f32,
    /// With a draft model: the bits its matrices are packed to as they are read
    /// ([`super::dflash::Dflash::load_packed`]). None, the default, leaves them as stored.
    pub draft_bits: Option<i32>,
    /// Leaves the experts in files and reads them where they lie ([`super::mapped`]), keeping
    /// the experts in use under a limit. None, the default, reads them all into memory.
    pub experts: Option<ExpertFiles>,
    /// With the experts in files: the experts a pass picks are put in the slots of stacks and
    /// computed as experts in memory are ([`Config::experts_slots`], with
    /// [`Config::experts_slots_from`] left to choose). The same values bit for bit; reading
    /// prompts is faster. Off by default.
    pub experts_slots: bool,
    /// With the experts in files: what is done about the experts that are not in the system's
    /// file cache when a pass picks them ([`Config::experts_reading`]). None, the default,
    /// leaves the configuration's: they are read into the cache before they are computed.
    /// `Some(MappedReading::default())` leaves them to their page faults.
    pub experts_reading: Option<mlx_rt::MappedReading>,
    /// Leaves the checkpoint's vision tower in the files: the model then reads no images. Off by
    /// default: the tower of a checkpoint that has one is in memory (about 0.8 GB for
    /// Qwen4-35B-A3B).
    pub text_only: bool,
    /// The most tokens an image is made into ([`ImageOptions::with_soft_token_cap`]): a larger
    /// image is reduced. None, the default, leaves the checkpoint's own limit (16,384 tokens for
    /// Qwen4-35B-A3B).
    pub image_tokens: Option<usize>,
}

impl Options {
    pub fn new() -> Options {
        Options::default()
    }

    /// With or without the multi-token-prediction head.
    pub fn mtp(mut self, mtp: bool) -> Options {
        self.mtp = mtp;
        self
    }

    /// Without the vision tower, or with it.
    pub fn text_only(mut self, text_only: bool) -> Options {
        self.text_only = text_only;
        self
    }

    /// With at most `tokens` tokens to an image, or the checkpoint's own limit.
    pub fn image_tokens(mut self, tokens: Option<usize>) -> Options {
        self.image_tokens = tokens;
        self
    }

    /// With the draft model of the directory `draft`, or without one.
    pub fn draft(mut self, draft: Option<PathBuf>) -> Options {
        self.draft = draft;
        self
    }

    /// The draft model's guesses end below this chance that they hold.
    pub fn draft_floor(mut self, floor: f32) -> Options {
        self.draft_floor = floor;
        self
    }

    /// A sequence whose drafts held fewer than this many guesses goes without for some steps.
    pub fn draft_rest(mut self, tokens: f32) -> Options {
        self.draft_rest = tokens;
        self
    }

    /// The draft model's matrices packed to `bits` an element, or as stored.
    pub fn draft_bits(mut self, bits: Option<i32>) -> Options {
        self.draft_bits = bits;
        self
    }

    /// With the experts read where they lie in files, or all in memory.
    pub fn experts(mut self, experts: Option<ExpertFiles>) -> Options {
        self.experts = experts;
        self
    }

    /// With the experts in files put in slots for the passes that gain by it, or one after the
    /// other on every pass.
    pub fn experts_slots(mut self, slots: bool) -> Options {
        self.experts_slots = slots;
        self
    }

    /// With the experts in files that are not in the file cache read as `reading` says, or as
    /// the configuration has them read.
    pub fn experts_reading(mut self, reading: Option<mlx_rt::MappedReading>) -> Options {
        self.experts_reading = reading;
        self
    }

    /// With the n-gram table read as `table` says.
    pub fn table(mut self, table: TableOptions) -> Options {
        self.table = table;
        self
    }
}

/// The text model of a checkpoint, evaluated: the model the batcher takes ([`Served`]), whose
/// fingerprint names the checkpoint's files. The n-gram table stays in the files.
pub fn load(checkpoint: Checkpoint, options: &LoadOptions) -> Result<Loaded> {
    load_with(checkpoint, options, &Options::default())
}

/// [`load`] with Qwen4's own options: register it in a [`Registry`](crate::Registry) under
/// [`MODEL_TYPES`] in place of [`load`] to serve the model with them.
pub fn load_with(checkpoint: Checkpoint, options: &LoadOptions, qwen4: &Options) -> Result<Loaded> {
    if let Some((name, _)) = options.adapters.first() {
        return Err(Error::new(format!("adapter {name}: adapters are not written for Qwen4")));
    }
    let Checkpoint { path, config, params, .. } = checkpoint;
    let stored = match path.is_dir() {
        true => StoredArrays::from_dir(&path)?,
        false => StoredArrays::open(&[&path])?,
    };
    // the tower's arrays are taken before the text model declares what it leaves in the files
    let vision = match (qwen4.text_only, VisionConfig::from_json(&config)?) {
        (false, Some(vision)) if params.sub("vision_tower").contains("patch_embed.proj.weight") => {
            let tower = Tower::new(&vision, &params)?;
            let mut options = ImageOptions::new(
                vision.patch_size as usize,
                vision.merge as usize,
                vision.temporal_patch_size as usize,
            );
            let preprocessor = match path.is_dir() {
                true => path.join("preprocessor_config.json"),
                false => path.with_file_name("preprocessor_config.json"),
            };
            if let Ok(text) = std::fs::read_to_string(preprocessor) {
                options = options.with_preprocessor_config(&text)?;
            }
            if let Some(tokens) = qwen4.image_tokens {
                options = options.with_soft_token_cap(tokens);
            }
            Some((tower, Reader::new(options, vision.tokens())))
        }
        _ => None,
    };
    let mut config = Config::from_json(&config)?;
    config.experts_slots = qwen4.experts_slots;
    if let Some(reading) = qwen4.experts_reading {
        config.experts_reading = reading;
    }
    let mut model = Model::load_mapped(&config, &params, &stored, qwen4.mtp, &qwen4.table, qwen4.experts.as_ref())?;
    params.finish()?;
    model.eval()?;
    if let Some(dir) = &qwen4.draft {
        let config = &model.config;
        let (layers, hidden, vocabulary) = (config.layers, config.hidden_size, config.vocab_size);
        let draft = Dflash::load_packed(dir, layers, hidden, vocabulary, model.dtype, qwen4.draft_bits)?;
        draft.set_floor(qwen4.draft_floor);
        draft.set_rest(qwen4.draft_rest);
        model.set_draft(draft);
        model.warm_draft()?;
    }
    let mut served = Served::new(model, weights_fingerprint(&path)?)?;
    let vision = match vision {
        Some((tower, reader)) => {
            tower.eval()?;
            served = served.with_more_weights(&tower)?;
            Some(Vision { encoder: Box::new(tower), reader })
        }
        None => None,
    };
    Ok(Loaded { vision, ..Loaded::new(served) })
}
