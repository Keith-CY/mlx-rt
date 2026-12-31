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
use super::moe::{STACKS, STACK_NAMES};
use super::mtp::Mtp;
use super::ple::{Table, TableOptions};
use super::served::Served;
use super::shortlist::ShortlistUse;
use super::vision::{Vision as Tower, VisionConfig};
use crate::estimate::{is_under, CheckError, CheckpointFiles, Held, LoadEstimate, Part, PartKind};
use crate::{Checkpoint, LoadOptions, Loaded, Vision};

/// The `model_type`s of the checkpoints [`load`] reads: one text model under three names.
pub const MODEL_TYPES: &[&str] = &["qwen4_moe", "qwen4_moe_text", "qwen4_exp"];

/// The vision tower [`load`] reads.
const TOWER: &str = "vision_tower";

/// What a published checkpoint has that no loader of this crate reads.
const UNREAD: &[&str] = &["model.vision_tower", "model.visual"];

/// Where an n-gram layer (`layers.{i}.ple`) has its table, which stays in the files.
const TABLE: &str = "ple_embedding.ngram_embedding";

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
        Layout::of_names(|name| params.contains(name))
    }

    /// [`Layout::of`] for a checkpoint that has the arrays `named` says it has.
    pub(crate) fn of_names(named: impl Fn(&str) -> bool) -> Result<Layout> {
        let has = |path: &str| ["weight", "scales"].iter().any(|name| named(&format!("{path}.{name}")));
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
        params.sub(self.root_path())
    }

    /// The path of [`Layout::root`]; empty for the checkpoint itself.
    pub(crate) fn root_path(self) -> &'static str {
        match self {
            Layout::Vlm => "language_model",
            Layout::Lm => "",
        }
    }

    /// Declares what a published checkpoint has beside the text model left alone: the vision
    /// tower and the multi-token-prediction head, neither of which is read into memory.
    pub(crate) fn ignore_unused(self, params: &Params) {
        for name in [TOWER].iter().chain(&Mtp::PATHS).chain(UNREAD) {
            params.ignore(name);
        }
    }

    /// The path of the table of the n-gram layer at `ple`, and its arrays declared left alone:
    /// they stay in the files.
    pub(crate) fn table_path(self, ple: &Params) -> String {
        ple.ignore(TABLE);
        ple.sub(TABLE).path().to_string()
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
    /// With the head: the most tokens it scores, in place of the whole vocabulary: a list of
    /// the tokens the model has read and picked, used while its picks are in it
    /// ([`Model::shortlist_proposals`](super::model::Model::shortlist_proposals),
    /// [`super::shortlist`]). What the model gives out is the same; the head's step is shorter
    /// where the output layer is a large part of it. None, the default, for the whole vocabulary.
    pub mtp_rows: Option<usize>,
    /// Where the use of the head's list is counted ([`Options::mtp_rows`]), for whoever loads
    /// the model to ask. None by default.
    pub mtp_rows_watch: Option<ShortlistUse>,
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
    /// Leaves the input embedding table in the checkpoint's files and reads the rows of a
    /// pass's tokens from them ([`Config::embedding_in_files`]), to save memory: the table is
    /// not held (0.54 GB of Qwen4-35B-A3B packed in 4 bits). The same values bit for bit. A
    /// pass costs a read of its tokens' rows, and a step that proposes a token with the
    /// multi-token-prediction head is evaluated up to its token before the head is built:
    /// 0.4 to 0.5 ms more a decoding step on that model (docs/bench.md). Not with a draft model
    /// ([`Options::draft`]), which reads the table in memory. Off by default.
    pub embedding_in_files: bool,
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

    /// With the head: the most tokens it scores, or `None` for the whole vocabulary
    /// ([`Options::mtp_rows`]).
    pub fn mtp_rows(mut self, rows: Option<usize>) -> Options {
        self.mtp_rows = rows;
        self
    }

    /// Where the use of the head's list is counted ([`Options::mtp_rows_watch`]).
    pub fn mtp_rows_watch(mut self, watch: Option<ShortlistUse>) -> Options {
        self.mtp_rows_watch = watch;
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

    /// With the input embedding table left in the files and read by row, or in memory.
    pub fn embedding_in_files(mut self, in_files: bool) -> Options {
        self.embedding_in_files = in_files;
        self
    }

    /// With the n-gram table read as `table` says.
    pub fn table(mut self, table: TableOptions) -> Options {
        self.table = table;
        self
    }
}

/// Why [`load_with`] refuses `options`, if it does.
fn refused(options: &LoadOptions, qwen4: &Options) -> Option<String> {
    if qwen4.embedding_in_files && qwen4.draft.is_some() {
        return Some(String::from(
            "a draft model reads the embedding table in memory: not with the table left in the files",
        ));
    }
    let (name, _) = options.adapters.first()?;
    Some(format!("adapter {name}: adapters are not written for Qwen4"))
}

/// The array a checkpoint with a vision tower has.
const TOWER_FIRST: &str = "vision_tower.patch_embed.proj.weight";

/// What [`load`] of the checkpoint `files` with `options` holds, from the headers of its files
/// ([`crate::estimate`]).
pub fn estimate(files: &CheckpointFiles, options: &LoadOptions) -> std::result::Result<LoadEstimate, CheckError> {
    estimate_with(files, options, &Options::default())
}

/// What [`load_with`] of the checkpoint `files` with the same options holds, from the headers
/// of its files ([`crate::estimate`]):
///
/// - the text model in memory; with [`Options::embedding_in_files`] its input embedding table
///   in the files ([`PartKind::RowTable`]), of which nothing is kept;
/// - the n-gram tables in the files ([`PartKind::RowTable`]), of which the rows of their row
///   caches are kept: [`TableOptions::cache_rows`] rows a table, each with 12 bytes beside it;
/// - the vision tower in memory, or unread with [`Options::text_only`] or without a vision
///   configuration;
/// - the multi-token-prediction head in memory with [`Options::mtp`], unread without;
/// - with [`Options::experts`], the stacks of the experts in the files
///   ([`PartKind::Experts`]), of which [`ExpertFiles::limit`] bytes are kept (where it is left
///   at `u64::MAX`, the limit [`ExpertFiles::limit_for`] chooses for the machine's memory, which
///   is asked of the system). The files of [`ExpertFiles::dir`], which the loader writes when
///   they are missing, take the stacks' bytes of disk again; an expert in them is padded to
///   whole pages, which the estimate leaves out (under 0.01 % for Qwen4-35B-A3B);
/// - with [`Options::draft`], the draft model's files in memory as they are stored
///   ([`PartKind::DraftModel`]): [`Options::draft_bits`], which packs its matrices as they are
///   read, makes it less.
///
/// Refused: what the loader refuses of the options (adapters; a draft model with the embedding
/// table in the files), a checkpoint in neither layout of names,
/// tables that are not the configuration's, and with the experts in files a stack that is not
/// packed with biases.
pub fn estimate_with(
    files: &CheckpointFiles,
    options: &LoadOptions,
    qwen4: &Options,
) -> std::result::Result<LoadEstimate, CheckError> {
    if let Some(reason) = refused(options, qwen4) {
        return Err(CheckError::refused(reason));
    }
    let layout = Layout::of_names(|name| files.has(name)).map_err(|e| CheckError::refused(e.message()))?;
    let config = Config::from_json(&files.config).map_err(CheckError::config)?;
    let vision = VisionConfig::from_json(&files.config).map_err(CheckError::config)?;
    let tower = !qwen4.text_only && vision.is_some() && files.has(TOWER_FIRST);
    let head = Mtp::path(|name| files.has(name)).filter(|_| qwen4.mtp);
    let model = match layout.root_path() {
        "" => String::from("model"),
        root => format!("{root}.model"),
    };
    let layers = format!("{model}.layers");

    // the tables: their parts as the configuration has them, and the bytes of a row
    let mut tables = Vec::new();
    let mut cached = 0u64;
    for (order, layer) in config.table_layers.iter().enumerate() {
        let path = format!("{layers}.{layer}.ple.{TABLE}");
        let hash = NgramHash::new(&config, order);
        let (parts, rows) = Table::parts(&path, &config, &hash, layout).map_err(CheckError::config)?;
        for (part, rows) in parts.iter().zip(&rows) {
            let name = format!("{part}.weight");
            let weight = files.get(&name).ok_or_else(|| CheckError::Missing { array: name.clone() })?;
            if weight.shape.first() != Some(rows) {
                return Err(CheckError::Shape {
                    array: name,
                    shape: weight.shape.clone(),
                    expected: format!("{rows} rows, as the configuration has them"),
                });
            }
            if files.has(&format!("{part}.scales")) {
                let wrong = |reason: String| CheckError::Quantization { layer: part.clone(), reason };
                match files.quantization.for_path(part) {
                    Ok(Some(_)) => {}
                    Ok(None) => {
                        return Err(wrong(String::from("it has scales, and no quantization was declared for it")))
                    }
                    Err(error) => return Err(wrong(error.message().to_string())),
                }
            }
        }
        // a row's bytes: those of one row of each array of a part
        let row: u64 = files
            .under(&parts[0])
            .map(|array| array.shape.iter().skip(1).product::<u64>() * array.dtype.size() as u64)
            .sum();
        let kept = match qwen4.table.cache_rows {
            0 => 0,
            cache => (cache.next_power_of_two() as u64).min(rows.iter().sum::<u64>()),
        };
        cached = cached.saturating_add(kept * (row + 12));
        tables.push(path);
    }

    // the stacks of the experts, when they are left in files
    let mut stacks = Vec::new();
    if let Some(experts) = &qwen4.experts {
        for layer in 0..config.layers {
            let prepacked = experts.dir.join(format!("layer-{layer}.rows")).exists();
            for name in STACK_NAMES {
                let path = format!("{layers}.{layer}.mlp.{STACKS}.{name}");
                let scheme = files.quantization.for_path(&path);
                let supported = matches!(
                    scheme,
                    Ok(Some(
                        mlx_rt::Quantization::Affine { .. }
                            | mlx_rt::Quantization::Nvfp4
                            | mlx_rt::Quantization::Mxfp4
                            | mlx_rt::Quantization::Mxfp8
                    ))
                );
                if !supported {
                    return Err(CheckError::Quantization {
                        layer: path,
                        reason: String::from(
                            "experts are read from files when packed as affine, nvfp4, mxfp4, or mxfp8",
                        ),
                    });
                }
                if !prepacked || files.has(&format!("{path}.weight")) {
                    stacks.push(path);
                }
            }
        }
    }

    // the input embedding table, when it is left in the files: none of its rows is kept
    let embedding = format!("{model}.embed_tokens");
    let embedding_in_files = |name: &str| qwen4.embedding_in_files && is_under(name, &embedding);

    let under = |name: &str, paths: &[String]| paths.iter().any(|path| is_under(name, path));
    let place = |name: &str| {
        if under(name, &tables) || embedding_in_files(name) {
            (PartKind::RowTable, Held::Files { kept: 0 })
        } else if under(name, &stacks) {
            (PartKind::Experts, Held::Files { kept: 0 })
        } else if is_under(name, TOWER) {
            (PartKind::VisionTower, if tower { Held::Memory } else { Held::Unread })
        } else if let Some(path) = Mtp::PATHS.iter().find(|path| is_under(name, path)) {
            (PartKind::ProposalHead, if head == Some(*path) { Held::Memory } else { Held::Unread })
        } else if UNREAD.iter().any(|path| is_under(name, path)) {
            (PartKind::Other, Held::Unread)
        } else {
            (PartKind::Model, Held::Memory)
        }
    };
    files.check_packed(|name| place(name).1 == Held::Memory || embedding_in_files(name))?;
    files.check_embedding(&embedding, config.vocab_size, config.hidden_size)?;
    files.check_layers(&layers, config.layers as usize)?;
    let mut estimate = files.sorted(place);
    // of the part in the files the row caches of the n-gram tables are kept, all of a table
    // shorter than its cache; none of the embedding's rows, which are in the same part
    let table_bytes: u64 =
        files.arrays.iter().filter(|array| under(&array.name, &tables)).map(|array| array.bytes).sum();
    estimate.keep(PartKind::RowTable, cached.min(table_bytes));
    if let Some(experts) = &qwen4.experts {
        let bytes = estimate.part(PartKind::Experts, Held::Files { kept: 0 }).map_or(0, |part| part.bytes);
        let limit = match (experts.limit, config.experts_memory) {
            (u64::MAX, u64::MAX) => u64::MAX,
            (u64::MAX, 0) => match mlx_rt::memory::physical() {
                Ok(memory) => ExpertFiles::limit_for(bytes, memory as u64),
                Err(_) => u64::MAX,
            },
            (u64::MAX, memory) => ExpertFiles::limit_for(bytes, memory),
            (limit, _) => limit,
        };
        estimate.keep(PartKind::Experts, limit);
    }
    if let Some(draft) = &qwen4.draft {
        estimate.add(Part::of_files(PartKind::DraftModel, draft)?);
    }
    Ok(estimate)
}

/// The text model of a checkpoint, evaluated: the model the batcher takes ([`Served`]), whose
/// fingerprint names the checkpoint's files. The n-gram table stays in the files.
pub fn load(checkpoint: Checkpoint, options: &LoadOptions) -> Result<Loaded> {
    load_with(checkpoint, options, &Options::default())
}

/// [`load`] with Qwen4's own options: register it in a [`Registry`](crate::Registry) under
/// [`MODEL_TYPES`] in place of [`load`] to serve the model with them.
pub fn load_with(checkpoint: Checkpoint, options: &LoadOptions, qwen4: &Options) -> Result<Loaded> {
    if let Some(reason) = refused(options, qwen4) {
        return Err(Error::new(reason));
    }
    let Checkpoint { path, config, params, .. } = checkpoint;
    let stored = match path.is_dir() {
        true => StoredArrays::from_dir(&path)?,
        false => StoredArrays::open(&[&path])?,
    };
    // the tower's arrays are taken before the text model declares what it leaves in the files
    let vision = match (qwen4.text_only, VisionConfig::from_json(&config)?) {
        (false, Some(vision)) if params.contains(TOWER_FIRST) => {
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
    config.embedding_in_files = qwen4.embedding_in_files;
    if let Some(reading) = qwen4.experts_reading {
        config.experts_reading = reading;
    }
    let mut model = Model::load_mapped(&config, &params, &stored, qwen4.mtp, &qwen4.table, qwen4.experts.as_ref())?;
    params.finish()?;
    model.eval()?;
    if let (Some(most), true) = (qwen4.mtp_rows, model.mtp.is_some()) {
        model.shortlist_proposals(Some(most), qwen4.mtp_rows_watch.clone());
    }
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
