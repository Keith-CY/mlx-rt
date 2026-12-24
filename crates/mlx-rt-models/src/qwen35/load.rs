//! Qwen3.5 from a checkpoint, as the [`Registry`](crate::Registry) loads it.
use mlx_rt::lora::{Adapter, AdapterSet};
use mlx_rt::{weights_fingerprint, Error, Parameters, Result};

use super::model::{Config, Model};
use super::served::Served;
use crate::estimate::{is_under, CheckError, CheckpointFiles, Held, LoadEstimate, Part, PartKind};
use crate::{Checkpoint, LoadOptions, Loaded, NamedAdapter};

/// The `model_type`s of the checkpoints [`load`] reads.
pub const MODEL_TYPES: &[&str] = &["qwen3_5", "qwen3_5_text"];

/// What a published checkpoint has beside the text model, which [`load`] leaves unread.
const UNREAD: &[&str] = &["vision_tower"];

/// What [`load`] of the checkpoint `files` with `options` holds, from the headers of its files
/// ([`crate::estimate`]): the text model in memory, the vision tower of a checkpoint that has
/// one unread, and each adapter at the bytes of its arrays in its file (an adapter's arrays are
/// kept in stacks by rank, which hold about as much).
pub fn estimate(files: &CheckpointFiles, options: &LoadOptions) -> std::result::Result<LoadEstimate, CheckError> {
    let config = Config::from_json(&files.config).map_err(CheckError::config)?;
    // the head of tied embeddings is the embedding table: a checkpoint that stores one has it unread
    let head = |name: &str| config.tied_embeddings && is_under(name, "language_model.lm_head");
    let unread = |name: &str| UNREAD.iter().any(|path| is_under(name, path));
    files.check_packed(|name| !unread(name) && !head(name))?;
    files.check_embedding("language_model.model.embed_tokens", config.vocab_size, config.hidden_size)?;
    files.check_layers("language_model.model.layers", config.layers as usize)?;
    let mut estimate = files.sorted(|name| match (unread(name), head(name)) {
        (true, _) => (PartKind::VisionTower, Held::Unread),
        (_, true) => (PartKind::Other, Held::Unread),
        _ => (PartKind::Model, Held::Memory),
    });
    for (name, dir) in &options.adapters {
        let file = Adapter::weights_file(dir).map_err(|e| CheckError::refused(format!("adapter {name}: {e}")))?;
        estimate.add(Part::of_files(PartKind::Adapters, &file)?);
    }
    Ok(estimate)
}

/// A layer of an adapter by the model's name for it. PEFT's files name the layers as
/// `transformers` does, `model.language_model.layers.0...`, where the checkpoint in MLX's format
/// has `language_model.model.layers.0...`; mlx-lm's files have the checkpoint's names already.
fn layer_name(path: &str) -> String {
    match path.strip_prefix("model.language_model.") {
        Some(rest) => format!("language_model.model.{rest}"),
        None => path.to_string(),
    }
}

/// The text model of a checkpoint, evaluated, with the adapters of `options` loaded beside it:
/// the model the batcher takes ([`Served`]), whose fingerprint names the checkpoint's files.
pub fn load(checkpoint: Checkpoint, options: &LoadOptions) -> Result<Loaded> {
    let Checkpoint { path, config, params, .. } = checkpoint;
    for path in UNREAD {
        params.ignore(path);
    }
    let set = AdapterSet::new();
    let model = Model::with_adapters(&Config::from_json(&config)?, &params, set.clone())?;
    params.finish()?;
    model.eval()?;
    let mut adapters = Vec::with_capacity(options.adapters.len());
    for (name, dir) in &options.adapters {
        let named = |e: Error| Error::new(format!("adapter {name}: {e}"));
        let adapter = Adapter::from_dir(dir).and_then(|a| a.rename(layer_name)).map_err(named)?;
        let adapter = set.insert(adapter).map_err(named)?;
        let bytes = set.bytes_of(&adapter).unwrap_or(0);
        adapters.push(NamedAdapter { name: name.clone(), dir: dir.clone(), adapter, bytes });
    }
    if !adapters.is_empty() {
        // every adapter loaded rebuilt the stacks of its rank: the buffers of the stacks before
        // it are in MLX's cache, several times the adapters' own bytes
        mlx_rt::memory::clear_cache()?;
    }
    let served = Served::new(model, weights_fingerprint(&path)?)?;
    Ok(Loaded { adapters, ..Loaded::new(served) })
}
