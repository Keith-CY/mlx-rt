//! Qwen3.5 from a checkpoint, as the [`Registry`](crate::Registry) loads it.
use mlx_rt::lora::{Adapter, AdapterSet};
use mlx_rt::{weights_fingerprint, Error, Parameters, Result};

use super::model::{Config, Model};
use super::served::Served;
use crate::{Checkpoint, LoadOptions, Loaded, NamedAdapter};

/// The `model_type`s of the checkpoints [`load`] reads.
pub const MODEL_TYPES: &[&str] = &["qwen3_5", "qwen3_5_text"];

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
    params.ignore("vision_tower");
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
