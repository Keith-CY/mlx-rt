//! Qwen3.5 from a checkpoint, as the [`Registry`](crate::Registry) loads it.
use mlx_rt::lora::{Adapter, AdapterSet};
use mlx_rt::{weights_fingerprint, Error, Parameters, Params, Result};
use serde_json::Value;

use super::model::{Config, Model};
use super::served::Served;
use crate::estimate::{is_under, CheckError, CheckpointFiles, Held, LoadEstimate, Part, PartKind};
use crate::{Checkpoint, LoadOptions, Loaded, NamedAdapter};

/// The `model_type`s of the checkpoints [`load`] reads: Qwen3.5's own, and
/// `prism_hadamard_qwen35`, a Qwen3.5 whose matrices are ternary in MLX's 2-bit format with a
/// Hadamard rotation folded in ([`declare_rotations`]).
pub const MODEL_TYPES: &[&str] = &["qwen3_5", "qwen3_5_text", PRISM];

/// Prism ML's packs of Qwen3.5 (Ternary Bonsai 2).
const PRISM: &str = "prism_hadamard_qwen35";

/// Declares on `params` the rotations of a `prism_hadamard_qwen35` checkpoint, after checking
/// that its config is one this loader reads; any other checkpoint is left as it is.
///
/// Such a checkpoint is a Qwen3.5 checkpoint in MLX's format whose layers listed in `modules`
/// (each with its `path` in the text model, the `block` of its rotation, 0 for none, and the
/// element type of its activations) have a signed blockwise Hadamard rotation folded into their
/// inputs, the signs as `<path>.signs`. The published packs store those layers as 2-bit affine
/// groups of 128 holding ternary weights; they are read as the checkpoint declares them, packed
/// in another way or plain as well. The embedding table
/// is one of them: its rows are rotated back, and as the tied output head its input is rotated.
/// After `prism_hadamard_qwen35` of mlx-lm (`mlx_lm/models/prism_hadamard_qwen35`, version 0.32.2;
/// MIT license, Copyright Apple Inc., https://github.com/ml-explore/mlx-lm): only the packs whose
/// tensors are named as the vision-language checkpoint names them (schema 2), and activations in
/// float16.
pub(super) fn declare_rotations(config: &str, params: Params) -> Result<Params> {
    let root: Value = serde_json::from_str(config).map_err(|e| Error::new(format!("config.json: {e}")))?;
    if root["model_type"].as_str() != Some(PRISM) {
        return Ok(params);
    }
    let refuse = |why: String| Error::new(format!("config.json of a {PRISM} checkpoint: {why}"));
    let schema = root["schema_version"].as_i64().unwrap_or(2);
    let namespace = root["tensor_namespace"].as_str().unwrap_or("");
    if (schema, namespace) != (2, "mlx-vlm-qwen3_5") {
        return Err(refuse(format!(
            "schema {schema} with tensor namespace {namespace:?}; only schema 2, mlx-vlm-qwen3_5, is read"
        )));
    }
    if root["gdn_activation_layout"].as_str().unwrap_or("grouped") != "grouped" {
        return Err(refuse(String::from("the gated delta layers' activations are not grouped")));
    }
    let modules = root["modules"].as_array().filter(|modules| !modules.is_empty());
    let modules = modules.ok_or_else(|| refuse(String::from("no list of packed modules")))?;
    let mut params = params;
    for module in modules {
        let path =
            module["path"].as_str().ok_or_else(|| refuse(format!("a packed module without a path: {module}")))?;
        if module["dtype"].as_str() != Some("float16") {
            return Err(refuse(format!("{path} takes inputs of {}, not float16", module["dtype"])));
        }
        let block = module["block"].as_i64().ok_or_else(|| refuse(format!("{path} has no block size")))?;
        if block != 0 {
            params = params.with_rotation(&format!("language_model.{path}"), block as i32);
        }
    }
    Ok(params)
}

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
    let params = declare_rotations(&config, params)?;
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn prism(changes: &[(&str, Value)]) -> String {
        let mut root = serde_json::json!({
            "model_type": PRISM,
            "schema_version": 2,
            "tensor_namespace": "mlx-vlm-qwen3_5",
            "gdn_activation_layout": "grouped",
            "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
            "modules": [
                {"path": "model.embed_tokens", "block": 512, "embedding": true, "dtype": "float16"},
                {"path": "model.layers.0.mlp.up_proj", "block": 256, "embedding": false, "dtype": "float16"},
                {"path": "model.layers.0.mlp.down_proj", "block": 0, "embedding": false, "dtype": "float16"},
            ],
        });
        for (key, value) in changes {
            root[*key] = value.clone();
        }
        root.to_string()
    }

    #[test]
    fn a_prism_pack_declares_the_rotations_of_its_modules() {
        let params = declare_rotations(&prism(&[]), Params::new(HashMap::new())).unwrap();
        let block = |path: &str| params.sub(path).declared_rotation();
        assert_eq!(block("language_model.model.embed_tokens"), Some(512));
        assert_eq!(block("language_model.model.layers.0.mlp.up_proj"), Some(256));
        // a block of 0 is no rotation
        assert_eq!(block("language_model.model.layers.0.mlp.down_proj"), None);
        assert_eq!(block("language_model.model.layers.0.mlp.gate_proj"), None);
        // another checkpoint is left as it is
        let other = r#"{"model_type": "qwen3_5", "modules": [{"path": "x", "block": 8, "dtype": "float16"}]}"#;
        let params = declare_rotations(other, Params::new(HashMap::new())).unwrap();
        assert_eq!(params.sub("language_model.x").declared_rotation(), None);
    }

    #[test]
    fn a_prism_pack_this_loader_does_not_read_is_refused() {
        let refused =
            |changes: &[(&str, Value)]| declare_rotations(&prism(changes), Params::new(HashMap::new())).is_err();
        assert!(refused(&[("schema_version", Value::from(1))]));
        assert!(refused(&[("tensor_namespace", Value::from("mlx-lm-text"))]));
        assert!(refused(&[("gdn_activation_layout", Value::from("interleaved"))]));
        assert!(refused(&[("modules", serde_json::json!([]))]));
        assert!(refused(&[("modules", serde_json::json!([{"path": "model.norm", "block": 64, "dtype": "bfloat16"}]))]));
        assert!(refused(&[("modules", serde_json::json!([{"block": 64, "dtype": "float16"}]))]));
        assert!(refused(&[("modules", serde_json::json!([{"path": "model.norm", "dtype": "float16"}]))]));
        // what the packs are stored as is read from the checkpoint, not checked here
        assert!(!refused(&[("quantization", serde_json::json!({"bits": 4, "group_size": 64}))]));
    }
}
