//! The models the server runs, chosen by the checkpoint's `model_type` among the architectures of
//! `mlx-rt-models` ([`Registry::builtin`]): Qwen3.5 (text), Gemma 4 (text, with its vision
//! tower when the checkpoint has one) and Qwen4 (text).
use std::path::{Path, PathBuf};

use mlx_rt::Result;
use mlx_rt_models::{qwen4, AnyModel, LoadOptions, NamedAdapter, Registry, Vision};

/// The model of a checkpoint directory or file, its vision tower if it has one, and the adapters
/// of `adapters` (name and directory) loaded beside it. Called on the worker.
///
/// A Qwen4 checkpoint is loaded as `qwen4` says: with its multi-token-prediction head, where it
/// has one and the options ask for it, and its n-gram table read as they say.
pub fn load(
    path: &Path,
    adapters: &[(String, PathBuf)],
    qwen4: &qwen4::Options,
) -> Result<(AnyModel, Option<Vision>, Vec<NamedAdapter>)> {
    let mut registry = Registry::builtin();
    for model_type in qwen4::MODEL_TYPES {
        let qwen4 = qwen4.clone();
        registry.register(*model_type, move |checkpoint, options: &LoadOptions| {
            qwen4::load_with(checkpoint, options, &qwen4)
        });
    }
    let loaded = registry.load(path, &LoadOptions { adapters: adapters.to_vec() })?;
    Ok((loaded.model, loaded.vision, loaded.adapters))
}
