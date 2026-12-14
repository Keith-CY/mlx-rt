//! The models the server runs, chosen by the checkpoint's `model_type` among the architectures of
//! `mlx-rt-models` ([`Registry::builtin`]): Qwen3.5 (text), Gemma 4 (text, with its vision
//! tower when the checkpoint has one) and Qwen4 (text).
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use mlx_rt::Result;
use mlx_rt_models::{qwen4, AnyModel, LoadOptions, NamedAdapter, PreparedImage, Registry, Vision};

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

/// A hash of an image as the tower sees it, which names the blocks that hold its tokens.
pub fn image_hash(image: &PreparedImage) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (half, seed) in [(0, 0u8), (8, 1u8)] {
        let mut hasher = DefaultHasher::new();
        seed.hash(&mut hasher);
        (image.height, image.width).hash(&mut hasher);
        for value in &image.pixels {
            value.to_bits().hash(&mut hasher);
        }
        out[half..half + 8].copy_from_slice(&hasher.finish().to_le_bytes());
    }
    out
}
