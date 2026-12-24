//! Gemma 4 from a checkpoint, as the [`Registry`](crate::Registry) loads it: the text model, and
//! the vision tower when the checkpoint has one.
use std::sync::Arc;

use mlx_rt::{weights_fingerprint, Array, Error, Parameters, Result};

use super::image::{self, ImageOptions};
use super::model::{Config, Model};
use super::served::Served;
use super::vision::{Vision as Tower, VisionConfig};
use crate::estimate::{is_under, CheckError, CheckpointFiles, Held, LoadEstimate, PartKind};
use crate::{Checkpoint, ImageEncoder, ImageReader, ImageTokens, LoadOptions, Loaded, PreparedImage, Vision};

/// The `model_type`s of the checkpoints [`load`] reads.
pub const MODEL_TYPES: &[&str] = &["gemma4", "gemma4_text"];

/// What the smaller checkpoints have beside the text model and the vision tower, which [`load`]
/// leaves unread.
const UNREAD: &[&str] = &["audio_tower", "embed_audio"];

/// The vision tower and its projection.
const VISION: &[&str] = &["vision_tower", "embed_vision"];

/// Why [`load`] refuses `options`, if it does.
fn refused(options: &LoadOptions) -> Option<String> {
    let (name, _) = options.adapters.first()?;
    Some(format!("adapter {name}: adapters are served for Qwen3.5 only"))
}

/// What [`load`] of the checkpoint `files` with `options` holds, from the headers of its files
/// ([`crate::estimate`]): the text model and the vision tower of a checkpoint whose
/// configuration has one in memory, an audio tower unread.
pub fn estimate(files: &CheckpointFiles, options: &LoadOptions) -> std::result::Result<LoadEstimate, CheckError> {
    if let Some(reason) = refused(options) {
        return Err(CheckError::refused(reason));
    }
    let config = Config::from_json(&files.config).map_err(CheckError::config)?;
    let vision = VisionConfig::from_json(&files.config).map_err(CheckError::config)?.is_some();
    if !vision {
        // without a vision configuration the tower is not built, and its arrays are of no use
        files.check_unused(VISION)?;
    }
    let unread = |name: &str| UNREAD.iter().any(|path| is_under(name, path));
    let tower = |name: &str| VISION.iter().any(|path| is_under(name, path));
    files.check_packed(|name| !unread(name))?;
    files.check_embedding("language_model.model.embed_tokens", config.vocab_size, config.hidden_size)?;
    files.check_layers("language_model.model.layers", config.layers as usize)?;
    Ok(files.sorted(|name| match (unread(name), tower(name)) {
        (true, _) => (PartKind::AudioTower, Held::Unread),
        (_, true) => (PartKind::VisionTower, Held::Memory),
        _ => (PartKind::Model, Held::Memory),
    }))
}

/// Images as mlx-vlm prepares them for the tower ([`image::prepare`]).
struct Reader {
    options: ImageOptions,
    tokens: ImageTokens,
}

impl ImageReader for Reader {
    fn prepare(&self, file: &[u8]) -> Result<PreparedImage> {
        let prepared = image::prepare(&image::decode(file)?, &self.options)?;
        Ok(PreparedImage {
            height: prepared.height,
            width: prepared.width,
            pixels: prepared.pixels,
            soft_tokens: prepared.soft_tokens,
            places: None,
        })
    }

    fn bidirectional(&self) -> bool {
        true
    }

    fn tokens(&self) -> ImageTokens {
        self.tokens
    }
}

impl ImageEncoder for Tower {
    fn encode(&self, image: &PreparedImage) -> Result<Array> {
        let pixels = Array::from_f32(&image.pixels, &[3, image.height as i32, image.width as i32])?;
        Tower::encode(self, &pixels)
    }
}

/// The text model of a checkpoint and its vision tower if it has one, evaluated: the model the
/// batcher takes ([`Served`]), whose fingerprint names the checkpoint's files and whose weights
/// count the tower's. Images are prepared as the checkpoint's `processor_config.json` says, when
/// it has one. Adapters are refused. The audio tower of the smaller checkpoints is not written
/// here and is left out.
pub fn load(checkpoint: Checkpoint, options: &LoadOptions) -> Result<Loaded> {
    if let Some(reason) = refused(options) {
        return Err(Error::new(reason));
    }
    let Checkpoint { path, config, params, .. } = checkpoint;
    let model = Model::new(&Config::from_json(&config)?, &params)?;
    let vision = match VisionConfig::from_json(&config)? {
        Some(vision_config) => {
            let tower = Tower::new(&vision_config, &params)?;
            let mut options = ImageOptions {
                patch: vision_config.patch_size as usize,
                pooling: vision_config.pooling as usize,
                soft_tokens: vision_config.soft_tokens as usize,
                rescale: 1.0 / 255.0,
            };
            if let Ok(text) = std::fs::read_to_string(path.join("processor_config.json")) {
                options = options.with_processor_config(&text)?;
            }
            let tokens = ImageTokens {
                image: vision_config.image_token,
                begin: vision_config.begin_image_token,
                end: vision_config.end_image_token,
            };
            Some((tower, Reader { options, tokens }))
        }
        None => None,
    };
    for path in UNREAD {
        params.ignore(path);
    }
    params.finish()?;
    model.eval()?;
    let mut served = Served::new(model, weights_fingerprint(&path)?)?;
    let vision = match vision {
        Some((tower, reader)) => {
            tower.eval()?;
            served = served.with_more_weights(&tower)?;
            Some(Vision { encoder: Box::new(tower), reader: Arc::new(reader) })
        }
        None => None,
    };
    Ok(Loaded { vision, ..Loaded::new(served) })
}
