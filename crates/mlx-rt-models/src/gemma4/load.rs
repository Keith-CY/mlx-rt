//! Gemma 4 from a checkpoint, as the [`Registry`](crate::Registry) loads it: the text model, and
//! the vision tower when the checkpoint has one.
use std::sync::Arc;

use mlx_rt::{weights_fingerprint, Array, Error, Parameters, Result};

use super::image::{self, ImageOptions};
use super::model::{Config, Model};
use super::served::Served;
use super::vision::{Vision as Tower, VisionConfig};
use crate::{Checkpoint, ImageEncoder, ImageReader, ImageTokens, LoadOptions, Loaded, PreparedImage, Vision};

/// The `model_type`s of the checkpoints [`load`] reads.
pub const MODEL_TYPES: &[&str] = &["gemma4", "gemma4_text"];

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
    if let Some((name, _)) = options.adapters.first() {
        return Err(Error::new(format!("adapter {name}: adapters are served for Qwen3.5 only")));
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
    params.ignore("audio_tower");
    params.ignore("embed_audio");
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
