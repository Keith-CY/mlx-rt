//! The models the server runs, chosen by the checkpoint's `model_type`: Qwen3.5 (text) and Gemma 4
//! (text, with its vision tower when the checkpoint has one).
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

use gemma4::image::{ImageOptions, Prepared};
use gemma4::vision::Vision;
use mlx_rt::serve::{Batch, BatchModel, CacheView, LayerCache};
use mlx_rt::{load_safetensors, weights_fingerprint, Array, Cx, Error, Parameters, Params, QuantizationConfig, Result};
use serde_json::Value;

/// One model behind the batcher.
pub enum Served {
    Qwen(qwen35::served::Served),
    Gemma(gemma4::served::Served),
}

impl BatchModel for Served {
    fn layers(&self) -> Vec<LayerCache> {
        match self {
            Served::Qwen(m) => m.layers(),
            Served::Gemma(m) => m.layers(),
        }
    }

    fn fingerprint(&self) -> [u8; 16] {
        match self {
            Served::Qwen(m) => m.fingerprint(),
            Served::Gemma(m) => m.fingerprint(),
        }
    }

    fn weight_bytes(&self) -> usize {
        match self {
            Served::Qwen(m) => m.weight_bytes(),
            Served::Gemma(m) => m.weight_bytes(),
        }
    }

    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        match self {
            Served::Qwen(m) => m.forward(cx, batch, cache),
            Served::Gemma(m) => m.forward(cx, batch, cache),
        }
    }

    fn keeps_state_inside(&self) -> bool {
        match self {
            Served::Qwen(m) => m.keeps_state_inside(),
            Served::Gemma(m) => m.keeps_state_inside(),
        }
    }

    fn settles_state(&self) -> bool {
        match self {
            Served::Qwen(m) => m.settles_state(),
            Served::Gemma(m) => m.settles_state(),
        }
    }

    fn settle_state(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>, stay: &Array) -> Result<()> {
        match self {
            Served::Qwen(m) => m.settle_state(cx, batch, cache, stay),
            Served::Gemma(m) => m.settle_state(cx, batch, cache, stay),
        }
    }
}

/// What reads images, when the model has a vision tower.
pub struct Eyes {
    pub vision: Vision,
    pub options: ImageOptions,
}

/// The configuration of a checkpoint: `config.json` of a directory, or the `config` entry of the
/// metadata of one `.safetensors` file (whose arrays named `ref.*`, a test file's references, are
/// left out).
fn checkpoint(path: &Path) -> Result<(String, Params)> {
    if path.is_dir() {
        let file = path.join("config.json");
        let text = std::fs::read_to_string(&file).map_err(|e| Error::new(format!("{}: {e}", file.display())))?;
        return Ok((text, Params::from_dir(path)?));
    }
    let (mut arrays, mut metadata) = load_safetensors(path)?;
    arrays.retain(|name, _| !name.starts_with("ref."));
    let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
    let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config)?);
    Ok((config, params))
}

/// The model of a checkpoint directory or file, and its vision tower if it has one. Called on the
/// worker.
pub fn load(path: &Path) -> Result<(Served, Option<Eyes>)> {
    let (config, params) = checkpoint(path)?;
    let root: Value = serde_json::from_str(&config).map_err(|e| Error::new(format!("config.json: {e}")))?;
    match root["model_type"].as_str().unwrap_or("") {
        "gemma4" | "gemma4_text" => {
            let model = gemma4::model::Model::new(&gemma4::model::Config::from_json(&config)?, &params)?;
            let eyes = match gemma4::vision::VisionConfig::from_json(&config)? {
                Some(vision_config) => {
                    let vision = Vision::new(&vision_config, &params)?;
                    let mut options = ImageOptions {
                        patch: vision_config.patch_size as usize,
                        pooling: vision_config.pooling as usize,
                        soft_tokens: vision_config.soft_tokens as usize,
                        rescale: 1.0 / 255.0,
                    };
                    if let Ok(text) = std::fs::read_to_string(path.join("processor_config.json")) {
                        options = options.with_processor_config(&text)?;
                    }
                    Some(Eyes { vision, options })
                }
                None => None,
            };
            // the smaller checkpoints have an audio tower, which is not written here
            params.ignore("audio_tower");
            params.ignore("embed_audio");
            params.finish()?;
            model.eval()?;
            let mut served = gemma4::served::Served::new(model, weights_fingerprint(path)?)?;
            if let Some(eyes) = &eyes {
                eyes.vision.eval()?;
                served = served.with_more_weights(&eyes.vision)?;
            }
            Ok((Served::Gemma(served), eyes))
        }
        _ => {
            params.ignore("vision_tower");
            let model = qwen35::model::Model::new(&qwen35::model::Config::from_json(&config)?, &params)?;
            params.finish()?;
            model.eval()?;
            Ok((Served::Qwen(qwen35::served::Served::new(model, weights_fingerprint(path)?)?), None))
        }
    }
}

/// A hash of an image as the tower sees it, which names the blocks that hold its tokens.
pub fn image_hash(image: &Prepared) -> [u8; 16] {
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

/// The embeddings of an image, `[soft tokens, hidden]`.
pub fn encode(eyes: &Eyes, image: &Prepared) -> Result<Array> {
    let pixels = Array::from_f32(&image.pixels, &[3, image.height as i32, image.width as i32])?;
    eyes.vision.encode(&pixels)
}
