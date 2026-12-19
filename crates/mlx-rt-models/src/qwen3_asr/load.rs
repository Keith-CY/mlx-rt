//! Qwen3-ASR from a checkpoint: the decoder for the batcher and the audio tower beside it.
use std::path::Path;

use mlx_rt::{weights_fingerprint, Error, Parameters, Result};

use super::audio::{AudioConfig, Encoder};
use super::features::{Extractor, FeatureOptions};
use super::model::{Config, Model};
use super::served::Served;
use crate::{Checkpoint, LoadOptions, Loaded};

/// The `model_type` of the checkpoints [`open`] and [`load`] read.
pub const MODEL_TYPES: &[&str] = &["qwen3_asr"];

/// A checkpoint's two halves, on the thread that holds their arrays, and what makes the features
/// they read.
pub struct Speech {
    /// The text decoder, for [`mlx_rt::serve::Batcher::spawn`]. Its weight bytes count the audio
    /// tower's
    pub decoder: Served,
    /// The audio tower: features to the rows of a request's [`Media`](mlx_rt::serve::Media)
    pub encoder: Encoder,
    /// How samples become features, as the checkpoint's `preprocessor_config.json` says: what
    /// an [`Extractor`] is made with, on any thread
    pub features: FeatureOptions,
}

impl Speech {
    /// What makes the features of sounds for this checkpoint.
    pub fn extractor(&self) -> Result<Extractor> {
        Extractor::new(&self.features)
    }
}

fn refuse(checkpoint: &Checkpoint, options: &LoadOptions) -> Result<()> {
    if let Some((name, _)) = options.adapters.first() {
        return Err(Error::new(format!("adapter {name}: adapters are served for Qwen3.5 only")));
    }
    let root: serde_json::Value =
        serde_json::from_str(&checkpoint.config).map_err(|e| Error::new(format!("config.json: {e}")))?;
    // the forced aligner's checkpoints have the same model_type at the top and another head
    if root.pointer("/thinker_config/model_type").and_then(serde_json::Value::as_str) == Some("qwen3_forced_aligner") {
        return Err(Error::new(format!(
            "{}: a forced aligner (thinker_config.model_type qwen3_forced_aligner) is not written here",
            checkpoint.path.display()
        )));
    }
    Ok(())
}

/// The decoder and the audio tower of a checkpoint opened already, evaluated. The features are
/// those of `preprocessor_config.json` in the checkpoint's directory, or the published ones when
/// there is no such file; the tower must take their mel bins.
pub fn from_checkpoint(checkpoint: Checkpoint) -> Result<Speech> {
    refuse(&checkpoint, &LoadOptions::default())?;
    let Checkpoint { path, config, params, .. } = checkpoint;
    let model = Model::new(&Config::from_json(&config)?, &params)?;
    let audio = AudioConfig::from_json(&config)?;
    let encoder = Encoder::new(&audio, &params)?;
    params.finish()?;
    let mut features = FeatureOptions { mel_bins: audio.mel_bins as usize, ..FeatureOptions::default() };
    let file = path.join("preprocessor_config.json");
    if let Ok(text) = std::fs::read_to_string(&file) {
        features = FeatureOptions::from_json(&text)?;
    }
    if features.mel_bins != audio.mel_bins as usize {
        return Err(Error::new(format!(
            "{}: features of {} mel bins for an audio tower of {}",
            file.display(),
            features.mel_bins,
            audio.mel_bins
        )));
    }
    model.eval()?;
    encoder.eval()?;
    let decoder = Served::new(model, weights_fingerprint(&path)?)?.with_more_weights(&encoder)?;
    Ok(Speech { decoder, encoder, features })
}

/// The decoder and the audio tower of a checkpoint directory ([`Checkpoint::open`]). Called on
/// the thread that is to hold their arrays, the batcher's [`mlx_rt::Worker`].
pub fn open(path: impl AsRef<Path>) -> Result<Speech> {
    from_checkpoint(Checkpoint::open(path)?)
}

/// The loader of the [`Registry`](crate::Registry): the text decoder alone, as the batcher takes
/// it. [`Loaded`] has no place for an audio tower, so the tower's weights are left unread and a
/// program that wants the model to hear calls [`open`] or [`from_checkpoint`] instead, which give
/// both. Adapters are refused.
pub fn load(checkpoint: Checkpoint, options: &LoadOptions) -> Result<Loaded> {
    refuse(&checkpoint, options)?;
    let Checkpoint { path, config, params, .. } = checkpoint;
    let model = Model::new(&Config::from_json(&config)?, &params)?;
    params.ignore("audio_tower");
    params.finish()?;
    model.eval()?;
    Ok(Loaded::new(Served::new(model, weights_fingerprint(&path)?)?))
}
