//! The audio tower: log-mel features in, the rows that take the place of the audio placeholder
//! tokens out, in the decoder's width.
//!
//! Written from mlx-audio 0.6.12 (MIT license, <https://github.com/Blaizzy/mlx-audio>),
//! `mlx_audio/stt/models/qwen3_asr/qwen3_asr.py`: `AudioEncoder` and its layers.
//!
//! The features are cut into chunks of `2 * n_window` frames (a second). Each chunk alone goes
//! through three 3 by 3 convolutions of stride 2 with GELU, which leave an eighth of its frames
//! and of its mel bins, and a linear layer; sinusoidal positions are added, counted from the
//! start of each chunk. The rows of all the chunks, in a row, then go through the transformer
//! layers, where a row sees the rows of its own window of `n_window_infer` frames (8 seconds)
//! and no others, a final norm and two projections.
//!
//! Two things are done as the reference does them because its rows depend on them:
//!
//! - A last chunk shorter than the others is padded with zeros to their length before the
//!   convolutions, and its extra rows are dropped after. The convolutions' own padding is zeros
//!   too, but after the first convolution and its bias the padding is no longer zero, so the last
//!   row of such a chunk is not what the chunk alone gives.
//! - The features are float32 and the tower's weights bfloat16 in the published conversions:
//!   the tower computes in float32, with the weights' values.
//!
//! What is done differently, with the same result: the reference runs every row through the
//! layers as one sequence under a mask that is zero inside the windows, which for a long sound
//! is a mask of rows by rows; here the windows are a batch, and a last, shorter window a second
//! pass. The convolutions run over `conv_chunksize` chunks at a time, not over all at once.
use mlx_rt::fast::{layer_norm, scaled_dot_product_attention, Mask};
use mlx_rt::{concatenate, conv2d, nn, Array, Dtype, Error, Linear, Parameters, Params, Result};
use serde_json::Value;

use super::features::Features;

/// `nn.LayerNorm`'s default
const NORM_EPS: f32 = 1e-5;

/// The numbers of `config.json` the audio tower depends on (`thinker_config.audio_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct AudioConfig {
    /// The mel filters of the features the tower reads
    pub mel_bins: i32,
    /// The width of the transformer layers
    pub hidden_size: i32,
    /// The transformer layers
    pub layers: i32,
    /// The heads of their attention
    pub heads: i32,
    /// The channels of the three convolutions
    pub conv_channels: i32,
    /// Half the frames of a chunk
    pub n_window: i32,
    /// The frames of a window of attention
    pub n_window_infer: i32,
    /// The chunks the convolutions take at a time
    pub conv_chunksize: i32,
    /// The decoder's width
    pub output_size: i32,
}

impl AudioConfig {
    /// Reads the text of a `config.json`: the tower's numbers are under
    /// `thinker_config.audio_config`, or under `audio_config`. What it leaves out is as in the
    /// reference's defaults, those of the 1.7B checkpoint.
    pub fn from_json(text: &str) -> Result<AudioConfig> {
        let root: Value = serde_json::from_str(text).map_err(|e| Error::new(format!("config.json: {e}")))?;
        let audio = match root.pointer("/thinker_config/audio_config") {
            Some(audio) => audio,
            None => root.get("audio_config").ok_or_else(|| Error::new("config.json: no audio_config"))?,
        };
        let int = |key: &str, otherwise: i32| audio[key].as_i64().map_or(otherwise, |v| v as i32);
        let config = AudioConfig {
            mel_bins: int("num_mel_bins", 128),
            hidden_size: int("d_model", 1024),
            layers: int("encoder_layers", 24),
            heads: int("encoder_attention_heads", 16),
            conv_channels: int("downsample_hidden_size", 480),
            n_window: int("n_window", 50),
            n_window_infer: int("n_window_infer", 800),
            conv_chunksize: int("conv_chunksize", 500),
            output_size: int("output_dim", 2048),
        };
        if audio["scale_embedding"].as_bool().unwrap_or(false) {
            return Err(Error::new("config.json: scale_embedding is not written here"));
        }
        if !matches!(audio["activation_function"].as_str(), None | Some("gelu")) {
            return Err(Error::new(format!(
                "config.json: the audio tower's activation {} is not written here",
                audio["activation_function"]
            )));
        }
        if config.heads <= 0 || config.hidden_size % config.heads != 0 {
            return Err(Error::new(format!(
                "config.json: {} heads do not divide the audio tower's width {}",
                config.heads, config.hidden_size
            )));
        }
        if config.n_window <= 0 || config.n_window_infer < 2 * config.n_window || config.conv_chunksize <= 0 {
            return Err(Error::new(format!(
                "config.json: n_window {}, n_window_infer {}, conv_chunksize {}",
                config.n_window, config.n_window_infer, config.conv_chunksize
            )));
        }
        Ok(config)
    }

    /// The frames of a chunk.
    pub fn chunk_frames(&self) -> usize {
        2 * self.n_window as usize
    }

    /// The rows the tower makes of `frames` frames of features: the audio placeholder tokens a
    /// prompt has for them. Each chunk gives what three convolutions of stride 2 leave of its
    /// frames; with the published chunks of 100 frames that is 13 rows for every 100 frames and,
    /// for the rest, the reference's `_get_feat_extract_output_lengths`.
    pub fn placeholders(&self, frames: usize) -> usize {
        let chunk = self.chunk_frames();
        (frames / chunk) * after_convolutions(chunk) + after_convolutions(frames % chunk)
    }

    /// The rows of a window of attention.
    fn window_rows(&self, longest_chunk: usize) -> usize {
        after_convolutions(longest_chunk) * (self.n_window_infer as usize / self.chunk_frames())
    }
}

/// What three convolutions of kernel 3, stride 2 and padding 1 leave of a length.
fn after_convolutions(length: usize) -> usize {
    (0..3).fold(length, |length, _| length.div_ceil(2))
}

/// One layer: attention and an MLP, each after a layer norm and added to the stream.
struct Layer {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    attention_norm: (Array, Array),
    fc1: Linear,
    fc2: Linear,
    final_norm: (Array, Array),
}

fn norm(params: &Params) -> Result<(Array, Array)> {
    Ok((params.take("weight")?, params.take("bias")?))
}

impl Layer {
    fn load(params: &Params) -> Result<Layer> {
        let attention = params.sub("self_attn");
        Ok(Layer {
            q_proj: Linear::load(&attention.sub("q_proj"))?,
            k_proj: Linear::load(&attention.sub("k_proj"))?,
            v_proj: Linear::load(&attention.sub("v_proj"))?,
            out_proj: Linear::load(&attention.sub("out_proj"))?,
            attention_norm: norm(&params.sub("self_attn_layer_norm"))?,
            fc1: Linear::load(&params.sub("fc1"))?,
            fc2: Linear::load(&params.sub("fc2"))?,
            final_norm: norm(&params.sub("final_layer_norm"))?,
        })
    }

    /// `h` is `[windows, rows, hidden]`: every row sees the rows of its window.
    fn forward(&self, h: &Array, heads: i32) -> Result<Array> {
        let shape = h.shape();
        let (windows, rows, hidden) = (shape[0], shape[1], shape[2]);
        let head_dim = hidden / heads;
        let split = |x: Array| x.reshape(&[windows, rows, heads, head_dim])?.transpose_axes(&[0, 2, 1, 3]);
        let x = layer_norm(h, Some(&self.attention_norm.0), Some(&self.attention_norm.1), NORM_EPS)?;
        // the queries are scaled before the attention, which then scales by one
        let queries = split(self.q_proj.forward(&x)?.mul_scalar((head_dim as f64).powf(-0.5) as f32)?)?;
        let keys = split(self.k_proj.forward(&x)?)?;
        let values = split(self.v_proj.forward(&x)?)?;
        let mixed = scaled_dot_product_attention(&queries, &keys, &values, 1.0, Mask::None)?;
        let mixed = mixed.transpose_axes(&[0, 2, 1, 3])?.reshape(&[windows, rows, hidden])?;
        let h = h.add(&self.out_proj.forward(&mixed)?)?;
        let x = layer_norm(&h, Some(&self.final_norm.0), Some(&self.final_norm.1), NORM_EPS)?;
        h.add(&self.fc2.forward(&nn::gelu(&self.fc1.forward(&x)?)?)?)
    }
}

impl Parameters for Layer {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.q_proj.parameters_under("self_attn.q_proj", visit);
        self.k_proj.parameters_under("self_attn.k_proj", visit);
        self.v_proj.parameters_under("self_attn.v_proj", visit);
        self.out_proj.parameters_under("self_attn.out_proj", visit);
        self.attention_norm.0.parameters_under("self_attn_layer_norm.weight", visit);
        self.attention_norm.1.parameters_under("self_attn_layer_norm.bias", visit);
        self.fc1.parameters_under("fc1", visit);
        self.fc2.parameters_under("fc2", visit);
        self.final_norm.0.parameters_under("final_layer_norm.weight", visit);
        self.final_norm.1.parameters_under("final_layer_norm.bias", visit);
    }
}

/// The audio tower of a checkpoint.
pub struct Encoder {
    /// What the checkpoint's `config.json` says of the tower
    pub config: AudioConfig,
    /// The three convolutions: weight `[channels, 3, 3, inputs]` and bias
    convolutions: [(Array, Array); 3],
    conv_out: Linear,
    /// `[rows of a chunk, hidden]`, float32
    positions: Array,
    layers: Vec<Layer>,
    post_norm: (Array, Array),
    proj1: Linear,
    proj2: Linear,
}

impl Parameters for Encoder {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        for (index, (weight, bias)) in self.convolutions.iter().enumerate() {
            weight.parameters_under(&format!("audio_tower.conv2d{}.weight", index + 1), visit);
            bias.parameters_under(&format!("audio_tower.conv2d{}.bias", index + 1), visit);
        }
        self.conv_out.parameters_under("audio_tower.conv_out", visit);
        self.layers.parameters_under("audio_tower.layers", visit);
        self.post_norm.0.parameters_under("audio_tower.ln_post.weight", visit);
        self.post_norm.1.parameters_under("audio_tower.ln_post.bias", visit);
        self.proj1.parameters_under("audio_tower.proj1", visit);
        self.proj2.parameters_under("audio_tower.proj2", visit);
    }
}

/// The sinusoidal positions of the first `rows` rows of a chunk, `[rows, hidden]`: sines in the
/// first half of the features and cosines in the second, at timescales from 1 to 10,000.
/// Computed with MLX in float32, as the reference computes its table.
fn positions(rows: usize, hidden: i32) -> Result<Array> {
    let half = hidden / 2;
    if hidden % 2 != 0 || half < 2 {
        return Err(Error::new(format!("sinusoidal positions of {hidden} features")));
    }
    let increment = 10000f64.ln() / (half - 1) as f64;
    let timescales = Array::arange(0.0, half as f64, 1.0, Dtype::Float32)?.mul_scalar(-increment as f32)?.exp()?;
    let places = Array::arange(0.0, rows as f64, 1.0, Dtype::Float32)?.expand_dims(1)?;
    let scaled = places.mul(&timescales.expand_dims(0)?)?;
    let table = concatenate(&[&scaled.sin()?, &scaled.cos()?], 1)?;
    table.eval()?;
    Ok(table)
}

impl Encoder {
    /// Builds the tower from a checkpoint, taking its arrays (`audio_tower.*`) out of `params`.
    pub fn new(config: &AudioConfig, params: &Params) -> Result<Encoder> {
        let tower = params.sub("audio_tower");
        let convolution = |name: &str| -> Result<(Array, Array)> {
            let conv = tower.sub(name);
            let (weight, bias) = (conv.take("weight")?, conv.take("bias")?);
            let shape = weight.shape();
            if shape.len() != 4 || shape[1] != 3 || shape[2] != 3 {
                return Err(Error::new(format!(
                    "{}.weight has shape {shape:?}, not [channels, 3, 3, inputs]: a checkpoint in MLX's layout has the channels last",
                    conv.path()
                )));
            }
            Ok((weight, bias))
        };
        let layers = tower.sub("layers");
        Ok(Encoder {
            config: config.clone(),
            convolutions: [convolution("conv2d1")?, convolution("conv2d2")?, convolution("conv2d3")?],
            conv_out: Linear::load(&tower.sub("conv_out"))?,
            positions: positions(after_convolutions(config.chunk_frames()), config.hidden_size)?,
            layers: (0..config.layers as usize).map(|index| Layer::load(&layers.sub(index))).collect::<Result<_>>()?,
            post_norm: norm(&tower.sub("ln_post"))?,
            proj1: Linear::load(&tower.sub("proj1"))?,
            proj2: Linear::load(&tower.sub("proj2"))?,
        })
    }

    /// The rows of `chunks` chunks of features, `[chunks, mel bins, frames]` (every chunk as
    /// long as the longest, shorter ones padded with zeros): `[chunks, rows, hidden]`, with the
    /// positions added.
    fn convolve(&self, chunks: &Array) -> Result<Array> {
        // height the mel bins, width the frames, one channel
        let mut x = chunks.expand_dims(-1)?;
        for (weight, bias) in &self.convolutions {
            x = nn::gelu(&conv2d(&x, weight, [2, 2], [1, 1], [1, 1], 1)?.add(bias)?)?;
        }
        let shape = x.shape();
        let (count, bins, rows, channels) = (shape[0], shape[1], shape[2], shape[3]);
        let x = x.transpose_axes(&[0, 2, 3, 1])?.reshape(&[count, rows, channels * bins])?;
        let x = self.conv_out.forward(&x)?;
        x.add(&self.positions.slice_axis(0, 0, rows, 1)?.expand_dims(0)?)
    }

    /// The transformer layers over `[windows, rows, hidden]`.
    fn attend(&self, mut h: Array) -> Result<Array> {
        for layer in &self.layers {
            h = layer.forward(&h, self.config.heads)?;
        }
        Ok(h)
    }

    /// What takes the place of a sound's placeholder tokens: `[placeholders, output size]`,
    /// [`AudioConfig::placeholders`] rows for the features' frames, in float32 for features in
    /// float32. The batcher casts them to the element type of the decoder's embeddings.
    pub fn encode(&self, features: &Features) -> Result<Array> {
        let config = &self.config;
        let (bins, frames) = (features.mel_bins, features.frames);
        if bins != config.mel_bins as usize || frames == 0 || features.values.len() != bins * frames {
            return Err(Error::new(format!(
                "features of {bins} mel bins and {frames} frames ({} values) for a tower of {} mel bins",
                features.values.len(),
                config.mel_bins
            )));
        }
        let chunk = config.chunk_frames();
        let count = frames.div_ceil(chunk);
        // one chunk alone is as long as it is; the last of several is padded to the others
        let longest = if count == 1 { frames } else { chunk };
        let last = frames - (count - 1) * chunk;
        let mut rows: Vec<Array> = Vec::new();
        let mut buffer = vec![0f32; config.conv_chunksize as usize * bins * longest];
        for group in (0..count).collect::<Vec<_>>().chunks(config.conv_chunksize as usize) {
            let buffer = &mut buffer[..group.len() * bins * longest];
            buffer.fill(0.0);
            for (slot, &index) in group.iter().enumerate() {
                let length = if index == count - 1 { last } else { chunk };
                for bin in 0..bins {
                    let from = bin * frames + index * chunk;
                    let to = (slot * bins + bin) * longest;
                    buffer[to..to + length].copy_from_slice(&features.values[from..from + length]);
                }
            }
            let chunks = Array::from_f32(buffer, &[group.len() as i32, bins as i32, longest as i32])?;
            let made = self.convolve(&chunks)?;
            let hidden = made.shape()[2];
            let ends_short = group.last() == Some(&(count - 1)) && last < longest;
            let whole = group.len() - usize::from(ends_short);
            if whole > 0 {
                rows.push(made.slice_axis(0, 0, whole as i32, 1)?.reshape(&[-1, hidden])?);
            }
            if ends_short {
                let kept = after_convolutions(last) as i32;
                let tail = made.slice_axis(0, whole as i32, whole as i32 + 1, 1)?.reshape(&[-1, hidden])?;
                rows.push(tail.slice_axis(0, 0, kept, 1)?);
            }
            // a long sound: the convolutions of a group are computed before the next is built
            if count > config.conv_chunksize as usize {
                mlx_rt::eval_all(&rows.iter().collect::<Vec<_>>())?;
            }
        }
        let h = concatenate(&rows.iter().collect::<Vec<_>>(), 0)?;
        let (total, hidden) = (h.shape()[0], h.shape()[1]);
        debug_assert_eq!(total as usize, config.placeholders(frames));

        // the windows of attention: whole ones as a batch, what is left after them alone
        let window = config.window_rows(longest).max(1) as i32;
        let whole = total / window;
        let mut out: Vec<Array> = Vec::new();
        if whole > 0 {
            let batch = h.slice_axis(0, 0, whole * window, 1)?.reshape(&[whole, window, hidden])?;
            out.push(self.attend(batch)?.reshape(&[whole * window, hidden])?);
        }
        if total > whole * window {
            let rest = h.slice_axis(0, whole * window, total, 1)?.expand_dims(0)?;
            out.push(self.attend(rest)?.reshape(&[total - whole * window, hidden])?);
        }
        let h = concatenate(&out.iter().collect::<Vec<_>>(), 0)?;
        let h = layer_norm(&h, Some(&self.post_norm.0), Some(&self.post_norm.1), NORM_EPS)?;
        self.proj2.forward(&nn::gelu(&self.proj1.forward(&h)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> AudioConfig {
        AudioConfig::from_json(r#"{"thinker_config": {"audio_config": {}}}"#).unwrap()
    }

    /// The reference's `_get_feat_extract_output_lengths`, with Python's floor division.
    fn reference(frames: i64) -> i64 {
        let leave = frames % 100;
        let feat = (leave - 1).div_euclid(2) + 1;
        ((feat - 1).div_euclid(2) + 1 - 1).div_euclid(2) + 1 + (frames / 100) * 13
    }

    #[test]
    fn placeholders_are_the_references() {
        let config = config();
        for frames in 0..=1000usize {
            assert_eq!(config.placeholders(frames) as i64, reference(frames as i64), "{frames} frames");
        }
        assert_eq!(config.placeholders(100), 13);
        assert_eq!(config.placeholders(3000), 390);
        assert_eq!(config.placeholders(1), 1);
        assert_eq!(config.placeholders(101), 14);
        // 8 seconds of rows to a window
        assert_eq!(config.window_rows(100), 104);
    }

    #[test]
    fn the_configuration_of_a_checkpoint() {
        let read = AudioConfig::from_json(
            r#"{"thinker_config": {"audio_config": {"d_model": 896, "encoder_layers": 18, "encoder_attention_heads": 14,
                "num_mel_bins": 128, "n_window": 50, "n_window_infer": 800, "output_dim": 1024,
                "downsample_hidden_size": 480, "conv_chunksize": 500, "activation_function": "gelu"}}}"#,
        )
        .unwrap();
        assert_eq!((read.hidden_size, read.layers, read.heads, read.output_size), (896, 18, 14, 1024));
        assert!(AudioConfig::from_json(r#"{"model_type": "qwen3_asr"}"#).is_err());
        assert!(AudioConfig::from_json(r#"{"audio_config": {"encoder_attention_heads": 7}}"#).is_err());
        assert!(AudioConfig::from_json(r#"{"audio_config": {"activation_function": "relu"}}"#).is_err());
    }
}
