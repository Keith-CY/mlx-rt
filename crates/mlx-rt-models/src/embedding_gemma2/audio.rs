//! The audio tower of EmbeddingGemma 2, which is Gemma 4's: log-mel features in, one embedding
//! per soft token out, in the text model's width, to take the place of the sound's placeholder
//! tokens.
//!
//! Written from mlx-vlm 0.8.3 (MIT license, <https://github.com/Blaizzy/mlx-vlm>):
//! `mlx_vlm/models/gemma4/audio.py`, `gemma4.py` (`MultimodalEmbedder`) and `vision.py`
//! (`ClippableLinear`), the same operations in the same order and element types.
//!
//! The features, a row of 128 per hundredth of a second, go through two 3 by 3 convolutions of
//! stride 2, each followed by a norm over its channels and a ReLU, which leave a quarter of the
//! frames, and a projection to the tower's width. Then the conformer blocks: a feed-forward
//! part, attention, a light convolution over the 5 rows up to each row, a second feed-forward
//! part, and a norm. A projection, a norm without weights and a second projection bring the
//! rows to the text model's width.
//!
//! The attention is local and looks back only. The rows are cut into chunks of
//! `attention_chunk_size`; the rows of a chunk attend over a context of the chunk and the
//! `attention_context_left - 1` rows before it, each to itself and the rows less than that far
//! before it. The scores are the products of queries and keys plus the products of the queries
//! and a projection of the sinusoidal encoding of each distance, squashed by `tanh` to
//! `attention_logit_cap`.
//!
//! One sound is run at a time, with every frame valid: the reference's masks for the padding of
//! a batch have nothing to mask, but for the rows a chunk's context reaches past the ends of
//! the sound.
//!
//! # Element types
//!
//! The features are float32, and with them everything the tower computes, with the weights'
//! values (bfloat16 as the checkpoint ships). Two things are computed in the weights' type, as
//! in the reference: the projection of the distances' encoding, and the scale of each feature
//! of the queries; both are float32 from there on.
use mlx_rt::fast::{layer_norm, rms_norm};
use mlx_rt::{concatenate, conv1d, conv2d, einsum, nn, where_, Array, Dtype, Error, Linear, Parameters, Params, Result};
use serde_json::Value;

use super::features::Features;

/// The numbers of `config.json` the audio tower depends on, under `audio_config`, and the tokens
/// that stand for a sound in a row.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioConfig {
    pub hidden_size: i32,
    pub layers: i32,
    pub heads: i32,
    /// Rows of a chunk of the attention
    pub chunk: i32,
    /// Rows before its chunk a chunk's context holds; a row attends to itself and to the rows
    /// less than this far before it
    pub past: i32,
    /// Rows after its chunk a chunk's context holds
    pub future: i32,
    /// What the scores of the attention are squashed to
    pub logit_cap: f32,
    /// The score of a position that is not attended to
    pub invalid_logit: f32,
    /// What the stream is held within before each norm
    pub clipping: f32,
    /// What a feed-forward part's output is scaled by before it is added to the stream
    pub residual_weight: f32,
    /// Rows the light convolution reads: the row and those before it
    pub kernel: i32,
    pub norm_eps: f32,
    /// The channels of the two convolutions that come first
    pub channels: [i32; 2],
    /// The width the tower's rows are projected to before the text model's; `None` for a tower
    /// without that projection
    pub output_dims: Option<i32>,
    /// Whether the linear layers hold their inputs and outputs within bounds of the checkpoint
    pub clipped: bool,
    /// The text model's width
    pub text_hidden_size: i32,
    pub audio_token: u32,
    pub begin_audio_token: u32,
    pub end_audio_token: u32,
}

impl AudioConfig {
    /// Reads the text of a `config.json`; `None` for a checkpoint without an audio tower.
    pub fn from_json(text: &str) -> Result<Option<AudioConfig>> {
        let root: Value = serde_json::from_str(text).map_err(|e| Error::new(format!("config.json: {e}")))?;
        let audio = &root["audio_config"];
        if !audio.is_object() {
            return Ok(None);
        }
        let int = |key: &str, otherwise: i32| audio[key].as_i64().map_or(otherwise, |v| v as i32);
        let float = |key: &str, otherwise: f32| audio[key].as_f64().map_or(otherwise, |v| v as f32);
        if let Some(activation) = audio["hidden_act"].as_str() {
            if activation != "silu" {
                return Err(Error::new(format!("config.json: an audio tower with the activation {activation}")));
            }
        }
        let channels = match audio["subsampling_conv_channels"].as_array() {
            Some(list) if list.len() == 2 => {
                let channel = |index: usize| list[index].as_i64().map(|v| v as i32);
                match (channel(0), channel(1)) {
                    (Some(first), Some(second)) => [first, second],
                    _ => return Err(Error::new("config.json: subsampling_conv_channels are not numbers")),
                }
            }
            Some(list) => {
                return Err(Error::new(format!("config.json: an audio tower of {} convolutions", list.len())));
            }
            None => [128, 32],
        };
        let text = root.get("text_config").unwrap_or(&root);
        let token = |key: &str, otherwise: u32| root[key].as_u64().map_or(otherwise, |v| v as u32);
        let config = AudioConfig {
            hidden_size: int("hidden_size", 1024),
            layers: int("num_hidden_layers", 12),
            heads: int("num_attention_heads", 8),
            chunk: int("attention_chunk_size", 12),
            past: (int("attention_context_left", 13) - 1).max(0),
            future: int("attention_context_right", 0),
            logit_cap: float("attention_logit_cap", 50.0),
            invalid_logit: float("attention_invalid_logits_value", -1e9),
            clipping: float("gradient_clipping", 1e10),
            residual_weight: float("residual_weight", 0.5),
            kernel: int("conv_kernel_size", 5),
            norm_eps: float("rms_norm_eps", 1e-6),
            channels,
            output_dims: match audio.get("output_proj_dims") {
                Some(Value::Null) => None,
                Some(value) => value.as_i64().map(|v| v as i32),
                None => Some(1536),
            },
            clipped: audio["use_clipped_linears"].as_bool().unwrap_or(true),
            text_hidden_size: text["hidden_size"]
                .as_i64()
                .map(|v| v as i32)
                .ok_or_else(|| Error::new("config.json: no integer hidden_size"))?,
            audio_token: token("audio_token_id", 258_881),
            begin_audio_token: token("boa_token_id", 256_000),
            end_audio_token: token("eoa_token_index", 258_883),
        };
        let c = &config;
        if c.hidden_size < 2
            || c.hidden_size % 2 != 0
            || c.heads < 1
            || c.hidden_size % c.heads != 0
            || c.layers < 1
            || c.chunk < 1
            || c.future < 0
            || c.kernel < 1
            || c.channels.iter().any(|&channels| channels < 1)
        {
            return Err(Error::new(format!("config.json: an audio tower of {config:?}")));
        }
        Ok(Some(config))
    }

    /// Rows of the context of a chunk: the chunk and what it sees before and after.
    fn context(&self) -> i32 {
        self.chunk + self.past + self.future
    }

    /// The distances the attention encodes: from `past` rows before to `future` rows after.
    fn span(&self) -> i32 {
        self.past + self.future + 1
    }
}

/// What a convolution of kernel 3, stride 2 and padding 1 leaves of a length.
fn halved(length: i32) -> i32 {
    (length + 2 - 3) / 2 + 1
}

/// A float32 scalar.
fn scalar(value: f32) -> Result<Array> {
    Array::scalar(value)
}

/// `x` held within `-bound` and `bound`.
fn held(x: &Array, bound: f32) -> Result<Array> {
    x.clip(Some(&scalar(-bound)?), Some(&scalar(bound)?))
}

/// `x` with `before` and `after` rows of zeros (false, for a mask) along its second axis.
fn padded_rows(x: &Array, before: i32, after: i32) -> Result<Array> {
    if before == 0 && after == 0 {
        return Ok(x.clone());
    }
    let mut widths = vec![(0, 0); x.shape().len()];
    widths[1] = (before, after);
    match x.dtype() {
        Some(Dtype::Bool) => x.pad(&widths, &Array::scalar(false)?),
        _ => x.pad(&widths, &scalar(0.0)?),
    }
}

/// A linear layer that holds its input and its output within bounds stored beside its matrix
/// (mlx-vlm's `ClippableLinear`).
struct ClippedLinear {
    linear: Linear,
    /// `input_min`, `input_max`, `output_min`, `output_max`
    bounds: Option<[Array; 4]>,
}

const BOUNDS: [&str; 4] = ["input_min", "input_max", "output_min", "output_max"];

impl ClippedLinear {
    fn load(params: &Params, clipped: bool) -> Result<ClippedLinear> {
        let bounds = match clipped {
            true => Some([
                params.take(BOUNDS[0])?,
                params.take(BOUNDS[1])?,
                params.take(BOUNDS[2])?,
                params.take(BOUNDS[3])?,
            ]),
            false => None,
        };
        Ok(ClippedLinear { linear: Linear::load(&params.sub("linear"))?, bounds })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        match &self.bounds {
            Some([input_min, input_max, output_min, output_max]) => self
                .linear
                .forward(&x.clip(Some(input_min), Some(input_max))?)?
                .clip(Some(output_min), Some(output_max)),
            None => self.linear.forward(x),
        }
    }
}

impl Parameters for ClippedLinear {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.linear.parameters_under("linear", visit);
        if let Some(bounds) = &self.bounds {
            for (name, bound) in BOUNDS.iter().zip(bounds) {
                bound.parameters_under(name, visit);
            }
        }
    }
}

/// A feed-forward part: `x + weight * norm(clip(second(silu(first(norm(clip(x)))))))`.
struct FeedForward {
    pre_norm: Array,
    first: ClippedLinear,
    second: ClippedLinear,
    post_norm: Array,
}

impl FeedForward {
    fn load(params: &Params, config: &AudioConfig) -> Result<FeedForward> {
        Ok(FeedForward {
            pre_norm: params.take("pre_layer_norm.weight")?,
            first: ClippedLinear::load(&params.sub("ffw_layer_1"), config.clipped)?,
            second: ClippedLinear::load(&params.sub("ffw_layer_2"), config.clipped)?,
            post_norm: params.take("post_layer_norm.weight")?,
        })
    }

    fn forward(&self, x: &Array, config: &AudioConfig) -> Result<Array> {
        // these norms keep the reference's own epsilon, whatever the configuration's
        let normed = rms_norm(&held(x, config.clipping)?, Some(&self.pre_norm), 1e-6)?;
        let fed = self.second.forward(&nn::silu(&self.first.forward(&normed)?)?)?;
        let fed = rms_norm(&held(&fed, config.clipping)?, Some(&self.post_norm), 1e-6)?;
        x.add(&fed.mul_scalar(config.residual_weight)?)
    }
}

impl Parameters for FeedForward {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.pre_norm.parameters_under("pre_layer_norm.weight", visit);
        self.first.parameters_under("ffw_layer_1", visit);
        self.second.parameters_under("ffw_layer_2", visit);
        self.post_norm.parameters_under("post_layer_norm.weight", visit);
    }
}

/// What every layer's attention shares: where the rows of a chunk's context come from, and
/// which of them each row of a chunk may attend to.
struct Chunks {
    /// `[chunk, context]`: true where a row of a chunk attends to a row of its context
    allowed: Array,
    /// The sinusoidal encoding of each distance, `[1, span, hidden]`, float32
    distances: Array,
}

impl Chunks {
    fn new(config: &AudioConfig) -> Result<Chunks> {
        let (chunk, context) = (config.chunk, config.context());
        let mut allowed = vec![false; (chunk * context) as usize];
        for row in 0..chunk {
            for place in 0..context {
                // how far before the row the context's row is
                let back = row + config.past - place;
                let past = back >= 0 && back < config.past;
                let future = back < 0 && -back < config.future;
                allowed[(row * context + place) as usize] = past || future;
            }
        }
        // sines in the first half of the features and cosines in the second, at timescales from
        // 1 to 10,000, computed with MLX in float32, as the reference computes them
        let half = config.hidden_size / 2;
        let increment = 10000f64.ln() / (half - 1).max(1) as f64;
        let timescales = Array::arange(0.0, half as f64, 1.0, Dtype::Float32)?.mul_scalar(-increment as f32)?.exp()?;
        let places = Array::arange(config.past as f64, -(config.future as f64) - 1.0, -1.0, Dtype::Float32)?;
        let scaled = places.reshape(&[1, config.span(), 1])?.mul(&timescales.reshape(&[1, 1, half])?)?;
        let distances = concatenate(&[&scaled.sin()?, &scaled.cos()?], -1)?;
        distances.eval()?;
        Ok(Chunks { allowed: Array::from_slice(&allowed, &[chunk, context])?, distances })
    }

    /// `x`, `[1, rows, ...]`, as chunks: `[1, chunks, chunk, ...]`, the last one filled with
    /// zeros.
    fn chunked(&self, x: &Array, config: &AudioConfig) -> Result<Array> {
        let shape = x.shape();
        let chunks = (shape[1] + config.chunk - 1) / config.chunk;
        let padded = padded_rows(x, 0, chunks * config.chunk - shape[1])?;
        let mut cut = vec![1, chunks, config.chunk];
        cut.extend_from_slice(&shape[2..]);
        padded.reshape(&cut)
    }

    /// `x`, `[1, rows, ...]`, as each chunk's context: `[1, chunks, context, ...]`, with zeros
    /// (false, for a mask) where a context reaches past the ends.
    fn contexts(&self, x: &Array, config: &AudioConfig) -> Result<Array> {
        let shape = x.shape();
        let (chunk, context) = (config.chunk, config.context());
        let chunks = (shape[1] + chunk - 1) / chunk;
        let padded = padded_rows(x, config.past, config.future + chunk - 1)?;
        let places: Vec<i32> = (0..chunks).flat_map(|c| (0..context).map(move |place| c * chunk + place)).collect();
        let taken = padded.take(&Array::from_i32(&places, &[chunks * context])?, 1)?;
        let mut cut = vec![1, chunks, context];
        cut.extend_from_slice(&shape[2..]);
        taken.reshape(&cut)
    }
}

/// The attention of a block.
struct Attention {
    q_proj: ClippedLinear,
    k_proj: ClippedLinear,
    v_proj: ClippedLinear,
    post: ClippedLinear,
    relative_k_proj: Linear,
    per_dim_scale: Array,
    /// The scale of each feature of the queries, `[head_dim]`, in the weights' type
    query_scale: Array,
    /// The keys of the distances, `[heads, head_dim, span]`, float32
    distance_keys: Array,
}

impl Attention {
    fn load(params: &Params, config: &AudioConfig, chunks: &Chunks) -> Result<Attention> {
        let (heads, head_dim) = (config.heads, config.hidden_size / config.heads);
        let relative_k_proj = Linear::load(&params.sub("relative_k_proj"))?;
        let per_dim_scale = params.take("per_dim_scale")?;
        let dtype = per_dim_scale.dtype().ok_or_else(|| Error::new("per_dim_scale has no element type"))?;
        // the reference scales the queries by `head_dim^-0.5 / ln 2` times the softplus of the
        // learned scale, and the keys by `ln(1 + e) / ln 2`
        let query_scale = nn::softplus(&per_dim_scale)?
            .mul_scalar(((head_dim as f64).powf(-0.5) / std::f64::consts::LN_2) as f32)?;
        // the projection of the distances' encoding, in the weights' type, then float32
        let keys = relative_k_proj.forward(&chunks.distances.astype(dtype)?)?;
        let distance_keys = keys
            .reshape(&[config.span(), heads, head_dim])?
            .astype(Dtype::Float32)?
            .transpose_axes(&[1, 2, 0])?;
        mlx_rt::eval_all(&[&query_scale, &distance_keys])?;
        Ok(Attention {
            q_proj: ClippedLinear::load(&params.sub("q_proj"), config.clipped)?,
            k_proj: ClippedLinear::load(&params.sub("k_proj"), config.clipped)?,
            v_proj: ClippedLinear::load(&params.sub("v_proj"), config.clipped)?,
            post: ClippedLinear::load(&params.sub("post"), config.clipped)?,
            relative_k_proj,
            per_dim_scale,
            query_scale,
            distance_keys,
        })
    }

    /// `x` is `[1, rows, hidden]`; `present` is `[1, chunks, context]`, true where a context's
    /// row is a row of the sound.
    fn forward(&self, x: &Array, present: &Array, chunks: &Chunks, config: &AudioConfig) -> Result<Array> {
        let rows = x.shape()[1];
        let (heads, head_dim) = (config.heads, config.hidden_size / config.heads);
        let (chunk, context, span) = (config.chunk, config.context(), config.span());
        let by_head = |linear: &ClippedLinear| -> Result<Array> {
            linear.forward(x)?.astype(Dtype::Float32)?.reshape(&[1, rows, heads, head_dim])
        };
        let queries = by_head(&self.q_proj)?.mul(&self.query_scale)?;
        let keys =
            by_head(&self.k_proj)?.mul_scalar(((1.0 + std::f64::consts::E).ln() / std::f64::consts::LN_2) as f32)?;
        let values = by_head(&self.v_proj)?;

        // [1, heads, chunks, chunk, head_dim] and [1, heads, chunks, head_dim, context]
        let queries = chunks.chunked(&queries, config)?.transpose_axes(&[0, 3, 1, 2, 4])?;
        let keys = chunks.contexts(&keys, config)?.transpose_axes(&[0, 3, 1, 4, 2])?;
        let values = chunks.contexts(&values, config)?;
        let count = queries.shape()[2];

        let by_content = queries.matmul(&keys)?;
        // each query against the keys of the distances, then every row moved one place further
        // than the row above it, which brings a distance to the context's row at that distance
        let by_distance = queries
            .reshape(&[1, heads, count * chunk, head_dim])?
            .matmul(&self.distance_keys)?
            .reshape(&[1, heads, count, chunk, span])?
            .pad(&[(0, 0), (0, 0), (0, 0), (0, 0), (0, context + 1 - span)], &scalar(0.0)?)?
            .reshape(&[1, heads, count, chunk * (context + 1)])?
            .slice_axis(-1, 0, chunk * context, 1)?
            .reshape(&[1, heads, count, chunk, context])?;

        let cap = scalar(config.logit_cap)?;
        let scores = by_content.add(&by_distance)?.div(&cap)?.tanh()?.mul(&cap)?;
        let seen = present
            .reshape(&[1, 1, count, 1, context])?
            .logical_and(&chunks.allowed.reshape(&[1, 1, 1, chunk, context])?)?;
        let scores = where_(&seen, &scores, &scalar(config.invalid_logit)?)?;
        let mixed = einsum("bnuwc,bucnh->buwnh", &[&scores.softmax(-1)?, &values])?
            .reshape(&[1, count * chunk, heads * head_dim])?
            .slice_axis(1, 0, rows, 1)?;
        self.post.forward(&mixed)
    }
}

impl Parameters for Attention {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.q_proj.parameters_under("q_proj", visit);
        self.k_proj.parameters_under("k_proj", visit);
        self.v_proj.parameters_under("v_proj", visit);
        self.post.parameters_under("post", visit);
        self.relative_k_proj.parameters_under("relative_k_proj", visit);
        self.per_dim_scale.parameters_under("per_dim_scale", visit);
    }
}

/// The light convolution of a block: a gated projection, a convolution of each feature over
/// the row and those before it, a norm, and a projection, added to the stream.
struct LightConvolution {
    pre_norm: Array,
    start: ClippedLinear,
    /// `[hidden, kernel, 1]`
    kernel: Array,
    norm: Array,
    end: ClippedLinear,
}

impl LightConvolution {
    fn load(params: &Params, config: &AudioConfig) -> Result<LightConvolution> {
        let kernel = params.take("depthwise_conv1d.weight")?;
        let shape = kernel.shape();
        if shape.len() != 3 || shape[0] != config.hidden_size {
            return Err(Error::new(format!("a light convolution's kernel of shape {shape:?}")));
        }
        // stored `[hidden, 1, kernel]` by PyTorch, `[hidden, kernel, 1]` by MLX
        let kernel = if shape[2] != 1 { kernel.transpose_axes(&[0, 2, 1])? } else { kernel };
        if kernel.shape() != [config.hidden_size, config.kernel, 1] {
            return Err(Error::new(format!("a light convolution's kernel of shape {shape:?}")));
        }
        Ok(LightConvolution {
            pre_norm: params.take("pre_layer_norm.weight")?,
            start: ClippedLinear::load(&params.sub("linear_start"), config.clipped)?,
            kernel,
            norm: params.take("conv_norm.weight")?,
            end: ClippedLinear::load(&params.sub("linear_end"), config.clipped)?,
        })
    }

    fn forward(&self, x: &Array, config: &AudioConfig) -> Result<Array> {
        let started = self.start.forward(&rms_norm(x, Some(&self.pre_norm), config.norm_eps)?)?;
        let halves = started.split(2, -1)?;
        let gated = halves[0].mul(&halves[1].sigmoid()?)?;
        let convolved =
            conv1d(&padded_rows(&gated, config.kernel - 1, 0)?, &self.kernel, 1, 0, 1, config.hidden_size)?;
        let normed = rms_norm(&held(&convolved, config.clipping)?, Some(&self.norm), config.norm_eps)?;
        self.end.forward(&nn::silu(&normed)?)?.add(x)
    }
}

impl Parameters for LightConvolution {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.pre_norm.parameters_under("pre_layer_norm.weight", visit);
        self.start.parameters_under("linear_start", visit);
        self.kernel.parameters_under("depthwise_conv1d.weight", visit);
        self.norm.parameters_under("conv_norm.weight", visit);
        self.end.parameters_under("linear_end", visit);
    }
}

/// One conformer block.
struct Block {
    feed_forward1: FeedForward,
    attention: Attention,
    light: LightConvolution,
    feed_forward2: FeedForward,
    norm_pre_attention: Array,
    norm_post_attention: Array,
    norm_out: Array,
}

impl Block {
    fn load(params: &Params, config: &AudioConfig, chunks: &Chunks) -> Result<Block> {
        Ok(Block {
            feed_forward1: FeedForward::load(&params.sub("feed_forward1"), config)?,
            attention: Attention::load(&params.sub("self_attn"), config, chunks)?,
            light: LightConvolution::load(&params.sub("lconv1d"), config)?,
            feed_forward2: FeedForward::load(&params.sub("feed_forward2"), config)?,
            norm_pre_attention: params.take("norm_pre_attn.weight")?,
            norm_post_attention: params.take("norm_post_attn.weight")?,
            norm_out: params.take("norm_out.weight")?,
        })
    }

    fn forward(&self, x: &Array, present: &Array, chunks: &Chunks, config: &AudioConfig) -> Result<Array> {
        let x = self.feed_forward1.forward(x, config)?;
        let normed = rms_norm(&held(&x, config.clipping)?, Some(&self.norm_pre_attention), 1e-6)?;
        let attended = self.attention.forward(&normed, present, chunks, config)?;
        let x = x.add(&rms_norm(&held(&attended, config.clipping)?, Some(&self.norm_post_attention), 1e-6)?)?;
        let x = self.feed_forward2.forward(&self.light.forward(&x, config)?, config)?;
        rms_norm(&held(&x, config.clipping)?, Some(&self.norm_out), 1e-6)
    }
}

impl Parameters for Block {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.feed_forward1.parameters_under("feed_forward1", visit);
        self.attention.parameters_under("self_attn", visit);
        self.light.parameters_under("lconv1d", visit);
        self.feed_forward2.parameters_under("feed_forward2", visit);
        self.norm_pre_attention.parameters_under("norm_pre_attn.weight", visit);
        self.norm_post_attention.parameters_under("norm_post_attn.weight", visit);
        self.norm_out.parameters_under("norm_out.weight", visit);
    }
}

/// The tower and the projection into the text model's width.
pub struct Audio {
    pub config: AudioConfig,
    /// The two convolutions that come first: the kernel, `[channels, 3, 3, inputs]`, and the
    /// weight of the norm over the channels
    convolutions: [(Array, Array); 2],
    input_proj: Linear,
    blocks: Vec<Block>,
    output_proj: Option<Linear>,
    projection: Linear,
    chunks: Chunks,
}

impl Parameters for Audio {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        for (index, (kernel, norm)) in self.convolutions.iter().enumerate() {
            let layer = format!("audio_tower.subsample_conv_projection.layer{index}");
            kernel.parameters_under(&format!("{layer}.conv.weight"), visit);
            norm.parameters_under(&format!("{layer}.norm.weight"), visit);
        }
        self.input_proj.parameters_under("audio_tower.subsample_conv_projection.input_proj_linear", visit);
        self.blocks.parameters_under("audio_tower.layers", visit);
        if let Some(output_proj) = &self.output_proj {
            output_proj.parameters_under("audio_tower.output_proj", visit);
        }
        self.projection.parameters_under("embed_audio.embedding_projection", visit);
    }
}

impl Audio {
    /// Builds the tower from a checkpoint, taking its arrays (`audio_tower.*`, `embed_audio.*`)
    /// out of `params`.
    pub fn new(config: &AudioConfig, params: &Params) -> Result<Audio> {
        let tower = params.sub("audio_tower");
        let first = tower.sub("subsample_conv_projection");
        let convolution = |index: usize, inputs: i32| -> Result<(Array, Array)> {
            let layer = first.sub(format!("layer{index}"));
            let kernel = layer.take("conv.weight")?;
            let shape = kernel.shape();
            if shape.len() != 4 || shape[0] != config.channels[index] {
                return Err(Error::new(format!("the kernel of convolution {index} has shape {shape:?}")));
            }
            // stored `[channels, inputs, 3, 3]` by PyTorch, `[channels, 3, 3, inputs]` by MLX
            let kernel = if shape[3] != inputs { kernel.transpose_axes(&[0, 2, 3, 1])? } else { kernel };
            if kernel.shape() != [config.channels[index], 3, 3, inputs] {
                return Err(Error::new(format!("the kernel of convolution {index} has shape {shape:?}")));
            }
            Ok((kernel, layer.take("norm.weight")?))
        };
        let convolutions = [convolution(0, 1)?, convolution(1, config.channels[0])?];
        let chunks = Chunks::new(config)?;
        let layers = tower.sub("layers");
        Ok(Audio {
            config: config.clone(),
            convolutions,
            input_proj: Linear::load(&first.sub("input_proj_linear"))?,
            blocks: (0..config.layers)
                .map(|index| Block::load(&layers.sub(index), config, &chunks))
                .collect::<Result<_>>()?,
            output_proj: match config.output_dims {
                Some(_) => Some(Linear::load(&tower.sub("output_proj"))?),
                None => None,
            },
            projection: Linear::load(&params.sub("embed_audio.embedding_projection"))?,
            chunks,
        })
    }

    /// The embeddings of one sound, float32 `[soft tokens, text hidden]`, from its features
    /// ([`Extractor::log_mel`](super::features::Extractor::log_mel) makes them).
    pub fn encode(&self, features: &Features) -> Result<Array> {
        let config = &self.config;
        let Features { mel_bins, frames, values } = features;
        if *frames == 0 || *mel_bins == 0 || values.len() != frames * mel_bins {
            return Err(Error::new(format!(
                "features of {frames} frames of {mel_bins} filters in {} numbers",
                values.len()
            )));
        }
        // [1, frames, filters, 1]: a picture of one channel
        let mut x = Array::from_f32(values, &[1, *frames as i32, *mel_bins as i32, 1])?;
        let mut filters = *mel_bins as i32;
        for (kernel, norm) in &self.convolutions {
            let convolved = conv2d(&x, kernel, [2, 2], [1, 1], [1, 1], 1)?;
            x = nn::relu(&layer_norm(&convolved, Some(norm), None, config.norm_eps)?)?;
            filters = halved(filters);
        }
        let rows = x.shape()[1];
        let flat = x.reshape(&[1, rows, filters * config.channels[1]])?;
        let mut h = self.input_proj.forward(&flat).map_err(|e| {
            Error::new(format!("features of {mel_bins} filters are not what the tower's projection reads: {e}"))
        })?;

        // every row is a row of the sound; a context's rows past the ends are not
        let present = self.chunks.contexts(&Array::from_slice(&vec![true; rows as usize], &[1, rows])?, config)?;
        for block in &self.blocks {
            h = block.forward(&h, &present, &self.chunks, config)?;
        }
        if let Some(output_proj) = &self.output_proj {
            h = output_proj.forward(&h)?;
        }
        let projected = self.projection.forward(&rms_norm(&h, None, config.norm_eps)?)?;
        projected.reshape(&[rows, config.text_hidden_size])
    }
}
