//! The EmbeddingGemma 2 encoder: rows of token ids, or an image, in; one vector of length one
//! for each out.
//!
//! Written from mlx-vlm 0.8.3 (MIT license, <https://github.com/Blaizzy/mlx-vlm>):
//! `mlx_vlm/models/embedding_gemma2/language.py`, `embedding_gemma2.py` and `config.py`, and
//! `mlx_vlm/models/pooling.py`, the same operations in the same order and element types. The
//! checkpoint this is run with is `google/embeddinggemma-2` as mlx-vlm converts it, whose weight
//! names are the ones read here.
//!
//! The text stack is Gemma 4's with these differences:
//!
//! - It is an encoder. Every position sees every other, before it and after it; in the sliding
//!   layers a position sees those within `sliding_window` of it on both sides, the one at that
//!   distance included. The positions of a row's padding are seen by none.
//! - Each layer has an input of its own, made from the embeddings the first layer reads (of
//!   tokens, or of an image's soft tokens): one projection of them cut into one part per layer
//!   and normalized, which the layer adds to its stream after its MLP, through a gate.
//! - The heads of a layer are sized by the configuration's `per_layer_config`: the layers that
//!   see every position have wider heads and fewer key heads than the sliding ones.
//! - After the last layer: the final norm, a projection to the width of the vectors, the mean
//!   over the positions that are not padding, and the vector divided by its length.
//!
//! An image is a row of its own: the first token, the token that begins an image, one
//! placeholder for each soft token of the image, the token that ends it, the last token. The
//! placeholders' embeddings are the vision tower's ([`crate::gemma4::vision`], Gemma 4's tower),
//! the others' the token table's.
//!
//! # Element types
//!
//! As in mlx-vlm, the layers compute in the element type of the weights (bfloat16 as the
//! checkpoint ships). The angles of the rotary encoding are float32 (positions times
//! frequencies), and their cosines and sines are rounded to the weights' type. The mean over the
//! positions and the vector's length are float32, and so are the vectors.
//!
//! The frequencies are computed with the same MLX operations as mlx-vlm computes them with
//! (`1 / base^(2i / dims)` in float32), so on one device they are the same numbers. They need
//! not be: `tests/embedding_gemma2/real.rs` has what the vectors move by when every frequency is
//! one step of float32 away.
use std::path::Path;

use mlx_rt::fast::{rms_norm, scaled_dot_product_attention, Mask};
use mlx_rt::{concatenate, nn, where_, Array, Dtype, Embedding, Error, Linear, Parameters, Params, Result};
use serde_json::Value;

use crate::gemma4::image::{ImageOptions, Prepared};
use crate::gemma4::vision::{Vision, VisionConfig};
use crate::Checkpoint;

/// The most soft tokens of one image the checkpoint's processor can be asked for: the sizes an
/// image is resized for ([`Model::image_options`]).
pub const IMAGE_BUDGETS: [usize; 5] = [70, 140, 280, 560, 1120];

/// What one layer's attention is made of.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerConfig {
    /// True for a layer whose positions see those within the window on both sides, false for one
    /// whose positions see every position
    pub sliding: bool,
    pub heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    /// The base of the layer's rotary encoding
    pub rope_base: f32,
}

/// The numbers of `config.json` the encoder depends on.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub hidden_size: i32,
    pub vocab_size: i32,
    pub norm_eps: f32,
    pub intermediate_size: i32,
    /// The width of the vectors
    pub embedding_dim: i32,
    /// The width of each layer's own input (`hidden_size_per_layer_input`); 0 for a model
    /// without them
    pub per_layer_input: i32,
    /// How far on either side a position of a sliding layer sees
    pub window: i32,
    /// One entry per layer
    pub layers: Vec<LayerConfig>,
    /// The token rows are padded with
    pub pad_token: u32,
    /// The first token of a row, as the tokenizer writes it
    pub bos_token: u32,
    /// The last token of a row
    pub eos_token: u32,
    /// The placeholder of an image's soft token, if the configuration names one
    pub image_token: Option<u32>,
    /// The placeholders of a video's and a sound's soft tokens: rows with them are refused
    pub other_media_tokens: Vec<u32>,
}

impl Config {
    /// Reads the text of a `config.json`: the encoder's numbers are under `text_config`.
    pub fn from_json(text: &str) -> Result<Config> {
        let root: Value = serde_json::from_str(text).map_err(|e| Error::new(format!("config.json: {e}")))?;
        let model = &root["text_config"];
        if !model.is_object() {
            return Err(Error::new("config.json: no text_config"));
        }
        let int = |key: &str| -> Result<i32> {
            model[key].as_i64().map(|v| v as i32).ok_or_else(|| Error::new(format!("config.json: no integer {key}")))
        };
        let token = |value: &Value| value.as_u64().map(|v| v as u32);
        if model["attention_bias"].as_bool().unwrap_or(false) {
            return Err(Error::new("config.json: attention with biases is not written here"));
        }
        if let Some(activation) = model["hidden_activation"].as_str() {
            if activation != "gelu_pytorch_tanh" {
                return Err(Error::new(format!("config.json: the activation {activation} is not written here")));
            }
        }
        let count = int("num_hidden_layers")?;
        if count < 1 {
            return Err(Error::new("config.json: no layers"));
        }
        // as mlx-vlm fills in what the configuration leaves out: every sixth layer sees every
        // position, and the last one does whatever the list says
        let mut sliding: Vec<bool> = match model["layer_types"].as_array() {
            Some(types) => types
                .iter()
                .map(|t| match t.as_str() {
                    Some("sliding_attention") => Ok(true),
                    Some("full_attention") => Ok(false),
                    other => Err(Error::new(format!("config.json: a layer of type {other:?}"))),
                })
                .collect::<Result<_>>()?,
            None => (0..count).map(|i| (i + 1) % 6 != 0).collect(),
        };
        if sliding.len() != count as usize {
            return Err(Error::new("config.json: layer_types is not one per layer"));
        }
        sliding[count as usize - 1] = false;

        let (heads, kv_heads, head_dim) = (int("num_attention_heads")?, int("num_key_value_heads")?, int("head_dim")?);
        let rope = &model["rope_parameters"];
        let base = |kind: &str, default: f64| -> Result<f32> {
            let entry = &rope[kind];
            match entry["rope_type"].as_str().unwrap_or("default") {
                "default" => Ok(entry["rope_theta"].as_f64().unwrap_or(default) as f32),
                other => Err(Error::new(format!("config.json: rotary encoding of type {other}"))),
            }
        };
        let (sliding_base, full_base) = (base("sliding_attention", 10_000.0)?, base("full_attention", 1_000_000.0)?);
        let mut layers: Vec<LayerConfig> = sliding
            .iter()
            .map(|&sliding| LayerConfig {
                sliding,
                heads,
                kv_heads,
                head_dim,
                rope_base: if sliding { sliding_base } else { full_base },
            })
            .collect();
        match model["per_layer_config"].as_object() {
            Some(overrides) => {
                for (index, entry) in overrides {
                    let layer = index
                        .parse::<usize>()
                        .ok()
                        .and_then(|index| layers.get_mut(index))
                        .ok_or_else(|| Error::new(format!("config.json: per_layer_config for layer {index}")))?;
                    let number = |key: &str, now: i32| entry[key].as_i64().map(|v| v as i32).unwrap_or(now);
                    layer.head_dim = number("head_dim", layer.head_dim);
                    layer.heads = number("num_attention_heads", layer.heads);
                    layer.kv_heads = number("num_key_value_heads", layer.kv_heads);
                }
            }
            // mlx-vlm's sizes for a configuration without the entry
            None => {
                for layer in layers.iter_mut().filter(|layer| !layer.sliding) {
                    layer.head_dim = 512;
                    layer.kv_heads = 1;
                }
            }
        }
        for (index, layer) in layers.iter().enumerate() {
            let LayerConfig { heads, kv_heads, head_dim, .. } = *layer;
            if heads < 1 || kv_heads < 1 || heads % kv_heads != 0 || head_dim < 2 || head_dim % 2 != 0 {
                return Err(Error::new(format!(
                    "config.json: layer {index} with {heads} heads, {kv_heads} key heads of {head_dim} features"
                )));
            }
        }
        let other_media_tokens =
            ["video_token_id", "audio_token_id"].iter().filter_map(|key| token(&root[*key])).collect();
        Ok(Config {
            hidden_size: int("hidden_size")?,
            vocab_size: int("vocab_size")?,
            norm_eps: model["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            intermediate_size: int("intermediate_size")?,
            embedding_dim: int("embedding_dim")?,
            per_layer_input: model["hidden_size_per_layer_input"].as_i64().unwrap_or(0) as i32,
            window: model["sliding_window"].as_i64().unwrap_or(512) as i32,
            layers,
            pad_token: token(&model["pad_token_id"]).unwrap_or(0),
            bos_token: token(&model["bos_token_id"]).unwrap_or(2),
            eos_token: token(&model["eos_token_id"]).unwrap_or(1),
            image_token: token(&root["image_token_id"]),
            other_media_tokens,
        })
    }
}

/// The rotary encoding of the layers of one head width and base: the frequencies, as mlx-vlm's
/// `RotaryEmbedding` computes them.
struct Rotary {
    dims: i32,
    base: f32,
    /// `[dims / 2]`, float32
    frequencies: Array,
}

impl Rotary {
    fn new(dims: i32, base: f32) -> Result<Rotary> {
        let exponents = Array::arange(0.0, dims as f64, 2.0, Dtype::Float32)?.div(&Array::scalar(dims as f32)?)?;
        let frequencies = Array::scalar(1.0f32)?.div(&Array::scalar(base)?.power(&exponents)?)?;
        frequencies.eval()?;
        Ok(Rotary { dims, base, frequencies })
    }

    /// The cosines and sines for the positions `0..length`, `[1, 1, length, dims]` each: the
    /// angles in float32, their cosines and sines rounded to `dtype`.
    fn turns(&self, length: i32, dtype: Dtype) -> Result<(Array, Array)> {
        let positions = Array::arange(0.0, length as f64, 1.0, Dtype::Int32)?.astype(Dtype::Float32)?;
        let angles = positions.expand_dims(-1)?.mul(&self.frequencies)?;
        let angles = concatenate(&[&angles, &angles], -1)?.reshape(&[1, 1, length, self.dims])?;
        Ok((angles.cos()?.astype(dtype)?, angles.sin()?.astype(dtype)?))
    }
}

/// `x` (`[rows, heads, length, dims]`) turned by the cosines and sines of its positions.
fn turned(x: &Array, (cos, sin): &(Array, Array)) -> Result<Array> {
    let dims = *x.shape().last().ok_or_else(|| Error::new("a rotation of a scalar"))?;
    let first = x.slice_axis(-1, 0, dims / 2, 1)?;
    let second = x.slice_axis(-1, dims / 2, dims, 1)?;
    let rotated = concatenate(&[&second.neg()?, &first], -1)?;
    x.mul(cos)?.add(&rotated.mul(sin)?)
}

/// What the positions of a call may look at: the masks of the two kinds of layer.
struct Sight {
    /// `None` where every position sees every other
    full: Option<Array>,
    sliding: Option<Array>,
}

impl Sight {
    fn mask(&self, sliding: bool) -> Mask<'_> {
        match if sliding { &self.sliding } else { &self.full } {
            Some(mask) => Mask::Array(mask),
            None => Mask::None,
        }
    }
}

struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: Array,
    k_norm: Array,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    /// Which of the model's rotary encodings is this layer's
    rotary: usize,
    eps: f32,
}

impl Attention {
    fn load(params: &Params, layer: &LayerConfig, rotary: usize, eps: f32) -> Result<Attention> {
        Ok(Attention {
            q_proj: Linear::load(&params.sub("q_proj"))?,
            k_proj: Linear::load(&params.sub("k_proj"))?,
            v_proj: Linear::load(&params.sub("v_proj"))?,
            o_proj: Linear::load(&params.sub("o_proj"))?,
            q_norm: params.take("q_norm.weight")?,
            k_norm: params.take("k_norm.weight")?,
            heads: layer.heads,
            kv_heads: layer.kv_heads,
            head_dim: layer.head_dim,
            rotary,
            eps,
        })
    }

    /// `x` is `[rows, length, hidden]`.
    fn forward(&self, x: &Array, mask: Mask<'_>, turns: &[(Array, Array)]) -> Result<Array> {
        let (rows, length) = (x.shape()[0], x.shape()[1]);
        let by_head = |linear: &Linear, heads: i32, weight: Option<&Array>| -> Result<Array> {
            let split = linear.forward(x)?.reshape(&[rows, length, heads, self.head_dim])?;
            rms_norm(&split, weight, self.eps)?.transpose_axes(&[0, 2, 1, 3])
        };
        let queries = turned(&by_head(&self.q_proj, self.heads, Some(&self.q_norm))?, &turns[self.rotary])?;
        let keys = turned(&by_head(&self.k_proj, self.kv_heads, Some(&self.k_norm))?, &turns[self.rotary])?;
        let values = by_head(&self.v_proj, self.kv_heads, None)?;
        let mixed = scaled_dot_product_attention(&queries, &keys, &values, 1.0, mask)?;
        self.o_proj.forward(&mixed.transpose_axes(&[0, 2, 1, 3])?.reshape(&[
            rows,
            length,
            self.heads * self.head_dim,
        ])?)
    }
}

impl Parameters for Attention {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.q_proj.parameters_under("q_proj", visit);
        self.k_proj.parameters_under("k_proj", visit);
        self.v_proj.parameters_under("v_proj", visit);
        self.o_proj.parameters_under("o_proj", visit);
        self.q_norm.parameters_under("q_norm.weight", visit);
        self.k_norm.parameters_under("k_norm.weight", visit);
    }
}

/// A layer's own input into its stream: `x + norm(projection(gelu(gate(x)) * input))`.
struct PerLayerBlock {
    gate: Linear,
    projection: Linear,
    norm: Array,
}

impl PerLayerBlock {
    fn load(params: &Params) -> Result<PerLayerBlock> {
        Ok(PerLayerBlock {
            gate: Linear::load(&params.sub("per_layer_input_gate"))?,
            projection: Linear::load(&params.sub("per_layer_projection"))?,
            norm: params.take("post_per_layer_input_norm.weight")?,
        })
    }

    fn forward(&self, x: &Array, input: &Array, eps: f32) -> Result<Array> {
        let gated = nn::gelu_approx(&self.gate.forward(x)?)?.mul(input)?;
        x.add(&rms_norm(&self.projection.forward(&gated)?, Some(&self.norm), eps)?)
    }
}

impl Parameters for PerLayerBlock {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.gate.parameters_under("per_layer_input_gate", visit);
        self.projection.parameters_under("per_layer_projection", visit);
        self.norm.parameters_under("post_per_layer_input_norm.weight", visit);
    }
}

/// One layer: attention, then the gated MLP, each between norms and added to the stream, then
/// the layer's own input, the whole scaled by the layer's scalar.
struct Layer {
    sliding: bool,
    attention: Attention,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    per_layer: Option<PerLayerBlock>,
    input_norm: Array,
    post_attention_norm: Array,
    pre_feedforward_norm: Array,
    post_feedforward_norm: Array,
    scalar: Array,
    eps: f32,
}

impl Layer {
    fn load(params: &Params, layer: &LayerConfig, rotary: usize, config: &Config) -> Result<Layer> {
        let mlp = params.sub("mlp");
        Ok(Layer {
            sliding: layer.sliding,
            attention: Attention::load(&params.sub("self_attn"), layer, rotary, config.norm_eps)?,
            gate_proj: Linear::load(&mlp.sub("gate_proj"))?,
            up_proj: Linear::load(&mlp.sub("up_proj"))?,
            down_proj: Linear::load(&mlp.sub("down_proj"))?,
            per_layer: match config.per_layer_input {
                0 => None,
                _ => Some(PerLayerBlock::load(&params.sub("ple_block"))?),
            },
            input_norm: params.take("input_layernorm.weight")?,
            post_attention_norm: params.take("post_attention_layernorm.weight")?,
            pre_feedforward_norm: params.take("pre_feedforward_layernorm.weight")?,
            post_feedforward_norm: params.take("post_feedforward_layernorm.weight")?,
            scalar: params.take("layer_scalar")?,
            eps: config.norm_eps,
        })
    }

    fn forward(&self, x: &Array, sight: &Sight, turns: &[(Array, Array)], input: Option<&Array>) -> Result<Array> {
        let eps = self.eps;
        let mixed =
            self.attention.forward(&rms_norm(x, Some(&self.input_norm), eps)?, sight.mask(self.sliding), turns)?;
        let x = x.add(&rms_norm(&mixed, Some(&self.post_attention_norm), eps)?)?;
        let normed = rms_norm(&x, Some(&self.pre_feedforward_norm), eps)?;
        let gated = nn::gelu_approx(&self.gate_proj.forward(&normed)?)?.mul(&self.up_proj.forward(&normed)?)?;
        let x = x.add(&rms_norm(&self.down_proj.forward(&gated)?, Some(&self.post_feedforward_norm), eps)?)?;
        let x = match (&self.per_layer, input) {
            (Some(block), Some(input)) => block.forward(&x, input, eps)?,
            _ => x,
        };
        x.mul(&self.scalar)
    }
}

impl Parameters for Layer {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.attention.parameters_under("self_attn", visit);
        self.gate_proj.parameters_under("mlp.gate_proj", visit);
        self.up_proj.parameters_under("mlp.up_proj", visit);
        self.down_proj.parameters_under("mlp.down_proj", visit);
        if let Some(block) = &self.per_layer {
            block.parameters_under("ple_block", visit);
        }
        self.input_norm.parameters_under("input_layernorm.weight", visit);
        self.post_attention_norm.parameters_under("post_attention_layernorm.weight", visit);
        self.pre_feedforward_norm.parameters_under("pre_feedforward_layernorm.weight", visit);
        self.post_feedforward_norm.parameters_under("post_feedforward_layernorm.weight", visit);
        self.scalar.parameters_under("layer_scalar", visit);
    }
}

/// The layers' own inputs from the embeddings: one projection, cut into one part per layer.
struct PerLayerInputs {
    projection: Linear,
    norm: Array,
}

impl Parameters for PerLayerInputs {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.projection.parameters_under("per_layer_model_projection", visit);
        self.norm.parameters_under("per_layer_projection_norm.weight", visit);
    }
}

/// The encoder, with the vision tower when the checkpoint has one. It stays on the thread that
/// built it.
pub struct Model {
    pub config: Config,
    embedding: Embedding,
    per_layer: Option<PerLayerInputs>,
    layers: Vec<Layer>,
    norm: Array,
    projection: Linear,
    /// One for each head width and base among the layers
    rotaries: Vec<Rotary>,
    vision: Option<Vision>,
    image_options: Option<ImageOptions>,
    dtype: Dtype,
}

impl Parameters for Model {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.embedding.parameters_under("language_model.embed_tokens", visit);
        if let Some(per_layer) = &self.per_layer {
            per_layer.parameters_under("language_model.ple", visit);
        }
        self.layers.parameters_under("language_model.layers", visit);
        self.norm.parameters_under("language_model.norm.weight", visit);
        self.projection.parameters_under("language_model.embedding_projection", visit);
        if let Some(vision) = &self.vision {
            vision.parameters(visit);
        }
    }
}

impl Model {
    /// Builds the encoder from a checkpoint, taking its arrays (`language_model.*`) out of
    /// `params`, and the vision tower's (`vision_tower.*`, `embed_vision.*`) when `vision` is
    /// given.
    pub fn new(config: &Config, vision: Option<&VisionConfig>, params: &Params) -> Result<Model> {
        let text = params.sub("language_model");
        let norm = text.take("norm.weight")?;
        let dtype = norm.dtype().ok_or_else(|| Error::new("the final norm has no element type"))?;
        let mut rotaries: Vec<Rotary> = Vec::new();
        let mut layers = Vec::with_capacity(config.layers.len());
        for (index, layer) in config.layers.iter().enumerate() {
            let known = rotaries.iter().position(|r| r.dims == layer.head_dim && r.base == layer.rope_base);
            let rotary = match known {
                Some(rotary) => rotary,
                None => {
                    rotaries.push(Rotary::new(layer.head_dim, layer.rope_base)?);
                    rotaries.len() - 1
                }
            };
            layers.push(Layer::load(&text.sub("layers").sub(index), layer, rotary, config)?);
        }
        let vision = match vision {
            Some(vision) if vision.text_hidden_size != config.hidden_size => {
                return Err(Error::new("config.json: the vision tower's projection is not of the encoder's width"));
            }
            Some(vision) => Some(Vision::new(vision, params)?),
            None => None,
        };
        let image_options = vision.as_ref().map(|vision| ImageOptions {
            patch: vision.config.patch_size as usize,
            pooling: vision.config.pooling as usize,
            soft_tokens: vision.config.soft_tokens as usize,
            rescale: 1.0 / 255.0,
        });
        Ok(Model {
            config: config.clone(),
            embedding: Embedding::load(&text.sub("embed_tokens"))?,
            per_layer: match config.per_layer_input {
                0 => None,
                _ => Some(PerLayerInputs {
                    projection: Linear::load(&text.sub("ple.per_layer_model_projection"))?,
                    norm: text.take("ple.per_layer_projection_norm.weight")?,
                }),
            },
            layers,
            norm,
            projection: Linear::load(&text.sub("embedding_projection"))?,
            rotaries,
            vision,
            image_options,
            dtype,
        })
    }

    /// The encoder of a checkpoint opened already, evaluated: with the vision tower if the
    /// configuration has one, images prepared as the checkpoint's `processor_config.json` says
    /// when there is one. The audio tower's weights are left in the files.
    pub fn from_checkpoint(checkpoint: Checkpoint) -> Result<Model> {
        let Checkpoint { path, config, params, .. } = checkpoint;
        let vision = VisionConfig::from_json(&config)?;
        let mut model = Model::new(&Config::from_json(&config)?, vision.as_ref(), &params)?;
        if let Ok(text) = std::fs::read_to_string(path.join("processor_config.json")) {
            if let Some(options) = model.image_options.take() {
                model.image_options = Some(options.with_processor_config(&text)?);
            }
        }
        params.ignore("audio_tower");
        params.ignore("embed_audio");
        params.finish()?;
        model.eval()?;
        Ok(model)
    }

    /// The encoder of a checkpoint directory (`config.json` and the `.safetensors` files), or of
    /// one `.safetensors` file with its configuration in its metadata ([`Checkpoint::open`]).
    /// Called on the thread that is to hold the model's arrays.
    pub fn open(path: impl AsRef<Path>) -> Result<Model> {
        Model::from_checkpoint(Checkpoint::open(path)?)
    }

    /// The vision tower, if the checkpoint has one.
    pub fn vision(&self) -> Option<&Vision> {
        self.vision.as_ref()
    }

    /// How to prepare an image of at most `soft_tokens` soft tokens for [`Model::embed_image`],
    /// with [`crate::gemma4::image::prepare`], on any thread. `soft_tokens` is one of
    /// [`IMAGE_BUDGETS`]; the checkpoint's own is 280.
    pub fn image_options(&self, soft_tokens: usize) -> Result<ImageOptions> {
        let options = self.image_options.as_ref().ok_or_else(|| Error::new("the checkpoint has no vision tower"))?;
        if !IMAGE_BUDGETS.contains(&soft_tokens) {
            return Err(Error::new(format!("an image of {soft_tokens} soft tokens; the sizes are {IMAGE_BUDGETS:?}")));
        }
        Ok(ImageOptions { soft_tokens, ..options.clone() })
    }

    /// The row that stands for an image of `soft_tokens` soft tokens alone: the first token, the
    /// begin of an image, the placeholders, the end of an image, the last token.
    pub fn image_row(&self, soft_tokens: usize) -> Result<Vec<u32>> {
        let vision = self.vision.as_ref().ok_or_else(|| Error::new("the checkpoint has no vision tower"))?;
        let tokens = &vision.config;
        let mut row = vec![self.config.bos_token, tokens.begin_image_token];
        row.resize(2 + soft_tokens, tokens.image_token);
        row.extend([tokens.end_image_token, self.config.eos_token]);
        Ok(row)
    }

    /// The vectors of rows of token ids, float32 `[rows, embedding_dim]`, each of length one.
    ///
    /// A row is a text as the checkpoint's tokenizer writes it, with its first and last tokens;
    /// a text cut short keeps both. Rows shorter than the longest are padded and their padding
    /// masked, so a row's vector does not depend on the rows beside it but for rounding; the
    /// time and the memory of a call go with `rows * longest^2` in the layers that see every
    /// position, so rows of like lengths belong in a call together.
    pub fn embed_tokens(&self, rows: &[&[u32]]) -> Result<Array> {
        let (embeddings, lengths) = self.token_embeddings(rows)?;
        self.pooled(&self.states(&embeddings, &lengths, None)?, &lengths)
    }

    /// The vector of one image, float32 `[embedding_dim]`, of length one: the image's row
    /// ([`Model::image_row`]) with the tower's embeddings in place of the placeholders. The image
    /// is prepared with [`Model::image_options`].
    pub fn embed_image(&self, image: &Prepared) -> Result<Array> {
        self.embed_with_images(&self.image_row(image.soft_tokens)?, &[image])
    }

    /// The vector of one row with images in it, float32 `[embedding_dim]`: `tokens` has, for each
    /// image in turn, as many image placeholders as the image has soft tokens (between the
    /// tokens that begin and end an image, as [`Model::image_row`] writes them).
    pub fn embed_with_images(&self, tokens: &[u32], images: &[&Prepared]) -> Result<Array> {
        let vision = self.vision.as_ref().ok_or_else(|| Error::new("the checkpoint has no vision tower"))?;
        let image_token = vision.config.image_token;
        let held: Vec<bool> = tokens.iter().map(|&token| token == image_token).collect();
        let wanted: usize = images.iter().map(|image| image.soft_tokens).sum();
        let places = held.iter().filter(|&&held| held).count();
        if places != wanted || images.is_empty() {
            return Err(Error::new(format!(
                "{places} image placeholders in the row for {} images of {wanted} soft tokens",
                images.len()
            )));
        }
        let mut features = Vec::with_capacity(images.len());
        for image in images {
            let pixels = Array::from_f32(&image.pixels, &[3, image.height as i32, image.width as i32])?;
            let encoded = vision.encode(&pixels)?;
            if encoded.shape()[0] as usize != image.soft_tokens {
                return Err(Error::new("an image whose soft tokens are not what its size gives"));
            }
            features.push(encoded);
        }
        let features = concatenate(&features.iter().collect::<Vec<_>>(), 0)?.astype(self.dtype)?;

        // as mlx-vlm: the padding token's embedding under each placeholder, then the image's
        // embeddings, unscaled, in their place
        let text: Vec<u32> =
            tokens.iter().zip(&held).map(|(&token, &held)| if held { self.config.pad_token } else { token }).collect();
        let (embeddings, lengths) = self.token_embeddings(&[&text])?;
        let mut seen = 0i32;
        let from: Vec<i32> = held
            .iter()
            .map(|&held| {
                seen += held as i32;
                (seen - 1).max(0)
            })
            .collect();
        let length = tokens.len() as i32;
        let aligned = features.take(&Array::from_i32(&from, &[length])?, 0)?.expand_dims(0)?;
        let held = Array::from_slice(&held, &[1, length, 1])?;
        let embeddings = where_(&held, &aligned, &embeddings)?;
        self.pooled(&self.states(&embeddings, &lengths, None)?, &lengths)?.reshape(&[self.config.embedding_dim])
    }

    /// What the layers make of one row of token ids, for checks against another implementation:
    /// the embeddings the first layer reads, then each layer's output, `[tokens, hidden]` each,
    /// in the element type of the weights.
    pub fn layer_outputs(&self, tokens: &[u32]) -> Result<Vec<Array>> {
        let (embeddings, lengths) = self.token_embeddings(&[tokens])?;
        let mut outputs = vec![embeddings.at(0, 0)?];
        self.states(&embeddings, &lengths, Some(&mut outputs))?;
        Ok(outputs)
    }

    /// The scaled embeddings of rows of token ids padded to the longest, `[rows, longest,
    /// hidden]`, and the rows' lengths.
    fn token_embeddings(&self, rows: &[&[u32]]) -> Result<(Array, Vec<usize>)> {
        let config = &self.config;
        let lengths: Vec<usize> = rows.iter().map(|row| row.len()).collect();
        let longest = lengths.iter().copied().max().ok_or_else(|| Error::new("no rows to embed"))?;
        if lengths.contains(&0) {
            return Err(Error::new("a row without tokens"));
        }
        let mut ids = vec![config.pad_token as i32; rows.len() * longest];
        for (row, tokens) in rows.iter().enumerate() {
            for (place, &token) in tokens.iter().enumerate() {
                if token >= config.vocab_size as u32 {
                    return Err(Error::new(format!("token {token} of a vocabulary of {}", config.vocab_size)));
                }
                if config.image_token == Some(token) {
                    return Err(Error::new("an image placeholder in a row of text: embed_with_images takes the image"));
                }
                if config.other_media_tokens.contains(&token) {
                    return Err(Error::new(
                        "a video or audio placeholder in a row: only text and images are written here",
                    ));
                }
                ids[row * longest + place] = token as i32;
            }
        }
        let ids = Array::from_i32(&ids, &[rows.len() as i32, longest as i32])?;
        let embeddings = self.embedding.rows(&ids)?.mul_scalar((config.hidden_size as f64).sqrt() as f32)?;
        Ok((embeddings, lengths))
    }

    /// What the positions of rows of these lengths, padded to the longest, may look at.
    fn sight(&self, lengths: &[usize]) -> Result<Sight> {
        let (rows, longest) = (lengths.len() as i32, lengths.iter().copied().max().unwrap_or(0) as i32);
        let padded = lengths.iter().any(|&length| (length as i32) < longest);
        let present = match padded {
            true => {
                let mut present = vec![false; (rows * longest) as usize];
                for (row, &length) in lengths.iter().enumerate() {
                    present[row * longest as usize..row * longest as usize + length].fill(true);
                }
                Some(Array::from_slice(&present, &[rows, longest])?)
            }
            false => None,
        };
        let full = present.as_ref().map(|present| present.reshape(&[rows, 1, 1, longest])).transpose()?;
        // the positions at the window's distance are seen, as in mlx-vlm
        if longest - 1 <= self.config.window {
            return Ok(Sight { sliding: full.clone(), full });
        }
        let positions = Array::arange(0.0, longest as f64, 1.0, Dtype::Int32)?;
        let apart = positions.expand_dims(1)?.sub(&positions.expand_dims(0)?)?.abs()?;
        let near = apart.le(&Array::scalar(self.config.window)?)?.reshape(&[1, 1, longest, longest])?;
        let sliding = match (&full, &present) {
            // A position of padding looks at every token of its row, not only at those near it:
            // far past the end of a short row it would otherwise look at nothing. No token looks
            // at it, and it is not in the mean, so the vectors are the same.
            (Some(full), Some(present)) => {
                let padding = present.logical_not()?.reshape(&[rows, 1, longest, 1])?;
                full.logical_and(&near.logical_or(&padding)?)?
            }
            _ => near,
        };
        Ok(Sight { full, sliding: Some(sliding) })
    }

    /// The projected states of the last layer, `[rows, longest, embedding_dim]`, from the
    /// embeddings the first layer reads. Each layer's output of the first row goes to `outputs`.
    fn states(&self, embeddings: &Array, lengths: &[usize], mut outputs: Option<&mut Vec<Array>>) -> Result<Array> {
        let config = &self.config;
        let shape = embeddings.shape();
        let (rows, longest) = (shape[0], shape[1]);
        let sight = self.sight(lengths)?;
        let turns: Vec<(Array, Array)> =
            self.rotaries.iter().map(|rotary| rotary.turns(longest, self.dtype)).collect::<Result<_>>()?;
        let inputs = match &self.per_layer {
            Some(per_layer) => {
                let projected = per_layer
                    .projection
                    .forward(embeddings)?
                    .mul_scalar((config.hidden_size as f64).powf(-0.5) as f32)?;
                let cut = projected.reshape(&[rows, longest, config.layers.len() as i32, config.per_layer_input])?;
                Some(rms_norm(&cut, Some(&per_layer.norm), config.norm_eps)?)
            }
            None => None,
        };
        let mut h = embeddings.clone();
        for (index, layer) in self.layers.iter().enumerate() {
            let input = inputs.as_ref().map(|inputs| inputs.at(2, index as i32)).transpose()?;
            h = layer.forward(&h, &sight, &turns, input.as_ref())?;
            if let Some(outputs) = outputs.as_deref_mut() {
                outputs.push(h.at(0, 0)?);
            }
        }
        self.projection.forward(&rms_norm(&h, Some(&self.norm), config.norm_eps)?)
    }

    /// The mean of each row's states over its tokens, divided by its length, in float32.
    fn pooled(&self, states: &Array, lengths: &[usize]) -> Result<Array> {
        let shape = states.shape();
        let (rows, longest) = (shape[0] as usize, shape[1] as usize);
        let mut present = vec![0f32; rows * longest];
        for (row, &length) in lengths.iter().enumerate() {
            present[row * longest..row * longest + length].fill(1.0);
        }
        let present = Array::from_f32(&present, &[rows as i32, longest as i32, 1])?;
        let floor = Array::scalar(1e-9f32)?;
        let summed = states.mul(&present)?.sum(Some(1), false)?;
        let mean = summed.div(&present.sum(Some(1), false)?.maximum(&floor)?)?;
        mean.div(&mean.norm(2.0, Some(&[-1]), true)?.maximum(&floor)?)
    }
}
