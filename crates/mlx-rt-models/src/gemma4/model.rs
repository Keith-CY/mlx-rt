//! The Gemma 4 text model, read by the library's batcher: token ids (and the embeddings of images)
//! in, logits out, with the keys and values in the batcher's paged cache.
//!
//! Written from the public Python implementation in mlx-lm (MIT license, Copyright Apple Inc.,
//! <https://github.com/ml-explore/mlx-lm>): `mlx_lm/models/gemma4_text.py`, `gemma4.py`,
//! `switch_layers.py` and `rope_utils.py`, version 0.32.2; and from mlx-vlm 0.8.3 (MIT license,
//! <https://github.com/Blaizzy/mlx-vlm>), `mlx_vlm/models/gemma4/language.py`, for what the image
//! tokens see. The checkpoints this is run with, `mlx-community/gemma-4-26b-a4b-it-4bit` and its
//! siblings, were converted by mlx-vlm, whose weight names are the ones read here.
//!
//! The model is a stack of layers on a residual stream. Most layers attend to a sliding window of
//! the last positions; every few layers one attends to all of them, with wider heads, fewer key
//! heads and, in the larger checkpoints, the keys used as values too. Each layer then has a gated
//! MLP and, in the mixture-of-experts checkpoints, beside it a layer of experts of which a router
//! picks a few per token. Logits are capped with `tanh`.
//!
//! Left out, with an error at load: the smaller checkpoints' inputs per layer
//! (`hidden_size_per_layer_input`) and layers that share another layer's keys and values
//! (`num_kv_shared_layers`).
use std::path::Path;

use mlx_rt::fast::{rms_norm, rope_dynamic, Frequencies};
use mlx_rt::moe::{sort_by_expert, SwitchLinear};
use mlx_rt::serve::{Attend, Batch, CacheView, LayerCache};
use mlx_rt::{concatenate, nn, Array, Compiled, Cx, Dtype, Embedding, Error, Linear, Parameters, Params, Result};
use serde_json::Value;

/// How an attention layer turns its queries and keys.
#[derive(Debug, Clone, PartialEq)]
pub enum Rotary {
    /// Every pair of the head's features at `base^(-2i / head_dim)` radians per position
    Default { base: f32 },
    /// Only the first `rotated` features of a head turn, at the frequencies a head of `head_dim`
    /// would give them (`base^(-2i / head_dim)`, times `factor`); the rest stay as they are.
    /// mlx-lm's `ProportionalRoPE`.
    Proportional { base: f32, rotated: i32, factor: f32 },
}

/// The numbers of `config.json` the text model depends on.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub hidden_size: i32,
    pub layers: i32,
    pub vocab_size: i32,
    pub norm_eps: f32,
    pub heads: i32,
    /// Of the sliding-window layers
    pub head_dim: i32,
    pub kv_heads: i32,
    /// Of the layers that attend to every position
    pub global_head_dim: i32,
    pub global_kv_heads: i32,
    /// Whether the layers that attend to every position take their values from the key
    /// projection (before the keys' norm and rotation) and have no value projection
    pub keys_are_values: bool,
    /// Per layer: true for a sliding-window layer, false for one that sees every position
    pub sliding: Vec<bool>,
    pub window: i32,
    pub sliding_rotary: Rotary,
    pub global_rotary: Rotary,
    pub intermediate_size: i32,
    /// `Some` for the mixture-of-experts checkpoints
    pub experts: Option<Experts>,
    pub final_soft_cap: Option<f32>,
    pub tied_embeddings: bool,
    /// Whether the tokens of one image see each other in both directions
    pub bidirectional_images: bool,
}

/// The experts of the mixture-of-experts checkpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct Experts {
    pub count: i32,
    pub per_token: i32,
    pub intermediate_size: i32,
}

fn rotary(value: &Value) -> Result<Rotary> {
    let base = value["rope_theta"].as_f64().unwrap_or(10000.0) as f32;
    match value["rope_type"].as_str().or(value["type"].as_str()).unwrap_or("default") {
        "default" => match value["partial_rotary_factor"].as_f64().unwrap_or(1.0) == 1.0 {
            true => Ok(Rotary::Default { base }),
            false => Err(Error::new("config.json: a partial rotation of the default type")),
        },
        "proportional" => Ok(Rotary::Proportional {
            base,
            // filled in with the head's width by the caller
            rotated: 0,
            factor: value["factor"].as_f64().unwrap_or(1.0) as f32,
        }),
        other => Err(Error::new(format!("config.json: rotary encoding of type {other}"))),
    }
}

impl Config {
    /// Reads the text of a `config.json`: the text model's numbers are under `text_config`, or at
    /// the top level for a text-only checkpoint.
    pub fn from_json(text: &str) -> Result<Config> {
        let root: Value = serde_json::from_str(text).map_err(|e| Error::new(format!("config.json: {e}")))?;
        let model = root.get("text_config").unwrap_or(&root);
        let int = |key: &str| -> Result<i32> {
            model[key].as_i64().map(|v| v as i32).ok_or_else(|| Error::new(format!("config.json: no integer {key}")))
        };
        let opt = |key: &str| model[key].as_i64().map(|v| v as i32);
        if opt("hidden_size_per_layer_input").unwrap_or(0) != 0 {
            return Err(Error::new(
                "config.json: inputs per layer (the smaller Gemma 4 checkpoints) are not written here",
            ));
        }
        if opt("num_kv_shared_layers").unwrap_or(0) != 0 {
            return Err(Error::new("config.json: layers sharing keys and values are not written here"));
        }
        let layers = int("num_hidden_layers")?;
        let sliding: Vec<bool> = match model["layer_types"].as_array() {
            Some(types) => types
                .iter()
                .map(|t| match t.as_str() {
                    Some("sliding_attention") => Ok(true),
                    Some("full_attention") => Ok(false),
                    other => Err(Error::new(format!("config.json: a layer of type {other:?}"))),
                })
                .collect::<Result<_>>()?,
            None => {
                let pattern = opt("sliding_window_pattern").unwrap_or(5).max(1);
                (0..layers).map(|i| (i + 1) % pattern != 0).collect()
            }
        };
        if sliding.len() != layers as usize {
            return Err(Error::new("config.json: layer_types is not one per layer"));
        }
        let head_dim = int("head_dim")?;
        let global_head_dim = opt("global_head_dim").filter(|&d| d > 0).unwrap_or(head_dim);
        let kv_heads = int("num_key_value_heads")?;
        let keys_are_values = model["attention_k_eq_v"].as_bool().unwrap_or(false);
        let global_kv_heads = match (keys_are_values, opt("num_global_key_value_heads")) {
            (true, Some(heads)) => heads,
            _ => kv_heads,
        };
        let rope = &model["rope_parameters"];
        let sliding_rotary = rotary(&rope["sliding_attention"])?;
        let mut global_rotary = rotary(&rope["full_attention"])?;
        if let Rotary::Proportional { rotated, .. } = &mut global_rotary {
            let factor = rope["full_attention"]["partial_rotary_factor"].as_f64().unwrap_or(1.0);
            *rotated = (global_head_dim as f64 * factor) as i32;
        }
        let experts = match model["enable_moe_block"].as_bool().unwrap_or(false) {
            true => Some(Experts {
                count: int("num_experts")?,
                per_token: int("top_k_experts")?,
                intermediate_size: int("moe_intermediate_size")?,
            }),
            false => None,
        };
        Ok(Config {
            hidden_size: int("hidden_size")?,
            layers,
            vocab_size: int("vocab_size")?,
            norm_eps: model["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            heads: int("num_attention_heads")?,
            head_dim,
            kv_heads,
            global_head_dim,
            global_kv_heads,
            keys_are_values,
            sliding,
            window: opt("sliding_window").unwrap_or(512),
            sliding_rotary,
            global_rotary,
            intermediate_size: int("intermediate_size")?,
            experts,
            final_soft_cap: model["final_logit_softcapping"].as_f64().map(|v| v as f32),
            tied_embeddings: model["tie_word_embeddings"].as_bool().unwrap_or(true),
            bidirectional_images: model["use_bidirectional_attention"].as_str() == Some("vision"),
        })
    }
}

/// The element-wise chains mlx-lm compiles (`geglu` and `logit_softcap` in `gemma4_text.py`),
/// compiled here too without a fixed shape. One set per model, on the thread that made it.
#[derive(Clone)]
struct Fused {
    /// `gelu_approx(gate) * x`
    geglu: Compiled,
    /// `tanh(x / cap) * cap` for the inputs `x, cap`
    soft_cap: Compiled,
}

impl Fused {
    fn new() -> Result<Fused> {
        Ok(Fused {
            geglu: Compiled::shapeless(|inputs| Ok(vec![nn::gelu_approx(&inputs[0])?.mul(&inputs[1])?]))?,
            soft_cap: Compiled::shapeless(|inputs| {
                let (x, cap) = (&inputs[0], &inputs[1]);
                Ok(vec![x.div(cap)?.tanh()?.mul(cap)?])
            })?,
        })
    }
}

fn fused(function: &Compiled, inputs: &[&Array]) -> Result<Array> {
    function.call(inputs)?.pop().ok_or_else(|| Error::new("a compiled function returned nothing"))
}

/// The rotary encoding of one kind of layer, ready for [`rope_dynamic`].
struct Rope {
    dims: i32,
    base: f32,
    /// For the proportional kind: the period of every pair, infinite for the pairs that stay
    periods: Option<Array>,
}

impl Rope {
    /// As mlx-lm's `initialize_rope` makes it for a head of `head_dim` features. The periods are
    /// computed on the GPU as Python computes them, so they are the same numbers.
    fn new(rotary: &Rotary, head_dim: i32) -> Result<Rope> {
        match *rotary {
            Rotary::Default { base } => Ok(Rope { dims: head_dim, base, periods: None }),
            Rotary::Proportional { base, rotated, factor } => {
                if rotated > head_dim || rotated % 2 != 0 {
                    return Err(Error::new(format!("{rotated} rotated features of a head of {head_dim}")));
                }
                let exponents =
                    Array::arange(0.0, rotated as f64, 2.0, Dtype::Float32)?.div(&Array::scalar(head_dim as f32)?)?;
                let turning = Array::scalar(base)?.power(&exponents)?.mul(&Array::scalar(factor)?)?;
                let still = Array::full(&[(head_dim - rotated) / 2], f32::INFINITY)?;
                let periods = concatenate(&[&turning, &still], 0)?;
                periods.eval()?;
                Ok(Rope { dims: head_dim, base, periods: Some(periods) })
            }
        }
    }

    /// `x` is `[tokens, heads, head_dim]`, each token at its own position of `positions`.
    fn apply(&self, x: &Array, positions: &Array) -> Result<Array> {
        let shape = x.shape();
        let frequencies = match &self.periods {
            Some(periods) => Frequencies::Periods(periods),
            None => Frequencies::Base(self.base),
        };
        // every token a sequence of length one at its own offset
        let turned = rope_dynamic(
            &x.reshape(&[shape[0], shape[1], 1, shape[2]])?,
            self.dims,
            false,
            frequencies,
            1.0,
            positions,
        )?;
        turned.reshape(&shape)
    }
}

/// Attention over a sliding window, or over every position.
pub struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    /// `None` where the keys are the values
    v_proj: Option<Linear>,
    o_proj: Linear,
    q_norm: Array,
    k_norm: Array,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    rope: Rope,
    eps: f32,
    bidirectional_images: bool,
}

impl Attention {
    fn load(params: &Params, config: &Config, sliding: bool) -> Result<Attention> {
        let (head_dim, kv_heads, rotary) = match sliding {
            true => (config.head_dim, config.kv_heads, &config.sliding_rotary),
            false => (config.global_head_dim, config.global_kv_heads, &config.global_rotary),
        };
        let keys_are_values = config.keys_are_values && !sliding;
        Ok(Attention {
            q_proj: Linear::load(&params.sub("q_proj"))?,
            k_proj: Linear::load(&params.sub("k_proj"))?,
            v_proj: match keys_are_values {
                true => None,
                false => Some(Linear::load(&params.sub("v_proj"))?),
            },
            o_proj: Linear::load(&params.sub("o_proj"))?,
            q_norm: params.take("q_norm.weight")?,
            k_norm: params.take("k_norm.weight")?,
            heads: config.heads,
            kv_heads,
            head_dim,
            rope: Rope::new(rotary, head_dim)?,
            eps: config.norm_eps,
            bidirectional_images: config.bidirectional_images,
        })
    }

    /// `x` is `[tokens, hidden]` of the flat tokens of a batch, `positions` `[tokens]`; the keys
    /// and values go to layer `layer` of the batch's paged cache.
    fn forward(&self, x: &Array, positions: &Array, cache: &mut CacheView<'_>, layer: usize) -> Result<Array> {
        let tokens = x.shape()[0];
        let queries = self.q_proj.forward(x)?.reshape(&[tokens, self.heads, self.head_dim])?;
        let queries = rms_norm(&queries, Some(&self.q_norm), self.eps)?;
        let raw = self.k_proj.forward(x)?.reshape(&[tokens, self.kv_heads, self.head_dim])?;
        let values = match &self.v_proj {
            Some(v_proj) => v_proj.forward(x)?.reshape(&[tokens, self.kv_heads, self.head_dim])?,
            None => raw.clone(),
        };
        let keys = self.rope.apply(&rms_norm(&raw, Some(&self.k_norm), self.eps)?, positions)?;
        let values = rms_norm(&values, None, self.eps)?;
        let queries = self.rope.apply(&queries, positions)?;
        let options = Attend { bidirectional: self.bidirectional_images, ..Attend::new(1.0) };
        let mixed = cache.attend(layer, &queries, &keys, &values, &options)?;
        self.o_proj.forward(&mixed.reshape(&[tokens, -1])?)
    }
}

impl Parameters for Attention {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.q_proj.parameters_under("q_proj", visit);
        self.k_proj.parameters_under("k_proj", visit);
        if let Some(v_proj) = &self.v_proj {
            v_proj.parameters_under("v_proj", visit);
        }
        self.o_proj.parameters_under("o_proj", visit);
        self.q_norm.parameters_under("q_norm.weight", visit);
        self.k_norm.parameters_under("k_norm.weight", visit);
    }
}

/// The gated MLP: `down(gelu_approx(gate(x)) * up(x))`.
struct Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Mlp {
    fn load(params: &Params) -> Result<Mlp> {
        Ok(Mlp {
            gate_proj: Linear::load(&params.sub("gate_proj"))?,
            up_proj: Linear::load(&params.sub("up_proj"))?,
            down_proj: Linear::load(&params.sub("down_proj"))?,
        })
    }

    fn forward(&self, x: &Array, fused_: &Fused) -> Result<Array> {
        let gated = fused(&fused_.geglu, &[&self.gate_proj.forward(x)?, &self.up_proj.forward(x)?])?;
        self.down_proj.forward(&gated)
    }
}

impl Parameters for Mlp {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.gate_proj.parameters_under("gate_proj", visit);
        self.up_proj.parameters_under("up_proj", visit);
        self.down_proj.parameters_under("down_proj", visit);
    }
}

/// The router and the experts of one layer.
struct MoE {
    /// The router's norm weight, `scale * hidden^-0.5`, made once
    router_norm: Array,
    router_scale: Array,
    router: Linear,
    per_expert_scale: Array,
    gate_proj: SwitchLinear,
    up_proj: SwitchLinear,
    down_proj: SwitchLinear,
    per_token: i32,
    pre_norm: Array,
    post_norm: Array,
}

impl MoE {
    fn load(params: &Params, config: &Config, experts: &Experts) -> Result<MoE> {
        let router = params.sub("router");
        let scale = router.take("scale")?;
        let glu = params.sub("experts.switch_glu");
        Ok(MoE {
            router_norm: scale.mul_scalar((config.hidden_size as f64).powf(-0.5) as f32)?,
            router_scale: scale,
            router: Linear::load(&router.sub("proj"))?,
            per_expert_scale: router.take("per_expert_scale")?,
            gate_proj: SwitchLinear::load(&glu.sub("gate_proj"))?,
            up_proj: SwitchLinear::load(&glu.sub("up_proj"))?,
            down_proj: SwitchLinear::load(&glu.sub("down_proj"))?,
            per_token: experts.per_token,
            pre_norm: params.take("pre_feedforward_layernorm_2.weight")?,
            post_norm: params.take("post_feedforward_layernorm_2.weight")?,
        })
    }

    /// The experts' part of a layer for the stream `h`, `[tokens, hidden]`, normalized after.
    fn forward(&self, h: &Array, eps: f32, fused_: &Fused) -> Result<Array> {
        // the router: norm, scores, the k best, a softmax over them, a scale per expert
        let scores = self.router.forward(&rms_norm(h, Some(&self.router_norm), eps)?)?;
        let count = *scores.shape().last().ok_or_else(|| Error::new("router scores without an axis"))?;
        let k = self.per_token;
        let experts = scores.argpartition(-k, -1)?.slice_axis(-1, count - k, count, 1)?;
        let weights = scores.take_along_axis(&experts, -1)?.softmax(-1)?;
        let weights = weights.mul(&self.per_expert_scale.take(&experts, 0)?)?;

        // the experts, as mlx-lm's SwitchGLU: tokens sorted by expert when there are many
        let x = rms_norm(h, Some(&self.pre_norm), eps)?.expand_dims(-2)?.expand_dims(-3)?;
        let y = if experts.shape().iter().product::<i32>() >= 64 {
            let sorted = sort_by_expert(&experts)?;
            let rows = sorted.rows(&x)?;
            let up = self.up_proj.forward(&rows, &sorted.experts, true)?;
            let gate = self.gate_proj.forward(&rows, &sorted.experts, true)?;
            let gated = fused(&fused_.geglu, &[&gate, &up])?;
            sorted.unsort(&self.down_proj.forward(&gated, &sorted.experts, true)?)?
        } else {
            let up = self.up_proj.forward(&x, &experts, false)?;
            let gate = self.gate_proj.forward(&x, &experts, false)?;
            let gated = fused(&fused_.geglu, &[&gate, &up])?;
            self.down_proj.forward(&gated, &experts, false)?
        };
        let y = y.squeeze_axes(&[-2])?;
        let mixed = weights.expand_dims(-1)?.mul(&y)?.sum(Some(-2), false)?;
        rms_norm(&mixed, Some(&self.post_norm), eps)
    }
}

impl Parameters for MoE {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.router_scale.parameters_under("router.scale", visit);
        self.router.parameters_under("router.proj", visit);
        self.per_expert_scale.parameters_under("router.per_expert_scale", visit);
        self.gate_proj.parameters_under("experts.switch_glu.gate_proj", visit);
        self.up_proj.parameters_under("experts.switch_glu.up_proj", visit);
        self.down_proj.parameters_under("experts.switch_glu.down_proj", visit);
        self.pre_norm.parameters_under("pre_feedforward_layernorm_2.weight", visit);
        self.post_norm.parameters_under("post_feedforward_layernorm_2.weight", visit);
    }
}

/// One layer: attention, then the MLP (with the experts beside it), each between norms and added
/// to the stream, the whole scaled by the layer's scalar.
pub struct Layer {
    pub sliding: bool,
    attention: Attention,
    mlp: Mlp,
    moe: Option<MoE>,
    input_norm: Array,
    post_attention_norm: Array,
    pre_feedforward_norm: Array,
    post_feedforward_norm: Array,
    /// After the MLP when there are experts beside it
    post_mlp_norm: Option<Array>,
    scalar: Array,
    eps: f32,
}

impl Layer {
    fn load(params: &Params, index: usize, config: &Config) -> Result<Layer> {
        let sliding = config.sliding[index];
        let moe = match &config.experts {
            Some(experts) => Some(MoE::load(params, config, experts)?),
            None => None,
        };
        Ok(Layer {
            sliding,
            attention: Attention::load(&params.sub("self_attn"), config, sliding)?,
            mlp: Mlp::load(&params.sub("mlp"))?,
            post_mlp_norm: match moe.is_some() {
                true => Some(params.take("post_feedforward_layernorm_1.weight")?),
                false => None,
            },
            moe,
            input_norm: params.take("input_layernorm.weight")?,
            post_attention_norm: params.take("post_attention_layernorm.weight")?,
            pre_feedforward_norm: params.take("pre_feedforward_layernorm.weight")?,
            post_feedforward_norm: params.take("post_feedforward_layernorm.weight")?,
            scalar: params.take("layer_scalar")?,
            eps: config.norm_eps,
        })
    }

    fn forward(
        &self,
        h: &Array,
        positions: &Array,
        cache: &mut CacheView<'_>,
        index: usize,
        fused_: &Fused,
    ) -> Result<Array> {
        let eps = self.eps;
        let mixed = self.attention.forward(&rms_norm(h, Some(&self.input_norm), eps)?, positions, cache, index)?;
        let h = h.add(&rms_norm(&mixed, Some(&self.post_attention_norm), eps)?)?;
        let dense = self.mlp.forward(&rms_norm(&h, Some(&self.pre_feedforward_norm), eps)?, fused_)?;
        let out = match (&self.moe, &self.post_mlp_norm) {
            (Some(moe), Some(post)) => rms_norm(&dense, Some(post), eps)?.add(&moe.forward(&h, eps, fused_)?)?,
            _ => dense,
        };
        let h = h.add(&rms_norm(&out, Some(&self.post_feedforward_norm), eps)?)?;
        h.mul(&self.scalar)
    }
}

impl Parameters for Layer {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.attention.parameters_under("self_attn", visit);
        self.mlp.parameters_under("mlp", visit);
        if let Some(moe) = &self.moe {
            moe.parameters(visit);
        }
        if let Some(post) = &self.post_mlp_norm {
            post.parameters_under("post_feedforward_layernorm_1.weight", visit);
        }
        self.input_norm.parameters_under("input_layernorm.weight", visit);
        self.post_attention_norm.parameters_under("post_attention_layernorm.weight", visit);
        self.pre_feedforward_norm.parameters_under("pre_feedforward_layernorm.weight", visit);
        self.post_feedforward_norm.parameters_under("post_feedforward_layernorm.weight", visit);
        self.scalar.parameters_under("layer_scalar", visit);
    }
}

pub struct Model {
    pub config: Config,
    embedding: Embedding,
    pub layers: Vec<Layer>,
    norm: Array,
    /// `None` when the head is the embedding table
    head: Option<Linear>,
    fused: Fused,
    soft_cap: Option<Array>,
}

impl Parameters for Model {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.embedding.parameters_under("language_model.model.embed_tokens", visit);
        self.layers.parameters_under("language_model.model.layers", visit);
        self.norm.parameters_under("language_model.model.norm.weight", visit);
        if let Some(head) = &self.head {
            head.parameters_under("language_model.lm_head", visit);
        }
    }
}

impl Model {
    /// Builds the model from a checkpoint, taking the text model's arrays out of `params`.
    pub fn new(config: &Config, params: &Params) -> Result<Model> {
        let text = params.sub("language_model");
        let body = text.sub("model");
        let layers = body.sub("layers");
        let embedding = Embedding::load(&body.sub("embed_tokens"))?;
        let norm = body.take("norm.weight")?;
        let soft_cap = match config.final_soft_cap {
            Some(cap) => Some(
                Array::scalar(cap)?
                    .astype(norm.dtype().ok_or_else(|| Error::new("the final norm has no element type"))?)?,
            ),
            None => None,
        };
        Ok(Model {
            config: config.clone(),
            embedding,
            layers: (0..config.layers as usize)
                .map(|index| Layer::load(&layers.sub(index), index, config))
                .collect::<Result<_>>()?,
            norm,
            head: match config.tied_embeddings {
                true => None,
                false => Some(Linear::load(&text.sub("lm_head"))?),
            },
            fused: Fused::new()?,
            soft_cap,
        })
    }

    /// The text model of a directory with `config.json` and the `.safetensors` files, the vision
    /// tower left unread, its weights read into memory.
    pub fn from_dir(dir: &Path) -> Result<Model> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let params = Params::from_dir(dir)?;
        params.ignore("vision_tower");
        params.ignore("embed_vision");
        let model = Model::new(&Config::from_json(&text)?, &params)?;
        params.finish()?;
        model.eval()?;
        Ok(model)
    }

    /// The scaled embeddings of `ids`, `[..., hidden]`: what the first layer reads, and what
    /// image embeddings take the place of.
    pub fn embed(&self, ids: &Array) -> Result<Array> {
        self.embedding.rows(ids)?.mul_scalar((self.config.hidden_size as f64).sqrt() as f32)
    }

    /// What each layer keeps, for a paged cache: keys and values in `dtype`, of a window of
    /// positions in the sliding-window layers.
    pub fn served_layers(&self, dtype: Dtype) -> Vec<LayerCache> {
        let config = &self.config;
        self.layers
            .iter()
            .map(|layer| match layer.sliding {
                true => LayerCache::Attention {
                    kv_heads: config.kv_heads,
                    head_dim: config.head_dim,
                    dtype,
                    window: Some(config.window),
                },
                false => LayerCache::Attention {
                    kv_heads: config.global_kv_heads,
                    head_dim: config.global_head_dim,
                    dtype,
                    window: None,
                },
            })
            .collect()
    }

    /// The logits of the sampling rows of a batch, read with a paged cache: what
    /// [`mlx_rt::serve::BatchModel::forward`] asks for. A batch with a prompt in it lets more
    /// urgent tasks in between the layers.
    pub fn forward_batch(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let positions = batch.positions()?;
        let mut h = batch.with_embeddings(&self.embed(batch.tokens()?)?)?;
        let yields = batch.has_prompt();
        let last = self.layers.len().saturating_sub(1);
        for (index, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, positions, cache, index, &self.fused)?;
            if yields && index < last {
                let mut built = cache.layer_arrays(index);
                built.push(&h);
                cx.yield_point(&built)?;
            }
        }
        let rows = h.take(batch.sample_rows()?, 0)?;
        self.logits(&rms_norm(&rows, Some(&self.norm), self.config.norm_eps)?)
    }

    /// The capped scores of the vocabulary for hidden states `[..., hidden]`, normalized.
    pub fn logits(&self, hidden: &Array) -> Result<Array> {
        let logits = match &self.head {
            Some(head) => head.forward(hidden)?,
            None => self.embedding.as_linear(hidden)?,
        };
        match &self.soft_cap {
            Some(cap) => fused(&self.fused.soft_cap, &[&logits, cap]),
            None => Ok(logits),
        }
    }
}
