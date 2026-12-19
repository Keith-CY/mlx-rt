//! The text decoder, read by the library's batcher: token ids, and the audio tower's rows in
//! place of the audio placeholders, in; logits out, with the keys and values in the batcher's
//! paged cache.
//!
//! Written from mlx-audio 0.6.12 (MIT license, <https://github.com/Blaizzy/mlx-audio>),
//! `mlx_audio/stt/models/qwen3_asr/qwen3_asr.py`: `TextModel` and its layers, which are Qwen3's.
//! A layer is attention then a gated MLP, each after an RMS norm and added to the stream. The
//! attention normalizes its queries and keys per head, turns them by their position, and has
//! fewer key heads than query heads. The scores of the vocabulary come from the embedding table.
use mlx_rt::fast::{rms_norm, rope_dynamic, Frequencies};
use mlx_rt::serve::{Attend, Batch, CacheView, LayerCache};
use mlx_rt::{nn, Array, Cx, Dtype, Embedding, Error, Linear, Parameters, Params, Result};
use serde_json::Value;

/// The numbers of `config.json` the decoder depends on (`thinker_config.text_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// The width of the layers, and of a row of the audio tower
    pub hidden_size: i32,
    /// The layers
    pub layers: i32,
    /// The rows of the embedding table
    pub vocab_size: i32,
    /// What the RMS norms add under the root
    pub norm_eps: f32,
    /// The heads of a layer's queries
    pub heads: i32,
    /// The heads of its keys and values
    pub kv_heads: i32,
    /// The width of a head
    pub head_dim: i32,
    /// The width inside a layer's MLP
    pub intermediate_size: i32,
    /// The base of the rotary encoding
    pub rope_theta: f32,
    /// Whether the scores come from the embedding table. The reference's conversions keep no
    /// other head
    pub tied_embeddings: bool,
    /// The placeholder token an audio row takes the place of
    pub audio_token: u32,
    /// The token before a sound's placeholders
    pub audio_start_token: u32,
    /// And the one after them
    pub audio_end_token: u32,
    /// The languages the checkpoint names (`support_languages`), as it writes them
    pub languages: Vec<String>,
}

impl Config {
    /// Reads the text of a `config.json`: the decoder's numbers are under
    /// `thinker_config.text_config`, or under `text_config`; the audio tokens beside it.
    pub fn from_json(text: &str) -> Result<Config> {
        let root: Value = serde_json::from_str(text).map_err(|e| Error::new(format!("config.json: {e}")))?;
        let thinker = root.get("thinker_config").unwrap_or(&root);
        let model = thinker.get("text_config").ok_or_else(|| Error::new("config.json: no text_config"))?;
        let int = |key: &str| -> Result<i32> {
            model[key].as_i64().map(|v| v as i32).ok_or_else(|| Error::new(format!("config.json: no integer {key}")))
        };
        let token = |key: &str, otherwise: u32| thinker[key].as_u64().map_or(otherwise, |v| v as u32);
        let (hidden_size, heads) = (int("hidden_size")?, int("num_attention_heads")?);
        let config = Config {
            hidden_size,
            layers: int("num_hidden_layers")?,
            vocab_size: int("vocab_size")?,
            norm_eps: model["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            heads,
            kv_heads: int("num_key_value_heads")?,
            head_dim: model["head_dim"].as_i64().map_or(hidden_size / heads.max(1), |v| v as i32),
            intermediate_size: int("intermediate_size")?,
            rope_theta: model["rope_theta"].as_f64().unwrap_or(1_000_000.0) as f32,
            tied_embeddings: model["tie_word_embeddings"].as_bool().unwrap_or(true),
            audio_token: token("audio_token_id", 151676),
            audio_start_token: token("audio_start_token_id", 151669),
            audio_end_token: token("audio_end_token_id", 151670),
            languages: root["support_languages"]
                .as_array()
                .map(|names| names.iter().filter_map(Value::as_str).map(str::to_string).collect())
                .unwrap_or_default(),
        };
        if config.heads <= 0 || config.kv_heads <= 0 || config.heads % config.kv_heads != 0 || config.head_dim <= 0 {
            return Err(Error::new(format!(
                "config.json: {} heads of {} over {} key heads",
                config.heads, config.head_dim, config.kv_heads
            )));
        }
        if !matches!(model["hidden_act"].as_str(), None | Some("silu")) {
            return Err(Error::new(format!(
                "config.json: the decoder's activation {} is not written here",
                model["hidden_act"]
            )));
        }
        Ok(config)
    }
}

/// Attention over every earlier position, with fewer key heads than query heads.
struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: Array,
    k_norm: Array,
}

impl Attention {
    fn load(params: &Params) -> Result<Attention> {
        Ok(Attention {
            q_proj: Linear::load(&params.sub("q_proj"))?,
            k_proj: Linear::load(&params.sub("k_proj"))?,
            v_proj: Linear::load(&params.sub("v_proj"))?,
            o_proj: Linear::load(&params.sub("o_proj"))?,
            q_norm: params.take("q_norm.weight")?,
            k_norm: params.take("k_norm.weight")?,
        })
    }

    /// `x` is `[tokens, hidden]` of the flat tokens of a batch, `positions` `[tokens]`; the keys
    /// and values go to layer `layer` of the batch's paged cache.
    fn forward(
        &self,
        x: &Array,
        positions: &Array,
        cache: &mut CacheView<'_>,
        layer: usize,
        config: &Config,
    ) -> Result<Array> {
        let tokens = x.shape()[0];
        let (head_dim, eps) = (config.head_dim, config.norm_eps);
        // every token a sequence of length one at its own position
        let turn = |x: &Array, heads: i32| -> Result<Array> {
            let turned = rope_dynamic(
                &x.reshape(&[tokens, heads, 1, head_dim])?,
                head_dim,
                false,
                Frequencies::Base(config.rope_theta),
                1.0,
                positions,
            )?;
            turned.reshape(&[tokens, heads, head_dim])
        };
        let queries = self.q_proj.forward(x)?.reshape(&[tokens, config.heads, head_dim])?;
        let queries = turn(&rms_norm(&queries, Some(&self.q_norm), eps)?, config.heads)?;
        let keys = self.k_proj.forward(x)?.reshape(&[tokens, config.kv_heads, head_dim])?;
        let keys = turn(&rms_norm(&keys, Some(&self.k_norm), eps)?, config.kv_heads)?;
        let values = self.v_proj.forward(x)?.reshape(&[tokens, config.kv_heads, head_dim])?;
        let options = Attend::new((head_dim as f64).powf(-0.5) as f32);
        let mixed = cache.attend(layer, &queries, &keys, &values, &options)?;
        self.o_proj.forward(&mixed.reshape(&[tokens, -1])?)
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

/// One layer of the decoder.
pub struct Layer {
    attention: Attention,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    input_norm: Array,
    post_attention_norm: Array,
}

impl Layer {
    fn load(params: &Params) -> Result<Layer> {
        let mlp = params.sub("mlp");
        Ok(Layer {
            attention: Attention::load(&params.sub("self_attn"))?,
            gate_proj: Linear::load(&mlp.sub("gate_proj"))?,
            up_proj: Linear::load(&mlp.sub("up_proj"))?,
            down_proj: Linear::load(&mlp.sub("down_proj"))?,
            input_norm: params.take("input_layernorm.weight")?,
            post_attention_norm: params.take("post_attention_layernorm.weight")?,
        })
    }

    fn forward(
        &self,
        h: &Array,
        positions: &Array,
        cache: &mut CacheView<'_>,
        index: usize,
        config: &Config,
    ) -> Result<Array> {
        let eps = config.norm_eps;
        let mixed =
            self.attention.forward(&rms_norm(h, Some(&self.input_norm), eps)?, positions, cache, index, config)?;
        let h = h.add(&mixed)?;
        let x = rms_norm(&h, Some(&self.post_attention_norm), eps)?;
        let gated = nn::silu(&self.gate_proj.forward(&x)?)?.mul(&self.up_proj.forward(&x)?)?;
        h.add(&self.down_proj.forward(&gated)?)
    }
}

impl Parameters for Layer {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.attention.parameters_under("self_attn", visit);
        self.gate_proj.parameters_under("mlp.gate_proj", visit);
        self.up_proj.parameters_under("mlp.up_proj", visit);
        self.down_proj.parameters_under("mlp.down_proj", visit);
        self.input_norm.parameters_under("input_layernorm.weight", visit);
        self.post_attention_norm.parameters_under("post_attention_layernorm.weight", visit);
    }
}

/// The text decoder of a checkpoint.
pub struct Model {
    /// What the checkpoint's `config.json` says of the decoder
    pub config: Config,
    embedding: Embedding,
    /// The layers, first to last
    pub layers: Vec<Layer>,
    norm: Array,
    /// `None` when the head is the embedding table
    head: Option<Linear>,
}

impl Parameters for Model {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.embedding.parameters_under("model.embed_tokens", visit);
        self.layers.parameters_under("model.layers", visit);
        self.norm.parameters_under("model.norm.weight", visit);
        if let Some(head) = &self.head {
            head.parameters_under("lm_head", visit);
        }
    }
}

impl Model {
    /// Builds the decoder from a checkpoint, taking its arrays (`model.*`, and `lm_head` where
    /// the embeddings are not tied) out of `params`.
    pub fn new(config: &Config, params: &Params) -> Result<Model> {
        let body = params.sub("model");
        let layers = body.sub("layers");
        Ok(Model {
            config: config.clone(),
            embedding: Embedding::load(&body.sub("embed_tokens"))?,
            layers: (0..config.layers as usize).map(|index| Layer::load(&layers.sub(index))).collect::<Result<_>>()?,
            norm: body.take("norm.weight")?,
            head: match config.tied_embeddings {
                true => None,
                false => Some(Linear::load(&params.sub("lm_head"))?),
            },
        })
    }

    /// The embeddings of `ids`, `[..., hidden]`: what the first layer reads, and what the audio
    /// tower's rows take the place of.
    pub fn embed(&self, ids: &Array) -> Result<Array> {
        self.embedding.rows(ids)
    }

    /// What each layer keeps, for a paged cache: keys and values in `dtype`.
    pub fn served_layers(&self, dtype: Dtype) -> Vec<LayerCache> {
        let config = &self.config;
        (0..self.layers.len())
            .map(|_| LayerCache::Attention {
                kv_heads: config.kv_heads,
                head_dim: config.head_dim,
                dtype,
                window: None,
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
            h = layer.forward(&h, positions, cache, index, &self.config)?;
            if yields && index < last {
                let mut built = cache.layer_arrays(index);
                built.push(&h);
                cx.yield_point(&built)?;
            }
        }
        let rows = h.take(batch.sample_rows()?, 0)?;
        self.logits(&rms_norm(&rows, Some(&self.norm), self.config.norm_eps)?)
    }

    /// The scores of the vocabulary for hidden states `[..., hidden]`, normalized.
    pub fn logits(&self, hidden: &Array) -> Result<Array> {
        match &self.head {
            Some(head) => head.forward(hidden),
            None => self.embedding.as_linear(hidden),
        }
    }
}
