//! The Qwen3.5 text model: token ids in, logits out, with a cache so a prompt is read once and
//! every later token costs one step.
//!
//! Written from the public Python implementation in mlx-lm (MIT license, Copyright Apple Inc.,
//! https://github.com/ml-explore/mlx-lm): `mlx_lm/models/qwen3_5.py`, `qwen3_next.py`,
//! `gated_delta.py`, `cache.py` and `activations.py`, version 0.32.2. The checkpoint this is run
//! with, `mlx-community/Qwen3.5-9B-4bit`, was converted by mlx-vlm (MIT license,
//! https://github.com/Blaizzy/mlx-vlm), whose weight names are the ones read here.
//!
//! The model is a stack of layers on a residual stream. Three layers out of four mix positions
//! with a "gated delta" rule: a recurrence over a fixed-size state, linear in the length of the
//! text. Every fourth layer is ordinary causal attention with rotary positions. Each layer then
//! has a gated MLP. All matrices are stored quantized; the vision tower in the checkpoint is not
//! loaded.
//!
//! One sequence at a time: the batch axis is there and has length one.
use std::collections::HashMap;
use std::path::Path;

use mlx_rt::fast::{rms_norm, rope, scaled_dot_product_attention, Mask};
use mlx_rt::{
    concatenate, conv1d, dequantize, eval_all, load_safetensors, quantized_matmul, stack, Array, Dtype, Error,
    Quantization, Result,
};
use serde_json::Value;

/// The numbers of `config.json` the text model depends on.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub hidden_size: i32,
    pub layers: i32,
    pub vocab_size: i32,
    pub norm_eps: f32,
    /// Layer `i` is attention when `i + 1` is a multiple of this, gated delta otherwise.
    pub full_attention_interval: i32,
    pub heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    /// How many features of a head the rotary encoding turns; the rest are left as they are.
    pub rope_dims: i32,
    pub rope_base: f32,
    pub delta_key_heads: i32,
    pub delta_value_heads: i32,
    pub delta_key_dim: i32,
    pub delta_value_dim: i32,
    pub conv_kernel: i32,
    pub quantization: Quantization,
}

impl Config {
    /// Reads the text of a `config.json`. The text model's numbers are under `text_config` when
    /// the checkpoint has a vision tower as well, at the top level when it has not.
    pub fn from_json(text: &str) -> Result<Config> {
        let root: Value = serde_json::from_str(text).map_err(|e| Error::new(format!("config.json: {e}")))?;
        let model = root.get("text_config").unwrap_or(&root);
        let int = |key: &str| -> Result<i32> {
            model[key].as_i64().map(|v| v as i32).ok_or_else(|| Error::new(format!("config.json: no integer {key}")))
        };
        if model["tie_word_embeddings"].as_bool().unwrap_or(false) {
            return Err(Error::new("config.json: tied input and output embeddings are not written here"));
        }
        if model["num_experts"].as_i64().unwrap_or(0) > 0 {
            return Err(Error::new("config.json: the mixture-of-experts variant is not written here"));
        }
        let rope = &model["rope_parameters"];
        match rope["rope_type"].as_str().or(rope["type"].as_str()) {
            None | Some("default") => {}
            Some(other) => return Err(Error::new(format!("config.json: rotary encoding of type {other}"))),
        }
        let quantization = &root["quantization"];
        if quantization["mode"].as_str().unwrap_or("affine") != "affine" {
            return Err(Error::new("config.json: only affine quantization is read here"));
        }
        let packed = |key: &str| -> Result<i32> {
            quantization[key]
                .as_i64()
                .map(|v| v as i32)
                .ok_or_else(|| Error::new(format!("config.json: no quantization.{key}; plain weights are not read here")))
        };
        let heads = int("num_attention_heads")?;
        let hidden_size = int("hidden_size")?;
        let head_dim = match model["head_dim"].as_i64() {
            Some(dim) => dim as i32,
            None => hidden_size / heads,
        };
        let partial = rope["partial_rotary_factor"].as_f64().unwrap_or(0.25);
        Ok(Config {
            hidden_size,
            layers: int("num_hidden_layers")?,
            vocab_size: int("vocab_size")?,
            norm_eps: model["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            full_attention_interval: model["full_attention_interval"].as_i64().unwrap_or(4) as i32,
            heads,
            kv_heads: int("num_key_value_heads")?,
            head_dim,
            rope_dims: (head_dim as f64 * partial) as i32,
            rope_base: rope["rope_theta"].as_f64().unwrap_or(100000.0) as f32,
            delta_key_heads: int("linear_num_key_heads")?,
            delta_value_heads: int("linear_num_value_heads")?,
            delta_key_dim: int("linear_key_head_dim")?,
            delta_value_dim: int("linear_value_head_dim")?,
            conv_kernel: int("linear_conv_kernel_dim")?,
            quantization: Quantization::Affine { group_size: packed("group_size")?, bits: packed("bits")? },
        })
    }

    /// Whether layer `index` is a gated delta layer rather than attention.
    pub fn is_delta(&self, index: i32) -> bool {
        (index + 1) % self.full_attention_interval != 0
    }
}

/// The arrays of a checkpoint by name. Building the model takes them out one by one.
pub struct Weights {
    arrays: HashMap<String, Array>,
}

impl Weights {
    pub fn new(arrays: HashMap<String, Array>) -> Weights {
        Weights { arrays }
    }

    /// Every `.safetensors` file of a model directory. Nothing is read from disk beyond the
    /// headers until an array is used, so the vision tower costs nothing.
    pub fn from_dir(dir: &Path) -> Result<Weights> {
        let listing = std::fs::read_dir(dir).map_err(|e| Error::new(format!("{}: {e}", dir.display())))?;
        let mut arrays = HashMap::new();
        for entry in listing {
            let path = entry.map_err(|e| Error::new(format!("{}: {e}", dir.display())))?.path();
            if path.extension().is_some_and(|e| e == "safetensors") {
                arrays.extend(load_safetensors(&path)?.0);
            }
        }
        if arrays.is_empty() {
            return Err(Error::new(format!("{} has no .safetensors file", dir.display())));
        }
        Ok(Weights { arrays })
    }

    fn take(&mut self, name: &str) -> Result<Array> {
        self.arrays.remove(name).ok_or_else(|| Error::new(format!("the checkpoint has no array named {name}")))
    }
}

/// `x * sigmoid(x)`.
fn silu(x: &Array) -> Result<Array> {
    x.mul(&x.sigmoid()?)
}

/// A matrix stored quantized, with a scale and a bias for every group of elements.
struct Packed {
    weight: Array,
    scales: Array,
    biases: Array,
    scheme: Quantization,
}

impl Packed {
    fn load(weights: &mut Weights, name: &str, scheme: Quantization) -> Result<Packed> {
        Ok(Packed {
            weight: weights.take(&format!("{name}.weight"))?,
            scales: weights.take(&format!("{name}.scales"))?,
            biases: weights.take(&format!("{name}.biases"))?,
            scheme,
        })
    }

    /// `x @ W^T`: a linear layer without a bias vector, which none of this model's layers has.
    fn linear(&self, x: &Array) -> Result<Array> {
        quantized_matmul(x, &self.weight, &self.scales, Some(&self.biases), true, self.scheme)
    }

    /// The rows of the matrix picked by `ids`, unpacked: an embedding table.
    fn rows(&self, ids: &Array) -> Result<Array> {
        dequantize(
            &self.weight.take(ids, 0)?,
            &self.scales.take(ids, 0)?,
            Some(&self.biases.take(ids, 0)?),
            self.scheme,
        )
    }

    fn arrays(&self) -> [&Array; 3] {
        [&self.weight, &self.scales, &self.biases]
    }
}

/// What a gated delta layer carries from one call to the next.
#[derive(Default)]
pub struct DeltaState {
    /// The last `kernel - 1` inputs of the convolution, `[1, kernel - 1, channels]`
    conv: Option<Array>,
    /// The memory of the recurrence, `[1, value_heads, value_dim, key_dim]`, float32
    memory: Option<Array>,
}

/// What an attention layer carries: the keys and values of every position so far,
/// `[1, kv_heads, positions, head_dim]`.
#[derive(Default)]
pub struct KeyValues {
    keys: Option<Array>,
    values: Option<Array>,
    positions: i32,
}

/// One layer's part of a [`Cache`].
pub enum LayerCache {
    Delta(DeltaState),
    Attention(KeyValues),
}

/// Everything the model remembers about the text it has read so far. One per conversation.
pub struct Cache {
    layers: Vec<LayerCache>,
    tokens: usize,
}

impl Cache {
    /// An empty cache for a model of this configuration.
    pub fn new(config: &Config) -> Cache {
        let layers = (0..config.layers)
            .map(|index| match config.is_delta(index) {
                true => LayerCache::Delta(DeltaState::default()),
                false => LayerCache::Attention(KeyValues::default()),
            })
            .collect();
        Cache { layers, tokens: 0 }
    }

    /// How many tokens have been read into it.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn layer_mut(&mut self, index: usize) -> Option<&mut LayerCache> {
        self.layers.get_mut(index)
    }

    /// The arrays it holds, to evaluate after a step: left lazy, each would keep the graph of
    /// every step before it alive.
    pub fn arrays(&self) -> Vec<&Array> {
        let mut out = Vec::new();
        for layer in &self.layers {
            let pair = match layer {
                LayerCache::Delta(state) => [&state.conv, &state.memory],
                LayerCache::Attention(kv) => [&kv.keys, &kv.values],
            };
            out.extend(pair.into_iter().flatten());
        }
        out
    }
}

/// Causal attention with grouped keys and values, a per-feature gate on its output, and rotary
/// positions on the first features of every head.
pub struct Attention {
    q_proj: Packed,
    k_proj: Packed,
    v_proj: Packed,
    o_proj: Packed,
    q_norm: Array,
    k_norm: Array,
    heads: i32,
    kv_heads: i32,
    scale: f32,
    rope_dims: i32,
    rope_base: f32,
    eps: f32,
}

impl Attention {
    fn load(weights: &mut Weights, name: &str, config: &Config) -> Result<Attention> {
        let scheme = config.quantization;
        Ok(Attention {
            q_proj: Packed::load(weights, &format!("{name}.q_proj"), scheme)?,
            k_proj: Packed::load(weights, &format!("{name}.k_proj"), scheme)?,
            v_proj: Packed::load(weights, &format!("{name}.v_proj"), scheme)?,
            o_proj: Packed::load(weights, &format!("{name}.o_proj"), scheme)?,
            q_norm: weights.take(&format!("{name}.q_norm.weight"))?,
            k_norm: weights.take(&format!("{name}.k_norm.weight"))?,
            heads: config.heads,
            kv_heads: config.kv_heads,
            scale: (config.head_dim as f64).powf(-0.5) as f32,
            rope_dims: config.rope_dims,
            rope_base: config.rope_base,
            eps: config.norm_eps,
        })
    }

    /// `x` is `[1, length, hidden]`, the positions that follow those already in `cache`.
    pub fn forward(&self, x: &Array, cache: &mut KeyValues) -> Result<Array> {
        let (batch, length) = (x.shape()[0], x.shape()[1]);
        // the query projection is twice as wide: the second half of every head is the gate
        let halves = self.q_proj.linear(x)?.reshape(&[batch, length, self.heads, -1])?.split(2, -1)?;
        let [queries, gate]: [Array; 2] =
            halves.try_into().map_err(|_| Error::new("the query projection did not split in two"))?;
        let gate = gate.reshape(&[batch, length, -1])?;

        // [batch, heads, length, head_dim]
        let by_head = |x: &Array, heads: i32| x.reshape(&[batch, length, heads, -1]);
        let queries = rms_norm(&queries, Some(&self.q_norm), self.eps)?.transpose_axes(&[0, 2, 1, 3])?;
        let keys = rms_norm(&by_head(&self.k_proj.linear(x)?, self.kv_heads)?, Some(&self.k_norm), self.eps)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let values = by_head(&self.v_proj.linear(x)?, self.kv_heads)?.transpose_axes(&[0, 2, 1, 3])?;

        let queries = rope(&queries, self.rope_dims, false, self.rope_base, 1.0, cache.positions)?;
        let keys = rope(&keys, self.rope_dims, false, self.rope_base, 1.0, cache.positions)?;
        let (keys, values) = match (&cache.keys, &cache.values) {
            (Some(k), Some(v)) => (concatenate(&[k, &keys], 2)?, concatenate(&[v, &values], 2)?),
            _ => (keys, values),
        };

        // one new position sees everything before it; several need the causal mask among themselves
        let mask = if length > 1 { Mask::Causal } else { Mask::None };
        let mixed = scaled_dot_product_attention(&queries, &keys, &values, self.scale, mask)?;
        cache.keys = Some(keys);
        cache.values = Some(values);
        cache.positions += length;

        let mixed = mixed.transpose_axes(&[0, 2, 1, 3])?.reshape(&[batch, length, -1])?;
        self.o_proj.linear(&mixed.mul(&gate.sigmoid()?)?)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut out = vec![&self.q_norm, &self.k_norm];
        for packed in [&self.q_proj, &self.k_proj, &self.v_proj, &self.o_proj] {
            out.extend(packed.arrays());
        }
        out
    }
}

/// The gated delta rule: linear attention as a recurrence.
///
/// Every value head keeps a matrix, its memory, that maps keys to values. At each position the
/// memory fades by a gate, is corrected so that the position's key maps closer to its value (the
/// delta rule, with a learned step size), and is then read with the position's query. Queries,
/// keys and values come from one projection followed by a short causal convolution over
/// positions.
pub struct GatedDelta {
    in_proj_qkv: Packed,
    in_proj_z: Packed,
    in_proj_a: Packed,
    in_proj_b: Packed,
    out_proj: Packed,
    /// `[channels, kernel, 1]`: one filter per channel
    conv: Array,
    a_log: Array,
    dt_bias: Array,
    norm: Array,
    key_heads: i32,
    value_heads: i32,
    key_dim: i32,
    value_dim: i32,
    kernel: i32,
    eps: f32,
}

impl GatedDelta {
    fn load(weights: &mut Weights, name: &str, config: &Config) -> Result<GatedDelta> {
        let scheme = config.quantization;
        if config.delta_value_heads % config.delta_key_heads != 0 {
            return Err(Error::new("the value heads of a gated delta layer must be a multiple of its key heads"));
        }
        Ok(GatedDelta {
            in_proj_qkv: Packed::load(weights, &format!("{name}.in_proj_qkv"), scheme)?,
            in_proj_z: Packed::load(weights, &format!("{name}.in_proj_z"), scheme)?,
            in_proj_a: Packed::load(weights, &format!("{name}.in_proj_a"), scheme)?,
            in_proj_b: Packed::load(weights, &format!("{name}.in_proj_b"), scheme)?,
            out_proj: Packed::load(weights, &format!("{name}.out_proj"), scheme)?,
            conv: weights.take(&format!("{name}.conv1d.weight"))?,
            a_log: weights.take(&format!("{name}.A_log"))?,
            dt_bias: weights.take(&format!("{name}.dt_bias"))?,
            norm: weights.take(&format!("{name}.norm.weight"))?,
            key_heads: config.delta_key_heads,
            value_heads: config.delta_value_heads,
            key_dim: config.delta_key_dim,
            value_dim: config.delta_value_dim,
            kernel: config.conv_kernel,
            eps: config.norm_eps,
        })
    }

    /// `x` is `[1, length, hidden]`, the positions that follow those already in `cache`.
    pub fn forward(&self, x: &Array, cache: &mut DeltaState) -> Result<Array> {
        let (batch, length) = (x.shape()[0], x.shape()[1]);
        let dtype = x.dtype().ok_or_else(|| Error::new("the hidden states have no usable element type"))?;
        let keys_width = self.key_heads * self.key_dim;
        let channels = 2 * keys_width + self.value_heads * self.value_dim;

        let qkv = self.in_proj_qkv.linear(x)?;
        let z = self.in_proj_z.linear(x)?.reshape(&[batch, length, self.value_heads, self.value_dim])?;
        let a = self.in_proj_a.linear(x)?;
        let b = self.in_proj_b.linear(x)?;

        // The convolution looks back over `kernel - 1` earlier positions: those of the previous
        // call, or zeros at the start of the text.
        let keep = self.kernel - 1;
        let conv_input = match &cache.conv {
            Some(earlier) => concatenate(&[earlier, &qkv], 1)?,
            None => concatenate(&[&Array::zeros(&[batch, keep, channels], dtype)?, &qkv], 1)?,
        };
        // a copy, so the cache does not keep the whole prompt's projection alive
        cache.conv = Some(conv_input.slice_axis(1, -keep, keep + length, 1)?.contiguous()?);
        let mixed = silu(&conv1d(&conv_input, &self.conv, 1, 0, 1, channels)?)?;

        let parts = mixed.split_at(&[keys_width, 2 * keys_width], -1)?;
        let [q, k, v]: [Array; 3] =
            parts.try_into().map_err(|_| Error::new("the convolution's output did not split in three"))?;
        let q = q.reshape(&[batch, length, self.key_heads, self.key_dim])?;
        let k = k.reshape(&[batch, length, self.key_heads, self.key_dim])?;
        let v = v.reshape(&[batch, length, self.value_heads, self.value_dim])?;

        // Queries and keys get unit length. rms_norm divides by the root of the mean square, so
        // the root of the dimension is put back, and the scale of the read-out goes into the query.
        let inv_scale = (self.key_dim as f64).powf(-0.5);
        let norm_eps = (1e-6 * inv_scale * inv_scale) as f32;
        let q = rms_norm(&q, None, norm_eps)?.mul_scalar((inv_scale * inv_scale) as f32)?;
        let k = rms_norm(&k, None, norm_eps)?.mul_scalar(inv_scale as f32)?;

        // how much of the memory stays, in (0, 1): exp(-exp(A_log) * softplus(a + dt_bias))
        let softplus = a.add(&self.dt_bias)?.logaddexp(&Array::zeros(&[], dtype)?)?;
        let stay = self.a_log.astype(Dtype::Float32)?.exp()?.neg()?.mul(&softplus)?.exp()?;
        // the step size of the correction
        let step = b.sigmoid()?;

        let memory = match &cache.memory {
            Some(memory) => memory.clone(),
            None => Array::zeros(&[batch, self.value_heads, self.value_dim, self.key_dim], Dtype::Float32)?,
        };
        let (read, memory) = gated_delta(&q, &k, &v, &stay, &step, memory)?;
        cache.memory = Some(memory);

        // normalized per head, and gated by the fourth projection in float32
        let normed = rms_norm(&read.astype(dtype)?, Some(&self.norm), self.eps)?;
        let gated = silu(&z.astype(Dtype::Float32)?)?.mul(&normed.astype(Dtype::Float32)?)?.astype(dtype)?;
        self.out_proj.linear(&gated.reshape(&[batch, length, -1])?)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut out = vec![&self.conv, &self.a_log, &self.dt_bias, &self.norm];
        for packed in [&self.in_proj_qkv, &self.in_proj_z, &self.in_proj_a, &self.in_proj_b, &self.out_proj] {
            out.extend(packed.arrays());
        }
        out
    }
}

/// The recurrence of the gated delta rule over the positions of one call, in float32.
///
/// `q` and `k` are `[batch, length, key_heads, key_dim]`, `v` is
/// `[batch, length, value_heads, value_dim]`, `stay` and `step` are `[batch, length, value_heads]`
/// and `memory` is `[batch, value_heads, value_dim, key_dim]`. Returns what was read at every
/// position, `[batch, length, value_heads, value_dim]`, and the memory after the last.
///
/// The Python reference runs this as one hand-written Metal kernel; here it is a loop of matrix
/// products, one round per position. The arithmetic is the same and the order of the additions
/// inside each product is not, so the results agree to float32 rounding rather than bit for bit.
pub fn gated_delta(
    q: &Array,
    k: &Array,
    v: &Array,
    stay: &Array,
    step: &Array,
    mut memory: Array,
) -> Result<(Array, Array)> {
    let (batch, length) = (q.shape()[0], q.shape()[1]);
    let (key_heads, value_heads) = (q.shape()[2], v.shape()[2]);
    // a group of value heads shares one key head
    let shared = value_heads / key_heads;

    // per position, a column vector for every head: [batch, value_heads, dim, 1]
    let columns = |x: &Array, repeat: i32| -> Result<Vec<Array>> {
        let x = x.astype(Dtype::Float32)?;
        let x = if repeat > 1 { x.repeat(repeat, 2)? } else { x };
        x.expand_dims(-1)?.split(length, 1)?.iter().map(|at| at.squeeze_axes(&[1])).collect()
    };
    // per position, one number for every head: [batch, value_heads, 1, 1]
    let scalars = |x: &Array| -> Result<Vec<Array>> {
        let x = x.astype(Dtype::Float32)?.reshape(&[batch, length, value_heads, 1, 1])?;
        x.split(length, 1)?.iter().map(|at| at.squeeze_axes(&[1])).collect()
    };
    let (queries, keys, values) = (columns(q, shared)?, columns(k, shared)?, columns(v, 1)?);
    let (stays, steps) = (scalars(stay)?, scalars(step)?);

    let mut reads = Vec::with_capacity(length as usize);
    for at in 0..length as usize {
        let key = &keys[at];
        memory = memory.mul(&stays[at])?;
        // what the memory holds for this key, and how far that is from the value
        let error = values[at].sub(&memory.matmul(key)?)?.mul(&steps[at])?;
        // value_dim x 1 times 1 x key_dim: the correction to every element of the memory
        memory = memory.add(&error.matmul(&key.swap_axes(-1, -2)?)?)?;
        reads.push(memory.matmul(&queries[at])?);
    }
    let reads: Vec<&Array> = reads.iter().collect();
    let read = stack(&reads, 1)?.squeeze_axes(&[-1])?;
    Ok((read, memory))
}

/// The gated MLP: `down(silu(gate(x)) * up(x))`.
struct Mlp {
    gate_proj: Packed,
    up_proj: Packed,
    down_proj: Packed,
}

impl Mlp {
    fn load(weights: &mut Weights, name: &str, scheme: Quantization) -> Result<Mlp> {
        Ok(Mlp {
            gate_proj: Packed::load(weights, &format!("{name}.gate_proj"), scheme)?,
            up_proj: Packed::load(weights, &format!("{name}.up_proj"), scheme)?,
            down_proj: Packed::load(weights, &format!("{name}.down_proj"), scheme)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        self.down_proj.linear(&silu(&self.gate_proj.linear(x)?)?.mul(&self.up_proj.linear(x)?)?)
    }
}

/// How a layer mixes positions.
pub enum Mixer {
    Delta(GatedDelta),
    Attention(Attention),
}

/// One layer: the mixer and the MLP, each on a normalized copy of the stream and added back.
pub struct Layer {
    pub mixer: Mixer,
    input_norm: Array,
    post_norm: Array,
    mlp: Mlp,
    eps: f32,
}

impl Layer {
    fn load(weights: &mut Weights, index: i32, config: &Config) -> Result<Layer> {
        let name = format!("language_model.model.layers.{index}");
        let mixer = match config.is_delta(index) {
            true => Mixer::Delta(GatedDelta::load(weights, &format!("{name}.linear_attn"), config)?),
            false => Mixer::Attention(Attention::load(weights, &format!("{name}.self_attn"), config)?),
        };
        Ok(Layer {
            mixer,
            input_norm: weights.take(&format!("{name}.input_layernorm.weight"))?,
            post_norm: weights.take(&format!("{name}.post_attention_layernorm.weight"))?,
            mlp: Mlp::load(weights, &format!("{name}.mlp"), config.quantization)?,
            eps: config.norm_eps,
        })
    }

    pub fn forward(&self, x: &Array, cache: &mut LayerCache) -> Result<Array> {
        let normed = rms_norm(x, Some(&self.input_norm), self.eps)?;
        let mixed = match (&self.mixer, cache) {
            (Mixer::Delta(delta), LayerCache::Delta(state)) => delta.forward(&normed, state)?,
            (Mixer::Attention(attention), LayerCache::Attention(kv)) => attention.forward(&normed, kv)?,
            _ => return Err(Error::new("the cache was made for a model with other layers")),
        };
        let h = x.add(&mixed)?;
        h.add(&self.mlp.forward(&rms_norm(&h, Some(&self.post_norm), self.eps)?)?)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut out = vec![&self.input_norm, &self.post_norm];
        out.extend(match &self.mixer {
            Mixer::Delta(delta) => delta.arrays(),
            Mixer::Attention(attention) => attention.arrays(),
        });
        for packed in [&self.mlp.gate_proj, &self.mlp.up_proj, &self.mlp.down_proj] {
            out.extend(packed.arrays());
        }
        out
    }
}

pub struct Model {
    pub config: Config,
    embedding: Packed,
    pub layers: Vec<Layer>,
    norm: Array,
    head: Packed,
}

impl Model {
    /// Builds the model from a checkpoint's arrays. They are read from disk when first used; see
    /// [`Model::read_weights`].
    pub fn new(config: &Config, weights: &mut Weights) -> Result<Model> {
        let scheme = config.quantization;
        Ok(Model {
            config: config.clone(),
            embedding: Packed::load(weights, "language_model.model.embed_tokens", scheme)?,
            layers: (0..config.layers).map(|index| Layer::load(weights, index, config)).collect::<Result<_>>()?,
            norm: weights.take("language_model.model.norm.weight")?,
            head: Packed::load(weights, "language_model.lm_head", scheme)?,
        })
    }

    /// The model of a directory with `config.json` and the `.safetensors` files, with its weights
    /// read into memory.
    pub fn from_dir(dir: &Path) -> Result<Model> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let model = Model::new(&Config::from_json(&text)?, &mut Weights::from_dir(dir)?)?;
        model.read_weights()?;
        Ok(model)
    }

    /// Reads every weight from disk now rather than in the middle of the first forward pass.
    pub fn read_weights(&self) -> Result<()> {
        let mut arrays = vec![&self.norm];
        arrays.extend(self.embedding.arrays());
        arrays.extend(self.head.arrays());
        for layer in &self.layers {
            arrays.extend(layer.arrays());
        }
        eval_all(&arrays)
    }

    /// The rows of the embedding table for `tokens`: `[1, length, hidden]`.
    pub fn embed(&self, tokens: &[i32]) -> Result<Array> {
        if tokens.is_empty() {
            return Err(Error::new("no tokens to run the model on"));
        }
        self.embedding.rows(&Array::from_i32(tokens, &[1, tokens.len() as i32])?)
    }

    /// Runs `tokens`, which follow what `cache` has already seen, through the layers. Returns the
    /// normalized hidden state of every one of them, `[1, length, hidden]`. With `trace`, the
    /// stream is also recorded as it goes: after the embedding, after every layer, and normalized.
    pub fn hidden(&self, tokens: &[i32], cache: &mut Cache, mut trace: Option<&mut Vec<Array>>) -> Result<Array> {
        if cache.layers.len() != self.layers.len() {
            return Err(Error::new("the cache was made for a model with another number of layers"));
        }
        let mut record = |h: &Array| {
            if let Some(trace) = trace.as_mut() {
                trace.push(h.clone());
            }
        };
        let mut h = self.embed(tokens)?;
        record(&h);
        for (layer, state) in self.layers.iter().zip(&mut cache.layers) {
            h = layer.forward(&h, state)?;
            record(&h);
        }
        cache.tokens += tokens.len();
        let h = rms_norm(&h, Some(&self.norm), self.config.norm_eps)?;
        record(&h);
        Ok(h)
    }

    /// The scores of every token of the vocabulary to come next, for hidden states of any shape
    /// `[..., hidden]`.
    pub fn logits(&self, hidden: &Array) -> Result<Array> {
        self.head.linear(hidden)
    }

    /// Reads `tokens` into the cache and returns the scores of what follows the last of them:
    /// `[1, vocabulary]`. The head runs on the last position only; a prompt's other positions
    /// predict tokens that are already known.
    pub fn next_logits(&self, tokens: &[i32], cache: &mut Cache) -> Result<Array> {
        let hidden = self.hidden(tokens, cache, None)?;
        let length = hidden.shape()[1];
        let last = hidden.slice_axis(1, length - 1, length, 1)?.squeeze_axes(&[1])?;
        self.logits(&last)
    }
}
