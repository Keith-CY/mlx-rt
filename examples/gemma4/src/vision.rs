//! The Gemma 4 vision tower: an image in, one embedding per soft token out, in the text model's
//! width, to take the place of the image's placeholder tokens.
//!
//! Written from mlx-vlm 0.8.3 (MIT license, https://github.com/Blaizzy/mlx-vlm):
//! `mlx_vlm/models/gemma4/vision.py` and `gemma4.py` (`MultimodalEmbedder`), the same operations
//! in the same order and element types, so that the embeddings are the same numbers.
//!
//! The image, cut into patches of 16 by 16 pixels, goes through a linear projection with a learned
//! embedding of each patch's column and row, then a stack of transformer layers in which every
//! patch sees every other, with rotary positions in two dimensions (half of each head's features
//! turned by the column, half by the row). The patches are then averaged in squares of 3 by 3
//! into soft tokens, scaled and standardized, normalized and projected to the text model's width.
use mlx_rt::fast::{rms_norm, scaled_dot_product_attention, Mask};
use mlx_rt::{concatenate, einsum, nn, Array, Dtype, Error, Linear, Parameters, Params, Result};
use serde_json::Value;

/// The numbers of `config.json` the vision tower depends on, under `vision_config`, and the
/// tokens that stand for an image in a prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub hidden_size: i32,
    pub layers: i32,
    pub heads: i32,
    pub head_dim: i32,
    pub patch_size: i32,
    /// Patches are averaged in squares of this side into soft tokens
    pub pooling: i32,
    pub position_embeddings: i32,
    pub norm_eps: f32,
    pub rope_base: f32,
    pub standardize: bool,
    /// The most soft tokens of one image: what the image is resized for
    pub soft_tokens: i32,
    /// The text model's width
    pub text_hidden_size: i32,
    pub image_token: u32,
    pub begin_image_token: u32,
    pub end_image_token: u32,
}

impl VisionConfig {
    /// Reads the text of a `config.json`; `None` for a checkpoint without a vision tower.
    pub fn from_json(text: &str) -> Result<Option<VisionConfig>> {
        let root: Value = serde_json::from_str(text).map_err(|e| Error::new(format!("config.json: {e}")))?;
        let vision = &root["vision_config"];
        if !vision.is_object() {
            return Ok(None);
        }
        let int = |value: &Value, key: &str| -> Result<i32> {
            value[key].as_i64().map(|v| v as i32).ok_or_else(|| Error::new(format!("config.json: no integer {key}")))
        };
        if vision["use_clipped_linears"].as_bool().unwrap_or(false) {
            return Err(Error::new("config.json: a vision tower with clipped linear layers is not written here"));
        }
        let heads = int(vision, "num_attention_heads")?;
        if int(vision, "num_key_value_heads").unwrap_or(heads) != heads {
            return Err(Error::new("config.json: a vision tower with fewer key heads is not written here"));
        }
        let text = root.get("text_config").unwrap_or(&root);
        let token = |key: &str| -> Result<u32> {
            root[key].as_u64().map(|v| v as u32).ok_or_else(|| Error::new(format!("config.json: no {key}")))
        };
        Ok(Some(VisionConfig {
            hidden_size: int(vision, "hidden_size")?,
            layers: int(vision, "num_hidden_layers")?,
            heads,
            head_dim: int(vision, "head_dim")?,
            patch_size: int(vision, "patch_size")?,
            pooling: int(vision, "pooling_kernel_size")?,
            position_embeddings: int(vision, "position_embedding_size")?,
            norm_eps: vision["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            rope_base: vision["rope_parameters"]["rope_theta"].as_f64().unwrap_or(100.0) as f32,
            standardize: vision["standardize"].as_bool().unwrap_or(false),
            soft_tokens: root["vision_soft_tokens_per_image"]
                .as_i64()
                .or(vision["default_output_length"].as_i64())
                .unwrap_or(280) as i32,
            text_hidden_size: int(text, "hidden_size")?,
            image_token: token("image_token_id")?,
            begin_image_token: token("boi_token_id")?,
            end_image_token: token("eoi_token_id")?,
        }))
    }
}

/// RMS normalization computed in float32 from the element-wise operations, as mlx-vlm's
/// `VisionRMSNorm` does it (not the fused kernel), with an optional weight.
fn precise_rms_norm(x: &Array, weight: Option<&Array>, eps: f32) -> Result<Array> {
    let dtype = x.dtype().ok_or_else(|| Error::new("a norm of an array without an element type"))?;
    let x = x.astype(Dtype::Float32)?;
    let variance = x.power(&Array::scalar(2.0f32)?)?.mean(Some(-1), true)?;
    let mut normed = x.mul(&variance.add(&Array::scalar(eps)?)?.rsqrt()?)?;
    if let Some(weight) = weight {
        normed = normed.mul(&weight.astype(Dtype::Float32)?)?;
    }
    normed.astype(dtype)
}

/// `[-x2, x1]` for the halves `x1, x2` of the last axis.
fn rotate_half(x: &Array) -> Result<Array> {
    let width = *x.shape().last().ok_or_else(|| Error::new("rotate_half of a scalar"))?;
    let first = x.slice_axis(-1, 0, width / 2, 1)?;
    let second = x.slice_axis(-1, width / 2, width, 1)?;
    concatenate(&[&second.neg()?, &first], -1)
}

/// The cosines and sines of the two-dimensional rotary encoding for the patches of one image:
/// for each of the two axes (column, then row), `[1, patches, 1, features]` in the model's
/// element type. Made once per image, as mlx-vlm makes them in every layer.
struct Rotation {
    parts: Vec<(Array, Array)>,
    /// Features of a head turned by one axis
    width: i32,
}

impl Rotation {
    fn new(positions: &Array, head_dim: i32, base: f32, dtype: Dtype) -> Result<Rotation> {
        let axes = positions.shape()[2];
        let width = 2 * (head_dim / (2 * axes));
        let half = width / 2;
        let exponents = Array::arange(0.0, half as f64, 1.0, Dtype::Int32)?
            .astype(Dtype::Float32)?
            .mul(&Array::scalar((2.0f64 / width as f64) as f32)?)?;
        let timescale = Array::scalar(base)?.power(&exponents)?;
        let mut parts = Vec::new();
        for axis in 0..axes {
            let angle = positions.slice_axis(-1, axis, axis + 1, 1)?.astype(Dtype::Float32)?.div(&timescale)?;
            let doubled = |x: Array| -> Result<Array> { concatenate(&[&x, &x], -1)?.astype(dtype)?.expand_dims(2) };
            parts.push((doubled(angle.cos()?)?, doubled(angle.sin()?)?));
        }
        Ok(Rotation { parts, width })
    }

    /// `x` is `[1, patches, heads, head_dim]`.
    fn apply(&self, x: &Array) -> Result<Array> {
        let mut turned = Vec::with_capacity(self.parts.len());
        for (axis, (cos, sin)) in self.parts.iter().enumerate() {
            let start = axis as i32 * self.width;
            let part = x.slice_axis(-1, start, start + self.width, 1)?;
            turned.push(part.mul(cos)?.add(&rotate_half(&part)?.mul(sin)?)?);
        }
        concatenate(&turned.iter().collect::<Vec<_>>(), -1)
    }
}

/// One transformer layer of the tower.
struct VisionLayer {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: Array,
    k_norm: Array,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    input_norm: Array,
    post_attention_norm: Array,
    pre_feedforward_norm: Array,
    post_feedforward_norm: Array,
}

impl VisionLayer {
    fn load(params: &Params) -> Result<VisionLayer> {
        // mlx-vlm's ClippableLinear without its clipping: the matrix under `linear`
        let linear = |name: &str| Linear::load(&params.sub(name).sub("linear"));
        Ok(VisionLayer {
            q_proj: linear("self_attn.q_proj")?,
            k_proj: linear("self_attn.k_proj")?,
            v_proj: linear("self_attn.v_proj")?,
            o_proj: linear("self_attn.o_proj")?,
            q_norm: params.take("self_attn.q_norm.weight")?,
            k_norm: params.take("self_attn.k_norm.weight")?,
            gate_proj: linear("mlp.gate_proj")?,
            up_proj: linear("mlp.up_proj")?,
            down_proj: linear("mlp.down_proj")?,
            input_norm: params.take("input_layernorm.weight")?,
            post_attention_norm: params.take("post_attention_layernorm.weight")?,
            pre_feedforward_norm: params.take("pre_feedforward_layernorm.weight")?,
            post_feedforward_norm: params.take("post_feedforward_layernorm.weight")?,
        })
    }

    fn forward(&self, x: &Array, rotation: &Rotation, mask: &Array, config: &VisionConfig) -> Result<Array> {
        let (eps, heads, head_dim) = (config.norm_eps, config.heads, config.head_dim);
        let patches = x.shape()[1];
        let normed = rms_norm(x, Some(&self.input_norm), eps)?;
        let by_head = |linear: &Linear| linear.forward(&normed)?.reshape(&[1, patches, heads, head_dim]);
        let q = precise_rms_norm(&by_head(&self.q_proj)?, Some(&self.q_norm), 1e-6)?;
        let k = precise_rms_norm(&by_head(&self.k_proj)?, Some(&self.k_norm), 1e-6)?;
        let v = precise_rms_norm(&by_head(&self.v_proj)?, None, 1e-6)?;
        let q = rotation.apply(&q)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = rotation.apply(&k)?.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        // heads padded with zeros to a width MLX's fused attention has a kernel for, as mlx-vlm
        // does (`ensure_fused_sdpa`)
        let padded = [64, 80, 128].into_iter().find(|&w| head_dim <= w).unwrap_or(head_dim);
        let pad = |a: &Array| -> Result<Array> {
            match padded == head_dim {
                true => Ok(a.clone()),
                false => {
                    let dtype = a.dtype().ok_or_else(|| Error::new("attention inputs without an element type"))?;
                    a.pad(&[(0, 0), (0, 0), (0, 0), (0, padded - head_dim)], &Array::scalar(0.0f32)?.astype(dtype)?)
                }
            }
        };
        let mixed = scaled_dot_product_attention(&pad(&q)?, &pad(&k)?, &pad(&v)?, 1.0, Mask::Array(mask))?
            .slice_axis(-1, 0, head_dim, 1)?;
        let mixed = mixed.transpose_axes(&[0, 2, 1, 3])?.reshape(&[1, patches, heads * head_dim])?;
        let attended = rms_norm(&self.o_proj.forward(&mixed)?, Some(&self.post_attention_norm), eps)?;
        let h = x.add(&attended)?;
        let normed = rms_norm(&h, Some(&self.pre_feedforward_norm), eps)?;
        let gated = nn::gelu_approx(&self.gate_proj.forward(&normed)?)?.mul(&self.up_proj.forward(&normed)?)?;
        let fed = rms_norm(&self.down_proj.forward(&gated)?, Some(&self.post_feedforward_norm), eps)?;
        h.add(&fed)
    }
}

impl Parameters for VisionLayer {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.q_proj.parameters_under("self_attn.q_proj.linear", visit);
        self.k_proj.parameters_under("self_attn.k_proj.linear", visit);
        self.v_proj.parameters_under("self_attn.v_proj.linear", visit);
        self.o_proj.parameters_under("self_attn.o_proj.linear", visit);
        self.q_norm.parameters_under("self_attn.q_norm.weight", visit);
        self.k_norm.parameters_under("self_attn.k_norm.weight", visit);
        self.gate_proj.parameters_under("mlp.gate_proj.linear", visit);
        self.up_proj.parameters_under("mlp.up_proj.linear", visit);
        self.down_proj.parameters_under("mlp.down_proj.linear", visit);
        self.input_norm.parameters_under("input_layernorm.weight", visit);
        self.post_attention_norm.parameters_under("post_attention_layernorm.weight", visit);
        self.pre_feedforward_norm.parameters_under("pre_feedforward_layernorm.weight", visit);
        self.post_feedforward_norm.parameters_under("post_feedforward_layernorm.weight", visit);
    }
}

/// The tower and the projection into the text model's width.
pub struct Vision {
    pub config: VisionConfig,
    input_proj: Linear,
    /// `[2, positions, hidden]`: one table for the column, one for the row
    position_table: Array,
    layers: Vec<VisionLayer>,
    std_bias: Option<Array>,
    std_scale: Option<Array>,
    projection: Linear,
    dtype: Dtype,
}

impl Parameters for Vision {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.input_proj.parameters_under("vision_tower.patch_embedder.input_proj", visit);
        self.position_table.parameters_under("vision_tower.patch_embedder.position_embedding_table", visit);
        self.layers.parameters_under("vision_tower.encoder.layers", visit);
        if let Some(bias) = &self.std_bias {
            bias.parameters_under("vision_tower.std_bias", visit);
        }
        if let Some(scale) = &self.std_scale {
            scale.parameters_under("vision_tower.std_scale", visit);
        }
        self.projection.parameters_under("embed_vision.embedding_projection", visit);
    }
}

impl Vision {
    /// Builds the tower from a checkpoint, taking its arrays (`vision_tower.*`, `embed_vision.*`)
    /// out of `params`.
    pub fn new(config: &VisionConfig, params: &Params) -> Result<Vision> {
        let tower = params.sub("vision_tower");
        let layers = tower.sub("encoder.layers");
        let position_table = tower.take("patch_embedder.position_embedding_table")?;
        let dtype = position_table.dtype().ok_or_else(|| Error::new("the position table has no element type"))?;
        Ok(Vision {
            config: config.clone(),
            input_proj: Linear::load(&tower.sub("patch_embedder.input_proj"))?,
            position_table,
            layers: (0..config.layers).map(|i| VisionLayer::load(&layers.sub(i))).collect::<Result<_>>()?,
            std_bias: match config.standardize {
                true => Some(tower.take("std_bias")?),
                false => None,
            },
            std_scale: match config.standardize {
                true => Some(tower.take("std_scale")?),
                false => None,
            },
            projection: Linear::load(&params.sub("embed_vision.embedding_projection"))?,
            dtype,
        })
    }

    /// The embeddings of one image, `[soft tokens, text hidden]`, from its pixels: float32
    /// `[3, height, width]` in `[0, 1]`, both sides multiples of the patch side times the pooling
    /// side ([`crate::image::prepare`] makes them).
    pub fn encode(&self, pixels: &Array) -> Result<Array> {
        let c = &self.config;
        let shape = pixels.shape();
        let (p, k) = (c.patch_size, c.pooling);
        if shape.len() != 3 || shape[0] != 3 || shape[1] % (p * k) != 0 || shape[2] % (p * k) != 0 {
            return Err(Error::new(format!(
                "pixels of shape {shape:?}; the tower takes [3, h, w] in multiples of {}",
                p * k
            )));
        }
        let (rows, columns) = (shape[1] / p, shape[2] / p);
        let patches = rows * columns;
        let tokens = patches / (k * k);

        // patches as rows of p * p * 3 values, column-major within a patch as mlx-vlm lays them
        let flat = pixels.reshape(&[1, 3, rows, p, columns, p])?.transpose_axes(&[0, 2, 4, 3, 5, 1])?.reshape(&[
            1,
            patches,
            3 * p * p,
        ])?;
        let flat = flat.sub(&Array::scalar(0.5f32)?)?.mul(&Array::scalar(2.0f32)?)?;
        let embedded = self.input_proj.forward(&flat.astype(self.dtype)?)?;

        // each patch's column and row
        let mut xs = Vec::with_capacity(patches as usize);
        let mut ys = Vec::with_capacity(patches as usize);
        for y in 0..rows {
            for x in 0..columns {
                xs.push(x);
                ys.push(y);
            }
        }
        let (xs, ys) = (Array::from_i32(&xs, &[patches])?, Array::from_i32(&ys, &[patches])?);
        if columns > c.position_embeddings || rows > c.position_embeddings {
            return Err(Error::new("an image wider than the position table"));
        }
        let place = self.position_table.at(0, 0)?.take(&xs, 0)?.add(&self.position_table.at(0, 1)?.take(&ys, 0)?)?;
        let mut h = embedded.add(&place.expand_dims(0)?)?;

        let positions = concatenate(&[&xs.expand_dims(-1)?, &ys.expand_dims(-1)?], -1)?.expand_dims(0)?;
        let rotation = Rotation::new(&positions, c.head_dim, c.rope_base, self.dtype)?;
        // every patch sees every other: an additive mask of zeros, as mlx-vlm passes it
        let mask = Array::zeros(&[1, 1, patches, patches], self.dtype)?;
        for layer in &self.layers {
            h = layer.forward(&h, &rotation, &mask, c)?;
        }

        // averages over squares of k by k patches, with weights of 1 / k^2 in float32
        let per_row = columns / k;
        let mut cells = Vec::with_capacity(patches as usize);
        for y in 0..rows {
            for x in 0..columns {
                cells.push((x / k) + per_row * (y / k));
            }
        }
        let mut weights = vec![0f32; (patches * tokens) as usize];
        let share = 1.0f32 / (k * k) as f32;
        for (patch, &cell) in cells.iter().enumerate() {
            weights[patch * tokens as usize + cell as usize] = share;
        }
        let weights = Array::from_f32(&weights, &[1, patches, tokens])?;
        let pooled = einsum("bLl,bLd->bld", &[&weights, &h])?.astype(self.dtype)?;
        let mut pooled = pooled.mul_scalar((c.hidden_size as f64).sqrt() as f32)?;
        if let (Some(bias), Some(scale)) = (&self.std_bias, &self.std_scale) {
            pooled = pooled.sub(bias)?.mul(scale)?;
        }
        let projected = self.projection.forward(&rms_norm(&pooled, None, c.norm_eps)?)?;
        projected.reshape(&[tokens, c.text_hidden_size])
    }
}
