//! The Qwen4 vision tower: an image in, one embedding per soft token out, in the text model's
//! width, to take the place of the image's placeholder tokens.
//!
//! Written from mlx-vlm 0.7.4 (MIT license, <https://github.com/Blaizzy/mlx-vlm>):
//! `mlx_vlm/models/qwen3_vl/vision.py`, whose `VisionModel` is Qwen4's
//! (`mlx_vlm/models/qwen4_exp/vision.py`), for one image and no video: the same operations in the
//! same order and element types, but for the attention. mlx-vlm pads the heads with zeros to a
//! width it knows MLX has a kernel for; here the heads go to MLX's attention as they are, with no
//! mask, and MLX picks the kernel. The scores are the same sums in another order, so the
//! embeddings differ from mlx-vlm's by rounding.
//!
//! The image, cut into patches of 16 by 16 pixels, is laid out with the patches of a merge block
//! (2 by 2) one after another, the order the tower works in to its end. Each patch, its one frame
//! repeated for the two the tower was trained to take, goes through a convolution that reads the
//! whole patch, and has a position embedding added: the learned table, a square grid, read at the
//! patch's place in the image's own grid by bilinear interpolation. Then a stack of transformer
//! layers in which every patch sees every other, with rotary positions in two dimensions (half of
//! each head's features turned by the row, half by the column). At the end the patches of each
//! merge block are normalized, put side by side and projected to the text model's width: one
//! soft token a block.
use mlx_rt::fast::{layer_norm, scaled_dot_product_attention, Mask};
use mlx_rt::{concatenate, conv3d, nn, Array, Dtype, Error, Linear, Parameters, Params, Result};
use serde_json::Value;

use crate::{ImageEncoder, ImageTokens, PreparedImage};

/// The base of the rotary positions' wavelengths, fixed in mlx-vlm's `VisionRotaryEmbedding`.
const ROPE_BASE: f32 = 10000.0;
/// The epsilon of every layer norm of the tower, fixed in mlx-vlm's blocks and merger.
const NORM_EPS: f32 = 1e-6;

/// The numbers of `config.json` the vision tower depends on, under `vision_config`, and the
/// tokens that stand for an image in a prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub hidden_size: i32,
    pub layers: i32,
    pub heads: i32,
    pub patch_size: i32,
    /// The frames of a patch: an image is one frame, repeated this many times
    pub temporal_patch_size: i32,
    /// Patches are merged in squares of this side into soft tokens
    pub merge: i32,
    /// The rows of the position table: a square grid
    pub position_embeddings: i32,
    /// The text model's width
    pub out_hidden_size: i32,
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
        let int = |key: &str| -> Result<i32> {
            vision[key]
                .as_i64()
                .filter(|v| (1..=i32::MAX as i64).contains(v))
                .map(|v| v as i32)
                .ok_or_else(|| Error::new(format!("config.json: no positive integer {key} in vision_config")))
        };
        let or = |key: &str, default: i32| if vision[key].is_null() { Ok(default) } else { int(key) };
        let token = |key: &str| -> Result<u32> {
            root[key].as_u64().map(|v| v as u32).ok_or_else(|| Error::new(format!("config.json: no {key}")))
        };
        let refused = |what: &str| Err(Error::new(format!("config.json: a vision tower {what} is not written here")));
        if vision["deepstack_visual_indexes"].as_array().is_some_and(|indexes| !indexes.is_empty()) {
            return refused("whose inner layers go to the text model too (deepstack_visual_indexes)");
        }
        if vision["hidden_act"].as_str().is_some_and(|act| act != "gelu_pytorch_tanh") {
            return refused("with another activation than gelu_pytorch_tanh");
        }
        if or("in_channels", 3)? != 3 {
            return refused("for images of other than 3 channels");
        }
        let config = VisionConfig {
            hidden_size: int("hidden_size")?,
            layers: int("depth")?,
            heads: int("num_heads")?,
            patch_size: int("patch_size")?,
            temporal_patch_size: or("temporal_patch_size", 2)?,
            merge: or("spatial_merge_size", 2)?,
            position_embeddings: int("num_position_embeddings")?,
            out_hidden_size: int("out_hidden_size")?,
            image_token: token("image_token_id")?,
            begin_image_token: token("vision_start_token_id")?,
            end_image_token: token("vision_end_token_id")?,
        };
        if config.hidden_size % config.heads != 0 || (config.hidden_size / config.heads) % 4 != 0 {
            return refused("whose heads are not a multiple of 4 features wide");
        }
        if config.grid_side().pow(2) != config.position_embeddings {
            return refused("whose position table is not a square grid");
        }
        Ok(Some(config))
    }

    /// The features of one head.
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.heads
    }

    /// The side of the position table's grid.
    pub fn grid_side(&self) -> i32 {
        (self.position_embeddings as f64).sqrt() as i32
    }

    /// The tokens that stand for an image in a prompt.
    pub fn tokens(&self) -> ImageTokens {
        ImageTokens { image: self.image_token, begin: self.begin_image_token, end: self.end_image_token }
    }
}

/// A layer norm's weight and bias.
struct Norm {
    weight: Array,
    bias: Array,
}

impl Norm {
    fn load(params: &Params) -> Result<Norm> {
        Ok(Norm { weight: params.take("weight")?, bias: params.take("bias")? })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        layer_norm(x, Some(&self.weight), Some(&self.bias), NORM_EPS)
    }
}

impl Parameters for Norm {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        visit("weight", &self.weight);
        visit("bias", &self.bias);
    }
}

/// `[-x2, x1]` for the halves `x1, x2` of the last axis.
fn rotate_half(x: &Array) -> Result<Array> {
    let width = *x.shape().last().ok_or_else(|| Error::new("rotate_half of a scalar"))?;
    let first = x.slice_axis(-1, 0, width / 2, 1)?;
    let second = x.slice_axis(-1, width / 2, width, 1)?;
    concatenate(&[&second.neg()?, &first], -1)
}

/// The cosines and sines of the two-dimensional rotary encoding for the patches of one image,
/// `[patches, 1, head_dim]` in float32: the first half of a head's features turns by the patch's
/// row, the second by its column. Made once per image, as mlx-vlm makes them in every layer.
struct Rotation {
    cos: Array,
    sin: Array,
}

impl Rotation {
    /// `rows` and `columns` are each patch's, `[patches]`; `longest` the longer side of the grid.
    fn new(rows: &Array, columns: &Array, longest: i32, head_dim: i32) -> Result<Rotation> {
        // mlx-vlm's VisionRotaryEmbedding(head_dim // 2): a table of angles by position
        let dim = head_dim / 2;
        let exponents = Array::arange(0.0, dim as f64, 2.0, Dtype::Float32)?.div(&Array::scalar(dim as f32)?)?;
        let inverse = Array::scalar(1.0f32)?.div(&Array::scalar(ROPE_BASE)?.power(&exponents)?)?;
        let positions = Array::arange(0.0, longest as f64, 1.0, Dtype::Float32)?;
        let table = positions.expand_dims(1)?.mul(&inverse.expand_dims(0)?)?;
        let angles = concatenate(&[&table.take(rows, 0)?, &table.take(columns, 0)?], -1)?;
        let doubled = |x: Array| -> Result<Array> { concatenate(&[&x, &x], -1)?.expand_dims(1) };
        Ok(Rotation { cos: doubled(angles.cos()?)?, sin: doubled(angles.sin()?)? })
    }

    /// `x` is `[patches, heads, head_dim]`. Computed in float32, the result in the element type
    /// of `x`.
    fn apply(&self, x: &Array, dtype: Dtype) -> Result<Array> {
        x.mul(&self.cos)?.add(&rotate_half(x)?.mul(&self.sin)?)?.astype(dtype)
    }
}

/// One transformer layer of the tower.
struct Block {
    norm1: Norm,
    qkv: Linear,
    proj: Linear,
    norm2: Norm,
    fc1: Linear,
    fc2: Linear,
}

impl Block {
    fn load(params: &Params) -> Result<Block> {
        Ok(Block {
            norm1: Norm::load(&params.sub("norm1"))?,
            qkv: Linear::load(&params.sub("attn.qkv"))?,
            proj: Linear::load(&params.sub("attn.proj"))?,
            norm2: Norm::load(&params.sub("norm2"))?,
            fc1: Linear::load(&params.sub("mlp.linear_fc1"))?,
            fc2: Linear::load(&params.sub("mlp.linear_fc2"))?,
        })
    }

    /// `x` is `[patches, hidden]`.
    fn forward(&self, x: &Array, rotation: &Rotation, config: &VisionConfig, dtype: Dtype) -> Result<Array> {
        let (heads, head_dim) = (config.heads, config.head_dim());
        let patches = x.shape()[0];
        let qkv = self.qkv.forward(&self.norm1.forward(x)?)?.reshape(&[patches, 3, heads, head_dim])?;
        // [patches, heads, head_dim] to [1, heads, patches, head_dim]
        let by_head = |x: Array| x.transpose_axes(&[1, 0, 2])?.expand_dims(0);
        let q = by_head(rotation.apply(&qkv.at(1, 0)?, dtype)?)?;
        let k = by_head(rotation.apply(&qkv.at(1, 1)?, dtype)?)?;
        let v = by_head(qkv.at(1, 2)?)?;
        // every patch sees every other
        let scale = (head_dim as f64).powf(-0.5) as f32;
        let mixed = scaled_dot_product_attention(&q, &k, &v, scale, Mask::None)?;
        let mixed = mixed.transpose_axes(&[0, 2, 1, 3])?.reshape(&[patches, heads * head_dim])?;
        let h = x.add(&self.proj.forward(&mixed)?)?;
        let fed = self.fc2.forward(&nn::gelu_approx(&self.fc1.forward(&self.norm2.forward(&h)?)?)?)?;
        h.add(&fed)
    }
}

impl Parameters for Block {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.norm1.parameters_under("norm1", visit);
        self.qkv.parameters_under("attn.qkv", visit);
        self.proj.parameters_under("attn.proj", visit);
        self.norm2.parameters_under("norm2", visit);
        self.fc1.parameters_under("mlp.linear_fc1", visit);
        self.fc2.parameters_under("mlp.linear_fc2", visit);
    }
}

/// The tower and the projection into the text model's width.
pub struct Vision {
    pub config: VisionConfig,
    /// `[hidden, frames, patch, patch, 3]`: the convolution's kernel, one whole patch
    patch_weight: Array,
    patch_bias: Array,
    /// `[positions, hidden]`: a square grid, row by row
    position_table: Array,
    blocks: Vec<Block>,
    merger_norm: Norm,
    merger_fc1: Linear,
    merger_fc2: Linear,
    dtype: Dtype,
}

impl Parameters for Vision {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.patch_weight.parameters_under("vision_tower.patch_embed.proj.weight", visit);
        self.patch_bias.parameters_under("vision_tower.patch_embed.proj.bias", visit);
        self.position_table.parameters_under("vision_tower.pos_embed.weight", visit);
        self.blocks.parameters_under("vision_tower.blocks", visit);
        self.merger_norm.parameters_under("vision_tower.merger.norm", visit);
        self.merger_fc1.parameters_under("vision_tower.merger.linear_fc1", visit);
        self.merger_fc2.parameters_under("vision_tower.merger.linear_fc2", visit);
    }
}

impl Vision {
    /// Builds the tower from a checkpoint, taking its arrays (`vision_tower.*`) out of `params`.
    pub fn new(config: &VisionConfig, params: &Params) -> Result<Vision> {
        let tower = params.sub("vision_tower");
        let blocks = tower.sub("blocks");
        let patch_weight = tower.take("patch_embed.proj.weight")?;
        let (p, t) = (config.patch_size, config.temporal_patch_size);
        if patch_weight.shape() != [config.hidden_size, t, p, p, 3] {
            return Err(Error::new(format!(
                "vision_tower.patch_embed.proj.weight of shape {:?}, not [{}, {t}, {p}, {p}, 3]",
                patch_weight.shape(),
                config.hidden_size
            )));
        }
        let dtype = patch_weight.dtype().ok_or_else(|| Error::new("the patch embedding has no element type"))?;
        let position_table = tower.take("pos_embed.weight")?;
        if position_table.shape() != [config.position_embeddings, config.hidden_size] {
            return Err(Error::new(format!(
                "vision_tower.pos_embed.weight of shape {:?}, not [{}, {}]",
                position_table.shape(),
                config.position_embeddings,
                config.hidden_size
            )));
        }
        Ok(Vision {
            config: config.clone(),
            patch_weight,
            patch_bias: tower.take("patch_embed.proj.bias")?,
            position_table,
            blocks: (0..config.layers).map(|i| Block::load(&blocks.sub(i))).collect::<Result<_>>()?,
            merger_norm: Norm::load(&tower.sub("merger.norm"))?,
            merger_fc1: Linear::load(&tower.sub("merger.linear_fc1"))?,
            merger_fc2: Linear::load(&tower.sub("merger.linear_fc2"))?,
            dtype,
        })
    }

    /// The embeddings of one image, `[soft tokens, out hidden]`, from its pixels: float32
    /// `[3, height, width]`, normalized, both sides multiples of the patch side times the merge
    /// side ([`super::image::prepare`] makes them).
    pub fn encode(&self, pixels: &Array) -> Result<Array> {
        let c = &self.config;
        let shape = pixels.shape();
        let (p, m) = (c.patch_size, c.merge);
        if shape.len() != 3 || shape[0] != 3 || shape[1] % (p * m) != 0 || shape[2] % (p * m) != 0 {
            return Err(Error::new(format!(
                "pixels of shape {shape:?}; the tower takes [3, h, w] in multiples of {}",
                p * m
            )));
        }
        let (rows, columns) = (shape[1] / p, shape[2] / p);
        let patches = rows * columns;
        // the patches of a merge block one after another, the blocks row by row; in a patch the
        // frame row by row, channels last, and the frame once for each the kernel reads
        let frames = pixels
            .astype(self.dtype)?
            .reshape(&[3, rows / m, m, p, columns / m, m, p])?
            .transpose_axes(&[1, 4, 2, 5, 3, 6, 0])?
            .reshape(&[patches, 1, p, p, 3])?;
        self.embed(&frames.broadcast_to(&[patches, c.temporal_patch_size, p, p, 3])?, rows, columns)
    }

    /// [`Vision::encode`] from the rows mlx-vlm's processor makes of an image
    /// ([`super::image::patch_rows`]): `[patches, 3 * frames * patch * patch]` for a grid of
    /// `rows` by `columns` patches.
    pub fn encode_rows(&self, patch_rows: &Array, rows: i32, columns: i32) -> Result<Array> {
        let c = &self.config;
        let (p, t, m) = (c.patch_size, c.temporal_patch_size, c.merge);
        if rows <= 0 || columns <= 0 || rows % m != 0 || columns % m != 0 {
            return Err(Error::new(format!("a grid of {rows} by {columns} patches, not whole merge blocks")));
        }
        if patch_rows.shape() != [rows * columns, 3 * t * p * p] {
            return Err(Error::new(format!(
                "patch rows of shape {:?}; a grid of {rows} by {columns} patches is [{}, {}]",
                patch_rows.shape(),
                rows * columns,
                3 * t * p * p
            )));
        }
        let frames = patch_rows.astype(self.dtype)?.reshape(&[rows * columns, 3, t, p, p])?.moveaxis(1, 4)?;
        self.embed(&frames, rows, columns)
    }

    /// From the patches as the convolution takes them, `[patches, frames, patch, patch, 3]` in
    /// the tower's element type and in merge-block order.
    fn embed(&self, frames: &Array, rows: i32, columns: i32) -> Result<Array> {
        let c = &self.config;
        let (p, t, m) = (c.patch_size, c.temporal_patch_size, c.merge);
        let patches = rows * columns;
        // a convolution whose stride is its kernel: one output per patch
        let embedded = conv3d(frames, &self.patch_weight, [t, p, p], [0; 3], [1; 3], 1)?
            .add(&self.patch_bias)?
            .reshape(&[patches, c.hidden_size])?;
        let mut h = embedded.add(&self.positions(rows, columns)?)?;

        // each patch's row and column, in merge-block order
        let mut ys = Vec::with_capacity(patches as usize);
        let mut xs = Vec::with_capacity(patches as usize);
        for block_row in 0..rows / m {
            for block_column in 0..columns / m {
                for y in 0..m {
                    for x in 0..m {
                        ys.push(block_row * m + y);
                        xs.push(block_column * m + x);
                    }
                }
            }
        }
        let (ys, xs) = (Array::from_i32(&ys, &[patches])?, Array::from_i32(&xs, &[patches])?);
        let rotation = Rotation::new(&ys, &xs, rows.max(columns), c.head_dim())?;
        for block in &self.blocks {
            h = block.forward(&h, &rotation, c, self.dtype)?;
        }

        // the patches of a merge block side by side
        let merged = self.merger_norm.forward(&h)?.reshape(&[patches / (m * m), c.hidden_size * m * m])?;
        self.merger_fc2.forward(&nn::gelu(&self.merger_fc1.forward(&merged)?)?)
    }

    /// The position embedding of each patch of a grid of `rows` by `columns`, `[patches, hidden]`
    /// in merge-block order: the table's grid stretched over the image's, each patch the bilinear
    /// mix of the four entries around it, with weights computed in float32 and applied in the
    /// table's element type (mlx-vlm's `fast_pos_embed_interpolate`).
    fn positions(&self, rows: i32, columns: i32) -> Result<Array> {
        let c = &self.config;
        let side = c.grid_side();
        let last = Array::scalar(side - 1)?;
        // along one axis: the entry before, the entry after, and how far toward the second
        let along = |count: i32| -> Result<(Array, Array, Array)> {
            let at = Array::linspace(0.0, (side - 1) as f64, count, true, Dtype::Float32)?;
            let floor = at.astype(Dtype::Int32)?;
            let ceil = floor.add(&Array::scalar(1i32)?)?.minimum(&last)?;
            let toward = at.sub(&floor.astype(Dtype::Float32)?)?;
            Ok((floor, ceil, toward))
        };
        let (y_floor, y_ceil, dy) = along(rows)?;
        let (x_floor, x_ceil, dx) = along(columns)?;
        let one = Array::scalar(1.0f32)?;
        let side = Array::scalar(side)?;
        let mut mixed: Option<Array> = None;
        for (y, wy) in [(&y_floor, one.sub(&dy)?), (&y_ceil, dy.clone())] {
            for (x, wx) in [(&x_floor, one.sub(&dx)?), (&x_ceil, dx.clone())] {
                let index = y.mul(&side)?.expand_dims(1)?.add(&x.expand_dims(0)?)?.reshape(&[rows * columns])?;
                let weight = wy.expand_dims(1)?.mul(&wx.expand_dims(0)?)?.reshape(&[rows * columns, 1])?;
                let part = self.position_table.take(&index, 0)?.mul(&weight.astype(self.dtype)?)?;
                mixed = Some(match mixed {
                    Some(sum) => sum.add(&part)?,
                    None => part,
                });
            }
        }
        let m = c.merge;
        mixed
            .ok_or_else(|| Error::new("no position embeddings"))?
            .reshape(&[rows / m, m, columns / m, m, c.hidden_size])?
            .transpose_axes(&[0, 2, 1, 3, 4])?
            .reshape(&[rows * columns, c.hidden_size])
    }
}

impl ImageEncoder for Vision {
    fn encode(&self, image: &PreparedImage) -> Result<Array> {
        let pixels = Array::from_f32(&image.pixels, &[3, image.height as i32, image.width as i32])?;
        Vision::encode(self, &pixels)
    }
}
