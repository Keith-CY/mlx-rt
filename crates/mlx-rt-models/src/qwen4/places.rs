//! The rotary encoding of the attention layers, on the three axes the model places an image's
//! tokens by.
//!
//! A token has a place on each of three axes ([`mlx_rt::serve::Placement`]): for a token of text
//! the same number on all three, for a token of an image where the image is in the prompt, then
//! that plus its row, then that plus its column. The encoding turns pairs of a head's features,
//! pair `i` by `place * base^(-i / pairs)`; which axis's place a pair takes goes by turns, as
//! `mrope_section` of the configuration says: with sections `[t, h, w]`, pairs 1, 4, 7, ... up to
//! `3 * h` take the row, pairs 2, 5, 8, ... up to `3 * w` the column, and the others the first
//! axis (transformers' `apply_interleaved_mrope`, which mlx-vlm 0.7.4 follows in
//! `mlx_vlm/models/rope_utils.py`).
//!
//! Tokens with one place on all axes go through MLX's rotary kernel, which is what a prompt
//! without images computes. A step with an image's tokens in it is turned here, by the kernel's
//! arithmetic: the angles in float32, their sines and cosines rounded to the element type.
use mlx_rt::fast::{rope_dynamic, Frequencies};
use mlx_rt::{concatenate, Array, Dtype, Error, Result};

pub struct Rotary {
    /// The features of a head the encoding turns, the first of it
    dims: i32,
    base: f32,
    /// For each pair, the axis whose place it takes, int32 `[pairs]`
    axis: Array,
    /// For each pair, the radians it turns per place, float32 `[pairs]`
    rate: Array,
}

impl Rotary {
    /// `sections` is the configuration's `mrope_section`, whose sum is the pairs of `dims`
    /// features; `None` for a model that places every token by one number.
    pub fn new(dims: i32, base: f32, sections: Option<[i32; 3]>) -> Result<Rotary> {
        let pairs = dims / 2;
        let sections = sections.unwrap_or([pairs, 0, 0]);
        if dims % 2 != 0 || sections.iter().sum::<i32>() != pairs {
            return Err(Error::new(format!("rotary sections {sections:?} for {dims} features")));
        }
        let axis: Vec<i32> = (0..pairs)
            .map(|pair| match pair % 3 {
                1 if pair < sections[1] * 3 => 1,
                2 if pair < sections[2] * 3 => 2,
                _ => 0,
            })
            .collect();
        // as MLX's kernel has them: exp(-pair * ln(base) / pairs), in float32
        let rate = Array::arange(0.0, -(pairs as f64), -1.0, Dtype::Float32)?
            .mul(&Array::scalar((base.ln() / pairs as f32) as f32)?)?
            .exp()?;
        Ok(Rotary { dims, base, axis: Array::from_i32(&axis, &[pairs])?, rate })
    }

    /// `x`, `[rows, heads, features]`, with every row turned by its own place: `places` is int32
    /// `[rows]`, a place counting `step` in the encoding, and `axes`, int32 `[rows, 3]`, the
    /// places on each axis where some row has more than one (`step` is then 1).
    pub fn turn(&self, x: &Array, places: &Array, axes: Option<&Array>, step: f32) -> Result<Array> {
        let shape = x.shape();
        let Some(axes) = axes else {
            let rows = rope_dynamic(
                &x.reshape(&[shape[0], shape[1], 1, shape[2]])?,
                self.dims,
                false,
                Frequencies::Base(self.base),
                step,
                places,
            )?;
            return rows.reshape(&shape);
        };
        if step != 1.0 {
            return Err(Error::new("places on several axes that count more than one each"));
        }
        let dtype = x.dtype().ok_or_else(|| Error::new("a rotary encoding of an array without an element type"))?;
        let half = self.dims / 2;
        // [rows, 1, pairs]: each pair's angle from the place on its axis
        let angles = axes.astype(Dtype::Float32)?.take(&self.axis, 1)?.mul(&self.rate)?.expand_dims(1)?;
        // the sines and cosines rounded to the element type and multiplied in it, as the kernel does
        let (cos, sin) = (angles.cos()?.astype(dtype)?, angles.sin()?.astype(dtype)?);
        let first = x.slice_axis(-1, 0, half, 1)?;
        let second = x.slice_axis(-1, half, self.dims, 1)?;
        let turned_first = first.mul(&cos)?.sub(&second.mul(&sin)?)?;
        let turned_second = first.mul(&sin)?.add(&second.mul(&cos)?)?;
        match shape[2] > self.dims {
            true => concatenate(&[&turned_first, &turned_second, &x.slice_axis(-1, self.dims, shape[2], 1)?], -1),
            false => concatenate(&[&turned_first, &turned_second], -1),
        }
    }
}
