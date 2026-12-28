//! A rotation of a layer's input folded into its weights.
//!
//! Some quantized checkpoints store a layer's matrix `W` as `W R^T` for an orthonormal `R`: in
//! the rotated basis the rows have no outlying columns and quantize with less error. The layer
//! then computes `(W R^T)(R x) = W x`, so its input has to be rotated with the same `R` first.
//! [`Rotation`] is that `R` for the blockwise signed Walsh-Hadamard rotations these checkpoints use,
//! and [`Linear`](crate::Linear) and [`Embedding`](crate::Embedding) apply it when they have one.
use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};

/// `R x = H (s * x)` over blocks of the last axis: each element times its sign `s` (+1 or -1),
/// then each run of `block` elements times the normalized Hadamard matrix of that size (Sylvester's,
/// scaled by `1 / sqrt(block)`). `H` is symmetric and orthonormal, so the inverse is
/// `R^-1 y = s * (H y)`.
///
/// Computed in float32 and given back in the input's element type, as the checkpoints that use
/// it were calibrated against a float32 rotation.
///
/// A clone is another handle to the same signs.
#[derive(Clone)]
pub struct Rotation {
    block: i32,
    /// One float32 sign per element of the axis, or `None` for all +1
    signs: Option<Array>,
}

impl Rotation {
    /// The rotation over blocks of `block` elements, with `signs` (a vector of +1 and -1, one per
    /// element of the axis it rotates) or without. `block` is a power of two of at least 2; MLX
    /// also has the transform for 12, 20 and 28 times a power of two, which no checkpoint is
    /// known to use and is not accepted here. The signs are converted to float32 here; their
    /// values are not read until they are evaluated (see [`Rotation::check_signs`]).
    pub fn hadamard(block: i32, signs: Option<Array>) -> Result<Rotation> {
        if block < 2 || block & (block - 1) != 0 {
            return Err(Error::new(format!(
                "a Hadamard rotation's block is a power of two of at least 2, not {block}"
            )));
        }
        let signs = match signs {
            Some(signs) => {
                if signs.ndim() != 1 {
                    return Err(Error::new(format!(
                        "the signs of a rotation are a vector, not an array of shape {:?}",
                        signs.shape()
                    )));
                }
                Some(match signs.dtype() {
                    Some(Dtype::Float32) => signs,
                    _ => signs.astype(Dtype::Float32)?,
                })
            }
            None => None,
        };
        Ok(Rotation { block, signs })
    }

    /// The block size.
    pub fn block(&self) -> i32 {
        self.block
    }

    /// The signs, if the rotation has them.
    pub fn signs(&self) -> Option<&Array> {
        self.signs.as_ref()
    }

    /// An error unless the rotation can rotate an axis of `dims` elements: a whole number of
    /// blocks, and one sign per element.
    pub fn check(&self, dims: i32) -> Result<()> {
        if dims % self.block != 0 {
            return Err(Error::new(format!(
                "a rotation in blocks of {} cannot rotate {dims} elements, which are not a whole number of blocks",
                self.block
            )));
        }
        if let Some(signs) = &self.signs {
            if signs.shape() != [dims] {
                return Err(Error::new(format!(
                    "a rotation of {dims} elements has {} signs",
                    signs.shape().first().copied().unwrap_or(0)
                )));
            }
        }
        Ok(())
    }

    /// An error unless every sign is +1 or -1. Evaluates the signs; meant for loading.
    pub fn check_signs(&self) -> Result<()> {
        let Some(signs) = &self.signs else { return Ok(()) };
        let bad = signs.abs()?.ne(&Array::scalar(1.0f32)?)?.any(None, false)?;
        if bad.item::<bool>()? {
            return Err(Error::new("the signs of a rotation are not all +1 or -1"));
        }
        Ok(())
    }

    /// `R x`, over the last axis of `x`.
    pub fn apply(&self, x: &Array) -> Result<Array> {
        let dtype = x.dtype().ok_or_else(|| Error::new("a rotation's input has an element type MLX does not name"))?;
        let mut y = x.astype(Dtype::Float32)?;
        if let Some(signs) = &self.signs {
            y = y.mul(signs)?;
        }
        self.transform(&y)?.astype(dtype)
    }

    /// `R^-1 y`, over the last axis of `y`.
    pub fn invert(&self, y: &Array) -> Result<Array> {
        let dtype = y.dtype().ok_or_else(|| Error::new("a rotation's input has an element type MLX does not name"))?;
        let mut x = self.transform(&y.astype(Dtype::Float32)?)?;
        if let Some(signs) = &self.signs {
            x = x.mul(signs)?;
        }
        x.astype(dtype)
    }

    /// `H` over blocks of the last axis of a float32 array.
    fn transform(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        let dims = *shape.last().ok_or_else(|| Error::new("a rotation's input has no axis to rotate"))?;
        if dims % self.block != 0 {
            return Err(Error::new(format!(
                "a rotation in blocks of {} cannot rotate an axis of {dims} elements",
                self.block
            )));
        }
        // nothing to rotate, as a step's empty part has (MLX's transform refuses an empty array)
        if shape.contains(&0) {
            return Ok(x.clone());
        }
        let mut blocks = shape.clone();
        *blocks.last_mut().expect("the shape has an axis") = dims / self.block;
        blocks.push(self.block);
        let scale = 1.0 / (self.block as f32).sqrt();
        x.reshape(&blocks)?.hadamard_transform(Some(scale))?.reshape(&shape)
    }
}
