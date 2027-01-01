//! The two layers whose weights a checkpoint stores either plain or quantized.
//!
//! [`Linear`] and [`Embedding`] read whichever form is in the checkpoint, so one model definition
//! serves a full-precision checkpoint and its quantized conversions. They follow `Linear`,
//! `QuantizedLinear`, `Embedding` and `QuantizedEmbedding` of MLX's `mlx.nn`
//! (`python/mlx/nn/layers/linear.py`, `embedding.py` and `quantized.py`, version 0.32.5; MIT
//! license, Copyright Apple Inc., https://github.com/ml-explore/mlx), without the parts that
//! serve training.
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::params::{Parameters, Params};
use crate::quant::{dequantize, pack_ternary, quantized_matmul, Quantization};
use crate::rotation::Rotation;

/// What a quantized matrix has besides its packed elements.
#[derive(Clone)]
pub(crate) struct Packing {
    pub(crate) scales: Array,
    /// The affine scheme has them, the float formats do not
    pub(crate) biases: Option<Array>,
    /// One scale for each matrix of a stack packed as nvfp4, when the stack was packed with them
    pub(crate) global_scale: Option<Array>,
    pub(crate) scheme: Quantization,
}

/// A matrix of one row per output feature, plain or packed; or a stack of them, one per expert.
#[derive(Clone)]
pub(crate) struct Matrix {
    pub(crate) weight: Array,
    pub(crate) packing: Option<Packing>,
}

impl Matrix {
    /// A packed matrix, after checking that the three arrays can be what `scheme` says they are.
    /// `what` names the layer in errors.
    pub(crate) fn packed(
        weight: Array,
        scales: Array,
        biases: Option<Array>,
        scheme: Quantization,
        what: &str,
    ) -> Result<Matrix> {
        let shape = |array: &Array| array.shape().iter().map(|&n| n as i64).collect::<Vec<_>>();
        let fault =
            scheme.fault((weight.dtype(), &shape(&weight)), (scales.dtype(), &shape(&scales)), biases.is_some());
        if let Some(why) = fault {
            return Err(Error::new(format!("{what} is not packed as {scheme:?}: {why}")));
        }
        Ok(Matrix { weight, packing: Some(Packing { scales, biases, global_scale: None, scheme }) })
    }

    /// The packed stack with the scale each of its matrices was packed with, beside the scales
    /// of its groups: one float32 element per matrix. Only a stack packed as nvfp4 has them.
    pub(crate) fn with_global_scale(mut self, scale: Array, what: &str) -> Result<Matrix> {
        let wrong = |why: String| Error::new(format!("the global scale of {what}: {why}"));
        let shape = self.weight.shape();
        let Some(packing) = self.packing.as_mut() else {
            return Err(wrong(String::from("the matrices are not packed")));
        };
        if packing.scheme != Quantization::Nvfp4 {
            return Err(wrong(format!("only Nvfp4 has one, and the matrices are packed as {:?}", packing.scheme)));
        }
        if shape.len() < 3 {
            return Err(wrong(format!("it is read for a stack of experts only, and the weight has shape {shape:?}")));
        }
        if scale.dtype() != Some(Dtype::Float32) || scale.shape() != shape[..shape.len() - 2] {
            return Err(wrong(format!(
                "it has shape {:?} and elements of {:?}, not one float32 for each matrix of a weight of shape {shape:?}",
                scale.shape(),
                scale.dtype()
            )));
        }
        packing.global_scale = Some(scale);
        Ok(self)
    }

    /// The matrix of the subtree `params`: `weight`, and when there is a `scales` array the
    /// packing the config declares for this path.
    pub(crate) fn load(params: &Params) -> Result<Matrix> {
        let weight = params.take("weight")?;
        let Some(scales) = params.take_optional("scales") else {
            // the largest groups first: the fewest scales
            if params.packs_ternary() && weight.ndim() == 2 && params.may_be_ternary("weight")? {
                if let Some((packed, scales, biases, scheme)) = pack_ternary(&weight, &[128, 64, 32])? {
                    return Ok(Matrix {
                        weight: packed,
                        packing: Some(Packing { scales, biases: Some(biases), global_scale: None, scheme }),
                    });
                }
            }
            return Ok(Matrix { weight, packing: None });
        };
        let what = params.path();
        let declared = params.declared()?.ok_or_else(|| {
            Error::new(format!("{what} has scales, so it is quantized, but no quantization was declared for it"))
        })?;
        let matrix = Matrix::packed(weight, scales, params.take_optional("biases"), declared.scheme, what)?;
        // as with the scales, the checkpoint says whether there is one; a config that declares
        // one the checkpoint does not have is an error
        match params.take_optional("global_scale") {
            Some(scale) => matrix.with_global_scale(scale, what),
            None if declared.global_scale => Err(Error::new(format!(
                "config.json declares a global_scale for {what}, and the checkpoint has no {what}.global_scale"
            ))),
            None => Ok(matrix),
        }
    }

    /// `x @ W^T`
    fn apply(&self, x: &Array) -> Result<Array> {
        match &self.packing {
            Some(p) => quantized_matmul(x, &self.weight, &p.scales, p.biases.as_ref(), true, p.scheme),
            None => x.matmul(&self.weight.transpose()?),
        }
    }

    /// The rows picked by `ids`, unpacked.
    fn rows(&self, ids: &Array) -> Result<Array> {
        let Some(p) = &self.packing else {
            return self.weight.take(ids, 0);
        };
        let biases = match &p.biases {
            Some(biases) => Some(biases.take(ids, 0)?),
            None => None,
        };
        dequantize(&self.weight.take(ids, 0)?, &p.scales.take(ids, 0)?, biases.as_ref(), p.scheme)
    }

    /// The matrix of the rows `rows` alone, packed as this one is.
    fn outputs(&self, rows: &Array) -> Result<Matrix> {
        let packing = match &self.packing {
            Some(p) => Some(Packing {
                scales: p.scales.take(rows, 0)?,
                biases: p.biases.as_ref().map(|biases| biases.take(rows, 0)).transpose()?,
                global_scale: p.global_scale.clone(),
                scheme: p.scheme,
            }),
            None => None,
        };
        Ok(Matrix { weight: self.weight.take(rows, 0)?, packing })
    }

    pub(crate) fn scheme(&self) -> Option<Quantization> {
        self.packing.as_ref().map(|p| p.scheme)
    }
}

impl Parameters for Matrix {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        visit("weight", &self.weight);
        if let Some(packing) = &self.packing {
            visit("scales", &packing.scales);
            if let Some(biases) = &packing.biases {
                visit("biases", biases);
            }
            if let Some(scale) = &packing.global_scale {
                visit("global_scale", scale);
            }
        }
    }
}

/// A linear layer, `x @ W^T + b`, whose matrix is plain or quantized as the checkpoint has it.
///
/// In a checkpoint the layer is `weight` (one row per output feature) and, if it has a bias
/// vector, `bias`. A quantized layer has packed elements in `weight` and with them `scales` and,
/// for the affine scheme, `biases`: the scale and bias of each group of elements, not to be
/// confused with `bias`.
///
/// A clone is another handle to the same arrays.
#[derive(Clone)]
pub struct Linear {
    matrix: Matrix,
    bias: Option<Array>,
    /// The rotation folded into the matrix, applied to the input first
    rotation: Option<Rotation>,
    /// Where in its checkpoint the layer is, for [`observe_inputs`]; none for a layer made from
    /// arrays and not named ([`Linear::at`])
    path: Option<Arc<str>>,
}

/// What [`observe_inputs`] is given: called with a layer's path in its checkpoint and the input
/// of one product, `[..., inputs]`, not evaluated. An error it returns is the product's.
pub type InputObserver = Box<dyn FnMut(&str, &Array) -> Result<()>>;

/// How many threads have an observer: all a product reads when none has.
static OBSERVERS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static OBSERVER: RefCell<Option<InputObserver>> = const { RefCell::new(None) };
}

/// Has every linear layer that knows its path ([`Linear::load`], [`Linear::at`]) call `observer`
/// with the path and its input each time it multiplies on this thread, until another call
/// replaces it or ends it with `None`; the observer before is returned. This is for a quantizer that weighs a
/// layer's weights by what they are multiplied with: it runs a model over text and collects the
/// inputs of the layers it will quantize.
///
/// Seen are the products a layer computes itself ([`Linear::forward`]). A kernel that is handed a
/// layer's arrays ([`Linear::packed`], [`Linear::plain`]) multiplies without the layer, so a
/// model is to be run with such kernels off, and what was seen checked against what was
/// expected. A thread has one observer, and a product computed on another thread is not its
/// to see. A product the observer itself computes is not observed.
pub fn observe_inputs(observer: Option<InputObserver>) -> Option<InputObserver> {
    OBSERVER.with(|held| {
        let before = std::mem::replace(&mut *held.borrow_mut(), observer);
        match (before.is_some(), held.borrow().is_some()) {
            (false, true) => OBSERVERS.fetch_add(1, Ordering::Relaxed),
            (true, false) => OBSERVERS.fetch_sub(1, Ordering::Relaxed),
            _ => 0,
        };
        before
    })
}

impl Linear {
    /// A layer with a plain matrix of shape `[outputs, inputs]`.
    pub fn new(weight: Array, bias: Option<Array>) -> Linear {
        Linear { matrix: Matrix { weight, packing: None }, bias, rotation: None, path: None }
    }

    /// A layer with a quantized matrix, from what [`quantize`](crate::quantize) returns. An error
    /// if the arrays cannot be what `scheme` says: see [`Linear::load`].
    pub fn quantized(
        weight: Array,
        scales: Array,
        biases: Option<Array>,
        bias: Option<Array>,
        scheme: Quantization,
    ) -> Result<Linear> {
        Ok(Linear {
            matrix: Matrix::packed(weight, scales, biases, scheme, "the layer")?,
            bias,
            rotation: None,
            path: None,
        })
    }

    /// Takes the layer out of its subtree of a checkpoint: `weight`, `bias` if there is one, and
    /// `scales` and `biases` if the layer is quantized.
    ///
    /// The layer is quantized when the checkpoint has `scales` for it. How it is packed is what
    /// the checkpoint's [`QuantizationConfig`](crate::QuantizationConfig) declares for the
    /// subtree's path. The arrays are checked against that: the element types, whether there are
    /// biases, and that the packed weight and the scales agree on the length of a row. A layer
    /// packed with other numbers than the config gives for it is an error here in most cases, not
    /// a wrong result later. Not caught: a group size and a bit width that are both off by the
    /// same factor (4 bits in groups of 64 read as 8 bits in groups of 32), which no shape shows.
    ///
    /// A layer the checkpoint declares rotated ([`Params::with_rotation`]) has its rotation's
    /// `signs` in the subtree too, and gets the rotation ([`Linear::with_rotation`]). A plain
    /// matrix of ternary groups is packed when the checkpoint asks for it
    /// ([`Params::with_ternary_packing`]).
    pub fn load(params: &Params) -> Result<Linear> {
        let layer = Linear {
            matrix: Matrix::load(params)?,
            bias: params.take_optional("bias"),
            rotation: None,
            path: Some(params.path().into()),
        };
        match load_rotation(params)? {
            Some(rotation) => layer.with_rotation(rotation),
            None => Ok(layer),
        }
    }

    /// The layer as the one at `path` of its checkpoint, for a layer made from arrays: what
    /// [`observe_inputs`] names it by. [`Linear::load`] names a layer itself.
    pub fn at(mut self, path: &str) -> Linear {
        self.path = Some(path.into());
        self
    }

    /// The layer with `rotation` folded into its matrix: the matrix is `W R^T` for the layer's
    /// `W`, and `R` is applied to the input before it is multiplied. An error if the rotation
    /// does not fit the layer's inputs.
    pub fn with_rotation(mut self, rotation: Rotation) -> Result<Linear> {
        rotation.check(self.dims()?.1)?;
        self.rotation = Some(rotation);
        Ok(self)
    }

    /// The rotation folded into the matrix, if there is one.
    pub fn rotation(&self) -> Option<&Rotation> {
        self.rotation.as_ref()
    }

    /// `x @ W^T + b` for `x` of shape `[..., inputs]`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let product = self.product(x)?;
        match &self.bias {
            Some(bias) => product.add(bias),
            None => Ok(product),
        }
    }

    /// The layer of some of this layer's outputs: output `i` of the result is output `rows[i]`
    /// of this one (`rows` is an array of indices of one axis). A packed matrix stays packed:
    /// the rows are taken from its packed elements and from the scales and biases of their
    /// groups, nothing is unpacked. The arrays of the result are not evaluated.
    ///
    /// For an output layer of which only some outputs are wanted, such as the scores of a few
    /// tokens of a vocabulary.
    pub fn outputs(&self, rows: &Array) -> Result<Linear> {
        let bias = self.bias.as_ref().map(|bias| bias.take(rows, 0)).transpose()?;
        // some of a layer's outputs are not the layer: its inputs are not observed
        Ok(Linear { matrix: self.matrix.outputs(rows)?, bias, rotation: self.rotation.clone(), path: None })
    }

    /// The arrays of a packed matrix as the checkpoint has them: the weight, the scales of its
    /// groups and their biases (the affine scheme has them), for a kernel that reads them
    /// itself. `None` for a plain one, and for a layer with a rotation, which such a kernel would
    /// leave out.
    pub fn packed(&self) -> Option<(&Array, &Array, Option<&Array>)> {
        if self.rotation.is_some() {
            return None;
        }
        self.matrix.packing.as_ref().map(|p| (&self.matrix.weight, &p.scales, p.biases.as_ref()))
    }

    /// How the matrix is packed; `None` for a plain one.
    pub fn quantization(&self) -> Option<Quantization> {
        self.matrix.scheme()
    }

    /// The matrix of a layer that is not packed and has no bias vector, `[outputs, inputs]`,
    /// for a kernel that reads it itself. `None` for any other layer, a rotated one included.
    pub fn plain(&self) -> Option<&Array> {
        match (&self.matrix.packing, &self.bias, &self.rotation) {
            (None, None, None) => Some(&self.matrix.weight),
            _ => None,
        }
    }

    /// `x @ W^T`, without the bias.
    pub(crate) fn product(&self, x: &Array) -> Result<Array> {
        if OBSERVERS.load(Ordering::Relaxed) > 0 {
            if let Some(path) = &self.path {
                OBSERVER.with(|held| match held.try_borrow_mut().as_deref_mut() {
                    Ok(Some(observer)) => observer(path, x),
                    // no observer on this thread, or this product is the observer's own
                    _ => Ok(()),
                })?;
            }
        }
        match &self.rotation {
            Some(rotation) => self.matrix.apply(&rotation.apply(x)?),
            None => self.matrix.apply(x),
        }
    }

    pub(crate) fn bias(&self) -> Option<&Array> {
        self.bias.as_ref()
    }

    /// The outputs and the inputs of the layer.
    pub(crate) fn dims(&self) -> Result<(i32, i32)> {
        let shape = self.matrix.weight.shape();
        let [outputs, stored] = shape[..] else {
            return Err(Error::new(format!("a linear layer's weight has shape {shape:?}, not [outputs, inputs]")));
        };
        Ok((outputs, self.matrix.scheme().map_or(stored, |scheme| stored * 32 / scheme.bits())))
    }

    /// The matrix `[outputs, inputs]`, unpacked if it is quantized, and in the input's own basis
    /// if a rotation is folded into it (`W = (W R^T) R`).
    pub(crate) fn plain_weight(&self) -> Result<Array> {
        let stored = match &self.matrix.packing {
            Some(p) => dequantize(&self.matrix.weight, &p.scales, p.biases.as_ref(), p.scheme)?,
            None => self.matrix.weight.clone(),
        };
        match &self.rotation {
            // a row of the stored matrix times R is R^-1 of it as a column: R = H S, H symmetric
            Some(rotation) => rotation.invert(&stored),
            None => Ok(stored),
        }
    }
}

impl Parameters for Linear {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.matrix.parameters(visit);
        if let Some(bias) = &self.bias {
            visit("bias", bias);
        }
    }
}

/// An embedding table, one row per token, plain or quantized as the checkpoint has it.
///
/// In a checkpoint it is `weight`, and for a quantized table `scales` and `biases` as for
/// [`Linear`].
pub struct Embedding {
    matrix: Matrix,
    /// The rotation folded into the table's features
    rotation: Option<Rotation>,
}

impl Embedding {
    /// A plain table of shape `[tokens, features]`.
    pub fn new(weight: Array) -> Embedding {
        Embedding { matrix: Matrix { weight, packing: None }, rotation: None }
    }

    /// A quantized table, from what [`quantize`](crate::quantize) returns.
    pub fn quantized(weight: Array, scales: Array, biases: Option<Array>, scheme: Quantization) -> Result<Embedding> {
        Ok(Embedding { matrix: Matrix::packed(weight, scales, biases, scheme, "the table")?, rotation: None })
    }

    /// Takes the table out of its subtree of a checkpoint. Quantized or not is decided and
    /// checked as in [`Linear::load`], and so is a rotation.
    pub fn load(params: &Params) -> Result<Embedding> {
        let table = Embedding { matrix: Matrix::load(params)?, rotation: None };
        match load_rotation(params)? {
            Some(rotation) => table.with_rotation(rotation),
            None => Ok(table),
        }
    }

    /// The table with `rotation` folded into its features: each stored row is `R e` for the
    /// token's embedding `e`. [`Embedding::rows`] rotates the rows back, and
    /// [`Embedding::as_linear`] rotates its input, so that both give what the plain table would.
    pub fn with_rotation(mut self, rotation: Rotation) -> Result<Embedding> {
        let shape = self.matrix.weight.shape();
        let stored = *shape.last().ok_or_else(|| Error::new("an embedding table has no axis of features"))?;
        rotation.check(self.matrix.scheme().map_or(stored, |scheme| stored * 32 / scheme.bits()))?;
        self.rotation = Some(rotation);
        Ok(self)
    }

    /// The rotation folded into the table, if there is one.
    pub fn rotation(&self) -> Option<&Rotation> {
        self.rotation.as_ref()
    }

    /// The rows for the token ids `ids`: the shape of `ids` with the features as a last axis. A
    /// quantized table unpacks the rows it is asked for and no others.
    pub fn rows(&self, ids: &Array) -> Result<Array> {
        let rows = self.matrix.rows(ids)?;
        match &self.rotation {
            Some(rotation) => rotation.invert(&rows),
            None => Ok(rows),
        }
    }

    /// The table used as the matrix of a linear layer, `x @ W^T`: scores over the tokens from
    /// features. For a model whose output head shares its weights with the input embedding.
    pub fn as_linear(&self, x: &Array) -> Result<Array> {
        match &self.rotation {
            Some(rotation) => self.matrix.apply(&rotation.apply(x)?),
            None => self.matrix.apply(x),
        }
    }

    /// How the table is packed; `None` for a plain one.
    pub fn quantization(&self) -> Option<Quantization> {
        self.matrix.scheme()
    }
}

impl Parameters for Embedding {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.matrix.parameters(visit);
    }
}

/// The rotation the checkpoint declares for the layer at `params`'s path, with the `signs` of its
/// subtree if there are any.
fn load_rotation(params: &Params) -> Result<Option<Rotation>> {
    let Some(block) = params.declared_rotation() else { return Ok(None) };
    let rotation = Rotation::hadamard(block, params.take_optional("signs"))
        .map_err(|e| Error::new(format!("the rotation of {}: {}", params.path(), e.message())))?;
    Ok(Some(rotation))
}
