//! The two layers whose weights a checkpoint stores either plain or quantized.
//!
//! [`Linear`] and [`Embedding`] read whichever form is in the checkpoint, so one model definition
//! serves a full-precision checkpoint and its quantized conversions. They follow `Linear`,
//! `QuantizedLinear`, `Embedding` and `QuantizedEmbedding` of MLX's `mlx.nn`
//! (`python/mlx/nn/layers/linear.py`, `embedding.py` and `quantized.py`, version 0.32.5; MIT
//! license, Copyright Apple Inc., https://github.com/ml-explore/mlx), without the parts that
//! serve training.
use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::params::{Parameters, Params};
use crate::quant::{dequantize, quantized_matmul, Quantization};

/// What a quantized matrix has besides its packed elements.
pub(crate) struct Packing {
    pub(crate) scales: Array,
    /// The affine scheme has them, the float formats do not
    pub(crate) biases: Option<Array>,
    pub(crate) scheme: Quantization,
}

/// A matrix of one row per output feature, plain or packed; or a stack of them, one per expert.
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
        let wrong = |why: String| Error::new(format!("{what} is not packed as {scheme:?}: {why}"));
        if weight.dtype() != Some(Dtype::Uint32) {
            return Err(wrong(format!("its weight has elements of {:?}, not packed uint32", weight.dtype())));
        }
        let affine = matches!(scheme, Quantization::Affine { .. });
        // only the affine scheme keeps its scales as floats; the float formats keep one byte each
        let bytes = scales.dtype() == Some(Dtype::Uint8);
        if affine == bytes {
            return Err(wrong(format!("its scales have elements of {:?}", scales.dtype())));
        }
        if affine != biases.is_some() {
            return Err(wrong(String::from(if affine { "it has no biases" } else { "it has biases" })));
        }
        // Both arrays say how many elements a row has. A config entry that is missing or wrong
        // for this layer shows here, unless it is wrong by the same factor in both numbers.
        let (packed, groups) = (last(&weight), last(&scales));
        if packed * 32 != groups * scheme.group_size() as i64 * scheme.bits() as i64 {
            return Err(wrong(format!(
                "a weight of shape {:?} and scales of shape {:?} do not have rows of the same length under it; \
                 does config.json give this layer's group size and bits?",
                weight.shape(),
                scales.shape()
            )));
        }
        Ok(Matrix { weight, packing: Some(Packing { scales, biases, scheme }) })
    }

    /// The matrix of the subtree `params`: `weight`, and when there is a `scales` array the
    /// packing the config declares for this path.
    pub(crate) fn load(params: &Params) -> Result<Matrix> {
        let weight = params.take("weight")?;
        let Some(scales) = params.take_optional("scales") else {
            return Ok(Matrix { weight, packing: None });
        };
        let what = params.path();
        let scheme = params.quantization()?.ok_or_else(|| {
            Error::new(format!("{what} has scales, so it is quantized, but no quantization was declared for it"))
        })?;
        Matrix::packed(weight, scales, params.take_optional("biases"), scheme, what)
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

    pub(crate) fn scheme(&self) -> Option<Quantization> {
        self.packing.as_ref().map(|p| p.scheme)
    }
}

/// The length of the last axis; 0 for an array without axes.
fn last(array: &Array) -> i64 {
    array.shape().last().map_or(0, |&n| n as i64)
}

impl Parameters for Matrix {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        visit("weight", &self.weight);
        if let Some(packing) = &self.packing {
            visit("scales", &packing.scales);
            if let Some(biases) = &packing.biases {
                visit("biases", biases);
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
pub struct Linear {
    matrix: Matrix,
    bias: Option<Array>,
}

impl Linear {
    /// A layer with a plain matrix of shape `[outputs, inputs]`.
    pub fn new(weight: Array, bias: Option<Array>) -> Linear {
        Linear { matrix: Matrix { weight, packing: None }, bias }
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
        Ok(Linear { matrix: Matrix::packed(weight, scales, biases, scheme, "the layer")?, bias })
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
    pub fn load(params: &Params) -> Result<Linear> {
        Ok(Linear { matrix: Matrix::load(params)?, bias: params.take_optional("bias") })
    }

    /// `x @ W^T + b` for `x` of shape `[..., inputs]`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let product = self.matrix.apply(x)?;
        match &self.bias {
            Some(bias) => product.add(bias),
            None => Ok(product),
        }
    }

    /// How the matrix is packed; `None` for a plain one.
    pub fn quantization(&self) -> Option<Quantization> {
        self.matrix.scheme()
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
}

impl Embedding {
    /// A plain table of shape `[tokens, features]`.
    pub fn new(weight: Array) -> Embedding {
        Embedding { matrix: Matrix { weight, packing: None } }
    }

    /// A quantized table, from what [`quantize`](crate::quantize) returns.
    pub fn quantized(weight: Array, scales: Array, biases: Option<Array>, scheme: Quantization) -> Result<Embedding> {
        Ok(Embedding { matrix: Matrix::packed(weight, scales, biases, scheme, "the table")? })
    }

    /// Takes the table out of its subtree of a checkpoint. Quantized or not is decided and
    /// checked as in [`Linear::load`].
    pub fn load(params: &Params) -> Result<Embedding> {
        Ok(Embedding { matrix: Matrix::load(params)? })
    }

    /// The rows for the token ids `ids`: the shape of `ids` with the features as a last axis. A
    /// quantized table unpacks the rows it is asked for and no others.
    pub fn rows(&self, ids: &Array) -> Result<Array> {
        self.matrix.rows(ids)
    }

    /// The table used as the matrix of a linear layer, `x @ W^T`: scores over the tokens from
    /// features. For a model whose output head shares its weights with the input embedding.
    pub fn as_linear(&self, x: &Array) -> Result<Array> {
        self.matrix.apply(x)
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
