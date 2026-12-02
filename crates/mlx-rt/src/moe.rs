//! What a sparse mixture-of-experts layer needs besides its router: picking the experts of each
//! token, the experts' products for the picked experts only, and putting the results back in
//! token order. All of it on the GPU, without a loop over experts on the host.
//!
//! After `SwitchLinear`, `SwitchGLU` and the routers of mlx-lm 0.32.2 (`mlx_lm/models/
//! switch_layers.py`, `qwen3_moe.py`; MIT license, Copyright Apple Inc.,
//! https://github.com/ml-explore/mlx-lm). The router itself (softmax or sigmoid over the router's
//! logits, bias terms, shared experts, group-limited routing) is each architecture's own and a few
//! lines over these.
//!
//! A layer with gated experts, as mlx-lm's `SwitchGLU` computes it:
//!
//! ```no_run
//! # use mlx_rt::moe::{sort_by_expert, top_k_route, SwitchLinear};
//! # use mlx_rt::{Array, Result};
//! # fn layer(x: &Array, logits: &Array, gate: &SwitchLinear, up: &SwitchLinear, down: &SwitchLinear) -> Result<Array> {
//! // x: [tokens, features]; the router's logits over the experts: [tokens, experts]
//! let route = top_k_route(&logits.softmax(-1)?, 8, true)?;
//! let x = x.expand_dims(-2)?.expand_dims(-3)?; // [tokens, 1, 1, features]
//! let y = if route.experts.len() >= 64 {
//!     // many tokens, as in a prompt: sorted by expert, each expert's weights are read once
//!     let sorted = sort_by_expert(&route.experts)?;
//!     let rows = sorted.rows(&x)?;
//!     let h = up.forward(&rows, &sorted.experts, true)?;
//!     let g = gate.forward(&rows, &sorted.experts, true)?;
//!     let h = g.mul(&g.sigmoid()?)?.mul(&h)?;
//!     sorted.unsort(&down.forward(&h, &sorted.experts, true)?)?
//! } else {
//!     let h = up.forward(&x, &route.experts, false)?;
//!     let g = gate.forward(&x, &route.experts, false)?;
//!     let h = g.mul(&g.sigmoid()?)?.mul(&h)?;
//!     down.forward(&h, &route.experts, false)?
//! }; // [tokens, k, 1, features]
//! // weighted by the routing weights and summed over the experts of each token
//! y.squeeze_axes(&[-2])?.mul(&route.weights.expand_dims(-1)?)?.sum(Some(-2), false)
//! # }
//! ```
use crate::array::Array;
use crate::error::{Error, Result};
use crate::layers::Matrix;
use crate::ops::gather_mm;
use crate::params::{Parameters, Params};
use crate::quant::{gather_qmm, Quantization};

/// The experts picked for each token, and their weights.
#[derive(Debug)]
pub struct Routing {
    /// `[..., k]`, uint32: the experts of each token, in no particular order
    pub experts: Array,
    /// `[..., k]`: the scores of those experts, as given or normalised to sum to one
    pub weights: Array,
}

/// The `k` experts of highest score for each token, from `scores` of shape `[..., experts]` (a
/// router's probabilities, after its softmax or sigmoid), found with a partition rather than a full
/// sort. With `normalize` their weights are divided by their sum.
pub fn top_k_route(scores: &Array, k: i32, normalize: bool) -> Result<Routing> {
    let count = *scores.shape().last().ok_or_else(|| Error::new("top_k_route: scores without an axis"))?;
    if k < 1 || k > count {
        return Err(Error::new(format!("top_k_route: {k} experts of {count}")));
    }
    let experts = scores.argpartition(-k, -1)?.slice_axis(-1, count - k, count, 1)?;
    let mut weights = scores.take_along_axis(&experts, -1)?;
    if normalize {
        weights = weights.div(&weights.sum(Some(-1), true)?)?;
    }
    Ok(Routing { experts, weights })
}

/// The (token, expert) pairs of a routing in the order of their experts, as mlx-lm sorts them
/// when a call has many tokens (a prompt chunk): with the pairs of each expert next to each other,
/// [`gather_mm`] and [`gather_qmm`] with `sorted_indices` read each expert's weights once. For a
/// decode step it is not worth it.
#[derive(Debug)]
pub struct Sorted {
    /// `[pairs]`, uint32: the position of each sorted pair among the flattened pairs
    pub order: Array,
    /// `[pairs]`, uint32: where each original pair went
    pub inverse: Array,
    /// `[pairs]`, uint32: the expert of each sorted pair, ascending
    pub experts: Array,
    /// The shape of the experts array that was sorted
    shape: Vec<i32>,
}

/// Sorts the pairs of `experts`, `[..., k]` as [`top_k_route`] gives it, by expert.
pub fn sort_by_expert(experts: &Array) -> Result<Sorted> {
    let shape = experts.shape();
    if shape.is_empty() {
        return Err(Error::new("sort_by_expert: experts without an axis"));
    }
    let flat = experts.reshape(&[-1])?;
    let order = flat.argsort(0)?;
    let inverse = order.argsort(0)?;
    let experts = flat.take(&order, 0)?;
    Ok(Sorted { order, inverse, experts, shape })
}

impl Sorted {
    /// The row of `x` for each sorted pair: `x` is `[..., 1, 1, features]` with the leading axes of
    /// the experts array without its last, and the result `[pairs, 1, features]`.
    pub fn rows(&self, x: &Array) -> Result<Array> {
        let per_token = Array::scalar(*self.shape.last().unwrap_or(&1) as u32)?;
        x.flatten(0, -3)?.take(&self.order.floor_divide(&per_token)?, 0)
    }

    /// Results of the sorted pairs, `[pairs, ...]`, back in the order and shape of the experts
    /// array: `[..., k, ...]`.
    pub fn unsort(&self, y: &Array) -> Result<Array> {
        y.take(&self.inverse, 0)?.unflatten(0, &self.shape)
    }
}

/// A stack of linear layers, one per expert, applied to each token with the experts it was routed
/// to: what [`Linear`](crate::Linear) is to a dense layer. The matrices are `[experts, outputs,
/// inputs]`, plain or quantized as the checkpoint has them, with an optional bias
/// `[experts, outputs]`.
pub struct SwitchLinear {
    matrix: Matrix,
    bias: Option<Array>,
}

impl SwitchLinear {
    /// Plain matrices of shape `[experts, outputs, inputs]`.
    pub fn new(weight: Array, bias: Option<Array>) -> SwitchLinear {
        SwitchLinear { matrix: Matrix { weight, packing: None }, bias }
    }

    /// Quantized matrices, from what [`quantize`](crate::quantize) returns for an array of shape
    /// `[experts, outputs, inputs]`.
    pub fn quantized(
        weight: Array,
        scales: Array,
        biases: Option<Array>,
        bias: Option<Array>,
        scheme: Quantization,
    ) -> Result<SwitchLinear> {
        Ok(SwitchLinear { matrix: Matrix::packed(weight, scales, biases, scheme, "the experts")?, bias })
    }

    /// Takes the layer out of its subtree of a checkpoint: `weight`, `bias` if there is one, and
    /// `scales` and `biases` if it is quantized, packed as the checkpoint's
    /// [`QuantizationConfig`](crate::QuantizationConfig) declares for the path and checked as
    /// [`Linear::load`](crate::Linear::load) checks a dense layer.
    pub fn load(params: &Params) -> Result<SwitchLinear> {
        let matrix = Matrix::load(params)?;
        if matrix.weight.ndim() != 3 {
            return Err(Error::new(format!(
                "{}.weight has shape {:?}, not [experts, outputs, inputs]",
                params.path(),
                matrix.weight.shape()
            )));
        }
        Ok(SwitchLinear { matrix, bias: params.take_optional("bias") })
    }

    /// `x @ W[e]^T + b[e]` for each expert `e` in `experts`.
    ///
    /// `x` is `[..., M, inputs]`, usually `[..., 1, 1, inputs]` for tokens routed to `k` experts
    /// each; `experts` is `[..., k]` and broadcasts against the leading axes of `x`. The result is
    /// `[..., k, M, outputs]`. With `sorted`, `experts` is ascending, as [`Sorted::experts`] is.
    pub fn forward(&self, x: &Array, experts: &Array, sorted: bool) -> Result<Array> {
        let product = match &self.matrix.packing {
            Some(p) => gather_qmm(
                x,
                &self.matrix.weight,
                &p.scales,
                p.biases.as_ref(),
                None,
                Some(experts),
                true,
                p.scheme,
                sorted,
            )?,
            None => gather_mm(x, &self.matrix.weight.swap_axes(-1, -2)?, None, Some(experts), sorted)?,
        };
        match &self.bias {
            Some(bias) => product.add(&bias.take(experts, 0)?.expand_dims(-2)?),
            None => Ok(product),
        }
    }

    /// How the matrices are packed; `None` for plain ones.
    pub fn quantization(&self) -> Option<Quantization> {
        self.matrix.scheme()
    }

    /// The number of experts.
    pub fn experts(&self) -> i32 {
        self.matrix.weight.shape()[0]
    }
}

impl Parameters for SwitchLinear {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.matrix.parameters(visit);
        if let Some(bias) = &self.bias {
            visit("bias", bias);
        }
    }
}

impl std::fmt::Debug for SwitchLinear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwitchLinear")
            .field("shape", &self.matrix.weight.shape())
            .field("quantization", &self.quantization())
            .field("bias", &self.bias.is_some())
            .finish()
    }
}
