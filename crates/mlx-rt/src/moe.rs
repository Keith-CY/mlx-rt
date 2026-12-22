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
use crate::layers::{Matrix, Packing};
use crate::ops::gather_mm;
use crate::params::{Parameters, Params};
use crate::quant::{gather_qmm_scaled, Quantization};
use crate::shape::stack;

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
/// [`gather_mm`] and [`gather_qmm`](crate::gather_qmm) with `sorted_indices` read each expert's
/// weights once. For a decode step it is not worth it.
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

/// How a matrix is packed, for an error.
fn packed_as(scheme: Option<Quantization>) -> String {
    scheme.map_or_else(|| String::from("plain"), |scheme| format!("packed as {scheme:?}"))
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

    /// The quantized matrices with the scale each expert's matrix was packed with, beside the
    /// scales of its groups: `scale` is `[experts]` in float32. Only [`Quantization::Nvfp4`] has
    /// such scales (the `global_scale` of `mx.quantize`, which mlx-lm keeps in an array of that
    /// name for each stack it packs with them).
    pub fn with_global_scale(self, scale: Array) -> Result<SwitchLinear> {
        Ok(SwitchLinear { matrix: self.matrix.with_global_scale(scale, "the experts")?, bias: self.bias })
    }

    /// Takes the layer out of its subtree of a checkpoint: `weight`, `bias` if there is one, and
    /// `scales` and `biases` if it is quantized, packed as the checkpoint's
    /// [`QuantizationConfig`](crate::QuantizationConfig) declares for the path and checked as
    /// [`Linear::load`](crate::Linear::load) checks a dense layer; and `global_scale`, the
    /// scale of each expert's matrix, if the stack was packed as nvfp4 with them.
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

    /// The layer of a checkpoint that stores every expert as a linear layer of its own, the
    /// experts stacked in the order given: `experts[e]` is the subtree of expert `e`, with a
    /// `weight` of shape `[outputs, inputs]`, a `bias` if the experts have one, and `scales` and
    /// `biases` if they are quantized.
    ///
    /// Checkpoints as their authors publish them often have this layout, and so do conversions
    /// made before mlx-lm stacked the experts (of Mixtral, OLMoE and Qwen1.5-MoE, among others),
    /// which mlx-lm stacks when it loads them:
    ///
    /// ```no_run
    /// # use mlx_rt::moe::SwitchLinear;
    /// # use mlx_rt::{Params, Result};
    /// # fn load(layer: &Params) -> Result<SwitchLinear> {
    /// // model.layers.3.block_sparse_moe.experts.{0..8}.w1.{weight,scales,biases}
    /// let moe = layer.sub("block_sparse_moe.experts");
    /// let experts: Vec<Params> = (0..8).map(|e| moe.sub(e).sub("w1")).collect();
    /// SwitchLinear::load_each(&experts)
    /// # }
    /// ```
    ///
    /// Each expert is read and checked as [`Linear::load`](crate::Linear::load) reads a dense
    /// layer, with the packing the checkpoint's config declares for its own path. Packed
    /// matrices are stacked as they are, without unpacking: the packing runs along the inputs, so
    /// the stack is what packing the stacked matrices would have given. That takes experts that
    /// are all plain or all packed the same way, of one shape, with a bias each or none; anything
    /// else is an error that names the first expert that differs.
    ///
    /// The stack is a new array: when it is evaluated, the experts are read from the file and
    /// copied into it, and the arrays read are released.
    pub fn load_each(experts: &[Params]) -> Result<SwitchLinear> {
        let Some(first) = experts.first() else {
            return Err(Error::new("SwitchLinear::load_each: no experts"));
        };
        let mut matrices = Vec::with_capacity(experts.len());
        let mut biases = Vec::with_capacity(experts.len());
        for params in experts {
            let matrix = Matrix::load(params)?;
            if matrix.weight.ndim() != 2 {
                return Err(Error::new(format!(
                    "{}.weight has shape {:?}, not [outputs, inputs]",
                    params.path(),
                    matrix.weight.shape()
                )));
            }
            matrices.push(matrix);
            biases.push(params.take_optional("bias"));
        }
        let differs = |params: &Params, what: String| {
            Error::new(format!("{} {what}, unlike {}: the experts cannot be one stack", params.path(), first.path()))
        };
        // the shapes of packed arrays follow from the scheme and the weight's shape
        let (scheme, shape) = (matrices[0].scheme(), matrices[0].weight.shape());
        for ((matrix, bias), params) in matrices.iter().zip(&biases).zip(experts) {
            if matrix.scheme() != scheme {
                return Err(differs(params, format!("is {}", packed_as(matrix.scheme()))));
            }
            if matrix.weight.shape() != shape {
                return Err(differs(params, format!("has a weight of shape {:?}", matrix.weight.shape())));
            }
            if bias.is_some() != biases[0].is_some() {
                return Err(differs(params, String::from(if bias.is_some() { "has a bias" } else { "has no bias" })));
            }
        }
        let weight = stack(&matrices.iter().map(|m| &m.weight).collect::<Vec<_>>(), 0)?;
        let matrix = match scheme {
            None => Matrix { weight, packing: None },
            Some(scheme) => {
                // every expert passed the checks of a packed matrix: all have biases, or none has
                let packings: Vec<&Packing> = matrices.iter().filter_map(|m| m.packing.as_ref()).collect();
                let scales = stack(&packings.iter().map(|p| &p.scales).collect::<Vec<_>>(), 0)?;
                let group_biases: Vec<&Array> = packings.iter().filter_map(|p| p.biases.as_ref()).collect();
                let group_biases = if group_biases.is_empty() { None } else { Some(stack(&group_biases, 0)?) };
                Matrix::packed(weight, scales, group_biases, scheme, "the stack of experts")?
            }
        };
        let bias = match biases[0] {
            Some(_) => Some(stack(&biases.iter().flatten().collect::<Vec<_>>(), 0)?),
            None => None,
        };
        Ok(SwitchLinear { matrix, bias })
    }

    /// `x @ W[e]^T + b[e]` for each expert `e` in `experts`.
    ///
    /// `x` is `[..., M, inputs]`, usually `[..., 1, 1, inputs]` for tokens routed to `k` experts
    /// each; `experts` is `[..., k]` and broadcasts against the leading axes of `x`. The result is
    /// `[..., k, M, outputs]`. With `sorted`, `experts` is ascending, as [`Sorted::experts`] is.
    pub fn forward(&self, x: &Array, experts: &Array, sorted: bool) -> Result<Array> {
        let product = match &self.matrix.packing {
            Some(p) => gather_qmm_scaled(
                x,
                &self.matrix.weight,
                &p.scales,
                p.biases.as_ref(),
                p.global_scale.as_ref(),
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

    /// The arrays of packed matrices as the checkpoint has them: the weight, the scales of its
    /// groups and their biases (the affine scheme has them), `[experts, outputs, ...]` each, for
    /// a kernel that reads them itself. `None` for plain ones.
    pub fn packed(&self) -> Option<(&Array, &Array, Option<&Array>)> {
        self.matrix.packing.as_ref().map(|p| (&self.matrix.weight, &p.scales, p.biases.as_ref()))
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
            .field("global_scale", &self.matrix.packing.as_ref().is_some_and(|p| p.global_scale.is_some()))
            .field("bias", &self.bias.is_some())
            .finish()
    }
}
