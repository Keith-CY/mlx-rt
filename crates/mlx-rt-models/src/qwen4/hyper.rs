//! The norm of Qwen4 and its hyper-connections: the streams of the hyper state mixed into the one
//! stream a branch reads, and the branch's output added back to every stream.
//!
//! After `Qwen4ExpRMSNorm`, `Qwen4ExpGroupRMSNorm` and `Qwen4ExpHyperConnection` of the reference
//! implementation (mlx-vlm, `mlx_vlm/models/qwen4_exp/language.py`; MIT license, Copyright
//! Prince Canuma and contributors, https://github.com/Blaizzy/mlx-vlm), in plain operations.
use mlx_rt::fast::rms_norm;
use mlx_rt::{Array, Compiled, Dtype, Error, Linear, Parameters, Params, Result};

use super::config::Config;
use super::hyper_kernel;
use super::load::Layout;

/// Calls a compiled function that has one output.
pub(crate) fn fused(function: &Compiled, inputs: &[&Array]) -> Result<Array> {
    function.call(inputs)?.pop().ok_or_else(|| Error::new("a compiled function returned nothing"))
}

/// The element-wise chains of the model, each compiled so that it runs as one kernel: without a
/// fixed shape, one recording serves a prompt of any length and every decode step. One set per
/// model, for its element type.
#[derive(Clone)]
pub(crate) struct Fused {
    /// `(y * scale)` brought to the model's element type, for `y` and `scale` in float32: the
    /// end of a norm
    scaled: Compiled,
    /// `silu(a / streams)`
    low: Compiled,
    /// `2 * sigmoid(a / streams)`
    back: Compiled,
    /// `sigmoid(a) * b`
    pub(crate) gate: Compiled,
    /// `h + branch * weight`
    add: Compiled,
    /// `silu(gate) * x`: an expert's activation
    pub(crate) swiglu: Compiled,
    /// `sign(a) * sqrt(max(|a|, 1e-6))`, then its sigmoid times `values`: the n-gram layer's gate
    pub(crate) table_gate: Compiled,
    /// `a + silu(b)`
    pub(crate) add_silu: Compiled,
}

impl Fused {
    pub(crate) fn new(dtype: Dtype, streams: i32) -> Result<Fused> {
        let silu = |x: &Array| x.mul(&x.sigmoid()?);
        let constant = move |value: f32| Array::scalar(value)?.astype(dtype);
        Ok(Fused {
            scaled: Compiled::shapeless(move |inputs| Ok(vec![inputs[0].mul(&inputs[1])?.astype(dtype)?]))?,
            low: Compiled::shapeless(move |inputs| Ok(vec![silu(&inputs[0].div(&constant(streams as f32)?)?)?]))?,
            back: Compiled::shapeless(move |inputs| {
                Ok(vec![inputs[0].div(&constant(streams as f32)?)?.sigmoid()?.mul(&constant(2.0)?)?])
            })?,
            gate: Compiled::shapeless(|inputs| Ok(vec![inputs[0].sigmoid()?.mul(&inputs[1])?]))?,
            add: Compiled::shapeless(|inputs| Ok(vec![inputs[0].add(&inputs[1].mul(&inputs[2])?)?]))?,
            swiglu: Compiled::shapeless(move |inputs| Ok(vec![silu(&inputs[0])?.mul(&inputs[1])?]))?,
            table_gate: Compiled::shapeless(move |inputs| {
                let (a, values) = (&inputs[0], &inputs[1]);
                let root = a.abs()?.maximum(&constant(1e-6)?)?.sqrt()?;
                Ok(vec![a.sign()?.mul(&root)?.sigmoid()?.mul(values)?])
            })?,
            add_silu: Compiled::shapeless(move |inputs| Ok(vec![inputs[0].add(&silu(&inputs[1])?)?]))?,
        })
    }
}

/// Root-mean-square normalization whose weight is stored as its difference from one, computed in
/// float32 whatever the element type of its input, and rounded to that type once: adding one to a
/// weight of a few thousandths in bfloat16 would lose the weight. With a `group`, every run of
/// that many features is normalized on its own (the streams of the hyper state, side by side).
pub struct Norm {
    /// One plus the stored weight, float32: `[dims]`, or `[dims / group, group]`
    scale: Array,
    group: Option<i32>,
    eps: f32,
    fused: Fused,
}

impl Norm {
    /// The norm whose weight is `params.weight`, of `dims` values.
    pub(crate) fn load(
        params: &Params,
        dims: i32,
        group: Option<i32>,
        eps: f32,
        layout: Layout,
        fused: &Fused,
    ) -> Result<Norm> {
        let weight = params.take("weight")?;
        if weight.shape() != [dims] || group.is_some_and(|group| dims % group != 0) {
            return Err(Error::new(format!(
                "{}.weight has shape {:?}, not [{dims}] in groups of {group:?}",
                params.path(),
                weight.shape()
            )));
        }
        let weight = weight.astype(Dtype::Float32)?;
        let scale = match layout {
            Layout::Vlm => weight.add(&Array::scalar(1.0f32)?)?,
            // the layout of mlx-lm stores one plus the weight
            Layout::Lm => weight,
        };
        let scale = match group {
            Some(group) => scale.reshape(&[-1, group])?,
            None => scale,
        };
        Ok(Norm { scale, group, eps, fused: fused.clone() })
    }

    /// `x` normalized over its last axis, in the shape and element type of `x`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let wide = match x.dtype() {
            Some(Dtype::Float32) => x.clone(),
            _ => x.astype(Dtype::Float32)?,
        };
        match self.group {
            None => fused(&self.fused.scaled, &[&rms_norm(&wide, None, self.eps)?, &self.scale]),
            // the operations the hyper-connection kernels are checked against, bit for bit
            // (`hyper_kernel`): the mean of squares, its reciprocal root, and two products
            Some(group) => {
                let streams = wide.unflatten(-1, &[-1, group])?;
                let root = streams.square()?.mean(Some(-1), true)?.add(&Array::scalar(self.eps)?)?.rsqrt()?;
                let dtype = x.dtype().ok_or_else(|| Error::new("a norm of an array without an element type"))?;
                streams.mul(&root)?.mul(&self.scale)?.flatten(-2, -1)?.astype(dtype)
            }
        }
    }
}

impl Norm {
    /// One plus the stored weight, float32.
    pub(crate) fn scale(&self) -> &Array {
        &self.scale
    }
}

impl Parameters for Norm {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        visit("scale", &self.scale);
    }
}

/// How a hyper-connection gets the weights its branch's output is added back with.
enum Inject {
    /// The connection adds nothing back: the model's last one
    None,
    /// The last rows of the down projection, as the layout of mlx-lm stores them
    Merged,
    /// A projection of its own, as the layout of mlx-vlm stores it
    Separate(Linear),
}

/// One hyper-connection: before a branch, the streams of the hyper state are normalized, each
/// weighted by a gate computed through a low-rank bottleneck, and averaged into the stream the
/// branch reads; the branch's output is added back to every stream times a weight per stream.
pub struct Hyper {
    norm: Norm,
    /// `wide -> low_rank`, with the rows of the inject projection (`wide -> streams`) after it
    /// when they are merged
    down: Linear,
    up: Linear,
    inject: Inject,
    streams: i32,
    hidden: i32,
    low_rank: i32,
    fused: Fused,
    /// The norm's `eps` and `1 / hidden` as float32 arrays of one value, for the kernels; none
    /// where the kernels do not take the model's shape or were turned off
    kernel: Option<(Array, Array)>,
    /// The projections as the kernels for a step of a few positions read them
    /// ([`hyper_kernel::projected`]), where they compute them, and up to how many positions
    /// they do ([`Config::step_kernels_upto`])
    projected: Option<(hyper_kernel::projected::Projections, i32)>,
}

/// The arrays of a linear layer without a bias, as the checkpoint has them.
struct Stored {
    /// Where in the checkpoint the layer is
    path: String,
    weight: Array,
    scales: Option<Array>,
    biases: Option<Array>,
    scheme: Option<mlx_rt::Quantization>,
}

impl Stored {
    fn take(params: &Params) -> Result<Stored> {
        let scales = params.take_optional("scales");
        let scheme = match scales {
            Some(_) => Some(params.quantization()?.ok_or_else(|| {
                Error::new(format!("{} has scales, and no quantization was declared for it", params.path()))
            })?),
            None => None,
        };
        Ok(Stored {
            path: params.path().to_string(),
            weight: params.take("weight")?,
            scales,
            biases: params.take_optional("biases"),
            scheme,
        })
    }

    fn rows(&self) -> i32 {
        self.weight.shape().first().copied().unwrap_or(0)
    }

    fn linear(self) -> Result<Linear> {
        let layer = match (self.scales, self.scheme) {
            (Some(scales), Some(scheme)) => Linear::quantized(self.weight, scales, self.biases, None, scheme)?,
            _ => Linear::new(self.weight, None),
        };
        Ok(layer.at(&self.path))
    }
}

impl Hyper {
    /// The hyper-connection at `params`; `injects` is false for the model's last one, which only
    /// mixes.
    ///
    /// The projections are used as the checkpoint stores them: the inject projection on its own
    /// in mlx-vlm's layout, its rows after the down projection's in mlx-lm's. Merging them at
    /// load was measured and is slower for one position (a decode step), where the wider product
    /// costs more than the second read of the norm.
    pub(crate) fn load(
        params: &Params,
        config: &Config,
        injects: bool,
        layout: Layout,
        fused: &Fused,
    ) -> Result<Hyper> {
        let (wide, hidden, streams, low_rank) = (config.wide(), config.hidden_size, config.streams, config.low_rank);
        let norm = Norm::load(&params.sub("hc_norm"), wide, Some(hidden), config.norm_eps, layout, fused)?;
        let down = Stored::take(&params.sub("input_mix_weight_down"))?;
        let wrong = |what: &str, rows: i32| {
            Error::new(format!("{}.{what} has {rows} rows where the configuration gives another number", params.path()))
        };
        let separate = match injects && params.sub("block_inject_weight").contains("weight") {
            true => Some(Stored::take(&params.sub("block_inject_weight"))?),
            false => None,
        };
        let (down, inject) = match (injects, separate) {
            (false, _) if down.rows() == low_rank => (down, Inject::None),
            (true, None) if down.rows() == low_rank + streams => (down, Inject::Merged),
            (true, Some(inject)) if down.rows() == low_rank && inject.rows() == streams => {
                (down, Inject::Separate(inject.linear()?))
            }
            _ => return Err(wrong("input_mix_weight_down", down.rows())),
        };
        let (down, up) = (down.linear()?, Linear::load(&params.sub("input_mix_weight_up"))?);
        let kernels = config.hyper_kernels && hyper_kernel::fits(hidden, streams);
        let projected = match (&inject, kernels, config.step_kernels_upto) {
            // projections packed each its own way take the kernels with `step_kernels_mixed`
            (Inject::Separate(inject), true, upto)
                if upto > 0 && (config.step_kernels_mixed || down.quantization() == inject.quantization()) =>
            {
                hyper_kernel::projected::Projections::of(&down, inject, &up, streams, hidden).map(|of| (of, upto))
            }
            _ => None,
        };
        Ok(Hyper {
            norm,
            down,
            up,
            inject,
            streams,
            hidden,
            low_rank,
            fused: fused.clone(),
            kernel: match kernels {
                true => {
                    Some((Array::from_f32(&[config.norm_eps], &[1])?, Array::from_f32(&[1.0 / hidden as f32], &[1])?))
                }
                false => None,
            },
            projected,
        })
    }

    /// What the kernels compute this connection's norm with, where they are used.
    fn scale(&self) -> Option<hyper_kernel::Scale<'_>> {
        self.kernel.as_ref().map(|(eps, inv_width)| hyper_kernel::Scale {
            scale: self.norm.scale(),
            eps,
            inv_width,
            streams: self.streams,
            width: self.hidden,
        })
    }

    /// The hyper state `h`, `[tokens, streams * hidden]`, normalized stream by stream: what
    /// [`Hyper::mix_normed`] reads.
    pub fn norm(&self, h: &Array) -> Result<Array> {
        match self.scale() {
            Some(scale) if h.shape().len() == 2 && h.shape()[0] > 0 => hyper_kernel::norm(h, &scale),
            _ => self.norm.forward(h),
        }
    }

    /// For the hyper state `h`, `[tokens, streams * hidden]`: the stream the branch reads,
    /// `[tokens, hidden]`, and the weight of each stream for the branch's output, `[tokens,
    /// streams]` (none for the model's last connection).
    pub fn mix(&self, h: &Array) -> Result<(Array, Option<Array>)> {
        self.mix_normed(&self.norm(h)?)
    }

    /// [`Hyper::mix`] for the state already normalized ([`Hyper::norm`], or the second result of
    /// the [`Hyper::add`] before this connection).
    pub fn mix_normed(&self, normed: &Array) -> Result<(Array, Option<Array>)> {
        if let Some((of, upto)) = &self.projected {
            let few = normed.ndim() == 2 && (1..=*upto).contains(&normed.shape()[0]);
            if few && normed.dtype() == Some(of.dtype()) {
                let (low, back) = hyper_kernel::projected::project(normed, of)?;
                return Ok((hyper_kernel::projected::gates_mix(&low, normed, of)?, Some(back)));
            }
        }
        let projected = self.down.forward(normed)?;
        let (low, back) = match &self.inject {
            Inject::None => (projected, None),
            Inject::Merged => {
                let parts = projected.split_at(&[self.low_rank], -1)?;
                let [low, back]: [Array; 2] =
                    parts.try_into().map_err(|_| Error::new("the down projection did not split in two"))?;
                (low, Some(back))
            }
            Inject::Separate(inject) => (projected, Some(inject.forward(normed)?)),
        };
        let gates = self.up.forward(&fused(&self.fused.low, &[&low])?)?;
        let mixed = match &self.kernel {
            Some(_) if gates.shape().len() == 2 && gates.shape()[0] > 0 && gates.dtype() == normed.dtype() => {
                hyper_kernel::mix(&gates, normed, self.streams, self.hidden)?
            }
            _ => fused(&self.fused.gate, &[&gates, normed])?
                .unflatten(-1, &[self.streams, self.hidden])?
                .mean(Some(-2), false)?,
        };
        let back = match back {
            Some(back) => Some(fused(&self.fused.back, &[&back])?),
            None => None,
        };
        Ok((mixed, back))
    }

    /// The hyper state after a branch: `branch`, `[tokens, hidden]`, added to every stream of `h`
    /// times the stream's weight in `back` (as [`Hyper::mix`] gave it). With `next`, the
    /// connection that reads the state next, also that connection's norm of the new state
    /// ([`Hyper::norm`]), computed in the same pass where the kernels are used.
    pub fn add(&self, h: &Array, branch: &Array, back: &Array, next: Option<&Hyper>) -> Result<(Array, Option<Array>)> {
        let same = h.dtype() == branch.dtype() && h.dtype() == back.dtype() && h.shape().len() == 2 && h.shape()[0] > 0;
        if let (true, Some(scale)) = (same, next.and_then(Hyper::scale)) {
            let (state, normed) = hyper_kernel::add_norm(h, branch, back, &scale)?;
            return Ok((state, Some(normed)));
        }
        let streams = h.unflatten(-1, &[self.streams, self.hidden])?;
        let state =
            fused(&self.fused.add, &[&streams, &branch.expand_dims(-2)?, &back.expand_dims(-1)?])?.flatten(-2, -1)?;
        let normed = match next {
            Some(next) => Some(next.norm(&state)?),
            None => None,
        };
        Ok((state, normed))
    }
}

impl Parameters for Hyper {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.norm.parameters_under("hc_norm", visit);
        self.down.parameters_under("input_mix_weight_down", visit);
        self.up.parameters_under("input_mix_weight_up", visit);
        if let Inject::Separate(inject) = &self.inject {
            inject.parameters_under("block_inject_weight", visit);
        }
    }
}
