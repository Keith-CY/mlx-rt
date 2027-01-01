//! The mixture of experts of a layer: a router picks a few experts for every token, their outputs
//! are summed by the router's weights, and one shared expert is added through a gate of its own.
//!
//! After `Qwen3_5MoeSparseMoeBlock` of the reference implementation (mlx-vlm,
//! `mlx_vlm/models/qwen3_5_moe/language.py`; MIT license, Copyright Prince Canuma and
//! contributors, https://github.com/Blaizzy/mlx-vlm), over the library's
//! [`SwitchLinear`](mlx_rt::moe::SwitchLinear).
use mlx_rt::moe::{sort_by_expert, Routing, SwitchLinear};
use mlx_rt::trellis::Trellis;
use mlx_rt::{Array, Dtype, Error, Linear, Parameters, Params, Result};

use super::mapped::{MappedSource, MappedStacks};

use super::config::Config;
use super::experts_coded;
use super::experts_kernel::stacked;
use super::experts_tiles;
use super::hyper::{fused, Fused};
use super::moe_kernel;
use crate::profile::mark;

/// The experts of each token and their weights, from the router's scores `logits`, `[tokens,
/// experts]`: the `k` most probable, a tie going to the expert of lower index, with their
/// probabilities, divided by their sum if `normalize`.
///
/// The probabilities are float32 whatever the scores are, and so are the weights: the pick is a
/// discrete choice, and probabilities rounded to bfloat16 tie often. The partition is of the
/// negated probabilities, whose `k` smallest come first; MLX partitions with a stable sort, which
/// keeps equal elements in the order of their index.
pub fn route(logits: &Array, k: i32, normalize: bool) -> Result<Routing> {
    let count = *logits.shape().last().ok_or_else(|| Error::new("router scores without an axis"))?;
    if k < 1 || k > count {
        return Err(Error::new(format!("{k} experts of {count}")));
    }
    let wide = match logits.dtype() {
        Some(Dtype::Float32) => logits.clone(),
        _ => logits.astype(Dtype::Float32)?,
    };
    let probabilities = wide.softmax_precise(-1)?;
    let experts = probabilities.neg()?.argpartition(k - 1, -1)?.slice_axis(-1, 0, k, 1)?;
    let mut weights = probabilities.take_along_axis(&experts, -1)?;
    if normalize {
        weights = weights.div(&weights.sum(Some(-1), true)?)?;
    }
    Ok(Routing { experts, weights })
}

/// The stacks `gate_proj`, `up_proj` and `down_proj` as [`stacked`]'s kernels read them, if they
/// compute them for `per` experts a token and the element type `dtype`.
fn stacked_views(stacks: &[SwitchLinear; 3], per: i32, dtype: Dtype) -> Result<Option<[stacked::Stack; 3]>> {
    let mut views = Vec::with_capacity(3);
    for stack in stacks {
        let (Some((weight, scales, Some(biases))), Some(scheme)) = (stack.packed(), stack.quantization()) else {
            return Ok(None);
        };
        match stacked::Stack::of(weight, scales, biases, scheme)? {
            Some(view) => views.push(view),
            None => return Ok(None),
        }
    }
    let Ok([gate, up, down]) = <[stacked::Stack; 3]>::try_from(views) else { return Ok(None) };
    Ok(stacked::fit(&gate, &up, &down, per, dtype).then_some([gate, up, down]))
}

/// A stack of the experts' matrices in memory. One the checkpoint has in trellis codes
/// ([`mlx_rt::trellis`]) is decoded whole ([`Config::experts_trellis_dense`]), to plain matrices of
/// the model's element type in the basis of the layer's input, evaluated here so that no two
/// stacks are decoded at once: what the codes say, at the size of the matrices they stand for.
fn stack(params: &Params, codes: Option<Trellis>, dtype: Dtype) -> Result<SwitchLinear> {
    match codes {
        Some(codes) => {
            let weight = codes.dense(dtype)?;
            weight.eval()?;
            Ok(SwitchLinear::new(weight, None))
        }
        None => SwitchLinear::load(params),
    }
}

/// Where a layer's `mlp` has the stacks of its experts, and the stacks' names: what can be left
/// in files ([`super::mapped`]).
pub(crate) const STACKS: &str = "switch_mlp";
pub(crate) const STACK_NAMES: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

/// The stacks `gate_proj`, `up_proj` and `down_proj` as [`experts_tiles`]' kernels read them, if
/// they compute them for the element type `dtype`.
fn tiled_views(stacks: &[SwitchLinear; 3], dtype: Dtype) -> Result<Option<[experts_tiles::Stack; 3]>> {
    let mut views = Vec::with_capacity(3);
    for stack in stacks {
        let (Some((weight, scales, Some(biases))), Some(scheme)) = (stack.packed(), stack.quantization()) else {
            return Ok(None);
        };
        match experts_tiles::Stack::of(weight, scales, biases, scheme)? {
            Some(view) => views.push(view),
            None => return Ok(None),
        }
    }
    let Ok([gate, up, down]) = <[experts_tiles::Stack; 3]>::try_from(views) else { return Ok(None) };
    Ok(experts_tiles::fit(&gate, &up, &down, dtype).then_some([gate, up, down]))
}

/// The matrices of the shared expert as [`stacked::gate_up_single`] and [`stacked::down_gated`]
/// read them, if they compute them for the element type `dtype`.
fn shared_views(shared: &Mlp, dtype: Dtype) -> Result<Option<[stacked::Stack; 3]>> {
    let mut views = Vec::with_capacity(3);
    for linear in [&shared.gate, &shared.up, &shared.down] {
        let (Some((weight, scales, Some(biases))), Some(scheme)) = (linear.packed(), linear.quantization()) else {
            return Ok(None);
        };
        match stacked::Stack::single(weight, scales, biases, scheme)? {
            Some(view) => views.push(view),
            None => return Ok(None),
        }
    }
    let Ok([gate, up, down]) = <[stacked::Stack; 3]>::try_from(views) else { return Ok(None) };
    Ok(stacked::fit_single(&gate, &up, &down, dtype).then_some([gate, up, down]))
}

/// The router and the shared expert's gate as [`stacked::first`] reads them, if they are packed
/// in a way it computes.
fn first_views(router: &Linear, shared_gate: &Linear) -> Result<Option<[stacked::Stack; 2]>> {
    let view = |linear: &Linear| match (linear.packed(), linear.quantization()) {
        (Some((weight, scales, Some(biases))), Some(scheme)) => stacked::Stack::rows(weight, scales, biases, scheme),
        _ => Ok(None),
    };
    let router = match router.plain() {
        Some(weight) => stacked::Stack::plain(weight),
        None => view(router)?,
    };
    Ok(router.zip(view(shared_gate)?).map(|(router, opened)| [router, opened]))
}

/// What [`stacked::first`] computed of a layer's experts.
struct Started {
    routing: Routing,
    /// The shared expert's gate, `[tokens, 1]`
    opened: Array,
    /// The shared expert's first two products through their activation, `[tokens, inner]`
    inner: Array,
    /// The input as the experts' gate and up stacks in trellis codes read it, where the same
    /// kernel rotated it ([`stacked::first_turned`])
    turned: Option<Array>,
}

/// A gated MLP: `down(silu(gate(x)) * up(x))`.
struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

pub struct Experts {
    router: Linear,
    /// The experts' three stacks, `gate_proj`, `up_proj` and `down_proj`, when they are in memory
    stacks: Option<[SwitchLinear; 3]>,
    /// The three stacks in trellis codes ([`mlx_rt::trellis`]), when the checkpoint has them so
    /// and they are not decoded whole ([`Config::experts_trellis_dense`])
    coded: Option<[Trellis; 3]>,
    /// The stacks as the kernels for a step of a few tokens read them, where they compute them,
    /// and up to how many tokens they do ([`Config::experts_stacked_upto`])
    stacked: Option<([stacked::Stack; 3], i32)>,
    /// The stacks as the kernels for the sorted pairs of a piece of a prompt read them, where
    /// they compute them ([`Config::experts_tiles`])
    tiled: Option<[experts_tiles::Stack; 3]>,
    /// The stacks in codes as the kernels of [`experts_tiles`] take them, where those fit
    coded_tiles: Option<[experts_tiles::Stack; 3]>,
    /// The stacks in codes as the kernels for a step of a few tokens read them
    /// ([`experts_coded`]), where they compute them, and up to how many tokens they do
    /// ([`Config::experts_stacked_upto`])
    coded_step: Option<([experts_coded::Stack; 3], i32)>,
    /// From how many pairs an expert the tiles are taken ([`Config::experts_tiles_from`])
    tiles_from: i32,
    /// The shared expert's matrices as [`stacked::gate_up_single`] and [`stacked::down_gated`]
    /// read them, where they compute them, and up to how many tokens they do
    /// ([`Config::step_kernels_upto`])
    shared_stacked: Option<([stacked::Stack; 3], i32)>,
    /// The router and the shared expert's gate as [`stacked::first`] reads them, where it
    /// computes them with the shared expert's first products, and up to how many tokens it
    /// does ([`Config::step_fused_upto`])
    first: Option<([stacked::Stack; 2], i32)>,
    /// The experts read where they lie in a file, when they are not
    mapped: Option<MappedStacks>,
    shared: Mlp,
    shared_gate: Linear,
    per_token: i32,
    normalize: bool,
    dtype: Dtype,
    fused: Fused,
    /// Whether the picked experts' outputs are summed by [`moe_kernel::weighted_sum`]
    kernel: bool,
    /// Whether the experts are picked by [`moe_kernel::route`]
    route_kernel: bool,
    /// From this many tokens on, the (token, expert) pairs are computed in the order of their
    /// experts ([`Config::experts_sorted_from`])
    sorted_from: i32,
}

impl Experts {
    pub(crate) fn load(
        params: &Params,
        config: &Config,
        dtype: Dtype,
        fused: &Fused,
        mapped: Option<(&MappedSource, usize)>,
    ) -> Result<Experts> {
        let stacks = params.sub(STACKS);
        let shared = params.sub("shared_expert");
        const NAMES: [&str; 3] = STACK_NAMES;
        let mut coded = None;
        let (in_memory, mapped) = match mapped {
            Some((source, layer)) => (None, Some(source.open(&stacks, &NAMES, layer, config)?)),
            None => {
                let [gate, up, down] = NAMES.map(|name| stacks.sub(name).trellis());
                match [gate?, up?, down?] {
                    [Some(gate), Some(up), Some(down)] if !config.experts_trellis_dense => {
                        coded = Some([gate, up, down]);
                        (None, None)
                    }
                    codes => {
                        let mut codes = codes.into_iter();
                        let [gate, up, down] =
                            NAMES.map(|name| stack(&stacks.sub(name), codes.next().flatten(), dtype));
                        (Some([gate?, up?, down?]), None)
                    }
                }
            }
        };
        // the gate and up projections read one input, which a pass rotates once for both
        if let Some([gate, up, _]) = &coded {
            if !gate.shares_rotation(up)? {
                return Err(Error::new(format!(
                    "{}: gate_proj and up_proj are stored in different rotations of their input",
                    stacks.path()
                )));
            }
        }
        for (name, codes) in NAMES.iter().zip(coded.iter().flatten()) {
            let [experts, _, _] = codes.shape() else {
                return Err(Error::new(format!("{}.{name} is one matrix, not a stack of experts", stacks.path())));
            };
            if *experts != config.experts {
                return Err(Error::new(format!(
                    "{}.{name} has {experts} experts, and the configuration {}",
                    stacks.path(),
                    config.experts
                )));
            }
        }
        let stacked = match (&in_memory, config.experts_stacked_upto) {
            (Some(stacks), upto) if upto > 0 => {
                stacked_views(stacks, config.experts_per_token, dtype)?.map(|views| (views, upto))
            }
            _ => None,
        };
        let tiled = match (&in_memory, config.experts_tiles && config.experts_kernel) {
            (Some(stacks), true) => tiled_views(stacks, dtype)?,
            _ => None,
        };
        let shared_mlp = Mlp {
            gate: Linear::load(&shared.sub("gate_proj"))?,
            up: Linear::load(&shared.sub("up_proj"))?,
            down: Linear::load(&shared.sub("down_proj"))?,
        };
        let shared_stacked = match (config.experts_kernel, config.step_kernels_upto) {
            (true, upto) if upto > 0 => {
                shared_views(&shared_mlp, dtype)?.map(|views| (views, upto.min(stacked::SINGLE_TOKENS)))
            }
            _ => None,
        };
        let router = Linear::load(&params.sub("gate"))?;
        let shared_gate = Linear::load(&params.sub("shared_expert_gate"))?;
        let route_kernel = config.experts_kernel && moe_kernel::routes(config.experts, config.experts_per_token);
        // the experts in files keep the kernels and the order their reads were measured with
        let first = match (&shared_stacked, config.step_fused_upto) {
            (Some(([gate, up, _], shared_upto)), upto)
                if upto > 0
                    && mapped.is_none()
                    && route_kernel
                    && moe_kernel::routes_scores(config.experts, config.experts_per_token) =>
            {
                first_views(&router, &shared_gate)?
                    .filter(|[router, opened]| stacked::fit_first(router, opened, gate, up, dtype))
                    .map(|views| (views, upto.min(*shared_upto)))
            }
            _ => None,
        };
        let coded_tiles = match (&coded, config.experts_tiles && config.experts_kernel) {
            (Some([gate, up, down]), true) => {
                let views = [gate, up, down].map(experts_tiles::Stack::coded);
                match views {
                    [Ok(Some(gate)), Ok(Some(up)), Ok(Some(down))] => {
                        experts_tiles::fit(&gate, &up, &down, dtype).then_some([gate, up, down])
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        let coded_step = match (&coded, config.experts_kernel, config.experts_stacked_upto) {
            (Some([gate, up, down]), true, upto) if upto > 0 => match [gate, up, down].map(experts_coded::Stack::of) {
                [Ok(Some(gate)), Ok(Some(up)), Ok(Some(down))] => {
                    experts_coded::fit(&gate, &up, &down, config.experts_per_token).then_some(([gate, up, down], upto))
                }
                _ => None,
            },
            _ => None,
        };
        let experts = Experts {
            router,
            stacks: in_memory,
            coded,
            coded_tiles,
            coded_step,
            stacked,
            tiled,
            tiles_from: config.experts_tiles_from,
            first,
            mapped,
            shared: shared_mlp,
            shared_stacked,
            shared_gate,
            per_token: config.experts_per_token,
            normalize: config.normalize_experts,
            dtype,
            fused: fused.clone(),
            kernel: config.experts_kernel && moe_kernel::fits(config.hidden_size, config.experts_per_token),
            route_kernel,
            sorted_from: config.experts_sorted_from.max(1),
        };
        for (name, stack) in NAMES.iter().zip(experts.stacks.iter().flatten()) {
            if stack.experts() != config.experts {
                return Err(Error::new(format!(
                    "{}.{name} has {} experts, and the configuration {}",
                    stacks.path(),
                    stack.experts(),
                    config.experts
                )));
            }
        }
        Ok(experts)
    }

    /// The experts and weights of every token of `x`, `[tokens, hidden]`.
    pub fn route(&self, x: &Array) -> Result<Routing> {
        let logits = self.router.forward(x)?;
        if self.route_kernel && logits.ndim() == 2 && logits.shape()[0] > 0 {
            // the same picks and weights from one kernel after the softmax, the weights already
            // in the element type the experts' outputs are weighted in
            let wide = match logits.dtype() {
                Some(Dtype::Float32) => logits,
                _ => logits.astype(Dtype::Float32)?,
            };
            let probabilities = wide.softmax_precise(-1)?;
            let (experts, weights) = moe_kernel::route(&probabilities, self.per_token, self.normalize, self.dtype)?;
            return Ok(Routing { experts, weights });
        }
        route(&logits, self.per_token, self.normalize)
    }

    /// How far each token of `x` is from another pick: the probability of its last picked expert
    /// less that of the best one left out, float32 `[tokens]`. For checks against another
    /// implementation, whose rounding may pick the other of two experts this close.
    pub fn gap(&self, x: &Array) -> Result<Array> {
        let logits = self.router.forward(x)?.astype(Dtype::Float32)?;
        let sorted = logits.softmax_precise(-1)?.sort(-1)?;
        let count = sorted.shape()[1];
        let last = sorted.slice_axis(-1, count - self.per_token, count - self.per_token + 1, 1)?;
        let next = sorted.slice_axis(-1, count - self.per_token - 1, count - self.per_token, 1)?;
        last.sub(&next)?.reshape(&[-1])
    }

    /// The picks and the shared expert's first products by [`stacked::first`] and
    /// [`moe_kernel::route_scores`], for a decoding step of the few tokens they are taken for.
    fn start(&self, x: &Array, step: bool) -> Result<Option<Started>> {
        let (Some(([router, opened], upto)), Some(([gate, up, _], _))) = (&self.first, &self.shared_stacked) else {
            return Ok(None);
        };
        if !step || x.ndim() != 2 || !(1..=*upto).contains(&x.shape()[0]) || x.dtype() != Some(self.dtype) {
            return Ok(None);
        }
        // experts in codes read the input rotated: by this kernel too, where their kernels take the step
        let signs = match &self.coded_step {
            Some(([coded, ..], upto)) if x.shape()[0] <= *upto => experts_coded::signs(coded),
            _ => None,
        };
        let (inner, scores, opened, turned) = match signs {
            Some(signs) => {
                let (inner, scores, opened, turned) = stacked::first_turned(x, router, opened, gate, up, signs)?;
                (inner, scores, opened, Some(turned))
            }
            None => {
                let (inner, scores, opened) = stacked::first(x, router, opened, gate, up)?;
                (inner, scores, opened, None)
            }
        };
        let (experts, weights) = moe_kernel::route_scores(&scores, self.per_token, self.normalize, self.dtype)?;
        Ok(Some(Started { routing: Routing { experts, weights }, opened, inner, turned }))
    }

    /// `x` is `[tokens, hidden]`, and so is the result.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_in(x, false)
    }

    /// [`Experts::forward`]; `step` says the pass is a decoding step, with no piece of a prompt
    /// in it: its experts are then computed in fewer kernels ([`Config::step_fused_upto`]). A
    /// piece of a prompt of as few tokens is left to the operations it was always read by, whose
    /// products of several rows differ from the kernels' in the last bits.
    pub fn forward_in(&self, x: &Array, step: bool) -> Result<Array> {
        let started = self.start(x, step)?;
        let Routing { experts, weights } = match &started {
            Some(started) => {
                Routing { experts: started.routing.experts.clone(), weights: started.routing.weights.clone() }
            }
            None => self.route(x)?,
        };
        let started = started.as_ref();
        mark("experts: router", &weights)?;
        let wide = x.expand_dims(-2)?.expand_dims(-3)?; // [tokens, 1, 1, hidden]
        let swiglu = |gate: &Array, up: &Array| fused(&self.fused.swiglu, &[gate, up]);
        let weights = match weights.dtype() == Some(self.dtype) {
            true => weights,
            false => weights.astype(self.dtype)?,
        };
        let hidden = *x.shape().last().ok_or_else(|| Error::new("experts of a scalar"))?;
        if let Some(([gate, up, down], upto)) = &self.stacked {
            if x.ndim() == 2 && x.shape()[0] <= *upto && x.dtype() == Some(self.dtype) && self.kernel {
                let inner = stacked::gate_up(x, &experts, gate, up)?;
                mark("experts: gate and up", &inner)?;
                if let (Some(started), Some(([_, _, shared], _))) = (started, &self.shared_stacked) {
                    let out =
                        stacked::down_all(&inner, &experts, &weights, down, &started.inner, &started.opened, shared)?;
                    mark("experts: shared expert", &out)?;
                    return Ok(out);
                }
                let picked = stacked::down_sum(&inner, &experts, &weights, down)?;
                mark("experts: weighted sum", &picked)?;
                return self.shared_added(x, Some(&picked), started);
            }
        }
        if let Some(coded) = &self.coded {
            if let Some(out) = self.coded_step(x, &experts, &weights, started)? {
                return Ok(out);
            }
            let picked = self.coded(coded, x, &experts, &weights)?;
            mark("experts: weighted sum", &picked)?;
            return self.shared_added(x, Some(&picked), started);
        }
        // experts in slots are picked by their slots from the stacks of the slots, and from
        // there on computed as those in memory
        let placed;
        let ([gate, up, down], experts) = match (&self.stacks, &self.mapped) {
            (Some(stacks), _) => (stacks, experts),
            (None, Some(mapped)) => match mapped.placed(&experts)? {
                Some((stacks, slots)) => {
                    placed = stacks;
                    (&placed, slots)
                }
                None => {
                    // The picks are read here before the experts' products can be built, and
                    // the device has nothing to do meanwhile. So the shared expert, which needs
                    // no picks, is sent behind them, and the layer's sum is sent as soon as it
                    // is built, in place of with the next layer's picks: the same values, sooner.
                    let shared = self.shared_added(x, None, started)?;
                    let picked =
                        mapped.forward(x, &experts, &weights, &self.fused, self.kernel, self.dtype, &shared)?;
                    mark("experts: weighted sum", &picked)?;
                    let sum = picked.add(&shared)?;
                    mlx_rt::async_eval(&[&sum])?;
                    return Ok(sum);
                }
            },
            (None, None) => return Err(Error::new("experts without their stacks")),
        };
        // Told that the pairs are in order, MLX takes another kernel from 4 pairs per stacked
        // expert on. Slots stack fewer experts than the model has, so there it is told only
        // where it would take that kernel with all of them stacked: the same kernel as for the
        // experts in memory, and so the same bits.
        let pairs = experts.len();
        let in_order = match &self.mapped {
            Some(mapped) => pairs / mapped.experts() >= 4,
            None => true,
        };
        // the outputs of the (token, expert) pairs, and where each pair's is when they are not
        // in the order of the pairs
        let (outputs, place) = if x.shape()[0] >= self.sorted_from {
            let sorted = sort_by_expert(&experts)?;
            // the kernels for the tiles of each expert's pairs: where MLX would take its own, and
            // from `tiles_from` pairs an expert on
            let tiled = self.tiled.as_ref().filter(|[gate, ..]| {
                self.kernel
                    && self.mapped.is_none()
                    && x.ndim() == 2
                    && x.dtype() == Some(self.dtype)
                    && (experts_tiles::follows(pairs, gate.experts())
                        || (experts_tiles::runs()
                            && pairs >= 16
                            && pairs / gate.experts().max(1) as usize >= self.tiles_from.max(0) as usize))
            });
            if let Some([gate, up, down]) = tiled {
                let offsets = experts_tiles::offsets(&sorted.experts, gate.experts())?;
                let inner = experts_tiles::gate_up(x, &sorted.order, &offsets, self.per_token, gate, up)?;
                mark("experts: gate and up", &inner)?;
                let down = experts_tiles::down(&inner, &sorted.experts, &offsets, down)?;
                mark("experts: down_proj", &down)?;
                let picked = moe_kernel::weighted_sum(&down, &weights, Some(&sorted.inverse), hidden)?;
                mark("experts: weighted sum", &picked)?;
                return self.shared_added(x, Some(&picked), started);
            }
            let rows = sorted.rows(&wide)?;
            mark("experts: sorted rows", &rows)?;
            let gated = gate.forward(&rows, &sorted.experts, in_order)?;
            mark("experts: gate_proj", &gated)?;
            let raised = up.forward(&rows, &sorted.experts, in_order)?;
            mark("experts: up_proj", &raised)?;
            let inner = swiglu(&gated, &raised)?;
            let down = down.forward(&inner, &sorted.experts, in_order)?;
            mark("experts: down_proj", &down)?;
            match self.kernel && down.dtype() == Some(self.dtype) {
                true => (down, Some(sorted.inverse)),
                false => (sorted.unsort(&down)?, None),
            }
        } else {
            let inner = swiglu(&gate.forward(&wide, &experts, false)?, &up.forward(&wide, &experts, false)?)?;
            (down.forward(&inner, &experts, false)?, None)
        };
        // the kernel for the outputs left in the order of their experts: where they are in the
        // order of the pairs (a decode step) it saves no pass over them
        let picked = match &place {
            Some(place) => moe_kernel::weighted_sum(&outputs, &weights, Some(place), hidden)?,
            // [tokens, k, 1, hidden]
            None => outputs.squeeze_axes(&[-2])?.mul(&weights.expand_dims(-1)?)?.sum(Some(-2), false)?,
        };
        mark("experts: weighted sum", &picked)?;
        if let (None, Some(mapped)) = (&self.stacks, &self.mapped) {
            mapped.read_by(&picked)?;
        }
        self.shared_added(x, Some(&picked), started)
    }

    /// The picked experts' outputs summed by their weights, from stacks in trellis codes: experts
    /// are decoded to plain matrices in the rotated basis ([`Trellis::decoded`]), and the (token,
    /// expert) pairs are computed from those as from stacks in memory, on the rotated input: `(w
    /// R)(R x)`. A pass of fewer pairs than the layer has experts (a decoding step) decodes
    /// nothing: its products are computed from the codes by [`Trellis::products`], where the
    /// kernels of [`experts_coded`] did not take it ([`Self::coded_step`]). Any other
    /// in the order of its experts is computed by the kernels of [`experts_tiles`], which decode
    /// the weights a tile at a time, where those run; what is left decodes every expert. No pick
    /// is read on the host.
    fn coded(&self, [gate, up, down]: &[Trellis; 3], x: &Array, experts: &Array, weights: &Array) -> Result<Array> {
        let experts = match experts.dtype() {
            Some(Dtype::Uint32) => experts.clone(),
            _ => experts.astype(Dtype::Uint32)?,
        };
        let swiglu = |gate: &Array, up: &Array| fused(&self.fused.swiglu, &[gate, up]);
        let every = experts.len() >= gate.shape()[0] as usize;
        if !every && x.ndim() == 2 {
            let [tokens, k] = experts.shape()[..] else {
                return Err(Error::new(format!("experts of shape {:?}, not [tokens, k]", experts.shape())));
            };
            let chosen = experts.reshape(&[-1])?;
            let rotated = gate.rotation().apply(x)?;
            let inner = swiglu(
                &gate.products(&chosen, &rotated, k, self.dtype)?,
                &up.products(&chosen, &rotated, k, self.dtype)?,
            )?;
            let out = down.products(&chosen, &down.rotation().apply(&inner)?, 1, self.dtype)?;
            return out.reshape(&[tokens, k, -1])?.mul(&weights.expand_dims(-1)?)?.sum(Some(-2), false);
        }
        if let (Some([gate_t, up_t, down_t]), true) = (&self.coded_tiles, x.ndim() == 2) {
            let pairs = experts.len();
            let tiled = x.shape()[0] >= self.sorted_from
                && self.kernel
                && experts_tiles::runs()
                && x.dtype() == Some(self.dtype)
                && pairs >= 16;
            if tiled {
                let sorted = sort_by_expert(&experts)?;
                let offsets = experts_tiles::offsets(&sorted.experts, gate_t.experts())?;
                let rotated = gate.rotation().apply(x)?;
                let inner = experts_tiles::gate_up(&rotated, &sorted.order, &offsets, self.per_token, gate_t, up_t)?;
                mark("experts: gate and up", &inner)?;
                let out = experts_tiles::down(&down.rotation().apply(&inner)?, &sorted.experts, &offsets, down_t)?;
                mark("experts: down_proj", &out)?;
                return moe_kernel::weighted_sum(&out, weights, Some(&sorted.inverse), x.shape()[1]);
            }
        }
        // each pair's expert by its place among the decoded ones
        let (chosen, slots) = match every {
            true => (None, experts),
            false => {
                let places: Vec<u32> = (0..experts.len() as u32).collect();
                (Some(experts.reshape(&[-1])?), Array::from_slice(&places, &experts.shape())?)
            }
        };
        let decoded = |codes: &Trellis| -> Result<SwitchLinear> {
            Ok(SwitchLinear::new(codes.decoded(chosen.as_ref(), self.dtype)?, None))
        };
        let (gate_w, up_w, down_w) = (decoded(gate)?, decoded(up)?, decoded(down)?);
        // the gate and up projections read the same input, rotated once
        let wide = gate.rotation().apply(x)?.expand_dims(-2)?.expand_dims(-3)?; // [tokens, 1, 1, hidden]
        if every && x.shape()[0] >= self.sorted_from {
            let sorted = sort_by_expert(&slots)?;
            let rows = sorted.rows(&wide)?;
            let inner =
                swiglu(&gate_w.forward(&rows, &sorted.experts, true)?, &up_w.forward(&rows, &sorted.experts, true)?)?;
            let out = down_w.forward(&down.rotation().apply(&inner)?, &sorted.experts, true)?;
            // [tokens, k, 1, hidden]
            return sorted.unsort(&out)?.squeeze_axes(&[-2])?.mul(&weights.expand_dims(-1)?)?.sum(Some(-2), false);
        }
        let inner = swiglu(&gate_w.forward(&wide, &slots, false)?, &up_w.forward(&wide, &slots, false)?)?;
        let out = down_w.forward(&down.rotation().apply(&inner)?, &slots, false)?;
        out.squeeze_axes(&[-2])?.mul(&weights.expand_dims(-1)?)?.sum(Some(-2), false)
    }

    /// A decoding step's experts from stacks in trellis codes by the kernels of
    /// [`experts_coded`], the shared expert added: the passes of few tokens and fewer pairs than
    /// the layer has experts, and `None` for any other. Where the shared expert's first products
    /// are in `started` and its down matrix is packed, one kernel computes the down products of
    /// the picked experts and of the shared one.
    fn coded_step(
        &self,
        x: &Array,
        experts: &Array,
        weights: &Array,
        started: Option<&Started>,
    ) -> Result<Option<Array>> {
        let (Some(([gate, up, down], upto)), Some([whole, ..])) = (&self.coded_step, &self.coded) else {
            return Ok(None);
        };
        let taken = x.ndim() == 2
            && experts.ndim() == 2
            && experts.shape()[0] <= *upto
            && experts.len() < whole.shape()[0] as usize
            && x.dtype() == Some(self.dtype)
            && weights.dtype() == Some(self.dtype);
        if !taken {
            return Ok(None);
        }
        let experts = match experts.dtype() {
            Some(Dtype::Uint32) => experts.clone(),
            _ => experts.astype(Dtype::Uint32)?,
        };
        let turned = match started.and_then(|started| started.turned.as_ref()) {
            Some(turned) => turned.clone(),
            None => experts_coded::rotate(x, gate)?,
        };
        let inner = experts_coded::gate_up(&turned, &experts, gate, up)?;
        mark("experts: gate and up", &inner)?;
        let inner = experts_coded::rotate(&inner, down)?;
        if let (Some(started), Some(([_, _, shared], _))) = (started, &self.shared_stacked) {
            if experts_coded::adds(down, shared, self.dtype) {
                let (first, opened) = (&started.inner, &started.opened);
                let out = experts_coded::down_all(&inner, &experts, weights, down, first, opened, shared)?;
                mark("experts: shared expert", &out)?;
                return Ok(Some(out));
            }
        }
        let picked = experts_coded::down_sum(&inner, &experts, weights, down)?;
        mark("experts: weighted sum", &picked)?;
        self.shared_added(x, Some(&picked), started).map(Some)
    }

    /// The shared expert's output through its gate, added to `picked` if there is one; from
    /// its first products in `started` where they were computed.
    fn shared_added(&self, x: &Array, picked: Option<&Array>, started: Option<&Started>) -> Result<Array> {
        if let Some(([gate, up, down], upto)) = &self.shared_stacked {
            let same = picked.is_none_or(|picked| picked.dtype() == Some(self.dtype));
            if let (Some(started), true) = (started, same) {
                let out = stacked::down_gated(&started.inner, &started.opened, picked, down)?;
                mark("experts: shared expert", &out)?;
                return Ok(out);
            }
            if x.ndim() == 2 && (1..=*upto).contains(&x.shape()[0]) && x.dtype() == Some(self.dtype) && same {
                let inner = stacked::gate_up_single(x, gate, up)?;
                let out = stacked::down_gated(&inner, &self.shared_gate.forward(x)?, picked, down)?;
                mark("experts: shared expert", &out)?;
                return Ok(out);
            }
        }
        let inner = fused(&self.fused.swiglu, &[&self.shared.gate.forward(x)?, &self.shared.up.forward(x)?])?;
        let shared = fused(&self.fused.gate, &[&self.shared_gate.forward(x)?, &self.shared.down.forward(&inner)?])?;
        mark("experts: shared expert", &shared)?;
        match picked {
            Some(picked) => picked.add(&shared),
            None => Ok(shared),
        }
    }
}

impl Parameters for Experts {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        self.router.parameters_under("gate", visit);
        // experts read where they lie in a file are no parameters in memory
        if let Some([gate, up, down]) = &self.stacks {
            gate.parameters_under("switch_mlp.gate_proj", visit);
            up.parameters_under("switch_mlp.up_proj", visit);
            down.parameters_under("switch_mlp.down_proj", visit);
        }
        if let Some([gate, up, down]) = &self.coded {
            gate.parameters_under("switch_mlp.gate_proj", visit);
            up.parameters_under("switch_mlp.up_proj", visit);
            down.parameters_under("switch_mlp.down_proj", visit);
        }
        self.shared.gate.parameters_under("shared_expert.gate_proj", visit);
        self.shared.up.parameters_under("shared_expert.up_proj", visit);
        self.shared.down.parameters_under("shared_expert.down_proj", visit);
        self.shared_gate.parameters_under("shared_expert_gate", visit);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use mlx_rt::trellis::Manifest;
    use mlx_rt::{random, Array, Dtype, Params};

    use super::super::config::Config;
    use super::super::hyper::Fused;
    use super::Experts;

    const WIDTH: i32 = 256;
    const EXPERTS: i32 = 8;

    fn config() -> Config {
        let text = serde_json::json!({
            "model_type": "qwen4_moe_text",
            "hidden_size": WIDTH, "num_hidden_layers": 1, "vocab_size": 300, "rms_norm_eps": 1e-6,
            "layer_types": ["full_attention"],
            "hc_count": 4, "hc_lowrank": 64,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "type": "default",
                "mrope_section": [2, 1, 1], "mrope_interleaved": true},
            "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16,
            "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "output_gate_type": "sigmoid",
            "num_experts": EXPERTS, "num_experts_per_tok": 2, "moe_intermediate_size": WIDTH,
            "shared_expert_intermediate_size": 64,
            "indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 16, "indexer_compress_ratio": 4,
            "indexer_kv_heads": 1,
            "ple_layer_ids": [], "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 50,
            "make_ngram_vocab_size_divisible_by": 64, "split_ngram_parts": 3,
            "ple_embed_dim": 128, "ple_conv_kernel_size": 4,
            "eos_token_id": 299, "tie_word_embeddings": false
        });
        Config::from_json(&text.to_string()).unwrap()
    }

    /// The arrays of one layer's experts: the three stacks in codes of noise, 3 bits a weight,
    /// and the router and shared expert as plain matrices. `up_signs` are the signs of the up
    /// projection's rotation when they are not the gate's.
    fn arrays(up_signs: Option<[u32; 8]>) -> (HashMap<String, Array>, Manifest) {
        let mut seed = 0u64;
        let mut key = || {
            seed += 1;
            random::key(seed).unwrap()
        };
        let mut arrays = HashMap::new();
        let mut plain = |name: &str, shape: &[i32], scale: f32, key: Array| {
            arrays.insert(name.to_string(), random::normal(shape, Dtype::Float32, 0.0, scale, Some(&key)).unwrap());
        };
        plain("gate.weight", &[EXPERTS, WIDTH], 0.5, key());
        plain("shared_expert_gate.weight", &[1, WIDTH], 0.1, key());
        plain("shared_expert.gate_proj.weight", &[64, WIDTH], 0.06, key());
        plain("shared_expert.up_proj.weight", &[64, WIDTH], 0.06, key());
        plain("shared_expert.down_proj.weight", &[WIDTH, 64], 0.12, key());
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut word = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 32) as u32
        };
        let signs: [u32; 8] = std::array::from_fn(|_| word());
        let mut tensors = serde_json::Map::new();
        for name in ["gate_proj", "up_proj", "down_proj"] {
            let words: Vec<u32> = (0..EXPERTS * WIDTH * 24).map(|_| word()).collect();
            let at = format!("switch_mlp.{name}");
            arrays.insert(format!("{at}.tq_words"), Array::from_slice(&words, &[EXPERTS, WIDTH, 1, 24]).unwrap());
            let scales = random::uniform(&[EXPERTS, WIDTH, 1], Dtype::Float32, 0.01, 0.03, Some(&key())).unwrap();
            arrays.insert(format!("{at}.tq_scale"), scales.astype(Dtype::Float16).unwrap());
            let signs = match (name, up_signs) {
                ("up_proj", Some(other)) => other,
                _ => signs,
            };
            arrays.insert(format!("{at}.tq_sign"), Array::from_slice(&signs, &[8]).unwrap());
            tensors.insert(
                name.to_string(),
                serde_json::json!({
                    "logical_shape": [EXPERTS, WIDTH, WIDTH], "encoding": "trellis", "bits": 3,
                    "words": format!("{at}.tq_words"), "scales": format!("{at}.tq_scale"),
                    "rotation": format!("{at}.tq_sign"), "source": name, "source_rows": [0, WIDTH],
                    "target": format!("{at}.weight"),
                }),
            );
        }
        let lut = random::normal(&[4096, 2], Dtype::Float32, 0.0, 1.0, Some(&key())).unwrap();
        arrays.insert("shared.trellis_lut".to_string(), lut.astype(Dtype::Float16).unwrap());
        let manifest = serde_json::json!({
            "format": "mlxrt.trellis", "version": 1, "profile": "row256-v2-l12-le", "requires": [],
            "lut": "shared.trellis_lut", "model_type": "qwen4_moe", "tensors": tensors,
        });
        (arrays, Manifest::from_json(&manifest.to_string()).unwrap())
    }

    fn load(up_signs: Option<[u32; 8]>, change: impl FnOnce(&mut Config)) -> mlx_rt::Result<Experts> {
        let (arrays, manifest) = arrays(up_signs);
        let mut config = config();
        change(&mut config);
        let fused = Fused::new(Dtype::Float32, 4)?;
        Experts::load(&Params::new(arrays).with_trellis(manifest), &config, Dtype::Float32, &fused, None)
    }

    /// Experts kept as codes give what the same codes decoded to plain stacks when the model is
    /// loaded give, to the rounding of products computed in another basis: for a step of one
    /// token and of three (their products computed from the codes, by the kernels for a step and
    /// by [`Trellis::products`]), and for 16 and 40 tokens (every expert decoded), in the order
    /// of the tokens and in the order of the experts.
    #[test]
    fn experts_in_codes_give_what_their_plain_stacks_give() {
        let dense = load(None, |config| config.experts_trellis_dense = true).unwrap();
        assert!(dense.coded.is_none() && dense.stacks.is_some());
        // in the order of the experts by the kernels for tiles, or from every expert decoded, and
        // in the order of the tokens
        for (sorted_from, tiles, stacked_upto) in [(3, true, 8), (3, false, 8), (i32::MAX, true, 8), (3, true, 0)] {
            let coded = load(None, |config| {
                config.experts_sorted_from = sorted_from;
                config.experts_tiles = tiles;
                config.experts_stacked_upto = stacked_upto;
            })
            .unwrap();
            assert!(coded.coded.is_some() && coded.stacks.is_none());
            assert_eq!(coded.coded_tiles.is_some(), tiles);
            assert_eq!(coded.coded_step.is_some(), stacked_upto > 0);
            for (tokens, seed) in [(1, 31), (3, 32), (16, 33), (40, 34)] {
                let key = random::key(seed).unwrap();
                let x = random::normal(&[tokens, WIDTH], Dtype::Float32, 0.0, 1.0, Some(&key)).unwrap();
                for step in [false, true] {
                    let want = dense.forward_in(&x, step).unwrap().to_vec_f32().unwrap();
                    let got = coded.forward_in(&x, step).unwrap().to_vec_f32().unwrap();
                    let size = want.iter().fold(0f32, |size, v| size.max(v.abs()));
                    let apart = want.iter().zip(&got).fold(0f32, |apart, (a, b)| apart.max((a - b).abs()));
                    assert!(size > 0.01, "{tokens} tokens: outputs of {size}");
                    assert!(
                        apart <= 2e-4 * size,
                        "{tokens} tokens, sorted from {sorted_from}, tiles {tiles}, step kernels up to {stacked_upto}: {apart} of {size}"
                    );
                }
            }
        }
    }

    /// A pass rotates its input once for the gate and up projections: a checkpoint that stores
    /// the two under different signs is refused when it is loaded.
    #[test]
    fn gate_and_up_under_different_rotations_are_refused() {
        let other = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let error = load(Some(other), |_| ()).err().unwrap();
        assert!(error.message().contains("different rotations"), "{}", error.message());
        // decoded whole, each matrix undoes its own rotation
        assert!(load(Some(other), |config| config.experts_trellis_dense = true).is_ok());
    }
}
