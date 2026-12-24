//! The experts left in files and read where they lie: no stack of a layer is in memory, and a
//! token's experts are computed from arrays over the pages of a file ([`mlx_rt::MappedPool`]).
//!
//! The stacks hold most of the model (13.5 GiB of Qwen4-35B-A3B's 31), and a token uses 8 of a
//! layer's 256 experts. The pages an expert is read from are the system's copy of the file, not
//! memory of the process; how many experts stay in use is a limit the caller sets
//! ([`ExpertFiles::limit`]), past which the experts used least recently are let go and their
//! pages given back to the system.
//!
//! # The files
//!
//! The arrays of a checkpoint do not start on page boundaries, which arrays over a file need.
//! The experts are written once to files of their own, one per layer (`layer-<n>.rows` in
//! [`ExpertFiles::dir`]), an expert's nine arrays one after the other
//! ([`mlx_rt::StoredArrays::pack_rows`]); a layer whose file is there is not written again.
//!
//! # The pass
//!
//! The picked experts are read on the host, so every layer evaluates what came before it. The
//! (token, expert) pairs are computed expert by expert, each expert's tokens in one product with
//! its matrices, and the outputs are summed as [`super::moe`] sums those of a prompt chunk.
//!
//! # Slots
//!
//! With [`Config::experts_slots`] the picked experts are put in the slots of stacks
//! ([`mlx_rt::MappedSlots`]) and the pairs are computed as those of experts in memory are, with
//! the slot of each pair in place of its expert: three products a layer whatever the number of
//! experts, where one expert after the other is three products an expert. A layer keeps
//! [`ExpertFiles::limit`] divided by the layers and the bytes of an expert in slots; a pass that
//! picks more experts than that (a prompt chunk picks most of a layer's) has stacks as long as
//! it needs for as long as it is computed. The picked experts are still read on the host.
//!
//! A step of one token gains nothing from slots: it picks 8 experts a layer, and every one that
//! is not in a slot has the stacks made anew. [`Config::experts_slots_from`] above 1 gives the
//! slots to the passes of that many tokens or more (the pieces of prompts) and leaves the
//! others to the experts read one after the other. The limit is then that of the experts read
//! one after the other, as without slots; the slots keep nothing between passes, and what a
//! pass has in them, one layer's picked experts at a time, is in use on top of the limit until
//! the next layer's are placed, or the next pass of few tokens begins. Left at 0, it is
//! [`SLOTS_FROM`] tokens under a limit, and every pass where the limit leaves every expert a
//! slot of its own.
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Duration;

use mlx_rt::moe::SwitchLinear;
use mlx_rt::{
    concatenate, Array, Dtype, Error, Linear, MappedPool, MappedRows, MappedSlots, Params, Quantization, Result,
    StoredArrays,
};

use super::config::Config;
use super::hyper::{fused, Fused};
use super::{experts_kernel, moe_kernel};

/// From how many tokens a pass takes the slots when [`Config::experts_slots_from`] leaves the
/// choice and the limit does not hold every expert: below it, a pass picks so few experts that
/// computing them one after the other is faster than stacking them.
pub const SLOTS_FROM: i32 = 32;

/// Where the experts' files are, and how much of them stays in use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertFiles {
    /// The directory of the files; made, and the files written, where they are missing.
    pub dir: PathBuf,
    /// The bytes of experts in use past which those used least recently are let go;
    /// `u64::MAX` for no limit.
    ///
    /// Counted: the experts' arrays as the files have them, each padded to whole pages. Read
    /// where they lie those are pages of the system's copy of the files, which the system does
    /// not count as memory of the process; with [`Config::experts_slots_copied`] they are
    /// memory of the process. Not counted: the experts of the pass being computed beyond the
    /// limit (a prompt chunk picks most of a layer's experts, and they stay in use until the
    /// layer is computed), the rest of the model, and what MLX keeps of buffers it has freed
    /// ([`mlx_rt::memory`]).
    ///
    /// With [`Config::experts_slots`] and no limit, or one that every expert fits in, every
    /// expert has a slot of its own and nothing is asked of the host: the experts are computed
    /// as those in memory are, from the pages of the files. Under a limit the slots are for the
    /// passes of [`Config::experts_slots_from`] tokens or more ([`SLOTS_FROM`] unless it is
    /// set): the limit is for the experts read one after the other, and a layer's slots hold
    /// what a pass picks only while it is computed, at most a layer's experts on top of the
    /// limit. With [`Config::experts_slots_from`] 1 every pass has the slots: every layer has
    /// the same share of the limit, and no fewer slots than a token picks experts.
    ///
    /// The pages of experts in use are kept in memory by the system for as long as they are in
    /// use (wired), without counting as memory of the process: the limit is what bounds them,
    /// not the process's footprint.
    ///
    /// Left at `u64::MAX`, a limit is chosen where the experts do not fit the machine
    /// ([`ExpertFiles::limit_for`], [`Config::experts_memory`]); the one in force is the
    /// model's pool's ([`mlx_rt::MappedPool::limit`]).
    pub limit: u64,
}

impl ExpertFiles {
    /// The limit chosen for `experts` bytes of experts on a machine with `memory` bytes of
    /// memory where the caller sets none: none (`u64::MAX`) where the experts take half the
    /// memory at most, and three quarters of the memory where they take more.
    ///
    /// Without a limit every expert stays in use once it was used, and the experts end up
    /// holding as much memory as their files are long. Qwen4-35B-A3B's 13.4 GiB do that in
    /// 32 GB with room for the rest; in 16 GB they leave none, and the system pages them in
    /// and out within a pass. With the 12 GiB chosen here for that machine (an Apple M2)
    /// nothing was swapped out; against limits of 4 and 6.75 GB, the experts in slots read
    /// prompts and took steps as fast, and the experts read one after the other took a step
    /// in 75 to 78 ms where they took 85 to 91, and read a prompt in pieces of 512 tokens at
    /// 50 tokens a second where they read 59.
    pub fn limit_for(experts: u64, memory: u64) -> u64 {
        match experts <= memory / 2 {
            true => u64::MAX,
            false => memory / 4 * 3,
        }
    }
}

/// The files and the pool the layers of one model share.
pub(crate) struct MappedSource<'a> {
    files: &'a ExpertFiles,
    stored: &'a StoredArrays,
    pub(crate) pool: MappedPool,
    layers: Rc<Layers>,
    /// The limit in force, once the first layer's file told how long the experts are
    limit: Cell<Option<u64>>,
}

/// What the layers opened from one source know of each other, to ask for the experts of the
/// layer after them ahead of its pass ([`Config::experts_ahead`]): each layer's file, and the
/// experts its last pass picked, each once and in order.
#[derive(Default)]
struct Layers {
    rows: RefCell<Vec<MappedRows>>,
    last: RefCell<Vec<Vec<u32>>>,
}

/// The share of a token's experts that the token before it picked in the same layer, about:
/// what asking for a layer's last picks ahead of a pass of few tokens is worth. Counted on
/// Qwen4-35B-A3B over the 256 steps of a generation (the example's `--shared`): 37 %.
const PICKED_AGAIN: f32 = 0.37;

impl<'a> MappedSource<'a> {
    pub(crate) fn new(files: &'a ExpertFiles, stored: &'a StoredArrays) -> Result<MappedSource<'a>> {
        std::fs::create_dir_all(&files.dir).map_err(|e| Error::new(format!("{}: {e}", files.dir.display())))?;
        let pool = MappedPool::new(files.limit);
        Ok(MappedSource { files, stored, pool, layers: Rc::default(), limit: Cell::new(None) })
    }

    /// The limit in force: the caller's, or where there is none the one chosen for the
    /// machine's memory and the experts of all the layers, each as long as `rows`. The pool
    /// has it from the first layer on.
    fn limit(&self, rows: &MappedRows, config: &Config) -> Result<u64> {
        if let Some(limit) = self.limit.get() {
            return Ok(limit);
        }
        let limit = match (self.files.limit, config.experts_memory) {
            (u64::MAX, u64::MAX) => u64::MAX,
            (u64::MAX, memory) => {
                let memory = match memory {
                    0 => mlx_rt::memory::physical()? as u64,
                    memory => memory,
                };
                let experts = config.layers.max(1) as u64 * rows.rows() as u64 * rows.row_bytes() as u64;
                ExpertFiles::limit_for(experts, memory)
            }
            (limit, _) => limit,
        };
        self.pool.set_limit(limit);
        self.limit.set(Some(limit));
        Ok(limit)
    }

    /// The experts of layer `layer`, whose stacks are under `stacks` in the checkpoint; the
    /// stacks' arrays are declared left alone.
    pub(crate) fn open(
        &self,
        stacks: &Params,
        names: &[&str; 3],
        layer: usize,
        config: &Config,
    ) -> Result<MappedStacks> {
        let experts = config.experts;
        let mut schemes = Vec::new();
        let mut arrays = Vec::new();
        for name in names {
            let stack = stacks.sub(name);
            let scheme = stack.quantization()?;
            let Some(scheme @ Quantization::Affine { .. }) = scheme else {
                return Err(Error::new(format!(
                    "{}: experts are read from files when packed with biases only",
                    stack.path()
                )));
            };
            schemes.push(scheme);
            for piece in ["weight", "scales", "biases"] {
                arrays.push(format!("{}.{piece}", stack.path()));
            }
            stacks.ignore(name);
        }
        let file = self.files.dir.join(format!("layer-{layer}.rows"));
        if !file.exists() {
            let partial = file.with_extension("partial");
            let names: Vec<&str> = arrays.iter().map(String::as_str).collect();
            self.stored.pack_rows(&names, &partial)?;
            std::fs::rename(&partial, &file).map_err(|e| Error::new(format!("{}: {e}", file.display())))?;
        }
        self.pool.set_reading(config.experts_reading);
        let rows = self.pool.open(&file)?;
        if rows.rows() != experts as usize || rows.names() != arrays {
            return Err(Error::new(format!("{} is not of this checkpoint's layer {layer}", file.display())));
        }
        // a layer's share of the limit, in experts
        let share = self.limit(&rows, config)? / config.layers.max(1) as u64 / rows.row_bytes().max(1) as u64;
        let slots_from = match config.experts_slots_from {
            from if from >= 1 => from,
            // every expert has a slot of its own: nothing is gained by reading any one by one
            _ if share >= rows.rows() as u64 => 1,
            _ => SLOTS_FROM,
        };
        let slots = match config.experts_slots {
            true => {
                // a layer's share of the limit, and no fewer than one token's experts; nothing
                // where the passes of few tokens have the limit for experts read one by one
                let keep = match slots_from > 1 {
                    true => 0,
                    false => (share as usize).max(config.experts_per_token as usize),
                };
                Some(rows.slots(keep, config.experts_slots_copied)?)
            }
            false => None,
        };
        let pool = self.pool.clone();
        let (slots_cached, overlap) = (config.experts_slots_cached, config.experts_overlap);
        let schemes = [schemes[0], schemes[1], schemes[2]];
        let ahead = Ahead {
            layers: self.layers.clone(),
            at: self.layers.rows.borrow().len(),
            from: config.experts_ahead,
            within: Duration::from_millis(config.experts_ahead_within_ms as u64),
            per_token: config.experts_per_token,
        };
        self.layers.rows.borrow_mut().push(rows.clone());
        self.layers.last.borrow_mut().push(Vec::new());
        let (together, fits) = (config.experts_together, Cell::new(None));
        Ok(MappedStacks { rows, schemes, slots, slots_from, slots_cached, overlap, together, fits, ahead, pool })
    }
}

/// The experts of one layer.
pub(crate) struct MappedStacks {
    rows: MappedRows,
    schemes: [Quantization; 3],
    /// The experts in slots of stacks, with [`Config::experts_slots`]
    slots: Option<MappedSlots>,
    /// From how many tokens a pass takes the slots ([`Config::experts_slots_from`])
    slots_from: i32,
    /// The share of a pass's experts that must be in the file cache for it to take the slots
    /// ([`Config::experts_slots_cached`])
    slots_cached: f32,
    /// Whether the experts in the file cache are computed while the others are read
    /// ([`Config::experts_overlap`])
    overlap: bool,
    /// Whether a step's experts are computed together ([`Config::experts_together`]), and
    /// whether the kernel that does it takes this layer's experts, once that is known
    together: bool,
    fits: Cell<Option<bool>>,
    ahead: Ahead,
    pool: MappedPool,
}

/// How a layer asks for the experts of the layer after it ahead of that layer's pass
/// ([`Config::experts_ahead`]).
struct Ahead {
    layers: Rc<Layers>,
    /// Which of the layers this is
    at: usize,
    /// How likely an expert must be picked to be asked for; 0 asks for none
    from: f32,
    within: Duration,
    per_token: i32,
}

impl Ahead {
    /// After a pass of `tokens` tokens has taken its experts, `picked`, each once and in
    /// order: remembers them, and asks for those the layer after this one is likely to pick in
    /// the same pass (the first layer's, from the last layer, for the pass after). A pass of
    /// many tokens picks most of a layer's experts, whichever: all of them are asked for where
    /// experts picked evenly would each be picked with the probability asked. Otherwise the
    /// experts the layer picked last time are, where [`PICKED_AGAIN`] is likely enough.
    fn ask(&self, tokens: i32, picked: impl FnOnce() -> Vec<u32>) -> Result<()> {
        if self.from <= 0.0 {
            return Ok(());
        }
        self.layers.last.borrow_mut()[self.at] = picked();
        let rows = self.layers.rows.borrow();
        let after = (self.at + 1) % rows.len();
        let experts = rows[after].rows();
        let spread = 1.0 - (1.0 - self.per_token as f32 / experts as f32).powi(tokens);
        if spread >= self.from {
            return rows[after].ahead(&(0..experts as u32).collect::<Vec<_>>(), self.within);
        }
        let last = self.layers.last.borrow();
        match PICKED_AGAIN >= self.from && !last[after].is_empty() {
            true => rows[after].ahead(&last[after], self.within),
            false => Ok(()),
        }
    }
}

impl MappedStacks {
    /// With [`Config::experts_slots`]: the picked experts, `[tokens, k]`, put in slots, as the
    /// three stacks to pick them from and the slot of each pick, `[tokens, k]`. What is
    /// computed from the stacks is given to [`MappedStacks::read_by`]. `None` for a pass of
    /// fewer tokens than take the slots, which is computed one expert after the other: the
    /// slots that passes before it filled are given up first.
    pub(crate) fn placed(&self, experts: &Array) -> Result<Option<([SwitchLinear; 3], Array)>> {
        let Some(slots) = &self.slots else { return Ok(None) };
        if experts.shape().first().copied().unwrap_or(0) < self.slots_from {
            self.pool.trim_slots()?;
            return Ok(None);
        }
        let stacks = |stacks: &[Array]| -> Result<[SwitchLinear; 3]> {
            let stack = |stack: usize| {
                let piece = |i: usize| stacks[stack * 3 + i].clone();
                SwitchLinear::quantized(piece(0), piece(1), Some(piece(2)), None, self.schemes[stack])
            };
            Ok([stack(0)?, stack(1)?, stack(2)?])
        };
        // every expert in the slot of its number: the picks are the slots, and stay on the device
        if let Some(whole) = slots.whole()? {
            return Ok(Some((stacks(&whole)?, experts.clone())));
        }
        let picks: Vec<u32> = experts.astype(Dtype::Uint32)?.reshape(&[-1])?.to_vec()?;
        if self.slots_cached > 0.0 {
            // too few of the picked experts are in the file cache: one after the other
            let mut distinct = picks.clone();
            distinct.sort_unstable();
            distinct.dedup();
            let cached = self.rows.cached(&distinct)?;
            if (cached as f32) < self.slots_cached * distinct.len() as f32 {
                self.pool.trim_slots()?;
                return Ok(None);
            }
        }
        let placed = slots.place(&picks)?;
        self.ahead.ask(experts.shape()[0], || {
            let mut distinct = picks.clone();
            distinct.sort_unstable();
            distinct.dedup();
            distinct
        })?;
        let slots = Array::from_slice(&placed.slots, &experts.shape())?;
        Ok(Some((stacks(&placed.stacks)?, slots)))
    }

    /// How many experts the layer has.
    pub(crate) fn experts(&self) -> usize {
        self.rows.rows()
    }

    /// Says that `result` was computed from the stacks [`MappedStacks::placed`] gave last.
    pub(crate) fn read_by(&self, result: &Array) -> Result<()> {
        match &self.slots {
            Some(slots) => slots.read_by(result),
            None => Ok(()),
        }
    }

    /// The outputs of the experts `picks` of one token for `x`, `[picks, hidden]` in the order
    /// of the picks, computed by [`experts_kernel`]: the gate and up products of all of them in
    /// one call and their down products in another, in place of three products an expert. The
    /// same values bit for bit. `None` where the kernel does not take the experts: not eight of
    /// them, sizes or a packing it does not compute, or rows the device has not as one buffer
    /// each.
    fn together(&self, x: &Array, picks: &[u32], distinct: &[u32], fused_ops: &Fused) -> Result<Option<Array>> {
        let [gate, up, down] = self.schemes;
        let fits = self.fits.get() != Some(false);
        if !fits || picks.len() != experts_kernel::EXPERTS || distinct.len() != picks.len() {
            return Ok(None);
        }
        // taken into use in the order they are when computed one after the other
        let mut taken: Vec<(u32, Option<Array>)> = Vec::with_capacity(distinct.len());
        let mut sizes = None;
        for &expert in distinct {
            let pieces = self.rows.row(expert as usize)?;
            sizes = Some((pieces[1].shape(), pieces[7].shape(), pieces[1].dtype()));
            taken.push((expert, self.rows.bytes(expert as usize)));
        }
        let Some((inner_by_groups, hidden_by_groups, packed)) = sizes else { return Ok(None) };
        let (&[inner, _], &[hidden, _]) = (&inner_by_groups[..], &hidden_by_groups[..]) else { return Ok(None) };
        // what does not change from one step to the next is asked once
        let fits = x.shape() == [1, hidden]
            && packed.is_some()
            && packed == x.dtype()
            && gate == up
            && experts_kernel::fits(hidden, inner, gate)
            && experts_kernel::fits(inner, hidden, down);
        self.fits.set(Some(fits));
        if !fits {
            return Ok(None);
        }
        let row = |expert: &u32| taken.iter().find(|(taken, _)| taken == expert).and_then(|(_, bytes)| bytes.clone());
        let Some(rows) = picks.iter().map(row).collect::<Option<Vec<Array>>>() else { return Ok(None) };
        let at = self.rows.places();
        let places = |stack: usize| [at[stack * 3], at[stack * 3 + 1], at[stack * 3 + 2]];
        let count = picks.len() as i32;
        let both = experts_kernel::products(x, &rows, &[places(0), places(1)], hidden, inner, gate, false)?;
        let inner_values =
            fused(&fused_ops.swiglu, &[&both.slice_axis(0, 0, count, 1)?, &both.slice_axis(0, count, 2 * count, 1)?])?;
        experts_kernel::products(&inner_values, &rows, &[places(2)], inner, hidden, down, true).map(Some)
    }

    /// The picked experts' outputs summed by their weights, `[tokens, hidden]`: `x` is
    /// `[tokens, hidden]`, `experts` and `weights` `[tokens, k]`.
    ///
    /// `behind` is work of the layer that needs no picks. It is sent to the device behind the
    /// picks, and computed while the picks are read here and the products are built.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        x: &Array,
        experts: &Array,
        weights: &Array,
        fused_ops: &Fused,
        kernel: bool,
        dtype: Dtype,
        behind: &Array,
    ) -> Result<Array> {
        let [tokens, k] = experts.shape()[..] else { return Err(Error::new("the picked experts are [tokens, k]")) };
        let hidden = x.shape()[1];
        let picked = experts.astype(Dtype::Uint32)?.reshape(&[-1])?;
        // the picks first and alone, so that they are there as early as they can be
        mlx_rt::async_eval(&[&picked])?;
        mlx_rt::async_eval(&[behind])?;
        let picks: Vec<u32> = picked.to_vec()?;
        // the pairs in the order of their experts, and where each pair is in that order
        let mut order: Vec<u32> = (0..picks.len() as u32).collect();
        order.sort_by_key(|&pair| picks[pair as usize]);
        let mut place = vec![0u32; picks.len()];
        for (at, &pair) in order.iter().enumerate() {
            place[pair as usize] = at as u32;
        }
        // the experts of the pass, each once: looked up in the file cache together
        let mut distinct: Vec<u32> = order.iter().map(|&pair| picks[pair as usize]).collect();
        distinct.dedup();
        let bringing = match self.overlap {
            true => Some(self.rows.begin(&distinct)?),
            false => {
                self.rows.bring(&distinct)?;
                None
            }
        };
        probe_picks(self.ahead.at, tokens, &distinct);
        self.ahead.ask(tokens, || distinct.clone())?;
        let weights = match weights.dtype() == Some(dtype) {
            true => weights.clone(),
            false => weights.astype(dtype)?,
        };
        // a step of one token whose experts are all there: their products in two calls
        if tokens == 1 && self.together && bringing.as_ref().is_none_or(|bringing| bringing.missing.is_empty()) {
            if let Some(outputs) = self.together(x, &picks, &distinct, fused_ops)? {
                return match kernel && outputs.dtype() == Some(dtype) {
                    true => moe_kernel::weighted_sum(&outputs, &weights, None, hidden),
                    false => {
                        outputs.reshape(&[tokens, k, hidden])?.mul(&weights.expand_dims(-1)?)?.sum(Some(-2), false)
                    }
                };
            }
        }
        // every expert, and where its pairs begin and end in their order
        let mut groups: Vec<(u32, usize, usize)> = Vec::with_capacity(distinct.len());
        let mut start = 0;
        while start < order.len() {
            let expert = picks[order[start] as usize];
            let end = start + order[start..].iter().take_while(|&&pair| picks[pair as usize] == expert).count();
            groups.push((expert, start, end));
            start = end;
        }
        let output = |&(expert, start, end): &(u32, usize, usize)| -> Result<Array> {
            let rows: Vec<i32> = order[start..end].iter().map(|&pair| (pair / k as u32) as i32).collect();
            let all = rows.len() == tokens as usize && rows.iter().enumerate().all(|(i, &row)| row == i as i32);
            let xs = match all {
                true => x.clone(),
                false => x.take(&Array::from_slice(&rows, &[rows.len() as i32])?, 0)?,
            };
            let pieces = self.rows.row(expert as usize)?;
            let layer = |stack: usize| {
                let piece = |i: usize| pieces[stack * 3 + i].clone();
                Linear::quantized(piece(0), piece(1), Some(piece(2)), None, self.schemes[stack])
            };
            let inner = fused(&fused_ops.swiglu, &[&layer(0)?.forward(&xs)?, &layer(1)?.forward(&xs)?])?;
            layer(2)?.forward(&inner)
        };
        let mut outputs: Vec<Option<Array>> = vec![None; groups.len()];
        if let Some(bringing) = bringing.filter(|bringing| !bringing.missing.is_empty()) {
            // the experts that lack nothing are computed while the others are read: the
            // same products, begun earlier
            for (group, output_of) in groups.iter().zip(&mut outputs) {
                if bringing.missing.binary_search(&group.0).is_err() {
                    *output_of = Some(output(group)?);
                }
            }
            let ready: Vec<&Array> = outputs.iter().flatten().collect();
            if !ready.is_empty() {
                mlx_rt::async_eval(&ready)?;
            }
            bringing.wait()?;
        }
        for (group, output_of) in groups.iter().zip(&mut outputs) {
            if output_of.is_none() {
                *output_of = Some(output(group)?);
            }
        }
        let mut outputs: Vec<Array> = outputs.into_iter().flatten().collect();
        let outputs = match outputs.len() {
            1 => outputs.remove(0),
            _ => concatenate(&outputs.iter().collect::<Vec<_>>(), 0)?,
        };
        let place = Array::from_slice(&place, &[place.len() as i32])?;
        match kernel && outputs.dtype() == Some(dtype) {
            true => moe_kernel::weighted_sum(&outputs, &weights, Some(&place), hidden),
            false => outputs
                .take(&place, 0)?
                .reshape(&[tokens, k, hidden])?
                .mul(&weights.expand_dims(-1)?)?
                .sum(Some(-2), false),
        }
    }
}

thread_local! {
    static PICKS: RefCell<Option<std::io::BufWriter<std::fs::File>>> = RefCell::new(
        std::env::var_os("MLX_RT_PROBE_PICKS")
            .and_then(|path| std::fs::File::create(path).ok())
            .map(std::io::BufWriter::new),
    );
}

/// Probe: with `MLX_RT_PROBE_PICKS=<file>`, a line a layer's pass: the layer, the tokens of the
/// pass, and the experts taken into use, in the order they are taken.
fn probe_picks(layer: usize, tokens: i32, distinct: &[u32]) {
    use std::io::Write;
    PICKS.with(|picks| {
        if let Some(out) = picks.borrow_mut().as_mut() {
            let experts: Vec<String> = distinct.iter().map(u32::to_string).collect();
            let _ = writeln!(out, "{layer} {tokens} {}", experts.join(" "));
        }
    });
}

/// Probe: writes out what [`probe_picks`] holds.
pub fn probe_flush() {
    use std::io::Write;
    PICKS.with(|picks| {
        if let Some(out) = picks.borrow_mut().as_mut() {
            let _ = out.flush();
        }
    });
}
