//! The Qwen4 text model: layers over a hyper state of several streams, each layer a mixer (a
//! gated delta layer or attention over selected blocks) and a mixture of experts, both read and
//! written through hyper-connections; one layer with an n-gram table; a last hyper-connection
//! that mixes the streams for the output head.
//!
//! After `Qwen4ExpDecoderLayer` and `Qwen4ExpModel` of the reference implementation (mlx-vlm,
//! `mlx_vlm/models/qwen4_exp/language.py`; MIT license, Copyright Prince Canuma and
//! contributors, https://github.com/Blaizzy/mlx-vlm). The model runs over the flat tokens of a
//! batch with a paged cache ([`mlx_rt::serve`]); the multi-token-prediction head of a checkpoint
//! is not read.
use mlx_rt::lora::AdapterSet;
use mlx_rt::serve::{Batch, CacheView, LayerCache, Pick};
use mlx_rt::{Array, Cx, Dtype, Embedding, Error, Linear, Parameters, Params, Result, StoredArrays};

use super::config::Config;
use super::dflash::{Dflash, Drafted};
use super::hyper::{Fused, Hyper};
use super::lastkv::LastKvAdapters;
use super::load::Layout;
use super::mapped::{ExpertFiles, MappedSource};
use super::moe::Experts;
use super::mtp::Mtp;
use super::ple::{Ple, Table, TableOptions};
use super::qsa::{Qsa, QsaCache, Selection};
use super::shortlist::{Shortlist, ShortlistUse};
use crate::qwen35::model::{DeltaDims, Fused as DeltaFused, GatedDelta};

/// What a layer mixes positions with, and where its state is in the batch's cache.
#[allow(clippy::large_enum_variant)]
pub enum Mixer {
    Delta { layer: GatedDelta, state: usize },
    Qsa { layer: Qsa, cache: QsaCache },
}

pub struct Layer {
    pub mixer: Mixer,
    /// The n-gram layer, with its state's place in the cache
    pub table: Option<(Ple, usize)>,
    pub experts: Experts,
    before_mixer: Hyper,
    before_experts: Hyper,
}

/// How far the tokens of a pass were from the discrete choices going another way in a layer,
/// for checks against another implementation: float32 arrays of `[tokens]`.
///
/// `mark`, if set, is called after each part of the layer with the part's name and what it
/// built, for a profile that evaluates part by part: `table`, `mix before mixer`, `delta` or
/// `attention`, `add after mixer`, `mix before experts`, `experts`, `add after experts`.
#[derive(Default)]
pub struct Probe<'a> {
    pub mark: Option<Mark<'a>>,
    /// The probability of a token's last picked expert less that of the best one left out
    pub experts: Option<Array>,
    /// The score of the last block a token's attention selected less that of the best one left
    /// out; `None` for a gated delta layer and where every position was read
    pub blocks: Option<Array>,
    /// The blocks each token's attention selected, int32 `[tokens, top]` in no order, -1 where a
    /// token has fewer; `None` where `blocks` is
    pub picked: Option<Array>,
}

/// What a profile is called with: a part's name and the array it built.
pub type Mark<'a> = &'a mut dyn FnMut(&'static str, &Array) -> Result<()>;

impl Layer {
    /// The hyper state after the layer, for the flat tokens of a batch: `h` is `[tokens, streams
    /// * hidden]`, `positions` `[tokens]`.
    pub fn forward_batch(
        &self,
        h: &Array,
        positions: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
    ) -> Result<Array> {
        Ok(self.forward_probed(h, None, None, positions, batch, cache, None)?.0)
    }

    /// The connection that reads the hyper state first, if the layer changes nothing before it:
    /// the layer before can hand over that connection's norm with the state.
    pub fn reads_first(&self) -> Option<&Hyper> {
        match &self.table {
            None => Some(&self.before_mixer),
            Some(_) => None,
        }
    }

    /// [`Layer::forward_batch`] that fills `probe`. `normed` is the norm of `h` by the layer's
    /// first connection, if the layer before computed it ([`Layer::reads_first`]); `next` is the
    /// connection that reads the result first, and the second result is its norm of the state.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_probed(
        &self,
        h: &Array,
        normed: Option<Array>,
        next: Option<&Hyper>,
        positions: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        probe: Option<&mut Probe<'_>>,
    ) -> Result<(Array, Option<Array>)> {
        self.forward_tapped(h, normed, next, positions, batch, cache, probe, None)
    }

    /// [`Layer::forward_probed`] that also hands over, in `tap`, the stream the layer's mixer
    /// reads, `[tokens, hidden]`: what the layers before made of each position, as a draft model
    /// reads it ([`super::dflash`]).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tapped(
        &self,
        h: &Array,
        normed: Option<Array>,
        next: Option<&Hyper>,
        positions: &Array,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        mut probe: Option<&mut Probe<'_>>,
        tap: Option<&mut Vec<Array>>,
    ) -> Result<(Array, Option<Array>)> {
        let mut mark = |name: &'static str, built: &Array| match probe.as_mut().and_then(|probe| probe.mark.as_mut()) {
            Some(mark) => mark(name, built),
            None => Ok(()),
        };
        let (h, normed) = match &self.table {
            Some((table, state)) => {
                let h = h.add(&table.forward_batch(h, batch, cache, *state)?)?;
                mark("table", &h)?;
                (h, None)
            }
            None => (h.clone(), normed),
        };
        let normed = match normed {
            Some(normed) => normed,
            None => self.before_mixer.norm(&h)?,
        };
        let (x, back) = self.before_mixer.mix_normed(&normed)?;
        let back = back.ok_or_else(|| Error::new("a layer's hyper-connection adds its branch back"))?;
        mark("mix before mixer", &x)?;
        if let Some(tap) = tap {
            tap.push(x.clone());
        }
        let (mixed, name) = match &self.mixer {
            Mixer::Delta { layer, state } => (layer.forward_spans(&x, batch, cache, *state, None)?, "delta"),
            Mixer::Qsa { layer, cache: at } => {
                let mut told = Selection::default();
                let mixed =
                    layer.forward_probed(&x, positions, batch, cache, at, probe.is_some().then_some(&mut told))?;
                if let Some(probe) = probe.as_mut() {
                    probe.blocks = told.gap;
                    probe.picked = told.blocks;
                }
                (mixed, "attention")
            }
        };
        let mut mark = |name: &'static str, built: &Array| match probe.as_mut().and_then(|probe| probe.mark.as_mut()) {
            Some(mark) => mark(name, built),
            None => Ok(()),
        };
        mark(name, &mixed)?;
        let (h, normed) = self.before_mixer.add(&h, &mixed, &back, Some(&self.before_experts))?;
        mark("add after mixer", &h)?;
        let normed = normed.ok_or_else(|| Error::new("a hyper-connection's add gave no norm"))?;
        let (x, back) = self.before_experts.mix_normed(&normed)?;
        let back = back.ok_or_else(|| Error::new("a layer's hyper-connection adds its branch back"))?;
        mark("mix before experts", &x)?;
        let branch = self.experts.forward_in(&x, !batch.has_prompt())?;
        mark("experts", &branch)?;
        let (h, normed) = self.before_experts.add(&h, &branch, &back, next)?;
        mark("add after experts", &h)?;
        if let Some(probe) = probe {
            probe.experts = Some(self.experts.gap(&x)?);
        }
        Ok((h, normed))
    }

    /// The entries of the batch's cache the layer writes.
    fn entries(&self) -> Vec<usize> {
        let mut entries = match &self.mixer {
            Mixer::Delta { state, .. } => vec![*state],
            Mixer::Qsa { cache, .. } => vec![cache.attention, cache.blocks, cache.tail],
        };
        entries.extend(self.table.as_ref().map(|(_, state)| *state));
        entries
    }
}

impl Parameters for Layer {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        match &self.mixer {
            Mixer::Delta { layer, .. } => layer.parameters_under("linear_attn", visit),
            Mixer::Qsa { layer, .. } => layer.parameters_under("self_attn", visit),
        }
        if let Some((table, _)) = &self.table {
            table.parameters_under("ple", visit);
        }
        self.experts.parameters_under("mlp", visit);
        self.before_mixer.parameters_under("attn_hyper_connection", visit);
        self.before_experts.parameters_under("mlp_hyper_connection", visit);
    }
}

/// What [`Model::hidden_with_boundaries`] calls after each layer: the layer's index, then the
/// arrays the pass has built up to there (what the layer wrote to the cache, and the hyper state).
pub type Boundary<'a> = &'a mut dyn FnMut(usize, &[&Array]) -> Result<()>;

/// The input embedding: a row of features for every token.
pub enum Input {
    /// The table in memory
    Memory(Embedding),
    /// The table left in the checkpoint's files, its rows read by token and unpacked as the
    /// table in memory unpacks them ([`Config::embedding_in_files`]): the same values, with
    /// nothing of the table held between two passes. The file's pages the rows lie in are the
    /// system's to keep or drop.
    Files {
        table: mlx_rt::RowTable,
        /// The table's arrays as the table in memory has them: name, shape and element type
        arrays: Vec<(String, Vec<i32>, Dtype)>,
    },
}

impl Input {
    /// The embedding at `embed` of a checkpoint whose files `stored` describes, in memory or
    /// left in the files, and the element type of its rows.
    fn load(embed: &Params, stored: &StoredArrays, in_files: bool) -> Result<(Input, Option<Dtype>)> {
        if !in_files {
            let embedding = Embedding::load(embed)?;
            // the element type of the stream: a packed table unpacks into that of its scales
            let (mut scales, mut weight) = (None, None);
            embedding.parameters(&mut |name, array| match name {
                "scales" => scales = array.dtype(),
                "weight" => weight = array.dtype(),
                _ => {}
            });
            return Ok((Input::Memory(embedding), scales.or(weight)));
        }
        let path = embed.path();
        let name = |array: &str| format!("{path}.{array}");
        let packed = stored.describe(&name("scales")).is_some();
        let table = match (packed, embed.quantization()?) {
            (true, Some(scheme)) => stored.quantized_table(&[path], scheme)?,
            (true, None) => {
                return Err(Error::new(format!("{path} has scales, and no quantization was declared for it")))
            }
            (false, _) => stored.table(&[&name("weight")])?,
        };
        let mut arrays = Vec::new();
        for array in ["weight", "scales", "biases"] {
            if let Some((dtype, shape)) = stored.describe(&name(array)) {
                arrays.push((array.to_string(), shape.iter().map(|&n| n as i32).collect(), dtype));
            }
        }
        let dtype = arrays.iter().find(|(name, ..)| name == if packed { "scales" } else { "weight" });
        let dtype = dtype.map(|&(_, _, dtype)| dtype);
        // the arrays stay in the files: nothing takes them
        embed.ignore("");
        Ok((Input::Files { table, arrays }, dtype))
    }

    /// The rows of the tokens `ids`, `[ids.len(), features]`.
    pub fn rows_of(&self, ids: &[u32]) -> Result<Array> {
        match self {
            Input::Memory(embedding) => {
                let ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
                embedding.rows(&Array::from_i32(&ids, &[ids.len() as i32])?)
            }
            Input::Files { table, .. } => {
                let rows: Vec<u64> = ids.iter().map(|&id| id as u64).collect();
                table.take(&rows)
            }
        }
    }

    /// The rows of the tokens `ids`: the shape of `ids` with the features as a last axis. With
    /// the table in files the ids are read to the host first, which evaluates them.
    pub fn rows(&self, ids: &Array) -> Result<Array> {
        match self {
            Input::Memory(embedding) => embedding.rows(ids),
            Input::Files { table, .. } => {
                let mut shape = ids.shape();
                let rows: Vec<u32> = ids.astype(Dtype::Uint32)?.reshape(&[-1])?.to_vec()?;
                let taken = self.rows_of(&rows)?;
                shape.extend(table.row_shape());
                taken.reshape(&shape)
            }
        }
    }

    /// The rows of the batch's tokens, `[tokens, features]`: from the ids the batch has on the
    /// host when the table is in files, which no step built ahead of its tokens has
    /// ([`Batch::token_ids`]; the model says that it reads them).
    fn of_batch(&self, batch: &Batch) -> Result<Array> {
        match self {
            Input::Memory(embedding) => embedding.rows(batch.tokens()?),
            Input::Files { .. } => self.rows_of(batch.token_ids()),
        }
    }

    /// The table in memory, if it is.
    pub fn in_memory(&self) -> Option<&Embedding> {
        match self {
            Input::Memory(embedding) => Some(embedding),
            Input::Files { .. } => None,
        }
    }
}

pub struct Model {
    pub config: Config,
    /// The element type of the hyper state: that of the embedding table
    pub dtype: Dtype,
    embedding: Input,
    pub layers: Vec<Layer>,
    /// The last hyper-connection: its mix is what the head reads; there is no other final norm
    mixer: Hyper,
    head: Linear,
    /// The multi-token-prediction head, when it was asked for and the checkpoint has one
    pub mtp: Option<Mtp>,
    /// The tokens the head scores, when it scores fewer than the vocabulary
    /// ([`Model::shortlist_proposals`])
    shortlist: Option<Shortlist>,
    /// A draft model that guesses several tokens from this model's hidden states, when one was
    /// given ([`Model::set_draft`])
    pub dflash: Option<Dflash>,
    /// What each entry of the batch's cache keeps
    served: Vec<LayerCache>,
    /// The experts' files, when the experts are read where they lie ([`Model::load_mapped`])
    pub experts_pool: Option<mlx_rt::MappedPool>,
}

impl Parameters for Model {
    fn parameters<'a>(&'a self, visit: &mut dyn FnMut(&str, &'a Array)) {
        if let Input::Memory(embedding) = &self.embedding {
            embedding.parameters_under("model.embed_tokens", visit);
        }
        self.layers.parameters_under("model.layers", visit);
        self.mixer.parameters_under("model.hyper_connection_mixer", visit);
        self.head.parameters_under("lm_head", visit);
        if let Some(mtp) = &self.mtp {
            mtp.parameters_under("mtp", visit);
        }
    }
}

impl Model {
    /// Builds the model from the checkpoint `params`, whose files `stored` describes: the n-gram
    /// table is left in them and read by row. Takes what the model uses, declares the rest of a
    /// published checkpoint left alone (a vision tower, the multi-token-prediction head, the
    /// table and the constants of its hash), and reads no array: the weights are read when the
    /// model is first evaluated ([`Parameters::eval`]).
    ///
    /// The names are those of mlx-vlm's layout (`language_model.model.layers...`) or of mlx-lm's
    /// (`model.layers...`, with the hyper-connections' inject rows after their down projection's,
    /// one table per hash head, and norms stored as one plus their weight).
    pub fn load(config: &Config, params: &Params, stored: &StoredArrays) -> Result<Model> {
        Model::load_with(config, params, stored, false)
    }

    /// [`Model::load`], with the checkpoint's multi-token-prediction head read too when `mtp` is
    /// set and the checkpoint has one ([`Model::mtp`]): the model then proposes tokens
    /// ([`Model::propose`]), and its cache has the head's entries after the layers'.
    pub fn load_with(config: &Config, params: &Params, stored: &StoredArrays, mtp: bool) -> Result<Model> {
        Model::load_options(config, params, stored, mtp, &TableOptions::default())
    }

    /// [`Model::load_with`], with how the n-gram tables are read from the files.
    pub fn load_options(
        config: &Config,
        params: &Params,
        stored: &StoredArrays,
        mtp: bool,
        tables: &TableOptions,
    ) -> Result<Model> {
        Model::load_mapped(config, params, stored, mtp, tables, None)
    }

    /// [`Model::load_options`], with the experts left in files and read where they lie
    /// ([`super::mapped`]) when `experts` says where.
    pub fn load_mapped(
        config: &Config,
        params: &Params,
        stored: &StoredArrays,
        mtp: bool,
        tables: &TableOptions,
        experts: Option<&ExpertFiles>,
    ) -> Result<Model> {
        let mapped = match experts {
            Some(files) => Some(MappedSource::new(files, stored)?),
            None => None,
        };
        let layout = Layout::of(params)?;
        let root = layout.root(params);
        layout.ignore_unused(params);
        let model = root.sub("model");
        let embed = model.sub("embed_tokens");
        let (embedding, dtype) = Input::load(&embed, stored, config.embedding_in_files)?;
        let dtype = dtype
            .filter(|dtype| matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16))
            .ok_or_else(|| Error::new("the embedding table has no floating-point element type"))?;
        let fused = Fused::new(dtype, config.streams)?;
        let delta_fused = DeltaFused::new()?;
        let adapters = AdapterSet::new();
        let dims = DeltaDims {
            key_heads: config.delta_key_heads,
            value_heads: config.delta_value_heads,
            key_dim: config.delta_key_dim,
            value_dim: config.delta_value_dim,
            kernel: config.conv_kernel,
            eps: config.norm_eps,
            recurrence: config.recurrence,
            sigmoid_gate: config.sigmoid_gate,
            kept_apart: config.states_kept_apart,
            span_conv: config.span_conv,
        };
        let mut served = Vec::new();
        let mut entry = |cache: LayerCache| {
            served.push(cache);
            served.len() - 1
        };
        let mut layers = Vec::with_capacity(config.layers as usize);
        for index in 0..config.layers {
            let at = model.sub("layers").sub(index);
            let mixer = match config.delta[index as usize] {
                true => {
                    let layer = GatedDelta::load_dims(&at.sub("linear_attn"), &dims, &delta_fused, &adapters)?;
                    let state = entry(LayerCache::State { shapes: layer.state_shapes(), dtype: Dtype::Float32 });
                    Mixer::Delta { layer, state }
                }
                false => {
                    let layer = Qsa::load(&at.sub("self_attn"), config, dtype, layout, &fused)?;
                    let cache = QsaCache {
                        attention: entry(LayerCache::Attention {
                            kv_heads: config.kv_heads,
                            head_dim: config.head_dim,
                            dtype,
                            window: None,
                        }),
                        blocks: entry(LayerCache::Rows {
                            shape: layer.block_shape(),
                            dtype,
                            every: config.scorer_ratio,
                        }),
                        tail: entry(LayerCache::State { shapes: vec![layer.tail_shape()], dtype }),
                    };
                    Mixer::Qsa { layer, cache }
                }
            };
            let table = match config.table_layers.iter().position(|&layer| layer == index) {
                None => None,
                Some(order) => {
                    let ple = at.sub("ple");
                    let path = layout.table_path(&ple);
                    let table = Table::open(stored, params, &path, config, order, layout, tables)?;
                    layout.check_hash(&ple, table.hash())?;
                    let layer = Ple::load(&ple, table, config, dtype, layout, &fused)?;
                    let state = entry(LayerCache::State { shapes: vec![layer.state_shape()], dtype });
                    Some((layer, state))
                }
            };
            layers.push(Layer {
                mixer,
                table,
                experts: Experts::load(
                    &at.sub("mlp"),
                    config,
                    dtype,
                    &fused,
                    mapped.as_ref().map(|m| (m, index as usize)),
                )?,
                before_mixer: Hyper::load(&at.sub("attn_hyper_connection"), config, true, layout, &fused)?,
                before_experts: Hyper::load(&at.sub("mlp_hyper_connection"), config, true, layout, &fused)?,
            });
        }
        let mtp = match Mtp::find(params).filter(|_| mtp) {
            Some(at) => Some(Mtp::load(&at, config, dtype, layout, &fused, &mut entry)?),
            None => None,
        };
        Ok(Model {
            config: config.clone(),
            dtype,
            embedding,
            layers,
            mixer: Hyper::load(&model.sub("hyper_connection_mixer"), config, false, layout, &fused)?,
            head: Linear::load(&root.sub("lm_head"))?,
            mtp,
            shortlist: None,
            dflash: None,
            served,
            experts_pool: mapped.map(|mapped| mapped.pool),
        })
    }

    /// Attaches loaded `LastKV` (`lastkv_alphas.safetensors`) consumer adapters to all consumer
    /// QSA layers (`L3, L7, ..., L39`), linking each to its shared donor layer (`L27`).
    pub fn attach_lastkv(&mut self, adapters: LastKvAdapters) -> Result<()> {
        let mut attn_by_layer = std::collections::BTreeMap::new();
        for (idx, layer) in self.layers.iter().enumerate() {
            if let Mixer::Qsa { cache, .. } = &layer.mixer {
                attn_by_layer.insert(idx as i32, cache.attention);
            }
        }
        for (layer_id, adapter) in adapters.consumers {
            let donor_id = adapter.donor_layer_id;
            let Some(&donor_attn) = attn_by_layer.get(&donor_id) else {
                return Err(Error::new(format!("LastKV donor layer {donor_id} is not a QSA attention layer")));
            };
            let Some(layer) = self.layers.get_mut(layer_id as usize) else {
                return Err(Error::new(format!("LastKV consumer layer {layer_id} out of range")));
            };
            match &mut layer.mixer {
                Mixer::Qsa { layer: qsa, .. } => {
                    qsa.set_lastkv(adapters.config.clone(), adapter, donor_attn);
                }
                _ => {
                    return Err(Error::new(format!("LastKV consumer layer {layer_id} is not a QSA attention layer")));
                }
            }
        }
        Ok(())
    }

    /// Has the multi-token-prediction head score a list of at most `most` tokens in place of
    /// the vocabulary, the tokens the model has read and picked most often, while the model's
    /// picks are in that list ([`Shortlist`]); `None` for the whole vocabulary always, as a
    /// model is loaded. What the model picks is not changed by it, only which tokens the head
    /// can propose. The list's use is counted in `watch`, if one is given.
    pub fn shortlist_proposals(&mut self, most: Option<usize>, watch: Option<ShortlistUse>) {
        let vocabulary = self.config.vocab_size as usize;
        self.shortlist = most.map(|most| Shortlist::new(most, vocabulary, watch.unwrap_or_default()));
    }

    /// The scores of the head's stream: the output layer's, over the list when there is one.
    fn proposal_scores(&self, stream: &Array) -> Result<Array> {
        match &self.shortlist {
            Some(shortlist) => shortlist.scores(&self.head, stream),
            None => self.head.forward(stream),
        }
    }

    /// The input embedding: in memory, or left in the files.
    pub fn input(&self) -> &Input {
        &self.embedding
    }

    /// The arrays of an input embedding left in the files ([`Config::embedding_in_files`]), by
    /// the names [`Parameters`] gives them when the table is in memory, with their shapes and
    /// element types: what a fingerprint of the model's arrays counts them by, so that it is
    /// the same wherever the table is. None for a table in memory.
    pub fn arrays_in_files(&self) -> Vec<(String, Vec<i32>, Dtype)> {
        match &self.embedding {
            Input::Memory(_) => Vec::new(),
            Input::Files { arrays, .. } => arrays
                .iter()
                .map(|(name, shape, dtype)| (format!("model.embed_tokens.{name}"), shape.clone(), *dtype))
                .collect(),
        }
    }

    /// The table in memory, which a draft model reads.
    fn table(&self) -> Result<&Embedding> {
        self.embedding.in_memory().ok_or_else(|| {
            Error::new("a draft model reads the embedding table in memory, and it was left in the files")
        })
    }

    /// Gives the model a draft model ([`Dflash::load`]): every pass then keeps the hidden states
    /// the draft reads ([`Dflash::record`]), and [`Model::draft`] guesses tokens. Not for a
    /// model whose embedding table was left in the files ([`Config::embedding_in_files`]):
    /// drafting is then an error.
    pub fn set_draft(&mut self, draft: Dflash) {
        self.dflash = Some(draft);
    }

    /// With a draft model, one draft that is dropped ([`Dflash::warm`]): what the first draft of
    /// a process costs beyond the others is paid here.
    pub fn warm_draft(&self) -> Result<()> {
        match &self.dflash {
            Some(draft) => draft.warm(self.table()?, &self.head),
            None => Ok(()),
        }
    }

    /// With a draft model, the guesses of the tokens after each of `asked`
    /// ([`Dflash::draft`]): what [`BatchModel::draft`](mlx_rt::serve::BatchModel::draft) asks
    /// for. Nothing without one.
    pub fn draft(&self, asked: &[Drafted<'_>], pick: Pick<'_>) -> Result<Vec<Vec<u32>>> {
        match &self.dflash {
            Some(draft) => draft.draft(self.table()?, &self.head, asked, pick),
            None => Ok(vec![Vec::new(); asked.len()]),
        }
    }

    /// What each entry of a batch's cache keeps, for a paged cache ([`mlx_rt::serve`]): per gated
    /// delta layer its state; per attention layer its keys and values, its block keys and the
    /// scorer keys after the last block; per n-gram layer its convolution's last inputs.
    pub fn served_layers(&self) -> Vec<LayerCache> {
        self.served.clone()
    }

    /// The n-gram tables' bytes, which stay in the files.
    pub fn table_bytes(&self) -> u64 {
        self.layers.iter().filter_map(|layer| layer.table.as_ref()).map(|(table, _)| table.table.bytes()).sum()
    }

    /// Has the n-gram tables' rows of a prompt read ahead ([`Table::read_ahead`]): of `tokens`
    /// from the first the cache does not have, `cached`. Returns at once; the rows a step asks
    /// for before they have arrived, it reads itself.
    pub fn read_ahead(&self, tokens: &[u32], cached: usize) {
        let cached = cached.min(tokens.len());
        let before = &tokens[cached.saturating_sub(self.config.context())..cached];
        for (layer, _) in self.layers.iter().filter_map(|layer| layer.table.as_ref()) {
            layer.table.read_ahead(before, &tokens[cached..]);
        }
    }

    /// Writes the n-gram table one record per row into `file` ([`Table::write_records`]), for
    /// [`TableOptions::records`]. An error for a model with no table or with several.
    pub fn write_table_records(&self, file: &std::path::Path) -> Result<()> {
        let mut tables = self.layers.iter().filter_map(|layer| layer.table.as_ref());
        match (tables.next(), tables.next()) {
            (Some((layer, _)), None) => layer.table.write_records(file),
            (None, _) => Err(Error::new("the model has no n-gram table")),
            _ => Err(Error::new("the model has several n-gram tables, and a file of records holds one")),
        }
    }

    /// How the row caches of the n-gram tables have been used, one per table.
    pub fn table_cache_use(&self) -> Vec<mlx_rt::CacheUse> {
        self.layers
            .iter()
            .filter_map(|layer| layer.table.as_ref())
            .filter_map(|(layer, _)| layer.table.cache_use())
            .collect()
    }

    /// The logits of the sampling rows of a batch: what
    /// [`BatchModel::forward`](mlx_rt::serve::BatchModel::forward) asks for. A batch with a prompt
    /// in it lets more urgent tasks in between the layers.
    pub fn forward_batch(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let last = self.layers.len().saturating_sub(1);
        let mut boundary = |index: usize, built: &[&Array]| match index < last {
            true => cx.yield_point(built),
            false => Ok(()),
        };
        let boundary: Option<Boundary<'_>> = match batch.has_prompt() {
            true => Some(&mut boundary),
            false => None,
        };
        let h = self.hidden_with_boundaries(batch, cache, boundary)?;
        if let Some(mtp) = &self.mtp {
            // the head reads the last layer's hyper state of every position (`Model::propose`)
            cache.put_aside(mtp.cache.attention, vec![h.clone()]);
        }
        self.final_logits(&h.take(batch.sample_rows()?, 0)?)
    }

    /// With a multi-token-prediction head ([`Model::load_with`]), after [`Model::forward_batch`]
    /// of the same batch on the same view: writes the head's cache for the batch's positions
    /// and gives the scores of the token after the one picked at each of the sampling rows
    /// `wanted`, `[wanted.len(), vocabulary]`: what
    /// [`BatchModel::propose`](mlx_rt::serve::BatchModel::propose) asks for. `picked` has the
    /// tokens the step picks at its sampling rows. Nothing without a head, and for no rows.
    pub fn propose(
        &self,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        picked: &Array,
        wanted: &[usize],
    ) -> Result<Option<Array>> {
        let Some(mtp) = &self.mtp else { return Ok(None) };
        let h = match cache.aside(mtp.cache.attention) {
            Some([h]) => h.clone(),
            _ => return Err(Error::new("the head is asked before the model's pass over the batch")),
        };
        if let Some(shortlist) = &self.shortlist {
            shortlist.read(batch);
        }
        let following = Mtp::following(batch, picked)?;
        let embedded = self.embedding.rows(&following)?;
        match mtp.forward_rows(&h, &embedded, batch, cache, wanted)? {
            Some((stream, state)) => {
                // what the head goes on from (`Model::proposal_state`)
                cache.put_aside(mtp.cache.blocks, vec![state]);
                Ok(Some(self.proposal_scores(&stream)?))
            }
            None => Ok(None),
        }
    }

    /// After a [`Model::propose`] that gave scores, on the same view: the head's own hyper state
    /// at each of the rows it was asked for, `[wanted.len(), streams * hidden]`, from which
    /// [`Model::propose_further`] goes on: what
    /// [`BatchModel::proposal_state`](mlx_rt::serve::BatchModel::proposal_state) asks for.
    pub fn proposal_state(&self, cache: &CacheView<'_>) -> Option<Array> {
        let mtp = self.mtp.as_ref()?;
        match cache.aside(mtp.cache.blocks) {
            Some([state]) => Some(state.clone()),
            _ => None,
        }
    }

    /// The head once more, from its own output: `batch` has one token per sequence, the token
    /// proposed last, at the position after the last the head has read or been taken through,
    /// `depth` positions beyond those the sequence has read; `state` is the head's hyper state
    /// after the position before, a row per sequence ([`Model::proposal_state`], or what the
    /// call before this one returned). Gives the scores of the token after, `[sequences,
    /// vocabulary]`, and the head's hyper state for the next call: what
    /// [`BatchModel::propose_further`](mlx_rt::serve::BatchModel::propose_further) asks for.
    /// Writes the head's keys and values at the batch's positions and nothing else. Nothing
    /// without a head.
    pub fn propose_further(
        &self,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        state: &Array,
        depth: usize,
    ) -> Result<Option<(Array, Array)>> {
        let Some(mtp) = &self.mtp else { return Ok(None) };
        let embedded = self.embedding.rows(batch.tokens()?)?;
        let (stream, state) = mtp.forward_further(state, &embedded, batch, cache, depth)?;
        Ok(Some((self.proposal_scores(&stream)?, state)))
    }

    /// The hyper state of every token of the batch as the last layer leaves it, `[tokens, streams
    /// * hidden]`.
    pub fn hidden_batch(&self, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        self.hidden_with_boundaries(batch, cache, None)
    }

    /// [`Model::hidden_batch`] with a call after every layer: `boundary(index, arrays)` gets what
    /// the layer wrote to the cache and the hyper state as the layer leaves it.
    pub fn hidden_with_boundaries(
        &self,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        boundary: Option<Boundary<'_>>,
    ) -> Result<Array> {
        let mut taps = Vec::new();
        let h = self.hidden_tapped(batch, cache, boundary, self.dflash.as_ref().map(|_| &mut taps))?;
        if let Some(draft) = &self.dflash {
            // what the draft reads of the positions of this pass
            draft.record(batch, &taps)?;
        }
        Ok(h)
    }

    /// [`Model::hidden_with_boundaries`] that also collects, in `taps`, the stream the mixer
    /// reads in each of the layers a draft model reads ([`Dflash::taps`]), in their order.
    fn hidden_tapped(
        &self,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        mut boundary: Option<Boundary<'_>>,
        mut taps: Option<&mut Vec<Array>>,
    ) -> Result<Array> {
        let tapped: &[usize] = self.dflash.as_ref().map_or(&[], Dflash::taps);
        let positions = batch.positions()?;
        let embedded = batch.with_embeddings(&self.embedding.of_batch(batch)?)?;
        // every stream starts as the token's embedding
        let mut h = embedded.tile(&[1, self.config.streams])?;
        let mut normed = None;
        // a decoding step is sent to the device every few layers, while the next are built; the
        // experts in files send their own reads and what waits for them
        let every = match batch.has_prompt() || self.experts_pool.is_some() {
            true => 0,
            false => self.config.step_sent_every.max(0) as usize,
        };
        for (index, layer) in self.layers.iter().enumerate() {
            let next = self.layers.get(index + 1).and_then(Layer::reads_first);
            let tap = taps.as_deref_mut().filter(|_| tapped.contains(&index));
            (h, normed) = layer.forward_tapped(&h, normed.take(), next, positions, batch, cache, None, tap)?;
            if every > 0 && (index + 1) % every == 0 && index + 1 < self.layers.len() {
                // what the layers wrote to the cache beside the state is left to the step's end
                let mut built: Vec<&Array> = normed.iter().collect();
                built.push(&h);
                mlx_rt::async_eval(&built)?;
            }
            if let Some(boundary) = boundary.as_mut() {
                let mut built: Vec<&Array> =
                    layer.entries().into_iter().flat_map(|entry| cache.layer_arrays(entry)).collect();
                // the norm handed to the next layer is built too; the hyper state stays last
                built.extend(normed.as_ref());
                built.push(&h);
                boundary(index, &built)?;
            }
        }
        Ok(h)
    }

    /// The layers one at a time, for checks against another implementation and for profiles:
    /// `visit(index, h, probe)` gets the hyper state as layer `index` leaves it and how close the
    /// layer's discrete choices were, and returns the hyper state the next layer reads: the same,
    /// or the other implementation's, so that a difference in one layer does not reach the next.
    /// `mark`, if given, is called after each part of each layer ([`Probe::mark`]), and with
    /// `embedding` before the first. With `carry`, a layer hands the next one the norm it computed
    /// with its last add, as the ordinary pass does: only for a `visit` that returns what it got.
    pub fn hidden_layerwise(
        &self,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        visit: &mut dyn FnMut(usize, Array, Probe<'_>) -> Result<Array>,
        mut mark: Option<Mark<'_>>,
        carry: bool,
    ) -> Result<Array> {
        let positions = batch.positions()?;
        let embedded = batch.with_embeddings(&self.embedding.of_batch(batch)?)?;
        let mut h = embedded.tile(&[1, self.config.streams])?;
        if let Some(mark) = mark.as_mut() {
            mark("embedding", &h)?;
        }
        let mut normed = None;
        for (index, layer) in self.layers.iter().enumerate() {
            let mut probe = Probe { mark: mark.as_mut().map(|mark| &mut **mark as Mark<'_>), ..Probe::default() };
            let next = self.layers.get(index + 1).and_then(Layer::reads_first).filter(|_| carry);
            let out;
            (out, normed) = layer.forward_probed(&h, normed.take(), next, positions, batch, cache, Some(&mut probe))?;
            probe.mark = None;
            h = visit(index, out, probe)?;
        }
        Ok(h)
    }

    /// The parts of [`Model::final_logits`], for a profile: the streams mixed, and the head.
    pub fn final_parts(&self, h: &Array) -> Result<(Array, Array)> {
        let mixed = self.mixer.mix(h)?.0;
        let logits = self.head.forward(&mixed)?;
        Ok((mixed, logits))
    }

    /// The arrays layer `index` wrote to the batch's cache in this pass.
    pub fn written<'a>(&self, index: usize, cache: &'a CacheView<'_>) -> Vec<&'a Array> {
        self.layers[index].entries().into_iter().flat_map(|entry| cache.layer_arrays(entry)).collect()
    }

    /// The scores of the next token for hyper states as the last layer leaves them, `[rows,
    /// streams * hidden]`: the streams mixed, then the head.
    pub fn final_logits(&self, h: &Array) -> Result<Array> {
        self.head.forward(&self.mixer.mix(h)?.0)
    }
}
