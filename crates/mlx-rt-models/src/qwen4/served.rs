//! The model served to many sequences at once by the library's batcher ([`mlx_rt::serve`]).
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use mlx_rt::serve::{Ask, Batch, BatchModel, CacheView, DraftRow, LayerCache, Pick};
use mlx_rt::{memory, Array, Cx, Parameters, Result};

use super::config::Config;
use super::dflash::Drafted;
use super::model::Model;

/// A [`Model`] with what the batcher asks of a model: the layout of its cache, a fingerprint of
/// its weights, and the forward pass over a batch of flat tokens.
pub struct Served {
    pub model: Model,
    fingerprint: [u8; 16],
    weight_bytes: usize,
}

impl Served {
    /// The model, evaluated. `weights` names the values of its weights: the fingerprint of the
    /// files it was read from ([`mlx_rt::weights_fingerprint`]), the n-gram table's among them.
    /// The model's fingerprint is a hash of that, of the configuration and of every array's name,
    /// shape and element type; no array is read for it. An embedding table left in the files
    /// ([`Model::arrays_in_files`]) counts as it does in memory: the model computes the same
    /// values either way, and what one cached the other resumes from.
    pub fn new(model: Model, weights: [u8; 16]) -> Result<Served> {
        let mut first = DefaultHasher::new();
        let mut second = DefaultHasher::new();
        second.write_u8(1);
        // where the embedding table is held is no part of what the model computes
        let config = Config { embedding_in_files: false, ..model.config.clone() };
        for hasher in [&mut first, &mut second] {
            format!("{config:?}").hash(hasher);
            weights.hash(hasher);
        }
        // the embedding's arrays are the first of the model's
        for (name, shape, dtype) in model.arrays_in_files() {
            for hasher in [&mut first, &mut second] {
                name.as_str().hash(hasher);
                shape.hash(hasher);
                format!("{:?}", Some(dtype)).hash(hasher);
            }
        }
        model.parameters(&mut |name, array| {
            for hasher in [&mut first, &mut second] {
                name.hash(hasher);
                array.shape().hash(hasher);
                format!("{:?}", array.dtype()).hash(hasher);
            }
        });
        let mut fingerprint = [0u8; 16];
        fingerprint[..8].copy_from_slice(&first.finish().to_le_bytes());
        fingerprint[8..].copy_from_slice(&second.finish().to_le_bytes());
        // what is in memory: the n-gram table stays in its files, as does an embedding table
        // left there
        let mut weight_bytes = memory::held(&model)?;
        // a draft model's weights are no part of the fingerprint: it changes nothing in a block
        if let Some(draft) = &model.dflash {
            weight_bytes += memory::held(draft)?;
        }
        Ok(Served { model, fingerprint, weight_bytes })
    }

    /// Counts the weights of what runs beside the model, such as its vision tower, with the
    /// model's: in the batcher's budget, the bytes of both.
    pub fn with_more_weights<P: mlx_rt::Parameters>(mut self, other: &P) -> Result<Served> {
        self.weight_bytes += memory::held(other)?;
        Ok(self)
    }
}

impl BatchModel for Served {
    fn layers(&self) -> Vec<LayerCache> {
        self.model.served_layers()
    }

    fn fingerprint(&self) -> [u8; 16] {
        self.fingerprint
    }

    fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    fn forward(&self, cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        self.model.forward_batch(cx, batch, cache)
    }

    /// Every layer with a state hands it over where the batcher keeps it inside a span.
    fn keeps_state_inside(&self) -> bool {
        true
    }

    /// The rows of the n-gram table are hashed from the token ids before a step is built, and
    /// those of an embedding table left in the files are read by them.
    fn reads_token_ids(&self) -> bool {
        self.model.config.context() > 0 || self.model.dflash.is_some() || self.model.config.embedding_in_files
    }

    /// The tokens an n-gram reaches back over.
    fn history(&self) -> usize {
        self.model.config.context()
    }

    /// The n-gram table's rows of the prompt are read ahead while its first pieces are computed.
    fn admitted(&self, tokens: &[u32], cached: usize) {
        self.model.read_ahead(tokens, cached);
    }

    /// With the checkpoint's multi-token-prediction head ([`Model::load_with`]).
    fn proposes(&self) -> bool {
        self.model.mtp.is_some()
    }

    fn propose(
        &self,
        _cx: &mut Cx<'_>,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        picked: &Array,
        wanted: &[usize],
    ) -> Result<Option<Array>> {
        self.model.propose(batch, cache, picked, wanted)
    }

    /// The head reads its own output again ([`Model::propose_further`]).
    fn proposes_further(&self) -> bool {
        self.model.mtp.is_some()
    }

    fn proposal_state(&self, cache: &CacheView<'_>) -> Option<Array> {
        self.model.proposal_state(cache)
    }

    fn propose_further(
        &self,
        _cx: &mut Cx<'_>,
        batch: &Batch,
        cache: &mut CacheView<'_>,
        state: &Array,
        depth: usize,
    ) -> Result<Option<(Array, Array)>> {
        self.model.propose_further(batch, cache, state, depth)
    }

    /// With a draft model ([`Model::set_draft`]).
    fn drafts(&self) -> bool {
        self.model.dflash.is_some()
    }

    fn draft(&self, _cx: &mut Cx<'_>, asks: &[Ask<'_>], rows: &[DraftRow], pick: Pick<'_>) -> Result<Vec<Vec<u32>>> {
        let asked: Vec<Drafted<'_>> = asks
            .iter()
            .zip(rows)
            .map(|(ask, row)| Drafted { slot: row.slot, tokens: ask.tokens, most: ask.most, first: row.proposed })
            .collect();
        self.model.draft(&asked, pick)
    }

    /// Not with the experts in files ([`Model::load_mapped`]): there the first token after an
    /// idle time was as late with a token read every second as without (docs/bench.md, "The
    /// first token after an idle time").
    fn idle_work_helps(&self) -> bool {
        self.model.experts_pool.is_none()
    }
}
