//! The model served to many sequences at once by the library's batcher ([`mlx_rt::serve`]).
//!
//! [`Served`] wraps a [`Model`] with what the batcher asks of a model: the layout of its cache (a
//! paged KV cache for the attention layers, a state per sequence for the gated delta layers), a
//! fingerprint of the weights, and the forward pass over a batch of flat tokens
//! ([`Model::forward_batch`]).
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use mlx_rt::serve::{Batch, BatchModel, CacheView, LayerCache};
use mlx_rt::{memory, Array, Cx, Dtype, Error, Parameters, Result};

use crate::model::Model;

pub struct Served {
    pub model: Model,
    dtype: Dtype,
    fingerprint: [u8; 16],
    weight_bytes: usize,
}

impl Served {
    /// The model, with keys and values kept in the element type of its embedding (bfloat16 for
    /// the published checkpoints). The fingerprint is a hash of the configuration and of every
    /// array's name, shape, element type and sum: computing it reads the weights once.
    pub fn new(model: Model) -> Result<Served> {
        let mut first = DefaultHasher::new();
        let mut second = DefaultHasher::new();
        second.write_u8(1);
        format!("{:?}", model.config).hash(&mut first);
        format!("{:?}", model.config).hash(&mut second);
        let mut sums = Vec::new();
        let mut dtype = None;
        model.parameters(&mut |name, array| {
            for hasher in [&mut first, &mut second] {
                name.hash(hasher);
                array.shape().hash(hasher);
                format!("{:?}", array.dtype()).hash(hasher);
            }
            if name.ends_with("embed_tokens.weight") || name.ends_with("embed_tokens.scales") {
                dtype =
                    dtype.or(array.dtype().filter(|d| matches!(d, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16)));
            }
            sums.push(array.astype(Dtype::Float32).and_then(|a| a.sum(None, false)));
        });
        for sum in sums {
            let bits = sum?.item_f32()?.to_bits();
            bits.hash(&mut first);
            bits.hash(&mut second);
        }
        let mut fingerprint = [0u8; 16];
        fingerprint[..8].copy_from_slice(&first.finish().to_le_bytes());
        fingerprint[8..].copy_from_slice(&second.finish().to_le_bytes());
        let dtype = dtype.ok_or_else(|| Error::new("the embedding table has no floating-point element type"))?;
        let weight_bytes = memory::held(&model)?;
        Ok(Served { model, dtype, fingerprint, weight_bytes })
    }
}

impl BatchModel for Served {
    fn layers(&self) -> Vec<LayerCache> {
        self.model.served_layers(self.dtype)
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

    /// The gated delta layers run a prompt's span in parts that end where the state is kept.
    fn keeps_state_inside(&self) -> bool {
        true
    }
}
