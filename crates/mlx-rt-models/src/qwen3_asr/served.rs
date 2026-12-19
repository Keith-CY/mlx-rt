//! The decoder served to many sequences at once by the library's batcher ([`mlx_rt::serve`]).
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use mlx_rt::serve::{Batch, BatchModel, CacheView, LayerCache};
use mlx_rt::{memory, Array, Cx, Dtype, Error, Parameters, Result};

use super::model::Model;

/// The decoder as the batcher takes it.
pub struct Served {
    /// The decoder
    pub model: Model,
    dtype: Dtype,
    fingerprint: [u8; 16],
    weight_bytes: usize,
}

impl Served {
    /// The decoder, with keys and values kept in the element type of its embedding (bfloat16 for
    /// the published conversions). `weights` names the values of its weights: the fingerprint of
    /// the files it was read from ([`mlx_rt::weights_fingerprint`]). The model's fingerprint is a
    /// hash of that, of the configuration and of every array's name, shape and element type; no
    /// array is read for it.
    pub fn new(model: Model, weights: [u8; 16]) -> Result<Served> {
        let mut first = DefaultHasher::new();
        let mut second = DefaultHasher::new();
        second.write_u8(1);
        format!("{:?}", model.config).hash(&mut first);
        format!("{:?}", model.config).hash(&mut second);
        weights.hash(&mut first);
        weights.hash(&mut second);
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
        });
        let mut fingerprint = [0u8; 16];
        fingerprint[..8].copy_from_slice(&first.finish().to_le_bytes());
        fingerprint[8..].copy_from_slice(&second.finish().to_le_bytes());
        let dtype = dtype.ok_or_else(|| Error::new("the embedding table has no floating-point element type"))?;
        let weight_bytes = memory::held(&model)?;
        Ok(Served { model, dtype, fingerprint, weight_bytes })
    }

    /// Counts the weights of what runs beside the decoder, the audio tower, with the decoder's:
    /// in the batcher's budget, the bytes of both.
    pub fn with_more_weights<P: Parameters>(mut self, other: &P) -> Result<Served> {
        self.weight_bytes += memory::held(other)?;
        Ok(self)
    }

    /// The element type of the decoder's embeddings, which the audio tower's rows are cast to.
    pub fn dtype(&self) -> Dtype {
        self.dtype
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
}
