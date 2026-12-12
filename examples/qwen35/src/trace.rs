//! Where this implementation and the Python one part ways, layer by layer, on a real prompt.
//!
//! mlx-rt-models' `tools/qwen35/reference.py --trace` records the residual stream of one prompt
//! after the embedding, after every layer and after the last norm. [`compare`] recomputes it twice: once the way the
//! model runs, every layer on the output of the one before, where a difference is carried along;
//! and once every layer alone on the input Python recorded for it, where a difference is that
//! layer's own.
use std::collections::HashMap;

use mlx_rt::{Array, Dtype, Error, Result};

use crate::model::{token_ids, Cache, Mixer, Model};

/// One stage of the stream against the reference.
pub struct Stage {
    pub name: String,
    /// Largest difference when the model runs from the tokens
    pub chained: f32,
    /// Largest difference of this layer alone on the reference's input, and the share of its
    /// output elements that differ at all; `None` for the embedding and the final norm
    pub alone: Option<(f32, f32)>,
    /// The largest value of the reference at this stage, to judge the differences by
    pub largest: f32,
}

/// The largest difference between two arrays of one shape, and the share of elements that differ.
fn difference(got: &Array, expected: &Array) -> Result<(f32, f32)> {
    if got.shape() != expected.shape() || got.dtype() != expected.dtype() {
        return Err(Error::new(format!("comparing {got:?} with the reference's {expected:?}")));
    }
    let (got, expected) = (got.astype(Dtype::Float32)?, expected.astype(Dtype::Float32)?);
    let worst = got.sub(&expected)?.abs()?.max(None, false)?.item_f32()?;
    let same = got.eq(&expected)?.astype(Dtype::Float32)?.mean(None, false)?.item_f32()?;
    Ok((worst, 1.0 - same))
}

/// Compares the model with a recorded trace: `tokens`, and `h.0` to `h.<layers + 1>`.
pub fn compare(model: &Model, reference: &HashMap<String, Array>) -> Result<Vec<Stage>> {
    let recorded = |name: &str| reference.get(name).ok_or_else(|| Error::new(format!("the trace has no {name}")));
    let tokens = recorded("tokens")?.to_vec_i32()?;
    let layers = model.layers.len();

    let mut trace = Vec::new();
    model.hidden(&token_ids(&tokens)?, &mut Cache::new(&model.config), Some(&mut trace))?;

    let mut alone = Cache::new(&model.config);
    let mut stages = Vec::new();
    for (index, h) in trace.iter().enumerate() {
        let expected = recorded(&format!("h.{index}"))?;
        let (name, own) = match index {
            0 => (String::from("embedding"), None),
            i if i <= layers => {
                let layer = &model.layers[i - 1];
                let kind = match layer.mixer {
                    Mixer::Delta(_) => "gated delta",
                    Mixer::Attention(_) => "attention",
                };
                let state = alone.layer_mut(i - 1).ok_or_else(|| Error::new("a cache with too few layers"))?;
                let output = layer.forward(recorded(&format!("h.{}", i - 1))?, state)?;
                (format!("layer {} ({kind})", i - 1), Some(difference(&output, expected)?))
            }
            _ => (String::from("final norm"), None),
        };
        stages.push(Stage {
            name,
            chained: difference(h, expected)?.0,
            alone: own,
            largest: expected.astype(Dtype::Float32)?.abs()?.max(None, false)?.item_f32()?,
        });
    }
    Ok(stages)
}
