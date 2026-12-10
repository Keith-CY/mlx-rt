//! Scoring every position of a text: the loss of each token given the tokens before it, read the
//! way the server reads a prompt. What `--bin perplexity` measures with.
//!
//! The text goes through the batched pass ([`Model::hidden_batch`]) in pieces of a fixed number
//! of tokens, one piece per step, over a [`PagedCache`] made as the library's batcher makes one:
//! the layers the model declares to the batcher ([`crate::served::Served`]), blocks of the
//! batcher's default size, the keys and values packed as `examples/serve`'s `--kv-bits`,
//! `--key-bits` and `--kv-group-size` pack them ([`PagedCache::with_quantizations`]). A step
//! writes its keys and values into the cache before it reads them, so every query of a piece,
//! those of the piece's own positions included, reads the keys and values as the cache stores
//! them: rounded, when it is packed. That is how the server reads a prompt and how it decodes.
//!
//! The loss of a token is `logsumexp(logits) - logits[token]` over the logits in float32, as
//! mlx-lm's `nn.losses.cross_entropy` computes it on the float32 logits of its perplexity script
//! (`mlx_lm/perplexity.py`, 0.32.2).
//!
//! Several settings can read the same text in one go ([`score_window`]): the first is the
//! reference, and each of the others gets, beside its losses, at every position the
//! Kullback-Leibler divergence of its distribution of the next token from the reference's,
//! `sum(p_ref * (log p_ref - log p))`, and whether its most likely next token is the
//! reference's. The settings take turns piece by piece, so only one piece's distributions are held
//! at a time.
use mlx_rt::nn::log_softmax;
use mlx_rt::serve::{Batch, BatchSequence, BatcherOptions, LayerCache, PagedCache};
use mlx_rt::{eval_all, Array, Dtype, Error, Quantization, Result};

use crate::model::Model;

/// How the attention layers keep their keys and values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Setting {
    /// `plain`, `kv8-g64`, `kv4-g64`, `k8v4-g64` and so on: the name in the results
    pub name: String,
    pub keys: Option<Quantization>,
    pub values: Option<Quantization>,
}

impl Setting {
    /// In the model's element type, as the server keeps them by default.
    pub fn plain() -> Setting {
        Setting { name: "plain".into(), keys: None, values: None }
    }

    /// Keys in `key_bits` and values in `value_bits` (8 or 4), in groups of `group` features:
    /// `--kv-bits <value_bits> --key-bits <key_bits> --kv-group-size <group>`.
    pub fn packed(key_bits: i32, value_bits: i32, group: i32) -> Setting {
        let name = match key_bits == value_bits {
            true => format!("kv{value_bits}-g{group}"),
            false => format!("k{key_bits}v{value_bits}-g{group}"),
        };
        let scheme = |bits| Some(Quantization::Affine { group_size: group, bits });
        Setting { name, keys: scheme(key_bits), values: scheme(value_bits) }
    }

    /// `plain` (or `bf16`), `8`, `4`, or `8/4` (keys in 8 bits, values in 4), with `:g32`,
    /// `:g64` or `:g128` after it for a group size other than `group`.
    pub fn parse(text: &str, group: i32) -> Result<Setting> {
        let (bits, group) = match text.split_once(":g") {
            Some((bits, size)) => (bits, size.parse().map_err(|_| Error::new(format!("a group size in {text:?}")))?),
            None => (text, group),
        };
        let number = |t: &str| match t {
            "8" => Ok(8),
            "4" => Ok(4),
            _ => Err(Error::new(format!("{text:?}: keys and values are plain, 8, 4 or 8/4"))),
        };
        match bits {
            "plain" | "bf16" => Ok(Setting::plain()),
            _ => match bits.split_once('/') {
                Some((keys, values)) => Ok(Setting::packed(number(keys)?, number(values)?, group)),
                None => {
                    let bits = number(bits)?;
                    Ok(Setting::packed(bits, bits, group))
                }
            },
        }
    }
}

/// What one setting gave over one window.
#[derive(Clone, Debug, Default)]
pub struct Scored {
    /// The loss of every token of the window after the first, in nats
    pub losses: Vec<f32>,
    /// Against the first setting (empty for the first itself): the divergence at every position,
    /// in nats
    pub divergence: Vec<f32>,
    /// Against the first setting: whether the most likely next token is the same
    pub same_top: Vec<bool>,
    /// The time of this setting's steps, in seconds
    pub seconds: f64,
}

/// Scores `tokens`, one window of a text, in each of `settings`: every token after the first,
/// given those before it in the window. The window starts from an empty cache; it is read in
/// pieces of `piece` tokens (the last one shorter), each piece one step of one sequence over a
/// paged cache of `layers` (what the model declares to the batcher:
/// [`mlx_rt::serve::BatchModel::layers`]) kept as its setting says.
pub fn score_window(
    model: &Model,
    layers: &[LayerCache],
    tokens: &[u32],
    piece: usize,
    settings: &[Setting],
) -> Result<Vec<Scored>> {
    if tokens.len() < 2 || piece == 0 || settings.is_empty() {
        return Err(Error::new("a window of at least two tokens, pieces of at least one, and a setting"));
    }
    let inputs = &tokens[..tokens.len() - 1];
    let block = BatcherOptions::default().block_size;
    let blocks = (inputs.len() as u32).div_ceil(block as u32);
    let table: Vec<u32> = (0..blocks).collect();
    let mut caches = Vec::new();
    for setting in settings {
        caches.push(
            PagedCache::new(layers.to_vec(), block, blocks, 1)?.with_quantizations(setting.keys, setting.values)?,
        );
    }
    let mut out: Vec<Scored> = settings.iter().map(|_| Scored::default()).collect();
    let mut position = 0;
    for chunk in inputs.chunks(piece) {
        let next: Vec<i32> = tokens[position + 1..position + 1 + chunk.len()].iter().map(|&t| t as i32).collect();
        let next = Array::from_i32(&next, &[chunk.len() as i32, 1])?;
        // the reference's log-probabilities and most likely tokens for this piece
        let mut reference: Option<(Array, Array)> = None;
        for (cache, scored) in caches.iter_mut().zip(out.iter_mut()) {
            let started = std::time::Instant::now();
            let mut batch = Batch::new(block);
            batch.push(BatchSequence {
                tokens: chunk,
                position: position as i32,
                table: &table,
                slot: 0,
                fresh: position == 0,
                sample: false,
                bidirectional: &[],
            })?;
            let hidden = {
                let mut view = cache.view(&batch)?;
                model.hidden_batch(&batch, &mut view, None)?
            };
            let logits = model.final_logits(&hidden)?.astype(Dtype::Float32)?;
            let logp = log_softmax(&logits, -1)?;
            let loss = logp.take_along_axis(&next, -1)?.neg()?.reshape(&[-1])?;
            let top = logits.argmax(Some(-1), false)?;
            match &reference {
                None => {
                    let mut arrays = cache.arrays();
                    arrays.extend([&loss, &logp, &top]);
                    eval_all(&arrays)?;
                    scored.losses.extend(loss.to_vec_f32()?);
                    reference = Some((logp, top));
                }
                Some((first_logp, first_top)) => {
                    let divergence = first_logp.exp()?.mul(&first_logp.sub(&logp)?)?.sum(Some(-1), false)?;
                    let same = top.eq(first_top)?;
                    let mut arrays = cache.arrays();
                    arrays.extend([&loss, &divergence, &same]);
                    eval_all(&arrays)?;
                    scored.losses.extend(loss.to_vec_f32()?);
                    scored.divergence.extend(divergence.to_vec_f32()?);
                    scored.same_top.extend(same.to_vec::<bool>()?);
                }
            }
            scored.seconds += started.elapsed().as_secs_f64();
        }
        position += chunk.len();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_are_read_as_the_server_options_say() {
        assert_eq!(Setting::parse("plain", 64).unwrap(), Setting::plain());
        assert_eq!(Setting::parse("bf16", 64).unwrap(), Setting::plain());
        let four = Setting::parse("4", 64).unwrap();
        assert_eq!(four.name, "kv4-g64");
        assert_eq!(four.keys, Some(Quantization::Affine { group_size: 64, bits: 4 }));
        assert_eq!(four.values, four.keys);
        let mixed = Setting::parse("8/4", 64).unwrap();
        assert_eq!(mixed.name, "k8v4-g64");
        assert_eq!(mixed.keys, Some(Quantization::Affine { group_size: 64, bits: 8 }));
        assert_eq!(mixed.values, Some(Quantization::Affine { group_size: 64, bits: 4 }));
        assert_eq!(Setting::parse("4:g32", 64).unwrap().name, "kv4-g32");
        assert!(Setting::parse("2", 64).is_err());
        assert!(Setting::parse("4:gx", 64).is_err());
    }
}
