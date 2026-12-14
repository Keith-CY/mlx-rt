//! Picking each sequence's next token from its logits, with its own settings.
use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::ops::where_;
use crate::random;
use crate::shape::stack;

use super::name::siphash128;

/// How a request picks its tokens.
///
/// The default is greedy: the token of the highest score. With a temperature above zero a token is
/// drawn, from the scores divided by the temperature, after the filters that are set: the `top_k`
/// best, the best whose probabilities add up to `top_p`, those at least `min_p` times as likely as
/// the best. Repetition and presence penalties apply to every token the sequence has had, its
/// prompt included, before the temperature. A draw depends on the seed and the token's index in
/// the sequence only, not on the other sequences of the batch.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    /// A score above zero is divided by it, one below zero multiplied, as in the CTRL paper and in
    /// mlx-lm
    pub repetition_penalty: Option<f32>,
    /// Subtracted from the score of every token seen
    pub presence_penalty: Option<f32>,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Sampling {
        Sampling::greedy()
    }
}

impl Sampling {
    pub fn greedy() -> Sampling {
        Sampling {
            temperature: 0.0,
            top_k: None,
            top_p: None,
            min_p: None,
            repetition_penalty: None,
            presence_penalty: None,
            seed: 0,
        }
    }

    /// Drawn at `temperature` with `seed`, no filter.
    pub fn temperature(temperature: f32, seed: u64) -> Sampling {
        Sampling { temperature, seed, ..Sampling::greedy() }
    }

    fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && self.repetition_penalty.is_none() && self.presence_penalty.is_none()
    }
}

/// One row of the logits to sample from.
pub(crate) struct Row<'a> {
    pub sampling: &'a Sampling,
    /// The index of the token being picked in its sequence, prompt included
    pub index: u64,
    /// The tokens seen so far, for the penalties
    pub seen: &'a [u32],
}

/// The token of every row of `logits` `[rows, vocabulary]`, uint32 `[rows]`.
pub(crate) fn sample(logits: &Array, rows: &[Row<'_>]) -> Result<Array> {
    if logits.shape().first() != Some(&(rows.len() as i32)) {
        return Err(Error::new(format!("logits of shape {:?} for {} rows", logits.shape(), rows.len())));
    }
    if rows.iter().all(|row| row.sampling.is_greedy()) {
        return logits.argmax(Some(-1), false)?.astype(Dtype::Uint32);
    }
    let picked =
        rows.iter().enumerate().map(|(i, row)| one(&logits.at(0, i as i32)?, row)).collect::<Result<Vec<_>>>()?;
    stack(&picked.iter().collect::<Vec<_>>(), 0)
}

/// The token of one row: `logits` is `[vocabulary]`, the token a uint32 scalar.
pub(crate) fn one(logits: &Array, row: &Row<'_>) -> Result<Array> {
    let s = row.sampling;
    let mut logits = logits.astype(Dtype::Float32)?;
    if s.repetition_penalty.is_some() || s.presence_penalty.is_some() {
        let mut seen: Vec<i32> = row.seen.iter().map(|&t| t as i32).collect();
        seen.sort_unstable();
        seen.dedup();
        if !seen.is_empty() {
            let indices = Array::from_i32(&seen, &[seen.len() as i32])?;
            let mut scores = logits.take(&indices, 0)?;
            if let Some(penalty) = s.repetition_penalty {
                let zero = Array::scalar(0.0f32)?;
                scores = where_(&scores.lt(&zero)?, &scores.mul_scalar(penalty)?, &scores.mul_scalar(1.0 / penalty)?)?;
            }
            if let Some(penalty) = s.presence_penalty {
                scores = scores.add_scalar(-penalty)?;
            }
            logits = logits.scatter(&[&indices], &scores.reshape(&[seen.len() as i32, 1])?, &[0])?;
        }
    }
    if s.temperature <= 0.0 {
        return logits.argmax(Some(-1), false)?.astype(Dtype::Uint32);
    }
    let logits = logits.mul_scalar(1.0 / s.temperature)?;
    let floor = Array::scalar(f32::NEG_INFINITY)?;
    let mut keep: Option<Array> = None;
    let mut and = |condition: Array| -> Result<()> {
        keep = Some(match keep.take() {
            Some(before) => before.logical_and(&condition)?,
            None => condition,
        });
        Ok(())
    };
    let vocabulary = logits.shape()[0];
    if let Some(k) = s.top_k.filter(|&k| (k as i32) < vocabulary && k > 0) {
        // the k-th best score
        let sorted = logits.sort(0)?;
        let kth = sorted.at(0, vocabulary - k as i32)?;
        and(logits.ge(&kth)?)?;
    }
    if s.top_p.is_some() || s.min_p.is_some() {
        let probabilities = logits.softmax_precise(0)?;
        if let Some(p) = s.top_p.filter(|&p| p < 1.0) {
            // the smallest set of the best tokens whose probabilities add up to p: those with less
            // than p in the tokens better than them
            let order = probabilities.argsort(0)?;
            let ascending = probabilities.take(&order, 0)?;
            let above = ascending.cumsum(0, true, false)?;
            let kept_sorted = above.lt(&Array::scalar(p)?)?;
            let kept = Array::zeros(&[vocabulary], Dtype::Bool)?.scatter(
                &[&order],
                &kept_sorted.reshape(&[vocabulary, 1])?,
                &[0],
            )?;
            and(kept)?;
        }
        if let Some(min) = s.min_p.filter(|&m| m > 0.0) {
            let best = probabilities.max(Some(0), true)?;
            and(probabilities.ge(&best.mul_scalar(min)?)?)?;
        }
    }
    let logits = match keep {
        Some(keep) => where_(&keep, &logits, &floor)?,
        None => logits,
    };
    // Gumbel noise from a key of the seed and the index: the draw does not depend on the batch
    let mut message = Vec::with_capacity(16);
    message.extend_from_slice(&s.seed.to_le_bytes());
    message.extend_from_slice(&row.index.to_le_bytes());
    let hash = siphash128([0x0000_7361_6d70_6c65, 0x0000_0000_006b_6579], &message);
    let key = random::key(u64::from_le_bytes(hash[..8].try_into().map_err(|_| Error::new("a short hash"))?))?;
    let uniform = random::uniform(&[vocabulary], Dtype::Float32, 1e-20, 1.0, Some(&key))?;
    let gumbel = uniform.log()?.neg()?.log()?.neg()?;
    logits.add(&gumbel)?.argmax(Some(-1), false)?.astype(Dtype::Uint32)
}
