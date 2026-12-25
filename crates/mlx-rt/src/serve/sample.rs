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
///
/// Each filter is over all the scores, not over what the filters before it kept. Scores equal to
/// the `top_k`-th best are all kept. `top_k` of zero or of the vocabulary's size or more, `top_p`
/// of one or more and `min_p` of zero or less filter nothing.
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
///
/// The rows that draw are drawn together: one sort of their scores serves `top_k` and `top_p`,
/// and the filters, the noise and the pick are one chain over `[rows, vocabulary]`. A row's
/// token is the one it would get alone.
pub(crate) fn sample(logits: &Array, rows: &[Row<'_>]) -> Result<Array> {
    if logits.shape().first() != Some(&(rows.len() as i32)) || logits.ndim() != 2 {
        return Err(Error::new(format!("logits of shape {:?} for {} rows", logits.shape(), rows.len())));
    }
    if rows.iter().all(|row| row.sampling.is_greedy()) {
        return logits.argmax(Some(-1), false)?.astype(Dtype::Uint32);
    }
    let drawn: Vec<usize> = (0..rows.len()).filter(|&i| rows[i].sampling.temperature > 0.0).collect();
    if drawn.len() == rows.len() {
        return draw(logits, &rows.iter().collect::<Vec<_>>());
    }
    // the rows that take the best score, after their penalties, each alone; the others together
    let together = match drawn.is_empty() {
        true => None,
        false => {
            let indices: Vec<i32> = drawn.iter().map(|&i| i as i32).collect();
            let scores = logits.take(&Array::from_i32(&indices, &[indices.len() as i32])?, 0)?;
            Some(draw(&scores, &drawn.iter().map(|&i| &rows[i]).collect::<Vec<_>>())?)
        }
    };
    let mut next = 0;
    let mut picked = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        picked.push(match (&together, row.sampling.temperature > 0.0) {
            (Some(together), true) => {
                next += 1;
                together.at(0, next - 1)?
            }
            _ => penalised(&logits.at(0, i as i32)?.astype(Dtype::Float32)?, row)?
                .argmax(Some(-1), false)?
                .astype(Dtype::Uint32)?,
        });
    }
    stack(&picked.iter().collect::<Vec<_>>(), 0)
}

/// The token of one row: `logits` is `[vocabulary]`, the token a uint32 scalar.
pub(crate) fn one(logits: &Array, row: &Row<'_>) -> Result<Array> {
    sample(&logits.expand_dims(0)?, std::slice::from_ref(row))?.at(0, 0)
}

/// `scores`, float32 `[vocabulary]`, with the row's penalties taken from the tokens it has seen.
fn penalised(scores: &Array, row: &Row<'_>) -> Result<Array> {
    let s = row.sampling;
    if s.repetition_penalty.is_none() && s.presence_penalty.is_none() {
        return Ok(scores.clone());
    }
    let mut seen: Vec<i32> = row.seen.iter().map(|&t| t as i32).collect();
    seen.sort_unstable();
    seen.dedup();
    if seen.is_empty() {
        return Ok(scores.clone());
    }
    let indices = Array::from_i32(&seen, &[seen.len() as i32])?;
    let mut lowered = scores.take(&indices, 0)?;
    if let Some(penalty) = s.repetition_penalty {
        let zero = Array::scalar(0.0f32)?;
        lowered = where_(&lowered.lt(&zero)?, &lowered.mul_scalar(penalty)?, &lowered.mul_scalar(1.0 / penalty)?)?;
    }
    if let Some(penalty) = s.presence_penalty {
        lowered = lowered.add_scalar(-penalty)?;
    }
    scores.scatter(&[&indices], &lowered.reshape(&[seen.len() as i32, 1])?, &[0])
}

/// The tokens of rows that all draw (a temperature above zero): `logits` is `[rows, vocabulary]`,
/// the tokens uint32 `[rows]`.
fn draw(logits: &Array, rows: &[&Row<'_>]) -> Result<Array> {
    let (count, vocabulary) = (rows.len() as i32, logits.shape()[1]);
    let penalties =
        |row: &&Row<'_>| row.sampling.repetition_penalty.is_some() || row.sampling.presence_penalty.is_some();
    let scores = match rows.iter().any(penalties) {
        false => logits.astype(Dtype::Float32)?,
        true => {
            let each = rows
                .iter()
                .enumerate()
                .map(|(i, row)| penalised(&logits.at(0, i as i32)?.astype(Dtype::Float32)?, row))
                .collect::<Result<Vec<_>>>()?;
            stack(&each.iter().collect::<Vec<_>>(), 0)?
        }
    };
    let cooled: Vec<f32> = rows.iter().map(|row| 1.0 / row.sampling.temperature).collect();
    let scores = scores.mul(&Array::from_f32(&cooled, &[count, 1])?)?;
    let kept = filtered(&scores, rows)?;
    // Gumbel noise from a key of the seed and the index: the draw does not depend on the batch
    let uniform = rows
        .iter()
        .map(|row| {
            let mut message = Vec::with_capacity(16);
            message.extend_from_slice(&row.sampling.seed.to_le_bytes());
            message.extend_from_slice(&row.index.to_le_bytes());
            let hash = siphash128([0x0000_7361_6d70_6c65, 0x0000_0000_006b_6579], &message);
            let key = random::key(u64::from_le_bytes(hash[..8].try_into().map_err(|_| Error::new("a short hash"))?))?;
            random::uniform(&[vocabulary], Dtype::Float32, 1e-20, 1.0, Some(&key))
        })
        .collect::<Result<Vec<_>>>()?;
    let gumbel = stack(&uniform.iter().collect::<Vec<_>>(), 0)?.log()?.neg()?.log()?.neg()?;
    kept.add(&gumbel)?.argmax(Some(-1), false)?.astype(Dtype::Uint32)
}

/// `scores`, float32 `[rows, vocabulary]` already divided by the temperatures, with what each
/// row's filters drop at minus infinity.
///
/// The rows are sorted once, by score. `top_k` reads the k-th best score of the order and keeps
/// every score at least as high, the ones equal to it too. `top_p` takes the probabilities in
/// that order, which is theirs as well, and keeps the tokens with less than `p` in the tokens
/// after them. Where tokens of one probability stand on both sides of that line, the order
/// decides which are kept: among equal scores as a sort of the probabilities decides, and among
/// different scores of one probability (closer than float32 tells their exponentials apart) the
/// higher ones.
fn filtered(scores: &Array, rows: &[&Row<'_>]) -> Result<Array> {
    let (count, vocabulary) = (rows.len() as i32, scores.shape()[1]);
    // per row, where the k-th best is in the ascending order; the smallest for a row without
    let kth: Vec<Option<i32>> = rows
        .iter()
        .map(|row| row.sampling.top_k.filter(|&k| k > 0 && i64::from(k) < i64::from(vocabulary)))
        .map(|k| k.map(|k| vocabulary - k as i32))
        .collect();
    let top_p: Vec<Option<f32>> = rows.iter().map(|row| row.sampling.top_p.filter(|&p| p < 1.0)).collect();
    let min_p: Vec<Option<f32>> = rows.iter().map(|row| row.sampling.min_p.filter(|&m| m > 0.0)).collect();
    let (any_k, any_p, any_min) =
        (kth.iter().any(Option::is_some), top_p.iter().any(Option::is_some), min_p.iter().any(Option::is_some));
    if !any_k && !any_p && !any_min {
        return Ok(scores.clone());
    }
    let column = |values: Vec<f32>| Array::from_f32(&values, &[count, 1]);
    let kth_at = || Array::from_i32(&kth.iter().map(|at| at.unwrap_or(0)).collect::<Vec<_>>(), &[count, 1]);
    let mut keep: Option<Array> = None;
    let mut and = |condition: Array| -> Result<()> {
        keep = Some(match keep.take() {
            Some(before) => before.logical_and(&condition)?,
            None => condition,
        });
        Ok(())
    };
    let probabilities = match any_p || any_min {
        true => Some(scores.softmax_precise(1)?),
        false => None,
    };
    match (&probabilities, any_p) {
        (Some(probabilities), true) => {
            let order = scores.argsort(1)?;
            if any_k {
                and(scores.ge(&scores.take_along_axis(&order.take_along_axis(&kth_at()?, 1)?, 1)?)?)?;
            }
            // the smallest set of the best tokens whose probabilities add up to p: those with
            // less than p in the tokens better than them
            let above = probabilities.take_along_axis(&order, 1)?.cumsum(1, true, false)?;
            let p = column(top_p.iter().map(|p| p.unwrap_or(f32::INFINITY)).collect())?;
            let kept = Array::zeros(&[count, vocabulary], Dtype::Bool)?.put_along_axis(&order, &above.lt(&p)?, 1)?;
            and(kept)?;
        }
        _ if any_k => and(scores.ge(&scores.sort(1)?.take_along_axis(&kth_at()?, 1)?)?)?,
        _ => {}
    }
    if let (Some(probabilities), true) = (&probabilities, any_min) {
        let least =
            probabilities.max(Some(1), true)?.mul(&column(min_p.iter().map(|m| m.unwrap_or(0.0)).collect())?)?;
        and(probabilities.ge(&least)?)?;
    }
    match keep {
        Some(keep) => where_(&keep, scores, &Array::scalar(f32::NEG_INFINITY)?),
        None => Ok(scores.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The filters as a row alone had them before the rows were drawn together: a sort of the
    /// scores for `top_k`, a sort of the probabilities for `top_p`. What [`filtered`] must give.
    fn alone_filtered(logits: &Array, s: &Sampling) -> Result<Array> {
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
            let sorted = logits.sort(0)?;
            let kth = sorted.at(0, vocabulary - k as i32)?;
            and(logits.ge(&kth)?)?;
        }
        if s.top_p.is_some() || s.min_p.is_some() {
            let probabilities = logits.softmax_precise(0)?;
            if let Some(p) = s.top_p.filter(|&p| p < 1.0) {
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
        match keep {
            Some(keep) => where_(&keep, logits, &floor),
            None => Ok(logits.clone()),
        }
    }

    /// The token of a row alone, as it was picked before the rows were drawn together.
    fn alone(logits: &Array, row: &Row<'_>) -> Result<Array> {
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
                    scores =
                        where_(&scores.lt(&zero)?, &scores.mul_scalar(penalty)?, &scores.mul_scalar(1.0 / penalty)?)?;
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
        let logits = alone_filtered(&logits.mul_scalar(1.0 / s.temperature)?, s)?;
        let mut message = Vec::with_capacity(16);
        message.extend_from_slice(&s.seed.to_le_bytes());
        message.extend_from_slice(&row.index.to_le_bytes());
        let hash = siphash128([0x0000_7361_6d70_6c65, 0x0000_0000_006b_6579], &message);
        let key = random::key(u64::from_le_bytes(hash[..8].try_into().map_err(|_| Error::new("a short hash"))?))?;
        let uniform = random::uniform(&[logits.shape()[0]], Dtype::Float32, 1e-20, 1.0, Some(&key))?;
        let gumbel = uniform.log()?.neg()?.log()?.neg()?;
        logits.add(&gumbel)?.argmax(Some(-1), false)?.astype(Dtype::Uint32)
    }

    /// Numbers that are the same in every run.
    struct Numbers(u64);

    impl Numbers {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 11
        }

        fn unit(&mut self) -> f32 {
            ((self.next() % (1 << 24)) as f32 + 0.5) / (1 << 24) as f32
        }

        fn normal(&mut self) -> f32 {
            (-2.0 * self.unit().ln()).sqrt() * (std::f32::consts::TAU * self.unit()).cos()
        }
    }

    const KINDS: [&str; 6] = ["bfloat16", "float32", "coarse", "flat", "peaked", "floored"];

    /// Logits `[rows, vocabulary]` of a kind: scores as a model gives them in bfloat16, where
    /// equal scores are common; in float32; rounded to halves, where most scores have equals;
    /// all the same; one far above the rest; half of them at minus infinity, as a hook leaves
    /// them; and ("near zero") tiny ones, whose probabilities are equal where the scores are not.
    fn logits(kind: &str, rows: i32, vocabulary: i32, numbers: &mut Numbers) -> Result<Array> {
        let mut values: Vec<f32> = (0..rows * vocabulary).map(|_| 3.0 * numbers.normal()).collect();
        match kind {
            "coarse" => values.iter_mut().for_each(|v| *v = (*v * 2.0).round() / 2.0),
            "flat" => values.iter_mut().for_each(|v| *v = 1.5),
            "peaked" => values.chunks_mut(vocabulary as usize).for_each(|row| row[row.len() / 3] = 40.0),
            "floored" => values.iter_mut().step_by(2).for_each(|v| *v = f32::NEG_INFINITY),
            "near zero" => values.iter_mut().for_each(|v| *v *= 1e-9),
            _ => {}
        }
        let made = Array::from_f32(&values, &[rows, vocabulary])?;
        match kind {
            "bfloat16" | "peaked" => made.astype(Dtype::Bfloat16),
            _ => Ok(made),
        }
    }

    /// Every pair of the filters' values, the ones that filter nothing and the ones that leave
    /// one token or none among them, at several temperatures.
    fn settings(vocabulary: i32) -> Vec<Sampling> {
        let v = vocabulary as u32;
        let top_k = [None, Some(1), Some(20), Some(v / 2), Some(v - 1), Some(v), Some(v + 7), Some(0)];
        let top_p = [None, Some(1.0), Some(0.95), Some(0.8), Some(0.3), Some(1e-6), Some(0.0)];
        let min_p = [None, Some(0.05), Some(0.5), Some(1.0), Some(0.0)];
        let temperature = [0.7, 1.0, 0.25, 1.9];
        let mut made = Vec::new();
        for (a, &top_k) in top_k.iter().enumerate() {
            for (b, &top_p) in top_p.iter().enumerate() {
                for (c, &min_p) in min_p.iter().enumerate() {
                    let temperature = temperature[(a + b + c) % temperature.len()];
                    let seed = made.len() as u64 * 31 + 5;
                    made.push(Sampling { temperature, top_k, top_p, min_p, seed, ..Sampling::greedy() });
                }
            }
        }
        made
    }

    fn bits(array: &Array) -> Result<Vec<u32>> {
        Ok(array.to_vec_f32()?.into_iter().map(f32::to_bits).collect())
    }

    /// `filtered` over the rows of `logits`, each with one of `samplings`, against each row alone.
    fn same_filtered(kind: &str, logits: &Array, samplings: &[Sampling]) -> Result<()> {
        let cooled: Vec<f32> = samplings.iter().map(|s| 1.0 / s.temperature).collect();
        let scores = logits.astype(Dtype::Float32)?.mul(&Array::from_f32(&cooled, &[cooled.len() as i32, 1])?)?;
        let rows: Vec<Row<'_>> = samplings.iter().map(|sampling| Row { sampling, index: 0, seen: &[] }).collect();
        let together = filtered(&scores, &rows.iter().collect::<Vec<_>>())?;
        for (i, sampling) in samplings.iter().enumerate() {
            let row = logits.at(0, i as i32)?.astype(Dtype::Float32)?.mul_scalar(1.0 / sampling.temperature)?;
            let (expected, got) = (bits(&alone_filtered(&row, sampling)?)?, bits(&together.at(0, i as i32)?)?);
            let differ = expected.iter().zip(&got).filter(|(a, b)| a != b).count();
            assert_eq!(differ, 0, "{kind} logits, row {i} of {}: {sampling:?}", samplings.len());
        }
        Ok(())
    }

    #[test]
    fn filters_keep_what_a_row_alone_keeps() -> Result<()> {
        let mut numbers = Numbers(11);
        for vocabulary in [257, 4096] {
            let settings = settings(vocabulary);
            for kind in KINDS {
                // eight rows of different settings, then rows that share one
                for group in settings.chunks(8) {
                    same_filtered(kind, &logits(kind, group.len() as i32, vocabulary, &mut numbers)?, group)?;
                }
                for sampling in settings.iter().step_by(37) {
                    let group = vec![sampling.clone(); 3];
                    same_filtered(kind, &logits(kind, 3, vocabulary, &mut numbers)?, &group)?;
                }
            }
        }
        Ok(())
    }

    /// At the size of a model's vocabulary, where the sort is made of merged blocks.
    #[test]
    fn filters_keep_what_a_row_alone_keeps_of_a_large_vocabulary() -> Result<()> {
        let vocabulary = 248_320;
        let mut numbers = Numbers(13);
        let settings = settings(vocabulary);
        for (round, kind) in ["bfloat16", "coarse", "float32", "peaked"].into_iter().enumerate() {
            let group: Vec<Sampling> = settings.iter().skip(round * 5).step_by(23).take(12).cloned().collect();
            for group in group.chunks(4) {
                same_filtered(kind, &logits(kind, group.len() as i32, vocabulary, &mut numbers)?, group)?;
            }
        }
        // the usual settings, one row and several
        let usual = Sampling { temperature: 0.7, top_k: Some(20), top_p: Some(0.8), ..Sampling::greedy() };
        for rows in [1, 2, 8] {
            let group = vec![usual.clone(); rows];
            same_filtered("bfloat16", &logits("bfloat16", rows as i32, vocabulary, &mut numbers)?, &group)?;
        }
        Ok(())
    }

    /// The tokens of a batch are those of its rows alone: rows that draw with and without
    /// filters and penalties, and rows that take the best score, in one batch.
    #[test]
    fn tokens_are_those_of_the_rows_alone() -> Result<()> {
        let mut numbers = Numbers(17);
        for vocabulary in [257, 4096, 50_000] {
            let settings = settings(vocabulary);
            let seen: Vec<u32> = (0..300).map(|_| (numbers.next() % vocabulary as u64) as u32).collect();
            for (round, kind) in KINDS.into_iter().enumerate() {
                let mut samplings: Vec<Sampling> =
                    settings.iter().skip(round).step_by(if vocabulary > 4096 { 41 } else { 7 }).cloned().collect();
                for (i, sampling) in samplings.iter_mut().enumerate() {
                    match i % 6 {
                        1 => sampling.repetition_penalty = Some(1.3),
                        2 => sampling.presence_penalty = Some(0.6),
                        3 => (sampling.repetition_penalty, sampling.presence_penalty) = (Some(1.1), Some(1.5)),
                        4 if i % 4 == 0 => sampling.temperature = 0.0,
                        5 if i % 4 == 1 => (sampling.temperature, sampling.repetition_penalty) = (0.0, Some(1.2)),
                        _ => {}
                    }
                }
                for group in samplings.chunks(6) {
                    let logits = logits(kind, group.len() as i32, vocabulary, &mut numbers)?;
                    let rows: Vec<Row<'_>> = group
                        .iter()
                        .enumerate()
                        .map(|(i, sampling)| Row { sampling, index: numbers.next() % 5000, seen: &seen[..i * 50] })
                        .collect();
                    let together = sample(&logits, &rows)?.to_vec::<u32>()?;
                    for (i, row) in rows.iter().enumerate() {
                        let expected = alone(&logits.at(0, i as i32)?, row)?.to_vec::<u32>()?;
                        assert_eq!(vec![together[i]], expected, "{kind} logits, row {i}: {:?}", row.sampling);
                        assert_eq!(one(&logits.at(0, i as i32)?, row)?.to_vec::<u32>()?, expected);
                    }
                }
            }
        }
        Ok(())
    }

    /// Scores equal to the k-th best are all kept, and `top_p` among equal scores keeps as many
    /// as their probabilities allow.
    #[test]
    fn equal_scores() -> Result<()> {
        let scores = Array::from_f32(&[1.0, 3.0, 2.0, 2.0, 0.0, 2.0, 2.0, -1.0], &[1, 8])?;
        let kept = |sampling: Sampling| -> Result<Vec<bool>> {
            let row = Row { sampling: &sampling, index: 0, seen: &[] };
            Ok(filtered(&scores, &[&row])?.to_vec_f32()?.into_iter().map(f32::is_finite).collect())
        };
        let drawn = Sampling::temperature(1.0, 0);
        let two = kept(Sampling { top_k: Some(2), ..drawn.clone() })?;
        assert_eq!(two, [false, true, true, true, false, true, true, false]);
        assert_eq!(kept(Sampling { top_k: Some(5), ..drawn.clone() })?, two);
        assert_eq!(kept(Sampling { top_k: Some(6), ..drawn.clone() })?.iter().filter(|&&k| k).count(), 6);
        // the best has 0.37 and each of the four equal ones 0.14: 0.6 is reached by three tokens
        let some = kept(Sampling { top_p: Some(0.6), ..drawn.clone() })?;
        assert!(some[1] && !some[0] && !some[4] && !some[7]);
        assert_eq!(some.iter().filter(|&&k| k).count(), 3);
        let both = kept(Sampling { top_k: Some(2), top_p: Some(0.6), ..drawn.clone() })?;
        assert_eq!(both, some);
        Ok(())
    }

    /// Where scores that differ have one probability (scores closer than float32 tells their
    /// exponentials apart) and `top_p` keeps some of them: as many as a row alone kept, and the
    /// ones of the highest scores, where a sort of the probabilities kept whichever it put last.
    #[test]
    fn different_scores_of_one_probability() -> Result<()> {
        let mut numbers = Numbers(23);
        let logits = logits("near zero", 3, 4096, &mut numbers)?;
        for top_p in [0.95, 0.5, 0.01] {
            let sampling = Sampling { top_p: Some(top_p), ..Sampling::temperature(1.0, 0) };
            let rows: Vec<Row<'_>> = (0..3).map(|_| Row { sampling: &sampling, index: 0, seen: &[] }).collect();
            let together = filtered(&logits, &rows.iter().collect::<Vec<_>>())?;
            for i in 0..3 {
                let scores = logits.at(0, i)?;
                let (expected, got) =
                    (alone_filtered(&scores, &sampling)?.to_vec_f32()?, together.at(0, i)?.to_vec_f32()?);
                let kept = got.iter().filter(|x| x.is_finite()).count();
                assert_eq!(kept, expected.iter().filter(|x| x.is_finite()).count());
                assert!(kept > 0 && kept < 4096);
                let least = got.iter().copied().filter(|x| x.is_finite()).fold(f32::INFINITY, f32::min);
                let dropped = scores.to_vec_f32()?.into_iter().zip(&got).filter(|(_, kept)| !kept.is_finite());
                assert!(dropped.map(|(score, _)| score).fold(f32::NEG_INFINITY, f32::max) <= least);
            }
        }
        Ok(())
    }

    /// A `top_k` of the vocabulary's size or more, however large, filters nothing.
    #[test]
    fn top_k_beyond_the_vocabulary() -> Result<()> {
        let mut numbers = Numbers(19);
        let logits = logits("bfloat16", 2, 4096, &mut numbers)?;
        let plain = Sampling::temperature(0.8, 3);
        let expected = sample(
            &logits,
            &[Row { sampling: &plain, index: 9, seen: &[] }, Row { sampling: &plain, index: 4, seen: &[] }],
        )?
        .to_vec::<u32>()?;
        for top_k in [4096, 4097, i32::MAX as u32, i32::MAX as u32 + 1, u32::MAX] {
            let sampling = Sampling { top_k: Some(top_k), ..plain.clone() };
            let rows =
                [Row { sampling: &sampling, index: 9, seen: &[] }, Row { sampling: &sampling, index: 4, seen: &[] }];
            assert_eq!(sample(&logits, &rows)?.to_vec::<u32>()?, expected, "top_k {top_k}");
        }
        Ok(())
    }
}
