//! A frequency penalty on the batcher: a token loses the penalty once for each time it stands
//! among the last tokens of its sequence.
//!
//! [`Sampling`](super::Sampling) has a repetition and a presence penalty, which look at whether a
//! token was seen. This one counts how often, over a window, and is done in the logits hook, which
//! is given the tokens each row comes after ([`LogitsHook::logits_after`]): the prompt counts too.
//! What it takes from a row depends on the row's request and on the tokens before it and on
//! nothing else, so proposed tokens are checked as usual ([`LogitsHook::checks_proposed`]).
//!
//! [`FrequencyPenalty`] is a hook by itself, and a part of one: a hook that does more calls
//! [`FrequencyPenalty::apply`] on its logits and answers [`LogitsHook::wants`] and
//! [`LogitsHook::ended`] with it too.
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::array::Array;
use crate::error::Result;

use super::batcher::{Generation, HookRow, LogitsHook};

/// The requests with a frequency penalty, and what takes it from their logits.
///
/// Clones share the requests: one is the batcher's hook (or inside it), another is where the
/// requests are submitted.
#[derive(Clone)]
pub struct FrequencyPenalty {
    by_request: Arc<Mutex<HashMap<u64, f32>>>,
    window: usize,
}

impl FrequencyPenalty {
    /// Counts a token over the last `window` tokens of its sequence, the prompt included.
    pub fn new(window: usize) -> FrequencyPenalty {
        FrequencyPenalty { by_request: Arc::default(), window }
    }

    fn table(&self) -> MutexGuard<'_, HashMap<u64, f32>> {
        self.by_request.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Submits a request with `submit` and notes its penalty, if it has one, before the worker
    /// can ask about it: the worker waits for the table while the request is submitted.
    /// `submit` returns the request's [`Generation`] and whatever else the caller keeps of it.
    pub fn submit<T>(
        &self,
        penalty: Option<f32>,
        submit: impl FnOnce() -> Result<(Generation, T)>,
    ) -> Result<(Generation, T)> {
        let Some(penalty) = penalty else { return submit() };
        let mut table = self.table();
        let submitted = submit()?;
        table.insert(submitted.0.id(), penalty);
        Ok(submitted)
    }

    /// Gives request `request` ([`Generation::id`]) a penalty. A request already running may read
    /// a step without it; [`FrequencyPenalty::submit`] leaves no such step.
    pub fn set(&self, request: u64, penalty: f32) {
        self.table().insert(request, penalty);
    }

    /// Whether the request has a penalty.
    pub fn wants(&self, request: u64) -> bool {
        self.table().contains_key(&request)
    }

    /// The request is gone: its penalty is forgotten.
    pub fn ended(&self, request: u64) {
        self.table().remove(&request);
    }

    /// `logits` (`[rows, vocabulary]`) with the rows of the requests that have a penalty lowered:
    /// `seen[i]` is what row `i` comes after. The other rows are as they were.
    pub fn apply(&self, rows: &[HookRow], seen: &[&[u32]], logits: Array) -> Result<Array> {
        let width = logits.shape().last().copied().unwrap_or(0);
        let (mut at_row, mut at_token, mut less) = (Vec::new(), Vec::new(), Vec::new());
        {
            let table = self.table();
            if table.is_empty() {
                return Ok(logits);
            }
            for (row, (asked, seen)) in rows.iter().zip(seen).enumerate() {
                let Some(&penalty) = table.get(&asked.request) else { continue };
                for (token, amount) in amounts(seen, penalty, self.window) {
                    if (token as i64) < width as i64 {
                        at_row.push(row as i32);
                        at_token.push(token as i32);
                        less.push(-amount);
                    }
                }
            }
        }
        if less.is_empty() {
            return Ok(logits);
        }
        let count = less.len() as i32;
        let mut less = Array::from_f32(&less, &[count, 1, 1])?;
        if let Some(dtype) = logits.dtype() {
            less = less.astype(dtype)?;
        }
        logits.scatter_add(
            &[&Array::from_i32(&at_row, &[count])?, &Array::from_i32(&at_token, &[count])?],
            &less,
            &[0, 1],
        )
    }
}

impl LogitsHook for FrequencyPenalty {
    fn logits(&mut self, _rows: &[HookRow], logits: Array) -> Result<Array> {
        Ok(logits)
    }

    fn logits_after(&mut self, rows: &[HookRow], seen: &[&[u32]], logits: Array) -> Result<Array> {
        self.apply(rows, seen, logits)
    }

    fn wants(&self, request: u64) -> bool {
        FrequencyPenalty::wants(self, request)
    }

    fn checks_proposed(&self, request: u64) -> bool {
        FrequencyPenalty::wants(self, request)
    }

    fn ended(&mut self, request: u64) {
        FrequencyPenalty::ended(self, request);
    }
}

/// What each token among the last `window` of `seen` loses: `penalty` for each time it is
/// there. In the order of the tokens.
fn amounts(seen: &[u32], penalty: f32, window: usize) -> Vec<(u32, f32)> {
    let mut recent = seen[seen.len().saturating_sub(window)..].to_vec();
    recent.sort_unstable();
    let mut out: Vec<(u32, f32)> = Vec::new();
    for token in recent {
        match out.last_mut() {
            Some((last, amount)) if *last == token => *amount += penalty,
            _ => out.push((token, penalty)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_loses_the_penalty_for_each_time_it_was_seen() {
        assert_eq!(amounts(&[], 0.5, 20), vec![]);
        assert_eq!(amounts(&[7, 3, 7, 7], 0.5, 20), vec![(3, 0.5), (7, 1.5)]);
        assert_eq!(amounts(&[4, 4], -1.0, 20), vec![(4, -2.0)]);
    }

    #[test]
    fn only_the_last_tokens_count() {
        let mut seen = vec![99; 100];
        seen.extend(0..19);
        let counted = amounts(&seen, 1.0, 20);
        assert_eq!(counted.len(), 20);
        assert_eq!(counted.last(), Some(&(99, 1.0)));
        assert_eq!(amounts(&seen, 1.0, 0), vec![]);
        assert_eq!(amounts(&seen, 1.0, usize::MAX).last(), Some(&(99, 100.0)));
    }
}
