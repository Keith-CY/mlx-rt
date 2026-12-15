//! A grammar of one's own on the batcher: [`Choices`] holds a request's answer to one of a few
//! texts given with it, a label of a classifier or the name of a tool. It is written with the
//! public items of `mlx-rt` alone, as a constraint that is not this repository's would be: a
//! grammar library of another kind (regular expressions, a context-free grammar) is plugged in
//! the same way, with its own state where this one has the bytes written so far.
//!
//! What the batcher asks of such a hook ([`LogitsHook`]):
//!
//! - [`LogitsHook::wants`]: which requests it holds. While none is running the batcher works as
//!   without a hook.
//! - [`LogitsHook::logits_after`]: the scores of a step, a row per token to pick, with the
//!   tokens each row comes after. The hook leaves the tokens the answer can go on with and sets
//!   the others to negative infinity.
//! - [`LogitsHook::checks_proposed`], [`LogitsHook::admits`]: with these, tokens proposed for a
//!   held request (speculative decoding) are checked instead of left out. What the hook does to
//!   a row must then depend on the tokens the row comes after and on nothing else, since it is
//!   asked about tokens that may not stay: so this one keeps no state that moves with the
//!   answer, and reads where the answer is from the tokens each time.
//! - [`LogitsHook::expects`]: the tokens that must come, where the grammar leaves one. The
//!   batcher reads them in the same step as the token before them.
//! - [`LogitsHook::ended`]: a request is gone, its answer ended or not. The hook takes it out
//!   of its table.
//!
//! What the hook needs and the batcher does not give it comes from whoever submits the request:
//! the bytes each token writes (`mlx_rt_chat::Text::token_bytes` for a tokenizer that crate
//! reads), the token that ends an answer, and where each request's prompt ends, since the
//! tokens a row comes after are the prompt's and the answer's together. A request's number is
//! known once it is submitted, and the worker may ask about it at once, or tell that it is
//! gone: [`Choices::submit`] holds the table of requests while it submits, and the worker
//! waits for it.
//!
//! The answer is matched by its bytes, not by one way of cutting a choice into tokens: a
//! tokenizer writes the same text in several ways, and a model may pick any of them.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use mlx_rt::serve::{BatchHandle, Generation, HookRow, LogitsHook, Request};
use mlx_rt::{Array, Result};

/// The hook, and the handle requests are submitted through: clones share the table of requests.
/// One goes to [`BatcherOptions::hook`](mlx_rt::serve::BatcherOptions::hook).
#[derive(Clone)]
pub struct Choices(Arc<Shared>);

struct Shared {
    /// What each token writes, by id: `None` for one that writes no text of an answer
    tokens: Vec<Option<Vec<u8>>>,
    /// The token that ends an answer
    end: u32,
    held: Mutex<HashMap<u64, Entry>>,
}

/// A request held: where its prompt ends, and the texts its answer is one of.
struct Entry {
    prompt: usize,
    choices: Arc<[Vec<u8>]>,
}

impl Choices {
    /// `tokens` are the bytes each token of the model's vocabulary writes, by id, `None` for
    /// those that write none (special tokens); `end` is the token that ends an answer.
    pub fn new(tokens: Vec<Option<Vec<u8>>>, end: u32) -> Choices {
        Choices(Arc::new(Shared { tokens, end, held: Mutex::new(HashMap::new()) }))
    }

    /// Submits `request` with its answer held to one of `choices`, then the token that ends it:
    /// that token is made one of the request's stop sequences. A choice that begins another
    /// (`"no"`, `"none"`) is one the model may end at or go on from. The request is held until
    /// the batcher tells that it is gone.
    pub fn submit(&self, batcher: &BatchHandle, mut request: Request, choices: &[&str]) -> Result<Generation> {
        if choices.is_empty() || choices.iter().any(|choice| choice.is_empty()) {
            return Err(mlx_rt::Error::new("the choices are texts, one or more, none of them empty"));
        }
        let choices: Arc<[Vec<u8>]> = choices.iter().map(|choice| choice.as_bytes().to_vec()).collect();
        let end = vec![self.0.end];
        if !request.stop.contains(&end) {
            request.stop.push(end);
        }
        let prompt = request.tokens.len();
        // the worker asks about the request, or tells that it is gone, only once it is in the
        // table: it waits for this lock
        let mut held = self.0.held.lock().unwrap_or_else(|e| e.into_inner());
        let generation = batcher.submit(request)?;
        held.insert(generation.id(), Entry { prompt, choices });
        Ok(generation)
    }

    /// How many requests are held now.
    pub fn held(&self) -> usize {
        self.0.held.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

impl Shared {
    /// What `answer`, tokens of an answer, wrote: `None` if one of them writes nothing or is
    /// not in the vocabulary.
    fn written(&self, answer: &[u32]) -> Option<Vec<u8>> {
        let mut text = Vec::new();
        for &token in answer {
            text.extend_from_slice(self.tokens.get(token as usize)?.as_deref()?);
        }
        Some(text)
    }

    /// Whether `token` may follow `text`, what an answer held to `choices` has written: its
    /// bytes go on towards a choice, or it ends an answer that is one.
    fn takes(&self, choices: &[Vec<u8>], text: &[u8], token: u32) -> bool {
        if token == self.end {
            return choices.iter().any(|choice| choice == text);
        }
        match self.tokens.get(token as usize) {
            Some(Some(bytes)) if !bytes.is_empty() => choices
                .iter()
                .any(|choice| choice.get(..text.len()) == Some(text) && choice[text.len()..].starts_with(bytes)),
            _ => false,
        }
    }

    /// The tokens that may follow `text`.
    fn allowed(&self, choices: &[Vec<u8>], text: &[u8]) -> Vec<u32> {
        (0..self.tokens.len() as u32).filter(|token| self.takes(choices, text, *token)).collect()
    }
}

impl LogitsHook for Choices {
    fn logits(&mut self, _rows: &[HookRow], logits: Array) -> Result<Array> {
        Ok(logits)
    }

    fn logits_after(&mut self, rows: &[HookRow], seen: &[&[u32]], logits: Array) -> Result<Array> {
        let width = logits.shape().last().copied().unwrap_or(0) as usize;
        let held = self.0.held.lock().unwrap_or_else(|e| e.into_inner());
        // added to the scores: nothing to a token the answer can go on with, and to every token
        // of a row that is not held
        let mut added = vec![0.0f32; rows.len() * width];
        for ((row, seen), added) in rows.iter().zip(seen).zip(added.chunks_mut(width.max(1))) {
            let Some(request) = held.get(&row.request) else { continue };
            // an answer that ended (its last token is read with the others of its step) or left
            // the choices is not held further: nothing is left to pick from
            let Some(text) = seen.get(request.prompt..).and_then(|answer| self.0.written(answer)) else { continue };
            let allowed = self.0.allowed(&request.choices, &text);
            if allowed.is_empty() {
                continue;
            }
            added.fill(f32::NEG_INFINITY);
            for token in allowed {
                if let Some(score) = added.get_mut(token as usize) {
                    *score = 0.0;
                }
            }
        }
        let mut added = Array::from_f32(&added, &[rows.len() as i32, width as i32])?;
        if let Some(dtype) = logits.dtype() {
            added = added.astype(dtype)?;
        }
        logits.add(&added)
    }

    fn wants(&self, request: u64) -> bool {
        self.0.held.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&request)
    }

    fn checks_proposed(&self, request: u64) -> bool {
        self.wants(request)
    }

    fn admits(&mut self, request: u64, seen: &[u32], proposed: &[u32]) -> usize {
        let held = self.0.held.lock().unwrap_or_else(|e| e.into_inner());
        let Some(request) = held.get(&request) else { return proposed.len() };
        let Some(mut text) = seen.get(request.prompt..).and_then(|answer| self.0.written(answer)) else { return 0 };
        let mut admitted = 0;
        for &token in proposed {
            if !self.0.takes(&request.choices, &text, token) {
                break;
            }
            admitted += 1;
            // the token that ends the answer is its last: nothing proposed after it is read
            if token == self.0.end {
                break;
            }
            text.extend_from_slice(self.0.tokens[token as usize].as_deref().unwrap_or_default());
        }
        admitted
    }

    fn expects(&mut self, request: u64, seen: &[u32], most: usize) -> Vec<u32> {
        let held = self.0.held.lock().unwrap_or_else(|e| e.into_inner());
        let Some(request) = held.get(&request) else { return Vec::new() };
        let Some(mut text) = seen.get(request.prompt..).and_then(|answer| self.0.written(answer)) else {
            return Vec::new();
        };
        // while one token is all the choices leave, it is the one that comes
        let mut expected = Vec::new();
        while expected.len() < most {
            let [token] = self.0.allowed(&request.choices, &text)[..] else { break };
            expected.push(token);
            if token == self.0.end {
                break;
            }
            text.extend_from_slice(self.0.tokens[token as usize].as_deref().unwrap_or_default());
        }
        expected
    }

    fn ended(&mut self, request: u64) {
        self.0.held.lock().unwrap_or_else(|e| e.into_inner()).remove(&request);
    }
}
