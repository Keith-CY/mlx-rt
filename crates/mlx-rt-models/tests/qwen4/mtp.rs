//! The multi-token-prediction head on the small Qwen4 of `common.rs`: with it proposing through
//! the library's batcher, every request gets the tokens the model without the head gives it read
//! alone; and what the head proposes after a prompt does not depend on the pieces the prompt was
//! read in.
#![allow(clippy::ptr_arg)]
#[path = "common.rs"]
mod common;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{Alone, Names};
use mlx_rt::serve::{
    Ask, Batch, BatchHandle, BatchModel, BatchSequence, BatchStats, Batcher, BatcherOptions, FrequencyPenalty, HookRow,
    LogitsHook, ModelProposer, PagedCache, Proposer, Request, Sampling, Speculation,
};
use mlx_rt::{eval_all, weights_fingerprint, Array, ChunkSize, Cx, Dtype, Result, Worker};
use mlx_rt_models::qwen4::model::Model;
use mlx_rt_models::qwen4::mtp::Mtp;
use mlx_rt_models::qwen4::served::Served;

type Answers = Arc<Mutex<HashMap<Vec<u32>, Vec<u32>>>>;

/// Proposes the next tokens of the answers it was told, by prompt: all of them right.
struct Knows(Answers);

impl Proposer for Knows {
    fn propose(&mut self, _cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>> {
        let answers = self.0.lock().unwrap();
        Ok(asks
            .iter()
            .map(|ask| {
                let (prompt, generated) = ask.tokens.split_at(ask.prompt);
                let Some(answer) = answers.get(prompt) else { return Vec::new() };
                answer.iter().skip(generated.len()).take(ask.most).copied().collect()
            })
            .collect())
    }
}

fn serve(dir: &PathBuf, proposer: ModelProposer, step: usize) -> (Worker, BatchHandle) {
    let worker = Worker::spawn("mtp").unwrap();
    let path = dir.clone();
    let model = worker
        .own(move || {
            let plain = common::load(&path)?.served_layers().len();
            let served = Served::new(common::load_with_head(&path)?, weights_fingerprint(&path)?)?;
            assert!(served.proposes());
            // the head's attention: keys and values, block keys, the scorer's last keys
            assert_eq!(served.layers().len(), plain + 3);
            Ok(served)
        })
        .unwrap();
    let options = BatcherOptions {
        block_size: common::BLOCK,
        step: ChunkSize::Fixed(step),
        speculation: Some(Speculation { adaptive: false, ..Speculation::new(proposer) }),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle)
}

fn settled(handle: &BatchHandle) -> BatchStats {
    let start = Instant::now();
    loop {
        let stats = handle.stats();
        if (stats.running == 0 && stats.steps > 0) || start.elapsed() > Duration::from_secs(20) {
            return stats;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Prompts on both sides of the positions every query reads whole, and how many tokens each gets.
fn requests() -> Vec<(Vec<u32>, usize)> {
    (0..6).map(|i| (common::prompt([1, 5, 33, 64, 17, 130][i], 20 + i as u32), 9 + (i * 7) % 13)).collect()
}

/// What the model without the head gives each request, read alone.
fn expected(worker: &Worker, dir: &PathBuf, requests: &[(Vec<u32>, usize)]) -> Vec<Vec<u32>> {
    let (requests, dir) = (requests.to_vec(), dir.clone());
    worker
        .run(move || {
            let model = common::load(&dir)?;
            assert!(model.mtp.is_none());
            requests.iter().map(|(p, n)| Ok(Alone::greedy(&model, p, p.len(), *n)?.0)).collect::<Result<Vec<_>>>()
        })
        .unwrap()
}

#[test]
fn the_heads_proposals_change_no_token() {
    let dir = common::write_with("mtp-tokens", Dtype::Float32, Names::Vlm { separate: true }, true);
    // prompts in one piece, and in pieces of 16 between other steps
    for step in [512, 16] {
        let (worker, handle) = serve(&dir, ModelProposer::new(), step);
        let requests = requests();
        let expected = expected(&worker, &dir, &requests);
        for ((tokens, count), expected) in requests.iter().zip(&expected) {
            let mut request = Request::new(tokens.clone(), *count as u32);
            request.speculate = 1;
            let got: Vec<u32> = handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
            assert_eq!(&got, expected, "a prompt of {} tokens, steps of {step}", tokens.len());
        }
        let stats = settled(&handle);
        // a proposal at every step after a request's first token, however few hold with random
        // weights
        assert!(stats.verified > 40 && stats.proposed == stats.verified, "{stats:?}");
        // the two at once: each gets its own tokens
        let threads: Vec<_> = [3usize, 5]
            .into_iter()
            .map(|i| {
                let (handle, (tokens, count)) = (handle.clone(), requests[i].clone());
                std::thread::spawn(move || {
                    let mut request = Request::new(tokens, count as u32);
                    request.speculate = 1;
                    handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
                })
            })
            .collect();
        for (thread, i) in threads.into_iter().zip([3usize, 5]) {
            assert_eq!(thread.join().unwrap(), expected[i], "request {i} beside another, steps of {step}");
        }
        drop(handle);
        drop(worker);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_head_proposes_from_an_embedding_table_left_in_the_files() {
    let dir = common::write_with("mtp-embedding-files", Dtype::Float32, Names::Vlm { separate: true }, true);
    // the token a step picks is on the GPU when the head is built: its row is read from the files
    for step in [512, 16] {
        let worker = Worker::spawn("mtp").unwrap();
        let path = dir.clone();
        let model = worker
            .own(move || {
                let model = common::load_head_with(&path, |config| config.embedding_in_files = true)?;
                assert!(model.input().in_memory().is_none());
                Served::new(model, weights_fingerprint(&path)?)
            })
            .unwrap();
        let options = BatcherOptions {
            block_size: common::BLOCK,
            step: ChunkSize::Fixed(step),
            speculation: Some(Speculation { adaptive: false, ..Speculation::new(ModelProposer::new()) }),
            ..BatcherOptions::default()
        };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        let requests = requests();
        let expected = expected(&worker, &dir, &requests);
        for ((tokens, count), expected) in requests.iter().zip(&expected) {
            let mut request = Request::new(tokens.clone(), *count as u32);
            request.speculate = 2;
            let got: Vec<u32> = handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
            assert_eq!(&got, expected, "a prompt of {} tokens, steps of {step}", tokens.len());
        }
        let stats = settled(&handle);
        assert!(stats.verified > 40, "{stats:?}");
        drop(handle);
        drop(worker);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn accepted_proposals_leave_the_heads_cache_right() {
    // another proposer that knows the answers gives three tokens a step, all accepted: the head
    // then writes its entries behind spans of four tokens, and its own proposals, read where the
    // other gives fewer than two (the last steps of a request), are checked like any
    let dir = common::write_with("mtp-accepted", Dtype::Float32, Names::Vlm { separate: true }, true);
    let answers: Answers = Arc::new(Mutex::new(HashMap::new()));
    let (worker, handle) = serve(&dir, ModelProposer::with(Knows(answers.clone())), 512);
    let requests = requests();
    let expected = expected(&worker, &dir, &requests);
    for ((tokens, _), expected) in requests.iter().zip(&expected) {
        answers.lock().unwrap().insert(tokens.clone(), expected.clone());
    }
    for ((tokens, count), expected) in requests.iter().zip(&expected) {
        let mut request = Request::new(tokens.clone(), *count as u32);
        request.speculate = 3;
        let got: Vec<u32> = handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(&got, expected, "a prompt of {} tokens", tokens.len());
    }
    let stats = settled(&handle);
    assert!(stats.accepted > 30, "{stats:?}");
    // sampled at a temperature, with a seed: the tokens of the same request without proposals
    let sampled = |speculate: u32| {
        let mut request = Request::new(requests[2].0.clone(), 16);
        request.sampling = Sampling::temperature(0.8, 5);
        request.speculate = speculate;
        handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
    };
    assert_eq!(sampled(1), sampled(0));
    drop(handle);
    drop(worker);
    std::fs::remove_dir_all(dir).unwrap();
}

/// One sequence read through a cache of its own, the head after each piece: the scores the head
/// gives for the token after `picked`, were `picked` the token that follows the last one read.
struct Driven {
    cache: PagedCache,
    table: Vec<u32>,
    tokens: Vec<u32>,
    /// What the head goes on from after the last piece that sampled
    state: Option<Array>,
}

impl Driven {
    fn new(model: &Model) -> Driven {
        Driven {
            cache: PagedCache::new(model.served_layers(), common::BLOCK, 64, 1).unwrap(),
            table: Vec::new(),
            tokens: Vec::new(),
            state: None,
        }
    }

    /// Blocks for the sequence's first `positions` positions.
    fn reserve(&mut self, positions: usize) {
        while self.table.len() * (common::BLOCK as usize) < positions {
            self.table.push(self.cache.allocate().expect("a free block"));
        }
    }

    /// One token at the position after the last read, `depth` beyond it, in a batch of its own.
    fn one(&mut self, token: u32, depth: usize) -> Result<Batch> {
        let position = self.tokens.len() + depth;
        self.reserve(position + 1);
        let mut batch = Batch::new(common::BLOCK);
        batch.push(BatchSequence {
            tokens: &[token],
            position: position as i32,
            table: &self.table,
            slot: 0,
            fresh: false,
            sample: true,
            bidirectional: &[],
        })?;
        Ok(batch)
    }

    /// Has the head go on from the state the last piece left, `proposed` being the tokens it is
    /// taken to have proposed, one after another: the scores of the token after each.
    fn go_on(&mut self, model: &Model, proposed: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut state = self.state.clone().expect("a piece that sampled");
        let mut out = Vec::new();
        for (depth, &token) in proposed.iter().enumerate() {
            let batch = self.one(token, depth)?;
            let (scores, next) = {
                let mut view = self.cache.view(&batch)?;
                model.propose_further(&batch, &mut view, &state, depth)?.expect("a head")
            };
            let mut arrays = self.cache.arrays();
            arrays.extend([&scores, &next]);
            eval_all(&arrays)?;
            assert_eq!(next.shape(), state.shape());
            out.push(scores.astype(Dtype::Float32)?.to_vec_f32()?);
            state = next;
        }
        Ok(out)
    }

    /// Reads `tokens`; `next` is the prompt's token after them, or `None` at its end, where the
    /// piece samples and the head is asked with `picked`.
    fn read(&mut self, model: &Model, tokens: &[u32], next: Option<u32>, picked: u32) -> Result<Option<Vec<f32>>> {
        let position = self.tokens.len();
        self.reserve(position + tokens.len());
        let mut batch = Batch::new(common::BLOCK);
        batch.push(BatchSequence {
            tokens,
            position: position as i32,
            table: &self.table,
            slot: 0,
            fresh: position == 0,
            sample: next.is_none(),
            bidirectional: &[],
        })?;
        batch.set_history(0, &self.tokens[position.saturating_sub(model.config.context())..])?;
        if let Some(next) = next {
            batch.set_next(0, next)?;
        }
        let scores = {
            let mut view = self.cache.view(&batch)?;
            let hidden = model.hidden_batch(&batch, &mut view)?;
            let head = model.mtp.as_ref().unwrap();
            view.put_aside(head.cache.attention, vec![hidden]);
            let (picked, wanted): (Array, &[usize]) = match next {
                Some(_) => (Array::zeros(&[0], Dtype::Int32)?, &[]),
                None => (Array::from_i32(&[picked as i32], &[1])?, &[0]),
            };
            let scores = model.propose(&batch, &mut view, &picked, wanted)?;
            self.state = scores.as_ref().and_then(|_| model.proposal_state(&view));
            scores
        };
        let mut arrays = self.cache.arrays();
        arrays.extend(self.cache.state_arrays());
        arrays.extend(scores.iter());
        arrays.extend(self.state.iter());
        eval_all(&arrays)?;
        self.tokens.extend_from_slice(tokens);
        scores.map(|scores| scores.astype(Dtype::Float32)?.to_vec_f32()).transpose()
    }

    /// The head's scores after `prompt` read in pieces of `piece` tokens.
    fn after(model: &Model, prompt: &[u32], piece: usize, picked: u32) -> Result<Vec<f32>> {
        let mut driven = Driven::new(model);
        let mut scores = None;
        let mut read = 0;
        for tokens in prompt.chunks(piece) {
            read += tokens.len();
            scores = driven.read(model, tokens, prompt.get(read).copied(), picked)?;
        }
        Ok(scores.expect("the last piece samples"))
    }
}

#[test]
fn the_heads_scores_do_not_depend_on_the_pieces_a_prompt_is_read_in() {
    let dir = common::write_with("mtp-pieces", Dtype::Float32, Names::Vlm { separate: true }, true);
    let model = common::load_with_head(&dir).unwrap();
    // within the positions every query reads whole, and beyond them, where blocks are selected
    for length in [13usize, 41] {
        let prompt = common::prompt(length, 31);
        let whole = Driven::after(&model, &prompt, length, 7).unwrap();
        assert_eq!(whole.len(), common::VOCAB as usize);
        for piece in [1usize, 5, 8] {
            let pieces = Driven::after(&model, &prompt, piece, 7).unwrap();
            let worst = common::worst(&whole, &pieces);
            assert!(worst < 2e-3, "{length} tokens in pieces of {piece}: scores off by {worst}");
        }
        // the scores depend on the picked token, and on the prompt
        let other = Driven::after(&model, &prompt, length, 8).unwrap();
        assert!(common::worst(&whole, &other) > 1e-3);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// The head going on from its own tokens writes its keys and values at positions the sequence
/// has not read, and nothing else: the step that reads those positions gives what it gives
/// without, bit for bit. Prompts within the positions every query reads whole, across their
/// end, across the end of a block of the scorer, and beyond.
#[test]
fn going_on_leaves_the_heads_cache_as_it_was() {
    let dir = common::write_with("mtp-further-cache", Dtype::Float32, Names::Vlm { separate: true }, true);
    let model = common::load_with_head(&dir).unwrap();
    for length in [13usize, 17, 22, 41] {
        let prompt = common::prompt(length, 31);
        // the head's scores after the prompt and the token 7, the head having gone on from the
        // prompt's end over `further` tokens before it read the 7
        let run = |further: usize| {
            let mut driven = Driven::new(&model);
            driven.read(&model, &prompt, None, 7).unwrap();
            let went = driven.go_on(&model, &[11, 12, 13, 14, 15, 16, 17][..further]).unwrap();
            let after = driven.read(&model, &[7, 21], None, 9).unwrap().unwrap();
            (went, after)
        };
        let (_, plain) = run(0);
        let (went, after) = run(7);
        assert_eq!(plain, after, "{length} tokens");
        assert_eq!(went.len(), 7);
        for (depth, scores) in went.iter().enumerate() {
            assert_eq!(scores.len(), common::VOCAB as usize);
            assert!(scores.iter().all(|score| score.is_finite()), "{length} tokens, {depth} beyond");
        }
        // what it gives depends on where it is, and is the same every time
        assert!(common::worst(&went[0], &went[1]) > 1e-3);
        assert_eq!(run(7).0, went, "{length} tokens");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Going on from the model's own hyper state at a position, with the token after it, is the
/// head's step at that position: the same input, and the same positions read.
#[test]
fn going_on_from_the_models_own_state_is_the_heads_step() {
    let dir = common::write_with("mtp-further-step", Dtype::Float32, Names::Vlm { separate: true }, true);
    let model = common::load_with_head(&dir).unwrap();
    // not where the token read completes a block of the scorer: going on reads every block
    // completed since the last a step wrote, a step the best of them all
    for length in [13usize, 21, 41] {
        let prompt = common::prompt(length, 31);
        let mut driven = Driven::new(&model);
        driven.read(&model, &prompt, None, 7).unwrap();
        let step = driven.read(&model, &[7], None, 9).unwrap().unwrap();
        let mut driven = Driven::new(&model);
        driven.read(&model, &prompt, None, 7).unwrap();
        // the model's pass over the 7, then the head from what it leaves there and the 9
        let mut batch = driven.one(7, 0).unwrap();
        batch.set_history(0, &driven.tokens[length.saturating_sub(model.config.context())..]).unwrap();
        let hidden = {
            let mut view = driven.cache.view(&batch).unwrap();
            model.hidden_batch(&batch, &mut view).unwrap()
        };
        let batch = driven.one(9, 0).unwrap();
        let scores = {
            let mut view = driven.cache.view(&batch).unwrap();
            model.propose_further(&batch, &mut view, &hidden, 0).unwrap().unwrap().0
        };
        let went = scores.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
        let worst = common::worst(&step, &went);
        assert!(worst < 2e-3, "{length} tokens: scores off by {worst}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// With the head going on from its own token, for requests that ask for several: every request
/// gets the tokens the model without the head gives it read alone.
#[test]
fn the_tokens_the_head_goes_on_to_change_no_token() {
    let dir = common::write_with("mtp-further-tokens", Dtype::Float32, Names::Vlm { separate: true }, true);
    for step in [512, 16] {
        let (worker, handle) = serve(&dir, ModelProposer::new(), step);
        let requests = requests();
        let expected = expected(&worker, &dir, &requests);
        for (i, ((tokens, count), expected)) in requests.iter().zip(&expected).enumerate() {
            let mut request = Request::new(tokens.clone(), *count as u32);
            request.speculate = 2 + 2 * (i as u32 % 3);
            let got: Vec<u32> = handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
            assert_eq!(&got, expected, "a prompt of {} tokens, steps of {step}", tokens.len());
        }
        let stats = settled(&handle);
        // more than one token proposed a step
        assert!(stats.verified > 20 && stats.proposed > 2 * stats.verified, "{stats:?}");
        // drawn at a temperature, with a seed: the tokens of the same request without proposals
        let sampled = |speculate: u32| {
            let mut request = Request::new(requests[2].0.clone(), 16);
            request.sampling = Sampling::temperature(0.8, 5);
            request.speculate = speculate;
            handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
        };
        assert_eq!(sampled(4), sampled(0));
        // two at once, which ask for different numbers: each gets its own tokens
        let threads: Vec<_> = [(3usize, 3u32), (5, 5)]
            .into_iter()
            .map(|(i, speculate)| {
                let (handle, (tokens, count)) = (handle.clone(), requests[i].clone());
                std::thread::spawn(move || {
                    let mut request = Request::new(tokens, count as u32);
                    request.speculate = speculate;
                    handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
                })
            })
            .collect();
        for (thread, i) in threads.into_iter().zip([3usize, 5]) {
            assert_eq!(thread.join().unwrap(), expected[i], "request {i} beside another, steps of {step}");
        }
        drop(handle);
        drop(worker);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_token_after_each_token_of_a_batch() {
    // a prompt piece with its prompt's next token, one without, one that samples at its end and
    // one that samples at every token
    let mut batch = Batch::new(8);
    let table = [0u32, 1];
    let mut push = |tokens: &[u32], position: i32, slot: u32, sample: bool| {
        batch
            .push(BatchSequence { tokens, position, table: &table, slot, fresh: false, sample, bidirectional: &[] })
            .unwrap();
    };
    push(&[10, 11], 2, 0, true);
    push(&[20, 21, 22], 0, 1, false);
    push(&[30, 31], 4, 2, false);
    push(&[40, 41, 42], 1, 3, true);
    batch.sample_every(0).unwrap();
    batch.set_next(1, 23).unwrap();
    let picked = Array::from_i32(&[100, 101, 102], &[3]).unwrap();
    let following: Vec<i32> = Mtp::following(&batch, &picked).unwrap().to_vec().unwrap();
    // every row of the span that samples at each: the picked tokens; the piece's given next; the
    // token itself where nothing is known to follow; the picked token after the last of a span
    // that samples
    assert_eq!(following, [100, 101, 21, 22, 23, 31, 31, 41, 42, 102]);
}

/// The real checkpoint with every half-precision array cast to float32, with or without its
/// head, served by a batcher in blocks of 32.
fn serve_real(dir: &std::path::Path, head: bool) -> (Worker, BatchHandle) {
    serve_real_hooked(dir, head, None)
}

/// [`serve_real`], with a logits hook.
fn serve_real_hooked(dir: &std::path::Path, head: bool, hook: Option<Box<dyn LogitsHook>>) -> (Worker, BatchHandle) {
    use mlx_rt::{load_safetensors, Params, QuantizationConfig, StoredArrays};
    use mlx_rt_models::qwen4::config::Config;
    let worker = Worker::spawn("mtp-real").unwrap();
    let path = dir.to_path_buf();
    let model = worker
        .own(move || {
            let config = std::fs::read_to_string(path.join("config.json")).unwrap();
            let mut files: Vec<PathBuf> = std::fs::read_dir(&path)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .filter(|file| file.extension().is_some_and(|e| e == "safetensors"))
                .collect();
            files.sort();
            let wide = files
                .iter()
                .flat_map(|file| load_safetensors(file).unwrap().0)
                .map(|(name, array)| match array.dtype() {
                    Some(Dtype::Bfloat16 | Dtype::Float16) => Ok((name, array.astype(Dtype::Float32)?)),
                    _ => Ok((name, array)),
                })
                .collect::<Result<HashMap<_, _>>>()?;
            let params = Params::new(wide).with_quantization(QuantizationConfig::from_config_json(&config)?);
            let model = Model::load_with(&Config::from_json(&config)?, &params, &StoredArrays::from_dir(&path)?, head)?;
            params.finish()?;
            mlx_rt::Parameters::eval(&model)?;
            assert_eq!(model.mtp.is_some(), head);
            Served::new(model, weights_fingerprint(&path)?)
        })
        .unwrap();
    let options = BatcherOptions {
        block_size: 32,
        step: ChunkSize::Fixed(2048),
        speculation: head.then(|| Speculation { adaptive: false, ..Speculation::new(ModelProposer::new()) }),
        hook,
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle)
}

/// What may follow `last` under the rule of [`Ruled`]: after a multiple of 23 one token only,
/// and after any other token those whose number is not, modulo 5, what `last`'s is.
fn may_follow(last: u32, token: u32) -> bool {
    match last % 23 == 0 {
        true => token == only_after(last),
        false => token % 5 != last % 5,
    }
}

/// The one token that may follow `last`, a multiple of 23: a word of the vocabulary's first
/// hundred thousand.
fn only_after(last: u32) -> u32 {
    (last / 23 * 7919 + 1000) % 100_000
}

/// A hook that holds every request to [`may_follow`], by the last of the tokens a row comes
/// after and nothing else: a fifth of the vocabulary may not follow a token, and after one in
/// 23 a single token may. It checks proposed tokens and expects the single tokens, or neither.
struct Ruled {
    checks: bool,
    /// Tokens it expected
    expected: Arc<AtomicUsize>,
}

impl LogitsHook for Ruled {
    fn logits(&mut self, _rows: &[HookRow], _logits: Array) -> Result<Array> {
        panic!("the batcher calls `logits_after`")
    }

    fn logits_after(&mut self, rows: &[HookRow], seen: &[&[u32]], logits: Array) -> Result<Array> {
        let width = logits.shape()[1] as u32;
        let mut allowed = Vec::with_capacity(rows.len() * width as usize);
        for seen in seen {
            let last = *seen.last().unwrap();
            allowed.extend((0..width).map(|token| may_follow(last, token)));
        }
        let allowed = Array::from_slice(&allowed, &[rows.len() as i32, width as i32])?;
        let never = Array::from_f32(&[f32::NEG_INFINITY], &[1])?.astype(logits.dtype().unwrap())?;
        mlx_rt::where_(&allowed, &logits, &never)
    }

    fn checks_proposed(&self, _request: u64) -> bool {
        self.checks
    }

    fn admits(&mut self, _request: u64, seen: &[u32], proposed: &[u32]) -> usize {
        let mut last = *seen.last().unwrap();
        let mut admitted = 0;
        for &token in proposed {
            if !may_follow(last, token) {
                break;
            }
            admitted += 1;
            last = token;
        }
        admitted
    }

    fn expects(&mut self, _request: u64, seen: &[u32], most: usize) -> Vec<u32> {
        let mut last = *seen.last().unwrap();
        let mut expected = Vec::new();
        while last % 23 == 0 && expected.len() < most {
            last = only_after(last);
            expected.push(last);
        }
        self.expected.fetch_add(expected.len(), Ordering::SeqCst);
        expected
    }
}

/// In float32, on the real checkpoint, under a logits hook that leaves a row only some of the
/// vocabulary by the tokens before it: the greedy tokens with the head proposing, its proposals
/// picked under the hook and checked under it, and with the tokens the hook expects read in the
/// same step, are those of the model without its head with nothing proposed, token for token.
/// Prompts: the token lists of `MLX_RT_QWEN4_REFERENCE`'s `meta.json`.
#[test]
#[ignore = "needs a real checkpoint with a head and prompts: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE"]
fn float32_tokens_under_a_hook_are_those_with_nothing_proposed() {
    let dir = PathBuf::from(std::env::var("MLX_RT_QWEN4_MODEL").expect("set MLX_RT_QWEN4_MODEL"));
    let reference = PathBuf::from(std::env::var("MLX_RT_QWEN4_REFERENCE").expect("set MLX_RT_QWEN4_REFERENCE"));
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference.join("meta.json")).unwrap()).unwrap();
    let prompts: Vec<Vec<u32>> = meta["prompts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect())
        .collect();
    let count = 96u32;
    let run = |head: bool, checks: bool| -> (Vec<Vec<u32>>, BatchStats, usize) {
        let expected = Arc::new(AtomicUsize::new(0));
        let hook = Ruled { checks, expected: expected.clone() };
        let (worker, handle) = serve_real_hooked(&dir, head, Some(Box::new(hook)));
        let out = prompts
            .iter()
            .map(|tokens| {
                let mut request = Request::new(tokens.clone(), count);
                request.speculate = head as u32;
                handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
            })
            .collect();
        let stats = settled(&handle);
        drop(handle);
        drop(worker);
        (out, stats, expected.load(Ordering::SeqCst))
    };
    let (plain, none, ..) = run(false, false);
    assert_eq!((none.proposed, none.verified), (0, 0), "{none:?}");
    for (tokens, answer) in prompts.iter().zip(&plain) {
        let all = [&tokens[..], &answer[..]].concat();
        assert!(all.windows(2).skip(tokens.len() - 1).all(|pair| may_follow(pair[0], pair[1])));
    }
    // the hook's own tokens without a proposer, and with the head
    for head in [false, true] {
        let (held, stats, expected) = run(head, true);
        println!(
            "head {head}: {} steps for {} tokens; proposed {}, accepted {} ({:.1} %), over {} checked steps; \
             {expected} tokens the hook expected",
            stats.steps,
            held.iter().map(Vec::len).sum::<usize>(),
            stats.proposed,
            stats.accepted,
            100.0 * stats.accepted as f64 / stats.proposed.max(1) as f64,
            stats.verified
        );
        for (i, (a, b)) in plain.iter().zip(&held).enumerate() {
            let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
            println!("prompt {i} ({} tokens): {same} of {} tokens the same", prompts[i].len(), a.len());
        }
        assert_eq!(plain, held, "head {head}");
        if head {
            assert!(stats.accepted * 2 > stats.proposed && stats.verified > 0, "{stats:?}");
        }
    }
}

/// In float32, on the real checkpoint, under each penalty: the greedy tokens with the head
/// proposing are those without it, token for token. The frequency penalty (2.0 over the last
/// 20 tokens) is the logits hook that checks proposed tokens, under which the head's proposals
/// are picked too; the repetition (1.3) and presence (1.0) penalties are the request's sampling.
/// Each penalty changes the answers. Prompts: the token lists of `MLX_RT_QWEN4_REFERENCE`'s
/// `meta.json`.
#[test]
#[ignore = "needs a real checkpoint with a head and prompts: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE"]
fn float32_tokens_under_penalties_with_the_real_head_are_those_without() {
    let dir = PathBuf::from(std::env::var("MLX_RT_QWEN4_MODEL").expect("set MLX_RT_QWEN4_MODEL"));
    let reference = PathBuf::from(std::env::var("MLX_RT_QWEN4_REFERENCE").expect("set MLX_RT_QWEN4_REFERENCE"));
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference.join("meta.json")).unwrap()).unwrap();
    let prompts: Vec<Vec<u32>> = meta["prompts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect())
        .collect();
    let count = 64u32;
    let run = |head: bool, penalty: &str| -> (Vec<Vec<u32>>, BatchStats) {
        let frequency = FrequencyPenalty::new(20);
        let (worker, handle) = serve_real_hooked(&dir, head, Some(Box::new(frequency.clone())));
        let out = prompts
            .iter()
            .map(|tokens| {
                let mut request = Request::new(tokens.clone(), count);
                request.speculate = head as u32;
                request.sampling = match penalty {
                    "repetition" => Sampling { repetition_penalty: Some(1.3), ..Sampling::greedy() },
                    "presence" => Sampling { presence_penalty: Some(1.0), ..Sampling::greedy() },
                    _ => Sampling::greedy(),
                };
                let penalty = (penalty == "frequency").then_some(2.0);
                let (generation, ()) = frequency.submit(penalty, || Ok((handle.submit(request)?, ()))).unwrap();
                generation.map(|t| t.unwrap()).collect::<Vec<u32>>()
            })
            .collect();
        let stats = settled(&handle);
        drop(handle);
        drop(worker);
        (out, stats)
    };
    let (free, _) = run(false, "none");
    for penalty in ["frequency", "repetition", "presence"] {
        let (plain, _) = run(false, penalty);
        let (with_head, stats) = run(true, penalty);
        println!(
            "{penalty}: proposed {}, accepted {} ({:.1} %), over {} checked steps",
            stats.proposed,
            stats.accepted,
            100.0 * stats.accepted as f64 / stats.proposed.max(1) as f64,
            stats.verified
        );
        for (i, (a, b)) in plain.iter().zip(&with_head).enumerate() {
            let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
            println!("prompt {i} ({} tokens): {same} of {} tokens the same", prompts[i].len(), a.len());
        }
        assert_ne!(plain, free, "{penalty} changes no answer");
        assert!(
            stats.accepted * 2 > stats.proposed,
            "{penalty}: the head's guesses hold less than half the time: {stats:?}"
        );
        assert_eq!(plain, with_head, "{penalty}");
    }
}

/// In float32, on the real checkpoint: greedy tokens with the head proposing are those without
/// it, token for token, and the head's guesses hold often. Prompts: the token lists of
/// `MLX_RT_QWEN4_REFERENCE`'s `meta.json`.
#[test]
#[ignore = "needs a real checkpoint with a head and prompts: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE"]
fn float32_tokens_with_the_real_head_are_those_without() {
    let dir = PathBuf::from(std::env::var("MLX_RT_QWEN4_MODEL").expect("set MLX_RT_QWEN4_MODEL"));
    let reference = PathBuf::from(std::env::var("MLX_RT_QWEN4_REFERENCE").expect("set MLX_RT_QWEN4_REFERENCE"));
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference.join("meta.json")).unwrap()).unwrap();
    let prompts: Vec<Vec<u32>> = meta["prompts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect())
        .collect();
    let count = 96u32;
    let run = |head: bool| -> (Vec<Vec<u32>>, BatchStats) {
        let (worker, handle) = serve_real(&dir, head);
        let out = prompts
            .iter()
            .map(|tokens| {
                let mut request = Request::new(tokens.clone(), count);
                request.speculate = head as u32;
                handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
            })
            .collect();
        let stats = settled(&handle);
        drop(handle);
        drop(worker);
        (out, stats)
    };
    let (plain, _) = run(false);
    let (with_head, stats) = run(true);
    println!(
        "proposed {}, accepted {} ({:.1} %), over {} checked steps",
        stats.proposed,
        stats.accepted,
        100.0 * stats.accepted as f64 / stats.proposed.max(1) as f64,
        stats.verified
    );
    for (i, (a, b)) in plain.iter().zip(&with_head).enumerate() {
        let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
        println!("prompt {i} ({} tokens): {same} of {} tokens the same", prompts[i].len(), a.len());
    }
    assert!(stats.accepted * 2 > stats.proposed, "the head's guesses hold less than half the time: {stats:?}");
    assert_eq!(plain, with_head);
}

/// In float32, on the real checkpoint: greedy tokens with the head going on from its own token,
/// to three proposed tokens a step, are those without the head, token for token. Prints how
/// many checked steps took none, one, two and all three. Prompts: the token lists of
/// `MLX_RT_QWEN4_REFERENCE`'s `meta.json`.
#[test]
#[ignore = "needs a real checkpoint with a head and prompts: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE"]
fn float32_tokens_with_the_real_head_going_on_are_those_without() {
    let dir = PathBuf::from(std::env::var("MLX_RT_QWEN4_MODEL").expect("set MLX_RT_QWEN4_MODEL"));
    let reference = PathBuf::from(std::env::var("MLX_RT_QWEN4_REFERENCE").expect("set MLX_RT_QWEN4_REFERENCE"));
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference.join("meta.json")).unwrap()).unwrap();
    let prompts: Vec<Vec<u32>> = meta["prompts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect())
        .collect();
    let count = 96u32;
    let run = |speculate: u32| {
        let (worker, handle) = serve_real(&dir, speculate > 0);
        let out: Vec<Vec<u32>> = prompts
            .iter()
            .map(|tokens| {
                let mut request = Request::new(tokens.clone(), count);
                request.speculate = speculate;
                handle.submit(request).unwrap().map(|t| t.unwrap()).collect()
            })
            .collect();
        let stats = settled(&handle);
        let taken = handle.proposal_stats().accepted_by;
        drop(handle);
        drop(worker);
        (out, stats, taken)
    };
    let (plain, _, _) = run(0);
    let (further, stats, taken) = run(3);
    println!(
        "proposed {}, accepted {} ({:.1} %), over {} checked steps; steps that took 0, 1, 2 and 3: {:?}",
        stats.proposed,
        stats.accepted,
        100.0 * stats.accepted as f64 / stats.proposed.max(1) as f64,
        stats.verified,
        &taken[..4]
    );
    for (i, (a, b)) in plain.iter().zip(&further).enumerate() {
        let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
        println!("prompt {i} ({} tokens): {same} of {} tokens the same", prompts[i].len(), a.len());
    }
    assert!(stats.proposed > 2 * stats.verified, "fewer than three tokens proposed a step: {stats:?}");
    assert!(taken[2] + taken[3] > 0, "no step took a token the head went on to: {taken:?}");
    assert_eq!(plain, further);
}

/// The checkpoint as shipped, served by a batcher in blocks of 32, with its head proposing at
/// every step or without the head.
fn serve_shipped(dir: &std::path::Path, head: bool) -> (Worker, BatchHandle) {
    let worker = Worker::spawn("mtp-shipped").unwrap();
    let path = dir.to_path_buf();
    let model = worker
        .own(move || {
            let model = match head {
                true => common::load_with_head(&path)?,
                false => common::load(&path)?,
            };
            assert_eq!(model.mtp.is_some(), head);
            Served::new(model, weights_fingerprint(&path)?)
        })
        .unwrap();
    let options = BatcherOptions {
        block_size: 32,
        step: ChunkSize::Fixed(2048),
        speculation: head.then(|| Speculation { adaptive: false, ..Speculation::new(ModelProposer::new()) }),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle)
}

/// As shipped (bfloat16), on the real checkpoint: the greedy tokens with the head proposing at
/// every step, and without the head, against those of the reference in float32
/// (`MLX_RT_QWEN4_REFERENCE`), beside the reference's own run as shipped
/// (`MLX_RT_QWEN4_REFERENCE_SHIPPED`). In bfloat16 a step of two rows does not round as a step of
/// one does, so the tokens with the head may part from those without it where two tokens are
/// close; what is asked is that they stay with the float32 reference as long as the tokens
/// without the head do, within half a prompt over the prompts. The reference's own shipped run
/// is printed beside them.
#[test]
#[ignore = "needs a real checkpoint with a head and the reference's exports: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE, MLX_RT_QWEN4_REFERENCE_SHIPPED"]
fn as_shipped_tokens_with_the_real_head_against_the_reference() {
    let directory =
        |variable: &str| PathBuf::from(std::env::var(variable).unwrap_or_else(|_| panic!("set {variable}")));
    let dir = directory("MLX_RT_QWEN4_MODEL");
    let read = |dir: &std::path::Path| -> Vec<(String, Vec<u32>, Vec<u32>)> {
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
        let ids = |value: &serde_json::Value| -> Vec<u32> {
            value.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
        };
        meta["prompts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p["name"].as_str().unwrap().to_string(), ids(&p["tokens"]), ids(&p["greedy"])))
            .collect()
    };
    let exact = read(&directory("MLX_RT_QWEN4_REFERENCE"));
    let shipped = read(&directory("MLX_RT_QWEN4_REFERENCE_SHIPPED"));
    let run = |head: bool| -> (Vec<Vec<u32>>, BatchStats) {
        let (worker, handle) = serve_shipped(&dir, head);
        let out = exact
            .iter()
            .map(|(_, tokens, greedy)| {
                let mut request = Request::new(tokens.clone(), greedy.len() as u32);
                request.speculate = head as u32;
                handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
            })
            .collect();
        let stats = settled(&handle);
        drop(handle);
        drop(worker);
        (out, stats)
    };
    let (plain, _) = run(false);
    let (with_head, stats) = run(true);
    println!(
        "proposed {}, accepted {} ({:.1} %), over {} checked steps",
        stats.proposed,
        stats.accepted,
        100.0 * stats.accepted as f64 / stats.proposed.max(1) as f64,
        stats.verified
    );
    let kept = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let (mut ours, mut ours_plain, mut theirs) = (0.0, 0.0, 0.0);
    for (i, (name, tokens, greedy)) in exact.iter().enumerate() {
        let other = shipped.iter().find(|(other, _, _)| other == name).expect("the same prompts in both exports");
        assert_eq!(&other.1, tokens);
        let share = |same: usize| same as f64 / greedy.len().max(1) as f64;
        let (with, without, their) = (kept(&with_head[i], greedy), kept(&plain[i], greedy), kept(&other.2, greedy));
        println!(
            "{name} ({} tokens): greedy tokens equal to the float32 reference's before the first other one, of {}: \
             with the head {with}, without {without}, the reference as shipped {their}; with the head against without: {}",
            tokens.len(),
            greedy.len(),
            kept(&with_head[i], &plain[i]),
        );
        ours += share(with);
        ours_plain += share(without);
        theirs += share(their);
    }
    let count = exact.len() as f64;
    println!(
        "over {} prompts, greedy tokens kept before the first other one: with the head {:.0} %, without {:.0} %, the \
         reference as shipped {:.0} %",
        exact.len(),
        100.0 * ours / count,
        100.0 * ours_plain / count,
        100.0 * theirs / count
    );
    assert!(stats.accepted * 2 > stats.proposed, "the head's guesses hold less than half the time: {stats:?}");
    assert!(ours + 0.5 >= ours_plain, "with the head the tokens leave the float32 reference's sooner than without it");
}
