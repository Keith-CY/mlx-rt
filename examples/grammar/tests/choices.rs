//! [`Choices`] on a batcher: whatever the model would write, the answer is one of the texts
//! given and ends there; the tokens the hook expects and those proposed to its requests change
//! no answer; requests that are not held are served as without it.
use std::path::Path;

use grammar::Choices;
use mlx_rt::serve::{
    Attend, Batch, BatchHandle, BatchModel, Batcher, BatcherOptions, CacheView, Finish, LayerCache, PromptLookup,
    Request, Sampling, Speculation,
};
use mlx_rt::{Array, ChunkSize, Cx, Dtype, Result, Worker};
use mlx_rt_chat::Text;

const DIM: i32 = 32;

/// A model whose next token is the sum of the sequence's tokens modulo its vocabulary: it
/// knows nothing of the choices.
struct Summing {
    vocabulary: i32,
}

impl BatchModel for Summing {
    fn layers(&self) -> Vec<LayerCache> {
        vec![LayerCache::Attention { kv_heads: 1, head_dim: DIM, dtype: Dtype::Float32, window: None }]
    }

    fn fingerprint(&self) -> [u8; 16] {
        [41; 16]
    }

    fn forward(&self, _cx: &mut Cx<'_>, batch: &Batch, cache: &mut CacheView<'_>) -> Result<Array> {
        let count = batch.len() as i32;
        let tokens = batch.tokens()?.astype(Dtype::Float32)?.reshape(&[count, 1, 1])?;
        let first: Vec<f32> = (0..DIM).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let values = tokens.mul(&Array::from_f32(&first, &[1, 1, DIM])?)?;
        let queries = Array::zeros(&[count, 1, DIM], Dtype::Float32)?;
        let mean = cache.attend(0, &queries, &values, &values, &Attend::new(1.0))?;
        let positions = batch.positions()?.astype(Dtype::Float32)?.add_scalar(1.0)?;
        let sum = mean.reshape(&[count, DIM])?.range(1, 0..1)?.reshape(&[count])?.mul(&positions)?.round(0)?;
        let next = sum.take(batch.sample_rows()?, 0)?;
        let width = self.vocabulary as f32;
        let next = next.sub(&next.div(&Array::scalar(width)?)?.floor()?.mul_scalar(width)?)?;
        let ids = Array::arange(0.0, self.vocabulary as f64, 1.0, Dtype::Float32)?.reshape(&[1, self.vocabulary])?;
        ids.eq(&next.reshape(&[-1, 1])?)?.astype(Dtype::Float32)?.mul_scalar(3.0)
    }
}

/// A batcher of a [`Summing`] with the hook, proposing tokens from the prompt or not.
fn batcher(choices: &Choices, vocabulary: usize, proposes: bool) -> (Worker, BatchHandle) {
    let worker = Worker::spawn("choices").unwrap();
    let model = worker.own(move || Ok(Summing { vocabulary: vocabulary as i32 })).unwrap();
    let speculation = proposes
        .then(|| Speculation { adaptive: false, ..Speculation::new(PromptLookup { max_ngram: 3, min_ngram: 1 }) });
    let options = BatcherOptions {
        block_size: 8,
        step: ChunkSize::Fixed(24),
        blocks: 32,
        hook: Some(Box::new(choices.clone())),
        speculation,
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle)
}

/// A vocabulary written for the test: tokens of one byte and of several, some of them a choice
/// whole, one that writes nothing, and the token that ends an answer.
fn vocabulary() -> (Vec<Option<Vec<u8>>>, u32) {
    let mut tokens: Vec<Option<Vec<u8>>> = vec![None, None];
    tokens.extend((b'a'..=b'z').map(|byte| Some(vec![byte])));
    for text in ["re", "ply", "reply", "rep", "arch", "ive", "archive", "ig", "nore", "ignore", "no", "ne", " ", "x!"] {
        tokens.push(Some(text.as_bytes().to_vec()));
    }
    (tokens, 1)
}

fn text(tokens: &[Option<Vec<u8>>], answer: &[u32]) -> String {
    let bytes: Vec<u8> = answer.iter().flat_map(|token| tokens[*token as usize].clone().unwrap()).collect();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn an_answer_is_one_of_the_choices() {
    let (tokens, end) = vocabulary();
    let labels = ["reply", "archive", "ignore", "no", "none"];
    let mut answers: Vec<Vec<Vec<u32>>> = Vec::new();
    let mut accepted = Vec::new();
    for proposes in [false, true] {
        let choices = Choices::new(tokens.clone(), end);
        let (_worker, handle) = batcher(&choices, tokens.len(), proposes);
        let mut got = Vec::new();
        let mut chosen = std::collections::HashSet::new();
        for round in 0..40u32 {
            // prompts that have the tokens of the choices, for the proposer to find
            let prompt: Vec<u32> = (0..6 + round % 5).map(|i| 2 + (i * 7 + round * 3) % 40).collect();
            let mut request = Request::new(prompt.clone(), 64);
            if round % 2 == 1 {
                request.sampling = Sampling::temperature(1.0 + round as f32 / 10.0, round as u64);
            }
            request.speculate = 8;
            let mut generation = choices.submit(&handle, request, &labels).unwrap();
            let answer: Vec<u32> = generation.by_ref().map(|token| token.unwrap()).collect();
            // the batcher told the hook that the request is gone before the answer's end came
            assert_eq!(choices.held(), 0);
            assert_eq!(generation.finish(), Some(&Finish::Stop), "{answer:?}");
            let (last, written) = answer.split_last().unwrap();
            assert_eq!(*last, end, "{answer:?}");
            let written = text(&tokens, written);
            assert!(labels.contains(&written.as_str()), "{written:?} after {prompt:?}");
            chosen.insert(written);
            got.push(answer);
        }
        // not one way through: the model's scores and the draws choose among what is left
        assert!(chosen.len() >= 3, "{chosen:?}");
        // a request that is not held gets what the model writes, the hook beside it
        let free: Vec<u32> = handle.submit(Request::new(vec![5, 9, 30], 12)).unwrap().map(|t| t.unwrap()).collect();
        let mut sum: u32 = 5 + 9 + 30;
        let expected: Vec<u32> = (0..12)
            .map(|_| {
                let next = sum % tokens.len() as u32;
                sum += next;
                next
            })
            .collect();
        assert_eq!(free, expected);
        accepted.push(handle.stats().accepted);
        answers.push(got);
    }
    // the tokens proposed change no answer, and the tokens the hook expected were read with
    // the one before them, with a proposer and without
    assert_eq!(answers[0], answers[1]);
    assert!(accepted[0] > 0 && accepted[1] >= accepted[0], "{accepted:?}");
}

#[test]
fn choices_are_refused_or_held_as_given() {
    let (tokens, end) = vocabulary();
    let choices = Choices::new(tokens.clone(), end);
    let (_worker, handle) = batcher(&choices, tokens.len(), false);
    assert!(choices.submit(&handle, Request::new(vec![3], 8), &[]).is_err());
    assert!(choices.submit(&handle, Request::new(vec![3], 8), &["a", ""]).is_err());
    // one choice: every token is the only one left or one of few, and the answer is the choice
    for prompt in [vec![2u32], vec![7, 8, 9], vec![40, 3]] {
        let generation = choices.submit(&handle, Request::new(prompt, 32), &["archive"]).unwrap();
        let answer: Vec<u32> = generation.map(|token| token.unwrap()).collect();
        assert_eq!(text(&tokens, &answer[..answer.len() - 1]), "archive");
    }
    // a choice no tokens write is never begun: the answer is another
    let generation = choices.submit(&handle, Request::new(vec![4], 32), &["Ünwritten", "no"]).unwrap();
    let answer: Vec<u32> = generation.map(|token| token.unwrap()).collect();
    assert_eq!(text(&tokens, &answer[..answer.len() - 1]), "no");
}

/// A request whose answer is not read to its end is let go of too: the batcher tells the hook
/// of a request cancelled as of one that ended.
#[test]
fn a_request_given_up_is_not_held() {
    let (tokens, end) = vocabulary();
    let choices = Choices::new(tokens.clone(), end);
    let (_worker, handle) = batcher(&choices, tokens.len(), false);
    for round in 0..8u32 {
        let mut given_up =
            choices.submit(&handle, Request::new(vec![2 + round, 9], 32), &["archive", "ignore"]).unwrap();
        if round % 2 == 1 {
            given_up.next().unwrap().unwrap();
        }
        drop(given_up);
        // the batcher sees a cancelled request at the step after: before this one's end
        let read = choices.submit(&handle, Request::new(vec![7, 8, 9], 32), &["archive"]).unwrap();
        for token in read {
            token.unwrap();
        }
        assert_eq!(choices.held(), 0);
    }
}

/// With the tokens of a tokenizer.json, as `mlx-rt-chat` reads them.
#[test]
fn the_tokens_of_a_tokenizer() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../serve/tests/tiny");
    let tokenizer = Text::from_dir(&dir).unwrap();
    let tokens = tokenizer.token_bytes();
    // this tokenizer has no token that ends an answer: a line feed does here
    let end = tokenizer.encode_plain("\n").unwrap()[0];
    let choices = Choices::new(tokens.clone(), end);
    let (_worker, handle) = batcher(&choices, tokens.len(), true);
    let labels = ["urgent", "later", "spam", "été"];
    let mut chosen = std::collections::HashSet::new();
    for round in 0..24u64 {
        let prompt = tokenizer.encode_plain(&format!("Sort mail {round}: urgent, later or spam?")).unwrap();
        let mut request = Request::new(prompt, 64);
        request.sampling = Sampling::temperature(1.5, round);
        request.speculate = 8;
        let generation = choices.submit(&handle, request, &labels).unwrap();
        let answer: Vec<u32> = generation.map(|token| token.unwrap()).collect();
        let (last, written) = answer.split_last().unwrap();
        assert_eq!(*last, end);
        let written = tokenizer.decode(written).unwrap();
        assert!(labels.contains(&written.as_str()), "{written:?}");
        chosen.insert(written);
    }
    assert!(chosen.len() >= 2, "{chosen:?}");
}
