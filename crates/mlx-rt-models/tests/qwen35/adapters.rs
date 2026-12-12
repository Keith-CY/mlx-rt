//! Adapters on the small model of the repository, against mlx-lm: requests with a LoRA adapter,
//! with a DoRA adapter and with none, decoded together by the batcher, get the tokens and scores
//! mlx-lm's model gets with each adapter loaded alone (`tools/qwen35/adapter_reference.py`), and the
//! requests without an adapter get exactly the scores of a model that has no adapters loaded.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use mlx_rt::lora::{Adapter, AdapterRef, AdapterSet};
use mlx_rt::serve::{
    Ask, BatchHandle, BatchStats, Batcher, BatcherOptions, HookRow, LogitsHook, Proposer, Request, Speculation,
};
use mlx_rt::{
    load_safetensors, weights_fingerprint, Array, Cx, Dtype, Error, Parameters, Params, QuantizationConfig, Result,
    Worker,
};
use mlx_rt_models::qwen35::model::{Config, Model};
use mlx_rt_models::qwen35::served::Served;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/qwen35/reference");

fn load(file: &str, adapters: AdapterSet) -> Result<Model> {
    let (mut arrays, mut metadata) = load_safetensors(format!("{DIR}/{file}"))?;
    arrays.retain(|name, _| !name.starts_with("ref."));
    let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
    let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config)?);
    let model = Model::with_adapters(&Config::from_json(&config)?, &params, adapters)?;
    params.finish()?;
    model.eval()?;
    Ok(model)
}

/// The scores of every row, by request and index.
type Scores = Arc<Mutex<HashMap<(u64, usize), Vec<f32>>>>;

struct Record(Scores);

impl LogitsHook for Record {
    fn logits(&mut self, rows: &[HookRow], logits: Array) -> Result<Array> {
        let all = logits.astype(Dtype::Float32)?.to_vec_f32()?;
        let width = all.len() / rows.len();
        let mut seen = self.0.lock().unwrap();
        for (i, row) in rows.iter().enumerate() {
            seen.insert((row.request, row.generated), all[i * width..(i + 1) * width].to_vec());
        }
        Ok(logits)
    }
}

/// The model behind a batcher, with the adapters `names` of tests/qwen35/reference/adapters loaded.
fn serve(file: &str, names: &[&str]) -> (Worker, BatchHandle, Scores, Vec<AdapterRef>) {
    let scores = Arc::new(Mutex::new(HashMap::new()));
    let options = BatcherOptions { hook: Some(Box::new(Record(scores.clone()))), ..Default::default() };
    let (worker, handle, refs) = serve_with(file, names, options);
    (worker, handle, scores, refs)
}

/// [`serve`] with the batcher's options `options`.
fn serve_with(file: &str, names: &[&str], options: BatcherOptions) -> (Worker, BatchHandle, Vec<AdapterRef>) {
    let worker = Worker::spawn("adapters").unwrap();
    let (path, names) = (file.to_string(), names.iter().map(|n| n.to_string()).collect::<Vec<_>>());
    let (sender, receiver) = std::sync::mpsc::channel();
    let model = worker
        .own(move || {
            let set = AdapterSet::new();
            let model = load(&path, set.clone())?;
            let refs = names
                .iter()
                .map(|name| set.insert(Adapter::from_dir(format!("{DIR}/adapters/{name}"))?))
                .collect::<Result<Vec<_>>>()?;
            sender.send(refs).unwrap();
            Served::new(model, weights_fingerprint(format!("{DIR}/{path}"))?)
        })
        .unwrap();
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle, receiver.recv().unwrap())
}

/// What mlx-lm got: the prompt, the tokens and the scores of each.
fn reference(file: &str, adapter: &str, prompt: &str) -> (Vec<u32>, Vec<u32>, Vec<Vec<f32>>) {
    let (arrays, _) = load_safetensors(format!("{DIR}/{file}")).unwrap();
    let ids = |key: &str| -> Vec<u32> {
        arrays[&format!("{adapter}.{prompt}.{key}")].to_vec_i32().unwrap().iter().map(|&t| t as u32).collect()
    };
    let scores = &arrays[&format!("{adapter}.{prompt}.scores")];
    let width = scores.shape()[1] as usize;
    let flat = scores.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    (ids("prompt"), ids("tokens"), flat.chunks(width).map(<[f32]>::to_vec).collect())
}

/// The requests of all the adapters and of none, twice over and together: every one's tokens are
/// mlx-lm's, and its scores within `tolerance` of the largest of mlx-lm's.
fn check(label: &str, tolerance: f32) {
    let (_worker, handle, scores, refs) = serve(&format!("tiny_{label}.safetensors"), &["lora", "dora"]);
    let adapters = [("none", None), ("lora", Some(refs[0].clone())), ("dora", Some(refs[1].clone()))];
    let mut cases = Vec::new();
    for round in 0..2 {
        for prompt in ["short", "long"] {
            for (name, adapter) in &adapters {
                cases.push((round, prompt, *name, adapter.clone()));
            }
        }
    }
    let file = format!("adapters_{label}.safetensors");
    let threads: Vec<_> = cases
        .into_iter()
        .map(|(round, prompt, name, adapter)| {
            let (handle, file) = (handle.clone(), file.clone());
            std::thread::spawn(move || {
                let (ids, tokens, rows) = reference(&file, name, prompt);
                let mut request = Request::new(ids, tokens.len() as u32);
                request.adapter = adapter;
                let generation = handle.submit(request).unwrap();
                let id = generation.id();
                let got: Vec<u32> = generation.map(|t| t.unwrap()).collect();
                (round, prompt, name, id, got, tokens, rows)
            })
        })
        .collect();
    let mut worst: HashMap<&str, f32> = HashMap::new();
    for thread in threads {
        let (round, prompt, name, id, got, tokens, rows) = thread.join().unwrap();
        assert_eq!(got, tokens, "{label}: adapter {name}, prompt {prompt}, round {round}");
        let seen = scores.lock().unwrap();
        for (n, row) in rows.iter().enumerate() {
            let largest = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let off = row.iter().zip(&seen[&(id, n)]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / largest;
            let entry = worst.entry(name).or_default();
            *entry = entry.max(off);
        }
    }
    for (name, off) in &worst {
        println!("adapters | {label} | {name} | {off:e}");
        assert!(*off <= tolerance, "{label}: the scores with adapter {name} are off by {off}");
    }
    // the three adapters' answers differ: the reference is not one answer three times
    let (_, plain, _) = reference(&file, "none", "long");
    assert!(["lora", "dora"].iter().all(|name| reference(&file, name, "long").1 != plain));
}

#[test]
fn requests_with_adapters_get_mlx_lms_tokens_and_scores() {
    check("f32", 1e-4);
    check("bf16", 5e-2);
}

/// Scores of one request alone on a model: with `adapters` loaded, and unused.
fn alone(label: &str, adapters: &[&str]) -> Vec<Vec<f32>> {
    let (_worker, handle, scores, _refs) = serve(&format!("tiny_{label}.safetensors"), adapters);
    let (ids, tokens, _) = reference(&format!("adapters_{label}.safetensors"), "none", "long");
    let generation = handle.submit(Request::new(ids, tokens.len() as u32)).unwrap();
    let id = generation.id();
    let count = generation.map(|t| t.unwrap()).collect::<Vec<u32>>().len();
    let seen = scores.lock().unwrap();
    (0..count).map(|n| seen[&(id, n)].clone()).collect()
}

#[test]
fn a_model_with_unused_adapters_gives_the_bits_of_one_without() {
    for label in ["f32", "bf16"] {
        let without = alone(label, &[]);
        let with = alone(label, &["lora", "dora"]);
        assert_eq!(without.len(), 6);
        for (a, b) in without.iter().zip(&with) {
            assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()), "{label}");
        }
    }
}

/// What a proposer that knows a request's answer does with it.
#[derive(Clone, Copy, Debug)]
enum Pattern {
    /// Gives it: every proposed token is accepted
    All,
    /// Gives it with the first token wrong: none is accepted
    Wrong,
    /// Gives it with one token wrong at a place that moves from call to call: every number of
    /// accepted tokens comes up, all of them included
    Mixed,
}

/// The answers a proposer knows, by request: requests with one prompt and different adapters
/// get different answers.
type Answers = Arc<Mutex<HashMap<u64, Vec<u32>>>>;

/// Proposes the answers it was told.
struct Known {
    answers: Answers,
    pattern: Pattern,
    calls: usize,
}

impl Proposer for Known {
    fn propose(&mut self, _cx: &mut Cx<'_>, asks: &[Ask<'_>]) -> Result<Vec<Vec<u32>>> {
        let answers = self.answers.lock().unwrap();
        let mut proposals = Vec::new();
        for ask in asks {
            self.calls += 1;
            // nothing until the request's answer is told, just after it is submitted
            let Some(answer) = answers.get(&ask.request) else {
                proposals.push(Vec::new());
                continue;
            };
            let done = ask.tokens.len() - ask.prompt;
            let mut next: Vec<u32> = answer.iter().skip(done).take(ask.most).copied().collect();
            let wrong = match self.pattern {
                Pattern::All => None,
                Pattern::Wrong => Some(0),
                Pattern::Mixed => Some(self.calls % (ask.most + 2)),
            };
            if let Some(token) = wrong.and_then(|at| next.get_mut(at)) {
                *token = (*token + 1) % 256;
            }
            proposals.push(next);
        }
        Ok(proposals)
    }
}

/// The batcher's counters once nothing runs.
fn settled(handle: &BatchHandle) -> BatchStats {
    let start = std::time::Instant::now();
    loop {
        let stats = handle.stats();
        if (stats.running == 0 && stats.steps > 0) || start.elapsed().as_secs() > 10 {
            return stats;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Speculative decoding with adapters: the gated delta layers' projections, attention and the
/// MLP read a span of proposed tokens with the request's adapter at every token. Requests with
/// the LoRA adapter, the DoRA adapter and none, on the same prompts and decoded together, with
/// proposals always right, always wrong and mixed, get the tokens they get without proposals.
#[test]
fn proposed_tokens_are_read_with_the_requests_adapter() {
    let (file, count) = ("tiny_f32.safetensors", 24);
    let mut cases = Vec::new();
    for prompt in ["short", "long"] {
        for name in ["none", "lora", "dora"] {
            cases.push((name, reference("adapters_f32.safetensors", name, prompt).0));
        }
    }
    // the tokens of every case, and the batcher's counters
    let run = |options: BatcherOptions, known: Option<(&Answers, &[Vec<u32>])>| -> (Vec<Vec<u32>>, BatchStats) {
        let (_worker, handle, refs) = serve_with(file, &["lora", "dora"], options);
        let threads: Vec<_> = cases
            .iter()
            .enumerate()
            .map(|(i, (name, ids))| {
                let mut request = Request::new(ids.clone(), count);
                request.adapter = match *name {
                    "lora" => Some(refs[0].clone()),
                    "dora" => Some(refs[1].clone()),
                    _ => None,
                };
                let told = known.map(|(answers, without)| (answers.clone(), without[i].clone()));
                request.speculate = if told.is_some() { 4 } else { 0 };
                let handle = handle.clone();
                std::thread::spawn(move || {
                    let generation = handle.submit(request).unwrap();
                    if let Some((answers, answer)) = told {
                        answers.lock().unwrap().insert(generation.id(), answer);
                    }
                    generation.map(|t| t.unwrap()).collect::<Vec<u32>>()
                })
            })
            .collect();
        let got = threads.into_iter().map(|thread| thread.join().unwrap()).collect();
        (got, settled(&handle))
    };
    let (without, _) = run(BatcherOptions::default(), None);
    // the adapters change the answers to the long prompt
    assert_ne!(without[4], without[3]);
    assert_ne!(without[5], without[3]);
    for pattern in [Pattern::All, Pattern::Wrong, Pattern::Mixed] {
        let answers: Answers = Arc::new(Mutex::new(HashMap::new()));
        let proposer = Box::new(Known { answers: answers.clone(), pattern, calls: 0 });
        let speculation = Speculation { proposer, max_tokens: 4, step_tokens: 64, adaptive: false };
        let options = BatcherOptions { speculation: Some(speculation), ..Default::default() };
        let (got, stats) = run(options, Some((&answers, &without[..])));
        for (i, (name, _)) in cases.iter().enumerate() {
            assert_eq!(got[i], without[i], "{pattern:?}: request {i}, adapter {name}");
        }
        assert!(stats.proposed > 0, "{pattern:?}: {stats:?}");
        match pattern {
            Pattern::All => assert_eq!(stats.accepted, stats.proposed, "{stats:?}"),
            Pattern::Wrong => assert_eq!(stats.accepted, 0, "{stats:?}"),
            Pattern::Mixed => assert!(stats.accepted > 0 && stats.accepted < stats.proposed, "{stats:?}"),
        }
    }
}
