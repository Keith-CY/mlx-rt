//! A DFlash2 draft model on the small Qwen4 of `common.rs`: with it guessing through the
//! library's batcher, every request gets the tokens the model without it gives it read alone;
//! what it guesses after a sequence depends neither on the pieces the sequence was read in nor
//! on rows read behind guesses that did not hold; and its convolution is the sum it is said to
//! be.
#![allow(clippy::ptr_arg)]
#[path = "common.rs"]
mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use common::{Alone, Names};
use mlx_rt::serve::{
    BatchHandle, BatchModel, BatchStats, Batcher, BatcherOptions, ModelProposer, Request, Sampling, Speculation,
};
use mlx_rt::{
    load_safetensors, random, save_safetensors, weights_fingerprint, Array, ChunkSize, Dtype, Params,
    QuantizationConfig, Result, StoredArrays, Worker,
};
use mlx_rt_models::qwen4::config::Config;
use mlx_rt_models::qwen4::dflash::{greedy, Dflash, DraftConfig, Drafted};
use mlx_rt_models::qwen4::model::Model;
use mlx_rt_models::qwen4::served::Served;

const DRAFT_LAYERS: i32 = 2;
const HEADS: i32 = 4;
const KV_HEADS: i32 = 2;
const HEAD_DIM: i32 = 16;
const INNER: i32 = 96;
const KERNEL: i32 = 2;
const GROUP: i32 = 16;
const RANK: i32 = 8;
/// A window shorter than the prompts, so that contexts are cut
const WINDOW: i32 = 24;
const BLOCK_SIZE: i32 = 5;
const MASK: u32 = 297;

fn draft_config(window: i32) -> serde_json::Value {
    serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": common::HIDDEN, "vocab_size": common::VOCAB, "num_hidden_layers": DRAFT_LAYERS,
        "intermediate_size": INNER, "rms_norm_eps": 1e-6, "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "is_causal": true,
        "layer_types": ["sliding_attention", "sliding_attention"], "sliding_window": window,
        "rope_theta": 10000000, "has_embed_tokens": false, "block_size": BLOCK_SIZE,
        "dflash_config": {
            "block_size": BLOCK_SIZE, "target_layer_ids": [0, 2], "mask_token_id": MASK,
            "conv_kernel_size": KERNEL, "conv_group_size": GROUP, "selector_rank": RANK, "selector_top_k": 4,
            "output_multiplier": 1.0
        }
    })
}

/// Writes a draft model of random weights for the small model into a directory of its own.
fn write_draft(test: &str, window: i32) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mlx-rt-qwen4-draft-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut arrays: HashMap<String, Array> = HashMap::new();
    let mut seed = 0x9e37_79b9u64;
    let mut put = |name: String, shape: &[i32], scale: f32, around: f32| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let array = random::normal(shape, Dtype::Float32, around, scale, Some(&random::key(seed).unwrap())).unwrap();
        arrays.insert(name, array.astype(Dtype::Bfloat16).unwrap());
    };
    let hidden = common::HIDDEN;
    put("fc.weight".into(), &[hidden, 2 * hidden], 0.1, 0.0);
    put("hidden_norm.weight".into(), &[hidden], 0.1, 1.0);
    put("norm.weight".into(), &[hidden], 0.1, 1.0);
    for layer in 0..DRAFT_LAYERS {
        let at = format!("layers.{layer}");
        put(format!("{at}.input_layernorm.weight"), &[hidden], 0.1, 1.0);
        put(format!("{at}.post_attention_layernorm.weight"), &[hidden], 0.1, 1.0);
        put(format!("{at}.self_attn.q_proj.weight"), &[HEADS * HEAD_DIM, hidden], 0.2, 0.0);
        put(format!("{at}.self_attn.k_proj.weight"), &[KV_HEADS * HEAD_DIM, hidden], 0.2, 0.0);
        put(format!("{at}.self_attn.v_proj.weight"), &[KV_HEADS * HEAD_DIM, hidden], 0.2, 0.0);
        put(format!("{at}.self_attn.o_proj.weight"), &[hidden, HEADS * HEAD_DIM], 0.2, 0.0);
        put(format!("{at}.self_attn.q_norm.weight"), &[HEAD_DIM], 0.1, 1.0);
        put(format!("{at}.self_attn.k_norm.weight"), &[HEAD_DIM], 0.1, 1.0);
        put(format!("{at}.mlp.gate_proj.weight"), &[INNER, hidden], 0.2, 0.0);
        put(format!("{at}.mlp.up_proj.weight"), &[INNER, hidden], 0.2, 0.0);
        put(format!("{at}.mlp.down_proj.weight"), &[hidden, INNER], 0.2, 0.0);
        for conv in ["attention_conv", "mlp_conv"] {
            put(format!("{at}.{conv}.base_kernel"), &[2, KERNEL, hidden], 0.5, 0.5);
            put(format!("{at}.{conv}.kernel_projection.weight"), &[2 * KERNEL * (hidden / GROUP), hidden], 0.05, 0.0);
        }
    }
    put("candidate_selector.hidden_projection.weight".into(), &[RANK, hidden], 0.3, 0.0);
    put("candidate_selector.predecessor_codebook".into(), &[common::VOCAB, RANK], 1.0, 0.0);
    put("candidate_selector.successor_codebook".into(), &[common::VOCAB, RANK], 1.0, 0.0);
    std::fs::write(dir.join("config.json"), draft_config(window).to_string()).unwrap();
    save_safetensors(dir.join("model.safetensors"), &arrays, &HashMap::new()).unwrap();
    dir
}

/// The small model with the draft of `draft`, and with its head when `head` is set.
fn load_drafting(dir: &Path, draft: &Path, head: bool) -> Result<Model> {
    let mut model = match head {
        true => common::load_with_head(dir)?,
        false => common::load(dir)?,
    };
    let config = &model.config;
    let draft = Dflash::load(draft, config.layers, config.hidden_size, config.vocab_size, model.dtype)?;
    model.set_draft(draft);
    Ok(model)
}

fn serve(dir: &PathBuf, draft: &PathBuf, head: bool, step: usize) -> (Worker, BatchHandle) {
    let worker = Worker::spawn("dflash").unwrap();
    let (path, draft) = (dir.clone(), draft.clone());
    let model = worker
        .own(move || {
            let plain = Served::new(common::load(&path)?, weights_fingerprint(&path)?)?;
            let served = Served::new(load_drafting(&path, &draft, head)?, weights_fingerprint(&path)?)?;
            assert!(served.drafts() && served.proposes() == head);
            // the draft keeps nothing in the cache, and names no block otherwise
            if !head {
                assert_eq!(served.layers().len(), plain.layers().len());
                assert_eq!(served.fingerprint(), plain.fingerprint());
            }
            assert!(served.weight_bytes() > plain.weight_bytes());
            Ok(served)
        })
        .unwrap();
    let options = BatcherOptions {
        block_size: common::BLOCK,
        step: ChunkSize::Fixed(step),
        speculation: Some(Speculation { adaptive: false, ..Speculation::new(ModelProposer::new()) }),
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

fn requests() -> Vec<(Vec<u32>, usize)> {
    (0..6).map(|i| (common::prompt([1, 5, 33, 64, 17, 130][i], 40 + i as u32), 9 + (i * 7) % 13)).collect()
}

fn expected(worker: &Worker, dir: &PathBuf, requests: &[(Vec<u32>, usize)]) -> Vec<Vec<u32>> {
    let (requests, dir) = (requests.to_vec(), dir.clone());
    worker
        .run(move || {
            let model = common::load(&dir)?;
            requests.iter().map(|(p, n)| Ok(Alone::greedy(&model, p, p.len(), *n)?.0)).collect::<Result<Vec<_>>>()
        })
        .unwrap()
}

#[test]
fn drafted_tokens_change_no_token() {
    let dir = common::write_with("dflash-tokens", Dtype::Float32, Names::Vlm { separate: true }, true);
    let draft = write_draft("tokens", WINDOW);
    // the draft alone and beside the head; prompts in one piece, and in pieces of 16
    for (head, step) in [(false, 512), (false, 16), (true, 512)] {
        let (worker, handle) = serve(&dir, &draft, head, step);
        let requests = requests();
        let expected = expected(&worker, &dir, &requests);
        for ((tokens, count), expected) in requests.iter().zip(&expected) {
            let mut request = Request::new(tokens.clone(), *count as u32);
            request.speculate = BLOCK_SIZE as u32 - 1;
            let got: Vec<u32> = handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
            assert_eq!(&got, expected, "a prompt of {} tokens, steps of {step}, head {head}", tokens.len());
        }
        let stats = settled(&handle);
        // guesses at every step after a request's first token; with random weights few hold, so
        // nearly every step puts the state back to where it was after its first token
        assert!(stats.verified > 40, "{stats:?}");
        // each of those steps is counted once by how many of its guesses held
        let proposals = handle.proposal_stats();
        assert_eq!(proposals.accepted_by.iter().sum::<u64>(), stats.verified, "{proposals:?}");
        if !head {
            assert!(stats.proposed > 3 * stats.verified, "{stats:?}");
        }
        // sampled, and two at once: each gets what it gets alone without the draft
        let sampled = |handle: &BatchHandle, i: usize, speculate: u32| {
            let (tokens, count) = requests[i].clone();
            let mut request = Request::new(tokens, count as u32);
            request.sampling = Sampling { temperature: 0.8, seed: 7 + i as u64, ..Sampling::default() };
            request.speculate = speculate;
            handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
        };
        let alone: Vec<Vec<u32>> = [3usize, 5].iter().map(|&i| sampled(&handle, i, 0)).collect();
        let threads: Vec<_> = [3usize, 5]
            .into_iter()
            .map(|i| {
                let (handle, (tokens, count)) = (handle.clone(), requests[i].clone());
                std::thread::spawn(move || {
                    let mut request = Request::new(tokens, count as u32);
                    request.sampling = Sampling { temperature: 0.8, seed: 7 + i as u64, ..Sampling::default() };
                    request.speculate = BLOCK_SIZE as u32 - 1;
                    handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
                })
            })
            .collect();
        for (thread, alone) in threads.into_iter().zip(&alone) {
            assert_eq!(&thread.join().unwrap(), alone, "sampled beside another, steps of {step}, head {head}");
        }
        drop(handle);
        drop(worker);
    }
    std::fs::remove_dir_all(dir).unwrap();
    std::fs::remove_dir_all(draft).unwrap();
}

#[test]
fn a_draft_depends_on_the_sequence_alone() {
    let dir = common::write("dflash-context", Dtype::Float32, Names::Vlm { separate: false });
    // a window longer than the sequence, and one that cuts it
    for window in [512, WINDOW] {
        let draft = write_draft(&format!("context-{window}"), window);
        let worker = Worker::spawn("dflash-context").unwrap();
        let (dir, draft_dir) = (dir.clone(), draft.clone());
        worker
            .run(move || {
                let prompt = common::prompt(57, 3);
                let ask = |model: &Model, tokens: &[u32]| {
                    model
                        .draft(&[Drafted { slot: 0, tokens, most: BLOCK_SIZE as usize - 1, first: None }], &mut greedy)
                        .map(|mut d| d.remove(0))
                };
                // read whole: the last token is the one to be read next
                let whole = load_drafting(&dir, &draft_dir, false)?;
                let mut alone = Alone::new(&whole);
                alone.read(&whole, &prompt[..56])?;
                let guess = ask(&whole, &prompt)?;
                assert_eq!(guess.len(), BLOCK_SIZE as usize - 1);
                // the same again, and for fewer tokens the first of them
                assert_eq!(ask(&whole, &prompt)?, guess);
                let two =
                    whole.draft(&[Drafted { slot: 0, tokens: &prompt, most: 2, first: None }], &mut greedy)?.remove(0);
                assert_eq!(two.len(), 2);
                // a floor under the draft's own chance ends the guesses early: those left are
                // the first of them
                let own = whole.dflash.as_ref().expect("a draft");
                own.set_floor(1.0);
                assert!(ask(&whole, &prompt)?.is_empty());
                let mut lengths = Vec::new();
                for floor in [0.3, 0.03, 1e-4, 1e-30] {
                    own.set_floor(floor);
                    let some = ask(&whole, &prompt)?;
                    assert_eq!(some, guess[..some.len()], "floor {floor}");
                    lengths.push(some.len());
                }
                assert!(lengths.is_sorted() && lengths[3] == guess.len(), "{lengths:?}");
                own.set_floor(0.0);
                // a first token that is given: the draft goes on from it
                let given = (guess[0] + 1) % 290;
                let from = whole
                    .draft(&[Drafted { slot: 0, tokens: &prompt, most: 4, first: Some(given) }], &mut greedy)?
                    .remove(0);
                assert_eq!((from.len(), from[0]), (4, given));
                let same = whole
                    .draft(&[Drafted { slot: 0, tokens: &prompt, most: 4, first: Some(guess[0]) }], &mut greedy)?
                    .remove(0);
                assert_eq!(same, guess[..4]);
                // read in pieces, with drafts between that keep keys of the first pieces
                let pieces = load_drafting(&dir, &draft_dir, false)?;
                let mut alone = Alone::new(&pieces);
                for (from, to) in [(0, 7), (7, 8), (8, 40), (40, 56)] {
                    alone.read(&pieces, &prompt[from..to])?;
                    ask(&pieces, &prompt[..to + 1])?;
                }
                assert_eq!(ask(&pieces, &prompt)?, guess, "read in pieces, window {window}");
                // a span read behind guesses of which none held: its rows are dropped
                let wrong: Vec<u32> = (0..4).map(|i| (prompt[56] + 1 + i) % 290).collect();
                let mut span = vec![prompt[56]];
                span.extend(&wrong);
                alone.read(&pieces, &span)?;
                assert_eq!(ask(&pieces, &prompt)?, guess, "after a span that did not hold, window {window}");
                // a span of which two rows held: as if they had been read alone
                let partly = load_drafting(&dir, &draft_dir, false)?;
                let mut alone = Alone::new(&partly);
                alone.read(&partly, &prompt[..56])?;
                alone.read(&partly, &span)?;
                let mut longer = prompt.clone();
                longer.extend(&wrong[..2]);
                let after = ask(&partly, &longer)?;
                let direct = load_drafting(&dir, &draft_dir, false)?;
                let mut alone = Alone::new(&direct);
                alone.read(&direct, &longer[..58])?;
                assert_eq!(ask(&direct, &longer)?, after, "after two rows that held, window {window}");
                assert_eq!(after.len(), BLOCK_SIZE as usize - 1);
                // another sequence in the same row: nothing is guessed from what is not its own
                let mut other = prompt.clone();
                other[50] = (other[50] + 1) % 290;
                assert!(ask(&direct, &other)?.is_empty());
                // and nothing for a row the model has not read in
                assert!(direct
                    .draft(&[Drafted { slot: 3, tokens: &prompt, most: 4, first: None }], &mut greedy)?
                    .remove(0)
                    .is_empty());
                Ok(())
            })
            .unwrap();
        drop(worker);
        std::fs::remove_dir_all(draft).unwrap();
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// With a rest set, a sequence that never goes on as guessed is drafted less and less often, and
/// one that goes on as guessed at every step.
#[test]
fn a_sequence_whose_drafts_do_not_hold_goes_without() {
    let dir = common::write("dflash-rest", Dtype::Float32, Names::Vlm { separate: false });
    let draft = write_draft("rest", WINDOW);
    let worker = Worker::spawn("dflash-rest").unwrap();
    let (model_dir, draft_dir) = (dir.clone(), draft.clone());
    worker
        .run(move || {
            for holds in [false, true] {
                let model = load_drafting(&model_dir, &draft_dir, false)?;
                model.dflash.as_ref().expect("a draft").set_rest(1.0);
                let mut tokens = common::prompt(24, 5);
                let mut alone = Alone::new(&model);
                alone.read(&model, &tokens[..23])?;
                let mut drafted = Vec::new();
                for _ in 0..24 {
                    let guess = model
                        .draft(&[Drafted { slot: 0, tokens: &tokens, most: 4, first: None }], &mut greedy)?
                        .remove(0);
                    drafted.push(!guess.is_empty());
                    let last = tokens[tokens.len() - 1];
                    alone.read(&model, &[last])?;
                    // the sequence goes on with the first guess, or with another token
                    let first = guess.first().copied().unwrap_or(last);
                    tokens.push(if holds { first } else { (first + 1) % 290 });
                }
                let at: Vec<usize> = (0..drafted.len()).filter(|&i| drafted[i]).collect();
                match holds {
                    true => assert_eq!(at.len(), 24, "a guess held at every step"),
                    // two drafts, then rests of 2, 4, 8 and 16 steps with a draft after each
                    false => assert_eq!(at, [0, 1, 4, 9, 18]),
                }
            }
            Ok(())
        })
        .unwrap();
    drop(worker);
    std::fs::remove_dir_all(draft).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_draft_refuses_what_is_not_this_models() {
    let draft = write_draft("refuses", WINDOW);
    let worker = Worker::spawn("dflash-refuses").unwrap();
    let dir = draft.clone();
    worker
        .run(move || {
            let load = |layers: i32, hidden: i32, vocabulary: i32| {
                Dflash::load(&dir, layers, hidden, vocabulary, Dtype::Float32)
            };
            assert!(load(4, common::HIDDEN, common::VOCAB).is_ok());
            // a model of other features, one too shallow for the layers read, one without the mask
            assert!(load(4, 2 * common::HIDDEN, common::VOCAB).is_err());
            assert!(load(3, common::HIDDEN, common::VOCAB).is_err());
            assert!(load(4, common::HIDDEN, MASK as i32).is_err());
            let config = DraftConfig::from_json(&draft_config(WINDOW).to_string())?;
            assert_eq!(
                (config.block_size, config.window, config.target_layers.clone()),
                (BLOCK_SIZE, WINDOW, vec![0, 2])
            );
            let mut other = draft_config(WINDOW);
            other["architectures"] = serde_json::json!(["DFlashDraftModel"]);
            assert!(DraftConfig::from_json(&other.to_string()).is_err());
            Ok(())
        })
        .unwrap();
    std::fs::remove_dir_all(draft).unwrap();
}

/// The real checkpoint as stored, or with every plain array in float32.
fn real_model(path: &Path, float32: bool) -> Result<Model> {
    real_model_with(path, float32, |_| ())
}

/// [`real_model`] with the configuration changed by `change` before the model is built.
fn real_model_with(path: &Path, float32: bool, change: impl FnOnce(&mut Config)) -> Result<Model> {
    if !float32 {
        return common::load_with(path, change);
    }
    let config = std::fs::read_to_string(path.join("config.json")).unwrap();
    let mut files: Vec<PathBuf> = std::fs::read_dir(path)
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
    let mut built = Config::from_json(&config)?;
    change(&mut built);
    let model = Model::load(&built, &params, &StoredArrays::from_dir(path)?)?;
    params.finish()?;
    mlx_rt::Parameters::eval(&model)?;
    Ok(model)
}

/// The real checkpoint with every plain array in float32, served in blocks of 32, with the
/// draft of `draft` guessing at every step or without one.
fn serve_real(dir: &Path, draft: Option<&Path>, float32: bool) -> (Worker, BatchHandle) {
    let worker = Worker::spawn("dflash-real").unwrap();
    let (path, draft_dir) = (dir.to_path_buf(), draft.map(Path::to_path_buf));
    let drafting = draft.is_some();
    let model = worker
        .own(move || {
            let mut model = real_model(&path, float32)?;
            if let Some(draft) = &draft_dir {
                // MLX_RT_QWEN4_DRAFT_BITS: the draft's matrices packed to that many bits
                let bits = std::env::var("MLX_RT_QWEN4_DRAFT_BITS").ok().map(|bits| bits.parse().unwrap());
                let (layers, hidden, vocabulary) =
                    (model.config.layers, model.config.hidden_size, model.config.vocab_size);
                let draft = Dflash::load_packed(draft, layers, hidden, vocabulary, model.dtype, bits)?;
                model.set_draft(draft);
            }
            Served::new(model, weights_fingerprint(&path)?)
        })
        .unwrap();
    let options = BatcherOptions {
        block_size: 32,
        step: ChunkSize::Fixed(2048),
        speculation: drafting.then(|| Speculation { adaptive: false, ..Speculation::new(ModelProposer::new()) }),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    (worker, handle)
}

fn real_prompts() -> Vec<Vec<u32>> {
    let reference = PathBuf::from(std::env::var("MLX_RT_QWEN4_REFERENCE").expect("set MLX_RT_QWEN4_REFERENCE"));
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference.join("meta.json")).unwrap()).unwrap();
    meta["prompts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect())
        .collect()
}

/// The tokens of several requests.
type Tokens = Vec<Vec<u32>>;

/// Greedy tokens of the prompts with and without the draft, and what the batcher counted.
fn real_run(float32: bool, count: u32) -> (Tokens, Tokens, BatchStats, Tokens) {
    let dir = PathBuf::from(std::env::var("MLX_RT_QWEN4_MODEL").expect("set MLX_RT_QWEN4_MODEL"));
    let draft = PathBuf::from(std::env::var("MLX_RT_QWEN4_DRAFT").expect("set MLX_RT_QWEN4_DRAFT"));
    let prompts = real_prompts();
    let run = |draft: Option<&Path>| -> (Vec<Vec<u32>>, BatchStats) {
        let (worker, handle) = serve_real(&dir, draft, float32);
        let out = prompts
            .iter()
            .map(|tokens| {
                let mut request = Request::new(tokens.clone(), count);
                request.speculate = 7 * draft.is_some() as u32;
                handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
            })
            .collect();
        let stats = settled(&handle);
        if draft.is_some() {
            println!("checked steps by the guesses that held: {:?}", handle.proposal_stats().accepted_by);
        }
        drop(handle);
        drop(worker);
        (out, stats)
    };
    let (plain, _) = run(None);
    let (drafted, stats) = run(Some(&draft));
    println!(
        "guessed {}, held {} ({:.1} %), over {} checked steps: {:.2} tokens a checked step",
        stats.proposed,
        stats.accepted,
        100.0 * stats.accepted as f64 / stats.proposed.max(1) as f64,
        stats.verified,
        1.0 + stats.accepted as f64 / stats.verified.max(1) as f64
    );
    for (i, (a, b)) in plain.iter().zip(&drafted).enumerate() {
        let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
        println!("prompt {i} ({} tokens): {same} of {} tokens the same", prompts[i].len(), a.len());
    }
    (plain, drafted, stats, prompts)
}

/// In float32, on the real checkpoint with its real draft: greedy tokens with the draft guessing
/// seven tokens a step are those without it, token for token, and a checked step gives more than
/// two tokens on average.
#[test]
#[ignore = "needs a real checkpoint, its draft and prompts: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_DRAFT, MLX_RT_QWEN4_REFERENCE"]
fn float32_tokens_with_the_real_draft_are_those_without() {
    let (plain, drafted, stats, _) = real_run(true, 96);
    assert!(stats.accepted > stats.verified, "a checked step gives fewer than two tokens: {stats:?}");
    assert_eq!(plain, drafted);
}

/// As shipped, on the real checkpoint with its real draft: what the guesses are worth. A step of
/// eight rows does not round as a step of one does, so the tokens may part from those without
/// the draft where two are close; they are printed, not asked to be equal.
#[test]
#[ignore = "needs a real checkpoint, its draft and prompts: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_DRAFT, MLX_RT_QWEN4_REFERENCE"]
fn as_shipped_the_real_drafts_guesses_hold() {
    let (_, _, stats, _) = real_run(false, 96);
    assert!(stats.accepted > stats.verified, "a checked step gives fewer than two tokens: {stats:?}");
}

/// On the real checkpoint, as shipped and in float32: the state a step of a token and seven
/// proposed tokens is read on from when only some of them hold, computed apart from the step, is
/// bit for bit the state the pass makes there when it computes them one after the other inside
/// it, at every place and in every layer that keeps a state; so are the scores of the step's
/// positions and the state after all the tokens.
///
/// A model that never puts the experts' pairs in order is not that kind of sameness on this
/// checkpoint, because it reads the prompt before the step otherwise too: in float32 the step's
/// scores differ by rounding (asked to stay within 1e-3), and as shipped they round apart as two
/// runs of the same prompt in pieces of other sizes do. How far each is from float32 is printed.
/// (From which size of step the pairs are put in order changes no bit:
/// `as_shipped_steps_by_the_order_of_the_experts`.)
#[test]
#[ignore = "needs a real checkpoint and prompts: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE"]
fn real_states_after_proposed_tokens_that_did_not_hold_bit_for_bit() {
    let dir = PathBuf::from(std::env::var("MLX_RT_QWEN4_MODEL").expect("set MLX_RT_QWEN4_MODEL"));
    let prompts = real_prompts();
    let bits = |array: &Array| -> Vec<u32> {
        array.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap().iter().map(|value| value.to_bits()).collect()
    };
    let worker = Worker::spawn("dflash-states").unwrap();
    // per type, per way of computing, per prompt: the scores of the step
    let mut scores: Vec<Vec<Vec<Vec<u32>>>> = Vec::new();
    for float32 in [false, true] {
        // per prompt: the scores, the kept states and the state after, apart and inside
        let mut seen: Vec<Vec<Vec<Vec<u32>>>> = Vec::new();
        for (apart, in_order) in [(true, true), (false, true), (true, false)] {
            let (dir, prompts) = (dir.clone(), prompts.clone());
            let read = worker
                .run(move || {
                    // the same arrays; the states made apart from the pass, or inside it, and the
                    // experts' pairs of the step's eight tokens in the order of their experts or not
                    let model = real_model_with(&dir, float32, |config| {
                        config.states_kept_apart = apart;
                        if !in_order {
                            config.experts_sorted_from = i32::MAX;
                        }
                    })?;
                    assert_eq!(model.config.states_kept_apart, apart);
                    assert_eq!(model.config.experts_sorted_from <= 8, in_order);
                    let mut read = Vec::new();
                    for text in prompts.iter().filter(|text| text.len() > 16).take(3) {
                        let (prompt, step) = text.split_at(text.len() - 8);
                        let blocks = (text.len() as u32).div_ceil(32) + 2;
                        let mut checked = Alone::sized(&model, 32, blocks);
                        checked.read(&model, prompt)?;
                        let (scores, kept) = checked.read_checked(&model, step)?;
                        assert_eq!(kept.len(), 7);
                        let mut arrays = vec![bits(&scores)];
                        arrays.extend(kept.iter().flatten().map(bits));
                        arrays.extend(checked.snapshot()?.state.iter().map(bits));
                        read.push(arrays);
                    }
                    Ok(read)
                })
                .unwrap();
            seen.push(read);
        }
        let apart = &seen[0];
        assert!(!apart.is_empty());
        for (what, other) in
            [("the states inside the pass", &seen[1]), ("the experts in the order of the tokens", &seen[2])]
        {
            assert_eq!(apart.len(), other.len());
            let (mut compared, mut differing, mut furthest) = (0, 0, 0f32);
            for (apart, other) in apart.iter().zip(other) {
                assert_eq!(apart.len(), other.len());
                for (entry, (apart, other)) in apart.iter().zip(other).enumerate() {
                    compared += 1;
                    if apart != other {
                        differing += 1;
                        if entry == 0 {
                            let pairs = apart.iter().zip(other).map(|(&a, &b)| (f32::from_bits(a), f32::from_bits(b)));
                            furthest = pairs.fold(furthest, |most, (a, b)| most.max((a - b).abs()));
                        }
                    }
                }
            }
            println!(
                "float32 {float32}, {what}: {differing} of {compared} arrays of scores and states differ, \
                 the scores by {furthest} at most"
            );
            if seen.len() == 3 && std::ptr::eq(other, &seen[1]) {
                assert_eq!(differing, 0, "float32 {float32}: the states apart and inside the pass");
            } else if float32 {
                assert!(furthest < 1e-3, "float32: the scores by the order of the experts' pairs: {furthest}");
            }
        }
        scores.push(seen.iter().map(|read| read.iter().map(|arrays| arrays[0].clone()).collect()).collect());
    }
    // as shipped, the order of the pairs rounds a step otherwise, and a layer that picks what it
    // reads by a score may pick otherwise after it: how far each order is from float32, by the
    // divergence of what a position predicts
    let rows = 8;
    let chances = |bits: &[u32]| -> Vec<Vec<f64>> {
        bits.chunks(bits.len() / rows)
            .map(|row| {
                let row: Vec<f64> = row.iter().map(|&bits| f32::from_bits(bits) as f64).collect();
                let most = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let sum = row.iter().map(|value| (value - most).exp()).sum::<f64>().ln() + most;
                row.iter().map(|value| value - sum).collect()
            })
            .collect()
    };
    let apart_from = |exact: &[u32], other: &[u32]| -> (f64, usize) {
        let (exact, other) = (chances(exact), chances(other));
        let best = |row: &[f64]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(at, _)| at);
        let mut worst = 0f64;
        let mut same = 0;
        for (exact, other) in exact.iter().zip(&other) {
            worst = worst.max(exact.iter().zip(other).map(|(p, q)| p.exp() * (p - q)).sum());
            same += (best(exact) == best(other)) as usize;
        }
        (worst, same)
    };
    let (shipped, exact) = (&scores[0], &scores[1]);
    for prompt in 0..exact[0].len() {
        let in_order = apart_from(&exact[0][prompt], &shipped[0][prompt]);
        let by_token = apart_from(&exact[0][prompt], &shipped[2][prompt]);
        println!(
            "prompt {prompt}, as shipped from float32: experts in order, divergence {:.5} at most, {} of {rows} best \
             tokens the same; in the order of the tokens, {:.5}, {}",
            in_order.0, in_order.1, by_token.0, by_token.1
        );
    }
}

/// A draft whose matrices are packed at load guesses other tokens than the draft as stored, and
/// changes none of a request's: they are the model's.
#[test]
fn a_packed_draft_changes_no_token() {
    let dir = common::write_with("dflash-packed", Dtype::Float32, Names::Vlm { separate: true }, false);
    let draft = write_draft("packed", WINDOW);
    let worker = Worker::spawn("dflash-packed").unwrap();
    let (path, draft_dir) = (dir.clone(), draft.clone());
    let model = worker
        .own(move || {
            let mut model = common::load(&path)?;
            let (layers, hidden, vocabulary) = (model.config.layers, model.config.hidden_size, model.config.vocab_size);
            assert!(Dflash::load_packed(&draft_dir, layers, hidden, vocabulary, model.dtype, Some(9)).is_err());
            let stored = Dflash::load(&draft_dir, layers, hidden, vocabulary, model.dtype)?;
            let packed = Dflash::load_packed(&draft_dir, layers, hidden, vocabulary, model.dtype, Some(4))?;
            assert!(mlx_rt::memory::held(&packed)? < mlx_rt::memory::held(&stored)?);
            model.set_draft(packed);
            model.warm_draft()?;
            Served::new(model, weights_fingerprint(&path)?)
        })
        .unwrap();
    let options = BatcherOptions {
        block_size: common::BLOCK,
        step: ChunkSize::Fixed(512),
        speculation: Some(Speculation { adaptive: false, ..Speculation::new(ModelProposer::new()) }),
        ..BatcherOptions::default()
    };
    let handle = Batcher::spawn(&worker, model, options).unwrap();
    let requests = requests();
    let expected = expected(&worker, &dir, &requests);
    for ((tokens, count), expected) in requests.iter().zip(&expected) {
        let mut request = Request::new(tokens.clone(), *count as u32);
        request.speculate = BLOCK_SIZE as u32 - 1;
        let got: Vec<u32> = handle.submit(request).unwrap().map(|t| t.unwrap()).collect();
        assert_eq!(&got, expected, "a prompt of {} tokens", tokens.len());
    }
    let stats = settled(&handle);
    assert!(stats.verified > 40 && stats.proposed > 3 * stats.verified, "{stats:?}");
    drop(handle);
    drop(worker);
    std::fs::remove_dir_all(dir).unwrap();
    std::fs::remove_dir_all(draft).unwrap();
}
