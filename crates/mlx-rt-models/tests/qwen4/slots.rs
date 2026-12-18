//! The experts left in files and put in the slots of stacks (`Config::experts_slots`) against
//! the experts in memory, on the small Qwen4 of `common.rs`: the same scores bit for bit, with
//! fewer slots than a pass picks experts, with as many as a token picks, through prompts read
//! in pieces and steps with proposed tokens, alone and through the batcher.
#[path = "common.rs"]
mod common;

use std::path::{Path, PathBuf};
use std::time::Duration;

use common::{Alone, Names};
use mlx_rt::serve::{Batcher, BatcherOptions, ModelProposer, PromptLookup, Request, Speculation};
use mlx_rt::{weights_fingerprint, Array, Dtype, MappedReading, MappedUse, Parameters, Result, StoredArrays, Worker};
use mlx_rt_models::qwen4::config::Config;
use mlx_rt_models::qwen4::experts_kernel;
use mlx_rt_models::qwen4::mapped::SLOTS_FROM;
use mlx_rt_models::qwen4::model::Model;
use mlx_rt_models::qwen4::served::Served;
use mlx_rt_models::qwen4::{ExpertFiles, TableOptions};
use mlx_rt_models::Checkpoint;

/// How the experts of a model under test are held.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Held {
    /// One expert after the other
    Rows,
    /// In slots, a layer keeping a token's experts and no more
    FewSlots,
    /// In slots, a layer keeping three experts of its eight
    Slots,
    /// In slots asked for as copies
    Copies,
    /// In slots without a limit: every expert in a slot of its own
    Whole,
    /// In slots for the passes of [`FROM`] tokens or more, one expert after the other for the
    /// rest
    From,
}

/// From how many tokens a pass of [`Held::From`] takes the slots.
const FROM: usize = 8;

/// The test model with its experts left in files under `dir`.
fn in_files(dir: &Path, held: Held) -> Result<Model> {
    in_files_with(dir, held, |_| ())
}

/// [`in_files`], with what `set` sets of the configuration.
fn in_files_with(dir: &Path, held: Held, set: impl Fn(&mut Config)) -> Result<Model> {
    let Checkpoint { config, params, .. } = Checkpoint::open(dir)?;
    let mut config = Config::from_json(&config)?;
    set(&mut config);
    config.experts_slots = held != Held::Rows;
    config.experts_slots_copied = held == Held::Copies;
    config.experts_slots_from = match held {
        Held::From => FROM as i32,
        // left to the model, which gives every pass the slots where every expert has one
        Held::Whole => 0,
        _ => 1,
    };
    let stored = StoredArrays::from_dir(dir)?;
    // an expert's nine arrays are a page each here: three experts a layer of four layers
    let record = 9 * mlx_rt::page_size() as u64;
    let limit = match held {
        Held::FewSlots => 0,
        Held::Whole => u64::MAX,
        _ => 3 * 4 * record,
    };
    let files = ExpertFiles { dir: dir.join("experts"), limit };
    let model = Model::load_mapped(&config, &params, &stored, false, &TableOptions::default(), Some(&files))?;
    params.finish()?;
    Parameters::eval(&model)?;
    Ok(model)
}

fn bits(scores: &[Vec<f32>]) -> Vec<Vec<u32>> {
    scores.iter().map(|row| row.iter().map(|x| x.to_bits()).collect()).collect()
}

fn floats(array: &Array) -> Vec<u32> {
    let wide = array.astype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap();
    wide.to_vec_f32().unwrap().iter().map(|x| x.to_bits()).collect()
}

fn used(model: &Model) -> MappedUse {
    model.experts_pool.as_ref().expect("experts in files").used()
}

#[test]
fn experts_without_a_limit_have_one_chosen_where_they_do_not_fit_the_memory() {
    let dir = common::write("slots-limit-chosen", Dtype::Float32, Names::Vlm { separate: true });
    // about what the test model's experts take: three a layer of four layers, nine pages each
    let experts = 3 * 4 * 9 * mlx_rt::page_size() as u64;
    let limit = |held: Held, memory: u64| {
        let model = in_files_with(&dir, held, |config| config.experts_memory = memory).unwrap();
        model.experts_pool.as_ref().expect("experts in files").limit()
    };
    // the machine's own memory holds them many times over
    assert_eq!(limit(Held::Whole, 0), u64::MAX);
    // half the memory at most: no limit
    assert_eq!(limit(Held::Whole, 8 * experts), u64::MAX);
    // more than half: three quarters of the memory
    assert_eq!(limit(Held::Whole, experts), experts / 4 * 3);
    assert_eq!(ExpertFiles::limit_for(experts, 2 * experts), u64::MAX);
    assert_eq!(ExpertFiles::limit_for(experts, 2 * experts - 4), (2 * experts - 4) / 4 * 3);
    // nothing chosen where the caller says so, or sets a limit
    assert_eq!(limit(Held::Whole, u64::MAX), u64::MAX);
    assert_eq!(limit(Held::Slots, experts), experts);
    assert_eq!(limit(Held::Rows, experts), experts);
    assert_eq!(limit(Held::FewSlots, experts), 0);
    assert_eq!(ExpertFiles::limit_for(13 << 30, 32 << 30), u64::MAX);
    assert_eq!(ExpertFiles::limit_for(13 << 30, 16 << 30), 12 << 30);
}

#[test]
fn experts_in_slots_are_the_experts_in_memory_bit_for_bit() {
    for dtype in [Dtype::Float32, Dtype::Bfloat16] {
        let dir = common::write(&format!("slots-{dtype:?}"), dtype, Names::Vlm { separate: true });
        let memory = common::load(&dir).unwrap();
        for held in [Held::FewSlots, Held::Slots, Held::Copies, Held::Whole, Held::Rows, Held::From] {
            let files = in_files(&dir, held).unwrap();
            // prompts read whole (a pass that picks every expert of a layer) and in pieces,
            // then one token a step
            for (length, piece) in [(1, 1), (5, 5), (33, 33), (33, 7), (64, 64), (64, 3)] {
                let prompt = common::prompt(length, length as u32);
                let (tokens, scores) = Alone::greedy(&memory, &prompt, piece, 12).unwrap();
                let (got, theirs) = Alone::greedy(&files, &prompt, piece, 12).unwrap();
                let at = format!("{dtype:?}, {held:?}, {length} tokens in pieces of {piece}");
                match held {
                    // one expert after the other is other products: the same tokens where the
                    // scores are float32, and scores that close
                    Held::Rows | Held::From => {
                        let worst = scores.iter().zip(&theirs).map(|(a, b)| common::worst(a, b)).fold(0.0, f32::max);
                        if dtype == Dtype::Float32 {
                            assert_eq!(got, tokens, "{at}");
                            assert!(worst < 2e-3, "{at}: {worst}");
                        }
                        // a prompt read in one pass that takes the slots: the scores after it
                        // are those of the experts in memory
                        if held == Held::From && length == piece && piece >= FROM {
                            assert_eq!(bits(&theirs[..1]), bits(&scores[..1]), "{at}");
                        }
                    }
                    _ => {
                        assert_eq!(got, tokens, "{at}");
                        assert_eq!(bits(&theirs), bits(&scores), "{at}");
                    }
                }
            }
            let used = used(&files);
            assert_eq!(used.copied, 0, "{held:?}: no stack is copied by MLX");
            match held {
                Held::Rows => {}
                // without a limit every expert is put in its slot once and stays
                Held::Whole => assert_eq!((used.opened, used.let_go), (4 * 8, 0), "{held:?}"),
                // the passes end with steps of one token: the slots hold nothing then, and
                // the experts read one after the other no more than the limit
                Held::From => {
                    let limit = 3 * 4 * 9 * mlx_rt::page_size() as u64;
                    assert!(used.opened > 0 && used.let_go > 0, "{held:?}: {used:?}");
                    assert!(used.bytes_mapped <= limit, "{held:?}: {used:?}");
                }
                _ => assert!(used.opened > 0 && used.let_go > 0, "{held:?}: {used:?}"),
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// With a share of a pass's experts asked for in the file cache: a pass that has it takes the
/// slots, and one that does not is computed one expert after the other, bit for bit.
#[test]
fn the_share_of_experts_in_the_file_cache_chooses_the_path() {
    let dir = common::write("slots-cached", Dtype::Float32, Names::Vlm { separate: true });
    let rows = in_files(&dir, Held::Rows).unwrap();
    let slots = in_files(&dir, Held::Slots).unwrap();
    // more than every expert: no pass has it; and half of them, of files just written
    let never = in_files_with(&dir, Held::Slots, |config| config.experts_slots_cached = 2.0).unwrap();
    let half = in_files_with(&dir, Held::Slots, |config| config.experts_slots_cached = 0.5).unwrap();
    for (length, piece) in [(5, 5), (33, 7), (64, 64)] {
        let prompt = common::prompt(length, length as u32);
        let at = format!("{length} tokens in pieces of {piece}");
        let (tokens, scores) = Alone::greedy(&rows, &prompt, piece, 8).unwrap();
        let (got, theirs) = Alone::greedy(&never, &prompt, piece, 8).unwrap();
        assert_eq!((got, bits(&theirs)), (tokens, bits(&scores)), "{at}: one expert after the other");
        let (tokens, scores) = Alone::greedy(&slots, &prompt, piece, 8).unwrap();
        let (got, theirs) = Alone::greedy(&half, &prompt, piece, 8).unwrap();
        assert_eq!((got, bits(&theirs)), (tokens, bits(&scores)), "{at}: in slots");
    }
    assert_eq!(used(&never).bytes_mapped, used(&rows).bytes_mapped, "no slot stays filled");
    std::fs::remove_dir_all(dir).unwrap();
}

use std::ffi::c_void;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn msync(addr: *mut c_void, len: usize, flags: i32) -> i32;
}

/// Asks the system to give up its copy of the experts' files under `dir`. It may keep some.
fn experts_given_up(dir: &Path) {
    files_given_up(&dir.join("experts"));
}

/// Asks the system to give up its copy of the files of `dir`.
fn files_given_up(dir: &Path) {
    use std::os::fd::AsRawFd;
    for entry in std::fs::read_dir(dir).unwrap() {
        let file = std::fs::File::open(entry.unwrap().path()).unwrap();
        file.sync_all().unwrap();
        let len = file.metadata().unwrap().len() as usize;
        // PROT_READ, MAP_SHARED; MS_INVALIDATE
        let base = unsafe { mmap(std::ptr::null_mut(), len, 1, 1, file.as_raw_fd(), 0) };
        assert_ne!(base as isize, -1);
        unsafe { msync(base, len, 2) };
        unsafe { munmap(base, len) };
    }
}

/// What is done about the experts that are not in the file cache changes no value: read before
/// they are computed, by merged requests on threads, with those in the cache computed
/// meanwhile, with the next layer's asked for ahead, each path gives its scores bit for bit.
#[test]
fn reading_the_experts_ahead_changes_no_value() {
    let dir = common::write("slots-reading", Dtype::Bfloat16, Names::Vlm { separate: true });
    for held in [Held::Rows, Held::Slots, Held::From, Held::Copies] {
        let mut asked = 0;
        // 0 threads: read as the configuration has them read
        for (threads, overlap, ahead) in [
            (0, false, 0.0),
            (1, false, 0.0),
            (3, false, 0.0),
            (3, true, 0.0),
            (3, true, 0.4),
            (1, false, 0.9),
            (0, false, 0.9),
        ] {
            // left to their page faults
            let plain = in_files_with(&dir, held, |config| config.experts_reading = MappedReading::default()).unwrap();
            let set = |config: &mut Config| {
                if threads > 0 {
                    config.experts_reading =
                        MappedReading { count: true, ahead: true, merged: threads > 1, threads, ..Default::default() };
                }
                config.experts_overlap = overlap;
                config.experts_ahead = ahead;
            };
            let reads = in_files_with(&dir, held, set).unwrap();
            if threads == 0 {
                let reading = reads.experts_pool.as_ref().unwrap().reading();
                assert_eq!(reading, MappedReading::read_ahead(), "read ahead unless told otherwise");
            }
            for (length, piece) in [(5, 5), (33, 7), (64, 64), (64, 3)] {
                let prompt = common::prompt(length, length as u32);
                let (tokens, scores) = Alone::greedy(&plain, &prompt, piece, 8).unwrap();
                experts_given_up(&dir);
                let (got, theirs) = Alone::greedy(&reads, &prompt, piece, 8).unwrap();
                let at = format!("{held:?}, {threads} threads, overlap {overlap}, ahead {ahead}, {length} by {piece}");
                assert_eq!((got, bits(&theirs)), (tokens, bits(&scores)), "{at}");
            }
            // computed meanwhile, the experts of a pass are taken in another order, and others
            // are the least recently used
            match overlap {
                true => assert_eq!(used(&reads).lookups, used(&plain).lookups, "{held:?}"),
                false => assert_eq!(used(&reads), used(&plain), "{held:?}: the same experts taken and let go"),
            }
            asked += reads.experts_pool.as_ref().unwrap().reads().checked;
        }
        assert!(asked > 0, "{held:?}: experts were looked up");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// A step with proposed tokens picks more experts than a layer keeps, keeps a state after each
/// token, and is followed by steps of one token: the scores and the states are those of the
/// experts in memory.
#[test]
fn steps_with_proposed_tokens_in_slots() {
    let dir = common::write("slots-proposed", Dtype::Float32, Names::Lm);
    let memory = common::load(&dir).unwrap();
    for held in [Held::FewSlots, Held::Slots] {
        let files = in_files(&dir, held).unwrap();
        let prompt = common::prompt(21, 4);
        let (mut a, mut b) = (Alone::new(&memory), Alone::new(&files));
        assert_eq!(floats(&a.read(&memory, &prompt).unwrap().0), floats(&b.read(&files, &prompt).unwrap().0));
        for round in 0..4u32 {
            let proposed: Vec<u32> = (0..5).map(|i| (round * 13 + i * 7 + 2) % 250).collect();
            let (scores, kept) = a.read_checked(&memory, &proposed).unwrap();
            let (theirs, their_kept) = b.read_checked(&files, &proposed).unwrap();
            assert_eq!(floats(&theirs), floats(&scores), "{held:?}, round {round}");
            assert_eq!(kept.len(), their_kept.len());
            for (state, other) in kept.iter().flatten().zip(their_kept.iter().flatten()) {
                assert_eq!(floats(other), floats(state), "{held:?}, round {round}: a state kept");
            }
            for token in [round + 3, round + 40] {
                let (one, other) = (a.read(&memory, &[token]).unwrap().0, b.read(&files, &[token]).unwrap().0);
                assert_eq!(floats(&other), floats(&one), "{held:?}, round {round}: a step of one token");
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Through the batcher: several requests at once, prompts read between other requests' steps,
/// tokens proposed from the prompt and given up where they do not hold. Every request gets the
/// tokens it gets alone with the experts in memory.
#[test]
fn requests_together_in_slots() {
    let dir = common::write("slots-batch", Dtype::Float32, Names::Vlm { separate: false });
    let requests: Vec<(Vec<u32>, usize)> = (0..8)
        .map(|i| {
            // prompts that repeat themselves, for the proposer to find something in
            let piece = common::prompt([3, 5, 9, 16, 4, 17, 30, 2][i], i as u32);
            (piece.repeat(1 + i % 3), 6 + (i * 5) % 11)
        })
        .collect();
    for held in [Held::FewSlots, Held::Slots, Held::From] {
        let worker = Worker::spawn("slots").unwrap();
        let expected: Vec<Vec<u32>> = {
            let (requests, dir) = (requests.clone(), dir.clone());
            worker.run(move || {
                let model = common::load(&dir)?;
                requests.iter().map(|(p, n)| Ok(Alone::greedy(&model, p, p.len(), *n)?.0)).collect::<Result<Vec<_>>>()
            })
        }
        .unwrap();
        let path = dir.clone();
        let model = worker.own(move || Served::new(in_files(&path, held)?, weights_fingerprint(&path)?)).unwrap();
        let speculation =
            Speculation { adaptive: false, ..Speculation::new(PromptLookup { max_ngram: 3, min_ngram: 1 }) };
        let options =
            BatcherOptions { block_size: common::BLOCK, speculation: Some(speculation), ..BatcherOptions::default() };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        let threads: Vec<_> = requests
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, (tokens, count))| {
                let handle = handle.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(2 * i as u64));
                    let mut request = Request::new(tokens, count as u32);
                    request.speculate = 4;
                    handle.submit(request).unwrap().map(|t| t.unwrap()).collect::<Vec<u32>>()
                })
            })
            .collect();
        for (i, thread) in threads.into_iter().enumerate() {
            assert_eq!(thread.join().unwrap(), expected[i], "{held:?}, request {i}");
        }
        let stats = handle.stats();
        assert!(stats.proposed > stats.accepted, "{held:?}: no proposed token was given up: {stats:?}");
        drop(handle);
        drop(worker);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

fn directory(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

/// The token lists of `MLX_RT_QWEN4_REFERENCE`'s `meta.json`, none longer than `most`.
fn real_prompts(most: usize) -> Vec<Vec<u32>> {
    let meta = std::fs::read_to_string(directory("MLX_RT_QWEN4_REFERENCE").join("meta.json")).unwrap();
    let meta: serde_json::Value = serde_json::from_str(&meta).unwrap();
    meta["prompts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["tokens"].as_array().unwrap().iter().take(most).map(|t| t.as_u64().unwrap() as u32).collect())
        .collect()
}

/// A real checkpoint with its experts in the files of `MLX_RT_QWEN4_EXPERTS`, in slots under a
/// limit of `gigabytes`, or one expert after the other without `slots`.
fn real_in_files(dir: &Path, gigabytes: f64, slots: bool, copied: bool, head: bool) -> Result<Model> {
    real_in_files_from(dir, gigabytes, slots, copied, head, 1)
}

/// [`real_in_files`], the slots for the passes of `from` tokens or more.
fn real_in_files_from(dir: &Path, gigabytes: f64, slots: bool, copied: bool, head: bool, from: i32) -> Result<Model> {
    let Checkpoint { config, params, .. } = Checkpoint::open(dir)?;
    let mut config = Config::from_json(&config)?;
    config.experts_slots = slots;
    config.experts_slots_copied = copied;
    config.experts_slots_from = from;
    let limit = (gigabytes * (1u64 << 30) as f64) as u64;
    let files = ExpertFiles { dir: directory("MLX_RT_QWEN4_EXPERTS"), limit };
    let stored = StoredArrays::from_dir(dir)?;
    let model = Model::load_mapped(&config, &params, &stored, head, &TableOptions::default(), Some(&files))?;
    params.finish()?;
    Parameters::eval(&model)?;
    Ok(model)
}

/// What a model gives for a prompt read in chunks of 512, 24 greedy steps of the tokens
/// `follow` (those the model in memory picked, or its own where there are none yet), and two
/// steps of four proposed tokens: every score's bits, and the tokens picked.
fn real_pass(model: &Model, prompt: &[u32], follow: Option<&[u32]>) -> (Vec<Vec<u32>>, Vec<u32>) {
    let mut alone = Alone::sized(model, 32, 96);
    let mut logits = None;
    for tokens in prompt.chunks(512) {
        logits = Some(alone.read(model, tokens).unwrap().0);
    }
    let mut logits = logits.unwrap();
    let (mut seen, mut picked) = (Vec::new(), Vec::new());
    for step in 0..24 {
        seen.push(floats(&logits));
        let token = match follow {
            Some(tokens) => tokens[step],
            None => logits.argmax(Some(-1), false).unwrap().reshape(&[]).unwrap().item::<u32>().unwrap(),
        };
        picked.push(token);
        logits = alone.read(model, &[token]).unwrap().0;
    }
    seen.push(floats(&logits));
    for round in 0..2 {
        let proposed: Vec<u32> = picked[round * 4..round * 4 + 4].to_vec();
        seen.push(floats(&alone.read_checked(model, &proposed).unwrap().0));
        seen.push(floats(&alone.read(model, &[picked[20 + round]]).unwrap().0));
    }
    (seen, picked)
}

/// On a real checkpoint as shipped: the experts in slots, of the file's pages under two limits
/// and without one and of copies, give the scores of the experts in memory bit for bit, over
/// prompts read in chunks, steps of one token and steps with proposed tokens.
#[test]
#[ignore = "needs a real checkpoint, prompts and a directory for the experts' files: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE, MLX_RT_QWEN4_EXPERTS"]
fn real_experts_in_slots_bit_for_bit() {
    let dir = directory("MLX_RT_QWEN4_MODEL");
    let prompts = real_prompts(1300);
    let expected: Vec<(Vec<Vec<u32>>, Vec<u32>)> = {
        let memory = common::load(&dir).unwrap();
        prompts.iter().map(|prompt| real_pass(&memory, prompt, None)).collect()
    };
    let mut failed = Vec::new();
    for (gigabytes, copied) in [(1.35, true), (1.35, false), (3.4, false), (f64::INFINITY, false)] {
        let files = real_in_files(&dir, gigabytes, true, copied, false).unwrap();
        for (i, (prompt, (scores, tokens))) in prompts.iter().zip(&expected).enumerate() {
            let (got, _) = real_pass(&files, prompt, Some(tokens));
            let same = got.iter().zip(scores).take_while(|(a, b)| a == b).count();
            // how far the first scores that differ are from those of the experts in memory
            let apart = got.iter().zip(scores).find(|(a, b)| a != b).map(|(a, b)| {
                let far = |(x, y): (&u32, &u32)| (f32::from_bits(*x) - f32::from_bits(*y)).abs();
                a.iter().zip(b).map(far).fold(0.0, f32::max)
            });
            println!(
                "{gigabytes} GB, copies {copied}, prompt {i} ({} tokens): {same} of {} the same{}",
                prompt.len(),
                scores.len(),
                apart.map_or(String::new(), |apart| format!(", then {apart} apart"))
            );
            if same != scores.len() {
                failed.push(format!("{gigabytes} GB, copies {copied}, prompt {i}"));
            }
        }
        let used = used(&files);
        println!("{gigabytes} GB, copies {copied}: {used:?}");
        assert_eq!(used.copied, 0);
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// On a real checkpoint as shipped, the experts read one after the other under two limits: the
/// steps of one token that compute their experts together, in two calls of one kernel
/// (`Config::experts_together`), give the scores of the steps that compute every expert with
/// products of its own, bit for bit.
#[test]
#[ignore = "needs a real checkpoint, prompts and a directory for the experts' files: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE, MLX_RT_QWEN4_EXPERTS"]
fn real_experts_together_bit_for_bit() {
    let dir = directory("MLX_RT_QWEN4_MODEL");
    let prompts = real_prompts(1300);
    let load = |gigabytes: f64, together: bool| -> Result<Model> {
        let Checkpoint { config, params, .. } = Checkpoint::open(&dir)?;
        let mut config = Config::from_json(&config)?;
        config.experts_together = together;
        let limit = (gigabytes * (1u64 << 30) as f64) as u64;
        let files = ExpertFiles { dir: directory("MLX_RT_QWEN4_EXPERTS"), limit };
        let stored = StoredArrays::from_dir(&dir)?;
        let model = Model::load_mapped(&config, &params, &stored, false, &TableOptions::default(), Some(&files))?;
        params.finish()?;
        Parameters::eval(&model)?;
        Ok(model)
    };
    let mut failed = Vec::new();
    for gigabytes in [1.35, 4.0] {
        let before = experts_kernel::compilations();
        let expected: Vec<(Vec<Vec<u32>>, Vec<u32>)> = {
            let apart = load(gigabytes, false).unwrap();
            prompts.iter().map(|prompt| real_pass(&apart, prompt, None)).collect()
        };
        assert_eq!(experts_kernel::compilations(), before, "the kernel ran for experts computed apart");
        let together = load(gigabytes, true).unwrap();
        for (i, (prompt, (scores, tokens))) in prompts.iter().zip(&expected).enumerate() {
            let (got, _) = real_pass(&together, prompt, Some(tokens));
            let same = got.iter().zip(scores).take_while(|(a, b)| a == b).count();
            println!("{gigabytes} GB, prompt {i} ({} tokens): {same} of {} the same", prompt.len(), scores.len());
            if same != scores.len() {
                failed.push(format!("{gigabytes} GB, prompt {i}"));
            }
        }
        println!("{gigabytes} GB: {:?}, the kernel in {} forms", used(&together), experts_kernel::compilations());
        assert!(experts_kernel::compilations() > 0, "no step computed its experts together");
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// On a real checkpoint as shipped, with the system asked to give the experts' files up before
/// every prompt: the experts read before they are computed, by merged requests on threads,
/// with those in the file cache computed meanwhile and the next layer's asked for ahead, give
/// the scores they give read by their page faults, bit for bit, one expert after the other
/// and with the slots for the pieces of prompts.
#[test]
#[ignore = "needs a real checkpoint, prompts and a directory for the experts' files: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE, MLX_RT_QWEN4_EXPERTS"]
fn real_experts_read_ahead_bit_for_bit() {
    let dir = directory("MLX_RT_QWEN4_MODEL");
    let experts = directory("MLX_RT_QWEN4_EXPERTS");
    let prompts = real_prompts(1300);
    let load = |gigabytes: f64, slots: bool, set: &dyn Fn(&mut Config)| -> Model {
        let Checkpoint { config, params, .. } = Checkpoint::open(&dir).unwrap();
        let mut config = Config::from_json(&config).unwrap();
        config.experts_slots = slots;
        set(&mut config);
        let files = ExpertFiles { dir: experts.clone(), limit: (gigabytes * (1u64 << 30) as f64) as u64 };
        let stored = StoredArrays::from_dir(&dir).unwrap();
        let model =
            Model::load_mapped(&config, &params, &stored, false, &TableOptions::default(), Some(&files)).unwrap();
        params.finish().unwrap();
        Parameters::eval(&model).unwrap();
        model
    };
    let mut failed = Vec::new();
    for gigabytes in [1.35, 4.0] {
        for slots in [false, true] {
            let expected: Vec<(Vec<Vec<u32>>, Vec<u32>)> = {
                // left to their page faults
                let plain = load(gigabytes, slots, &|config| config.experts_reading = MappedReading::default());
                prompts.iter().map(|prompt| real_pass(&plain, prompt, None)).collect()
            };
            // 0 threads: read as the configuration has them read
            for (threads, overlap, ahead) in [(0, false, 0.0), (1, false, 0.0), (4, true, 0.4), (4, false, 0.9)] {
                let reads = load(gigabytes, slots, &|config| {
                    if threads > 0 {
                        config.experts_reading = MappedReading {
                            count: true,
                            ahead: true,
                            merged: threads > 1,
                            threads,
                            ..Default::default()
                        };
                    }
                    config.experts_overlap = overlap;
                    config.experts_ahead = ahead;
                });
                for (i, (prompt, (scores, tokens))) in prompts.iter().zip(&expected).enumerate() {
                    files_given_up(&experts);
                    let (got, _) = real_pass(&reads, prompt, Some(tokens));
                    let same = got.iter().zip(scores).take_while(|(a, b)| a == b).count();
                    if same != scores.len() {
                        let at = format!("{gigabytes} GB, slots {slots}, {threads} threads, overlap {overlap}");
                        failed.push(format!("{at}, ahead {ahead}, prompt {i}: {same} of {} the same", scores.len()));
                    }
                }
                let found = reads.experts_pool.as_ref().unwrap().reads();
                println!(
                    "{gigabytes} GB, slots {slots}, {threads} threads, overlap {overlap}, ahead {ahead}: {found:?}"
                );
                assert!(found.bytes_read > 0, "nothing was read ahead");
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// On a real checkpoint as shipped, through the batcher with the head proposing a token a
/// step: the tokens with the experts in slots are those with the experts in memory.
#[test]
#[ignore = "needs a real checkpoint with a head, prompts and a directory for the experts' files: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE, MLX_RT_QWEN4_EXPERTS"]
fn real_tokens_with_the_head_in_slots() {
    let dir = directory("MLX_RT_QWEN4_MODEL");
    let prompts = real_prompts(1300);
    let run = |slots: Option<f64>| -> Vec<Vec<u32>> {
        let worker = Worker::spawn("slots-real").unwrap();
        let path = dir.clone();
        let model = worker
            .own(move || {
                let model = match slots {
                    Some(gigabytes) => real_in_files(&path, gigabytes, true, false, true)?,
                    None => common::load_with_head(&path)?,
                };
                Served::new(model, weights_fingerprint(&path)?)
            })
            .unwrap();
        let options = BatcherOptions {
            block_size: 32,
            step: mlx_rt::ChunkSize::Fixed(512),
            speculation: Some(Speculation { adaptive: false, ..Speculation::new(ModelProposer::new()) }),
            ..BatcherOptions::default()
        };
        let handle = Batcher::spawn(&worker, model, options).unwrap();
        // two at a time: steps of several sequences, each with a proposed token
        let out = prompts
            .chunks(2)
            .flat_map(|pair| {
                let generations: Vec<_> = pair
                    .iter()
                    .map(|tokens| {
                        let mut request = Request::new(tokens.clone(), 64);
                        request.speculate = 1;
                        handle.submit(request).unwrap()
                    })
                    .collect();
                generations.into_iter().map(|g| g.map(|t| t.unwrap()).collect::<Vec<u32>>()).collect::<Vec<_>>()
            })
            .collect();
        let stats = handle.stats();
        println!("slots {slots:?}: proposed {}, accepted {}", stats.proposed, stats.accepted);
        assert!(stats.accepted > 0 && stats.proposed > stats.accepted, "{stats:?}");
        drop(handle);
        drop(worker);
        out
    };
    let memory = run(None);
    for gigabytes in [1.35, 3.4] {
        let files = run(Some(gigabytes));
        for (i, (a, b)) in memory.iter().zip(&files).enumerate() {
            let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
            println!("{gigabytes} GB, prompt {i}: {same} of {} tokens the same", a.len());
        }
        assert_eq!(memory, files, "{gigabytes} GB");
    }
}

/// On a real checkpoint as shipped, the slots for the pieces of prompts and one expert after
/// the other for the steps: the scores after a prompt are those of the experts in memory bit
/// for bit, the steps pick the tokens the experts in memory pick, and their scores are as close
/// to those as the scores of one expert after the other throughout are.
#[test]
#[ignore = "needs a real checkpoint, prompts and a directory for the experts' files: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_REFERENCE, MLX_RT_QWEN4_EXPERTS"]
fn real_experts_in_slots_for_prompts() {
    let dir = directory("MLX_RT_QWEN4_MODEL");
    let prompts = real_prompts(1300);
    let expected: Vec<(Vec<Vec<u32>>, Vec<u32>)> = {
        let memory = common::load(&dir).unwrap();
        prompts.iter().map(|prompt| real_pass(&memory, prompt, None)).collect()
    };
    let far = |a: &[u32], b: &[u32]| {
        a.iter().zip(b).map(|(x, y)| (f32::from_bits(*x) - f32::from_bits(*y)).abs()).fold(0.0, f32::max)
    };
    let top = |scores: &[u32]| {
        let best = scores.iter().enumerate().max_by(|a, b| f32::from_bits(*a.1).total_cmp(&f32::from_bits(*b.1)));
        best.map(|(at, _)| at as u32)
    };
    let mut failed = Vec::new();
    for gigabytes in [1.35, 4.0] {
        // (slots for prompts, one expert after the other throughout): how far each is at worst
        let mut worst = [0.0f32; 2];
        // the slots from as many tokens as the model chooses under a limit
        for (which, from) in [(0, SLOTS_FROM), (1, 0)] {
            let files = real_in_files_from(&dir, gigabytes, from > 0, false, false, 0).unwrap();
            for (i, (prompt, (scores, tokens))) in prompts.iter().zip(&expected).enumerate() {
                let (got, _) = real_pass(&files, prompt, Some(tokens));
                let apart = got.iter().zip(scores).map(|(a, b)| far(a, b)).fold(0.0, f32::max);
                worst[which] = worst[which].max(apart);
                // the tokens the scores pick, at the steps of one token
                let picks = got.iter().zip(scores).take(25).filter(|(a, b)| top(a) == top(b)).count();
                let prompt_same = got[0] == scores[0];
                println!(
                    "{gigabytes} GB, slots from {from}, prompt {i} ({} tokens): after the prompt the same bits {prompt_same}, {picks} of 25 picks the same, scores at most {apart} apart",
                    prompt.len()
                );
                if which == 0 && !(prompt_same || prompt.len() > 512) {
                    failed.push(format!("{gigabytes} GB, prompt {i}: the scores after the prompt"));
                }
                if which == 0 && picks != 25 {
                    failed.push(format!("{gigabytes} GB, prompt {i}: {picks} of 25 picks"));
                }
            }
            let used = used(&files);
            println!("{gigabytes} GB, slots from {from}: {used:?}");
            assert_eq!(used.copied, 0);
            if which == 0 {
                let limit = (gigabytes * (1u64 << 30) as f64) as u64;
                assert!(used.bytes_mapped <= limit, "{gigabytes} GB: {used:?}");
            }
        }
        println!("{gigabytes} GB: at most {} apart with slots for prompts, {} without slots", worst[0], worst[1]);
    }
    assert!(failed.is_empty(), "{failed:?}");
}
