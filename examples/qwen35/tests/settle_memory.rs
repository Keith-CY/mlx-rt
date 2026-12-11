//! The memory of a step with proposed tokens (speculative decoding) on the small model of the
//! repository: beyond what MLX holds before and after it, a step in which one sequence of eight
//! has proposed tokens takes what a plain decoding step of the eight takes and a few times that
//! sequence's state more (the state it started from, which the settling reads again at the
//! step's end, the state the settling makes, and buffers that the GPU's work holds until it is
//! done); not copies of every sequence's state held to the step's end, sixteen states' bytes.
//!
//! One test in a test program of its own: MLX's counters are the process's.
use mlx_rt::serve::{Batch, BatchSequence, PagedCache};
use mlx_rt::{
    eval_all, load_safetensors, memory, synchronize, Array, Dtype, Error, Parameters, Params, QuantizationConfig,
    Result,
};
use qwen35::model::{Config, Model};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference");
const BLOCK: i32 = 32;
const SEQUENCES: u32 = 8;

fn load(file: &str) -> Result<Model> {
    let (mut arrays, mut metadata) = load_safetensors(format!("{DIR}/{file}"))?;
    arrays.retain(|name, _| !name.starts_with("ref."));
    let config = metadata.remove("config").ok_or_else(|| Error::new("the file has no configuration"))?;
    let params = Params::new(arrays).with_quantization(QuantizationConfig::from_config_json(&config)?);
    let model = Model::new(&Config::from_json(&config)?, &params)?;
    params.finish()?;
    model.eval()?;
    Ok(model)
}

/// A step over `spans` (slot and tokens; a span of more than one token is a decoding sequence's
/// last token and tokens proposed after it, which samples at every token), every sequence at
/// `position`, as the batcher runs it: the tokens picked greedily and, where tokens were proposed,
/// the state settled after the first token of each such span, by a number computed from the
/// picked tokens. Returns the bytes the step took beyond what MLX held before and after it.
fn step(model: &Model, cache: &mut PagedCache, spans: &[(u32, usize)], fresh: bool, position: i32) -> Result<usize> {
    let tables: Vec<Vec<u32>> = (0..SEQUENCES).map(|s| vec![2 * s, 2 * s + 1]).collect();
    let mut batch = Batch::new(BLOCK);
    for (i, &(slot, len)) in spans.iter().enumerate() {
        let tokens: Vec<u32> = (0..len as u32).map(|t| (11 + 7 * slot + 13 * t) % 256).collect();
        batch.push(BatchSequence {
            tokens: &tokens,
            position,
            table: &tables[slot as usize],
            slot,
            fresh,
            sample: true,
            bidirectional: &[],
        })?;
        if len > 1 && !fresh {
            batch.sample_every(i)?;
        }
    }
    synchronize()?;
    let before = memory::active()?;
    memory::reset_peak()?;
    let picked = {
        let mut view = cache.view(&batch)?;
        let logits = model.forward_batch_with_boundaries(&batch, &mut view, None)?;
        let picked = logits.argmax(Some(-1), false)?.astype(Dtype::Int32)?;
        if !fresh && spans.iter().any(|&(_, len)| len > 1) {
            let (mut first, mut row) = (Vec::new(), 0);
            for &(_, len) in spans {
                first.push(row);
                row += len as i32;
            }
            let count = spans.len() as i32;
            let lengths: Vec<i32> = spans.iter().map(|&(_, len)| len as i32).collect();
            let one = picked.take(&Array::from_i32(&first, &[count])?, 0)?.mul(&Array::scalar(0i32)?)?;
            let one = one.add(&Array::scalar(1i32)?)?;
            let proposed = Array::from_i32(&lengths, &[count])?.gt(&Array::scalar(1i32)?)?;
            let stay = mlx_rt::where_(&proposed, &one, &Array::from_i32(&lengths, &[count])?)?;
            model.settle_batch(&batch, &mut view, &stay)?;
        }
        picked
    };
    let mut out = cache.arrays();
    out.push(&picked);
    eval_all(&out)?;
    drop(out);
    drop(picked);
    synchronize()?;
    let (peak, after) = (memory::peak()?, memory::active()?);
    Ok(peak.saturating_sub(before.max(after)))
}

#[test]
fn a_step_with_proposed_tokens_takes_no_copy_of_every_sequences_state() {
    let model = load("tiny_f32.safetensors").unwrap();
    let mut cache = PagedCache::new(model.served_layers(Dtype::Float32), BLOCK, 2 * SEQUENCES, SEQUENCES).unwrap();
    // the state of one sequence over the model's gated delta layers
    let state = cache.bytes_per_slot();
    let plain: Vec<(u32, usize)> = (0..SEQUENCES).map(|slot| (slot, 1)).collect();
    // the eight prompts, then a plain step for every layout, as the batcher runs one between
    let prompts: Vec<(u32, usize)> = (0..SEQUENCES).map(|slot| (slot, 16)).collect();
    step(&model, &mut cache, &prompts, true, 0).unwrap();
    let mut measure = |spans: &[(u32, usize)]| -> usize {
        // the second time, after a plain step each time
        let mut took = 0;
        for _ in 0..2 {
            step(&model, &mut cache, &plain, false, 16).unwrap();
            took = step(&model, &mut cache, spans, false, 16).unwrap();
        }
        took
    };
    // plain steps, also one whose rows come in another order than the step before's
    let moved: Vec<(u32, usize)> = (1..SEQUENCES).chain([0]).map(|slot| (slot, 1)).collect();
    let plain_took = measure(&plain).max(measure(&moved));
    // one sequence with 4 proposed tokens, its row after the others' as the batcher lays it out
    let mut one = moved.clone();
    one[SEQUENCES as usize - 1].1 = 5;
    let one_took = measure(&one);
    // seven with 2 proposed tokens each, for the record: twice their state and more
    let seven: Vec<(u32, usize)> = (0..SEQUENCES).map(|slot| (slot, if slot == 0 { 1 } else { 3 })).collect();
    let seven_took = measure(&seven);
    eprintln!(
        "state of a sequence {state} bytes; beyond what is held before and after: plain step {plain_took}, \
         one with proposed tokens {one_took}, seven {seven_took}"
    );
    // the state of the eight held to the step's end once in the memory the step started from and
    // once in the state joined before the settling would be sixteen states' bytes more; half of
    // that is the bound (measured on an Apple M3 Ultra: 2 to 6 states' bytes with the settling
    // reading its own copies, 19 before)
    assert!(one_took < plain_took + 8 * state, "one with proposed tokens took {one_took}: {}", plain_took + 8 * state);
}
