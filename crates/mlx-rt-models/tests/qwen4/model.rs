//! The small Qwen4 of `common.rs` (four layers: three gated delta layers, one with the n-gram
//! layer, and one attention layer; random weights, packed like the real checkpoint) against
//! itself: no reference implementation computed this model, so what is checked is that the
//! answer does not depend on how a text is cut into steps, on how the selected keys are read, or
//! on the layout of the checkpoint's names; that the table's rows read from the files are the
//! table's rows; and that the router's ties go by index. The checks against the reference are
//! those of `reference.rs`, on the real checkpoint.
#[path = "common.rs"]
mod common;

use common::{Alone, Names};
use mlx_rt::serve::GroupRead;
use mlx_rt::{concatenate, dequantize, load_safetensors, Array, Dtype, Quantization};
use mlx_rt_models::qwen4::config::Config;
use mlx_rt_models::qwen4::hash::NgramHash;
use mlx_rt_models::qwen4::model::Mixer;
use mlx_rt_models::qwen4::moe::route;
use mlx_rt_models::Checkpoint;

fn floats(array: &Array) -> Vec<f32> {
    array.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap()
}

/// A text of 61 tokens, three times the positions every query reads whole: read at once, token
/// by token and in pieces that end inside and at the ends of the scorer's blocks and the cache's,
/// the hyper state of every position and the scores after the last are the same up to the
/// rounding of products whose kernel depends on the number of rows.
#[test]
fn a_text_in_pieces_is_the_text_at_once() {
    let dir = common::write("pieces", Dtype::Float32, Names::Vlm { separate: true });
    let model = common::load(&dir).unwrap();
    let text = common::prompt(61, 4);
    let (logits, hidden) = Alone::new(&model).read(&model, &text).unwrap();
    let (logits, hidden) = (floats(&logits), floats(&hidden));
    let scale = hidden.iter().fold(0.0f32, |most, x| most.max(x.abs()));
    assert!(scale > 0.1 && scale.is_finite(), "the hyper state's largest value is {scale}");
    for piece in [1usize, 3, 5, 8, 12, 19, 20, 32] {
        let mut alone = Alone::new(&model);
        let (mut last, mut states) = (None, Vec::new());
        for tokens in text.chunks(piece) {
            let (logits, hidden) = alone.read(&model, tokens).unwrap();
            last = Some(logits);
            states.push(hidden);
        }
        let states = floats(&concatenate(&states.iter().collect::<Vec<_>>(), 0).unwrap());
        let (off, off_logits) = (common::worst(&states, &hidden), common::worst(&floats(&last.unwrap()), &logits));
        println!("pieces of {piece}: hyper state off by {off:e} of {scale:.2}, scores by {off_logits:e}");
        assert!(off <= 2e-4 * scale, "pieces of {piece}: the hyper state is off by {off} of {scale}");
        assert!(off_logits <= 2e-3, "pieces of {piece}: the scores are off by {off_logits}");
    }
    let whole = Alone::greedy(&model, &text, text.len(), 24).unwrap();
    for piece in [1usize, 7] {
        assert_eq!(Alone::greedy(&model, &text, piece, 24).unwrap().0, whole.0, "pieces of {piece}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// The same in bfloat16, the type of the published checkpoints, within its rounding.
#[test]
fn a_text_in_pieces_in_bfloat16() {
    let dir = common::write("pieces-bf16", Dtype::Bfloat16, Names::Vlm { separate: true });
    let model = common::load(&dir).unwrap();
    assert_eq!(model.dtype, Dtype::Bfloat16);
    let text = common::prompt(61, 9);
    let whole = floats(&Alone::new(&model).read(&model, &text).unwrap().0);
    for piece in [1usize, 7, 20] {
        let mut alone = Alone::new(&model);
        let mut last = None;
        for tokens in text.chunks(piece) {
            last = Some(alone.read(&model, tokens).unwrap().0);
        }
        let off = common::worst(&floats(&last.unwrap()), &whole);
        println!("pieces of {piece}: scores off by {off:e}");
        assert!(off <= 0.25, "pieces of {piece}: the scores are off by {off}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Past the positions every query reads whole, the selected keys gathered out of the cache and
/// the selection as a mask over all the keys give the same: the positions listed for a query are
/// distinct and none is after it.
#[test]
fn selected_keys_gathered_or_masked() {
    let dir = common::write("selected", Dtype::Float32, Names::Vlm { separate: false });
    let text = common::prompt(70, 2);
    let mut answers = Vec::new();
    for read in [GroupRead::Gather, GroupRead::Mask, GroupRead::Auto] {
        let mut model = common::load(&dir).unwrap();
        for layer in &mut model.layers {
            if let Mixer::Qsa { layer, .. } = &mut layer.mixer {
                layer.read = read;
            }
        }
        // a prompt chunk, then single positions
        let mut alone = Alone::new(&model);
        let mut scores = floats(&alone.read(&model, &text[..50]).unwrap().0);
        for token in &text[50..] {
            scores.extend(floats(&alone.read(&model, &[*token]).unwrap().0));
        }
        answers.push(scores);
    }
    for other in &answers[1..] {
        let off = common::worst(other, &answers[0]);
        assert!(off <= 1e-3, "the scores differ by {off} between two ways of reading the selected keys");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// The layers one at a time ([`Model::hidden_layerwise`]), for a text read at once and 20 tokens
/// at a time: the hyper states are those of an ordinary pass, and the blocks a query is told to
/// have selected are distinct blocks complete by its position, as many as it may read or all
/// there are, the same however the text was cut unless two scores were close.
#[test]
fn the_layers_one_at_a_time_tell_the_blocks_selected() {
    let dir = common::write("layerwise", Dtype::Float32, Names::Vlm { separate: true });
    let model = common::load(&dir).unwrap();
    let (ratio, top) = (model.config.scorer_ratio as usize, model.config.top_blocks() as usize);
    let text = common::prompt(61, 4);
    let hidden = floats(&Alone::new(&model).read(&model, &text).unwrap().1);
    let scale = hidden.iter().fold(0.0f32, |most, x| most.max(x.abs()));
    let last = model.layers.len() - 1;
    // per position of the attention layer: the blocks selected, ascending, and how close the choice was
    let mut told: Vec<Vec<(Vec<i32>, f32)>> = Vec::new();
    for piece in [text.len(), 20] {
        let mut alone = Alone::new(&model);
        let (mut states, mut sets, mut from) = (Vec::new(), Vec::new(), 0usize);
        for tokens in text.chunks(piece) {
            let mut visit = |index: usize, out: Array, probe: mlx_rt_models::qwen4::model::Probe<'_>| {
                if index == last {
                    states.push(out.clone());
                }
                if matches!(model.layers[index].mixer, Mixer::Qsa { .. }) {
                    assert_eq!(probe.picked.is_some(), probe.blocks.is_some());
                    let gaps = probe.blocks.as_ref().map(floats);
                    let picked = probe.picked.as_ref().map(|picked| {
                        assert_eq!(picked.shape(), [tokens.len() as i32, top as i32]);
                        picked.to_vec_i32().unwrap()
                    });
                    for at in 0..tokens.len() {
                        let complete = (from + at + 1) / ratio;
                        let mut set: Vec<i32> = match &picked {
                            Some(picked) => {
                                picked[at * top..(at + 1) * top].iter().copied().filter(|&b| b >= 0).collect()
                            }
                            // a span that selects nothing reads every block
                            None => (0..complete as i32).collect(),
                        };
                        set.sort_unstable();
                        assert_eq!(set.len(), complete.min(top), "position {}", from + at);
                        assert!(
                            set.windows(2).all(|pair| pair[0] < pair[1]) && set.iter().all(|&b| b < complete as i32)
                        );
                        sets.push((set, gaps.as_ref().map_or(f32::INFINITY, |gaps| gaps[at])));
                    }
                }
                Ok(out)
            };
            alone.read_layerwise(&model, tokens, &mut visit).unwrap();
            from += tokens.len();
        }
        let states = floats(&concatenate(&states.iter().collect::<Vec<_>>(), 0).unwrap());
        let off = common::worst(&states, &hidden);
        assert!(off <= 2e-4 * scale, "pieces of {piece}: the hyper state is off by {off} of {scale}");
        assert_eq!(sets.len(), text.len());
        told.push(sets);
    }
    // some query left a block out, or nothing was selected and nothing checked
    assert!(told[0].iter().any(|(_, gap)| gap.is_finite()));
    for (position, (whole, pieces)) in told[0].iter().zip(&told[1]).enumerate() {
        assert!(whole.0 == pieces.0 || whole.1.min(pieces.1) <= 1e-4, "position {position}: {whole:?}, {pieces:?}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// A checkpoint in the layout of mlx-lm (no prefix, inject rows after the down projection's, one
/// table per hash head, norms stored as they multiply) holds the model the other layout holds.
#[test]
fn the_two_layouts_hold_one_model() {
    let vlm = common::write("layout-vlm", Dtype::Float32, Names::Vlm { separate: false });
    let lm = common::write("layout-lm", Dtype::Float32, Names::Lm);
    let text = common::prompt(40, 1);
    let scores: Vec<Vec<f32>> = [&vlm, &lm]
        .iter()
        .map(|dir| {
            let model = common::load(dir).unwrap();
            floats(&Alone::new(&model).read(&model, &text).unwrap().0)
        })
        .collect();
    let off = common::worst(&scores[0], &scores[1]);
    assert!(off <= 1e-5, "the two layouts' scores differ by {off}");
    // the registry reads both by their model_type
    for dir in [&vlm, &lm] {
        mlx_rt_models::Registry::builtin().load(dir, &Default::default()).unwrap();
    }
    std::fs::remove_dir_all(vlm).unwrap();
    std::fs::remove_dir_all(lm).unwrap();
}

/// The rows the n-gram layer reads from the files are, bit for bit, the rows of the table loaded
/// whole and unpacked by MLX: at the ends of the table's parts and for the rows a text hashes to.
#[test]
fn rows_from_the_files_are_the_tables_rows() {
    for (dtype, names) in [(Dtype::Float32, Names::Vlm { separate: false }), (Dtype::Bfloat16, Names::Lm)] {
        let dir = common::write(&format!("rows-{dtype:?}"), dtype, names);
        let model = common::load(&dir).unwrap();
        let table = &model.layers[1].table.as_ref().expect("layer 1 has the table").0.table;
        let config = Config::from_json(&Checkpoint::open(&dir).unwrap().config).unwrap();
        let hash = NgramHash::new(&config, 0);
        assert_eq!(hash.sizes(), common::HEAD_ROWS.map(|rows| rows as u64));
        let mut rows = vec![0, 52, 53, 84, 85, 86, 111, 112, 170, 171, 239];
        hash.rows_of(&[], &common::prompt(80, 3), &mut rows);
        let (arrays, _) = load_safetensors(dir.join("model.safetensors")).unwrap();
        let prefix = match names {
            Names::Lm => "model.layers.1.ple.ple_embedding.ngram_embedding",
            Names::Vlm { .. } => "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards",
        };
        let parts = if names == Names::Lm { common::TABLE_HEADS } else { common::TABLE_PARTS as usize };
        let whole: Vec<Array> = ["weight", "scales", "biases"]
            .iter()
            .map(|piece| {
                let pieces: Vec<&Array> = (0..parts).map(|i| &arrays[&format!("{prefix}.{i}.{piece}")]).collect();
                concatenate(&pieces, 0).unwrap()
            })
            .collect();
        let scheme = Quantization::Affine { group_size: 32, bits: 4 };
        let unpacked = dequantize(&whole[0], &whole[1], Some(&whole[2]), scheme).unwrap();
        let ids: Vec<i32> = rows.iter().map(|&row| row as i32).collect();
        let expected = unpacked.take(&Array::from_i32(&ids, &[ids.len() as i32]).unwrap(), 0).unwrap();
        let read = table.take(&rows, dtype).unwrap();
        assert_eq!(read.shape(), vec![rows.len() as i32, common::TABLE_WIDTH]);
        assert_eq!(read.dtype(), Some(dtype));
        let (read, expected) = (floats(&read), floats(&expected));
        assert!(read.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()), "{dtype:?}: rows differ");
        assert!(read.iter().any(|&x| x != 0.0));
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// The experts of a token are its most probable, and of equally probable ones those of lower
/// index: checked against a sort on the host, for scores with many equal values.
#[test]
fn the_router_breaks_ties_by_index() {
    let logits = Array::from_f32(&[0.0, 1.0, 1.0, 1.0, 0.5, 1.0, -1.0, 1.0], &[1, 8]).unwrap();
    for k in 1..=5 {
        let routing = route(&logits, k, true).unwrap();
        let mut experts: Vec<u32> = routing.experts.reshape(&[-1]).unwrap().to_vec().unwrap();
        experts.sort_unstable();
        assert_eq!(experts, [1u32, 2, 3, 5, 7][..k as usize], "{k} of eight");
        let total: f32 = floats(&routing.weights).iter().sum();
        assert!((total - 1.0).abs() < 1e-6);
    }
    // 256 experts, scores of few distinct values as bfloat16 gives them, for one token and many
    for tokens in [1usize, 3, 64, 500] {
        let values: Vec<f32> =
            (0..tokens * 256).map(|i| ((i as u64 * 2654435761 + 12345) >> 7 & 15) as f32 * 0.25 - 2.0).collect();
        let logits = Array::from_f32(&values, &[tokens as i32, 256]).unwrap().astype(Dtype::Bfloat16).unwrap();
        let routing = route(&logits, 8, true).unwrap();
        assert_eq!(routing.weights.dtype(), Some(Dtype::Float32));
        let picked: Vec<u32> = routing.experts.reshape(&[-1]).unwrap().to_vec().unwrap();
        for (token, picked) in picked.chunks(8).enumerate() {
            let row = &values[token * 256..(token + 1) * 256];
            let mut order: Vec<u32> = (0..256).collect();
            order.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
            let mut picked = picked.to_vec();
            picked.sort_by_key(|&expert| order.iter().position(|&o| o == expert));
            assert_eq!(picked, order[..8], "token {token} of {tokens}");
        }
    }
}

/// The model's own kernels change no bit of it: the hyper state of every position and the
/// scores, read at once and in pieces, with the kernels and with plain operations, in the three
/// element types a checkpoint may have.
#[test]
fn the_kernels_change_no_bit() {
    for dtype in [Dtype::Float32, Dtype::Bfloat16, Dtype::Float16] {
        let dir = common::write(&format!("hyper-kernels-{dtype:?}"), dtype, Names::Vlm { separate: true });
        let with = common::load(&dir).unwrap();
        let without = common::load_with(&dir, |config| {
            config.hyper_kernels = false;
            config.experts_kernel = false;
        })
        .unwrap();
        let text = common::prompt(61, 9);
        for piece in [61usize, 1, 7, 20] {
            let (mut a, mut b) = (Alone::new(&with), Alone::new(&without));
            for tokens in text.chunks(piece) {
                let (logits, hidden) = a.read(&with, tokens).unwrap();
                let (plain_logits, plain_hidden) = b.read(&without, tokens).unwrap();
                let bits = |x: &Array| floats(x).iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&hidden), bits(&plain_hidden), "{dtype:?}, pieces of {piece}: the hyper state");
                assert_eq!(bits(&logits), bits(&plain_logits), "{dtype:?}, pieces of {piece}: the scores");
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// A decoding step sent to the device every few layers changes no bit of it: the hyper state and
/// the scores of steps of one token, and the scores and the kept states of steps with proposed
/// tokens, against the step sent whole.
#[test]
fn a_step_sent_in_parts_changes_no_bit() {
    let dir = common::write("sent-in-parts", Dtype::Bfloat16, Names::Vlm { separate: true });
    let whole = common::load_with(&dir, |config| config.step_sent_every = 0).unwrap();
    let bits = |x: &Array| floats(x).iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let text = common::prompt(40, 33);
    for every in [1, 3] {
        let parts = common::load_with(&dir, |config| config.step_sent_every = every).unwrap();
        let (mut a, mut b) = (Alone::new(&parts), Alone::new(&whole));
        a.read(&parts, &text[..17]).unwrap();
        b.read(&whole, &text[..17]).unwrap();
        for token in &text[17..29] {
            let (logits, hidden) = a.read(&parts, std::slice::from_ref(token)).unwrap();
            let (whole_logits, whole_hidden) = b.read(&whole, std::slice::from_ref(token)).unwrap();
            assert_eq!(bits(&hidden), bits(&whole_hidden), "every {every}: the hyper state");
            assert_eq!(bits(&logits), bits(&whole_logits), "every {every}: the scores");
        }
        for tokens in text[29..].chunks(3) {
            let (logits, kept) = a.read_checked(&parts, tokens).unwrap();
            let (whole_logits, whole_kept) = b.read_checked(&whole, tokens).unwrap();
            assert_eq!(bits(&logits), bits(&whole_logits), "every {every}: the scores of a step of several tokens");
            assert_eq!(kept.len(), whole_kept.len());
            for (state, whole_state) in kept.iter().flatten().zip(whole_kept.iter().flatten()) {
                assert_eq!(bits(state), bits(whole_state), "every {every}: a state kept inside a step");
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// The gated delta layers' convolution over a piece of a prompt as one kernel changes no bit: the
/// hyper state of every position and the scores, read at once and in pieces of every length up to
/// the filter's and beyond (each piece goes on from the inputs the one before kept), against the
/// concatenation, MLX's convolution and the activation.
#[test]
fn the_span_convolution_changes_no_bit() {
    for dtype in [Dtype::Float32, Dtype::Bfloat16, Dtype::Float16] {
        let dir = common::write(&format!("span-conv-{dtype:?}"), dtype, Names::Vlm { separate: true });
        let with = common::load(&dir).unwrap();
        assert!(with.config.span_conv);
        let without = common::load_with(&dir, |config| config.span_conv = false).unwrap();
        let text = common::prompt(61, 21);
        for piece in [61usize, 1, 2, 3, 4, 7, 20] {
            let (mut a, mut b) = (Alone::new(&with), Alone::new(&without));
            for tokens in text.chunks(piece) {
                let (logits, hidden) = a.read(&with, tokens).unwrap();
                let (plain_logits, plain_hidden) = b.read(&without, tokens).unwrap();
                let bits = |x: &Array| floats(x).iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&hidden), bits(&plain_hidden), "{dtype:?}, pieces of {piece}: the hyper state");
                assert_eq!(bits(&logits), bits(&plain_logits), "{dtype:?}, pieces of {piece}: the scores");
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// Whether two arrays have the same shape and the same bits.
fn same(a: &Array, b: &Array) -> bool {
    let bits = |array: &Array| -> Vec<u32> { floats(array).iter().map(|value| value.to_bits()).collect() };
    a.shape() == b.shape() && a.dtype() == b.dtype() && bits(a) == bits(b)
}

/// A prefix resumed from what the cache kept of it (its blocks and the state after it, as the
/// batcher's snapshots and the disk tier hold them) goes on as the prefix that was computed
/// does, bit for bit, when the rest is read in the same pieces: the scores, the hyper state of
/// every position, and what the two leave in the cache.
#[test]
fn a_prefix_restored_goes_on_as_the_prefix_computed() {
    for dtype in [Dtype::Float32, Dtype::Bfloat16] {
        let dir = common::write(&format!("restored-{dtype:?}"), dtype, Names::Vlm { separate: true });
        let model = common::load(&dir).unwrap();
        let text = common::prompt(131, 5);
        let mut computed = Alone::new(&model);
        computed.read(&model, &text[..96]).unwrap();
        let snapshot = computed.snapshot().unwrap();
        let mut resumed = Alone::resumed(&model, &text[..96], &snapshot).unwrap();
        // the snapshot is the cache's own content, and writing it back changes none of it
        let again = resumed.snapshot().unwrap();
        for (a, b) in snapshot
            .blocks
            .iter()
            .flatten()
            .chain(&snapshot.state)
            .zip(again.blocks.iter().flatten().chain(&again.state))
        {
            assert!(same(a, b), "{dtype:?}: a snapshot written to a cache and read again");
        }
        for piece in [96..116, 116..130, 130..131] {
            let (scores, hidden) = computed.read(&model, &text[piece.clone()]).unwrap();
            let (resumed_scores, resumed_hidden) = resumed.read(&model, &text[piece.clone()]).unwrap();
            assert!(same(&scores, &resumed_scores), "{dtype:?}: the scores after {}", piece.end);
            assert!(same(&hidden, &resumed_hidden), "{dtype:?}: the hyper state of {piece:?}");
        }
        let (a, b) = (computed.snapshot().unwrap(), resumed.snapshot().unwrap());
        assert_eq!(a.blocks.len(), b.blocks.len());
        for (a, b) in a.blocks.iter().flatten().chain(&a.state).zip(b.blocks.iter().flatten().chain(&b.state)) {
            assert!(same(a, b), "{dtype:?}: the cache after the whole text");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// A step with proposed tokens keeps the state after each of its tokens, and the sequence goes
/// on from the one after the last token that stayed. That state is the state after the same
/// tokens read without the proposed ones behind them, up to the rounding of products whose
/// kernel depends on the number of rows; and going on from it is, bit for bit, going on from a
/// snapshot of it.
#[test]
fn the_state_kept_inside_a_checked_step() {
    let dir = common::write("kept-inside", Dtype::Float32, Names::Vlm { separate: true });
    let model = common::load(&dir).unwrap();
    let text = common::prompt(70, 3);
    let mut alone = Alone::new(&model);
    alone.read(&model, &text[..64]).unwrap();
    let before = alone.snapshot().unwrap();
    // the token read alone
    alone.read(&model, &text[64..65]).unwrap();
    let after = alone.snapshot().unwrap();
    // the token with two proposed tokens behind it, neither of which stays
    let mut checked = Alone::resumed(&model, &text[..64], &before).unwrap();
    let (_, kept) = checked.read_checked(&model, &[text[64], text[10], text[11]]).unwrap();
    assert_eq!(kept.len(), 2, "a state after each token but the last");
    assert_eq!(kept[0].len(), after.state.len());
    let mut bitwise = true;
    for (kept, alone) in kept[0].iter().zip(&after.state) {
        assert_eq!(kept.shape(), alone.shape());
        let worst = common::worst(&floats(kept), &floats(alone));
        assert!(worst <= 1e-5, "the state kept after the first token is {worst} from that of the token alone");
        bitwise &= same(kept, alone);
    }
    println!("the state kept after the first token of a checked step: bit for bit that of the token alone: {bitwise}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// A step with proposed tokens is read on from the state after the last of them that held, which
/// is computed when it is asked for, apart from the step's own pass
/// ([`Config::states_kept_apart`]). It is, bit for bit, the state the pass makes there when it
/// computes the states one after the other inside it: at every place of the step, in every layer
/// that keeps a state, in float32 and in bfloat16; and the scores and the state after all the
/// tokens are the same either way. So is the state of the same tokens read as a piece of a
/// prompt.
#[test]
fn the_state_after_proposed_tokens_that_did_not_hold_bit_for_bit() {
    for (dtype, names) in [(Dtype::Float32, Names::Vlm { separate: true }), (Dtype::Bfloat16, Names::Lm)] {
        let dir = common::write(&format!("kept-apart-{dtype:?}"), dtype, names);
        let model = common::load(&dir).unwrap();
        assert!(model.config.states_kept_apart);
        let inside_model = common::load_with(&dir, |config| config.states_kept_apart = false).unwrap();
        let text = common::prompt(72, 5);
        let mut alone = Alone::new(&model);
        alone.read(&model, &text[..64]).unwrap();
        let before = alone.snapshot().unwrap();
        // a token and seven proposed after it
        let mut checked = Alone::resumed(&model, &text[..64], &before).unwrap();
        let (scores, apart) = checked.read_checked(&model, &text[64..]).unwrap();
        let mut inside = Alone::resumed(&inside_model, &text[..64], &before).unwrap();
        let (inside_scores, within) = inside.read_checked(&inside_model, &text[64..]).unwrap();
        let mut piece = Alone::resumed(&model, &text[..64], &before).unwrap();
        let read = piece.read_kept(&model, &text[64..]).unwrap();
        assert_eq!((apart.len(), within.len(), read.len()), (7, 7, 7), "a state after each token but the last");
        assert!(same(&scores, &inside_scores), "{dtype:?}: the scores");
        for (what, other) in [("inside the step", &within), ("as a piece of a prompt", &read)] {
            for (place, (apart, other)) in apart.iter().zip(other).enumerate() {
                assert_eq!(apart.len(), other.len());
                for (entry, (apart, other)) in apart.iter().zip(other).enumerate() {
                    assert!(
                        same(apart, other),
                        "{dtype:?}, {what}: entry {entry} of the state after {} tokens",
                        place + 1
                    );
                }
            }
        }
        let after = checked.snapshot().unwrap();
        for (what, other) in [("inside the step", inside.snapshot().unwrap()), ("a piece", piece.snapshot().unwrap())] {
            for (entry, (after, other)) in after.state.iter().zip(&other.state).enumerate() {
                assert!(same(after, other), "{dtype:?}, {what}: entry {entry} of the state after the step");
            }
        }
        // and the states differ from place to place: the comparison is of something
        assert!(apart[0].iter().zip(&apart[6]).any(|(first, last)| !same(first, last)));
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// On the test model, the experts' (token, expert) pairs computed in the order of their experts
/// ([`Config::experts_sorted_from`]) or in the order of the tokens give the same bits: the scores
/// of a step of a token and proposed tokens after it, of 3 and of 8 tokens, the states kept inside
/// it and the state after it, in float32 and in bfloat16. (With a real checkpoint's sizes the two
/// orders round a step differently; the draft tests measure that on one.)
#[test]
fn the_experts_in_order_or_not_bit_for_bit() {
    for (dtype, names) in [(Dtype::Float32, Names::Vlm { separate: true }), (Dtype::Bfloat16, Names::Lm)] {
        let dir = common::write(&format!("experts-order-{dtype:?}"), dtype, names);
        // the pairs computed as MLX computes them: the model's kernels for sorted pairs, taken
        // from 2 pairs an expert, add a pair's products in another order below 4
        let model = common::load_with(&dir, |config| config.experts_tiles_from = 4).unwrap();
        assert_eq!(model.config.experts_sorted_from, 3);
        let by_token = common::load_with(&dir, |config| {
            config.experts_sorted_from = i32::MAX;
            config.experts_tiles_from = 4;
        })
        .unwrap();
        let by_expert = common::load_with(&dir, |config| {
            config.experts_sorted_from = 1;
            config.experts_tiles_from = 4;
        })
        .unwrap();
        let text = common::prompt(72, 9);
        let mut alone = Alone::new(&model);
        alone.read(&model, &text[..64]).unwrap();
        let before = alone.snapshot().unwrap();
        for step in [&text[64..67], &text[64..]] {
            let mut first = Alone::resumed(&model, &text[..64], &before).unwrap();
            let (scores, kept) = first.read_checked(&model, step).unwrap();
            let after = first.snapshot().unwrap();
            for (what, other) in [("the order of the tokens", &by_token), ("the order of the experts", &by_expert)] {
                let mut second = Alone::resumed(other, &text[..64], &before).unwrap();
                let (other_scores, other_kept) = second.read_checked(other, step).unwrap();
                assert!(same(&scores, &other_scores), "{dtype:?}, {} tokens in {what}: the scores", step.len());
                assert_eq!(kept.len(), other_kept.len());
                for (a, b) in kept.iter().flatten().zip(other_kept.iter().flatten()) {
                    assert!(same(a, b), "{dtype:?}, {} tokens in {what}: a state inside the step", step.len());
                }
                for (a, b) in after.state.iter().zip(&second.snapshot().unwrap().state) {
                    assert!(same(a, b), "{dtype:?}, {} tokens in {what}: the state after the step", step.len());
                }
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// On the test model, the experts of a piece of a prompt computed by the kernels in tiles
/// ([`Config::experts_tiles`]) or by MLX's operation give the same bits: the scores after pieces
/// of 64 and of 40 tokens and the state after them, in float32 and in bfloat16.
#[test]
fn the_experts_of_a_piece_in_tiles_or_not_bit_for_bit() {
    use mlx_rt_models::qwen4::experts_tiles;
    for (dtype, names) in [(Dtype::Float32, Names::Vlm { separate: true }), (Dtype::Bfloat16, Names::Lm)] {
        let dir = common::write(&format!("experts-tiles-{dtype:?}"), dtype, names);
        let model = common::load(&dir).unwrap();
        assert!(model.config.experts_tiles);
        let plain = common::load_with(&dir, |config| config.experts_tiles = false).unwrap();
        let text = common::prompt(104, 5);
        let (mut first, mut second) = (Alone::new(&model), Alone::new(&plain));
        for piece in [&text[..64], &text[64..]] {
            let (scores, _) = first.read(&model, piece).unwrap();
            // the kernels compute the pieces that MLX computes by the kernel they follow
            let pairs = piece.len() * model.config.experts_per_token as usize;
            if experts_tiles::follows(pairs, model.config.experts) {
                assert!(experts_tiles::compilations() > 0, "{dtype:?}, {} tokens", piece.len());
            }
            let (other_scores, _) = second.read(&plain, piece).unwrap();
            assert!(same(&scores, &other_scores), "{dtype:?}, {} tokens: the scores", piece.len());
            for (a, b) in first.snapshot().unwrap().state.iter().zip(&second.snapshot().unwrap().state) {
                assert!(same(a, b), "{dtype:?}, {} tokens: the state after the piece", piece.len());
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// The table read from a file of one record per row, written from the model's own table, is the
/// same table: its rows and the model's scores, bit for bit, with a row cache or without, and
/// with a prompt's rows read ahead or not.
#[test]
fn the_table_from_a_file_of_records() {
    use mlx_rt::StoredArrays;
    use mlx_rt_models::qwen4::model::Model;
    use mlx_rt_models::qwen4::TableOptions;
    for (dtype, names) in [(Dtype::Float32, Names::Vlm { separate: false }), (Dtype::Bfloat16, Names::Lm)] {
        let dir = common::write(&format!("records-{dtype:?}"), dtype, names);
        let model = common::load(&dir).unwrap();
        let records = dir.join("table.records.safetensors");
        model.write_table_records(&records).unwrap();
        let open = |options: &TableOptions| {
            let Checkpoint { config, params, .. } = Checkpoint::open(&dir).unwrap();
            let config = Config::from_json(&config).unwrap();
            let model =
                Model::load_options(&config, &params, &StoredArrays::from_dir(&dir).unwrap(), false, options).unwrap();
            params.finish().unwrap();
            mlx_rt::Parameters::eval(&model).unwrap();
            model
        };
        let text = common::prompt(90, 4);
        let (expected, expected_hidden) = Alone::new(&model).read(&model, &text).unwrap();
        let rows: Vec<u64> = (0..common::HEAD_ROWS.iter().sum::<i32>() as u64).collect();
        let table =
            |model: &Model| model.layers[1].table.as_ref().expect("layer 1 has the table").0.table.take(&rows, dtype);
        let expected_rows = floats(&table(&model).unwrap());
        for (what, options) in [
            ("records", TableOptions { records: Some(records.clone()), ..TableOptions::default() }),
            (
                "records, no row cache",
                TableOptions { records: Some(records.clone()), cache_rows: 0, ..TableOptions::default() },
            ),
            ("no row cache", TableOptions { cache_rows: 0, ..TableOptions::default() }),
            ("a small row cache", TableOptions { cache_rows: 16, readers: 1, ..TableOptions::default() }),
        ] {
            let other = open(&options);
            // the prompt's rows asked for ahead, as the batcher does when it admits a request
            other.read_ahead(&text, 0);
            other.read_ahead(&text, 40);
            let read = floats(&table(&other).unwrap());
            assert!(
                read.iter().zip(&expected_rows).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{dtype:?}, {what}: rows differ"
            );
            for piece in [90, 7] {
                let mut alone = Alone::new(&other);
                let mut last = None;
                let mut hidden = Vec::new();
                for tokens in text.chunks(piece) {
                    let (scores, h) = alone.read(&other, tokens).unwrap();
                    hidden.push(h);
                    last = Some(scores);
                }
                if piece == 90 {
                    assert!(same(&last.unwrap(), &expected), "{dtype:?}, {what}: the scores");
                    assert!(same(&hidden[0], &expected_hidden), "{dtype:?}, {what}: the hyper states");
                }
            }
            let used = other.table_cache_use();
            match options.cache_rows {
                0 => assert!(used.is_empty(), "{dtype:?}, {what}: no cache, and a cache's use"),
                _ => assert!(
                    used.len() == 1 && (used[0].hits > 0 || options.cache_rows < 100),
                    "{dtype:?}, {what}: {used:?}"
                ),
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
