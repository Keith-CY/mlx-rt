//! Attention over selected positions (`CacheView::attend_selected`) against dense attention under
//! the mask the selection stands for, and rows kept in the blocks beside the keys and values
//! (`LayerCache::Rows`): written, read back, and moved with their blocks.
use mlx_rt::random::{key, normal};
use mlx_rt::serve::{Attend, Batch, BatchSequence, LayerCache, PagedCache, Selected, SelectedRead};
use mlx_rt::{concatenate, dequantize, quantize, where_, Array, Dtype, Quantization};

fn random(shape: &[i32], seed: u64) -> Array {
    normal(shape, Dtype::Float32, 0.0, 1.0, Some(&key(seed).unwrap())).unwrap()
}

fn worst(got: &Array, expected: &Array) -> f32 {
    let got = got.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    let expected = expected.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    assert_eq!(got.len(), expected.len());
    got.iter()
        .zip(&expected)
        .map(|(a, b)| if a.is_nan() || b.is_nan() { f32::INFINITY } else { (a - b).abs() })
        .fold(0.0, f32::max)
}

/// Attention of one query, `[heads, dim]`, over the keys and values of its sequence,
/// `[kv_heads, n, dim]`, where `allowed` says so, written out in float32 on the plainest
/// operations.
fn reference(query: &Array, keys: &Array, values: &Array, allowed: &[bool], scale: f32) -> Array {
    let (heads, dim) = (query.shape()[0], query.shape()[1]);
    let (kv_heads, count) = (keys.shape()[0], keys.shape()[1]);
    let groups = heads / kv_heads;
    let query = query.astype(Dtype::Float32).unwrap().reshape(&[kv_heads, groups, 1, dim]).unwrap();
    let keys = keys.astype(Dtype::Float32).unwrap().reshape(&[kv_heads, 1, count, dim]).unwrap();
    let values = values.astype(Dtype::Float32).unwrap().reshape(&[kv_heads, 1, count, dim]).unwrap();
    let scores = query.mul_scalar(scale).unwrap().matmul(&keys.transpose_axes(&[0, 1, 3, 2]).unwrap()).unwrap();
    let flags: Vec<f32> = (0..count as usize).map(|k| if allowed[k] { 1.0 } else { 0.0 }).collect();
    let flags = Array::from_f32(&flags, &[count]).unwrap().gt(&Array::scalar(0.5f32).unwrap()).unwrap();
    let scores = where_(&flags, &scores, &Array::scalar(f32::NEG_INFINITY).unwrap()).unwrap();
    scores.softmax_precise(-1).unwrap().matmul(&values).unwrap().reshape(&[heads, dim]).unwrap()
}

/// A sequence of numbers that looks random and is the same on every run.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: i32) -> i32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as i32
    }
}

/// What the token at `position` reads, in a row of `width` entries: every position up to its own
/// when they fit, else its own and others picked by the dice, in no order, the padding of short
/// rows in front or behind.
fn pick(position: i32, width: i32, dice: &mut Dice) -> Vec<i32> {
    let mut row: Vec<i32> = Vec::new();
    if position < width {
        row.extend(0..=position);
    } else {
        row.push(position);
        while (row.len() as i32) < width {
            let other = dice.below(position);
            if !row.contains(&other) {
                row.push(other);
            }
        }
    }
    // shuffled
    for i in (1..row.len()).rev() {
        row.swap(i, dice.below(i as i32 + 1) as usize);
    }
    let padding = vec![-1 - dice.below(3); (width as usize) - row.len()];
    match position % 2 {
        0 => [row, padding].concat(),
        _ => [padding, row].concat(),
    }
}

struct Piece {
    sequence: usize,
    tokens: i32,
}

/// A long prompt beside a short one, decoding beside a prompt, decoding alone, and a decoding
/// sequence that is not first.
fn mixed_steps() -> Vec<Vec<Piece>> {
    vec![
        vec![Piece { sequence: 0, tokens: 37 }, Piece { sequence: 1, tokens: 5 }],
        vec![Piece { sequence: 0, tokens: 1 }, Piece { sequence: 1, tokens: 40 }, Piece { sequence: 2, tokens: 3 }],
        vec![Piece { sequence: 0, tokens: 1 }, Piece { sequence: 1, tokens: 1 }, Piece { sequence: 2, tokens: 1 }],
        vec![Piece { sequence: 2, tokens: 1 }, Piece { sequence: 1, tokens: 1 }, Piece { sequence: 0, tokens: 30 }],
        vec![Piece { sequence: 1, tokens: 1 }],
    ]
}

/// How a step's tokens are read
#[derive(Clone, Copy, Debug)]
enum How {
    /// `attend`, every position
    Dense,
    /// `attend_selected` with rows of this width
    Selected(i32, SelectedRead),
}

/// Runs steps of several sequences with fresh random queries, keys and values at every step,
/// checks every token's output against attention over what its row selects of the sequence's keys
/// so far, and returns the outputs of all steps.
fn run_steps(steps: &[Vec<Piece>], how: How, quantization: Option<Quantization>, seed: u64) -> Vec<Array> {
    let (heads, kv_heads, block, dim, sequences) = (8, 2, 16, 64, 3);
    let layer = LayerCache::Attention { kv_heads, head_dim: dim, dtype: Dtype::Float32, window: None };
    let mut cache = PagedCache::new(vec![layer], block, 64, 4).unwrap().with_quantization(quantization).unwrap();
    let kept = |a: Array| match quantization {
        None => a,
        Some(q) => {
            let (packed, scales, biases) = quantize(&a, q).unwrap();
            dequantize(&packed, &scales, biases.as_ref(), q).unwrap()
        }
    };
    let scale = 0.125;
    let mut dice = Dice(seed);
    let mut tables: Vec<Vec<u32>> = vec![Vec::new(); sequences];
    let mut positions = vec![0i32; sequences];
    let mut keys: Vec<Option<Array>> = vec![None; sequences];
    let mut values: Vec<Option<Array>> = vec![None; sequences];
    let mut outputs = Vec::new();
    for (number, step) in steps.iter().enumerate() {
        let mut batch = Batch::new(block);
        let mut selection: Vec<Vec<i32>> = Vec::new();
        for piece in step {
            let start = positions[piece.sequence];
            let end = start + piece.tokens;
            while (tables[piece.sequence].len() as i32) * block < end {
                tables[piece.sequence].push(cache.allocate().unwrap());
            }
            let tokens: Vec<u32> = vec![0; piece.tokens as usize];
            batch
                .push(BatchSequence {
                    tokens: &tokens,
                    position: start,
                    table: &tables[piece.sequence],
                    slot: piece.sequence as u32,
                    fresh: false,
                    sample: true,
                    bidirectional: &[],
                })
                .unwrap();
            for position in start..end {
                selection.push(match how {
                    How::Dense => (0..=position).collect(),
                    How::Selected(width, _) => pick(position, width, &mut dice),
                });
            }
        }
        let count = batch.len() as i32;
        let base = seed + 10 * number as u64;
        let (q, k, v) = (
            random(&[count, heads, dim], base),
            random(&[count, kv_heads, dim], base + 1),
            random(&[count, kv_heads, dim], base + 2),
        );
        let out = {
            let mut view = cache.view(&batch).unwrap();
            match how {
                How::Dense => view.attend(0, &q, &k, &v, &Attend::new(scale)).unwrap(),
                How::Selected(width, read) => {
                    let flat: Vec<i32> = selection.iter().flatten().copied().collect();
                    let positions = Array::from_i32(&flat, &[count, width]).unwrap();
                    let selected = Selected { positions: &positions, read };
                    view.attend_selected(0, &q, &k, &v, &Attend::new(scale), &selected).unwrap()
                }
            }
        };
        mlx_rt::eval_all(&cache.arrays()).unwrap();
        assert_eq!(out.shape(), vec![count, heads, dim]);
        for (span, piece) in batch.spans().iter().zip(step) {
            let s = piece.sequence;
            let range = span.start as i32..(span.start + span.len) as i32;
            let (new_k, new_v) = (kept(k.range(0, range.clone()).unwrap()), kept(v.range(0, range).unwrap()));
            let (new_k, new_v) = (new_k.transpose_axes(&[1, 0, 2]).unwrap(), new_v.transpose_axes(&[1, 0, 2]).unwrap());
            keys[s] = Some(match &keys[s] {
                Some(before) => concatenate(&[before, &new_k], 1).unwrap(),
                None => new_k,
            });
            values[s] = Some(match &values[s] {
                Some(before) => concatenate(&[before, &new_v], 1).unwrap(),
                None => new_v,
            });
            let context = span.position + span.len as i32;
            for i in 0..span.len {
                let (position, row) = (span.position + i as i32, span.start + i);
                let allowed: Vec<bool> = (0..context).map(|k| selection[row].contains(&k)).collect();
                let expected = reference(
                    &q.at(0, row as i32).unwrap(),
                    keys[s].as_ref().unwrap(),
                    values[s].as_ref().unwrap(),
                    &allowed,
                    scale,
                );
                let error = worst(&out.at(0, row as i32).unwrap(), &expected);
                assert!(error <= 2e-5, "step {number}, sequence {s}, position {position}, {how:?}: off by {error}");
            }
            positions[s] += piece.tokens;
        }
        outputs.push(out);
    }
    outputs
}

const READS: [SelectedRead; 3] = [SelectedRead::Auto, SelectedRead::Gather, SelectedRead::Mask];

#[test]
fn selected_attention_is_dense_attention_under_the_mask_of_the_selection() {
    for read in READS {
        // rows narrower than the sequences: most tokens read a part of their sequence
        run_steps(&mixed_steps(), How::Selected(12, read), None, 2000);
        // rows of one entry: a token reads itself alone
        run_steps(&mixed_steps(), How::Selected(1, read), None, 2100);
    }
}

#[test]
fn with_every_position_selected_it_is_attend() {
    let dense = run_steps(&mixed_steps(), How::Dense, None, 2200);
    for read in READS {
        // rows as wide as the longest sequence: every token lists every position up to its own
        let selected = run_steps(&mixed_steps(), How::Selected(80, read), None, 2200);
        for (step, (a, b)) in dense.iter().zip(&selected).enumerate() {
            let error = worst(a, b);
            println!("selected | every position, {read:?} | step {step} | {error:e}");
            assert!(error <= 2e-5, "step {step}, {read:?}: off by {error}");
        }
    }
}

#[test]
fn selected_attention_over_keys_and_values_packed_in_8_bits() {
    let packed = Some(Quantization::Affine { group_size: 32, bits: 8 });
    for read in READS {
        run_steps(&mixed_steps(), How::Selected(12, read), packed, 2300);
    }
}

#[test]
fn selected_attention_over_keys_and_values_packed_in_4_bits() {
    let packed = Some(Quantization::Affine { group_size: 32, bits: 4 });
    for read in READS {
        run_steps(&mixed_steps(), How::Selected(12, read), packed, 2400);
    }
}

#[test]
fn a_long_chunk_gathers_its_rows_in_pieces() {
    // 512 queries of 300 rows of 2 heads of 64: more than one call's worth of gathered keys
    let (heads, kv_heads, block, dim, count, width) = (4, 2, 32, 64, 512, 300);
    let layer = LayerCache::Attention { kv_heads, head_dim: dim, dtype: Dtype::Float32, window: None };
    let mut dice = Dice(7);
    let flat: Vec<i32> = (0..count).flat_map(|position| pick(position, width, &mut dice)).collect();
    let positions = Array::from_i32(&flat, &[count, width]).unwrap();
    let (q, k, v) =
        (random(&[count, heads, dim], 1), random(&[count, kv_heads, dim], 2), random(&[count, kv_heads, dim], 3));
    let mut outputs = Vec::new();
    for read in [SelectedRead::Gather, SelectedRead::Mask] {
        let mut cache = PagedCache::new(vec![layer.clone()], block, 16, 1).unwrap();
        let table: Vec<u32> = (0..16).map(|_| cache.allocate().unwrap()).collect();
        let tokens = vec![0u32; count as usize];
        let mut batch = Batch::new(block);
        batch
            .push(BatchSequence {
                tokens: &tokens,
                position: 0,
                table: &table,
                slot: 0,
                fresh: true,
                sample: true,
                bidirectional: &[],
            })
            .unwrap();
        let selected = Selected { positions: &positions, read };
        let out = cache.view(&batch).unwrap().attend_selected(0, &q, &k, &v, &Attend::new(0.125), &selected).unwrap();
        out.eval().unwrap();
        outputs.push(out);
    }
    let error = worst(&outputs[0], &outputs[1]);
    assert!(error <= 2e-5, "gathered in pieces against masked: off by {error}");
}

#[test]
fn a_selection_is_refused_where_it_is_not_defined() {
    let (heads, kv_heads, block, dim) = (4, 2, 8, 32);
    let plain = LayerCache::Attention { kv_heads, head_dim: dim, dtype: Dtype::Float32, window: None };
    let windowed = LayerCache::Attention { kv_heads, head_dim: dim, dtype: Dtype::Float32, window: Some(4) };
    let rows = LayerCache::Rows { shape: vec![3], dtype: Dtype::Float32, every: 1 };
    let mut cache = PagedCache::new(vec![plain, windowed, rows], block, 4, 1).unwrap();
    let table = vec![cache.allocate().unwrap()];
    let mut batch = Batch::new(block);
    let sequence = BatchSequence {
        tokens: &[1, 2, 3],
        position: 0,
        table: &table,
        slot: 0,
        fresh: true,
        sample: true,
        bidirectional: &[],
    };
    batch.push(sequence).unwrap();
    let (q, k) = (random(&[3, heads, dim], 1), random(&[3, kv_heads, dim], 2));
    let positions = Array::from_i32(&[0, -1, -1, 0, 1, -1, 0, 1, 2], &[3, 3]).unwrap();
    let selected = Selected::new(&positions);
    let mut view = cache.view(&batch).unwrap();
    let plain = Attend::new(1.0);
    view.attend_selected(0, &q, &k, &k, &plain, &selected).unwrap().eval().unwrap();
    // a layer with a window, a layer of rows, a layer that is not there
    for layer in [1, 2, 3] {
        assert!(view.attend_selected(layer, &q, &k, &k, &plain, &selected).is_err(), "layer {layer}");
    }
    let sinks = random(&[heads], 3);
    for options in [
        Attend { sinks: Some(&sinks), ..plain },
        Attend { soft_cap: Some(30.0), ..plain },
        Attend { bidirectional: true, ..plain },
    ] {
        assert!(view.attend_selected(0, &q, &k, &k, &options, &selected).is_err(), "{options:?}");
    }
    // positions for another number of tokens, of another type, without a width
    let short = Array::from_i32(&[0, 0], &[2, 1]).unwrap();
    let floats = Array::zeros(&[3, 3], Dtype::Float32).unwrap();
    let flat = Array::from_i32(&[0, 0, 0], &[3]).unwrap();
    for wrong in [&short, &floats, &flat] {
        assert!(view.attend_selected(0, &q, &k, &k, &plain, &Selected::new(wrong)).is_err());
    }
}

/// The rows a test writes for positions `range` of sequence `s`: `[n, 2, 3]`, each row its
/// position and sequence in every element.
fn rows_of(s: usize, range: std::ops::Range<i32>) -> Array {
    let values: Vec<f32> =
        range.clone().flat_map(|position| vec![(1000 * (s as i32 + 1) + position) as f32; 6]).collect();
    Array::from_f32(&values, &[range.len() as i32, 2, 3]).unwrap()
}

/// Rows as a layer of bfloat16 keeps them.
fn rounded(rows: Array) -> Array {
    rows.astype(Dtype::Bfloat16).unwrap()
}

#[test]
fn rows_are_kept_in_the_blocks_by_position_and_by_group() {
    let block = 8;
    let layers = vec![
        LayerCache::Rows { shape: vec![2, 3], dtype: Dtype::Float32, every: 1 },
        LayerCache::Attention { kv_heads: 1, head_dim: 32, dtype: Dtype::Float32, window: None },
        LayerCache::Rows { shape: vec![2, 3], dtype: Dtype::Bfloat16, every: 4 },
    ];
    let mut cache = PagedCache::new(layers, block, 20, 2).unwrap();
    // keys and values, and per block 8 rows of 6 float32 and 2 rows of 6 bfloat16
    assert_eq!(cache.bytes_per_block(), 2 * 8 * 32 * 4 + 8 * 6 * 4 + 2 * 6 * 2);
    let steps = mixed_steps();
    let mut tables: Vec<Vec<u32>> = vec![Vec::new(); 3];
    let mut positions = [0i32; 3];
    for step in &steps {
        let mut batch = Batch::new(block);
        for piece in step {
            let end = positions[piece.sequence] + piece.tokens;
            while (tables[piece.sequence].len() as i32) * block < end {
                tables[piece.sequence].push(cache.allocate().unwrap());
            }
            let tokens: Vec<u32> = vec![0; piece.tokens as usize];
            batch
                .push(BatchSequence {
                    tokens: &tokens,
                    position: positions[piece.sequence],
                    table: &tables[piece.sequence],
                    slot: 0,
                    fresh: false,
                    sample: true,
                    bidirectional: &[],
                })
                .unwrap();
        }
        let mut view = cache.view(&batch).unwrap();
        // a row per token, for all the step's tokens at once
        let per_token: Vec<Array> = step
            .iter()
            .map(|piece| rows_of(piece.sequence, positions[piece.sequence]..positions[piece.sequence] + piece.tokens))
            .collect();
        view.set_rows(0, &concatenate(&per_token.iter().collect::<Vec<_>>(), 0).unwrap()).unwrap();
        for (span, piece) in step.iter().enumerate() {
            let (s, start) = (piece.sequence, positions[piece.sequence]);
            let end = start + piece.tokens;
            // a row per group of four, written when the step reads the group's last position
            let (done_before, done) = (start / 4, end / 4);
            if done > done_before {
                view.set_rows_of(2, span, done_before, &rows_of(s, done_before..done)).unwrap();
            }
            // everything so far reads back, the rows of this step included
            assert_eq!(worst(&view.rows(0, span, 0..end).unwrap(), &rows_of(s, 0..end)), 0.0);
            assert_eq!(worst(&view.rows(2, span, 0..done).unwrap(), &rounded(rows_of(s, 0..done))), 0.0);
            assert_eq!(view.rows(2, span, 0..done).unwrap().dtype(), Some(Dtype::Bfloat16));
            // a part that starts inside a block
            if end > 11 {
                assert_eq!(worst(&view.rows(0, span, 11..end).unwrap(), &rows_of(s, 11..end)), 0.0);
            }
            assert_eq!(view.rows(2, span, 0..0).unwrap().shape(), vec![0, 2, 3]);
            // rows of positions the sequence does not have yet, and rows of the wrong shape
            assert!(view.rows(0, span, 0..end + 1).is_err());
            assert!(view.rows(2, span, 0..(end + 3) / 4 + 1).is_err());
            assert!(view.rows(1, span, 0..1).is_err());
            assert!(view.set_rows_of(2, span, 0, &Array::zeros(&[1, 3], Dtype::Float32).unwrap()).is_err());
            positions[s] = end;
        }
        assert!(view.set_rows(2, &Array::zeros(&[batch.len() as i32, 2, 3], Dtype::Float32).unwrap()).is_err());
        assert!(view.set_rows(0, &Array::zeros(&[batch.len() as i32, 3], Dtype::Float32).unwrap()).is_err());
        drop(view);
        mlx_rt::eval_all(&cache.arrays()).unwrap();
    }

    // a block is read and written whole, its rows with its keys and values: the first block of
    // sequence 1 written over a new block, which then reads as that block
    let read = cache.read_block(tables[1][0]).unwrap();
    assert_eq!(
        read.iter().map(|a| a.shape()).collect::<Vec<_>>(),
        [vec![8, 2, 3], vec![1, 8, 32], vec![1, 8, 32], vec![2, 2, 3]]
    );
    assert_eq!(worst(&read[0], &rows_of(1, 0..8)), 0.0);
    assert_eq!(worst(&read[3], &rounded(rows_of(1, 0..2))), 0.0);
    let copy = cache.allocate().unwrap();
    let several = cache.read_blocks(&[tables[1][0], tables[0][1]]).unwrap();
    let second: Vec<Array> = several.iter().map(|a| a.at(0, 1).unwrap()).collect();
    cache.write_blocks(&[copy], &[second]).unwrap();
    let back = cache.read_block(copy).unwrap();
    assert_eq!(worst(&back[0], &rows_of(0, 8..16)), 0.0);
    assert_eq!(worst(&back[3], &rounded(rows_of(0, 2..4))), 0.0);
    // a block without its rows is not a block of this cache
    assert!(cache.write_blocks(&[copy], &[read[1..3].to_vec()]).is_err());
    assert!(cache.write_block(copy, &read[..3]).is_err());

    // the pools grow and shrink with the rows in them
    cache.grow(24).unwrap();
    assert_eq!(worst(&cache.read_block(tables[1][0]).unwrap()[3], &rounded(rows_of(1, 0..2))), 0.0);
    let last = *tables[2].last().unwrap();
    let before = cache.read_block(last).unwrap();
    for table in &tables[..2] {
        table.iter().for_each(|&b| cache.release(b));
    }
    cache.release(copy);
    let moves = cache.shrink(tables[2].len() as u32).unwrap();
    let now = moves.iter().find(|&&(from, _)| from == last).map_or(last, |&(_, to)| to);
    for (a, b) in cache.read_block(now).unwrap().iter().zip(&before) {
        assert_eq!(worst(a, b), 0.0);
    }
}

#[test]
fn rows_have_to_fit_the_blocks() {
    let rows = |every: i32| LayerCache::Rows { shape: vec![4], dtype: Dtype::Float32, every };
    assert!(PagedCache::new(vec![rows(4)], 16, 2, 1).is_ok());
    assert!(PagedCache::new(vec![rows(16)], 16, 2, 1).is_ok());
    // groups that a block boundary would cut, and no positions at all
    assert!(PagedCache::new(vec![rows(3)], 16, 2, 1).is_err());
    assert!(PagedCache::new(vec![rows(32)], 16, 2, 1).is_err());
    assert!(PagedCache::new(vec![rows(0)], 16, 2, 1).is_err());
    let empty = LayerCache::Rows { shape: vec![0], dtype: Dtype::Float32, every: 1 };
    assert!(PagedCache::new(vec![empty], 16, 2, 1).is_err());
}
