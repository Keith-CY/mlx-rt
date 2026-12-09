//! The KV cache in blocks: the paged attention kernel against attention over the same keys laid
//! out contiguously, and `CacheView::attend` over steps that mix decoding sequences and prompt
//! chunks, with each layer option.
use std::ops::Range;

use mlx_rt::random::{key, normal};
use mlx_rt::serve::{
    paged_attention, paged_attention_kv, Attend, Batch, BatchSequence, LayerCache, PagedCache, PagedKv, PagedOptions,
};
use mlx_rt::{concatenate, dequantize, quantize, stack, where_, Array, Dtype, Quantization};

fn random(shape: &[i32], seed: u64) -> Array {
    normal(shape, Dtype::Float32, 0.0, 1.0, Some(&key(seed).unwrap())).unwrap()
}

/// What a layer may do besides plain causal attention
#[derive(Clone, Copy, Debug, Default)]
struct Options {
    window: Option<i32>,
    cap: Option<f32>,
    sinks: bool,
}

/// Attention of the query at `position`, `[heads, dim]`, over the keys and values of its
/// sequence, `[kv_heads, n, dim]`, written out in float32 on the plainest operations.
#[allow(clippy::too_many_arguments)]
fn reference(
    query: &Array,
    keys: &Array,
    values: &Array,
    position: i32,
    scale: f32,
    options: Options,
    sinks: Option<&Array>,
    bidirectional: &[Range<i32>],
) -> Array {
    let (heads, dim) = (query.shape()[0], query.shape()[1]);
    let (kv_heads, count) = (keys.shape()[0], keys.shape()[1]);
    let groups = heads / kv_heads;
    let query = query.astype(Dtype::Float32).unwrap().reshape(&[kv_heads, groups, 1, dim]).unwrap();
    let keys = keys.astype(Dtype::Float32).unwrap().reshape(&[kv_heads, 1, count, dim]).unwrap();
    let values = values.astype(Dtype::Float32).unwrap().reshape(&[kv_heads, 1, count, dim]).unwrap();
    let mut scores = query.mul_scalar(scale).unwrap().matmul(&keys.transpose_axes(&[0, 1, 3, 2]).unwrap()).unwrap();
    if let Some(cap) = options.cap {
        scores = scores.mul_scalar(1.0 / cap).unwrap().tanh().unwrap().mul_scalar(cap).unwrap();
    }
    let allowed: Vec<f32> = (0..count)
        .map(|k| {
            let causal = k <= position && options.window.is_none_or(|w| k > position - w);
            let together = bidirectional.iter().any(|r| r.contains(&k) && r.contains(&position));
            if causal || together {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let allowed = Array::from_f32(&allowed, &[count]).unwrap().gt(&Array::scalar(0.5f32).unwrap()).unwrap();
    let scores = where_(&allowed, &scores, &Array::scalar(f32::NEG_INFINITY).unwrap()).unwrap();
    let weights = match sinks {
        None => scores.softmax_precise(-1).unwrap(),
        Some(sinks) => {
            let sinks = sinks.reshape(&[kv_heads, groups, 1, 1]).unwrap();
            concatenate(&[&scores, &sinks], 3).unwrap().softmax_precise(-1).unwrap().range(3, ..count).unwrap()
        }
    };
    weights.matmul(&values).unwrap().reshape(&[heads, dim]).unwrap()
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

/// Sequences of `lengths` positions laid out in a pool in an order of blocks that is not theirs,
/// the positions after each sequence's end filled with NaN so that reading one shows.
struct Laid {
    keys: Vec<Array>,
    values: Vec<Array>,
    key_pool: Array,
    value_pool: Array,
    tables: Array,
}

fn lay_out(lengths: &[i32], kv_heads: i32, block: i32, dim: i32, dtype: Dtype, seed: u64) -> Laid {
    let blocks: Vec<i32> = lengths.iter().map(|&n| (n + block - 1) / block).collect();
    let mut total: i32 = blocks.iter().sum::<i32>() + 3;
    if total % 7 == 0 {
        total += 1;
    }
    let width = *blocks.iter().max().unwrap();
    let mut pool_keys: Vec<Option<Array>> = vec![None; total as usize];
    let mut pool_values: Vec<Option<Array>> = vec![None; total as usize];
    let mut table = vec![0i32; lengths.len() * width as usize];
    let (mut keys, mut values) = (Vec::new(), Vec::new());
    let mut next = 0;
    for (row, (&n, &count)) in lengths.iter().zip(&blocks).enumerate() {
        let k = random(&[kv_heads, n, dim], seed + 2 * row as u64).astype(dtype).unwrap();
        let v = random(&[kv_heads, n, dim], seed + 2 * row as u64 + 1).astype(dtype).unwrap();
        let pad = count * block - n;
        let nan = Array::full(&[kv_heads, pad, dim], f32::NAN).unwrap().astype(dtype).unwrap();
        let (padded_k, padded_v) = (concatenate(&[&k, &nan], 1).unwrap(), concatenate(&[&v, &nan], 1).unwrap());
        for j in 0..count {
            // a scattered order: block numbers taken by a stride that is prime to the total
            let number = (next * 7 + 2) % total;
            next += 1;
            table[row * width as usize + j as usize] = number;
            pool_keys[number as usize] = Some(padded_k.range(1, j * block..(j + 1) * block).unwrap());
            pool_values[number as usize] = Some(padded_v.range(1, j * block..(j + 1) * block).unwrap());
        }
        keys.push(k);
        values.push(v);
    }
    let fill = |blocks: Vec<Option<Array>>| {
        let garbage = Array::full(&[kv_heads, block, dim], f32::NAN).unwrap().astype(dtype).unwrap();
        let blocks: Vec<Array> = blocks.into_iter().map(|b| b.unwrap_or_else(|| garbage.clone())).collect();
        stack(&blocks.iter().collect::<Vec<_>>(), 0).unwrap()
    };
    Laid {
        keys,
        values,
        key_pool: fill(pool_keys),
        value_pool: fill(pool_values),
        tables: Array::from_i32(&table, &[lengths.len() as i32, width]).unwrap(),
    }
}

/// Element type, block size, head size, query heads, key heads, the sequences' lengths, options
type KernelCase = (Dtype, i32, i32, i32, i32, &'static [i32], Options);

#[test]
fn the_paged_kernel_matches_attention_over_contiguous_keys() {
    let cases: &[KernelCase] = &[
        (Dtype::Float32, 32, 64, 8, 2, &[1, 31, 32, 33, 300], Options::default()),
        (Dtype::Float32, 16, 128, 4, 4, &[5, 64, 1000], Options::default()),
        (Dtype::Float32, 64, 128, 8, 1, &[2, 130, 2000], Options::default()),
        (Dtype::Bfloat16, 32, 128, 16, 4, &[17, 700, 4100], Options::default()),
        (Dtype::Float16, 32, 64, 8, 2, &[3, 77], Options::default()),
        (Dtype::Float32, 32, 64, 8, 2, &[1, 40, 300], Options { window: Some(50), ..Options::default() }),
        (Dtype::Float32, 32, 64, 8, 2, &[1, 40, 300], Options { cap: Some(5.0), ..Options::default() }),
        (Dtype::Float32, 32, 64, 8, 2, &[1, 40, 3000], Options { sinks: true, ..Options::default() }),
    ];
    for (case, &(dtype, block, dim, heads, kv_heads, lengths, options)) in cases.iter().enumerate() {
        let laid = lay_out(lengths, kv_heads, block, dim, dtype, 100 * case as u64);
        let rows = lengths.len() as i32;
        let queries = random(&[rows, heads, dim], 7 + case as u64).astype(dtype).unwrap();
        let sinks = random(&[heads], 99).mul_scalar(2.0).unwrap();
        let scale = 1.0 / (dim as f32).sqrt();
        let longest = *lengths.iter().max().unwrap();
        let lengths_array = Array::from_i32(lengths, &[rows]).unwrap();
        let tolerance = if dtype == Dtype::Float32 { 2e-5 } else { 2e-2 };
        let mut grouped: Option<Vec<f32>> = None;
        let groupings = [(Some(1), None), (Some(3), None), (None, None), (None, Some(1)), (None, Some(2))];
        for (partitions, query_group) in
            groupings.into_iter().filter(|(_, g)| g.is_none_or(|g| heads / kv_heads % g == 0))
        {
            let paged = PagedOptions {
                scale,
                window: options.window,
                soft_cap: options.cap,
                sinks: options.sinks.then_some(&sinks),
                partitions,
                query_group,
            };
            let got = paged_attention(
                &queries,
                &laid.key_pool,
                &laid.value_pool,
                &laid.tables,
                &lengths_array,
                longest,
                &paged,
            )
            .unwrap();
            assert_eq!(got.shape(), vec![rows, heads, dim]);
            assert_eq!(got.dtype(), Some(dtype));
            for (row, &n) in lengths.iter().enumerate() {
                let expected = reference(
                    &queries.at(0, row as i32).unwrap(),
                    &laid.keys[row],
                    &laid.values[row],
                    n - 1,
                    scale,
                    options,
                    options.sinks.then_some(&sinks),
                    &[],
                );
                let error = worst(&got.at(0, row as i32).unwrap(), &expected);
                assert!(
                    error <= tolerance,
                    "case {case} ({dtype:?}, blocks of {block}, {options:?}), row {row} of {n} positions, \
                     {partitions:?} partitions: off by {error}"
                );
            }
            // the grouping of query heads changes nothing computed
            if partitions.is_none() {
                let values = got.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
                match &grouped {
                    None => grouped = Some(values),
                    Some(first) => assert!(
                        first.iter().zip(&values).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "case {case}: {query_group:?} query heads per threadgroup computed something else"
                    ),
                }
            }
        }
    }
}

/// One step of one sequence in the steps of `attend_*`
struct Piece {
    sequence: usize,
    tokens: i32,
}

/// Runs steps of several sequences through `CacheView::attend`, with fresh random queries, keys
/// and values at every step, and checks every token's output against attention over the
/// sequence's keys so far.
fn run_steps(steps: &[Vec<Piece>], sequences: usize, options: Options, bidirectional: &[Range<i32>], seed: u64) {
    run_steps_kept(steps, sequences, options, bidirectional, seed, None, None, 64);
}

/// [`run_steps`] with the keys and values kept as `quantization` says (the keys as
/// `key_quantization`, if it says), in heads of `dim`; the reference attends over the keys and
/// values packed and unpacked.
#[allow(clippy::too_many_arguments)]
fn run_steps_kept(
    steps: &[Vec<Piece>],
    sequences: usize,
    options: Options,
    bidirectional: &[Range<i32>],
    seed: u64,
    quantization: Option<Quantization>,
    key_quantization: Option<Quantization>,
    dim: i32,
) {
    let (heads, kv_heads, block) = (8, 2, 16);
    let layer = LayerCache::Attention { kv_heads, head_dim: dim, dtype: Dtype::Float32, window: options.window };
    let key_quantization = key_quantization.or(quantization);
    let mut cache = PagedCache::new(vec![layer], block, 64, 4)
        .unwrap()
        .with_quantizations(key_quantization, quantization)
        .unwrap();
    let kept = |a: Array, quantization: Option<Quantization>| match quantization {
        None => a,
        Some(q) => {
            let (packed, scales, biases) = quantize(&a, q).unwrap();
            dequantize(&packed, &scales, biases.as_ref(), q).unwrap()
        }
    };
    let scale = 0.125;
    let sinks = random(&[heads], 5);
    let mut tables: Vec<Vec<u32>> = vec![Vec::new(); sequences];
    let mut positions = vec![0i32; sequences];
    let mut keys: Vec<Option<Array>> = vec![None; sequences];
    let mut values: Vec<Option<Array>> = vec![None; sequences];
    for (number, step) in steps.iter().enumerate() {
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
                    slot: piece.sequence as u32,
                    fresh: false,
                    sample: true,
                    bidirectional: if piece.sequence == 0 { bidirectional } else { &[] },
                })
                .unwrap();
        }
        let count = batch.len() as i32;
        let base = seed + 10 * number as u64;
        let (q, k, v) = (
            random(&[count, heads, dim], base),
            random(&[count, kv_heads, dim], base + 1),
            random(&[count, kv_heads, dim], base + 2),
        );
        let attend = Attend {
            scale,
            sinks: options.sinks.then_some(&sinks),
            soft_cap: options.cap,
            bidirectional: !bidirectional.is_empty(),
        };
        let out = {
            let mut view = cache.view(&batch).unwrap();
            view.attend(0, &q, &k, &v, &attend).unwrap()
        };
        mlx_rt::eval_all(&cache.arrays()).unwrap();
        assert_eq!(out.shape(), vec![count, heads, dim]);
        for (span, piece) in batch.spans().iter().zip(step) {
            let s = piece.sequence;
            let range = span.start as i32..(span.start + span.len) as i32;
            let (new_k, new_v) = (k.range(0, range.clone()).unwrap(), v.range(0, range.clone()).unwrap());
            let (new_k, new_v) = (kept(new_k, key_quantization), kept(new_v, quantization));
            let (new_k, new_v) = (new_k.transpose_axes(&[1, 0, 2]).unwrap(), new_v.transpose_axes(&[1, 0, 2]).unwrap());
            keys[s] = Some(match &keys[s] {
                Some(before) => concatenate(&[before, &new_k], 1).unwrap(),
                None => new_k,
            });
            values[s] = Some(match &values[s] {
                Some(before) => concatenate(&[before, &new_v], 1).unwrap(),
                None => new_v,
            });
            for i in 0..span.len as i32 {
                let position = span.position + i;
                let row = span.start as i32 + i;
                let expected = reference(
                    &q.at(0, row).unwrap(),
                    keys[s].as_ref().unwrap(),
                    values[s].as_ref().unwrap(),
                    position,
                    scale,
                    options,
                    options.sinks.then_some(&sinks),
                    if s == 0 { bidirectional } else { &[] },
                );
                let error = worst(&out.at(0, row).unwrap(), &expected);
                assert!(error <= 2e-5, "step {number}, sequence {s}, position {position}, {options:?}: off by {error}");
            }
            positions[s] += piece.tokens;
        }
    }
}

/// Prompt chunks and decoding, mixed in steps: a decoding sequence first, then chunks.
fn mixed_steps() -> Vec<Vec<Piece>> {
    vec![
        vec![Piece { sequence: 0, tokens: 37 }, Piece { sequence: 1, tokens: 5 }],
        vec![Piece { sequence: 0, tokens: 1 }, Piece { sequence: 1, tokens: 40 }, Piece { sequence: 2, tokens: 3 }],
        vec![Piece { sequence: 0, tokens: 1 }, Piece { sequence: 1, tokens: 1 }, Piece { sequence: 2, tokens: 1 }],
        vec![Piece { sequence: 2, tokens: 1 }, Piece { sequence: 1, tokens: 1 }, Piece { sequence: 0, tokens: 30 }],
    ]
}

#[test]
fn attend_reads_decoding_sequences_and_prompt_chunks() {
    run_steps(&mixed_steps(), 3, Options::default(), &[], 1000);
}

#[test]
fn attend_with_a_window_a_soft_cap_and_sinks() {
    run_steps(&mixed_steps(), 3, Options { window: Some(20), ..Options::default() }, &[], 2000);
    run_steps(&mixed_steps(), 3, Options { cap: Some(3.0), sinks: true, ..Options::default() }, &[], 3000);
    run_steps(&mixed_steps(), 3, Options { sinks: true, ..Options::default() }, &[], 4000);
}

#[test]
fn attend_with_bidirectional_spans() {
    run_steps(&mixed_steps(), 3, Options::default(), &[3..12, 20..30], 5000);
}

#[test]
fn attend_over_keys_and_values_packed_in_8_bits() {
    let q8 = |group_size| Some(Quantization::Affine { group_size, bits: 8 });
    // heads of 128: decoding sequences through the paged kernel; of 64, gathered and unpacked
    run_steps_kept(&mixed_steps(), 3, Options::default(), &[], 6000, q8(64), None, 128);
    run_steps_kept(&mixed_steps(), 3, Options::default(), &[], 6100, q8(32), None, 128);
    run_steps_kept(&mixed_steps(), 3, Options::default(), &[], 6200, q8(64), None, 64);
    run_steps_kept(
        &mixed_steps(),
        3,
        Options { window: Some(20), sinks: true, ..Options::default() },
        &[],
        6300,
        q8(128),
        None,
        128,
    );
}

/// Every output within 2e-5 of attention written out in float32 over the keys and values as 4
/// bits round them: what packing in 4 bits changes is the rounding alone, which
/// `what_4_bits_round_away_is_bounded` bounds.
#[test]
fn attend_over_keys_and_values_packed_in_4_bits() {
    let q = |group_size, bits| Some(Quantization::Affine { group_size, bits });
    // heads of 128 (a lane's features are half a word) and of 256 (a word): decoding sequences
    // through the paged kernel; of 64, gathered and unpacked
    run_steps_kept(&mixed_steps(), 3, Options::default(), &[], 7000, q(64, 4), None, 128);
    run_steps_kept(&mixed_steps(), 3, Options::default(), &[], 7100, q(32, 4), None, 256);
    run_steps_kept(&mixed_steps(), 3, Options::default(), &[], 7200, q(64, 4), None, 64);
    run_steps_kept(
        &mixed_steps(),
        3,
        Options { window: Some(20), sinks: true, ..Options::default() },
        &[],
        7300,
        q(128, 4),
        None,
        128,
    );
    run_steps_kept(&mixed_steps(), 3, Options { cap: Some(3.0), ..Options::default() }, &[], 7400, q(64, 4), None, 256);
    // the keys in 8 bits and the values in 4, and the other way round; gathered too
    run_steps_kept(&mixed_steps(), 3, Options::default(), &[], 7500, q(64, 4), q(64, 8), 128);
    run_steps_kept(&mixed_steps(), 3, Options::default(), &[], 7600, q(32, 8), q(32, 4), 256);
    run_steps_kept(&mixed_steps(), 3, Options::default(), &[], 7700, q(32, 4), q(32, 8), 64);
}

/// The paged kernel over pools packed in `key_bits` and `value_bits` against the same kernel
/// over the same pools unpacked by MLX, in bfloat16: within 2e-2.
fn kernel_reads_packed(dim: i32, group_size: i32, key_bits: i32, value_bits: i32, seed: u64) {
    let (block, heads, kv_heads) = (32, 16, 4);
    let lengths: &[i32] = &[1, 33, 700, 2100];
    let key_scheme = Quantization::Affine { group_size, bits: key_bits };
    let value_scheme = Quantization::Affine { group_size, bits: value_bits };
    let laid = lay_out(lengths, kv_heads, block, dim, Dtype::Bfloat16, seed);
    // NaN cannot be packed: the padding and the unused blocks become zeros, which nothing reads
    let clean = |pool: &Array| where_(&pool.isnan().unwrap(), &Array::scalar(0.0f32).unwrap(), pool).unwrap();
    let (kq, ks, kb) = quantize(&clean(&laid.key_pool).astype(Dtype::Bfloat16).unwrap(), key_scheme).unwrap();
    let (vq, vs, vb) = quantize(&clean(&laid.value_pool).astype(Dtype::Bfloat16).unwrap(), value_scheme).unwrap();
    let (kb, vb) = (kb.unwrap(), vb.unwrap());
    let rows = lengths.len() as i32;
    let queries = random(&[rows, heads, dim], 3).astype(Dtype::Bfloat16).unwrap();
    let scale = 1.0 / (dim as f32).sqrt();
    let lengths_array = Array::from_i32(lengths, &[rows]).unwrap();
    // the reference reads the same keys unpacked, laid out by the same tables
    let unpacked_k = dequantize(&kq, &ks, Some(&kb), key_scheme).unwrap();
    let unpacked_v = dequantize(&vq, &vs, Some(&vb), value_scheme).unwrap();
    for partitions in [Some(1), Some(3), None] {
        let options = PagedOptions { scale, window: None, soft_cap: None, sinks: None, partitions, query_group: None };
        let got = paged_attention_kv(
            &queries,
            PagedKv::Packed { packed: &kq, scales: &ks, biases: &kb, group_size, bits: key_bits },
            PagedKv::Packed { packed: &vq, scales: &vs, biases: &vb, group_size, bits: value_bits },
            &laid.tables,
            &lengths_array,
            2100,
            &options,
        )
        .unwrap();
        let expected =
            paged_attention(&queries, &unpacked_k, &unpacked_v, &laid.tables, &lengths_array, 2100, &options).unwrap();
        assert_eq!(got.shape(), vec![rows, heads, dim]);
        assert_eq!(got.dtype(), Some(Dtype::Bfloat16));
        let error = worst(&got, &expected);
        assert!(
            error <= 2e-2,
            "heads of {dim} in groups of {group_size}, keys in {key_bits} bits and values in {value_bits}, \
             {partitions:?} partitions: off by {error}"
        );
    }
}

#[test]
fn the_paged_kernel_reads_keys_packed_in_8_bits() {
    kernel_reads_packed(256, 64, 8, 8, 77);
}

#[test]
fn the_paged_kernel_reads_keys_packed_in_4_bits() {
    // a lane's features: half a word, a word, two words
    kernel_reads_packed(128, 32, 4, 4, 78);
    kernel_reads_packed(128, 64, 4, 4, 79);
    kernel_reads_packed(256, 64, 4, 4, 80);
    kernel_reads_packed(512, 128, 4, 4, 81);
    // the keys in other bits than the values
    kernel_reads_packed(256, 64, 8, 4, 82);
    kernel_reads_packed(128, 32, 4, 8, 83);
}

#[test]
fn what_the_paged_kernel_does_not_read_packed_is_refused() {
    use mlx_rt::serve::{paged_supports_packed, paged_supports_packed_bits};
    for dim in [128, 256, 512] {
        assert!(paged_supports_packed(dim, 64), "heads of {dim}");
        assert!(paged_supports_packed_bits(dim, 64, 8) && paged_supports_packed_bits(dim, 64, 4), "heads of {dim}");
    }
    assert!(!paged_supports_packed_bits(64, 32, 4) && !paged_supports_packed_bits(384, 128, 4));
    assert!(!paged_supports_packed_bits(256, 64, 2) && !paged_supports_packed_bits(256, 48, 4));
    let pool = |last: i32, dtype: Dtype| Array::zeros(&[2, 1, 32, last], dtype).unwrap();
    let (tables, lengths) = (Array::from_i32(&[0], &[1, 1]).unwrap(), Array::from_i32(&[5], &[1]).unwrap());
    let options =
        PagedOptions { scale: 1.0, window: None, soft_cap: None, sinks: None, partitions: None, query_group: None };
    // heads of 128 in groups of 64: elements in 4 and in 8 bits, two scales
    let (packed4, packed8, scales) = (pool(16, Dtype::Uint32), pool(32, Dtype::Uint32), pool(2, Dtype::Float32));
    let queries = random(&[1, 1, 128], 1);
    let kv = |packed, group_size, bits| PagedKv::Packed { packed, scales: &scales, biases: &scales, group_size, bits };
    let run = |keys, values| paged_attention_kv(&queries, keys, values, &tables, &lengths, 5, &options);
    assert!(run(kv(&packed4, 64, 4), kv(&packed4, 64, 4)).is_ok());
    assert!(run(kv(&packed8, 64, 8), kv(&packed4, 64, 4)).is_ok());
    // other group sizes, bits the kernel has no reading for, keys packed beside plain values
    assert!(run(kv(&packed4, 64, 4), kv(&packed4, 32, 4)).is_err());
    assert!(run(kv(&packed4, 64, 2), kv(&packed4, 64, 4)).is_err());
    let plain = pool(128, Dtype::Float32);
    assert!(run(kv(&packed4, 64, 4), PagedKv::Plain(&plain)).is_err());
    // heads of 64: not through the kernel, in either width
    let (packed, scales64) = (pool(8, Dtype::Uint32), pool(1, Dtype::Float32));
    let kv64 = PagedKv::Packed { packed: &packed, scales: &scales64, biases: &scales64, group_size: 64, bits: 4 };
    assert!(paged_attention_kv(&random(&[1, 1, 64], 2), kv64, kv64, &tables, &lengths, 5, &options).is_err());
}

/// What MLX's affine packing rounds away, for the cache as it stores a step's keys and values:
/// the 2^bits levels of a group are a scale apart, one of them is zero, and they start at the
/// end of the group's range that is further from zero. An element is therefore within half a
/// scale of what was written, or, at the other end of the range where the levels can stop short
/// of it, within what they stop short by, which is at most one scale.
#[test]
fn what_4_bits_round_away_is_bounded() {
    let (kv_heads, block, dim, tokens) = (2, 16, 128, 40);
    for (bits, group_size, seed) in [(4, 32, 1u64), (4, 64, 2), (4, 128, 3), (8, 64, 4)] {
        let scheme = Quantization::Affine { group_size, bits };
        let layer = LayerCache::Attention { kv_heads, head_dim: dim, dtype: Dtype::Float32, window: None };
        let mut cache = PagedCache::new(vec![layer], block, 4, 1).unwrap().with_quantization(Some(scheme)).unwrap();
        let table: Vec<u32> = (0..3).map(|_| cache.allocate().unwrap()).collect();
        let ids = vec![0u32; tokens as usize];
        let mut batch = Batch::new(block);
        batch
            .push(BatchSequence {
                tokens: &ids,
                position: 0,
                table: &table,
                slot: 0,
                fresh: false,
                sample: true,
                bidirectional: &[],
            })
            .unwrap();
        // keys of every size and sign: a group's range on both sides of zero, on one, and far from it
        let spread = random(&[tokens, kv_heads, 1], 50 + seed).mul_scalar(3.0).unwrap();
        let k = random(&[tokens, kv_heads, dim], 60 + seed).add(&spread).unwrap();
        let v = random(&[tokens, kv_heads, dim], 70 + seed).mul(&spread).unwrap();
        let q = random(&[tokens, 4, dim], 80 + seed);
        cache.view(&batch).unwrap().attend(0, &q, &k, &v, &Attend::new(0.1)).unwrap();
        let levels = ((1 << bits) - 1) as f32;
        for (written, pools) in [(&k, 0), (&v, 3)] {
            // the first two blocks of the sequence, whole: positions 0 to 31
            let blocks = cache.read_blocks(&table[..2]).unwrap();
            let (packed, scales, biases) = (&blocks[pools], &blocks[pools + 1], &blocks[pools + 2]);
            assert_eq!(packed.shape(), vec![2, kv_heads, block, dim * bits / 32]);
            let stored = dequantize(packed, scales, Some(biases), scheme).unwrap();
            // [blocks, kv_heads, block, dim] to [positions, kv_heads, groups, group]
            let groups = dim / group_size;
            let by_group = |a: &Array, last: i32| {
                a.transpose_axes(&[0, 2, 1, 3]).unwrap().reshape(&[2 * block, kv_heads, groups, last]).unwrap()
            };
            let stored = by_group(&stored, group_size).to_vec_f32().unwrap();
            let scales = by_group(scales, 1).to_vec_f32().unwrap();
            let written = written.range(0, 0..2 * block).unwrap().to_vec_f32().unwrap();
            let mut worst_in_scales = 0.0f32;
            for (group, (stored, written)) in
                stored.chunks(group_size as usize).zip(written.chunks(group_size as usize)).enumerate()
            {
                let scale = scales[group].abs();
                let low = written.iter().copied().fold(f32::INFINITY, f32::min);
                let high = written.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let short = (high - low - levels * scale).max(0.0);
                let allowed = (scale / 2.0).max(short) + 1e-5 * (1.0 + high.abs().max(low.abs()));
                for (a, b) in stored.iter().zip(written) {
                    let error = (a - b).abs();
                    assert!(
                        error <= allowed,
                        "{bits} bits in groups of {group_size}, group {group}: {b} stored as {a}, a scale of {scale}, \
                         a range of {low} to {high}"
                    );
                    worst_in_scales = worst_in_scales.max(error / scale);
                }
            }
            assert!(worst_in_scales <= 1.1, "{bits} bits in groups of {group_size}: off by {worst_in_scales} scales");
        }
    }
}

#[test]
fn packed_blocks_take_about_half_the_bytes_and_are_read_and_written_whole() {
    let layer = LayerCache::Attention { kv_heads: 4, head_dim: 256, dtype: Dtype::Bfloat16, window: None };
    let plain = PagedCache::new(vec![layer.clone()], 32, 4, 1).unwrap();
    let scheme = Quantization::Affine { group_size: 64, bits: 8 };
    let mut packed = PagedCache::new(vec![layer], 32, 4, 1).unwrap().with_quantization(Some(scheme)).unwrap();
    assert_eq!(plain.bytes_per_block(), 2 * 4 * 32 * 256 * 2);
    assert_eq!(packed.bytes_per_block(), 2 * 4 * 32 * (256 + 2 * 4 * 2));
    assert_eq!(packed.quantization(), Some(scheme));
    // three arrays for the keys and three for the values
    let block = packed.read_block(2).unwrap();
    assert_eq!(block.len(), 6);
    assert_eq!(block[0].shape(), vec![4, 32, 64]);
    assert_eq!(block[0].dtype(), Some(Dtype::Uint32));
    let written: Vec<Array> = block
        .iter()
        .enumerate()
        .map(|(i, a)| a.add(&Array::scalar(i as u32 + 1).unwrap().astype(a.dtype().unwrap()).unwrap()).unwrap())
        .collect();
    packed.write_block(1, &written).unwrap();
    packed.grow(6).unwrap();
    for (a, b) in packed.read_block(1).unwrap().iter().zip(&written) {
        assert_eq!(worst(a, b), 0.0);
    }
    let bad = Quantization::Affine { group_size: 64, bits: 2 };
    assert!(PagedCache::new(vec![LayerCache::None], 32, 4, 1).unwrap().with_quantization(Some(bad)).is_err());
}

#[test]
fn blocks_packed_in_4_bits_take_about_a_quarter_of_the_bytes_and_are_read_and_written_whole() {
    let layer = LayerCache::Attention { kv_heads: 4, head_dim: 256, dtype: Dtype::Bfloat16, window: None };
    let made = || PagedCache::new(vec![layer.clone()], 32, 4, 1).unwrap();
    let q = |group_size, bits| Some(Quantization::Affine { group_size, bits });
    let mut packed = made().with_quantization(q(64, 4)).unwrap();
    // 128 bytes of elements and four scales and biases of two bytes, against 512 bytes
    assert_eq!(packed.bytes_per_block(), 2 * 4 * 32 * (128 + 2 * 4 * 2));
    assert_eq!((packed.quantization(), packed.key_quantization()), (q(64, 4), q(64, 4)));
    assert_eq!(made().with_quantization(q(32, 4)).unwrap().bytes_per_block(), 2 * 4 * 32 * (128 + 2 * 8 * 2));
    let block = packed.read_block(2).unwrap();
    assert_eq!(block.len(), 6);
    assert_eq!(block[0].shape(), vec![4, 32, 32]);
    assert_eq!(block[0].dtype(), Some(Dtype::Uint32));
    assert_eq!(block[1].shape(), vec![4, 32, 4]);
    let written: Vec<Array> = block
        .iter()
        .enumerate()
        .map(|(i, a)| a.add(&Array::scalar(i as u32 + 1).unwrap().astype(a.dtype().unwrap()).unwrap()).unwrap())
        .collect();
    packed.write_block(1, &written).unwrap();
    packed.grow(6).unwrap();
    for (a, b) in packed.read_block(1).unwrap().iter().zip(&written) {
        assert_eq!(worst(a, b), 0.0);
    }
    // several blocks at once, as the disk tier is lent them and gives them back
    let lent = packed.read_blocks(&[1, 3]).unwrap();
    assert_eq!(lent[0].shape(), vec![2, 4, 32, 32]);
    let back: Vec<Array> = lent.iter().map(|a| a.at(0, 0).unwrap()).collect();
    packed.write_blocks(&[5], &[back]).unwrap();
    for (a, b) in packed.read_block(5).unwrap().iter().zip(&written) {
        assert_eq!(worst(a, b), 0.0);
    }
    // a block packed in 8 bits is not one of this cache's
    let other = made().with_quantization(q(64, 8)).unwrap().read_block(0).unwrap();
    assert!(packed.write_blocks(&[2], &[other]).is_err());

    // the keys in 8 bits and the values in 4
    let mixed = made().with_quantizations(q(64, 8), q(64, 4)).unwrap();
    assert_eq!(mixed.bytes_per_block(), 4 * 32 * ((256 + 2 * 4 * 2) + (128 + 2 * 4 * 2)));
    assert_eq!((mixed.quantization(), mixed.key_quantization()), (q(64, 4), q(64, 8)));
    let block = mixed.read_block(0).unwrap();
    assert_eq!((block[0].shape(), block[3].shape()), (vec![4, 32, 64], vec![4, 32, 32]));
    // one group size for both, and both packed or neither
    assert!(made().with_quantizations(q(32, 8), q(64, 4)).is_err());
    assert!(made().with_quantizations(None, q(64, 4)).is_err());
    assert!(made().with_quantizations(q(64, 4), None).is_err());
    assert!(made().with_quantization(Some(Quantization::Mxfp4)).is_err());
}

#[test]
fn state_rows_are_read_and_written_by_slot() {
    let layers = vec![LayerCache::State { shapes: vec![vec![2, 3], vec![4]], dtype: Dtype::Float32 }];
    let mut cache = PagedCache::new(layers, 16, 1, 4).unwrap();
    let step = |cache: &mut PagedCache, slots: &[(u32, bool)], write: Option<f32>| -> Vec<Vec<f32>> {
        let mut batch = Batch::new(16);
        let table = [0u32];
        for &(slot, fresh) in slots {
            let sequence = BatchSequence {
                tokens: &[1],
                position: 0,
                table: &table,
                slot,
                fresh,
                sample: true,
                bidirectional: &[],
            };
            batch.push(sequence).unwrap();
        }
        let mut view = cache.view(&batch).unwrap();
        let states = view.state(0).unwrap();
        let read = states.iter().map(|s| s.to_vec_f32().unwrap()).collect();
        if let Some(add) = write {
            let next = states.iter().map(|s| s.add(&Array::scalar(add).unwrap()).unwrap()).collect();
            view.set_state(0, next).unwrap();
        }
        mlx_rt::eval_all(&cache.arrays()).unwrap();
        read
    };
    step(&mut cache, &[(2, true), (0, true)], Some(1.0));
    // slot 2 has ones; slot 1 was never written
    let read = step(&mut cache, &[(1, false), (2, false)], Some(1.0));
    assert_eq!(read[0], [vec![0.0; 6], vec![1.0; 6]].concat());
    assert_eq!(read[1], [vec![0.0; 4], vec![1.0; 4]].concat());
    // fresh again: zeros, whatever the slot held
    let read = step(&mut cache, &[(2, true)], None);
    assert_eq!(read[0], vec![0.0; 6]);
    let snapshot = cache.read_state(0).unwrap();
    assert_eq!(snapshot[1].to_vec_f32().unwrap(), vec![1.0; 4]);
    cache.write_state(3, &snapshot).unwrap();
    let read = step(&mut cache, &[(3, false)], None);
    assert_eq!(read[1], vec![1.0; 4]);
    // the same spans in the same order read what the last step wrote; another order, their rows
    step(&mut cache, &[(0, false), (3, false)], Some(1.0));
    let read = step(&mut cache, &[(0, false), (3, false)], Some(1.0));
    assert_eq!(read[1], vec![2.0; 8]);
    let read = step(&mut cache, &[(3, false), (1, false), (0, false)], None);
    assert_eq!(read[1], [vec![3.0; 4], vec![1.0; 4], vec![3.0; 4]].concat());
    // a slot whose state is cleared reads zeros; the others keep theirs
    cache.clear_state(3);
    let read = step(&mut cache, &[(0, false), (3, false)], None);
    assert_eq!(read[1], [vec![3.0; 4], vec![0.0; 4]].concat());
    // two arrays of two entries: those of slot 0 and of slots 1 and 2
    assert_eq!(cache.arrays().len(), 4);
}

#[test]
fn blocks_are_read_and_written_whole_and_pools_grow() {
    let layer = LayerCache::Attention { kv_heads: 2, head_dim: 32, dtype: Dtype::Bfloat16, window: None };
    let mut cache = PagedCache::new(vec![layer.clone(), LayerCache::None, layer], 8, 2, 1).unwrap();
    assert_eq!(cache.bytes_per_block(), 2 * 2 * (2 * 8 * 32 * 2));
    let arrays: Vec<Array> = (0..4).map(|i| random(&[2, 8, 32], i).astype(Dtype::Bfloat16).unwrap()).collect();
    cache.write_block(1, &arrays).unwrap();
    cache.grow(5).unwrap();
    assert_eq!(cache.capacity(), 5);
    assert_eq!(cache.available(), 5);
    let read = cache.read_block(1).unwrap();
    for (a, b) in read.iter().zip(&arrays) {
        assert_eq!(worst(a, b), 0.0);
    }
    assert!(cache.read_block(5).is_err());
    assert_eq!(worst(&cache.read_block(4).unwrap()[0], &Array::zeros(&[2, 8, 32], Dtype::Float32).unwrap()), 0.0);
}

#[test]
fn shrinking_pools_moves_the_blocks_in_use_down() {
    let layer = LayerCache::Attention { kv_heads: 2, head_dim: 32, dtype: Dtype::Float32, window: None };
    let mut cache = PagedCache::new(vec![layer], 8, 8, 1).unwrap();
    let taken: Vec<u32> = (0..8).map(|_| cache.allocate().unwrap()).collect();
    let arrays: Vec<Array> = (0..2).map(|i| random(&[2, 8, 32], 40 + i)).collect();
    cache.write_block(6, &arrays).unwrap();
    for &block in &taken {
        if block != 6 {
            cache.release(block);
        }
    }
    let moves = cache.shrink(4).unwrap();
    assert_eq!(moves, vec![(6, 0)]);
    assert_eq!((cache.capacity(), cache.used()), (4, 1));
    assert_eq!(cache.bytes(), 4 * cache.bytes_per_block());
    for (a, b) in cache.read_block(0).unwrap().iter().zip(&arrays) {
        assert_eq!(worst(a, b), 0.0);
    }
}
