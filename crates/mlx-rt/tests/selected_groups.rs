//! Attention over selected groups of positions (`CacheView::attend_groups`) against attention
//! written out on the plainest operations under the mask the selection stands for: read in place
//! by both kernels in several layouts, under a mask and gathered; with spans that read every
//! position; with exact ties, groups that are not there, selections that cover everything or
//! nothing, and groups at the edges of blocks.
use mlx_rt::metal::device_info;
use mlx_rt::random::{key, normal};
use mlx_rt::serve::{
    selected_group_attention, selected_matrices_run, Attend, Batch, BatchSequence, GroupKernel, GroupLayout,
    GroupOptions, GroupRead, LayerCache, PagedCache, SelectedGroups,
};
use mlx_rt::{concatenate, where_, Array, Dtype, Quantization};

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
/// `[kv_heads, n, dim]`, where `allowed` says so, in float32 on the plainest operations. Zeros
/// when nothing is allowed.
fn reference(query: &Array, keys: &Array, values: &Array, allowed: &[bool], scale: f32) -> Array {
    let (heads, dim) = (query.shape()[0], query.shape()[1]);
    if !allowed.iter().any(|&a| a) {
        return Array::zeros(&[heads, dim], Dtype::Float32).unwrap();
    }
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
        ((self.0 >> 33) % n.max(1) as u64) as i32
    }
}

/// Which groups a token lists
#[derive(Clone, Copy, Debug, PartialEq)]
enum Pick {
    /// Up to the row's width of the groups complete at the token, picked by the dice, shuffled,
    /// the padding in front or behind
    Some,
    /// Every complete group (the width must hold them)
    All,
    /// None: the token reads its unfinished group alone, and nothing when that is empty
    None,
}

fn pick(position: i32, size: i32, listed: i32, how: Pick, dice: &mut Dice) -> Vec<i32> {
    let complete = (position + 1) / size;
    let mut row: Vec<i32> = match how {
        Pick::None => Vec::new(),
        Pick::All => (0..complete).collect(),
        Pick::Some => {
            let count = complete.min(listed).min(1 + dice.below(listed));
            let mut row = Vec::new();
            while (row.len() as i32) < count {
                let group = dice.below(complete);
                if !row.contains(&group) {
                    row.push(group);
                }
            }
            row
        }
    };
    assert!(row.len() as i32 <= listed, "{} groups in a row of {listed}", row.len());
    for i in (1..row.len()).rev() {
        row.swap(i, dice.below(i as i32 + 1) as usize);
    }
    let padding = vec![-1 - dice.below(3); listed as usize - row.len()];
    match position % 2 {
        0 => [row, padding].concat(),
        _ => [padding, row].concat(),
    }
}

/// The positions the token at `position` reads: its listed groups' and its unfinished group's.
fn read_by(position: i32, size: i32, row: &[i32]) -> Vec<i32> {
    let mut positions: Vec<i32> = row.iter().filter(|&&g| g >= 0).flat_map(|&g| g * size..(g + 1) * size).collect();
    positions.extend((position + 1) / size * size..=position);
    positions
}

struct Piece {
    sequence: usize,
    tokens: i32,
    /// Whether the span reads every position (`SelectedGroups::every`)
    every: bool,
}

fn piece(sequence: usize, tokens: i32) -> Piece {
    Piece { sequence, tokens, every: false }
}

/// A long prompt beside a short one, decoding beside a prompt, decoding alone, a decoding
/// sequence that is not first, and chunks that take the sequences past several blocks.
fn mixed_steps() -> Vec<Vec<Piece>> {
    vec![
        vec![piece(0, 37), piece(1, 5)],
        vec![piece(0, 1), piece(1, 40), piece(2, 3)],
        vec![piece(0, 1), piece(1, 1), piece(2, 1)],
        vec![piece(2, 1), piece(1, 1), piece(0, 30)],
        vec![piece(1, 1)],
        vec![piece(2, 67), piece(0, 2)],
    ]
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    heads: i32,
    kv_heads: i32,
    dim: i32,
    block: i32,
    /// Positions in a group
    size: i32,
    /// Groups in a row
    listed: i32,
    dtype: Dtype,
}

const SMALL: Shape = Shape { heads: 8, kv_heads: 2, dim: 64, block: 16, size: 4, listed: 6, dtype: Dtype::Float32 };

/// What a difference may be: float32 through and through, or keys and values kept in 16 bits,
/// where a result of this size is a few steps of the type away.
fn tolerance(dtype: Dtype) -> f32 {
    match dtype {
        Dtype::Float32 => 2e-5,
        _ => 2e-2,
    }
}

/// Runs steps of several sequences with fresh random queries, keys and values at every step,
/// checks every token's output against attention over what it reads of the sequence's keys so
/// far, and returns the outputs of all steps.
fn run_steps(
    steps: &[Vec<Piece>],
    shape: Shape,
    how: Pick,
    read: GroupRead,
    quantization: Option<Quantization>,
    seed: u64,
) -> Vec<Array> {
    let Shape { heads, kv_heads, dim, block, size, listed, dtype } = shape;
    let sequences = 3;
    let layer = LayerCache::Attention { kv_heads, head_dim: dim, dtype, window: None };
    let mut cache = PagedCache::new(vec![layer], block, 96, 4).unwrap().with_quantization(quantization).unwrap();
    // what the cache keeps of a key: the layer's element type
    let kept = |a: Array| a.astype(dtype).unwrap().astype(Dtype::Float32).unwrap();
    let scale = 1.0 / (dim as f32).sqrt();
    let mut dice = Dice(seed);
    let mut tables: Vec<Vec<u32>> = vec![Vec::new(); sequences];
    let mut positions = vec![0i32; sequences];
    let mut keys: Vec<Option<Array>> = vec![None; sequences];
    let mut values: Vec<Option<Array>> = vec![None; sequences];
    let mut outputs = Vec::new();
    for (number, step) in steps.iter().enumerate() {
        let mut batch = Batch::new(block);
        let mut rows: Vec<Vec<i32>> = Vec::new();
        let mut reads: Vec<Vec<i32>> = Vec::new();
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
                let row = pick(position, size, listed, if piece.every { Pick::None } else { how }, &mut dice);
                reads.push(match piece.every {
                    true => (0..=position).collect(),
                    false => read_by(position, size, &row),
                });
                rows.push(row);
            }
        }
        let count = batch.len() as i32;
        let base = seed + 10 * number as u64;
        let (q, k, v) = (
            random(&[count, heads, dim], base),
            random(&[count, kv_heads, dim], base + 1),
            random(&[count, kv_heads, dim], base + 2),
        );
        let every: Vec<bool> = step.iter().map(|piece| piece.every).collect();
        let out = {
            let mut view = cache.view(&batch).unwrap();
            let flat: Vec<i32> = rows.iter().flatten().copied().collect();
            let groups = Array::from_i32(&flat, &[count, listed]).unwrap();
            let marks: &[bool] = if every.iter().any(|&e| e) { &every } else { &[] };
            let selected = SelectedGroups { groups: &groups, size, every: marks, read };
            view.attend_groups(0, &q, &k, &v, &Attend::new(scale), &selected).unwrap()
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
                let allowed: Vec<bool> = (0..context).map(|k| reads[row].contains(&k)).collect();
                let expected = reference(
                    &kept(q.at(0, row as i32).unwrap()),
                    keys[s].as_ref().unwrap(),
                    values[s].as_ref().unwrap(),
                    &allowed,
                    scale,
                );
                let error = worst(&out.at(0, row as i32).unwrap(), &expected);
                assert!(
                    error <= tolerance(dtype),
                    "step {number}, sequence {s}, position {position}, {how:?}, {read:?}: off by {error}"
                );
            }
            positions[s] += piece.tokens;
        }
        outputs.push(out);
    }
    outputs
}

fn rows(query_group: i32, simdgroups: i32, partitions: i32) -> GroupRead {
    GroupRead::InPlace(Some(GroupLayout { kernel: GroupKernel::Rows, query_group, simdgroups, partitions }))
}

fn matrices(query_group: i32, simdgroups: i32, partitions: i32) -> GroupRead {
    GroupRead::InPlace(Some(GroupLayout { kernel: GroupKernel::Matrices, query_group, simdgroups, partitions }))
}

/// The system's version, as `(major, minor)`.
fn system() -> (i32, i32) {
    let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "kern.osproductversion"]).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let mut parts = text.trim().split('.').map(|part| part.parse::<i32>().unwrap_or(0));
    (parts.next().unwrap_or(0), parts.next().unwrap_or(0))
}

#[test]
fn the_kernel_by_matrices_runs_on_an_apple_gpu_from_macos_26_2_on() {
    // `selected_matrices_run` runs the kernel to answer, so a kernel that stopped compiling would be
    // left out of the tests here rather than fail them. On an Apple GPU of a system with the matrix
    // primitive it has to run; a virtual GPU's compiler may not build the primitive.
    let gpu = device_info().unwrap().name;
    let (major, minor) = system();
    let runs = selected_matrices_run();
    println!("selected groups | {gpu}, macOS {major}.{minor}: the kernel by matrices runs: {runs}");
    if (major, minor) >= (26, 2) && !gpu.to_lowercase().contains("virtual") {
        assert!(runs, "the kernel by matrices does not run on {gpu}, macOS {major}.{minor}");
    }
}

/// The ways to read a selection that every machine has.
fn reads() -> Vec<GroupRead> {
    let mut reads = vec![
        GroupRead::Auto,
        GroupRead::InPlace(None),
        GroupRead::Mask,
        GroupRead::Gather,
        rows(1, 8, 1),
        rows(2, 4, 1),
        rows(4, 16, 3),
        rows(2, 8, 4),
        rows(1, 4, 9),
    ];
    if selected_matrices_run() {
        reads.extend([matrices(4, 1, 1), matrices(2, 2, 1), matrices(1, 1, 2), matrices(4, 2, 3), matrices(4, 1, 9)]);
    } else {
        println!("selected groups | the kernel by matrices is left out: it does not load or run on this machine");
    }
    reads
}

#[test]
fn selected_groups_are_dense_attention_under_the_mask_of_the_selection() {
    for read in reads() {
        run_steps(&mixed_steps(), SMALL, Pick::Some, read, None, 3000);
        // rows of one group
        run_steps(&mixed_steps(), Shape { listed: 1, ..SMALL }, Pick::Some, read, None, 3100);
    }
}

#[test]
fn keys_and_values_kept_in_16_bits() {
    for dtype in [Dtype::Bfloat16, Dtype::Float16] {
        for read in reads() {
            run_steps(&mixed_steps(), Shape { dtype, ..SMALL }, Pick::Some, read, None, 3200);
        }
    }
}

#[test]
fn heads_of_256_and_sixteen_query_heads() {
    // the shape of a public model with a sparse attention of this kind, with a short list
    let shape = Shape { heads: 16, kv_heads: 2, dim: 256, block: 32, size: 4, listed: 9, dtype: Dtype::Bfloat16 };
    let mut reads = vec![GroupRead::Auto, rows(2, 4, 1), rows(2, 8, 4), rows(1, 8, 2)];
    if selected_matrices_run() {
        reads.extend([matrices(8, 4, 1), matrices(8, 1, 4), matrices(4, 8, 1), matrices(8, 2, 3)]);
    }
    for read in reads {
        run_steps(&mixed_steps(), shape, Pick::Some, read, None, 3300);
        run_steps(&mixed_steps(), Shape { dtype: Dtype::Float32, ..shape }, Pick::Some, read, None, 3400);
    }
}

#[test]
fn with_every_group_listed_it_is_attend() {
    // rows wide enough for every group of the longest sequence
    let shape = Shape { listed: 40, ..SMALL };
    let dense = {
        let steps: Vec<Vec<Piece>> = mixed_steps()
            .into_iter()
            .map(|step| step.into_iter().map(|p| Piece { every: true, ..p }).collect())
            .collect();
        run_steps(&steps, shape, Pick::All, GroupRead::Auto, None, 3500)
    };
    for read in reads() {
        let selected = run_steps(&mixed_steps(), shape, Pick::All, read, None, 3500);
        for (step, (a, b)) in dense.iter().zip(&selected).enumerate() {
            let error = worst(a, b);
            println!("selected groups | every group, {read:?} | step {step} | {error:e}");
            assert!(error <= 4e-5, "step {step}, {read:?}: off by {error}");
        }
    }
}

#[test]
fn spans_that_read_every_position_beside_spans_that_select() {
    let every = |sequence, tokens| Piece { sequence, tokens, every: true };
    let steps = vec![
        vec![every(0, 37), piece(1, 5)],
        vec![piece(0, 1), every(1, 40), piece(2, 3)],
        vec![every(0, 1), every(1, 1), piece(2, 1)],
        vec![piece(2, 1), every(1, 1), every(0, 30)],
        vec![every(1, 1)],
        vec![every(0, 1), piece(2, 50), every(1, 2)],
    ];
    for read in reads() {
        run_steps(&steps, SMALL, Pick::Some, read, None, 3600);
        run_steps(&steps, Shape { dtype: Dtype::Bfloat16, ..SMALL }, Pick::Some, read, None, 3700);
    }
}

#[test]
fn a_token_that_lists_nothing_reads_its_unfinished_group_or_nothing() {
    // with no group listed, the token at the end of a group reads nothing and gets zeros
    for read in reads() {
        if read == GroupRead::Mask || read == GroupRead::Gather || read == GroupRead::Auto {
            // MLX's attention over no allowed key is not zeros; a model never asks for it
            continue;
        }
        run_steps(&mixed_steps(), SMALL, Pick::None, read, None, 3800);
    }
}

#[test]
fn groups_of_one_position_and_groups_of_a_whole_block() {
    for read in reads() {
        // a group is a position: nothing is unfinished, and a token reads itself only if listed
        run_steps(&mixed_steps(), Shape { size: 1, listed: 12, ..SMALL }, Pick::Some, read, None, 3900);
        run_steps(&mixed_steps(), Shape { size: 16, listed: 3, ..SMALL }, Pick::Some, read, None, 4000);
        run_steps(&mixed_steps(), Shape { size: 2, listed: 33, ..SMALL }, Pick::Some, read, None, 4100);
    }
}

/// One sequence in pools of the test's own, for `selected_group_attention` itself.
struct Pools {
    keys: Array,
    values: Array,
    tables: Array,
}

/// Pools of `blocks` blocks in which the sequence's `i`th block is block `blocks - 1 - i`.
fn pools(keys: &Array, values: &Array, block: i32) -> Pools {
    let (kv_heads, count, dim) = (keys.shape()[0], keys.shape()[1], keys.shape()[2]);
    let blocks = count / block;
    let order: Vec<i32> = (0..blocks).rev().collect();
    let index = Array::from_i32(&order, &[blocks]).unwrap();
    let pool = |rows: &Array| {
        // [kv_heads, count, dim] -> [blocks, kv_heads, block, dim], then the blocks reversed
        let by_block = rows.reshape(&[kv_heads, blocks, block, dim]).unwrap().transpose_axes(&[1, 0, 2, 3]).unwrap();
        by_block.take(&index, 0).unwrap().contiguous().unwrap()
    };
    Pools { keys: pool(keys), values: pool(values), tables: Array::from_i32(&order, &[1, blocks]).unwrap() }
}

fn layouts() -> Vec<GroupLayout> {
    let mut layouts = vec![
        GroupLayout { kernel: GroupKernel::Rows, query_group: 2, simdgroups: 4, partitions: 1 },
        GroupLayout { kernel: GroupKernel::Rows, query_group: 1, simdgroups: 8, partitions: 5 },
    ];
    if selected_matrices_run() {
        layouts.push(GroupLayout { kernel: GroupKernel::Matrices, query_group: 4, simdgroups: 1, partitions: 1 });
        layouts.push(GroupLayout { kernel: GroupKernel::Matrices, query_group: 4, simdgroups: 2, partitions: 5 });
    }
    layouts
}

#[test]
fn exact_ties_share_the_weight() {
    // every key the same: every score ties, and the result is the mean of the values read
    let (heads, kv_heads, dim, block, size) = (8, 2, 64, 16, 4);
    let count = 64;
    let one = random(&[kv_heads, 1, dim], 1);
    let keys = one.broadcast_to(&[kv_heads, count, dim]).unwrap().contiguous().unwrap();
    let values = random(&[kv_heads, count, dim], 2);
    let made = pools(&keys, &values, block);
    let position = 61;
    let groups = [3, 0, -1, 9, 14, -2];
    let read = read_by(position, size, &groups);
    let allowed: Vec<bool> = (0..count).map(|k| read.contains(&k)).collect();
    for zero_query in [false, true] {
        let query = match zero_query {
            true => Array::zeros(&[1, heads, dim], Dtype::Float32).unwrap(),
            false => random(&[1, heads, dim], 3),
        };
        let expected = reference(&query.at(0, 0).unwrap(), &keys, &values, &allowed, 0.125);
        // the mean of the values read, per key head
        let picked = Array::from_i32(&read, &[read.len() as i32]).unwrap();
        let mean = values.take(&picked, 1).unwrap().mean(Some(1), false).unwrap();
        for layout in layouts() {
            let out = selected_group_attention(
                &query,
                &made.keys,
                &made.values,
                &made.tables,
                &Array::from_i32(&[0, position], &[1, 2]).unwrap(),
                &Array::from_i32(&groups, &[1, groups.len() as i32]).unwrap(),
                size,
                &GroupOptions { scale: 0.125, layout: Some(layout) },
            )
            .unwrap();
            let error = worst(&out.at(0, 0).unwrap(), &expected);
            assert!(error <= 2e-5, "ties, {layout:?}, zero query {zero_query}: off by {error}");
            for head in 0..heads {
                let error =
                    worst(&out.at(0, 0).unwrap().at(0, head).unwrap(), &mean.at(0, head / (heads / kv_heads)).unwrap());
                assert!(error <= 2e-5, "ties, {layout:?}, head {head}: {error} from the mean of the values");
            }
        }
    }
}

#[test]
fn groups_at_the_edges_of_blocks_and_queries_at_every_offset() {
    let (heads, kv_heads, dim, block, size) = (8, 2, 64, 16, 4);
    let count = 96;
    let keys = random(&[kv_heads, count, dim], 11);
    let values = random(&[kv_heads, count, dim], 12);
    let made = pools(&keys, &values, block);
    // queries at the first and last positions of groups and of blocks; lists that hold the
    // first and last groups of blocks, the group just completed, and nothing
    let positions = [3, 4, 14, 15, 16, 17, 31, 32, 47, 63, 64, 79, 80, 94, 95];
    let listed = 7;
    let mut dice = Dice(77);
    let (mut rows, mut picked, mut reads) = (Vec::new(), Vec::new(), Vec::new());
    for (i, &position) in positions.iter().enumerate() {
        let complete = (position + 1) / size;
        let mut row = vec![0, 3, 4, 7, 8, complete - 1, -1];
        row.retain(|&g| g < complete);
        row.sort();
        row.dedup();
        if i % 5 == 4 {
            row.clear();
        }
        for j in (1..row.len()).rev() {
            row.swap(j, dice.below(j as i32 + 1) as usize);
        }
        row.resize(listed, -1);
        reads.push(read_by(position, size, &row));
        rows.extend([0, position]);
        picked.extend(row);
    }
    let n = positions.len() as i32;
    let queries = random(&[n, heads, dim], 13);
    for layout in layouts() {
        let out = selected_group_attention(
            &queries,
            &made.keys,
            &made.values,
            &made.tables,
            &Array::from_i32(&rows, &[n, 2]).unwrap(),
            &Array::from_i32(&picked, &[n, listed as i32]).unwrap(),
            size,
            &GroupOptions { scale: 0.125, layout: Some(layout) },
        )
        .unwrap();
        for (i, &position) in positions.iter().enumerate() {
            let allowed: Vec<bool> = (0..count).map(|k| reads[i].contains(&k)).collect();
            let expected = reference(&queries.at(0, i as i32).unwrap(), &keys, &values, &allowed, 0.125);
            let error = worst(&out.at(0, i as i32).unwrap(), &expected);
            assert!(error <= 2e-5, "position {position}, {layout:?}: off by {error}");
        }
    }
}

#[test]
fn what_is_not_read_in_place_says_so() {
    let (heads, kv_heads, dim, block) = (8, 2, 64, 16);
    let attention = |window| LayerCache::Attention { kv_heads, head_dim: dim, dtype: Dtype::Float32, window };
    let attend = |cache: &mut PagedCache, size: i32, read: GroupRead, every: &[bool]| {
        let table = [0u32];
        let mut batch = Batch::new(block);
        batch
            .push(BatchSequence {
                tokens: &[0; 6],
                position: 0,
                table: &table,
                slot: 0,
                fresh: true,
                sample: true,
                bidirectional: &[],
            })
            .unwrap();
        let (q, k) = (random(&[6, heads, dim], 1), random(&[6, kv_heads, dim], 2));
        let groups = Array::from_i32(&[-1; 12], &[6, 2]).unwrap();
        let selected = SelectedGroups { groups: &groups, size, every, read };
        let mut view = cache.view(&batch).unwrap();
        view.attend_groups(0, &q, &k, &k, &Attend::new(0.125), &selected).map(|_| ())
    };
    // keys and values kept packed: read under a mask or gathered, not in place
    let packed = Some(Quantization::Affine { group_size: 32, bits: 8 });
    let mut cache = PagedCache::new(vec![attention(None)], block, 4, 1).unwrap().with_quantization(packed).unwrap();
    cache.allocate().unwrap();
    let error = attend(&mut cache, 4, GroupRead::InPlace(None), &[]).unwrap_err();
    assert!(error.to_string().contains("packed"), "{error}");
    attend(&mut cache, 4, GroupRead::Auto, &[]).unwrap();
    attend(&mut cache, 4, GroupRead::Mask, &[]).unwrap();
    // a group size that does not divide the block, marks for another number of spans, a window
    let mut cache = PagedCache::new(vec![attention(None)], block, 4, 1).unwrap();
    cache.allocate().unwrap();
    assert!(attend(&mut cache, 3, GroupRead::Auto, &[]).is_err());
    assert!(attend(&mut cache, 4, GroupRead::Auto, &[true, false]).is_err());
    attend(&mut cache, 4, GroupRead::Auto, &[true]).unwrap();
    let mut cache = PagedCache::new(vec![attention(Some(8))], block, 4, 1).unwrap();
    cache.allocate().unwrap();
    assert!(attend(&mut cache, 4, GroupRead::Auto, &[]).is_err());
}

#[test]
fn packed_keys_and_values_are_read_through_their_positions() {
    let packed = Some(Quantization::Affine { group_size: 32, bits: 8 });
    // against the same selection over keys and values kept as they are: 8 bits apart
    for read in [GroupRead::Auto, GroupRead::Mask, GroupRead::Gather] {
        let plain = run_steps_loose(&mixed_steps(), SMALL, read, None);
        let kept = run_steps_loose(&mixed_steps(), SMALL, read, packed);
        for (step, (a, b)) in plain.iter().zip(&kept).enumerate() {
            let error = worst(a, b);
            assert!(error <= 0.1, "step {step}, {read:?}: packed is {error} from plain");
            assert!(error > 0.0, "step {step}, {read:?}: packed is the same as plain");
        }
    }
}

/// The outputs of the steps, not checked against the reference.
fn run_steps_loose(
    steps: &[Vec<Piece>],
    shape: Shape,
    read: GroupRead,
    quantization: Option<Quantization>,
) -> Vec<Array> {
    let Shape { heads, kv_heads, dim, block, size, listed, dtype } = shape;
    let layer = LayerCache::Attention { kv_heads, head_dim: dim, dtype, window: None };
    let mut cache = PagedCache::new(vec![layer], block, 96, 4).unwrap().with_quantization(quantization).unwrap();
    let mut dice = Dice(5000);
    let mut tables: Vec<Vec<u32>> = vec![Vec::new(); 3];
    let mut positions = [0i32; 3];
    let mut outputs = Vec::new();
    for (number, step) in steps.iter().enumerate() {
        let mut batch = Batch::new(block);
        let mut rows: Vec<i32> = Vec::new();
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
                rows.extend(pick(position, size, listed, Pick::Some, &mut dice));
            }
            positions[piece.sequence] = end;
        }
        let count = batch.len() as i32;
        let base = 6000 + 10 * number as u64;
        let (q, k, v) = (
            random(&[count, heads, dim], base),
            random(&[count, kv_heads, dim], base + 1),
            random(&[count, kv_heads, dim], base + 2),
        );
        let out = {
            let mut view = cache.view(&batch).unwrap();
            let groups = Array::from_i32(&rows, &[count, listed]).unwrap();
            let selected = SelectedGroups { groups: &groups, size, every: &[], read };
            view.attend_groups(0, &q, &k, &v, &Attend::new(0.125), &selected).unwrap()
        };
        let mut arrays = cache.arrays();
        arrays.push(&out);
        mlx_rt::eval_all(&arrays).unwrap();
        outputs.push(out);
    }
    outputs
}
