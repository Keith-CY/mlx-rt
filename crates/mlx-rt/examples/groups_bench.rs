//! Attention in which every query reads the positions of its selected groups and its own
//! unfinished group (`CacheView::attend_groups`): in place by the kernel by rows and the kernel
//! by matrices, against a mask over every position and gathered rows, and against attention
//! over every position.
//!
//! ```sh
//! cargo run --release -p mlx-rt --example groups_bench -- check              # differences, small sizes
//! cargo run --release -p mlx-rt --example groups_bench -- chunk [n] [spread] # n queries, by context
//! cargo run --release -p mlx-rt --example groups_bench -- decode [spread]    # 1 query, by context
//! cargo run --release -p mlx-rt --example groups_bench -- layouts [n] [ctx]  # the kernels' layouts
//! ```
//!
//! One layer of 16 query heads over 2 key heads of 256 in bfloat16, blocks of 32. A query at
//! position `p` lists up to 512 groups of 4 positions among the groups complete at `p`, and reads
//! its own unfinished group up to itself: 2,051 positions at most, the selection of public
//! models with a sparse attention of this kind. Which groups: `even`, spread evenly over the
//! context; or `recent`, the last 128 groups and 384 picked at random among the older ones, as a
//! scorer that favours what was just read would.
use std::time::Instant;

use mlx_rt::serve::{
    selected_matrices_available, selected_matrices_run, Attend, Batch, BatchSequence, GroupKernel, GroupLayout,
    GroupRead, LayerCache, PagedCache, SelectedGroups,
};
use mlx_rt::{eval_all, memory, random, Array, Dtype, Error, Result};

const HEADS: i32 = 16;
const KV_HEADS: i32 = 2;
const DIM: i32 = 256;
const BLOCK: i32 = 32;
const GROUP: i32 = 4;
const GROUPS: i32 = 512;

fn normal(shape: &[i32], dtype: Dtype, seed: u64) -> Result<Array> {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed)?))?.astype(dtype)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Spread {
    Even,
    Recent,
}

/// The groups the query at `position` lists, 512 at most, padded with -1.
fn listed(position: i32, spread: Spread, state: &mut u64) -> Vec<i32> {
    let finished = (position + 1) / GROUP;
    let picked = finished.min(GROUPS);
    let mut groups: Vec<i32> = match spread {
        _ if finished <= GROUPS => (0..finished).collect(),
        Spread::Even => (0..picked).map(|j| (j as i64 * finished as i64 / picked as i64) as i32).collect(),
        Spread::Recent => {
            let recent = 128;
            let mut groups: Vec<i32> = (finished - recent..finished).collect();
            // the others: one at random in each of 384 even stretches of the older groups
            let (older, others) = ((finished - recent) as u64, (GROUPS - recent) as u64);
            for j in 0..others {
                *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let (low, high) = (j * older / others, ((j + 1) * older / others).max(j * older / others + 1));
                groups.push((low + (*state >> 33) % (high - low)) as i32);
            }
            groups
        }
    };
    groups.resize(GROUPS as usize, -1);
    groups
}

/// One sequence of `context` positions in a paged cache, and a step of `tokens` more.
struct Case {
    cache: PagedCache,
    table: Vec<u32>,
    groups: Array,
    q: Array,
    k: Array,
    v: Array,
    context: i32,
    tokens: i32,
}

impl Case {
    fn new(context: i32, tokens: i32, dtype: Dtype, spread: Spread) -> Result<Case> {
        let blocks = (context + tokens + BLOCK - 1) / BLOCK;
        let layer = LayerCache::Attention { kv_heads: KV_HEADS, head_dim: DIM, dtype, window: None };
        let mut cache = PagedCache::new(vec![layer], BLOCK, blocks as u32, 1)?;
        let table: Vec<u32> = (0..blocks).filter_map(|_| cache.allocate()).collect();
        // filled a few thousand blocks at a time, so that the fill is not held whole
        let mut at = 0;
        while at < blocks {
            let n = (blocks - at).min(1024);
            let filled = normal(&[2, n, KV_HEADS, BLOCK, DIM], dtype, 100 + at as u64)?;
            let contents: Vec<Vec<Array>> = (0..n)
                .map(|b| Ok(vec![filled.at(0, 0)?.at(0, b)?, filled.at(0, 1)?.at(0, b)?]))
                .collect::<Result<_>>()?;
            cache.write_blocks(&table[at as usize..(at + n) as usize], &contents)?;
            eval_all(&cache.arrays())?;
            at += n;
        }
        let mut state = 9u64;
        let picked: Vec<i32> =
            (context..context + tokens).flat_map(|position| listed(position, spread, &mut state)).collect();
        let case = Case {
            cache,
            table,
            groups: Array::from_i32(&picked, &[tokens, GROUPS])?,
            q: normal(&[tokens, HEADS, DIM], dtype, 1)?,
            k: normal(&[tokens, KV_HEADS, DIM], dtype, 2)?,
            v: normal(&[tokens, KV_HEADS, DIM], dtype, 3)?,
            context,
            tokens,
        };
        eval_all(&[&case.groups, &case.q, &case.k, &case.v])?;
        Ok(case)
    }

    /// A step, evaluated: the step's keys and values written, then the attention. `None` reads
    /// every position (`attend`).
    fn run(&mut self, read: Option<GroupRead>) -> Result<Array> {
        let ids = vec![0u32; self.tokens as usize];
        let mut batch = Batch::new(BLOCK);
        batch.push(BatchSequence {
            tokens: &ids,
            position: self.context,
            table: &self.table,
            slot: 0,
            fresh: false,
            sample: true,
            bidirectional: &[],
        })?;
        let options = Attend::new(1.0 / (DIM as f32).sqrt());
        let out = {
            let mut view = self.cache.view(&batch)?;
            match read {
                None => view.attend(0, &self.q, &self.k, &self.v, &options)?,
                Some(read) => {
                    let selected = SelectedGroups { groups: &self.groups, size: GROUP, every: &[], read };
                    view.attend_groups(0, &self.q, &self.k, &self.v, &options, &selected)?
                }
            }
        };
        let mut arrays = self.cache.arrays();
        arrays.push(&out);
        eval_all(&arrays)?;
        Ok(out)
    }
}

struct Timing {
    min: f64,
    median: f64,
    max: f64,
    /// The most memory MLX held during the rounds over what it held before them, in MB
    peak: f64,
}

fn time(rounds: usize, run: &mut dyn FnMut() -> Result<()>) -> Result<Timing> {
    for _ in 0..3 {
        run()?;
    }
    let before = memory::active()?;
    memory::reset_peak()?;
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let start = Instant::now();
        run()?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    let peak = memory::peak()?.saturating_sub(before) as f64 / (1 << 20) as f64;
    times.sort_by(f64::total_cmp);
    Ok(Timing { min: times[0], median: times[times.len() / 2], max: times[times.len() - 1], peak })
}

fn cell(t: &Timing) -> String {
    format!("{:8.3} ({:.3}..{:.3}) {:5.0} MB", t.median, t.min, t.max, t.peak)
}

/// The largest absolute difference of two results, and the largest absolute value of the first.
fn difference(a: &Array, b: &Array) -> Result<(f32, f32)> {
    let (a, b) = (a.astype(Dtype::Float32)?, b.astype(Dtype::Float32)?);
    Ok((a.sub(&b)?.abs()?.max(None, false)?.item_f32()?, a.abs()?.max(None, false)?.item_f32()?))
}

fn rows(query_group: i32, simdgroups: i32, partitions: i32) -> GroupRead {
    GroupRead::InPlace(Some(GroupLayout { kernel: GroupKernel::Rows, query_group, simdgroups, partitions }))
}

fn matrices(query_group: i32, simdgroups: i32, partitions: i32) -> GroupRead {
    GroupRead::InPlace(Some(GroupLayout { kernel: GroupKernel::Matrices, query_group, simdgroups, partitions }))
}

fn spread(arg: Option<&String>) -> Spread {
    match arg.map(String::as_str) {
        Some("recent") => Spread::Recent,
        _ => Spread::Even,
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("chunk");
    let by_matrices = selected_matrices_run();
    println!(
        "# the kernel by matrices: {}",
        match (by_matrices, selected_matrices_available()) {
            (true, true) => "runs, on matrix hardware",
            (true, false) => "runs, without matrix hardware",
            _ => "does not run on this system",
        }
    );
    match mode {
        "check" => {
            println!("type     | tokens | context | spread | read                              | against | largest difference | largest value");
            let mut worst = 0.0f32;
            for dtype in [Dtype::Float32, Dtype::Bfloat16] {
                for (context, tokens) in
                    [(0, 64), (1024, 1), (1024, 96), (2048, 64), (4096, 1), (4096, 256), (16384, 1), (8192, 33)]
                {
                    for spread in [Spread::Even, Spread::Recent] {
                        let mut case = Case::new(context, tokens, dtype, spread)?;
                        let masked = case.run(Some(GroupRead::Mask))?;
                        let gathered = case.run(Some(GroupRead::Gather))?;
                        let mut reads = vec![
                            ("auto".to_string(), GroupRead::Auto),
                            ("rows 1x8x1".to_string(), rows(1, 8, 1)),
                            ("rows 2x4x1".to_string(), rows(2, 4, 1)),
                            ("rows 2x8x4".to_string(), rows(2, 8, 4)),
                        ];
                        if by_matrices {
                            reads.push(("matrices 8x4x1".to_string(), matrices(8, 4, 1)));
                            reads.push(("matrices 8x1x4".to_string(), matrices(8, 1, 4)));
                            reads.push(("matrices 4x8x1".to_string(), matrices(4, 8, 1)));
                        }
                        for (name, read) in reads {
                            let out = case.run(Some(read))?;
                            for (against, reference) in [("mask", &masked), ("gather", &gathered)] {
                                let (d, largest) = difference(&out, reference)?;
                                if dtype == Dtype::Float32 && d > 1e-4 {
                                    println!("# float32: {name} against {against}: {d:e}");
                                }
                                println!(
                                    "{:8} | {tokens:6} | {context:7} | {:6} | {name:33} | {against:7} | {d:18.3e} | {largest:.3}",
                                    format!("{dtype:?}"),
                                    format!("{spread:?}")
                                );
                                if dtype == Dtype::Float32 {
                                    worst = worst.max(d);
                                }
                            }
                        }
                    }
                }
            }
            println!("# largest difference in float32: {worst:.3e}");
            if worst.is_nan() || worst > 1e-4 {
                // on matrix hardware MLX's own float32 attention is of reduced precision unless
                // MLX_ENABLE_TF32=0, and is then what differs
                return Err(Error::new("in place differs from the mask in float32 (with MLX_ENABLE_TF32=0?)"));
            }
        }
        "chunk" => {
            let tokens: i32 = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(2048);
            let spread = spread(args.get(2));
            let contexts: Vec<i32> = match args.get(3) {
                Some(list) => list.split(',').filter_map(|c| c.parse().ok()).collect(),
                None => vec![2048, 3072, 4096, 6144, 8192, 16384, 32768],
            };
            println!(
                "# {tokens} queries in one step, bfloat16, groups {spread:?}; ms: median (least..most), peak over held"
            );
            println!("context | every position (attend)         | selected, masked                | in place, by rows               | in place, by matrices           | auto                            | matrices - mask, largest");
            for context in contexts {
                let mut case = Case::new(context, tokens, Dtype::Bfloat16, spread)?;
                let rounds = 10;
                let dense = time(rounds, &mut || case.run(None).map(drop))?;
                let mask = time(rounds, &mut || case.run(Some(GroupRead::Mask)).map(drop))?;
                let by_rows = time(rounds, &mut || case.run(Some(rows(2, 4, 1))).map(drop))?;
                let (by_matrix, d) = match by_matrices {
                    true => {
                        let t = time(rounds, &mut || case.run(Some(matrices(8, 4, 1))).map(drop))?;
                        let (d, _) =
                            difference(&case.run(Some(matrices(8, 4, 1)))?, &case.run(Some(GroupRead::Mask))?)?;
                        (cell(&t), format!("{d:.3e}"))
                    }
                    false => (format!("{:31}", "-"), "-".to_string()),
                };
                let auto = time(rounds, &mut || case.run(Some(GroupRead::Auto)).map(drop))?;
                println!(
                    "{context:7} | {} | {} | {} | {by_matrix} | {} | {d}",
                    cell(&dense),
                    cell(&mask),
                    cell(&by_rows),
                    cell(&auto)
                );
            }
        }
        "decode" => {
            let spread = spread(args.get(1));
            println!("# 1 query, bfloat16, groups {spread:?}; ms: median (least..most), peak over held");
            println!("context | every position (paged kernel)   | selected, gathered              | in place, by rows 2x8x16        | in place, the layout picked     | auto                            | in place - gather, largest");
            for context in [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072] {
                let mut case = Case::new(context, 1, Dtype::Bfloat16, spread)?;
                let rounds = 60;
                let dense = time(rounds, &mut || case.run(None).map(drop))?;
                let gather = time(rounds, &mut || case.run(Some(GroupRead::Gather)).map(drop))?;
                let in_place = time(rounds, &mut || case.run(Some(rows(2, 8, 16))).map(drop))?;
                let by_matrix = cell(&time(rounds, &mut || case.run(Some(GroupRead::InPlace(None))).map(drop))?);
                let auto = time(rounds, &mut || case.run(Some(GroupRead::Auto)).map(drop))?;
                let (d, _) =
                    difference(&case.run(Some(GroupRead::InPlace(None)))?, &case.run(Some(GroupRead::Gather))?)?;
                println!(
                    "{context:7} | {} | {} | {} | {by_matrix} | {} | {d:.3e}",
                    cell(&dense),
                    cell(&gather),
                    cell(&in_place),
                    cell(&auto)
                );
            }
        }
        "layouts" => {
            let tokens: i32 = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(2048);
            let context: i32 = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(16384);
            println!(
                "# {tokens} queries at a context of {context}, bfloat16; ms: median (least..most), peak over held"
            );
            println!("kernel   | heads together | simdgroups | partitions | time");
            let mut case = Case::new(context, tokens, Dtype::Bfloat16, Spread::Even)?;
            let partitions: &[i32] = if tokens >= 64 { &[1, 2] } else { &[1, 2, 4, 8, 16, 32] };
            let rounds = if tokens >= 64 { 8 } else { 60 };
            if by_matrices {
                let partitions: &[i32] = if tokens >= 64 { &[1, 2, 4] } else { &[1, 4, 16, 32, 64] };
                for query_group in [8, 4] {
                    for simdgroups in [1, 2, 4, 8] {
                        for &parts in partitions {
                            let read = matrices(query_group, simdgroups, parts);
                            let t = time(rounds, &mut || case.run(Some(read)).map(drop))?;
                            println!("matrices | {query_group:14} | {simdgroups:10} | {parts:10} | {}", cell(&t));
                        }
                    }
                }
            }
            for query_group in [1, 2, 4] {
                for simdgroups in [4, 8, 16] {
                    for &parts in partitions {
                        let t = time(rounds, &mut || case.run(Some(rows(query_group, simdgroups, parts))).map(drop))?;
                        println!("rows     | {query_group:14} | {simdgroups:10} | {parts:10} | {}", cell(&t));
                    }
                }
            }
        }
        other => return Err(Error::new(format!("{other}: check, chunk, decode or layouts"))),
    }
    Ok(())
}
