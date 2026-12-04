//! Attention of one query per sequence over keys and values kept in blocks: the decode step of a
//! batch, reading the cache through each sequence's block table instead of gathering it first.
//!
//! The kernel is laid out as MLX's `sdpa_vector` (vendor/mlx/mlx/backend/metal/kernels/sdpa_vector.h,
//! MIT license): a threadgroup of 32 simdgroups, each simdgroup taking every 32nd key with its 32
//! lanes splitting the head's features, a softmax kept online per simdgroup, then the simdgroups
//! combined through threadgroup memory. What differs: a key's address comes from the block table;
//! a threadgroup serves several query heads of one key head, so that a key is read once for all of
//! them (decode attention is bound by reading the cache); a sequence's keys can be split over several threadgroups (partitions, combined
//! afterwards with a few plain operations, as vLLM's PagedAttention v2 does for long contexts), and
//! the options of a layer are there: a sliding window, a soft cap of the scores, sinks.
use std::sync::OnceLock;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::kernel::{KernelSource, Launch, MetalKernel, TemplateArg};

const SOURCE: &str = r#"
    constexpr int BD = 32;
    constexpr int VPT = HD / BD;

    const int heads = params[0];
    const int kv_heads = params[1];
    const int table_width = params[2];
    const int window = params[3];
    const float scale = fparams[0];
    const float cap = fparams[1];

    // a threadgroup serves QG query heads of one key head, and reads each key once for all of them
    const int groups = heads / kv_heads / QG;
    const int index = threadgroup_position_in_grid.y;
    const int part = threadgroup_position_in_grid.z;
    const int parts = threadgroups_per_grid.z;
    const int row = index / (kv_heads * groups);
    const int kvh = (index / groups) % kv_heads;
    const int first_head = kvh * (heads / kv_heads) + (index % groups) * QG;
    const int lane = thread_index_in_simdgroup;
    const int group = simdgroup_index_in_threadgroup;

    const int length = lengths[row];
    const int start = window > 0 ? max(0, length - window) : 0;
    // the keys of this partition, in whole blocks of the range [start, length)
    const int first_block = start / BS;
    const int end_block = (length + BS - 1) / BS;
    const int per = (end_block - first_block + parts - 1) / parts;
    const int b0 = first_block + part * per;
    const int b1 = min(end_block, b0 + per);
    const int k0 = max(start, b0 * BS);
    const int k1 = min(length, b1 * BS);

    float q[QG][VPT];
    float o[QG][VPT];
    float m[QG];
    float s[QG];
    for (int g = 0; g < QG; g++) {
        auto qp = queries + (size_t(row) * heads + first_head + g) * HD + lane * VPT;
        for (int i = 0; i < VPT; i++) {
            q[g][i] = scale * float(qp[i]);
            o[g][i] = 0.0f;
        }
        m[g] = -FLT_MAX;
        s[g] = 0.0f;
    }
    auto table = tables + size_t(row) * table_width;
    for (int j = k0 + group; j < k1; j += BN) {
        const int block = table[j / BS];
        const size_t at = ((size_t(block) * kv_heads + kvh) * BS + (j % BS)) * HD + lane * VPT;
        float k[VPT];
        float v[VPT];
        for (int i = 0; i < VPT; i++) {
            k[i] = float(keys[at + i]);
            v[i] = float(values[at + i]);
        }
        for (int g = 0; g < QG; g++) {
            float score = 0.0f;
            for (int i = 0; i < VPT; i++) {
                score += q[g][i] * k[i];
            }
            score = simd_sum(score);
            if (cap > 0.0f) {
                score = cap * precise::tanh(score / cap);
            }
            const float next = max(m[g], score);
            const float fade = exp(m[g] - next);
            const float weight = exp(score - next);
            m[g] = next;
            s[g] = s[g] * fade + weight;
            for (int i = 0; i < VPT; i++) {
                o[g][i] = o[g][i] * fade + weight * v[i];
            }
        }
    }

    threadgroup float group_max[QG * BN];
    threadgroup float group_sum[QG * BN];
    threadgroup float partial[BN * HD];
    if (lane == 0) {
        for (int g = 0; g < QG; g++) {
            group_max[g * BN + group] = m[g];
            group_sum[g * BN + group] = s[g];
        }
    }
    for (int g = 0; g < QG; g++) {
        for (int i = 0; i < VPT; i++) {
            partial[group * HD + lane * VPT + i] = o[g][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float top = -FLT_MAX;
        for (int b = 0; b < BN; b++) {
            top = max(top, group_max[g * BN + b]);
        }
        float total = 0.0f;
        for (int b = 0; b < BN; b++) {
            const float sum = group_sum[g * BN + b];
            total += sum > 0.0f ? sum * exp(group_max[g * BN + b] - top) : 0.0f;
        }
        const size_t slot = (size_t(row) * heads + first_head + g) * parts + part;
        for (int e = thread_index_in_threadgroup; e < HD; e += BN * BD) {
            float acc = 0.0f;
            for (int b = 0; b < BN; b++) {
                const float sum = group_sum[g * BN + b];
                acc += sum > 0.0f ? partial[b * HD + e] * exp(group_max[g * BN + b] - top) : 0.0f;
            }
            out[slot * HD + e] = static_cast<OT>(total > 0.0f ? acc / total : 0.0f);
        }
        if (thread_index_in_threadgroup == 0) {
            maxs[slot] = top;
            sums[slot] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"#;

/// The partitions of a head combined, each weighed by its share of the softmax's sum, with the sink
/// of the head taking part when there is one.
const COMBINE: &str = r#"
    const int parts = params[0];
    const int heads = params[1];
    const int index = thread_position_in_grid.y;
    const int e = thread_position_in_grid.x;
    const size_t base = size_t(index) * parts;
    float top = -FLT_MAX;
    for (int p = 0; p < parts; p++) {
        top = max(top, maxs[base + p]);
    }
    if (SINKS) {
        top = max(top, float(sinks[index % heads]));
    }
    float total = SINKS ? exp(float(sinks[index % heads]) - top) : 0.0f;
    float acc = 0.0f;
    for (int p = 0; p < parts; p++) {
        const float sum = sums[base + p];
        if (sum > 0.0f) {
            const float weight = sum * exp(maxs[base + p] - top);
            total += weight;
            acc += weight * partial[(base + p) * HD + e];
        }
    }
    out[size_t(index) * HD + e] = static_cast<T>(total > 0.0f ? acc / total : 0.0f);
"#;

fn combine_kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, Error>> = OnceLock::new();
    let made = KERNEL.get_or_init(|| {
        MetalKernel::new(&KernelSource::new(
            "mlx_rt_paged_combine",
            &["partial", "maxs", "sums", "sinks", "params"],
            &["out"],
            COMBINE,
        ))
    });
    made.as_ref().map_err(Clone::clone)
}

fn kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, Error>> = OnceLock::new();
    let made = KERNEL.get_or_init(|| {
        MetalKernel::new(&KernelSource::new(
            "mlx_rt_paged_decode",
            &["queries", "keys", "values", "tables", "lengths", "params", "fparams"],
            &["out", "maxs", "sums"],
            SOURCE,
        ))
    });
    made.as_ref().map_err(Clone::clone)
}

/// The options of [`paged_attention`].
#[derive(Clone, Copy, Debug)]
pub struct PagedOptions<'a> {
    /// What the scores are multiplied by
    pub scale: f32,
    /// Keys older than this many positions are not seen
    pub window: Option<i32>,
    pub soft_cap: Option<f32>,
    /// One score per query head, `[heads]`
    pub sinks: Option<&'a Array>,
    /// Threadgroups per query head; `None` picks
    pub partitions: Option<i32>,
    /// Query heads of one key head served by one threadgroup, a divisor of the query heads per
    /// key head; `None` picks. It changes how fast, not what is computed.
    pub query_group: Option<i32>,
}

/// Whether [`paged_attention`] takes a head of this size.
pub fn supports(head_dim: i32) -> bool {
    head_dim > 0 && head_dim % 32 == 0 && head_dim <= 512
}

/// How many threadgroups split one sequence's keys: about 512 threadgroups in all, with at least
/// 256 keys in each (measured against 256 and 1024, and 128 and 512 keys, on an Apple M6).
fn partitions(threadgroups: i32, longest: i32) -> i32 {
    let (target, keys) = (512, 256);
    let wanted = (target + threadgroups - 1) / threadgroups.max(1);
    let most = (longest + keys - 1) / keys;
    wanted.min(most).clamp(1, 1024)
}

/// Query heads per threadgroup: the widest grouping that still gives the GPU `ENOUGH`
/// threadgroups, where `threadgroups` is how many one query head per threadgroup would give
/// divided by the query heads per key head; with few sequences, narrower groups put more of the
/// GPU to work on them at the cost of reading each key once per group.
fn grouping(threadgroups: i32, per_key: i32, widest: i32) -> i32 {
    const ENOUGH: i32 = 64;
    (1..=widest).rev().find(|g| per_key % g == 0 && threadgroups * (per_key / g) >= ENOUGH).unwrap_or(1)
}

/// Attention of one query per sequence over keys and values in blocks, read through each
/// sequence's block table.
///
/// `queries` `[rows, heads, head_dim]`, one per sequence; `keys` and `values` the pools
/// `[blocks, kv_heads, block_size, head_dim]`; `tables` `[rows, width]` int32 block numbers, the
/// `i`th holding positions `i * block_size` and on; `lengths` `[rows]` int32, the positions each
/// query sees (its own included); `longest` the largest of them, which decides how many
/// threadgroups split a head's keys when `options.partitions` does not say. Returns
/// `[rows, heads, head_dim]` in the element type of the pools. The head size is a multiple of 32
/// ([`supports`]); query heads are a multiple of the key heads, each key head serving a run of
/// query heads.
///
/// [`CacheView::attend`](super::CacheView::attend) calls this for the decoding sequences of a step.
pub fn paged_attention(
    queries: &Array,
    keys: &Array,
    values: &Array,
    tables: &Array,
    lengths: &Array,
    longest: i32,
    options: &PagedOptions<'_>,
) -> Result<Array> {
    let (q, pool) = (queries.shape(), keys.shape());
    if q.len() != 3 || pool.len() != 4 || q[2] != pool[3] || q[1] % pool[1] != 0 {
        return Err(Error::new(format!("paged attention: queries {q:?} against a pool {pool:?}")));
    }
    let (rows, heads, head_dim) = (q[0], q[1], q[2]);
    let (kv_heads, block_size) = (pool[1], pool[2]);
    if !supports(head_dim) {
        return Err(Error::new(format!("paged attention: a head of {head_dim} features is not a multiple of 32")));
    }
    let dtype = keys.dtype().ok_or_else(|| Error::new("paged attention: a pool without an element type"))?;
    let queries = queries.astype(dtype)?;
    // query heads per threadgroup: at most as many of one key head's as keep their accumulators
    // in registers, which reads each key once for all of them
    let per_key = heads / kv_heads;
    let most = (32 / (head_dim / 32)).max(1);
    let widest = (1..=per_key.min(most)).rev().find(|g| per_key % g == 0).unwrap_or(1);
    // The partitions are counted as for the widest groups whatever the grouping, so that the
    // grouping changes nothing computed: a head's result does not depend on the heads beside it.
    let parts =
        options.partitions.unwrap_or_else(|| partitions(rows * kv_heads * (per_key / widest), longest)).max(1);
    let qg = match options.query_group {
        Some(qg) if qg > 0 && per_key % qg == 0 && qg <= most => qg,
        Some(qg) => return Err(Error::new(format!("paged attention: {qg} query heads per threadgroup"))),
        None => grouping(rows * kv_heads * parts, per_key, widest),
    };
    let threadgroups = rows * kv_heads * (per_key / qg);
    // one partition and no sink: the kernel's output is the result
    let direct = parts == 1 && options.sinks.is_none();
    // 8 simdgroups: measured against 4 and 16 on an Apple M6 (`paged_bench`)
    let simdgroups = 8;
    let table_width = tables.shape().get(1).copied().unwrap_or(0);
    let params = Array::from_i32(&[heads, kv_heads, table_width, options.window.unwrap_or(0)], &[4])?;
    let fparams = Array::from_f32(&[options.scale, options.soft_cap.unwrap_or(0.0)], &[2])?;
    let launch = Launch {
        grid: [32 * simdgroups, threadgroups, parts],
        threadgroup: [32 * simdgroups, 1, 1],
        outputs: &[
            (&[rows, heads, parts, head_dim], if direct { dtype } else { Dtype::Float32 }),
            (&[rows, heads, parts], Dtype::Float32),
            (&[rows, heads, parts], Dtype::Float32),
        ],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("HD", TemplateArg::Int(head_dim)),
            ("BS", TemplateArg::Int(block_size)),
            ("QG", TemplateArg::Int(qg)),
            ("BN", TemplateArg::Int(simdgroups)),
            ("OT", TemplateArg::Dtype(if direct { dtype } else { Dtype::Float32 })),
        ],
        init_value: None,
    };
    let tables = tables.astype(Dtype::Int32)?;
    let lengths = lengths.astype(Dtype::Int32)?;
    let mut outputs =
        kernel()?.call(&[&queries, keys, values, &tables, &lengths, &params, &fparams], &launch)?.into_iter();
    let (out, maxs, sums) = match (outputs.next(), outputs.next(), outputs.next()) {
        (Some(out), Some(maxs), Some(sums)) => (out, maxs, sums),
        _ => return Err(Error::new("paged attention: the kernel returned fewer than three outputs")),
    };
    if direct {
        return out.reshape(&[rows, heads, head_dim]);
    }
    // without sinks the combining kernel reads none: any array of float32 stands in, where zeros
    // would be one more operation
    let sinks = match options.sinks {
        Some(sinks) => sinks.astype(Dtype::Float32)?,
        None => sums.clone(),
    };
    let params = Array::from_i32(&[parts, heads], &[2])?;
    let launch = Launch {
        grid: [head_dim, rows * heads, 1],
        threadgroup: [head_dim.min(256), 1, 1],
        outputs: &[(&[rows, heads, head_dim], dtype)],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("HD", TemplateArg::Int(head_dim)),
            ("SINKS", TemplateArg::Bool(options.sinks.is_some())),
        ],
        init_value: None,
    };
    let mut combined = combine_kernel()?.call(&[&out, &maxs, &sums, &sinks, &params], &launch)?;
    combined.pop().ok_or_else(|| Error::new("paged attention: the combining kernel returned nothing"))
}
