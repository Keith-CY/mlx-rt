//! Attention of one query per sequence over keys and values kept in blocks: the decode step of a
//! batch, reading the cache through each sequence's block table instead of gathering it first.
//!
//! The kernel is laid out as MLX's `sdpa_vector` (vendor/mlx/mlx/backend/metal/kernels/sdpa_vector.h,
//! MIT license): a threadgroup of 32 simdgroups per query head, each simdgroup taking every 32nd
//! key with its 32 lanes splitting the head's features, a softmax kept online per simdgroup, then
//! the simdgroups combined through threadgroup memory. What differs: a key's address comes from the
//! block table, a sequence's keys can be split over several threadgroups (partitions, combined
//! afterwards with a few plain operations, as vLLM's PagedAttention v2 does for long contexts), and
//! the options of a layer are there: a sliding window, a soft cap of the scores, sinks.
use std::sync::OnceLock;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::kernel::{KernelSource, Launch, MetalKernel, TemplateArg};

const SOURCE: &str = r#"
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int VPT = HD / BD;

    const int heads = params[0];
    const int kv_heads = params[1];
    const int table_width = params[2];
    const int window = params[3];
    const float scale = fparams[0];
    const float cap = fparams[1];

    const int rowhead = threadgroup_position_in_grid.y;
    const int part = threadgroup_position_in_grid.z;
    const int parts = threadgroups_per_grid.z;
    const int row = rowhead / heads;
    const int head = rowhead % heads;
    const int kvh = head / (heads / kv_heads);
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

    float q[VPT];
    float o[VPT];
    auto qp = queries + (size_t(row) * heads + head) * HD + lane * VPT;
    for (int i = 0; i < VPT; i++) {
        q[i] = scale * float(qp[i]);
        o[i] = 0.0f;
    }
    float m = -FLT_MAX;
    float s = 0.0f;
    auto table = tables + size_t(row) * table_width;
    for (int j = k0 + group; j < k1; j += BN) {
        const int block = table[j / BS];
        const size_t at = ((size_t(block) * kv_heads + kvh) * BS + (j % BS)) * HD + lane * VPT;
        float score = 0.0f;
        for (int i = 0; i < VPT; i++) {
            score += q[i] * float(keys[at + i]);
        }
        score = simd_sum(score);
        if (cap > 0.0f) {
            score = cap * precise::tanh(score / cap);
        }
        const float next = max(m, score);
        const float fade = exp(m - next);
        const float weight = exp(score - next);
        m = next;
        s = s * fade + weight;
        for (int i = 0; i < VPT; i++) {
            o[i] = o[i] * fade + weight * float(values[at + i]);
        }
    }

    threadgroup float group_max[BN];
    threadgroup float group_sum[BN];
    threadgroup float exchange[BN * BD];
    if (lane == 0) {
        group_max[group] = m;
        group_sum[group] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float theirs = group_max[lane];
    const float top = simd_max(theirs);
    const float factor = group_sum[lane] > 0.0f ? exp(theirs - top) : 0.0f;
    const float total = simd_sum(group_sum[lane] * factor);
    for (int i = 0; i < VPT; i++) {
        exchange[lane * BD + group] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sum = simd_sum(exchange[group * BD + lane] * factor);
        o[i] = total > 0.0f ? sum / total : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const size_t slot = (size_t(row) * heads + head) * parts + part;
    if (lane == 0) {
        for (int i = 0; i < VPT; i++) {
            out[slot * HD + group * VPT + i] = o[i];
        }
    }
    if (lane == 0 && group == 0) {
        maxs[slot] = top;
        sums[slot] = total;
    }
"#;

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
}

/// Whether [`paged_attention`] takes a head of this size.
pub fn supports(head_dim: i32) -> bool {
    head_dim > 0 && head_dim % 32 == 0 && head_dim <= 512
}

/// How many threadgroups split one query head's keys: enough threadgroups for the GPU, with at
/// least 512 keys in each.
fn partitions(rows_times_heads: i32, longest: i32) -> i32 {
    let wanted = (256 + rows_times_heads - 1) / rows_times_heads.max(1);
    let most = (longest + 511) / 512;
    wanted.min(most).clamp(1, 64)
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
    let parts = options.partitions.unwrap_or_else(|| partitions(rows * heads, longest)).max(1);
    let table_width = tables.shape().get(1).copied().unwrap_or(0);
    let params = Array::from_i32(&[heads, kv_heads, table_width, options.window.unwrap_or(0)], &[4])?;
    let fparams = Array::from_f32(&[options.scale, options.soft_cap.unwrap_or(0.0)], &[2])?;
    let launch = Launch {
        grid: [1024, rows * heads, parts],
        threadgroup: [1024, 1, 1],
        outputs: &[
            (&[rows, heads, parts, head_dim], Dtype::Float32),
            (&[rows, heads, parts], Dtype::Float32),
            (&[rows, heads, parts], Dtype::Float32),
        ],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("HD", TemplateArg::Int(head_dim)),
            ("BS", TemplateArg::Int(block_size)),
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
    if parts == 1 && options.sinks.is_none() {
        return out.reshape(&[rows, heads, head_dim])?.astype(dtype);
    }
    // each partition's output is normalized by its own sum: weigh them by their share
    let top = maxs.max(Some(2), true)?;
    let weights = sums.mul(&maxs.sub(&top)?.exp()?)?;
    let mut total = weights.sum(Some(2), false)?;
    if let Some(sinks) = options.sinks {
        let sinks = sinks.astype(Dtype::Float32)?.reshape(&[1, heads])?;
        total = total.add(&sinks.sub(&top.squeeze_axes(&[2])?)?.exp()?)?;
    }
    let mixed = out.mul(&weights.expand_dims(3)?)?.sum(Some(2), false)?;
    mixed.div(&total.expand_dims(2)?)?.astype(dtype)
}
