//! Attention of every query over groups of positions it lists, read in place from keys and values
//! kept in blocks: no rows are gathered, no mask and no matrix of scores over the sequence exist,
//! and the cost does not depend on the length of the sequence.
//!
//! What a model's layer uses whose queries each read the best groups of positions by a score of
//! its own, and the unfinished group they are in. Two kernels compute the same thing:
//!
//! - **By rows** ([`GroupKernel::Rows`]): one threadgroup per (query, key head, a few query
//!   heads) and partition; each simdgroup takes every `n`th listed group, its 32 lanes splitting
//!   the head's features, with a softmax kept online per simdgroup in float32 and the simdgroups
//!   combined through threadgroup memory. The layout of MLX's `sdpa_vector`
//!   (vendor/mlx/mlx/backend/metal/kernels/sdpa_vector.h, MIT license, Copyright Apple Inc.), as
//!   [`paged_attention`](super::paged_attention) has it. Right for a few queries, where the GPU
//!   is short of work: a query's list can be split over many threadgroups.
//! - **By matrices** ([`GroupKernel::Matrices`]): one threadgroup per (query, key head, up to 8
//!   query heads) and partition, which walks the listed keys 32 at a time: the scores of the
//!   heads against the 32 keys and then the weighted sum of the 32 values are products of small
//!   matrices done by Metal's matrix primitive (`matmul2d` of MetalPerformancePrimitives, in
//!   16 x 32 tiles), with a softmax kept online in float32 between them. Its simdgroups split
//!   the head's features and add their parts of the scores through threadgroup memory, as MLX's
//!   own attention kernel for GPUs with matrix hardware does for wide heads over contiguous keys
//!   (vendor/mlx/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h and
//!   steel/attn/nax.h, MIT license, Copyright Apple Inc.). A key's address comes from the list
//!   of groups and the block table. Right for many queries on such a GPU
//!   ([`matrices_available`]).
//!
//! [`CacheView::attend_groups`](super::CacheView::attend_groups) calls this for the spans of a
//! step that read selected groups.
use std::sync::OnceLock;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::kernel::{KernelSource, Launch, MetalKernel, TemplateArg};
use crate::metal::device_info;

const ROWS_SOURCE: &str = r#"
    constexpr int BD = 32;
    constexpr int VPT = HD / BD;

    const int heads = params[0];
    const int kv_heads = params[1];
    const int table_width = params[2];
    const float scale = fparams[0];

    const int per_key = heads / kv_heads / QG;
    const int index = threadgroup_position_in_grid.y;
    const int part = threadgroup_position_in_grid.z;
    const int parts = threadgroups_per_grid.z;
    const int row = index / (kv_heads * per_key);
    const int kvh = (index / per_key) % kv_heads;
    const int first_head = kvh * (heads / kv_heads) + (index % per_key) * QG;
    const int lane = thread_index_in_simdgroup;
    const int group = simdgroup_index_in_threadgroup;

    const int sequence = rows[2 * row];
    const int position = rows[2 * row + 1];
    const int complete = (position + 1) / GS;
    auto table = tables + size_t(sequence) * table_width;
    auto listed = picked + size_t(row) * NG;
    // this partition's share of the listed groups; the first also reads the unfinished group
    const int share = (NG + parts - 1) / parts;
    const int g0 = min(NG, part * share);
    const int g1 = min(NG, g0 + share);
    const int items = (g1 - g0) + (part == 0 ? GS - 1 : 0);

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
    for (int item = group; item < items; item += BN) {
        int first;
        int count;
        if (item < g1 - g0) {
            const int chosen = listed[g0 + item];
            if (chosen < 0) {
                continue;
            }
            first = chosen * GS;
            count = GS;
        } else {
            first = complete * GS + (item - (g1 - g0));
            if (first > position) {
                continue;
            }
            count = 1;
        }
        // a group lies in one block: the group size divides the block size
        const int block = table[first / BS];
        const size_t at = ((size_t(block) * kv_heads + kvh) * BS + (first % BS)) * HD + lane * VPT;
        for (int c = 0; c < count; c++) {
            float k[VPT];
            float v[VPT];
            for (int i = 0; i < VPT; i++) {
                k[i] = float(keys[at + size_t(c) * HD + i]);
                v[i] = float(values[at + size_t(c) * HD + i]);
            }
            for (int g = 0; g < QG; g++) {
                float score = 0.0f;
                for (int i = 0; i < VPT; i++) {
                    score += q[g][i] * k[i];
                }
                score = simd_sum(score);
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

const MATRICES_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Where the `item`th key of a query's list is in the pools, in elements, and whether the query
// reads it: the listed groups' positions in order, then the positions of the unfinished group.
// A key that is not read has the address of one that exists.
template <typename Listed, typename Table>
inline size_t mlx_rt_selected_key(
    int item, int listed_keys, bool with_tail, int gs, int bs, int hd, int kv_heads, int kvh,
    int complete, int position, Listed listed, Table table, thread bool& valid) {
    int at;
    if (item < listed_keys) {
        const int chosen = listed[item / gs];
        valid = chosen >= 0;
        at = max(chosen, 0) * gs + item % gs;
    } else {
        at = complete * gs + (item - listed_keys);
        valid = with_tail && at <= position;
        at = min(at, position);
    }
    return ((size_t(table[at / bs]) * kv_heads + kvh) * bs + (at % bs)) * hd;
}
"#;

/// One threadgroup per (query, key head, `QG` query heads, partition), of `WN` simdgroups that
/// each take `HD / WN` of the head's features: a simdgroup multiplies its features of the queries
/// by those of 32 keys, the simdgroups add their parts of the scores through threadgroup memory,
/// and each then adds the weighted values to its own features of the result. Splitting the
/// features keeps what a thread holds in registers small. Every simdgroup of a threadgroup sees
/// the same keys, so they skip the same tiles.
///
/// The heads are the rows of a 16 x 32 tile and the keys its columns. Where a lane's elements
/// are in a tile is written out, so that every loop is over constants. There are two
/// arrangements, and `WIDE` says which: on matrix hardware with relaxed precision a lane has
/// rows `fm` and `fm + 8` and four columns in a row from `fn` (and the four 16 further in a
/// 16 x 32 tile), as MLX's kernels take it; otherwise rows `fm` and `fm + 8` and columns `cb`,
/// `cb + 1` and those 8 further (and 16 and 24 further). It is checked against what the
/// primitive says: a lane for which it is otherwise writes NaN.
const MATRICES_SOURCE: &str = r#"
    constexpr int TK = 32;
    constexpr int FS = HD / WN;
    constexpr int TV = FS / 32;

    const int heads = params[0];
    const int kv_heads = params[1];
    const int table_width = params[2];
    const float scale = fparams[0];

    const int per_key = heads / kv_heads / QG;
    const int index = threadgroup_position_in_grid.y;
    const int part = threadgroup_position_in_grid.z;
    const int parts = threadgroups_per_grid.z;
    const int row = index / (kv_heads * per_key);
    const int kvh = (index / per_key) % kv_heads;
    const int first_head = kvh * (heads / kv_heads) + (index % per_key) * QG;
    const int lane = thread_index_in_simdgroup;
    const int w = simdgroup_index_in_threadgroup;
    // the row of the tiles this lane has (and the one 8 below), and its first column; the lanes
    // of a row differ in bits 0 and 3
    const int fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const int c0 = WIDE ? 4 * (lane & 1) + 8 * ((lane >> 3) & 1) : 2 * (lane & 1) + 4 * ((lane >> 3) & 1);
    const bool used = fm < QG;
    // of the 8 elements of a 16 x 16 tile and the 16 of a 16 x 32 tile: the column less c0, and
    // whether the row is fm + 8
    #define COL8(i) (WIDE ? ((i) & 3) : ((i) & 1) + 8 * (((i) >> 1) & 1))
    #define COL16(i) (WIDE ? 16 * ((i) >> 3) + ((i) & 3) : ((i) & 1) + 8 * (((i) >> 1) & 3))
    #define LOW16(i) (WIDE ? (((i) >> 2) & 1) : ((i) >> 3))
    // the element of a 16 x 32 tile that is the lane's `e`th of row fm, and for an element which
    // of the lane's 8 columns it is in
    #define OWN16(e) (WIDE ? (e) + 4 * ((e) >> 2) : (e))
    #define NTH16(i) (WIDE ? ((i) & 3) + 4 * ((i) >> 3) : ((i) & 7))

    const int sequence = rows[2 * row];
    const int position = rows[2 * row + 1];
    const int complete = (position + 1) / GS;
    auto table = tables + size_t(sequence) * table_width;
    const int share = (NG + parts - 1) / parts;
    const int g0 = min(NG, part * share);
    const int g1 = min(NG, g0 + share);
    auto listed = picked + size_t(row) * NG + g0;
    const int listed_keys = (g1 - g0) * GS;
    const bool with_tail = part == 0;
    const int items = listed_keys + (with_tail ? GS - 1 : 0);
    // this simdgroup's features of the lane's head of the query, for a lane that has a head
    auto query = queries + (size_t(row) * heads + first_head + (used ? fm : 0)) * HD + w * FS + c0;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, false, RELAXED,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    // scores: heads x features times features x keys
    auto sa = op.template get_left_input_cooperative_tensor<T, T, float>();
    auto sb = op.template get_right_input_cooperative_tensor<T, T, float>();
    auto sc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(sa)>, metal::remove_addrspace_t<decltype(sb)>, float>();
    // values: heads x keys times keys x features
    auto va = op.template get_left_input_cooperative_tensor<float, T, float>();
    auto vb = op.template get_right_input_cooperative_tensor<float, T, float>();
    auto vc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(va)>, metal::remove_addrspace_t<decltype(vb)>, float>();

    bool sound = sa.get_capacity() == 8 && va.get_capacity() == 8 && sb.get_capacity() == 16 &&
        vb.get_capacity() == 16 && sc.get_capacity() == 16 && vc.get_capacity() == 16;
    for (ushort i = 0; i < 8; i++) {
        const int col = c0 + COL8(i);
        const int at = fm + 8 * (i >> 2);
        auto a = sa.get_multidimensional_index(i);
        auto b = va.get_multidimensional_index(i);
        sound = sound && sa.is_valid_element(i) && va.is_valid_element(i) && a[0] == col && a[1] == at &&
            b[0] == col && b[1] == at;
    }
    for (ushort i = 0; i < 16; i++) {
        const int col = c0 + COL16(i);
        const int at = fm + 8 * LOW16(i);
        auto a = sb.get_multidimensional_index(i);
        auto b = vb.get_multidimensional_index(i);
        auto c = sc.get_multidimensional_index(i);
        auto d = vc.get_multidimensional_index(i);
        sound = sound && sb.is_valid_element(i) && vb.is_valid_element(i) && sc.is_valid_element(i) &&
            vc.is_valid_element(i) && a[0] == col && a[1] == at && b[0] == col && b[1] == at &&
            c[0] == col && c[1] == at && d[0] == col && d[1] == at;
    }

    threadgroup float exchange[WN * 32 * 8];
    float o[TV][16];
    for (ushort t = 0; t < TV; t++) {
        for (ushort i = 0; i < 16; i++) {
            o[t][i] = 0.0f;
        }
    }
    float top = -FLT_MAX;
    float total = 0.0f;

    for (int first = 0; first < items; first += TK) {
        // the 8 keys this lane has its head's scores of: the columns of its elements of row fm.
        // Of each it reads features fm and fm + 8 of every 16
        size_t key_at[8];
        bool seen[8];
        uint any = 0;
        for (ushort e = 0; e < 8; e++) {
            const int item = first + c0 + COL16(OWN16(e));
            bool valid;
            key_at[e] = mlx_rt_selected_key(
                item, listed_keys, with_tail, GS, BS, HD, kv_heads, kvh, complete, position, listed, table, valid) +
                w * FS + fm;
            seen[e] = valid && item < items;
            any |= seen[e] ? 1u : 0u;
        }
        if (simd_or(any) == 0u) {
            continue;
        }
        for (ushort i = 0; i < 16; i++) {
            sc[i] = 0.0f;
        }
        for (int d = 0; d < FS; d += 16) {
            for (ushort i = 0; i < 8; i++) {
                sa[i] = (used && i < 4) ? query[d + COL8(i)] : static_cast<T>(0.0f);
            }
            for (ushort i = 0; i < 16; i++) {
                sb[i] = keys[key_at[NTH16(i)] + d + 8 * LOW16(i)];
            }
            op.run(sa, sb, sc);
        }
        // the lane's head against its 8 keys: the sum of every simdgroup's part, added in the
        // same order by all
        float score[8];
        for (ushort e = 0; e < 8; e++) {
            score[e] = sc[OWN16(e)];
        }
        if (WN > 1) {
            for (ushort e = 0; e < 8; e++) {
                exchange[(w * 32 + lane) * 8 + e] = score[e];
                score[e] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (ushort p = 0; p < WN; p++) {
                for (ushort e = 0; e < 8; e++) {
                    score[e] += exchange[(p * 32 + lane) * 8 + e];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // the softmax of the head, kept online with the three lanes that have its other keys
        float local = -FLT_MAX;
        for (ushort e = 0; e < 8; e++) {
            score[e] *= scale;
            local = seen[e] ? max(local, score[e]) : local;
        }
        local = max(local, simd_shuffle_xor(local, ushort(1)));
        local = max(local, simd_shuffle_xor(local, ushort(8)));
        const float next = max(top, local);
        const float fade = exp(top - next);
        top = next;
        float sum = 0.0f;
        for (ushort e = 0; e < 8; e++) {
            score[e] = (seen[e] && used) ? exp(score[e] - next) : 0.0f;
            sum += score[e];
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        total = total * fade + sum;
        for (ushort t = 0; t < TV; t++) {
            for (ushort i = 0; i < 16; i++) {
                o[t][i] *= fade;
            }
        }
        for (ushort h = 0; h < 2; h++) {
            // the weights of the lane's head for its 4 keys of this half
            for (ushort i = 0; i < 8; i++) {
                va[i] = i < 4 ? score[4 * h + i] : 0.0f;
            }
            // the 2 keys of this half this lane has values of: rows fm and fm + 8
            size_t value_at[2];
            for (ushort r = 0; r < 2; r++) {
                bool valid;
                value_at[r] = mlx_rt_selected_key(
                    first + 16 * h + fm + 8 * r, listed_keys, with_tail, GS, BS, HD, kv_heads, kvh, complete,
                    position, listed, table, valid) + w * FS + c0;
            }
            for (ushort t = 0; t < TV; t++) {
                for (ushort i = 0; i < 16; i++) {
                    vb[i] = values[value_at[LOW16(i)] + 32 * t + COL16(i)];
                    vc[i] = o[t][i];
                }
                op.run(va, vb, vc);
                for (ushort i = 0; i < 16; i++) {
                    o[t][i] = vc[i];
                }
            }
        }
    }

    if (used) {
        const size_t slot = (size_t(row) * heads + first_head + fm) * parts + part;
        const float bad = sound ? 0.0f : NAN;
        for (ushort t = 0; t < TV; t++) {
            for (ushort e = 0; e < 8; e++) {
                out[slot * HD + w * FS + 32 * t + c0 + COL16(OWN16(e))] =
                    static_cast<OT>((total > 0.0f ? o[t][OWN16(e)] / total : 0.0f) + bad);
            }
        }
        if (w == 0 && c0 == 0) {
            maxs[slot] = top;
            sums[slot] = total;
        }
    }
    #undef COL8
    #undef COL16
    #undef LOW16
    #undef OWN16
    #undef NTH16
"#;

/// The partitions of a head combined, each weighed by its share of the softmax's sum.
const COMBINE: &str = r#"
    const int parts = params[0];
    const int index = thread_position_in_grid.y;
    const int e = thread_position_in_grid.x;
    const size_t base = size_t(index) * parts;
    float top = -FLT_MAX;
    for (int p = 0; p < parts; p++) {
        top = max(top, maxs[base + p]);
    }
    float total = 0.0f;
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

const INPUTS: &[&str] = &["queries", "keys", "values", "tables", "rows", "picked", "params", "fparams"];
const OUTPUTS: &[&str] = &["out", "maxs", "sums"];

fn rows_kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, Error>> = OnceLock::new();
    let made = KERNEL
        .get_or_init(|| MetalKernel::new(&KernelSource::new("mlx_rt_selected_rows", INPUTS, OUTPUTS, ROWS_SOURCE)));
    made.as_ref().map_err(Clone::clone)
}

fn matrices_kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, Error>> = OnceLock::new();
    let made = KERNEL.get_or_init(|| {
        MetalKernel::new(&KernelSource {
            header: MATRICES_HEADER,
            ..KernelSource::new("mlx_rt_selected_matrices", INPUTS, OUTPUTS, MATRICES_SOURCE)
        })
    });
    made.as_ref().map_err(Clone::clone)
}

fn combine_kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, Error>> = OnceLock::new();
    let made = KERNEL.get_or_init(|| {
        MetalKernel::new(&KernelSource::new(
            "mlx_rt_selected_combine",
            &["partial", "maxs", "sums", "params"],
            &["out"],
            COMBINE,
        ))
    });
    made.as_ref().map_err(Clone::clone)
}

/// Which of the two kernels reads the selected groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupKernel {
    /// Threads that each take a share of a key's features: any Apple GPU, right for a few queries.
    Rows,
    /// Metal's matrix primitive over 32 keys at a time: right for many queries on a GPU with
    /// matrix hardware ([`matrices_available`]). It runs on other GPUs too, slowly, where
    /// [`matrices_run`] says it does.
    Matrices,
}

/// How a call of [`selected_group_attention`] is laid out. It changes how fast, not what is
/// listed or read; results of different layouts differ by rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupLayout {
    pub kernel: GroupKernel,
    /// Query heads of one key head served together, a divisor of the query heads per key head:
    /// a threadgroup of either kernel: at most `32 * 32 / head_dim` for [`GroupKernel::Rows`], at
    /// most 8 for [`GroupKernel::Matrices`]
    pub query_group: i32,
    /// Simdgroups per threadgroup. For [`GroupKernel::Rows`] each takes a share of the listed
    /// groups, with `simdgroups * head_dim` at most 7680. For [`GroupKernel::Matrices`] each
    /// takes `head_dim / simdgroups` of the features, a multiple of 32 and at most 256
    pub simdgroups: i32,
    /// Threadgroups that split one query's list, combined afterwards
    pub partitions: i32,
}

/// Whether the GPU has the matrix hardware [`GroupKernel::Matrices`] is made for, and the system
/// the compiler that knows it: an Apple GPU of generation 17 or later (18 for the phone
/// architecture) on macOS 26.2 or later, which is where MLX uses its own matrix kernels. And
/// whether the kernel, run once on a few keys in each element type, found the primitive's tiles
/// arranged as it takes them: where it did not, this is false and nothing picks the kernel.
pub fn matrices_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| matrix_hardware() && matrices_sound())
}

/// The GPU's generation, as [`matrices_available`] asks, and whether the kernel runs at all
/// ([`matrices_run`]).
fn matrix_hardware() -> bool {
    static HARDWARE: OnceLock<bool> = OnceLock::new();
    *HARDWARE.get_or_init(|| {
        let Ok(info) = device_info() else { return false };
        // `applegpu_g17g`: the generation, then a letter for the architecture
        let name = info.architecture;
        let Some(at) = name.rfind('g').and_then(|last| name[..last].rfind('g')) else { return false };
        let digits: String = name[at + 1..].chars().take_while(char::is_ascii_digit).collect();
        let Ok(generation) = digits.parse::<i32>() else { return false };
        let least = if name.ends_with('p') { 18 } else { 17 };
        generation >= least && matrices_run()
    })
}

/// Whether the kernel by matrices gives numbers on this machine: [`matrices_once`] in each element
/// type. A lane that finds a tile arranged otherwise than the kernel was compiled for writes NaN.
fn matrices_sound() -> bool {
    let sound = |dtype: Dtype| -> Result<bool> {
        // every value is 1, so every output is
        Ok(matrices_once(dtype)?.iter().all(|v| (v - 1.0).abs() < 1e-3))
    };
    [Dtype::Bfloat16, Dtype::Float16, Dtype::Float32].into_iter().all(|dtype| sound(dtype).unwrap_or(false))
}

/// The kernel by matrices run and evaluated once: one query of 8 heads over 36 keys and values
/// of ones in `dtype`, its outputs in float32. An error where the kernel does not compile or load.
///
/// The layout is given, so nothing here asks [`matrices_available`]; in float32 the kernel's
/// template does not ask [`matrix_hardware`] either, so [`matrices_run`] can take this inside it.
fn matrices_once(dtype: Dtype) -> Result<Vec<f32>> {
    let (heads, dim, block) = (8, 64, 32);
    let queries = Array::ones(&[1, heads, dim], dtype)?;
    let pool = Array::ones(&[2, 1, block, dim], dtype)?;
    let tables = Array::from_i32(&[1, 0], &[1, 2])?;
    let rows = Array::from_i32(&[0, 38], &[1, 2])?;
    let groups = Array::from_i32(&[0, 1, 2, 3, 4, 5, 6, 7, 8], &[1, 9])?;
    let layout = GroupLayout { kernel: GroupKernel::Matrices, query_group: 8, simdgroups: 2, partitions: 1 };
    let options = GroupOptions { scale: 0.125, layout: Some(layout) };
    let out = selected_group_attention(&queries, &pool, &pool, &tables, &rows, &groups, 4, &options)?;
    out.astype(Dtype::Float32)?.to_vec_f32()
}

/// Whether [`GroupKernel::Matrices`] runs at all on this machine: the system's Metal compiler has
/// the matrix primitive from macOS 26.2 on, and the kernel, run once on a few keys in float32,
/// compiles, loads and evaluates. Where the GPU's compiler cannot build the primitive (that of a
/// virtual Metal device, for one) this is false. Whether the numbers it gives are right is not
/// asked. Without the hardware ([`matrices_available`]) the kernel is slow.
///
/// The first call runs the kernel and waits for it; later calls return what it found.
pub fn matrices_run() -> bool {
    static RUNS: OnceLock<bool> = OnceLock::new();
    *RUNS.get_or_init(|| system_at_least(26, 2) && matrices_once(Dtype::Float32).is_ok())
}

/// Whether the system's version is at least `major.minor`, from `kern.osproductversion`.
fn system_at_least(major: i32, minor: i32) -> bool {
    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            old: *mut std::ffi::c_void,
            old_len: *mut usize,
            new: *mut std::ffi::c_void,
            new_len: usize,
        ) -> std::ffi::c_int;
    }
    let mut buffer = [0u8; 64];
    let mut len = buffer.len();
    // SAFETY: the name is a C string, and the buffer is as long as `len` says
    let status = unsafe {
        sysctlbyname(c"kern.osproductversion".as_ptr(), buffer.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0)
    };
    if status != 0 {
        return false;
    }
    let text = String::from_utf8_lossy(&buffer[..len.min(buffer.len())]);
    let mut parts = text.trim_end_matches('\0').split('.').map(|p| p.trim().parse::<i32>().unwrap_or(0));
    let found = (parts.next().unwrap_or(0), parts.next().unwrap_or(0));
    found >= (major, minor)
}

/// Whether [`selected_group_attention`] takes heads of `head_dim` features in pools of blocks of
/// `block_size` positions for groups of `group_size`: a head that is a multiple of 32 and at most
/// 512, and a group size that divides the block size.
pub fn supports(head_dim: i32, block_size: i32, group_size: i32) -> bool {
    head_dim > 0 && head_dim % 32 == 0 && head_dim <= 512 && group_size > 0 && block_size % group_size == 0
}

/// Whether [`GroupKernel::Matrices`] takes heads of `head_dim` features: what [`supports`] asks.
fn matrices_take(head_dim: i32) -> bool {
    head_dim > 0 && head_dim % 32 == 0 && head_dim <= 512
}

/// The layout for `rows` queries of `heads` query heads over `kv_heads` key heads, each listing
/// `groups` groups of `group_size`.
///
/// Measured on an Apple M6 with 16 query heads over 2 key heads of 256 in bfloat16, 512 groups of
/// 4 (`examples/groups_bench.rs`, docs/bench/qwen4-kernels). On matrix hardware the kernel by
/// matrices is ahead for any number of queries, from 1 (0.16 ms against 0.18 ms by rows) to
/// 2,048 (20 ms against 49 ms): all the query heads of a key head together, 64 features to a
/// simdgroup, and for a few queries the list split until there are a few hundred threadgroups.
/// Elsewhere by rows, the list split the same way.
pub fn layout(rows: i32, heads: i32, kv_heads: i32, head_dim: i32, groups: i32, group_size: i32) -> GroupLayout {
    let per_key = (heads / kv_heads.max(1)).max(1);
    let keys = groups * group_size + group_size - 1;
    if matrices_available() && matrices_take(head_dim) {
        let query_group = (1..=per_key.min(8)).rev().find(|g| per_key % g == 0).unwrap_or(1);
        let threadgroups = (rows * kv_heads * (per_key / query_group)).max(1);
        // 64 features to a simdgroup where the head divides so, 32 otherwise
        let simdgroups = if head_dim % 64 == 0 { head_dim / 64 } else { head_dim / 32 };
        // at least two tiles of keys to a partition
        let wanted = (THREADGROUPS + threadgroups - 1) / threadgroups;
        let partitions = wanted.min(keys / 64).min(groups).clamp(1, 32);
        return GroupLayout { kernel: GroupKernel::Matrices, query_group, simdgroups, partitions };
    }
    // by rows: two query heads of a key head together where there are that many, 8 simdgroups
    // for a few queries and 4 for many, and at least 128 keys to a partition
    let most = (32 / (head_dim / 32).max(1)).max(1);
    let query_group = [2, 1].into_iter().find(|g| per_key % g == 0 && *g <= most).unwrap_or(1);
    let threadgroups = (rows * kv_heads * (per_key / query_group)).max(1);
    let wanted = (THREADGROUPS + threadgroups - 1) / threadgroups;
    let partitions = wanted.min((keys + 127) / 128).clamp(1, groups.max(1));
    let simdgroups = match threadgroups * partitions >= 2048 {
        true => 4,
        false => 8,
    };
    let simdgroups = simdgroups.min(7680 / head_dim.max(1)).max(1);
    GroupLayout { kernel: GroupKernel::Rows, query_group, simdgroups, partitions }
}

/// How many threadgroups [`layout`] splits a few queries' lists into, so that the GPU has work.
const THREADGROUPS: i32 = 256;

/// The options of [`selected_group_attention`].
#[derive(Clone, Copy, Debug)]
pub struct GroupOptions {
    /// What the scores are multiplied by
    pub scale: f32,
    /// `None` picks ([`layout`])
    pub layout: Option<GroupLayout>,
}

/// Attention of every query over the groups of positions it lists and the unfinished group it is
/// in, read in place from pools of blocks.
///
/// `queries` `[rows, heads, head_dim]`; `keys` and `values` the pools `[blocks, kv_heads,
/// block_size, head_dim]` in a floating-point type; `tables` `[sequences, width]` int32 block
/// numbers, the `i`th of a row holding positions `i * block_size` and on; `rows` `[rows, 2]`
/// int32, the row of `tables` a query's sequence has and the query's position in it; `groups`
/// `[rows, n]` int32, the groups a query reads: group `g` is positions `g * group_size` to
/// `(g + 1) * group_size - 1`, a negative entry is none. Besides them a query at position `p`
/// reads the positions from `(p + 1) / group_size * group_size` to `p`: the group it is in while
/// that is unfinished. Returns `[rows, heads, head_dim]` in the element type of the pools; a
/// query that reads nothing gets zeros.
///
/// Not checked, since the arrays are not evaluated when this is called: that a listed group is
/// complete at the query's position and within the sequence's blocks, and that a group is listed
/// once. A group listed twice counts twice.
#[allow(clippy::too_many_arguments)]
pub fn selected_group_attention(
    queries: &Array,
    keys: &Array,
    values: &Array,
    tables: &Array,
    rows: &Array,
    groups: &Array,
    group_size: i32,
    options: &GroupOptions,
) -> Result<Array> {
    let (q, pool, g) = (queries.shape(), keys.shape(), groups.shape());
    if q.len() != 3 || pool.len() != 4 || q[2] != pool[3] || q[1] % pool[1] != 0 || values.shape() != pool {
        return Err(Error::new(format!(
            "selected attention: queries {q:?} against pools {pool:?} and {:?}",
            values.shape()
        )));
    }
    let (count, heads, head_dim) = (q[0], q[1], q[2]);
    let (kv_heads, block_size) = (pool[1], pool[2]);
    if g.len() != 2 || g[0] != count || g[1] < 1 || rows.shape() != [count, 2] || tables.ndim() != 2 {
        return Err(Error::new(format!(
            "selected attention: groups {g:?}, rows {:?} and tables {:?} for {count} queries",
            rows.shape(),
            tables.shape()
        )));
    }
    if !supports(head_dim, block_size, group_size) {
        return Err(Error::new(format!(
            "selected attention: heads of {head_dim} features in blocks of {block_size} for groups of {group_size}"
        )));
    }
    let dtype = keys.dtype().ok_or_else(|| Error::new("selected attention: a pool without an element type"))?;
    if !matches!(dtype, Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32) || values.dtype() != Some(dtype) {
        return Err(Error::new(format!(
            "selected attention: pools of {dtype:?} and {:?}; one of float16, bfloat16, float32 for both",
            values.dtype()
        )));
    }
    let listed = g[1];
    let per_key = heads / kv_heads;
    let chosen = options.layout.unwrap_or_else(|| layout(count, heads, kv_heads, head_dim, listed, group_size));
    let GroupLayout { kernel, query_group: qg, simdgroups, partitions: parts } = chosen;
    let sound = match kernel {
        GroupKernel::Rows => simdgroups >= 1 && simdgroups * head_dim <= 7680 && qg <= (32 * 32 / head_dim).max(1),
        GroupKernel::Matrices => {
            matrices_take(head_dim)
                && qg <= 8
                && simdgroups >= 1
                && head_dim % (32 * simdgroups) == 0
                && head_dim / simdgroups <= 256
        }
    };
    if !sound || qg < 1 || per_key % qg != 0 || parts < 1 {
        return Err(Error::new(format!(
            "selected attention: {chosen:?} for {per_key} heads of {head_dim} per key head"
        )));
    }
    let direct = parts == 1;
    let out_type = if direct { dtype } else { Dtype::Float32 };
    let params = Array::from_i32(&[heads, kv_heads, tables.shape()[1]], &[3])?;
    let fparams = Array::from_f32(&[options.scale], &[1])?;
    let queries = queries.astype(dtype)?;
    let (tables, rows, groups) =
        (tables.astype(Dtype::Int32)?, rows.astype(Dtype::Int32)?, groups.astype(Dtype::Int32)?);
    let outputs: [(&[i32], Dtype); 3] = [
        (&[count, heads, parts, head_dim], out_type),
        (&[count, heads, parts], Dtype::Float32),
        (&[count, heads, parts], Dtype::Float32),
    ];
    let inputs = [&queries, keys, values, &tables, &rows, &groups, &params, &fparams];
    let threadgroups = count * kv_heads * (per_key / qg);
    let outputs = match kernel {
        GroupKernel::Rows => rows_kernel()?.call(
            &inputs,
            &Launch {
                grid: [32 * simdgroups, threadgroups, parts],
                threadgroup: [32 * simdgroups, 1, 1],
                outputs: &outputs,
                template: &[
                    ("T", TemplateArg::Dtype(dtype)),
                    ("HD", TemplateArg::Int(head_dim)),
                    ("BS", TemplateArg::Int(block_size)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("NG", TemplateArg::Int(listed)),
                    ("QG", TemplateArg::Int(qg)),
                    ("BN", TemplateArg::Int(simdgroups)),
                    ("OT", TemplateArg::Dtype(out_type)),
                ],
                init_value: None,
            },
        )?,
        GroupKernel::Matrices => matrices_kernel()?.call(
            &inputs,
            &Launch {
                grid: [32 * simdgroups, threadgroups, parts],
                threadgroup: [32 * simdgroups, 1, 1],
                outputs: &outputs,
                template: &[
                    ("T", TemplateArg::Dtype(dtype)),
                    ("HD", TemplateArg::Int(head_dim)),
                    ("BS", TemplateArg::Int(block_size)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("NG", TemplateArg::Int(listed)),
                    ("QG", TemplateArg::Int(qg)),
                    ("WN", TemplateArg::Int(simdgroups)),
                    ("OT", TemplateArg::Dtype(out_type)),
                    // float32 keys are multiplied as they are; narrower ones lose nothing to
                    // the primitive's reduced precision, which is what its hardware runs
                    ("RELAXED", TemplateArg::Bool(dtype != Dtype::Float32)),
                    // how the primitive arranges a tile over the lanes: see the kernel
                    ("WIDE", TemplateArg::Bool(dtype != Dtype::Float32 && matrix_hardware())),
                ],
                init_value: None,
            },
        )?,
    };
    let mut outputs = outputs.into_iter();
    let (out, maxs, sums) = match (outputs.next(), outputs.next(), outputs.next()) {
        (Some(out), Some(maxs), Some(sums)) => (out, maxs, sums),
        _ => return Err(Error::new("selected attention: the kernel returned fewer than three outputs")),
    };
    if direct {
        return out.reshape(&[count, heads, head_dim]);
    }
    let params = Array::from_i32(&[parts], &[1])?;
    let launch = Launch {
        grid: [head_dim, count * heads, 1],
        threadgroup: [head_dim.min(256), 1, 1],
        outputs: &[(&[count, heads, head_dim], dtype)],
        template: &[("T", TemplateArg::Dtype(dtype)), ("HD", TemplateArg::Int(head_dim))],
        init_value: None,
    };
    let mut combined = combine_kernel()?.call(&[&out, &maxs, &sums, &params], &launch)?;
    combined.pop().ok_or_else(|| Error::new("selected attention: the combining kernel returned nothing"))
}
