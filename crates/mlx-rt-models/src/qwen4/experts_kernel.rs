//! One Metal kernel for the products of a step's experts read from their files: a row of inputs
//! times the packed weights of eight experts, each read where its row of the file lies. With
//! MLX's operation that is one product an expert and a matrix, so a step of one token asks the
//! device for 24 products a layer; with the kernel it asks for two calls, one for the gate and
//! up matrices of the eight experts and one for their down matrices.
//!
//! It computes what MLX's product of one row with an affine-packed matrix computes
//! (`affine_qmv_fast`: `qmv_fast_impl`, `load_vector` and `qdot` in `quantized.h` of MLX, MIT
//! license, Copyright Apple Inc.), bit for bit: the same threads read the same values and add
//! them in the same order. That kernel is the one MLX takes for one row when the inputs are a
//! multiple of its block (512 values at 3, 4 and 5 bits, 256 at 6 and 8) and the outputs a
//! multiple of 8, which is what [`fits`] asks for.
use std::sync::OnceLock;

use mlx_rt::fast::{KernelSource, Launch, MetalKernel, TemplateArg};
use mlx_rt::{Array, Dtype, Error, Quantization, Result};

/// How many experts a call takes: the kernel names the row of each.
pub const EXPERTS: usize = 8;

/// A threadgroup is two groups of 32 threads, each group computing 4 outputs of one product of
/// one expert; every thread reads `VALUES` inputs of each block of `32 * VALUES`.
const SOURCE: &str = r#"
    constexpr int VALUES = ((BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS)) * 2;
    constexpr int BLOCK = VALUES * 32;
    const uint lane = thread_index_in_simdgroup;
    const int pair = threadgroup_position_in_grid.x;
    const int expert = pair % 8;
    const int product = pair / 8;
    const int first = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
    const device uint8_t* row = expert == 0 ? r0 : expert == 1 ? r1 : expert == 2 ? r2 : expert == 3 ? r3
        : expert == 4 ? r4 : expert == 5 ? r5 : expert == 6 ? r6 : r7;
    const int row_bytes = K * BITS / 8;
    const int row_groups = K / GS;
    const device uint8_t* ws = row + (product == 0 ? W0 : W1) + size_t(first) * row_bytes + lane * (VALUES * BITS / 8);
    const device T* scales = (const device T*)(row + (product == 0 ? S0 : S1)) + first * row_groups + lane / (GS / VALUES);
    const device T* biases = (const device T*)(row + (product == 0 ? B0 : B1)) + first * row_groups + lane / (GS / VALUES);
    const device T* xs = x + (EACH ? expert * K : 0) + lane * VALUES;
    float x_thread[VALUES];
    float result[4] = {0};
    for (int k = 0; k < K; k += BLOCK) {
        float sum = 0;
        if (BITS == 3) {
            for (int i = 0; i < VALUES; i += 8) {
                sum += float(xs[i]) + float(xs[i + 1]) + float(xs[i + 2]) + float(xs[i + 3]) + float(xs[i + 4]) +
                    float(xs[i + 5]) + float(xs[i + 6]) + float(xs[i + 7]);
                x_thread[i] = xs[i];
                x_thread[i + 1] = xs[i + 1] / 8.0f;
                x_thread[i + 2] = xs[i + 2] / 64.0f;
                x_thread[i + 3] = xs[i + 3] / 2.0f;
                x_thread[i + 4] = xs[i + 4] / 16.0f;
                x_thread[i + 5] = xs[i + 5] / 128.0f;
                x_thread[i + 6] = xs[i + 6] / 4.0f;
                x_thread[i + 7] = xs[i + 7] / 32.0f;
            }
        } else if (BITS == 4) {
            for (int i = 0; i < VALUES; i += 4) {
                sum += float(xs[i]) + float(xs[i + 1]) + float(xs[i + 2]) + float(xs[i + 3]);
                x_thread[i] = xs[i];
                x_thread[i + 1] = xs[i + 1] / 16.0f;
                x_thread[i + 2] = xs[i + 2] / 256.0f;
                x_thread[i + 3] = xs[i + 3] / 4096.0f;
            }
        } else if (BITS == 5) {
            for (int i = 0; i < VALUES; i += 8) {
                sum += float(xs[i]) + float(xs[i + 1]) + float(xs[i + 2]) + float(xs[i + 3]) + float(xs[i + 4]) +
                    float(xs[i + 5]) + float(xs[i + 6]) + float(xs[i + 7]);
                x_thread[i] = xs[i];
                x_thread[i + 1] = xs[i + 1] / 32.0f;
                x_thread[i + 2] = xs[i + 2] / 4.0f;
                x_thread[i + 3] = xs[i + 3] / 128.0f;
                x_thread[i + 4] = xs[i + 4] / 16.0f;
                x_thread[i + 5] = xs[i + 5] / 2.0f;
                x_thread[i + 6] = xs[i + 6] / 64.0f;
                x_thread[i + 7] = xs[i + 7] / 8.0f;
            }
        } else if (BITS == 6) {
            for (int i = 0; i < VALUES; i += 4) {
                sum += float(xs[i]) + float(xs[i + 1]) + float(xs[i + 2]) + float(xs[i + 3]);
                x_thread[i] = xs[i];
                x_thread[i + 1] = xs[i + 1] / 64.0f;
                x_thread[i + 2] = xs[i + 2] / 16.0f;
                x_thread[i + 3] = xs[i + 3] / 4.0f;
            }
        } else {
            for (int i = 0; i < VALUES; i++) {
                sum += xs[i];
                x_thread[i] = xs[i];
            }
        }
        for (int r = 0; r < 4; r++) {
            const device uint8_t* w = ws + r * row_bytes;
            const float scale = scales[r * row_groups];
            const float bias = biases[r * row_groups];
            float accum = 0;
            if (BITS == 3) {
                for (int i = 0; i < VALUES / 8; i++) {
                    const thread float* xt = x_thread + 8 * i;
                    const device uint8_t* wb = w + 3 * i;
                    accum += (wb[0] & 0x07) * xt[0];
                    accum += (wb[0] & 0x38) * xt[1];
                    accum += (wb[0] & 0xc0) * xt[2];
                    accum += (wb[1] & 0x01) * (xt[2] * 256.0f);
                    accum += (wb[1] & 0x0e) * xt[3];
                    accum += (wb[1] & 0x70) * xt[4];
                    accum += (wb[1] & 0x80) * xt[5];
                    accum += (wb[2] & 0x03) * (xt[5] * 256.0f);
                    accum += (wb[2] & 0x1c) * xt[6];
                    accum += (wb[2] & 0xe0) * xt[7];
                }
            } else if (BITS == 4) {
                const device uint16_t* wh = (const device uint16_t*)w;
                for (int i = 0; i < VALUES / 4; i++) {
                    accum +=
                        (x_thread[4 * i] * (wh[i] & 0x000f) +
                         x_thread[4 * i + 1] * (wh[i] & 0x00f0) +
                         x_thread[4 * i + 2] * (wh[i] & 0x0f00) +
                         x_thread[4 * i + 3] * (wh[i] & 0xf000));
                }
            } else if (BITS == 5) {
                for (int i = 0; i < VALUES / 8; i++) {
                    const thread float* xt = x_thread + 8 * i;
                    const device uint8_t* wb = w + 5 * i;
                    accum += (wb[0] & 0x1f) * xt[0];
                    accum += (wb[0] & 0xe0) * xt[1];
                    accum += (wb[1] & 0x3) * (xt[1] * 256.0f);
                    accum += (wb[1] & 0x7c) * xt[2];
                    accum += (wb[1] & 0x80) * xt[3];
                    accum += (wb[2] & 0xf) * (xt[3] * 256.0f);
                    accum += (wb[2] & 0xf0) * xt[4];
                    accum += (wb[3] & 0x1) * (xt[4] * 256.0f);
                    accum += (wb[3] & 0x3e) * xt[5];
                    accum += (wb[3] & 0xc0) * xt[6];
                    accum += (wb[4] & 0x7) * (xt[6] * 256.0f);
                    accum += (wb[4] & 0xf8) * xt[7];
                }
            } else if (BITS == 6) {
                for (int i = 0; i < VALUES / 4; i++) {
                    const thread float* xt = x_thread + 4 * i;
                    const device uint8_t* wb = w + 3 * i;
                    accum += (wb[0] & 0x3f) * xt[0];
                    accum += (wb[0] & 0xc0) * xt[1];
                    accum += (wb[1] & 0x0f) * (xt[1] * 256.0f);
                    accum += (wb[1] & 0xf0) * xt[2];
                    accum += (wb[2] & 0x03) * (xt[2] * 256.0f);
                    accum += (wb[2] & 0xfc) * xt[3];
                }
            } else {
                for (int i = 0; i < VALUES; i++) {
                    accum += x_thread[i] * w[i];
                }
            }
            result[r] += scale * accum + sum * bias;
        }
        ws += BLOCK * BITS / 8;
        scales += BLOCK / GS;
        biases += BLOCK / GS;
        xs += BLOCK;
    }
    for (int r = 0; r < 4; r++) {
        result[r] = simd_sum(result[r]);
        if (lane == 0) {
            y[size_t(pair) * N + first + r] = static_cast<T>(result[r]);
        }
    }
"#;

fn kernel() -> Result<&'static MetalKernel> {
    static KERNEL: OnceLock<std::result::Result<MetalKernel, Error>> = OnceLock::new();
    let made = KERNEL.get_or_init(|| {
        MetalKernel::new(&KernelSource::new(
            "qwen4_experts_products",
            &["x", "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"],
            &["y"],
            SOURCE,
        ))
    });
    made.as_ref().map_err(Clone::clone)
}

/// How many forms of the kernel were asked for so far ([`MetalKernel::compilations`]): one
/// for each packing, sizes and element type it has run with, and none if it has not run.
pub fn compilations() -> usize {
    kernel().map_or(0, MetalKernel::compilations)
}

/// How many inputs a thread reads of each block: what MLX's kernel reads.
fn values(bits: i32) -> i32 {
    match bits {
        3..=5 => 16,
        _ => 8,
    }
}

/// Whether the kernel computes a product of `inputs` by `outputs` packed as `scheme`: the
/// products for which MLX takes the kernel this one follows, with nothing left over at the end
/// of a row of inputs or of the outputs.
pub fn fits(inputs: i32, outputs: i32, scheme: Quantization) -> bool {
    let Quantization::Affine { group_size, bits } = scheme else { return false };
    let values = values(bits);
    matches!(bits, 3 | 4 | 5 | 6 | 8)
        && group_size > 0
        && group_size % values == 0
        && inputs > 0
        && inputs % (values * 32) == 0
        && inputs % group_size == 0
        // MLX takes other kernels for rows this short
        && inputs != 128
        && inputs != 64
        && outputs > 0
        && outputs % 8 == 0
}

/// Where the weight, the scales and the biases of one packed matrix start in the bytes of a row.
pub type Places = [usize; 3];

/// `x @ W^T` for the matrices at `places` of each of the [`EXPERTS`] `rows`:
/// `[places.len() * 8, outputs]` in `x`'s element type, the first matrix of the eight experts,
/// then the second.
///
/// `x` is one row of `inputs` values that every product takes, or, with `each`, eight rows of
/// which each expert takes its own. `rows` are the experts' rows of a file of rows as arrays of
/// uint8 (`MappedRows::bytes`); a matrix is `[outputs, inputs]` packed as `scheme`, with scales
/// and biases of `x`'s element type. One or two matrices an expert.
pub fn products(
    x: &Array,
    rows: &[Array],
    places: &[Places],
    inputs: i32,
    outputs: i32,
    scheme: Quantization,
    each: bool,
) -> Result<Array> {
    let dtype = x.dtype().ok_or_else(|| Error::new("experts products: no element type"))?;
    let Quantization::Affine { group_size, bits } = scheme else {
        return Err(Error::new("experts products: not packed with scales and biases"));
    };
    let taken = match each {
        true => EXPERTS,
        false => 1,
    };
    // what a matrix takes of a row: its packed weights, and a scale and a bias a group
    let item = dtype.size();
    let weight = outputs as usize * (inputs as usize * bits as usize / 8);
    let groups = outputs as usize * (inputs / group_size.max(1)) as usize * item;
    let within = |row: &Array| {
        row.dtype() == Some(Dtype::Uint8)
            && places.iter().all(|&[w, s, b]| {
                w + weight <= row.len()
                    && s + groups <= row.len()
                    && b + groups <= row.len()
                    && s % item == 0
                    && b % item == 0
            })
    };
    let fitting = fits(inputs, outputs, scheme)
        && matches!(dtype, Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32)
        && rows.len() == EXPERTS
        && matches!(places.len(), 1 | 2)
        && x.len() == taken * inputs as usize
        && rows.iter().all(within)
        && places.iter().flatten().all(|&place| place <= i32::MAX as usize);
    if !fitting {
        return Err(Error::new(format!(
            "experts products: inputs {:?} of {dtype:?}, {} rows, {} matrices of {outputs} by {inputs}, {scheme:?}",
            x.shape(),
            rows.len(),
            places.len()
        )));
    }
    let pairs = (places.len() * EXPERTS) as i32;
    let [w0, s0, b0] = places[0];
    let [w1, s1, b1] = places[places.len() - 1];
    let int = |value: usize| TemplateArg::Int(value as i32);
    let launch = Launch {
        grid: [32 * pairs, 2 * (outputs / 8), 1],
        threadgroup: [32, 2, 1],
        outputs: &[(&[pairs, outputs], dtype)],
        template: &[
            ("T", TemplateArg::Dtype(dtype)),
            ("GS", TemplateArg::Int(group_size)),
            ("BITS", TemplateArg::Int(bits)),
            ("K", TemplateArg::Int(inputs)),
            ("N", TemplateArg::Int(outputs)),
            ("EACH", TemplateArg::Bool(each)),
            ("W0", int(w0)),
            ("S0", int(s0)),
            ("B0", int(b0)),
            ("W1", int(w1)),
            ("S1", int(s1)),
            ("B1", int(b1)),
        ],
        init_value: None,
    };
    let mut inputs_of: Vec<&Array> = vec![x];
    inputs_of.extend(rows);
    let mut out = kernel()?.call(&inputs_of, &launch)?;
    out.pop().ok_or_else(|| Error::new("experts products: no output"))
}
