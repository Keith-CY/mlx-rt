//! Metal source for kernels that multiply rows of inputs by affine-packed matrices as MLX's
//! kernel for one row does (`qmv_fast_impl`, `load_vector` and `qdot` in `quantized.h` of MLX,
//! MIT license, Copyright Apple Inc.): the same threads read the same values and add them in
//! the same order, so a kernel built from these pieces gives the bits of MLX's product while
//! it computes what comes before or after the product in the same pass.

/// A thread's `VALUES` inputs of a block read into `x_thread`, each divided by the place of its
/// weight in the packed bytes, and their sum in `sum`: `load_vector` of MLX.
pub(crate) const LOAD_X: &str = r#"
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
"#;

/// The packed weights at `w` times `x_thread`, in `accum`: `qdot` of MLX.
pub(crate) const DOT: &str = r#"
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
"#;

/// Metal functions for kernels that compute several packed products, each matrix packed its
/// own way: `packed_block_d` and `packed_block_t` add, for one thread, one block of inputs
/// times 4 rows of a matrix to `result` (the inputs read from an array, or from values the
/// thread computed), and `packed_rows` runs the first over a whole row of inputs. The sums are
/// those of [`LOAD_X`] and [`DOT`]. A row past `last` reads the matrix's row `last`
/// again, as MLX's kernel does where a matrix has fewer than 4 rows left. `dense_rows`
/// is the same for a matrix that is not packed.
pub(crate) fn rows_helpers() -> String {
    const BLOCK_HEAD: &str = r#"
template <typename T, int BITS, int GS>
inline void NAME(const device uint8_t* ws, const device T* scales, const device T* biases, SOURCE T* xs,
                 int row_bytes, int row_groups, int last, thread float* result) {
    constexpr int VALUES = ((BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS)) * 2;
    float x_thread[VALUES];
    float sum = 0;
    {
"#;
    const BLOCK_ROWS: &str = r#"
        for (int r = 0; r < 4; r++) {
            const int src = r < last ? r : last;
            const device uint8_t* w = ws + src * row_bytes;
            const float scale = scales[src * row_groups];
            const float bias = biases[src * row_groups];
            float accum = 0;
"#;
    const BLOCK_TAIL: &str = r#"
            result[r] += scale * accum + sum * bias;
        }
    }
}
"#;
    const WHOLE: &str = r#"
template <typename T, int BITS, int GS>
inline void packed_rows(const device uint32_t* weight, const device T* scale_of, const device T* bias_of,
                        const device T* x, int inputs, size_t first, int last, uint lane, thread float* result) {
    constexpr int VALUES = ((BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS)) * 2;
    constexpr int BLOCK = VALUES * 32;
    const int row_bytes = inputs * BITS / 8;
    const int row_groups = inputs / GS;
    const device uint8_t* ws = (const device uint8_t*)weight + first * row_bytes + lane * (VALUES * BITS / 8);
    const device T* scales = scale_of + first * row_groups + lane / (GS / VALUES);
    const device T* biases = bias_of + first * row_groups + lane / (GS / VALUES);
    const device T* xs = x + lane * VALUES;
    for (int k = 0; k < inputs; k += BLOCK) {
        packed_block_d<T, BITS, GS>(ws, scales, biases, xs, row_bytes, row_groups, last, result);
        ws += BLOCK * BITS / 8;
        scales += BLOCK / GS;
        biases += BLOCK / GS;
        xs += BLOCK;
    }
}
"#;
    // `GEMVKernel` in `gemv.h` of MLX (MIT license, Copyright Apple Inc.) as MLX runs it for
    // one row of inputs: 4 columns a thread of each block of 128, 4 rows a group of 32 threads
    const DENSE: &str = r#"
template <typename T>
inline void dense_rows(const device T* mat, const device T* x, int inputs, uint lane, thread float* result) {
    T inter[4];
    float v_coeff[4];
    for (int bn = lane * 4; bn < inputs; bn += 128) {
        for (int tn = 0; tn < 4; tn++) {
            v_coeff[tn] = static_cast<float>(x[bn + tn]);
        }
        int mat_offset = 0;
        for (int tm = 0; tm < 4; tm++) {
            for (int tn = 0; tn < 4; tn++) {
                inter[tn] = mat[mat_offset + bn + tn];
            }
            for (int tn = 0; tn < 4; tn++) {
                result[tm] += inter[tn] * v_coeff[tn];
            }
            mat_offset += inputs;
        }
    }
    for (int tm = 0; tm < 4; tm++) {
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
            result[tm] += simd_shuffle_down(result[tm], sn);
        }
    }
}
"#;
    let block = |name: &str, source: &str| {
        [&BLOCK_HEAD.replace("NAME", name).replace("SOURCE", source), LOAD_X, BLOCK_ROWS, DOT, BLOCK_TAIL].concat()
    };
    [
        block("packed_block_d", "const device"),
        block("packed_block_t", "const thread"),
        WHOLE.to_string(),
        DENSE.to_string(),
    ]
    .concat()
}
