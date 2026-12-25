//! `addmm` against `alpha * (a @ b) + beta * c` computed on the host, for the biases and the
//! values of alpha and beta that MLX 0.33.0 gets wrong on the GPU: a bias column that is not
//! contiguous under a matrix times a column, alpha 0, and beta 0 with a bias that must not be
//! read. `patches/mlx/0004` and `0005` are the fixes.
use mlx_rt::{addmm, Array, Dtype};

/// `n` values in [-1, 1), the same for a seed on every run.
fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// A product and its bias on the host: `a` is [m, k], `b` is [k, n], and `c` is [cm, cn] with
/// `cm` 1 or m and `cn` 1 or n.
struct Product<'a> {
    a: &'a [f32],
    b: &'a [f32],
    c: &'a [f32],
    m: usize,
    k: usize,
    n: usize,
    cm: usize,
    cn: usize,
}

impl Product<'_> {
    /// `alpha * (a @ b) + beta * c` in float64; a bias scaled by a beta of 0 is not read.
    fn reference(&self, alpha: f32, beta: f32) -> Vec<f32> {
        let Product { a, b, c, m, k, n, cm, cn } = *self;
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let sum: f64 = (0..k).map(|x| a[i * k + x] as f64 * b[x * n + j] as f64).sum();
                let bias = c[(if cm == 1 { 0 } else { i }) * cn + if cn == 1 { 0 } else { j }];
                let bias = if beta == 0.0 { 0.0 } else { beta as f64 * bias as f64 };
                out[i * n + j] = (alpha as f64 * sum + bias) as f32;
            }
        }
        out
    }
}

/// The largest difference between `got` and `want`; a value that is not a number is infinitely far.
fn worst(got: &Array, want: &[f32]) -> f32 {
    let got = got.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).map(|(g, w)| if g.is_finite() { (g - w).abs() } else { f32::INFINITY }).fold(0.0, f32::max)
}

/// What the result may differ by: sums of up to 64 products of values below 1, scaled by up to 2,
/// in float32 and in bfloat16 (8 bits of mantissa).
fn tolerance(dtype: Dtype) -> f32 {
    if dtype == Dtype::Float32 {
        1e-4
    } else {
        0.15
    }
}

fn matrix(values: &[f32], rows: usize, columns: usize, dtype: Dtype) -> Array {
    Array::from_f32(values, &[rows as i32, columns as i32]).unwrap().astype(dtype).unwrap()
}

#[test]
fn a_matrix_times_a_column_takes_its_bias_along_the_rows() {
    let (m, k) = (32, 16);
    let (a, b) = (data(m * k, 1), data(k, 2));
    let bias = data(m, 3);
    let wide = data(m * 8, 4);
    let third: Vec<f32> = (0..m).map(|i| wide[i * 8 + 3]).collect();
    for dtype in [Dtype::Float32, Dtype::Bfloat16] {
        let (am, bm) = (matrix(&a, m, k, dtype), matrix(&b, k, 1, dtype));
        // the same column as it is made, as a row transposed (its elements one apart in memory,
        // its last axis's stride 32), and as a column of a wider matrix (8 apart)
        let cases = [
            ("a column as made", matrix(&bias, m, 1, dtype), &bias),
            ("a row transposed", matrix(&bias, 1, m, dtype).transpose().unwrap(), &bias),
            (
                "a column of a wider matrix",
                matrix(&wide, m, 8, dtype).slice(&[0, 3], &[m as i32, 4], &[1, 1]).unwrap(),
                &third,
            ),
        ];
        for (name, c, values) in cases {
            assert_eq!(c.shape(), vec![m as i32, 1]);
            let product = Product { a: &a, b: &b, c: values, m, k, n: 1, cm: m, cn: 1 };
            for (alpha, beta) in [(1.0, 1.0), (0.5, 2.0)] {
                let error = worst(&addmm(&c, &am, &bm, alpha, beta).unwrap(), &product.reference(alpha, beta));
                assert!(
                    error <= tolerance(dtype),
                    "{dtype:?}, bias {name}, alpha {alpha}, beta {beta}: off by {error}"
                );
            }
        }
    }
}

#[test]
fn a_row_times_a_matrix_takes_its_bias_along_the_columns() {
    let (k, n) = (16, 32);
    let (a, b) = (data(k, 5), data(k * n, 6));
    let bias = data(n, 7);
    for dtype in [Dtype::Float32, Dtype::Bfloat16] {
        let (am, bm) = (matrix(&a, 1, k, dtype), matrix(&b, k, n, dtype));
        let cases = [
            ("a row as made", matrix(&bias, 1, n, dtype)),
            ("a column transposed", matrix(&bias, n, 1, dtype).transpose().unwrap()),
        ];
        let product = Product { a: &a, b: &b, c: &bias, m: 1, k, n, cm: 1, cn: n };
        for (name, c) in cases {
            for (alpha, beta) in [(1.0, 1.0), (0.5, 2.0)] {
                let error = worst(&addmm(&c, &am, &bm, alpha, beta).unwrap(), &product.reference(alpha, beta));
                assert!(
                    error <= tolerance(dtype),
                    "{dtype:?}, bias {name}, alpha {alpha}, beta {beta}: off by {error}"
                );
            }
        }
    }
}

#[test]
fn alpha_and_beta_of_zero_and_one_are_what_they_say() {
    // aligned to the kernels' blocks, larger, aligned to none with one bias row for all, and
    // fewer rows than a block
    for (m, k, n, cm) in [(32, 32, 32, 32), (128, 64, 128, 128), (35, 33, 37, 1), (5, 64, 40, 5)] {
        let (a, b, c) = (data(m * k, 8), data(k * n, 9), data(cm * n, 10));
        let product = Product { a: &a, b: &b, c: &c, m, k, n, cm, cn: n };
        for dtype in [Dtype::Float32, Dtype::Bfloat16] {
            let (am, bm, cmx) = (matrix(&a, m, k, dtype), matrix(&b, k, n, dtype), matrix(&c, cm, n, dtype));
            let shape = format!("{dtype:?} [{m}, {k}] x [{k}, {n}] + [{cm}, {n}]");
            for (alpha, beta) in [(0.0, 1.0), (1.0, 0.0), (2.0, 0.0), (0.0, 0.0), (1.0, 1.0), (2.0, 3.0)] {
                let error = worst(&addmm(&cmx, &am, &bm, alpha, beta).unwrap(), &product.reference(alpha, beta));
                assert!(error <= tolerance(dtype), "{shape}, alpha {alpha}, beta {beta}: off by {error}");
            }
            // a beta of 0 leaves the bias out, whatever it holds
            let nan = Array::full(&[cm as i32, n as i32], f32::NAN).unwrap().astype(dtype).unwrap();
            let error = worst(&addmm(&nan, &am, &bm, 1.0, 0.0).unwrap(), &product.reference(1.0, 0.0));
            assert!(error <= tolerance(dtype), "{shape}, a bias of NaN, alpha 1, beta 0: off by {error}");
        }
    }
}

#[test]
fn batches_agree_with_the_product_and_the_bias_apart() {
    let dtype = Dtype::Float32;
    let stacked = |values: &[f32], shape: &[i32]| Array::from_f32(values, shape).unwrap();
    // [4, 32, 16] x [4, 16, 1], the bias one column for all and one for each
    let (a, b) = (stacked(&data(4 * 32 * 16, 11), &[4, 32, 16]), stacked(&data(4 * 16, 12), &[4, 16, 1]));
    let biases = [stacked(&data(32, 13), &[32, 1]), stacked(&data(4 * 32, 14), &[4, 32, 1])];
    // [2, 2, 32, 32] x [2, 2, 32, 32], the bias a row for each of the first axis
    let (a2, b2) = (stacked(&data(4 * 32 * 32, 15), &[2, 2, 32, 32]), stacked(&data(4 * 32 * 32, 16), &[2, 2, 32, 32]));
    let bias2 = stacked(&data(2 * 32, 17), &[2, 1, 1, 32]);
    let cases = [(&a, &b, &biases[0]), (&a, &b, &biases[1]), (&a2, &b2, &bias2)];
    for (a, b, c) in cases {
        for (alpha, beta) in [(1.0f32, 1.0f32), (0.5, 2.0), (0.0, 1.0), (1.0, 0.0)] {
            let apart = a
                .matmul(b)
                .unwrap()
                .mul(&Array::scalar(alpha).unwrap())
                .unwrap()
                .add(&c.mul(&Array::scalar(beta).unwrap()).unwrap())
                .unwrap();
            let error = worst(&addmm(c, a, b, alpha, beta).unwrap(), &apart.to_vec_f32().unwrap());
            let shape = (a.shape(), c.shape());
            assert!(error <= tolerance(dtype), "{shape:?}, alpha {alpha}, beta {beta}: off by {error}");
        }
    }
}
