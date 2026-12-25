//! probe: addmm against a host reference, the shapes of two upstream fixes
use mlx_rt::{addmm, Array, Dtype};

fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// alpha * a @ b + beta * c on the host; c broadcast from [cm, cn] with cm in {1, m}, cn in {1, n}
fn reference(a: &[f32], b: &[f32], c: &[f32], m: usize, k: usize, n: usize, cm: usize, cn: usize, alpha: f32, beta: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f64;
            for x in 0..k {
                s += a[i * k + x] as f64 * b[x * n + j] as f64;
            }
            let cv = c[(if cm == 1 { 0 } else { i }) * cn + if cn == 1 { 0 } else { j }];
            let bias = if beta == 0.0 { 0.0 } else { beta as f64 * cv as f64 };
            out[i * n + j] = (alpha as f64 * s + bias) as f32;
        }
    }
    out
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    got.iter().zip(want).map(|(g, w)| if g.is_nan() { f32::INFINITY } else { (g - w).abs() }).fold(0.0, f32::max)
}

#[test]
fn addmm_probe() {
    // 1. a matrix times a column, the bias changing along the rows
    let (m, k) = (32usize, 16usize);
    let a = data(m * k, 1);
    let b = data(k, 2);
    let cv = data(m, 3);
    let wide = data(m * 8, 4);
    let col: Vec<f32> = (0..m).map(|i| wide[i * 8 + 3]).collect();
    for dtype in [Dtype::Float32, Dtype::Bfloat16] {
        let am = Array::from_f32(&a, &[m as i32, k as i32]).unwrap().astype(dtype).unwrap();
        let bm = Array::from_f32(&b, &[k as i32, 1]).unwrap().astype(dtype).unwrap();
        let cases: Vec<(&str, Array, &Vec<f32>)> = vec![
            ("column [32,1] as made", Array::from_f32(&cv, &[m as i32, 1]).unwrap(), &cv),
            ("row [1,32] transposed", Array::from_f32(&cv, &[1, m as i32]).unwrap().transpose().unwrap(), &cv),
            (
                "column 3 sliced from [32,8]",
                Array::from_f32(&wide, &[m as i32, 8]).unwrap().slice(&[0, 3], &[m as i32, 4], &[1, 1]).unwrap(),
                &col,
            ),
        ];
        for (name, c, cvals) in cases {
            let c = c.astype(dtype).unwrap();
            for (alpha, beta) in [(1.0f32, 1.0f32), (0.5, 2.0)] {
                let got = addmm(&c, &am, &bm, alpha, beta).unwrap().astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
                let want = reference(&a, &b, cvals, m, k, 1, m, 1, alpha, beta);
                println!("matrix x column {dtype:?} | bias {name} | alpha {alpha} beta {beta} | largest error {:.4}", worst(&got, &want));
            }
        }
    }
    // 2. matrix times matrix: which of alpha, beta take the plain path, and rows past the end
    for dtype in [Dtype::Float32, Dtype::Bfloat16] {
        for (m, k, n, cm) in [(32usize, 32usize, 32usize, 32usize), (128, 64, 128, 128), (35, 33, 37, 1), (5, 64, 40, 5)] {
            let a = data(m * k, 5);
            let b = data(k * n, 6);
            let c = data(cm * n, 7);
            let am = Array::from_f32(&a, &[m as i32, k as i32]).unwrap().astype(dtype).unwrap();
            let bm = Array::from_f32(&b, &[k as i32, n as i32]).unwrap().astype(dtype).unwrap();
            let cmx = Array::from_f32(&c, &[cm as i32, n as i32]).unwrap().astype(dtype).unwrap();
            for (alpha, beta) in [(0.0f32, 1.0f32), (1.0, 0.0), (2.0, 0.0), (1.0, 1.0), (2.0, 3.0)] {
                let got = addmm(&cmx, &am, &bm, alpha, beta).unwrap().astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
                let want = reference(&a, &b, &c, m, k, n, cm, n, alpha, beta);
                println!("matrix x matrix {dtype:?} [{m},{k}]x[{k},{n}] bias [{cm},{n}] | alpha {alpha} beta {beta} | largest error {:.4}", worst(&got, &want));
            }
            // beta 0 with a bias that is not a number
            let nan = Array::full::<f32>(&[cm as i32, n as i32], f32::NAN).unwrap().astype(dtype).unwrap();
            let got = addmm(&nan, &am, &bm, 1.0, 0.0).unwrap().astype(Dtype::Float32).unwrap().to_vec_f32().unwrap();
            let want = reference(&a, &b, &c, m, k, n, cm, n, 1.0, 0.0);
            println!("matrix x matrix {dtype:?} [{m},{k}]x[{k},{n}] bias of NaN | alpha 1 beta 0 | largest error {:.4}", worst(&got, &want));
        }
    }
}
