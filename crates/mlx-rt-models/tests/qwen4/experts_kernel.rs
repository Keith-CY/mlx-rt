//! The kernel that computes the products of eight experts read from their files in one call
//! (`qwen4::experts_kernel`) against MLX's product of one row with each packed matrix: the same
//! values bit for bit, for every packing the kernel takes.
use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rt::{
    quantize, quantized_matmul, random, save_safetensors, Array, Dtype, MappedPool, Quantization, StoredArrays,
};
use mlx_rt_models::qwen4::experts_kernel::{fits, products, EXPERTS};

/// A directory of this test's own under the system's temporary one, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mlx-rt-experts-kernel-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn normal(shape: &[i32], seed: u64) -> Array {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed).unwrap())).unwrap()
}

fn bits(array: &Array) -> Vec<u32> {
    let floats: Vec<f32> = array.astype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap().to_vec().unwrap();
    floats.iter().map(|value| value.to_bits()).collect()
}

/// How many experts the file of a case has.
const ROWS: i32 = 12;

/// The matrices of an expert: outputs by inputs.
const MATRICES: [(&str, i32, i32); 3] = [("gate", 24, 1024), ("up", 24, 1024), ("down", 40, 512)];

#[test]
fn the_products_are_those_of_mlx_bit_for_bit() {
    let cases = [
        (3, 64, Dtype::Bfloat16),
        (3, 32, Dtype::Float32),
        (4, 64, Dtype::Bfloat16),
        (4, 32, Dtype::Float16),
        (5, 64, Dtype::Bfloat16),
        (6, 64, Dtype::Bfloat16),
        (6, 128, Dtype::Float32),
        (8, 64, Dtype::Bfloat16),
        (8, 32, Dtype::Float16),
    ];
    for (case, (bit_count, group_size, dtype)) in cases.into_iter().enumerate() {
        let scheme = Quantization::Affine { group_size, bits: bit_count };
        let at = format!("{bit_count} bits in groups of {group_size}, {dtype:?}");
        let scratch = Scratch::new(&format!("case-{case}"));
        // every expert's matrices packed, and stacked by expert
        let mut arrays = HashMap::new();
        let mut names = Vec::new();
        for (index, (name, outputs, inputs)) in MATRICES.into_iter().enumerate() {
            assert!(fits(inputs, outputs, scheme), "{at}: {name}");
            let plain = normal(&[ROWS * outputs, inputs], 10 * case as u64 + index as u64);
            let (weight, scales, biases) = quantize(&plain, scheme).unwrap();
            let stacked = |array: &Array, dtype: Option<Dtype>| {
                let width = array.shape()[1];
                let array = array.reshape(&[ROWS, outputs, width]).unwrap();
                dtype.map_or(array.clone(), |dtype| array.astype(dtype).unwrap())
            };
            arrays.insert(format!("{name}.weight"), stacked(&weight, None));
            arrays.insert(format!("{name}.scales"), stacked(&scales, Some(dtype)));
            arrays.insert(format!("{name}.biases"), stacked(&biases.unwrap(), Some(dtype)));
            for piece in ["weight", "scales", "biases"] {
                names.push(format!("{name}.{piece}"));
            }
        }
        let checkpoint = scratch.0.join("model.safetensors");
        save_safetensors(&checkpoint, &arrays, &HashMap::new()).unwrap();
        let file = scratch.0.join("experts.rows");
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        StoredArrays::open(&[&checkpoint]).unwrap().pack_rows(&names, &file).unwrap();
        let rows = MappedPool::new(u64::MAX).open(&file).unwrap();
        let places = rows.places();
        let place = |matrix: usize| [places[3 * matrix], places[3 * matrix + 1], places[3 * matrix + 2]];

        // eight experts in no order
        let picks = [7usize, 2, 11, 0, 5, 9, 3, 4];
        assert_eq!(picks.len(), EXPERTS);
        let pieces: Vec<_> = picks.iter().map(|&expert| rows.row(expert).unwrap()).collect();
        let Some(bytes) = picks.iter().map(|&expert| rows.bytes(expert)).collect::<Option<Vec<Array>>>() else {
            // MLX copied the rows: there is no kernel for the device to run either
            assert!(rows.bytes(picks[0]).is_none());
            continue;
        };
        let theirs = |x: &Array, expert: usize, matrix: usize| {
            let piece = |i: usize| &pieces[expert][3 * matrix + i];
            quantized_matmul(x, piece(0), piece(1), Some(piece(2)), true, scheme).unwrap()
        };

        // one row of inputs for two matrices of every expert
        let x = normal(&[1, 1024], 100 + case as u64).astype(dtype).unwrap();
        let both = products(&x, &bytes, &[place(0), place(1)], 1024, 24, scheme, false).unwrap();
        assert_eq!((both.shape(), both.dtype()), (vec![16, 24], Some(dtype)), "{at}");
        for matrix in 0..2 {
            for expert in 0..EXPERTS {
                let ours = both.at(0, (matrix * EXPERTS + expert) as i32).unwrap();
                assert_eq!(bits(&ours), bits(&theirs(&x, expert, matrix)), "{at}: matrix {matrix} of pick {expert}");
            }
        }
        // a row of inputs of its own for one matrix of every expert
        let xs = normal(&[8, 512], 200 + case as u64).astype(dtype).unwrap();
        let down = products(&xs, &bytes, &[place(2)], 512, 40, scheme, true).unwrap();
        assert_eq!(down.shape(), [8, 40], "{at}");
        for expert in 0..EXPERTS {
            let x = xs.slice_axis(0, expert as i32, expert as i32 + 1, 1).unwrap();
            assert_eq!(
                bits(&down.at(0, expert as i32).unwrap()),
                bits(&theirs(&x, expert, 2)),
                "{at}: down of pick {expert}"
            );
        }
        // inputs that are computed by the device before, as a step's are
        let scaled = xs.mul_scalar(0.5).unwrap().add(&xs).unwrap();
        let again = products(&scaled, &bytes, &[place(2)], 512, 40, scheme, true).unwrap();
        let x = scaled.slice_axis(0, 3, 4, 1).unwrap();
        assert_eq!(bits(&again.at(0, 3).unwrap()), bits(&theirs(&x, 3, 2)), "{at}: after other work");
    }
}

#[test]
fn what_the_kernel_does_not_compute_is_refused() {
    let scheme = Quantization::Affine { group_size: 64, bits: 3 };
    // rows of inputs that leave a rest, outputs that are no multiple of 8, a packing without a
    // kernel to follow, rows MLX takes another kernel for
    assert!(fits(2048, 512, scheme));
    assert!(!fits(2048 + 64, 512, scheme));
    assert!(!fits(2048, 510, scheme));
    assert!(!fits(2048, 512, Quantization::Affine { group_size: 64, bits: 2 }));
    assert!(!fits(128, 512, Quantization::Affine { group_size: 64, bits: 4 }));
    assert!(fits(256, 8, Quantization::Affine { group_size: 32, bits: 8 }));
    assert!(!fits(256, 8, scheme));
    let x = Array::zeros(&[1, 512], Dtype::Float32).unwrap();
    let row = Array::zeros(&[1 << 16], Dtype::Uint8).unwrap();
    let rows = vec![row; EXPERTS];
    // too few rows, a matrix that does not lie within its row, inputs of another size
    assert!(products(&x, &rows[..7], &[[0, 0, 0]], 512, 8, scheme, false).is_err());
    assert!(products(&x, &rows, &[[1 << 16, 0, 0]], 512, 8, scheme, false).is_err());
    assert!(products(&x, &rows, &[[0, 0, 0]], 512, 8, scheme, true).is_err());
    assert!(products(&x, &rows, &[[0, 4096, 8192]], 512, 8, scheme, false).is_ok());
}
