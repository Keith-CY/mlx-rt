use std::collections::HashMap;

use mlx_rt::{
    dequantize, pack_ternary, quantized_matmul, random, save_safetensors, Array, Dtype, Embedding, Linear, Params,
    Quantization,
};

fn normal(shape: &[i32], seed: u64) -> Array {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed).unwrap())).unwrap()
}

/// A matrix of ternary groups: each run of `group` elements of a row is `-s`, `0` or `+s` for an
/// `s` of its own, about a third of them each, in `dtype`; one whole group is zeros.
fn ternary(rows: i32, columns: i32, group: i32, dtype: Dtype, seed: u64) -> Array {
    let n = normal(&[rows, columns], seed);
    let t = n
        .sign()
        .unwrap()
        .mul(&n.abs().unwrap().gt(&Array::scalar(0.43f32).unwrap()).unwrap().astype(Dtype::Float32).unwrap())
        .unwrap();
    let s = normal(&[rows, columns / group, 1], seed + 1).abs().unwrap().add_scalar(0.01).unwrap();
    let w = t.reshape(&[rows, columns / group, group]).unwrap().mul(&s).unwrap().reshape(&[rows, columns]).unwrap();
    // the last group of the first row all zeros
    let zeros = Array::zeros(&[1, group], Dtype::Float32).unwrap();
    let w = w.slice_update(&zeros, &[0, columns - group], &[1, columns], &[1, 1]).unwrap();
    w.astype(dtype).unwrap()
}

fn same(a: &Array, b: &Array) -> bool {
    a.astype(Dtype::Float32)
        .unwrap()
        .array_equal(&b.astype(Dtype::Float32).unwrap(), false)
        .unwrap()
        .item::<bool>()
        .unwrap()
}

#[test]
fn ternary_groups_are_packed_exactly() {
    for dtype in [Dtype::Bfloat16, Dtype::Float16, Dtype::Float32] {
        for group in [32, 64, 128] {
            let w = ternary(12, 512, group, dtype, 1);
            let (packed, scales, biases, scheme) = pack_ternary(&w, &[group]).unwrap().expect("ternary groups");
            assert_eq!(scheme, Quantization::Affine { group_size: group, bits: 2 });
            assert_eq!(packed.dtype(), Some(Dtype::Uint32));
            assert_eq!(packed.shape(), vec![12, 512 / 16]);
            assert_eq!(scales.shape(), vec![12, 512 / group]);
            assert_eq!(scales.dtype(), Some(dtype));
            assert_eq!(biases.dtype(), Some(dtype));
            let unpacked = dequantize(&packed, &scales, Some(&biases), scheme).unwrap();
            assert!(same(&unpacked, &w), "{dtype:?} in groups of {group}: unpacked differs");
            // the packed product is the plain one
            let x = normal(&[3, 512], 2);
            let product = quantized_matmul(&x, &packed, &scales, Some(&biases), true, scheme).unwrap();
            let plain = x.matmul(&w.astype(Dtype::Float32).unwrap().transpose().unwrap()).unwrap();
            let off = product
                .astype(Dtype::Float32)
                .unwrap()
                .sub(&plain)
                .unwrap()
                .abs()
                .unwrap()
                .max(None, false)
                .unwrap()
                .item_f32()
                .unwrap();
            assert!(off < 0.05, "{dtype:?} in groups of {group}: the product is off by {off}");
        }
    }
    // groups of 32 with their own scales are not ternary in groups of 64
    let w = ternary(4, 256, 32, Dtype::Bfloat16, 3);
    assert!(pack_ternary(&w, &[64]).unwrap().is_none());
    assert!(pack_ternary(&w, &[32]).unwrap().is_some());
    // the first size of a list that fits, the largest first
    let (.., scheme) = pack_ternary(&w, &[128, 64, 32]).unwrap().unwrap();
    assert_eq!(scheme, Quantization::Affine { group_size: 32, bits: 2 });
    let w = ternary(4, 256, 128, Dtype::Bfloat16, 4);
    let (.., scheme) = pack_ternary(&w, &[128, 64, 32]).unwrap().unwrap();
    assert_eq!(scheme, Quantization::Affine { group_size: 128, bits: 2 });
    // a size that does not divide the width is passed over
    let w = ternary(2, 96, 32, Dtype::Float32, 5);
    let (.., scheme) = pack_ternary(&w, &[64, 32]).unwrap().unwrap();
    assert_eq!(scheme, Quantization::Affine { group_size: 32, bits: 2 });
}

#[test]
fn what_is_not_ternary_is_left_alone() {
    // a plain matrix: told from the first group
    assert!(pack_ternary(&normal(&[8, 256], 4), &[128]).unwrap().is_none());
    // ternary in the first group, not after it
    let w = ternary(8, 256, 128, Dtype::Float32, 5);
    let noise = normal(&[1, 1], 6);
    let w2 = w.slice_update(&noise, &[7, 200], &[8, 201], &[1, 1]).unwrap();
    assert!(pack_ternary(&w2, &[128]).unwrap().is_none());
    // a width that is not a whole number of groups, and integers
    assert!(pack_ternary(&ternary(2, 96, 32, Dtype::Float32, 7), &[64]).unwrap().is_none());
    assert!(pack_ternary(&w.astype(Dtype::Int32).unwrap(), &[128]).unwrap().is_none());
    assert!(pack_ternary(&w, &[100]).is_err());
}

/// A checkpoint that asks for it has its ternary matrices packed as they are loaded, and its
/// other matrices left plain.
#[test]
fn a_checkpoint_packs_its_ternary_matrices_when_asked() {
    let w = ternary(6, 256, 128, Dtype::Bfloat16, 8);
    let plain = normal(&[6, 256], 9).astype(Dtype::Bfloat16).unwrap();
    let arrays = || {
        let mut arrays = HashMap::new();
        arrays.insert("t.weight".to_string(), w.clone());
        arrays.insert("p.weight".to_string(), plain.clone());
        arrays
    };
    let params = Params::new(arrays()).with_ternary_packing(true);
    let t = Linear::load(&params.sub("t")).unwrap();
    let p = Linear::load(&params.sub("p")).unwrap();
    params.finish().unwrap();
    assert_eq!(t.quantization(), Some(Quantization::Affine { group_size: 128, bits: 2 }));
    assert_eq!(p.quantization(), None);
    let x = normal(&[2, 256], 10).astype(Dtype::Bfloat16).unwrap();
    let off = t
        .forward(&x)
        .unwrap()
        .astype(Dtype::Float32)
        .unwrap()
        .sub(&x.matmul(&w.transpose().unwrap()).unwrap().astype(Dtype::Float32).unwrap())
        .unwrap()
        .abs()
        .unwrap()
        .max(None, false)
        .unwrap()
        .item_f32()
        .unwrap();
    assert!(off < 0.5, "the packed layer is off by {off}");
    // off by default
    let params = Params::new(arrays());
    assert_eq!(Linear::load(&params.sub("t")).unwrap().quantization(), None);
}

/// A matrix of more elements than are looked at at a time comes out as one of fewer would; a
/// group that is not ternary in its last rows is still found.
#[test]
fn a_large_matrix_is_packed_part_by_part() {
    let w = ternary(4097, 4096, 128, Dtype::Float16, 11);
    let (packed, scales, biases, scheme) = pack_ternary(&w, &[128]).unwrap().expect("ternary groups");
    assert_eq!(packed.shape(), vec![4097, 256]);
    assert_eq!(scales.shape(), vec![4097, 32]);
    assert!(same(&dequantize(&packed, &scales, Some(&biases), scheme).unwrap(), &w));
    let last = w.slice(&[4096, 0], &[4097, 4096], &[1, 1]).unwrap();
    let (one, ..) = pack_ternary(&last, &[128]).unwrap().unwrap();
    let tail = packed.slice(&[4096, 0], &[4097, 256], &[1, 1]).unwrap();
    assert!(tail.array_equal(&one, false).unwrap().item::<bool>().unwrap());
    let odd = Array::from_slice(&[0.3f32], &[1, 1]).unwrap().astype(Dtype::Float16).unwrap();
    let broken = w.slice_update(&odd, &[4096, 7], &[4097, 8], &[1, 1]).unwrap();
    assert!(pack_ternary(&broken, &[128]).unwrap().is_none());
}

/// From files, what is ternary is told by the first 32 elements of each matrix in its file: the
/// ternary matrices of every element type are packed, the others are left plain, a matrix whose
/// first elements are ternary and the rest not included.
#[test]
fn a_checkpoint_in_files_packs_what_its_first_elements_show_ternary() {
    let dir = std::env::temp_dir().join(format!("mlx-rt-ternary-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut arrays = HashMap::new();
    for (name, dtype) in [("h", Dtype::Float16), ("b", Dtype::Bfloat16), ("f", Dtype::Float32)] {
        arrays.insert(format!("{name}.weight"), ternary(6, 256, 128, dtype, 20));
    }
    arrays.insert("table.weight".to_string(), ternary(10, 128, 64, Dtype::Float16, 21));
    arrays.insert("plain.weight".to_string(), normal(&[6, 256], 22).astype(Dtype::Float16).unwrap());
    // ternary in its first group, and one value in the last that is not
    let odd = Array::from_slice(&[0.3f32], &[1, 1]).unwrap().astype(Dtype::Float16).unwrap();
    let late = ternary(6, 256, 128, Dtype::Float16, 23).slice_update(&odd, &[5, 250], &[6, 251], &[1, 1]).unwrap();
    arrays.insert("late.weight".to_string(), late);
    let file = dir.join("model.safetensors");
    save_safetensors(&file, &arrays, &HashMap::new()).unwrap();

    let params = Params::load(&[&file]).unwrap().with_ternary_packing(true);
    let affine = |group_size| Some(Quantization::Affine { group_size, bits: 2 });
    for name in ["h", "b", "f"] {
        let layer = Linear::load(&params.sub(name)).unwrap();
        assert_eq!(layer.quantization(), affine(128), "{name}");
        let x = normal(&[2, 256], 24).astype(arrays[&format!("{name}.weight")].dtype().unwrap()).unwrap();
        let w = &arrays[&format!("{name}.weight")];
        let off = layer
            .forward(&x)
            .unwrap()
            .astype(Dtype::Float32)
            .unwrap()
            .sub(&x.matmul(&w.transpose().unwrap()).unwrap().astype(Dtype::Float32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max(None, false)
            .unwrap()
            .item_f32()
            .unwrap();
        assert!(off < 0.5, "{name}: off by {off}");
    }
    let table = Embedding::load(&params.sub("table")).unwrap();
    assert_eq!(table.quantization(), affine(64));
    let ids = Array::from_slice(&[9i32, 0], &[2]).unwrap();
    assert!(same(&table.rows(&ids).unwrap(), &arrays["table.weight"].take(&ids, 0).unwrap()));
    assert_eq!(Linear::load(&params.sub("plain")).unwrap().quantization(), None);
    assert_eq!(Linear::load(&params.sub("late")).unwrap().quantization(), None);
    params.finish().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}
