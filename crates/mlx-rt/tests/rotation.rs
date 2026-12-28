use std::collections::HashMap;

use mlx_rt::{random, Array, Dtype, Embedding, Linear, Params, Rotation};

/// The largest absolute difference between two float32 arrays of one shape.
fn worst(a: &Array, b: &Array) -> f32 {
    assert_eq!(a.shape(), b.shape());
    a.sub(b).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap()
}

fn normal(shape: &[i32], seed: u64) -> Array {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed).unwrap())).unwrap()
}

/// A vector of +1 and -1.
fn signs(n: i32, seed: u64) -> Array {
    normal(&[n], seed).sign().unwrap()
}

/// The matrix of the rotation over `dims` elements: `R = H S`, `H` block-diagonal with the
/// normalized Sylvester Hadamard matrix of `block` elements, built here by doubling.
fn matrix(dims: i32, block: i32, signs: &[f32]) -> Vec<f32> {
    let mut h = vec![1.0f32];
    let mut n = 1usize;
    while n < block as usize {
        let mut next = vec![0.0f32; 4 * n * n];
        for i in 0..n {
            for j in 0..n {
                let v = h[i * n + j];
                next[i * 2 * n + j] = v;
                next[i * 2 * n + j + n] = v;
                next[(i + n) * 2 * n + j] = v;
                next[(i + n) * 2 * n + j + n] = -v;
            }
        }
        h = next;
        n *= 2;
    }
    let scale = 1.0 / (block as f32).sqrt();
    let dims = dims as usize;
    let block = block as usize;
    let mut r = vec![0.0f32; dims * dims];
    for b in 0..dims / block {
        for i in 0..block {
            for j in 0..block {
                r[(b * block + i) * dims + b * block + j] = h[i * block + j] * scale * signs[b * block + j];
            }
        }
    }
    r
}

#[test]
fn a_rotation_is_the_signed_blockwise_hadamard_matrix_and_inverts() {
    let (dims, block) = (64, 16);
    let s = signs(dims, 1);
    let rotation = Rotation::hadamard(block, Some(s.clone())).unwrap();
    rotation.check(dims).unwrap();
    let r = Array::from_f32(&matrix(dims, block, &s.to_vec::<f32>().unwrap()), &[dims, dims]).unwrap();
    let x = normal(&[3, 5, dims], 2);
    // R x for each vector x: x @ R^T
    let expected = x.matmul(&r.transpose().unwrap()).unwrap();
    let rotated = rotation.apply(&x).unwrap();
    assert_eq!(rotated.dtype(), Some(Dtype::Float32));
    assert!(worst(&rotated, &expected) < 1e-5, "R x is off by {}", worst(&rotated, &expected));
    let back = rotation.invert(&rotated).unwrap();
    assert!(worst(&back, &x) < 1e-5, "R^-1 R x is off by {}", worst(&back, &x));
    // half-precision input comes back half precision, rotated in float32
    let half = rotation.apply(&x.astype(Dtype::Float16).unwrap()).unwrap();
    assert_eq!(half.dtype(), Some(Dtype::Float16));
    assert!(worst(&half.astype(Dtype::Float32).unwrap(), &expected) < 1e-2);
    // without signs it is H alone
    let plain = Rotation::hadamard(block, None).unwrap();
    let ones = vec![1.0f32; dims as usize];
    let h = Array::from_f32(&matrix(dims, block, &ones), &[dims, dims]).unwrap();
    assert!(worst(&plain.apply(&x).unwrap(), &x.matmul(&h.transpose().unwrap()).unwrap()) < 1e-5);
    // no rows, as a batch's empty part has: nothing to rotate, and no error
    let empty = Array::zeros(&[0, dims], Dtype::Float16).unwrap();
    for out in [rotation.apply(&empty).unwrap(), rotation.invert(&empty).unwrap()] {
        assert_eq!((out.shape(), out.dtype()), (vec![0, dims], Some(Dtype::Float16)));
    }
}

#[test]
fn a_rotation_refuses_what_it_cannot_rotate() {
    for block in [0, 1, 3, 12, 48] {
        assert!(Rotation::hadamard(block, None).is_err(), "a block of {block}");
    }
    let rotation = Rotation::hadamard(16, Some(signs(64, 3))).unwrap();
    assert!(rotation.check(48).is_err(), "48 signs are needed for 48 elements");
    assert!(Rotation::hadamard(16, None).unwrap().check(40).is_err(), "40 is not a whole number of blocks");
    assert!(Rotation::hadamard(16, Some(normal(&[4, 4], 4))).is_err(), "signs are a vector");
    rotation.check_signs().unwrap();
    let bad = Rotation::hadamard(16, Some(normal(&[64], 5))).unwrap();
    assert!(bad.check_signs().is_err());
}

/// A layer whose stored matrix is `W R^T` computes `x @ W^T`, plain or packed; a table whose
/// stored rows are `R e` gives `e` back and scores as `W` would.
#[test]
fn rotated_layers_compute_what_the_unrotated_ones_do() {
    let (outputs, inputs, block) = (8, 256, 64);
    let rotation = Rotation::hadamard(block, Some(signs(inputs, 6))).unwrap();
    let w = normal(&[outputs, inputs], 7);
    // each row r of W R^T is (R r^T)^T
    let stored = rotation.apply(&w).unwrap();
    let x = normal(&[2, 3, inputs], 8);
    let expected = x.matmul(&w.transpose().unwrap()).unwrap();
    let layer = Linear::new(stored.clone(), None).with_rotation(rotation.clone()).unwrap();
    assert!(layer.rotation().is_some());
    assert!(layer.plain().is_none(), "a kernel reading the plain matrix would leave out the rotation");
    assert!(worst(&layer.forward(&x).unwrap(), &expected) < 1e-4);
    // outputs of the layer keep its rotation
    let rows = Array::from_slice(&[5i32, 1], &[2]).unwrap();
    let some = layer.outputs(&rows).unwrap();
    let wanted = x.matmul(&w.take(&rows, 0).unwrap().transpose().unwrap()).unwrap();
    assert!(worst(&some.forward(&x).unwrap(), &wanted) < 1e-4);

    let table = Embedding::new(stored).with_rotation(rotation.clone()).unwrap();
    let ids = Array::from_slice(&[3i32, 0, 7], &[3]).unwrap();
    assert!(worst(&table.rows(&ids).unwrap(), &w.take(&ids, 0).unwrap()) < 1e-5);
    assert!(worst(&table.as_linear(&x).unwrap(), &expected) < 1e-4);

    assert!(Linear::new(normal(&[4, 100], 9), None).with_rotation(rotation).is_err(), "100 inputs");
}

/// What a checkpoint declares rotated is loaded with its signs; the signs are taken.
#[test]
fn a_declared_rotation_is_loaded_with_the_layer() {
    let (outputs, inputs, block) = (4, 128, 32);
    let s = signs(inputs, 10);
    let rotation = Rotation::hadamard(block, Some(s.clone())).unwrap();
    let w = normal(&[outputs, inputs], 11);
    let mut arrays = HashMap::new();
    arrays.insert("m.proj.weight".to_string(), rotation.apply(&w).unwrap());
    arrays.insert("m.proj.signs".to_string(), s.clone());
    arrays.insert("m.table.weight".to_string(), rotation.apply(&w).unwrap());
    arrays.insert("m.table.signs".to_string(), s);
    arrays.insert("m.plain.weight".to_string(), w.clone());
    let params = Params::new(arrays).with_rotation("m.proj", block).with_rotation("m.table", block);
    assert_eq!(params.sub("m.proj").declared_rotation(), Some(block));
    assert_eq!(params.sub("m.plain").declared_rotation(), None);
    let layer = Linear::load(&params.sub("m.proj")).unwrap();
    let table = Embedding::load(&params.sub("m.table")).unwrap();
    let plain = Linear::load(&params.sub("m.plain")).unwrap();
    params.finish().unwrap();
    assert!(plain.rotation().is_none());
    let x = normal(&[3, inputs], 12);
    let expected = x.matmul(&w.transpose().unwrap()).unwrap();
    assert!(worst(&layer.forward(&x).unwrap(), &expected) < 1e-4);
    assert!(worst(&table.as_linear(&x).unwrap(), &expected) < 1e-4);
    assert!(worst(&plain.forward(&x).unwrap(), &expected) < 1e-4);

    // a rotation of a block that does not divide the inputs is an error when loading
    let mut arrays = HashMap::new();
    arrays.insert("p.weight".to_string(), w);
    let params = Params::new(arrays).with_rotation("p", 256);
    assert!(Linear::load(&params.sub("p")).is_err());
}
