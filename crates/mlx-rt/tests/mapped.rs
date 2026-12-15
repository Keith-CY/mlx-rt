//! Rows computed with where they lie in a file (`StoredArrays::pack_rows`, `MappedPool`) against
//! the same rows of the arrays loaded whole.
use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rt::{load_safetensors, random, save_safetensors, Array, Dtype, MappedPool, StoredArrays};

/// A directory of this test's own under the system's temporary one, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mlx-rt-mapped-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn normal(shape: &[i32], seed: u64, dtype: Dtype) -> Array {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed).unwrap())).unwrap().astype(dtype).unwrap()
}

/// A checkpoint of two arrays of `rows` rows, one of which fills no whole number of pages a row,
/// packed into a file of rows: the directory, the arrays as loaded whole, and the file.
fn packed(name: &str, rows: i32) -> (Scratch, HashMap<String, Array>, PathBuf) {
    let scratch = Scratch::new(name);
    let mut arrays = HashMap::new();
    arrays.insert("a.weight".to_string(), normal(&[rows, 24, 700], 1, Dtype::Float32));
    arrays.insert("a.scales".to_string(), normal(&[rows, 5, 3], 2, Dtype::Bfloat16));
    let checkpoint = scratch.0.join("model.safetensors");
    save_safetensors(&checkpoint, &arrays, &HashMap::new()).unwrap();
    let file = scratch.0.join("a.rows");
    StoredArrays::open(&[&checkpoint]).unwrap().pack_rows(&["a.weight", "a.scales"], &file).unwrap();
    let (arrays, _) = load_safetensors(&checkpoint).unwrap();
    (scratch, arrays, file)
}

fn same(got: &Array, expected: &Array, what: &str) {
    assert_eq!(got.shape(), expected.shape(), "{what}");
    assert_eq!(got.dtype(), expected.dtype(), "{what}");
    let bits =
        |array: &Array| -> Vec<f32> { array.astype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap().to_vec().unwrap() };
    assert!(bits(got).iter().zip(bits(expected)).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}");
}

#[test]
fn rows_are_the_arrays_rows_without_a_copy() {
    let (_scratch, arrays, file) = packed("rows", 6);
    let pool = MappedPool::new(u64::MAX);
    let rows = pool.open(&file).unwrap();
    assert_eq!(rows.rows(), 6);
    assert_eq!(rows.names(), ["a.weight", "a.scales"]);
    for row in [5, 0, 3, 0] {
        let pieces = rows.row(row).unwrap();
        same(&pieces[0], &arrays["a.weight"].at(0, row as i32).unwrap(), "weight");
        same(&pieces[1], &arrays["a.scales"].at(0, row as i32).unwrap(), "scales");
        // computed with on the device as any array is
        same(
            &pieces[0].add(&pieces[0]).unwrap(),
            &arrays["a.weight"].at(0, row as i32).unwrap().mul_scalar(2.0).unwrap(),
            "sum",
        );
    }
    let used = pool.used();
    assert_eq!((used.lookups, used.opened, used.let_go, used.copied), (4, 3, 0, 0));
    assert_eq!(used.bytes_mapped, 3 * rows.row_bytes() as u64);
    assert!(rows.row(6).is_err());
}

#[test]
fn rows_past_the_limit_are_let_go_and_come_back() {
    let (_scratch, arrays, file) = packed("limit", 8);
    let first = MappedPool::new(u64::MAX).open(&file).unwrap().row_bytes() as u64;
    // room for two rows
    let pool = MappedPool::new(2 * first);
    let rows = pool.open(&file).unwrap();
    for row in [0, 1, 2, 3, 0, 1] {
        let pieces = rows.row(row).unwrap();
        same(&pieces[1], &arrays["a.scales"].at(0, row as i32).unwrap(), "scales");
    }
    mlx_rt::synchronize().unwrap();
    let used = pool.used();
    assert_eq!((used.opened, used.let_go), (6, 4));
    assert_eq!(used.bytes_mapped, 2 * first, "rows let go are unmapped once nothing reads them");
    // a row still held by its user stays mapped after the pool lets it go
    let kept = rows.row(7).unwrap();
    rows.row(6).unwrap();
    rows.row(5).unwrap();
    assert_eq!(pool.used().bytes_mapped, 3 * first);
    same(&kept[0], &arrays["a.weight"].at(0, 7).unwrap(), "a row the pool let go");
    drop(kept);
    assert_eq!(pool.used().bytes_mapped, 2 * first);
}

#[test]
fn a_file_that_is_not_of_rows_is_refused() {
    let scratch = Scratch::new("refused");
    let file = scratch.0.join("other.rows");
    std::fs::write(&file, vec![7u8; 40000]).unwrap();
    assert!(MappedPool::new(1).open(&file).is_err());
    let (_scratch, _, packed) = packed("short", 3);
    let mut bytes = std::fs::read(&packed).unwrap();
    bytes.truncate(bytes.len() - 1);
    std::fs::write(&file, bytes).unwrap();
    assert!(MappedPool::new(1).open(&file).is_err());
}
