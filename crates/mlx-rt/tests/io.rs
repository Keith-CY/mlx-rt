use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rt::{load_safetensors, save_safetensors, version, Array, Dtype};

/// A directory of this test's own under the system's temporary one, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mlx-rt-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn arrays_and_metadata_survive_a_round_trip() {
    let scratch = Scratch::new("round-trip");
    let path = scratch.0.join("weights.safetensors");

    let mut arrays = HashMap::new();
    arrays.insert("layer.weight".to_string(), Array::from_f32(&[1.0, -2.5, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap());
    arrays.insert("ids".to_string(), Array::from_i32(&[7, -8, 9], &[3]).unwrap());
    arrays.insert("packed".to_string(), Array::from_slice(&[0u32, u32::MAX], &[2, 1]).unwrap());
    arrays.insert("flags".to_string(), Array::from_slice(&[true, false], &[2]).unwrap());
    let halves = Array::from_f32(&[0.5, 1.5], &[2]).unwrap().astype(Dtype::Float16).unwrap();
    arrays.insert("halves".to_string(), halves);
    // not computed yet when it is saved
    let lazy = arrays["ids"].add(&arrays["ids"]).unwrap();
    arrays.insert("doubled".to_string(), lazy);
    let mut metadata = HashMap::new();
    metadata.insert("format".to_string(), "mlx".to_string());
    metadata.insert("note".to_string(), "two words, 一二".to_string());

    save_safetensors(&path, &arrays, &metadata).unwrap();
    assert!(path.is_file());
    let (loaded, loaded_metadata) = load_safetensors(&path).unwrap();

    assert_eq!(loaded_metadata, metadata);
    let mut names: Vec<&str> = loaded.keys().map(String::as_str).collect();
    names.sort();
    assert_eq!(names, vec!["doubled", "flags", "halves", "ids", "layer.weight", "packed"]);
    let weight = &loaded["layer.weight"];
    assert_eq!(weight.shape(), vec![2, 3]);
    assert_eq!(weight.dtype(), Some(Dtype::Float32));
    assert_eq!(weight.to_vec_f32().unwrap(), vec![1.0, -2.5, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(loaded["ids"].to_vec_i32().unwrap(), vec![7, -8, 9]);
    assert_eq!(loaded["doubled"].to_vec_i32().unwrap(), vec![14, -16, 18]);
    assert_eq!(loaded["packed"].shape(), vec![2, 1]);
    assert_eq!(loaded["packed"].to_vec::<u32>().unwrap(), vec![0, u32::MAX]);
    assert_eq!(loaded["flags"].to_vec::<bool>().unwrap(), vec![true, false]);
    assert_eq!(loaded["halves"].dtype(), Some(Dtype::Float16));
    assert_eq!(loaded["halves"].astype(Dtype::Float32).unwrap().to_vec_f32().unwrap(), vec![0.5, 1.5]);

    // loaded arrays compute like any other
    let sum = weight.sum(None, false).unwrap().item_f32().unwrap();
    assert_eq!(sum, 16.5);
}

#[test]
fn a_file_without_metadata_loads_with_none() {
    let scratch = Scratch::new("no-metadata");
    let path = scratch.0.join("one.safetensors");
    let mut arrays = HashMap::new();
    arrays.insert("a".to_string(), Array::from_f32(&[1.0], &[1]).unwrap());
    save_safetensors(&path, &arrays, &HashMap::new()).unwrap();
    let (loaded, metadata) = load_safetensors(&path).unwrap();
    assert_eq!(loaded.len(), 1);
    assert!(metadata.is_empty(), "{metadata:?}");

    // saving again replaces the file
    arrays.insert("b".to_string(), Array::from_f32(&[2.0], &[1]).unwrap());
    save_safetensors(&path, &arrays, &HashMap::new()).unwrap();
    assert_eq!(load_safetensors(&path).unwrap().0.len(), 2);
    // what was loaded before the file was replaced still reads
    assert_eq!(loaded["a"].to_vec_f32().unwrap(), vec![1.0]);
}

#[test]
fn loading_and_saving_fail_as_errors() {
    let scratch = Scratch::new("errors");
    // no such file
    let err = load_safetensors(scratch.0.join("missing.safetensors")).unwrap_err();
    assert!(!err.message().is_empty());
    // not a safetensors file
    let junk = scratch.0.join("junk.safetensors");
    std::fs::write(&junk, b"\0\0\0\0\0\0\0\0not a header").unwrap();
    assert!(load_safetensors(&junk).is_err());
    let short = scratch.0.join("short.safetensors");
    std::fs::write(&short, b"abc").unwrap();
    assert!(load_safetensors(&short).is_err());

    let mut arrays = HashMap::new();
    arrays.insert("a".to_string(), Array::from_f32(&[1.0], &[1]).unwrap());
    // MLX would add the extension and write somewhere else
    let bare = scratch.0.join("weights.bin");
    assert!(save_safetensors(&bare, &arrays, &HashMap::new()).is_err());
    assert!(!bare.exists());
    assert!(!scratch.0.join("weights.bin.safetensors").exists());
    // a directory that does not exist
    assert!(save_safetensors(scratch.0.join("no/such/dir/w.safetensors"), &arrays, &HashMap::new()).is_err());
    // a name mlx-c cannot take
    arrays.insert("zero\0inside".to_string(), Array::from_f32(&[1.0], &[1]).unwrap());
    assert!(save_safetensors(scratch.0.join("w.safetensors"), &arrays, &HashMap::new()).is_err());
    // the thread still works
    assert_eq!(arrays["a"].to_vec_f32().unwrap(), vec![1.0]);
}

#[test]
fn version_names_the_pinned_core() {
    let version = version().unwrap();
    let parts: Vec<&str> = version.split('.').collect();
    assert!(parts.len() >= 3 && parts[..2].iter().all(|p| p.parse::<u32>().is_ok()), "{version}");
}
