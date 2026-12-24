//! The layout check of safetensors files: a file passes only when it is its header and its
//! arrays, and nothing else.
use std::fs;
use std::path::{Path, PathBuf};

use mlx_rt::{
    safetensors_dir_bytes, safetensors_dir_layout, safetensors_headers, safetensors_layout, Dtype, LayoutFault,
    Quantization,
};

/// A directory for one test, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("mlx-rt-layout-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    /// Writes a file by hand: the header, `payload` bytes of arrays and `extra` after them. The
    /// length written before the header is the header's own unless `header_length` gives another.
    fn write(&self, name: &str, header: &str, payload: usize, extra: &[u8], header_length: Option<u64>) -> PathBuf {
        let mut data = header_length.unwrap_or(header.len() as u64).to_le_bytes().to_vec();
        data.extend_from_slice(header.as_bytes());
        data.extend(std::iter::repeat_n(0u8, payload));
        data.extend_from_slice(extra);
        let path = self.0.join(name);
        fs::write(&path, data).unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const TWO: &str = r#"{"__metadata__":{"format":"mlx"},"b":{"dtype":"F32","shape":[2],"data_offsets":[8,16]},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;

fn fault(path: &Path) -> LayoutFault {
    let error = safetensors_layout(path).expect_err("the file should be refused");
    assert_eq!(error.path, path);
    assert!(error.to_string().contains(&path.display().to_string()), "{error}");
    error.fault
}

#[test]
fn a_file_that_is_exactly_its_header_and_arrays_passes() {
    let dir = Scratch::new("ok");
    let entries = safetensors_layout(dir.write("ok.safetensors", TWO, 16, b"", None)).unwrap();
    assert_eq!(entries.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);
    assert_eq!(
        (entries[1].dtype.as_str(), entries[1].shape.as_slice(), entries[1].begin, entries[1].end),
        ("F32", &[2u64][..], 8, 16)
    );
    // spaces after the JSON, as the reference implementation aligns a header, are the header's
    safetensors_layout(dir.write("padded.safetensors", &format!("{TWO}    "), 16, b"", None)).unwrap();
    // no array at all
    assert!(safetensors_layout(dir.write("empty.safetensors", "{}", 0, b"", None)).unwrap().is_empty());
}

#[test]
fn bytes_after_the_last_array_are_refused() {
    let dir = Scratch::new("tail");
    assert_eq!(fault(&dir.write("tail.safetensors", TWO, 16, b"#!/bin/sh\n", None)), LayoutFault::Trailing(10));
    assert_eq!(fault(&dir.write("tail0.safetensors", "{}", 0, &[0], None)), LayoutFault::Trailing(1));
}

#[test]
fn gaps_overlaps_and_short_files_are_refused() {
    let dir = Scratch::new("gaps");
    let gap = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[12,20]}}"#;
    assert_eq!(
        fault(&dir.write("gap.safetensors", gap, 20, b"", None)),
        LayoutFault::Gap { array: "b".into(), bytes: 4 }
    );
    let lead = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
    assert_eq!(
        fault(&dir.write("lead.safetensors", lead, 12, b"", None)),
        LayoutFault::Gap { array: "a".into(), bytes: 4 }
    );
    let overlap = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
    assert_eq!(fault(&dir.write("overlap.safetensors", overlap, 12, b"", None)), LayoutFault::Overlap("b".into()));
    assert_eq!(fault(&dir.write("short.safetensors", TWO, 12, b"", None)), LayoutFault::Truncated(4));
}

#[test]
fn broken_headers_are_refused() {
    let dir = Scratch::new("broken");
    assert_eq!(fault(&dir.write("long.safetensors", TWO, 16, b"", Some(1 << 40))), LayoutFault::HeaderLength(1 << 40));
    assert_eq!(fault(&dir.write("notjson.safetensors", "not json", 0, b"", None)), LayoutFault::NotJson);
    assert_eq!(fault(&dir.write("list.safetensors", "[]", 0, b"", None)), LayoutFault::NotJson);
    let offsets = [
        ("none", r#"{"a":{"dtype":"F32","shape":[2]}}"#, 0),
        ("backwards", r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}"#, 8),
        ("negative", r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[-8,0]}}"#, 0),
        ("three", r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8,8]}}"#, 8),
    ];
    for (name, header, payload) in offsets {
        let path = dir.write(&format!("{name}.safetensors"), header, payload, b"", None);
        assert_eq!(fault(&path), LayoutFault::Offsets("a".into()), "{name}");
    }
    let tiny = dir.0.join("tiny.safetensors");
    fs::write(&tiny, [1, 2, 3]).unwrap();
    assert_eq!(fault(&tiny), LayoutFault::NoLength);
    assert_eq!(fault(&dir.0.join("absent.safetensors")), LayoutFault::Unreadable);
}

/// A directory of symbolic links, as the Hugging Face cache lays a checkpoint out: what is
/// checked and measured is the file a link names.
#[test]
fn a_symbolic_link_is_checked_as_the_file_it_names() {
    use std::os::unix::fs::symlink;
    let dir = Scratch::new("links");
    let (blobs, model) = (dir.0.join("blobs"), dir.0.join("model"));
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&model).unwrap();
    let good = dir.write("blobs/good.safetensors", TWO, 16, b"", None);
    // a relative link to a link: followed to the end
    symlink("good.safetensors", blobs.join("again.safetensors")).unwrap();
    let link = model.join("model.safetensors");
    symlink("../blobs/again.safetensors", &link).unwrap();
    assert_eq!(safetensors_layout(&link).unwrap().len(), 2);
    assert_eq!(safetensors_dir_layout(&model).unwrap().len(), 2);
    let real = fs::metadata(&good).unwrap().len();
    assert!(real > 24);
    assert_eq!(safetensors_dir_bytes(&blobs), real * 2);
    assert_eq!(safetensors_dir_bytes(&model), real);

    // the file named has bytes after its arrays, or is cut short: refused all the same
    let tail = dir.write("tail.safetensors", TWO, 16, b"#!/bin/sh\n", None);
    let bad = dir.0.join("bad.safetensors");
    symlink(&tail, &bad).unwrap();
    assert_eq!(fault(&bad), LayoutFault::Trailing(10));
    let short = dir.write("short.safetensors", TWO, 12, b"", None);
    let cut = dir.0.join("cut.safetensors");
    symlink(&short, &cut).unwrap();
    assert_eq!(fault(&cut), LayoutFault::Truncated(4));
    // a link to nothing, and one to a directory
    let dangling = dir.0.join("dangling.safetensors");
    symlink("nowhere.safetensors", &dangling).unwrap();
    assert_eq!(fault(&dangling), LayoutFault::Unreadable);
    let folder = dir.0.join("folder.safetensors");
    symlink(&blobs, &folder).unwrap();
    assert_eq!(fault(&folder), LayoutFault::Unreadable);
}

/// One file that fails refuses the directory; a later file's array replaces an earlier file's of
/// the same name; a directory without a weights file is refused too.
#[test]
fn a_directory_is_refused_for_one_bad_file() {
    let dir = Scratch::new("dir");
    let none = safetensors_dir_layout(&dir.0).unwrap_err();
    assert_eq!((none.path.as_path(), none.fault), (dir.0.as_path(), LayoutFault::NoFiles));
    assert_eq!(safetensors_dir_bytes(&dir.0), 0);
    dir.write("model-00001.safetensors", TWO, 16, b"", None);
    let more = r#"{"b":{"dtype":"I32","shape":[1],"data_offsets":[0,4]},"c":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#;
    dir.write("model-00002.safetensors", more, 8, b"", None);
    let all = safetensors_dir_layout(&dir.0).unwrap();
    assert_eq!(
        all.iter().map(|e| (e.name.as_str(), e.dtype.as_str())).collect::<Vec<_>>(),
        [("a", "F32"), ("b", "I32"), ("c", "F32")]
    );
    let third = dir.write("model-00003.safetensors", TWO, 16, b"payload", None);
    let refused = safetensors_dir_layout(&dir.0).unwrap_err();
    assert_eq!((refused.path, refused.fault), (third, LayoutFault::Trailing(7)));
    let error: mlx_rt::Error = safetensors_dir_layout(&dir.0).unwrap_err().into();
    assert!(error.message().contains("model-00003.safetensors: 7 bytes after the last array"), "{error:?}");
}

#[test]
fn the_headers_of_a_directory_list_every_array_with_its_file() {
    let dir = Scratch::new("headers");
    let two = dir.write("b.safetensors", TWO, 16, b"", None);
    let one = r#"{"w":{"dtype":"U32","shape":[2,1],"data_offsets":[0,8]}}"#;
    let first = dir.write("a.safetensors", one, 8, b"", None);
    fs::write(dir.0.join("config.json"), "{}").unwrap();
    let headers = safetensors_headers(&dir.0).unwrap();
    // the files in the order of their names, as they are loaded
    assert_eq!(headers.iter().map(|file| file.path.clone()).collect::<Vec<_>>(), [first.clone(), two.clone()]);
    assert_eq!(headers[0].bytes, 8 + one.len() as u64 + 8);
    assert_eq!(headers[0].data, 8 + one.len() as u64);
    assert!(headers[0].metadata.is_empty());
    assert_eq!(headers[1].metadata.get("format").map(String::as_str), Some("mlx"));
    // the arrays in the order they lie in the file, each where the file has it
    let entries = &headers[1].entries;
    assert_eq!(
        entries.iter().map(|e| (e.name.as_str(), e.begin, e.end)).collect::<Vec<_>>(),
        [("a", 0, 8), ("b", 8, 16)]
    );
    assert_eq!(headers[1].data + entries[1].end, headers[1].bytes);
    assert_eq!((entries[0].dtype.as_str(), entries[0].shape.as_slice()), ("F32", &[2u64][..]));
    assert_eq!(Dtype::from_safetensors(&headers[0].entries[0].dtype), Some(Dtype::Uint32));
    // one file alone
    assert_eq!(safetensors_headers(&two).unwrap(), headers[1..]);

    // bytes that belong to no array are not looked for, as loading does not
    let loose = Scratch::new("headers-loose");
    let file = loose.write("m.safetensors", TWO, 16, b"more", None);
    assert_eq!(safetensors_headers(&file).unwrap()[0].entries.len(), 2);
    assert_eq!(safetensors_layout(&file).unwrap_err().fault, LayoutFault::Trailing(4));
    // what loading does not read is an error: no file, no header, an array outside the file
    let empty = Scratch::new("headers-empty");
    assert!(safetensors_headers(&empty.0).unwrap_err().message().contains("no .safetensors file"));
    assert!(safetensors_headers(empty.0.join("none.safetensors")).is_err());
    assert!(safetensors_headers(empty.write("short.safetensors", "not json", 0, b"", None)).is_err());
    assert!(safetensors_headers(empty.write("out.safetensors", TWO, 12, b"", None)).is_err());
}

#[test]
fn element_types_by_the_names_headers_have_for_them() {
    for (name, dtype) in
        [("F32", Dtype::Float32), ("BF16", Dtype::Bfloat16), ("U32", Dtype::Uint32), ("BOOL", Dtype::Bool)]
    {
        assert_eq!(Dtype::from_safetensors(name), Some(dtype));
        assert_eq!(dtype.safetensors_name(), Some(name));
    }
    assert_eq!(Dtype::from_safetensors("F8_E4M3"), None);
    assert_eq!(Dtype::from_safetensors("f32"), None);
}

#[test]
fn stored_arrays_are_checked_as_a_packed_layer_is() {
    let four = Quantization::Affine { group_size: 64, bits: 4 };
    // 128 values a row: 16 packed words, 2 groups
    let (weight, scales) = ((Dtype::Uint32, &[10u64, 16][..]), (Dtype::Float16, &[10u64, 2][..]));
    assert_eq!(four.stored_fault(weight, scales, true), None);
    assert!(four.stored_fault(weight, scales, false).unwrap().contains("it has no biases"));
    assert!(four.stored_fault((Dtype::Float32, weight.1), scales, true).unwrap().contains("not packed uint32"));
    assert!(four.stored_fault(weight, (Dtype::Uint8, scales.1), true).unwrap().contains("its scales have elements"));
    // another width than the arrays were packed with
    let eight = Quantization::Affine { group_size: 64, bits: 8 };
    assert!(eight.stored_fault(weight, scales, true).unwrap().contains("rows of the same length"));
    // a float format keeps a byte a scale and has no biases
    let scales = (Dtype::Uint8, &[10u64, 4][..]);
    assert_eq!(Quantization::Mxfp4.stored_fault(weight, scales, false), None);
    assert!(Quantization::Mxfp4.stored_fault(weight, scales, true).unwrap().contains("it has biases"));
}
