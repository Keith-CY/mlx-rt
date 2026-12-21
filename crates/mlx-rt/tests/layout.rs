//! The layout check of safetensors files: a file passes only when it is its header and its
//! arrays, and nothing else.
use std::fs;
use std::path::{Path, PathBuf};

use mlx_rt::{safetensors_dir_bytes, safetensors_dir_layout, safetensors_layout, LayoutFault};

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
    assert_eq!(
        fault(&dir.write("long.safetensors", TWO, 16, b"", Some(1 << 40))),
        LayoutFault::HeaderLength(1 << 40)
    );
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
