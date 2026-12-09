//! NumPy's `.npy` and `.npz` files, and safetensors files from memory: the files that
//! tools/make_reference.py had NumPy and Python MLX write (tests/reference/files/), read here
//! from their paths and from their bytes, against what they hold (the `files` group). And the
//! other way: the same arrays written here, to files and to memory, against the bytes Python
//! wrote where those are a function of the contents (`.npy`, a safetensors file of one array:
//! the `written` group) and read back here; with `MLX_RT_WRITTEN_DIR` set, what was written is
//! left there for tools/read_written.py, which has Python read it.
use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rt::{
    load_npy, load_npy_bytes, load_npz, load_npz_bytes, load_safetensors, load_safetensors_bytes, save_npy,
    save_npy_bytes, save_npz, save_npz_bytes, save_npz_compressed, save_npz_compressed_bytes, save_safetensors,
    save_safetensors_bytes, Array, Bf16, Complex, Dtype, F16,
};

mod support;

use support::{keep, Case, Reference};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference");

fn reference() -> Reference {
    Reference::load("files")
}

fn file(name: &str) -> PathBuf {
    PathBuf::from(format!("{DIR}/files/{name}"))
}

fn bytes(name: &str) -> Vec<u8> {
    std::fs::read(file(name)).unwrap()
}

/// A directory of a test's own under the system's temporary one, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mlx-rt-files-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The values of an array as bytes, whatever its element type, for comparing two arrays exactly.
fn raw(array: &Array) -> (Vec<i32>, Option<Dtype>, Vec<u8>) {
    let bytes = match array.dtype().unwrap() {
        Dtype::Float64 => array.to_vec::<f64>().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect(),
        // flattened first: a copy in row-major order, also of a view and of a single value
        _ => array.reshape(&[-1]).unwrap().view(Dtype::Uint8).unwrap().to_vec::<u8>().unwrap(),
    };
    (array.shape(), array.dtype(), bytes)
}

/// Requires `got` to be what the listing says the file of `case` holds.
fn holds(case: &Case<'_>, got: &Array) {
    if case.dtype == "float64" {
        let expected: Vec<f64> =
            case.params["values"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let shape: Vec<i32> =
            case.params["shape"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
        assert_eq!(got.dtype(), Some(Dtype::Float64), "{}", case.name);
        assert_eq!(got.shape(), shape, "{}", case.name);
        let values = got.to_vec::<f64>().unwrap();
        assert!(values.iter().zip(&expected).all(|(g, e)| (g - e).abs() <= 1e-12 * e.abs().max(1.0)), "{}", case.name);
        return;
    }
    assert_eq!(raw(got), raw(case.array("output")), "{}", case.name);
}

#[test]
fn npy_files_hold_what_python_wrote() {
    let reference = reference();
    let cases = reference.cases("npy");
    assert_eq!(cases.len(), 22);
    for case in cases {
        // a file in column-major order is turned on the CPU
        if case.params["fortran"] == true && !mlx_rt::cpu::available() {
            continue;
        }
        let name = format!("{}.npy", case.name);
        holds(&case, &load_npy(file(&name)).unwrap());
        holds(&case, &load_npy_bytes(bytes(&name)).unwrap());
    }
}

#[test]
fn npy_values_are_read_as_their_host_types() {
    let half = load_npy(file("numpy_float16.npy")).unwrap();
    assert_eq!(half.dtype(), Some(Dtype::Float16));
    let values = half.to_vec::<F16>().unwrap();
    assert_eq!(values.len(), 12);
    assert_eq!(values[0].to_f32(), half.astype(Dtype::Float32).unwrap().to_vec_f32().unwrap()[0]);
    let complex = load_npy(file("numpy_complex64.npy")).unwrap().to_vec::<Complex>().unwrap();
    assert!(complex.iter().all(|z| z.re.abs() <= 100.0 && z.im.abs() <= 1.0 && z.im != 0.0));
    let brain = load_npy(file("mlx_bfloat16.npy")).unwrap();
    assert_eq!(brain.dtype(), Some(Dtype::Bfloat16));
    assert_eq!(brain.to_vec::<Bf16>().unwrap().len(), 24);
    // a loaded array computes on the GPU like any other
    let wide = load_npy(file("mlx_float32.npy")).unwrap();
    let doubled = wide.add(&wide).unwrap().to_vec_f32().unwrap();
    assert_eq!(doubled[5], 2.0 * wide.to_vec_f32().unwrap()[5]);
    // on another thread too
    let elsewhere = std::thread::spawn(|| load_npy(file("vector.npy")).unwrap().to_vec_f32().unwrap());
    assert_eq!(elsewhere.join().unwrap(), load_npy(file("vector.npy")).unwrap().to_vec_f32().unwrap());
}

#[test]
fn an_array_is_saved_as_python_saves_it() {
    let scratch = Scratch::new("save");
    let wide = load_npy(file("mlx_float32.npy")).unwrap();
    let path = scratch.0.join("out.npy");
    save_npy(&path, &wide).unwrap();
    // byte for byte the file Python MLX wrote for the same array
    assert_eq!(std::fs::read(&path).unwrap(), bytes("mlx_float32.npy"));
    // the result of a computation, a view, another element type, replacing the file
    let turned = wide.transpose().unwrap().astype(Dtype::Bfloat16).unwrap();
    save_npy(&path, &turned).unwrap();
    assert_eq!(raw(&load_npy(&path).unwrap()), raw(&turned));
    let scalar = Array::scalar(7i64).unwrap();
    save_npy(&path, &scalar).unwrap();
    let back = load_npy(&path).unwrap();
    assert_eq!((back.shape(), back.item::<i64>().unwrap()), (vec![], 7));
    // MLX would add the extension: refused instead
    assert!(save_npy(scratch.0.join("out"), &wide).is_err());
    assert!(save_npy(scratch.0.join("out.npz"), &wide).is_err());
    assert!(!scratch.0.join("out.npy.npy").exists() && !scratch.0.join("out").exists());
    assert!(save_npy(scratch.0.join("missing/out.npy"), &wide).is_err());
}

#[test]
fn what_is_not_an_npy_file_is_an_error() {
    let whole = bytes("mlx_float32.npy");
    // element types MLX does not have, and a version of the format it does not read
    for name in ["unread_complex128.npy", "unread_text.npy", "unread_version_3.npy"] {
        assert!(load_npy(file(name)).is_err(), "{name}");
        assert!(load_npy_bytes(bytes(name)).is_err(), "{name}");
    }
    assert!(load_npy(file("missing.npy")).is_err());
    assert!(load_npy(file("numpy.npz")).is_err());
    assert!(load_npy_bytes(Vec::new()).is_err());
    assert!(load_npy_bytes(whole[..9].to_vec()).is_err());
    assert!(load_npy_bytes(whole[..40].to_vec()).is_err());
    let mut other = whole.clone();
    other[0] = b'N';
    assert!(load_npy_bytes(other).is_err());
    // values that are not all there: an error here, not when the array is evaluated
    let cut = whole[..whole.len() - 1].to_vec();
    let failed = load_npy_bytes(cut.clone()).unwrap_err();
    assert!(failed.message().contains("96 bytes of values"), "{failed}");
    let scratch = Scratch::new("cut");
    std::fs::write(scratch.0.join("cut.npy"), &cut).unwrap();
    assert!(load_npy(scratch.0.join("cut.npy")).is_err());
    // more bytes than the values need are not an error, as for NumPy
    let mut longer = whole.clone();
    longer.extend_from_slice(&[0; 5]);
    assert_eq!(raw(&load_npy_bytes(longer).unwrap()), raw(&load_npy_bytes(whole).unwrap()));
}

/// Requires `arrays` to be the arrays of the reference's archives.
fn holds_the_weights(reference: &Reference, arrays: &HashMap<String, Array>, from: &str) {
    let cases = reference.cases("npz");
    assert_eq!(arrays.len(), cases.len(), "{from}");
    for case in cases {
        let key = case.params["key"].as_str().unwrap();
        let got = arrays.get(key).unwrap_or_else(|| panic!("{from} has no {key}"));
        assert_eq!(raw(got), raw(case.array("output")), "{from}: {key}");
    }
}

#[test]
fn npz_archives_hold_what_python_wrote() {
    let reference = reference();
    assert_eq!(reference.cases("npz").len(), 5);
    // stored: NumPy's, MLX's, and one written with Python's zipfile beside another file and
    // with a comment at its end
    for name in ["numpy.npz", "mlx.npz", "mixed.npz"] {
        holds_the_weights(&reference, &load_npz(file(name)).unwrap(), name);
        holds_the_weights(&reference, &load_npz_bytes(bytes(name)).unwrap(), name);
    }
    // an array is read when it is evaluated, after the others and the map are gone
    let mut arrays = load_npz(file("numpy.npz")).unwrap();
    let ids = arrays.remove("ids").unwrap();
    drop(arrays);
    assert_eq!(ids.to_vec::<i64>().unwrap(), vec![0, 1, 2, 3, 4, 5, 6]);
}

#[test]
fn compressed_archives_need_the_feature() {
    let reference = reference();
    for name in ["numpy_compressed.npz", "mlx_compressed.npz"] {
        let (from_path, from_bytes) = (load_npz(file(name)), load_npz_bytes(bytes(name)));
        if cfg!(feature = "npz-deflate") {
            holds_the_weights(&reference, &from_path.unwrap(), name);
            holds_the_weights(&reference, &from_bytes.unwrap(), name);
        } else {
            assert!(from_path.unwrap_err().message().contains("npz-deflate"));
            assert!(from_bytes.unwrap_err().message().contains("npz-deflate"));
        }
    }
    if cfg!(feature = "npz-deflate") {
        // damaged compressed bytes are an error, not other values
        let mut damaged = bytes("numpy_compressed.npz");
        // the first file's compressed bytes start after its local header, name and extra field
        let field = |at: usize| u16::from_le_bytes([damaged[at], damaged[at + 1]]) as usize;
        let start = 30 + field(26) + field(28);
        for byte in &mut damaged[start + 8..start + 16] {
            *byte ^= 0xa5;
        }
        let failed = load_npz_bytes(damaged).unwrap_err();
        assert!(failed.message().contains("damaged") || failed.message().contains("checksum"), "{failed}");
    }
}

/// One file of an archive made by [`zip`].
struct Member<'a> {
    name: &'a str,
    data: &'a [u8],
    method: u16,
    flags: u16,
}

/// A zip archive of stored files. With `zip64`, sizes and offsets are written the way archives
/// past 4 GiB have them: as 0xffffffff, with the values in an extra field and a zip64 end record.
fn zip(members: &[Member<'_>], zip64: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let mut directory = Vec::new();
    for member in members {
        let offset = out.len() as u64;
        let size = member.data.len() as u64;
        // local header, with an extra field the directory does not have
        out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04, 20, 0]);
        out.extend_from_slice(&member.flags.to_le_bytes());
        out.extend_from_slice(&member.method.to_le_bytes());
        out.extend_from_slice(&[0; 8]);
        out.extend_from_slice(&(size as u32).to_le_bytes());
        out.extend_from_slice(&(size as u32).to_le_bytes());
        out.extend_from_slice(&(member.name.len() as u16).to_le_bytes());
        out.extend_from_slice(&6u16.to_le_bytes());
        out.extend_from_slice(member.name.as_bytes());
        out.extend_from_slice(&[0xfe, 0xca, 2, 0, 0, 0]);
        out.extend_from_slice(member.data);

        let extra: Vec<u8> = match zip64 {
            true => [&[1u8, 0, 24, 0][..], &size.to_le_bytes(), &size.to_le_bytes(), &offset.to_le_bytes()].concat(),
            false => Vec::new(),
        };
        let narrow = |value: u64| if zip64 { u32::MAX } else { value as u32 };
        directory.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02, 45, 0, 45, 0]);
        directory.extend_from_slice(&member.flags.to_le_bytes());
        directory.extend_from_slice(&member.method.to_le_bytes());
        directory.extend_from_slice(&[0; 8]);
        directory.extend_from_slice(&narrow(size).to_le_bytes());
        directory.extend_from_slice(&narrow(size).to_le_bytes());
        directory.extend_from_slice(&(member.name.len() as u16).to_le_bytes());
        directory.extend_from_slice(&(extra.len() as u16).to_le_bytes());
        // no comment, the first disk, no attributes
        directory.extend_from_slice(&[0; 10]);
        directory.extend_from_slice(&narrow(offset).to_le_bytes());
        directory.extend_from_slice(member.name.as_bytes());
        directory.extend_from_slice(&extra);
    }
    let (start, size, count) = (out.len() as u64, directory.len() as u64, members.len() as u64);
    out.extend_from_slice(&directory);
    if zip64 {
        let record = out.len() as u64;
        out.extend_from_slice(&[0x50, 0x4b, 0x06, 0x06]);
        out.extend_from_slice(&44u64.to_le_bytes());
        out.extend_from_slice(&[45, 0, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&start.to_le_bytes());
        out.extend_from_slice(&[0x50, 0x4b, 0x06, 0x07, 0, 0, 0, 0]);
        out.extend_from_slice(&record.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
    }
    out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0]);
    let narrow16 = if zip64 { u16::MAX } else { count as u16 };
    let narrow32 = |value: u64| if zip64 { u32::MAX } else { value as u32 };
    out.extend_from_slice(&narrow16.to_le_bytes());
    out.extend_from_slice(&narrow16.to_le_bytes());
    out.extend_from_slice(&narrow32(size).to_le_bytes());
    out.extend_from_slice(&narrow32(start).to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    out
}

#[test]
fn archives_in_the_zip64_layout_are_read() {
    let (wide, vector) = (bytes("mlx_float32.npy"), bytes("vector.npy"));
    let members = [
        Member { name: "a/wide.npy", data: &wide, method: 0, flags: 0 },
        Member { name: "notes.txt", data: b"left out", method: 0, flags: 0 },
        Member { name: "vector.npy", data: &vector, method: 0, flags: 0 },
    ];
    for zip64 in [false, true] {
        let arrays = load_npz_bytes(zip(&members, zip64)).unwrap();
        let mut names: Vec<&str> = arrays.keys().map(String::as_str).collect();
        names.sort();
        assert_eq!(names, vec!["a/wide", "vector"], "zip64 {zip64}");
        assert_eq!(raw(&arrays["a/wide"]), raw(&load_npy(file("mlx_float32.npy")).unwrap()));
        assert_eq!(raw(&arrays["vector"]), raw(&load_npy(file("vector.npy")).unwrap()));
    }
    // an archive without arrays is an empty map
    let none = [Member { name: "notes.txt", data: b"left out", method: 0, flags: 0 }];
    assert!(load_npz_bytes(zip(&none, false)).unwrap().is_empty());
    assert!(load_npz_bytes(zip(&[], false)).unwrap().is_empty());
}

#[test]
fn what_is_not_an_npz_archive_is_an_error() {
    let whole = bytes("numpy.npz");
    assert!(load_npz(file("missing.npz")).is_err());
    assert!(load_npz(file("vector.npy")).is_err());
    assert!(load_npz_bytes(Vec::new()).is_err());
    assert!(load_npz_bytes(vec![0; 100]).is_err());
    // cut anywhere: the end record, the directory or an array is missing
    for keep in [whole.len() - 1, whole.len() - 30, whole.len() / 2, 40, 4] {
        assert!(load_npz_bytes(whole[..keep].to_vec()).is_err(), "{keep}");
    }
    // a directory that points outside the file
    let mut outside = whole.clone();
    let end = outside.len() - 22;
    outside[end + 16..end + 20].copy_from_slice(&u32::MAX.to_le_bytes()[..]);
    outside[end + 16] = 0xfe;
    assert!(load_npz_bytes(outside).is_err());
    // an encrypted file, a compression that is not deflate, an array that is not one
    let vector = bytes("vector.npy");
    let encrypted = [Member { name: "x.npy", data: &vector, method: 0, flags: 1 }];
    assert!(load_npz_bytes(zip(&encrypted, false)).unwrap_err().message().contains("encrypted"));
    let packed = [Member { name: "x.npy", data: &vector, method: 12, flags: 0 }];
    assert!(load_npz_bytes(zip(&packed, false)).unwrap_err().message().contains("method 12"));
    let other = [Member { name: "x.npy", data: b"not an array at all", method: 0, flags: 0 }];
    assert!(load_npz_bytes(zip(&other, false)).is_err());
    let cut = [Member { name: "x.npy", data: &vector[..vector.len() - 2], method: 0, flags: 0 }];
    assert!(load_npz_bytes(zip(&cut, true)).is_err());
    // the errors leave the thread usable
    assert_eq!(load_npz_bytes(whole).unwrap().len(), 5);
}

#[test]
fn a_safetensors_file_is_read_from_memory() {
    let path = format!("{DIR}/reference.safetensors");
    let (from_path, path_metadata) = load_safetensors(&path).unwrap();
    let (from_bytes, bytes_metadata) = load_safetensors_bytes(std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(path_metadata, bytes_metadata);
    assert!(bytes_metadata.contains_key("mlx_version"));
    assert_eq!(from_path.len(), from_bytes.len());
    for (name, expected) in &from_path {
        assert_eq!(raw(&from_bytes[name]), raw(expected), "{name}");
    }
    // one array kept and read after the rest is gone; the bytes live as long as it needs them
    let (mut arrays, _) = load_safetensors_bytes(std::fs::read(&path).unwrap()).unwrap();
    let name = from_path.keys().min().unwrap();
    let kept = arrays.remove(name).unwrap();
    drop(arrays);
    assert_eq!(raw(&kept), raw(&from_path[name]));
    // what this library writes, read back from memory, with its metadata
    let scratch = Scratch::new("safetensors");
    let written = scratch.0.join("w.safetensors");
    let weights = HashMap::from([("w".to_string(), Array::from_f32(&[1.0, 2.0, 3.0], &[3]).unwrap())]);
    save_safetensors(&written, &weights, &HashMap::from([("made".to_string(), "here".to_string())])).unwrap();
    let (back, metadata) = load_safetensors_bytes(std::fs::read(&written).unwrap()).unwrap();
    assert_eq!(back["w"].to_vec_f32().unwrap(), vec![1.0, 2.0, 3.0]);
    assert_eq!(metadata["made"], "here");
    // on another thread
    let other = written.clone();
    let elsewhere = std::thread::spawn(move || {
        let (arrays, _) = load_safetensors_bytes(std::fs::read(other).unwrap()).unwrap();
        arrays["w"].add(&arrays["w"]).unwrap().to_vec_f32().unwrap()
    });
    assert_eq!(elsewhere.join().unwrap(), vec![2.0, 4.0, 6.0]);
}

#[test]
fn bytes_that_are_not_a_safetensors_file_are_an_error() {
    let whole = std::fs::read(format!("{DIR}/reference.safetensors")).unwrap();
    assert!(load_safetensors_bytes(Vec::new()).is_err());
    assert!(load_safetensors_bytes(vec![1, 2, 3]).is_err());
    assert!(load_safetensors_bytes(whole[..20].to_vec()).is_err());
    // a header that promises more values than there are
    assert!(load_safetensors_bytes(whole[..whole.len() - 1].to_vec()).is_err());
    let mut header = whole.clone();
    header[8] = b'[';
    assert!(load_safetensors_bytes(header).is_err());
    assert!(!load_safetensors_bytes(whole).unwrap().0.is_empty());
}

/// The arrays of the reference's archives, by name.
fn weights(reference: &Reference) -> HashMap<String, Array> {
    let named = |case: Case<'_>| (case.params["key"].as_str().unwrap().to_string(), case.array("output").clone());
    reference.cases("npz").into_iter().map(named).collect()
}

/// The number of files in a directory.
fn files_in(scratch: &Scratch) -> usize {
    std::fs::read_dir(&scratch.0).unwrap().count()
}

#[test]
fn an_array_is_saved_to_memory_as_python_saves_it() {
    // byte for byte the files Python MLX wrote for the same arrays
    let wide = load_npy(file("mlx_float32.npy")).unwrap();
    let written = save_npy_bytes(&wide).unwrap();
    assert_eq!(written, bytes("mlx_float32.npy"));
    keep("float32.npy", &written);
    let brain = load_npy(file("mlx_bfloat16.npy")).unwrap();
    assert_eq!(save_npy_bytes(&brain).unwrap(), bytes("mlx_bfloat16.npy"));
    // and what save_npy writes to a file: the result of a computation, a view, other element
    // types, a single value
    let scratch = Scratch::new("npy-bytes");
    let path = scratch.0.join("out.npy");
    let arrays = [
        wide.transpose().unwrap().astype(Dtype::Bfloat16).unwrap(),
        wide.add(&wide).unwrap().slice(&[0, 1, 0], &[2, 3, 4], &[1, 1, 2]).unwrap(),
        Array::from_slice(&[true, false, true], &[3]).unwrap(),
        Array::from_slice(&[Complex { re: 1.0, im: -2.0 }], &[1, 1]).unwrap(),
        Array::scalar(7i64).unwrap(),
    ];
    for array in &arrays {
        let written = save_npy_bytes(array).unwrap();
        save_npy(&path, array).unwrap();
        assert_eq!(written, std::fs::read(&path).unwrap());
        assert_eq!(raw(&load_npy_bytes(written).unwrap()), raw(array));
    }
    // an array without elements
    let empty = Array::zeros(&[0, 3], Dtype::Float32).unwrap();
    let back = load_npy_bytes(save_npy_bytes(&empty).unwrap()).unwrap();
    assert_eq!((back.shape(), back.dtype()), (vec![0, 3], Some(Dtype::Float32)));
    // on another thread, and the same bytes there
    let elsewhere = std::thread::spawn(|| save_npy_bytes(&load_npy(file("mlx_float32.npy")).unwrap()).unwrap());
    assert_eq!(elsewhere.join().unwrap(), bytes("mlx_float32.npy"));
}

#[test]
fn a_safetensors_file_is_written_to_memory() {
    let written_reference = Reference::load("written");
    let case = &written_reference.cases("safetensors")[0];
    let one = HashMap::from([("w".to_string(), case.array("w").clone())]);
    let text = |(key, value): (&String, &serde_json::Value)| (key.clone(), value.as_str().unwrap().to_string());
    let metadata: HashMap<String, String> = case.params["metadata"].as_object().unwrap().iter().map(text).collect();
    assert_eq!(metadata.len(), 1);
    // one array and its metadata: byte for byte the file Python MLX wrote
    assert_eq!(save_safetensors_bytes(&one, &metadata).unwrap(), bytes("one.safetensors"));

    // several arrays of several element types: the order in the file is MLX's, so what is
    // compared is what a reader finds
    let reference = reference();
    let arrays = weights(&reference);
    let written = save_safetensors_bytes(&arrays, &metadata).unwrap();
    keep("weights.safetensors", &written);
    let (back, back_metadata) = load_safetensors_bytes(written.clone()).unwrap();
    assert_eq!(back_metadata, metadata);
    holds_the_weights(&reference, &back, "save_safetensors_bytes");
    // the bytes are a file
    let scratch = Scratch::new("safetensors-bytes");
    let path = scratch.0.join("w.safetensors");
    std::fs::write(&path, &written).unwrap();
    let (back, back_metadata) = load_safetensors(&path).unwrap();
    assert_eq!(back_metadata, metadata);
    holds_the_weights(&reference, &back, "the bytes as a file");

    // arrays that are not computed yet are; no arrays and no metadata is a file too
    let x = Array::from_f32(&[1.0, 2.0, 3.0], &[3]).unwrap();
    let computed = HashMap::from([("sum".to_string(), x.add(&x).unwrap()), ("x".to_string(), x)]);
    let (back, none) = load_safetensors_bytes(save_safetensors_bytes(&computed, &HashMap::new()).unwrap()).unwrap();
    assert_eq!(back["sum"].to_vec_f32().unwrap(), vec![2.0, 4.0, 6.0]);
    assert!(none.is_empty());
    let nothing = save_safetensors_bytes(&HashMap::new(), &HashMap::new()).unwrap();
    assert!(load_safetensors_bytes(nothing).unwrap().0.is_empty());
    // a name or a text that cannot be passed on is an error
    let bad = HashMap::from([("a\0b".to_string(), Array::scalar(1.0f32).unwrap())]);
    assert!(save_safetensors_bytes(&bad, &HashMap::new()).is_err());
    let bad_text = HashMap::from([("key".to_string(), "a\0b".to_string())]);
    assert!(save_safetensors_bytes(&computed, &bad_text).is_err());
    // on another thread
    let elsewhere = std::thread::spawn(|| {
        let arrays = HashMap::from([("w".to_string(), Array::from_f32(&[1.0, 2.0], &[2]).unwrap())]);
        let written = save_safetensors_bytes(&arrays, &HashMap::new()).unwrap();
        load_safetensors_bytes(written).unwrap().0["w"].to_vec_f32().unwrap()
    });
    assert_eq!(elsewhere.join().unwrap(), vec![1.0, 2.0]);
}

#[test]
fn an_npz_archive_is_written_and_read_back() {
    let reference = reference();
    let arrays = weights(&reference);
    let scratch = Scratch::new("npz");
    let path = scratch.0.join("w.npz");
    save_npz(&path, &arrays).unwrap();
    holds_the_weights(&reference, &load_npz(&path).unwrap(), "save_npz");
    let written = save_npz_bytes(&arrays).unwrap();
    holds_the_weights(&reference, &load_npz_bytes(written.clone()).unwrap(), "save_npz_bytes");
    // the file and the bytes are one archive, the same on every call
    assert_eq!(std::fs::read(&path).unwrap(), written);
    assert_eq!(save_npz_bytes(&arrays).unwrap(), written);
    keep("weights.npz", &written);

    // an array is in the archive as the .npy file it is alone: after a header of 30 bytes and
    // its name, before a directory entry of 46 bytes and the name, and an end record of 22
    let npy = bytes("mlx_float32.npy");
    let wide = HashMap::from([("wide".to_string(), load_npy(file("mlx_float32.npy")).unwrap())]);
    let single = save_npz_bytes(&wide).unwrap();
    assert_eq!(single.len(), 30 + 8 + npy.len() + 46 + 8 + 22);
    assert_eq!(&single[..4], b"PK\x03\x04");
    assert_eq!(&single[30..38], b"wide.npy");
    assert_eq!(single[38..38 + npy.len()], npy[..]);

    // the file is replaced by a complete one: arrays that are still to be read from the
    // archive at the path are, before it goes
    let lazily = load_npz(&path).unwrap();
    save_npz(&path, &lazily).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), written);
    drop(lazily);
    assert_eq!(files_in(&scratch), 1);
    // through a link, the file it points to is the one replaced
    let link = scratch.0.join("link.npz");
    std::os::unix::fs::symlink(&path, &link).unwrap();
    let one = HashMap::from([("one".to_string(), Array::scalar(1.0f32).unwrap())]);
    save_npz(&link, &one).unwrap();
    assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
    assert_eq!(load_npz(&path).unwrap()["one"].item_f32().unwrap(), 1.0);
    std::fs::remove_file(&link).unwrap();

    // names outside ASCII and with a path in them, bfloat16, a computed array, one without
    // elements, a single value
    let x = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let mixed = HashMap::from([
        ("层/权重.weight".to_string(), x.astype(Dtype::Bfloat16).unwrap()),
        ("blocks.0/mlp".to_string(), x.matmul(&x).unwrap().transpose().unwrap()),
        ("empty".to_string(), Array::zeros(&[0, 3], Dtype::Int32).unwrap()),
        (".scale".to_string(), Array::scalar(2.5f32).unwrap()),
    ]);
    let other = scratch.0.join("mixed.npz");
    save_npz(&other, &mixed).unwrap();
    keep("mixed.npz", &std::fs::read(&other).unwrap());
    let back = load_npz(&other).unwrap();
    assert_eq!(back.len(), 4);
    assert_eq!(raw(&back["层/权重.weight"]), raw(&mixed["层/权重.weight"]));
    assert_eq!(back["blocks.0/mlp"].to_vec_f32().unwrap(), vec![7.0, 15.0, 10.0, 22.0]);
    assert_eq!((back["empty"].shape(), back["empty"].dtype()), (vec![0, 3], Some(Dtype::Int32)));
    assert_eq!(back[".scale"].item_f32().unwrap(), 2.5);
    // no arrays: an archive of an end record alone
    let nothing = save_npz_bytes(&HashMap::new()).unwrap();
    assert_eq!(nothing.len(), 22);
    assert!(load_npz_bytes(nothing).unwrap().is_empty());

    // a path that does not end in .npz, a directory that is not there, a name the format has
    // no room for: errors that leave nothing behind
    assert!(save_npz(scratch.0.join("w"), &arrays).is_err());
    assert!(save_npz(scratch.0.join("w.npy"), &arrays).is_err());
    assert!(save_npz(scratch.0.join("missing/w.npz"), &arrays).is_err());
    let long = HashMap::from([("n".repeat(65532), Array::scalar(1.0f32).unwrap())]);
    assert!(save_npz(scratch.0.join("long.npz"), &long).is_err());
    assert!(save_npz_bytes(&long).is_err());
    // nor for an empty one, which Python MLX reads back under another name
    let unnamed = HashMap::from([(String::new(), Array::scalar(1.0f32).unwrap())]);
    assert!(save_npz(scratch.0.join("unnamed.npz"), &unnamed).is_err());
    assert!(save_npz_bytes(&unnamed).is_err());
    assert_eq!(files_in(&scratch), 2);
    // the longest name there is room for
    let longest = HashMap::from([("n".repeat(65531), Array::scalar(1.0f32).unwrap())]);
    let back = load_npz_bytes(save_npz_bytes(&longest).unwrap()).unwrap();
    assert_eq!(back.keys().next().unwrap().len(), 65531);
    // on another thread
    let elsewhere = std::thread::spawn(|| {
        let arrays = HashMap::from([("w".to_string(), Array::from_f32(&[1.0, 2.0], &[2]).unwrap())]);
        load_npz_bytes(save_npz_bytes(&arrays).unwrap()).unwrap()["w"].to_vec_f32().unwrap()
    });
    assert_eq!(elsewhere.join().unwrap(), vec![1.0, 2.0]);
}

#[test]
fn compressed_archives_are_written_with_the_feature() {
    let reference = reference();
    let arrays = weights(&reference);
    let scratch = Scratch::new("npz-compressed");
    let path = scratch.0.join("w.npz");
    let (to_path, to_bytes) = (save_npz_compressed(&path, &arrays), save_npz_compressed_bytes(&arrays));
    if !cfg!(feature = "npz-deflate") {
        assert!(to_path.unwrap_err().message().contains("npz-deflate"));
        assert!(to_bytes.unwrap_err().message().contains("npz-deflate"));
        assert_eq!(files_in(&scratch), 0);
        return;
    }
    to_path.unwrap();
    let written = to_bytes.unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), written);
    keep("weights_compressed.npz", &written);
    holds_the_weights(&reference, &load_npz(&path).unwrap(), "save_npz_compressed");
    holds_the_weights(&reference, &load_npz_bytes(written).unwrap(), "save_npz_compressed_bytes");
    // values that repeat take less room than stored
    let zeros = HashMap::from([("zeros".to_string(), Array::zeros(&[4096], Dtype::Float32).unwrap())]);
    let (packed, stored) = (save_npz_compressed_bytes(&zeros).unwrap(), save_npz_bytes(&zeros).unwrap());
    assert!(packed.len() * 20 < stored.len(), "{} against {}", packed.len(), stored.len());
    assert_eq!(load_npz_bytes(packed).unwrap()["zeros"].to_vec_f32().unwrap(), vec![0.0; 4096]);
}
