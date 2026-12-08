//! Reading and writing weights in the safetensors format.
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::ffi::{c_char, CStr, CString};
use std::fs::File;
use std::hash::Hasher;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use mlx_rt_sys as sys;

use crate::array::{Array, Stream};
use crate::error::{c_string, check, install_handler, Error, Result};

/// The arrays of a safetensors file by name, and the text metadata from its header.
///
/// The header is read here; the values of each array are read from the file when the array is
/// first evaluated, so a model's weights do not all have to fit in memory at once. MLX keeps the
/// file open for as long as an array that has not been read refers to it. Evaluate the arrays
/// before writing to the same path.
pub fn load_safetensors(path: impl AsRef<Path>) -> Result<(HashMap<String, Array>, HashMap<String, String>)> {
    install_handler();
    let file = c_path(path.as_ref())?;
    let mut arrays = ArrayMap::new();
    let mut metadata = TextMap::new();
    // reading a file is a CPU operation in MLX; the arrays it gives are used on the GPU like any other
    let stream = Stream::default_cpu();
    check(unsafe { sys::mlx_load_safetensors(&mut arrays.raw, &mut metadata.raw, file.as_ptr(), stream.raw) })?;
    Ok((arrays.entries()?, metadata.entries()?))
}

/// Writes the arrays, evaluating them first, and the metadata to a safetensors file. An existing
/// file is replaced once the new one is complete.
///
/// The path has to end in `.safetensors`: MLX would otherwise write to that path with the extension
/// added.
pub fn save_safetensors(
    path: impl AsRef<Path>,
    arrays: &HashMap<String, Array>,
    metadata: &HashMap<String, String>,
) -> Result<()> {
    install_handler();
    let path = path.as_ref();
    if path.extension().is_none_or(|e| e != "safetensors") {
        return Err(Error::new(format!("{} does not end in .safetensors", path.display())));
    }
    let file = c_path(path)?;
    let array_map = ArrayMap::new();
    for (name, array) in arrays {
        let name = c_string(name)?;
        check(unsafe { sys::mlx_map_string_to_array_insert(array_map.raw, name.as_ptr(), array.raw) })?;
    }
    let text_map = TextMap::new();
    for (key, value) in metadata {
        let (key, value) = (c_string(key)?, c_string(value)?);
        check(unsafe { sys::mlx_map_string_to_string_insert(text_map.raw, key.as_ptr(), value.as_ptr()) })?;
    }
    check(unsafe { sys::mlx_save_safetensors(file.as_ptr(), array_map.raw, text_map.raw) })
}

/// The `.safetensors` files of a directory, in the order of their names. A directory without one
/// is an error.
pub(crate) fn safetensors_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let failed = |e: std::io::Error| Error::new(format!("{}: {e}", dir.display()));
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(failed)? {
        let path = entry.map_err(failed)?.path();
        if path.extension().is_some_and(|e| e == "safetensors") {
            files.push(path);
        }
    }
    if files.is_empty() {
        return Err(Error::new(format!("{} has no .safetensors file", dir.display())));
    }
    files.sort();
    Ok(files)
}

/// The bytes read of an array at each of the places [`weights_fingerprint`] reads it.
const SAMPLE: u64 = 256;

/// A fingerprint of the weights at `path`, one `.safetensors` file or a directory (its
/// `.safetensors` files in the order of their names, as [`crate::Params::from_dir`] reads them),
/// made without reading the weights through: a hash of each file's size, of its header (the
/// names, element types, shapes and places of its arrays, and its metadata) and of at most
/// 768 bytes of each array (its first, middle and last 256; all of an array no longer than
/// that).
///
/// The same files give the same fingerprint wherever they are and whatever they are called; a
/// directory of one file gives that file's. Files that differ in size, in their headers or in
/// the bytes read give another. Two files with the same header whose arrays differ only between
/// the bytes read are not told apart: weights trained, merged or quantized again differ
/// throughout, a single value patched in place may not.
///
/// The hash is the standard library's [`DefaultHasher`], which may change with the toolchain: a
/// fingerprint names weights for one build of a program, not for ever.
pub fn weights_fingerprint(path: impl AsRef<Path>) -> Result<[u8; 16]> {
    let path = path.as_ref();
    let files = match path.is_dir() {
        true => safetensors_files(path)?,
        false => vec![path.to_path_buf()],
    };
    let mut hashers = [DefaultHasher::new(), DefaultHasher::new()];
    hashers[1].write_u8(1);
    for file in &files {
        fingerprint_file(file, &mut hashers)?;
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&hashers[0].finish().to_le_bytes());
    out[8..].copy_from_slice(&hashers[1].finish().to_le_bytes());
    Ok(out)
}

/// A safetensors file, opened, with what its header says: each array's name, the bytes it has in
/// the file (from the start of the file) and its entry.
pub(crate) struct Header {
    pub(crate) handle: File,
    /// The size of the file
    pub(crate) size: u64,
    /// The header as it is in the file
    pub(crate) raw: Vec<u8>,
    /// Name, first byte, the byte after the last, and the entry (`dtype`, `shape`)
    pub(crate) arrays: Vec<(String, u64, u64, serde_json::Value)>,
}

/// Opens a safetensors file and reads its header: 8 bytes of length and that many of JSON. The
/// arrays' bytes are not read. A place outside the file is an error.
pub(crate) fn read_header(file: &Path) -> Result<Header> {
    let failed = |e: std::io::Error| Error::new(format!("{}: {e}", file.display()));
    let bad = |what: &str| Error::new(format!("{}: not a safetensors file: {what}", file.display()));
    let handle = File::open(file).map_err(failed)?;
    let size = handle.metadata().map_err(failed)?.len();
    let mut length = [0u8; 8];
    handle.read_exact_at(&mut length, 0).map_err(|_| bad("shorter than 8 bytes"))?;
    let length = u64::from_le_bytes(length);
    if length > size - 8 {
        return Err(bad("its header is longer than the file"));
    }
    let mut raw = vec![0u8; length as usize];
    handle.read_exact_at(&mut raw, 8).map_err(failed)?;
    let entries: serde_json::Value = serde_json::from_slice(&raw).map_err(|e| bad(&format!("its header: {e}")))?;
    let serde_json::Value::Object(entries) = entries else {
        return Err(bad("its header is not an object"));
    };
    // where the arrays' bytes start, and how many there are
    let (data, room) = (8 + length, size - 8 - length);
    let mut arrays = Vec::new();
    for (name, entry) in entries {
        if name == "__metadata__" {
            continue;
        }
        let offsets = entry["data_offsets"].as_array().map(|pair| pair.iter().map(|v| v.as_u64()).collect::<Vec<_>>());
        match offsets.as_deref() {
            Some(&[Some(start), Some(end)]) if start <= end && end <= room => {
                arrays.push((name, data + start, data + end, entry))
            }
            _ => return Err(bad(&format!("the place of {name}"))),
        }
    }
    Ok(Header { handle, size, raw, arrays })
}

/// Adds one safetensors file to the hashes: its size, its header, and the sampled bytes of its
/// arrays in the order they lie in the file.
fn fingerprint_file(file: &Path, hashers: &mut [DefaultHasher; 2]) -> Result<()> {
    let failed = |e: std::io::Error| Error::new(format!("{}: {e}", file.display()));
    let header = read_header(file)?;
    let mut add = |bytes: &[u8]| {
        for hasher in hashers.iter_mut() {
            hasher.write_u64(bytes.len() as u64);
            hasher.write(bytes);
        }
    };
    add(&header.size.to_le_bytes());
    add(&header.raw);
    let mut ranges: Vec<(u64, u64)> = header.arrays.iter().map(|(_, start, end, _)| (*start, *end)).collect();
    ranges.sort();
    let mut bytes = [0u8; 3 * SAMPLE as usize];
    for (start, end) in ranges {
        let len = end - start;
        let windows = match len <= 3 * SAMPLE {
            true => vec![(start, len)],
            false => vec![(start, SAMPLE), (start + (len - SAMPLE) / 2, SAMPLE), (end - SAMPLE, SAMPLE)],
        };
        for (at, count) in windows {
            let part = &mut bytes[..count as usize];
            header.handle.read_exact_at(part, at).map_err(failed)?;
            add(part);
        }
    }
    Ok(())
}

/// The version of the MLX core this library was built with, such as `0.32.5`.
pub fn version() -> Result<String> {
    install_handler();
    let mut text = Text::new();
    check(unsafe { sys::mlx_version(&mut text.raw) })?;
    text.get()
}

fn c_path(path: &Path) -> Result<CString> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| Error::new(format!("{} has a zero byte in it", path.display())))
}

/// Copies text mlx-c owns. Names and metadata are UTF-8 in a safetensors file.
///
/// # Safety
/// `text` is null or points to a zero-terminated string that stays valid during the call.
unsafe fn owned(text: *const c_char) -> Result<String> {
    if text.is_null() {
        return Err(Error::new("MLX returned no text"));
    }
    CStr::from_ptr(text).to_str().map(str::to_owned).map_err(|_| Error::new("MLX returned text that is not UTF-8"))
}

/// mlx-c's map from names to arrays. It holds its own references to the arrays and is freed on
/// drop.
struct ArrayMap {
    raw: sys::mlx_map_string_to_array,
}

impl ArrayMap {
    fn new() -> Self {
        ArrayMap { raw: unsafe { sys::mlx_map_string_to_array_new() } }
    }

    /// Every entry, each array as a new handle that outlives the map.
    fn entries(&self) -> Result<HashMap<String, Array>> {
        /// Frees mlx-c's iterator on every way out of the loop.
        struct Walk(sys::mlx_map_string_to_array_iterator);
        impl Drop for Walk {
            fn drop(&mut self) {
                unsafe { sys::mlx_map_string_to_array_iterator_free(self.0) };
            }
        }
        let walk = Walk(unsafe { sys::mlx_map_string_to_array_iterator_new(self.raw) });
        let mut out = HashMap::new();
        loop {
            let mut name: *const c_char = std::ptr::null();
            let mut array = Array::empty();
            // 0 is an entry, 2 the end, anything else a failure
            match unsafe { sys::mlx_map_string_to_array_iterator_next(&mut name, &mut array.raw, walk.0) } {
                0 => out.insert(unsafe { owned(name) }?, array),
                2 => return Ok(out),
                status => return check(status).map(|_| out),
            };
        }
    }
}

impl Drop for ArrayMap {
    fn drop(&mut self) {
        unsafe { sys::mlx_map_string_to_array_free(self.raw) };
    }
}

/// mlx-c's map from text to text, freed on drop.
struct TextMap {
    raw: sys::mlx_map_string_to_string,
}

impl TextMap {
    fn new() -> Self {
        TextMap { raw: unsafe { sys::mlx_map_string_to_string_new() } }
    }

    fn entries(&self) -> Result<HashMap<String, String>> {
        struct Walk(sys::mlx_map_string_to_string_iterator);
        impl Drop for Walk {
            fn drop(&mut self) {
                unsafe { sys::mlx_map_string_to_string_iterator_free(self.0) };
            }
        }
        let walk = Walk(unsafe { sys::mlx_map_string_to_string_iterator_new(self.raw) });
        let mut out = HashMap::new();
        loop {
            let mut key: *const c_char = std::ptr::null();
            let mut value: *const c_char = std::ptr::null();
            // the two pointers are into the map, which outlives this loop
            match unsafe { sys::mlx_map_string_to_string_iterator_next(&mut key, &mut value, walk.0) } {
                0 => out.insert(unsafe { owned(key) }?, unsafe { owned(value) }?),
                2 => return Ok(out),
                status => return check(status).map(|_| out),
            };
        }
    }
}

impl Drop for TextMap {
    fn drop(&mut self) {
        unsafe { sys::mlx_map_string_to_string_free(self.raw) };
    }
}

/// mlx-c's string, for the calls that hand text back through one. Freed on drop.
struct Text {
    raw: sys::mlx_string,
}

impl Text {
    fn new() -> Self {
        Text { raw: unsafe { sys::mlx_string_new() } }
    }

    fn get(&self) -> Result<String> {
        unsafe { owned(sys::mlx_string_data(self.raw)) }
    }
}

impl Drop for Text {
    fn drop(&mut self) {
        unsafe { sys::mlx_string_free(self.raw) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A directory of a test's own under the system's temporary one, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("mlx-rt-fingerprint-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }

        fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The bytes of a safetensors file of uint8 arrays with these names and values.
    fn safetensors(arrays: &[(&str, &[u8])], shaped: bool) -> Vec<u8> {
        let mut entries = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, values) in arrays {
            let shape = match shaped {
                true => serde_json::json!([1, values.len()]),
                false => serde_json::json!([values.len()]),
            };
            let offsets = [data.len(), data.len() + values.len()];
            entries
                .insert(name.to_string(), serde_json::json!({"dtype": "U8", "shape": shape, "data_offsets": offsets}));
            data.extend_from_slice(values);
        }
        let header = serde_json::Value::Object(entries).to_string().into_bytes();
        [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat()
    }

    fn values(len: usize, seed: u8) -> Vec<u8> {
        (0..len).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
    }

    #[test]
    fn the_same_weights_have_the_same_fingerprint_wherever_they_are() {
        let scratch = Scratch::new("same");
        let (small, large) = (values(100, 1), values(100_000, 2));
        let bytes = safetensors(&[("a", &small[..]), ("b", &large[..])], false);
        let first = weights_fingerprint(scratch.file("first.safetensors", &bytes)).unwrap();
        let second = weights_fingerprint(scratch.file("second.safetensors", &bytes)).unwrap();
        assert_eq!(first, second);
        assert_ne!(first[..8], first[8..]);
        // a directory of one file gives that file's
        let dir = Scratch::new("same-dir");
        dir.file("model.safetensors", &bytes);
        dir.file("config.json", b"{}");
        assert_eq!(weights_fingerprint(&dir.0).unwrap(), first);
    }

    #[test]
    fn other_weights_have_another_fingerprint() {
        let scratch = Scratch::new("other");
        let (small, large) = (values(100, 1), values(100_000, 2));
        let of = |name: &str, bytes: &[u8]| weights_fingerprint(scratch.file(name, bytes)).unwrap();
        let base = of("base.safetensors", &safetensors(&[("a", &small[..]), ("b", &large[..])], false));
        // another name, another shape of the same bytes: the header
        assert_ne!(base, of("name.safetensors", &safetensors(&[("a", &small[..]), ("c", &large[..])], false)));
        assert_ne!(base, of("shape.safetensors", &safetensors(&[("a", &small[..]), ("b", &large[..])], true)));
        // the same header, other values: all of a small array is read, and the first, middle and
        // last bytes of a large one
        let mut changed = small.clone();
        changed[50] ^= 1;
        assert_ne!(base, of("small.safetensors", &safetensors(&[("a", &changed[..]), ("b", &large[..])], false)));
        for at in [0, 49_999, 99_999] {
            let mut changed = large.clone();
            changed[at] ^= 1;
            assert_ne!(
                base,
                of("large.safetensors", &safetensors(&[("a", &small[..]), ("b", &changed[..])], false)),
                "{at}"
            );
        }
        // weights that differ throughout
        let other = values(100_000, 3);
        assert_ne!(base, of("all.safetensors", &safetensors(&[("a", &small[..]), ("b", &other[..])], false)));
    }

    #[test]
    fn the_files_of_a_directory_count_in_the_order_of_their_names() {
        let (first, second) =
            (safetensors(&[("a", &values(900, 1)[..])], false), safetensors(&[("b", &values(900, 2)[..])], false));
        let dir = Scratch::new("order");
        dir.file("model-00001-of-00002.safetensors", &first);
        dir.file("model-00002-of-00002.safetensors", &second);
        let swapped = Scratch::new("order-swapped");
        swapped.file("model-00001-of-00002.safetensors", &second);
        swapped.file("model-00002-of-00002.safetensors", &first);
        let both = weights_fingerprint(&dir.0).unwrap();
        assert_ne!(both, weights_fingerprint(&swapped.0).unwrap());
        assert_ne!(both, weights_fingerprint(dir.0.join("model-00001-of-00002.safetensors")).unwrap());
        // only the weight files count
        dir.file("tokenizer.json", b"{}");
        assert_eq!(both, weights_fingerprint(&dir.0).unwrap());
    }

    #[test]
    fn a_file_that_is_not_safetensors_is_an_error() {
        let scratch = Scratch::new("bad");
        let whole = safetensors(&[("a", &values(900, 1)[..])], false);
        assert!(weights_fingerprint(scratch.file("short.safetensors", &[1, 2, 3])).is_err());
        assert!(weights_fingerprint(scratch.file("header.safetensors", &whole[..20])).is_err());
        assert!(weights_fingerprint(scratch.file("cut.safetensors", &whole[..whole.len() - 1])).is_err());
        assert!(weights_fingerprint(scratch.0.join("missing.safetensors")).is_err());
        // one bad file among a directory's
        assert!(weights_fingerprint(&scratch.0).is_err());
        let empty = Scratch::new("bad-empty");
        assert!(weights_fingerprint(&empty.0).is_err());
    }
}
