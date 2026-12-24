//! The layout of safetensors files, checked from their headers alone before anything is loaded.
//!
//! A safetensors file is 8 bytes of header length (little endian), that many bytes of JSON, and
//! the arrays' bytes one after another to the end of the file. A loader takes each array from the
//! place its header entry names and looks at nothing else, so bytes between two arrays or after
//! the last are never read: a file can carry them unnoticed. [`safetensors_layout`] accepts a file
//! only when it is its header and its arrays and nothing more.
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// The longest header read: the limit of the reference implementation.
const MAX_HEADER: u64 = 100 << 20;

/// An array as a safetensors header describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsEntry {
    pub name: String,
    /// The element type as the header writes it (`F32`, `BF16`, `U32`); `?` when it has none
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Where the array's bytes are, from the first byte after the header
    pub begin: u64,
    pub end: u64,
}

/// What is wrong with a file's layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutFault {
    /// The file cannot be opened or is not a regular file (a link is followed to what it names)
    Unreadable,
    /// Shorter than the 8 bytes of the header's length
    NoLength,
    /// The header's length, which is more than the file has or than a header may have
    HeaderLength(u64),
    /// The header is not a JSON object
    NotJson,
    /// The array's `data_offsets` are not two numbers in order
    Offsets(String),
    /// So many bytes before the array belong to no array
    Gap { array: String, bytes: u64 },
    /// The array starts inside the one before it
    Overlap(String),
    /// So many bytes follow the last array
    Trailing(u64),
    /// The file ends so many bytes before its last array does
    Truncated(u64),
    /// A directory without a `.safetensors` file
    NoFiles,
}

/// A file (or, for [`LayoutFault::NoFiles`], a directory) and what is wrong with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutError {
    pub path: PathBuf,
    pub fault: LayoutFault,
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let path = self.path.display();
        match &self.fault {
            LayoutFault::Unreadable => write!(f, "{path}: cannot be read"),
            LayoutFault::NoLength => write!(f, "{path}: shorter than 8 bytes"),
            LayoutFault::HeaderLength(length) => write!(f, "{path}: a header of {length} bytes is more than the file"),
            LayoutFault::NotJson => write!(f, "{path}: its header is not a JSON object"),
            LayoutFault::Offsets(array) => write!(f, "{path}: the data_offsets of {array}"),
            LayoutFault::Gap { array, bytes } => write!(f, "{path}: {bytes} bytes before {array} belong to no array"),
            LayoutFault::Overlap(array) => write!(f, "{path}: {array} overlaps the array before it"),
            LayoutFault::Trailing(bytes) => write!(f, "{path}: {bytes} bytes after the last array"),
            LayoutFault::Truncated(bytes) => write!(f, "{path}: {bytes} bytes shorter than its header says"),
            LayoutFault::NoFiles => write!(f, "{path} has no .safetensors file"),
        }
    }
}

impl std::error::Error for LayoutError {}

impl From<LayoutError> for crate::Error {
    fn from(error: LayoutError) -> crate::Error {
        crate::Error::new(error.to_string())
    }
}

/// Opens a file and reads its header: the header's length, its JSON, and the size of the file.
/// The size is that of the file opened, so a symbolic link (as in the Hugging Face cache) is
/// measured as the file it names.
fn header(path: &Path) -> Result<(u64, Value, u64), LayoutFault> {
    let mut file = File::open(path).map_err(|_| LayoutFault::Unreadable)?;
    let meta = file.metadata().map_err(|_| LayoutFault::Unreadable)?;
    if !meta.is_file() {
        return Err(LayoutFault::Unreadable);
    }
    let size = meta.len();
    let mut lead = [0u8; 8];
    if size < 8 || file.read_exact(&mut lead).is_err() {
        return Err(LayoutFault::NoLength);
    }
    let length = u64::from_le_bytes(lead);
    if length > MAX_HEADER.min(size - 8) {
        return Err(LayoutFault::HeaderLength(length));
    }
    let mut raw = vec![0u8; length as usize];
    file.read_exact(&mut raw).map_err(|_| LayoutFault::NotJson)?;
    let value: Value = serde_json::from_slice(&raw).map_err(|_| LayoutFault::NotJson)?;
    if !value.is_object() {
        return Err(LayoutFault::NotJson);
    }
    Ok((length, value, size))
}

/// The arrays of a header, in the order they lie in the file.
fn entries_of(header: &Value) -> Result<Vec<SafetensorsEntry>, LayoutFault> {
    let mut entries = Vec::new();
    for (key, value) in header.as_object().into_iter().flatten() {
        if key == "__metadata__" {
            continue;
        }
        let listed = value.get("data_offsets").and_then(Value::as_array);
        let offsets: Option<Vec<u64>> = listed.map(|list| list.iter().filter_map(Value::as_u64).collect());
        let (begin, end) = match offsets.as_deref() {
            Some(&[begin, end]) if end >= begin && listed.is_some_and(|list| list.len() == 2) => (begin, end),
            _ => return Err(LayoutFault::Offsets(key.clone())),
        };
        entries.push(SafetensorsEntry {
            name: key.clone(),
            dtype: value.get("dtype").and_then(Value::as_str).unwrap_or("?").to_string(),
            shape: value
                .get("shape")
                .and_then(Value::as_array)
                .map(|shape| shape.iter().filter_map(Value::as_u64).collect())
                .unwrap_or_default(),
            begin,
            end,
        });
    }
    entries.sort_by(|a, b| (a.begin, a.end, &a.name).cmp(&(b.begin, b.end, &b.name)));
    Ok(entries)
}

fn layout(path: &Path) -> Result<Vec<SafetensorsEntry>, LayoutFault> {
    let (length, header, size) = header(path)?;
    let entries = entries_of(&header)?;
    let mut at = 0u64;
    for entry in &entries {
        if entry.begin > at {
            return Err(LayoutFault::Gap { array: entry.name.clone(), bytes: entry.begin - at });
        }
        if entry.begin < at {
            return Err(LayoutFault::Overlap(entry.name.clone()));
        }
        at = entry.end;
    }
    let expected = 8u64.saturating_add(length).saturating_add(at);
    if size > expected {
        return Err(LayoutFault::Trailing(size - expected));
    }
    if size < expected {
        return Err(LayoutFault::Truncated(expected - size));
    }
    Ok(entries)
}

/// The arrays of a safetensors file, in the order they lie in it, if the file is exactly its
/// header and its arrays: the arrays follow one another from the first byte after the header
/// without a gap or an overlap, and the last one ends where the file ends. Only the header is
/// read.
pub fn safetensors_layout(path: impl AsRef<Path>) -> Result<Vec<SafetensorsEntry>, LayoutError> {
    let path = path.as_ref();
    layout(path).map_err(|fault| LayoutError { path: path.to_path_buf(), fault })
}

/// The `.safetensors` files of a directory in the order of their names; none for a directory
/// that cannot be read.
fn files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "safetensors"))
        .collect();
    files.sort();
    files
}

/// [`safetensors_layout`] of every `.safetensors` file of a directory, as a check before the
/// directory is loaded: one file that fails refuses the directory, and so does a directory with
/// no such file. The arrays of all the files by name; an array a later file has again is the
/// later file's, as when the files are loaded in the order of their names.
pub fn safetensors_dir_layout(dir: impl AsRef<Path>) -> Result<Vec<SafetensorsEntry>, LayoutError> {
    let dir = dir.as_ref();
    let files = files(dir);
    if files.is_empty() {
        return Err(LayoutError { path: dir.to_path_buf(), fault: LayoutFault::NoFiles });
    }
    let mut all: Vec<SafetensorsEntry> = Vec::new();
    for file in &files {
        for entry in safetensors_layout(file)? {
            all.retain(|earlier| earlier.name != entry.name);
            all.push(entry);
        }
    }
    all.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(all)
}

/// The bytes of a directory's `.safetensors` files together. A symbolic link counts as the file
/// it names, which is what loading reads; a file that cannot be measured counts as nothing.
pub fn safetensors_dir_bytes(dir: impl AsRef<Path>) -> u64 {
    files(dir.as_ref()).iter().filter_map(|path| std::fs::metadata(path).ok()).map(|meta| meta.len()).sum()
}

/// A safetensors file as its header describes it: where the arrays' bytes start, and each
/// array's name, element type, shape and place.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SafetensorsFile {
    pub path: PathBuf,
    /// The size of the file
    pub bytes: u64,
    /// The first byte after the header, from the start of the file: an array's bytes are
    /// `data + entry.begin .. data + entry.end` of the file
    pub data: u64,
    /// The arrays, in the order they lie in the file
    pub entries: Vec<SafetensorsEntry>,
    /// The header's `__metadata__`: the entries that are text
    pub metadata: HashMap<String, String>,
}

/// The headers of the safetensors files at `path`: of one file, or of every `.safetensors` file
/// of a directory in the order of their names, which is the order
/// [`Params::from_dir`](crate::Params::from_dir) reads them in. Only the headers are read: no
/// array's bytes, whatever the files' sizes.
///
/// The files are opened and their headers read as loading reads them
/// ([`StoredArrays`](crate::StoredArrays), [`weights_fingerprint`](crate::weights_fingerprint)):
/// an error is a file that loading does not read either (one that cannot be opened, a header
/// that is not JSON, an array placed outside the file), or a directory without a `.safetensors`
/// file. Unlike [`safetensors_layout`], bytes that belong to no array are not looked for. An
/// element type is the header's name for it ([`Dtype::from_safetensors`](crate::Dtype::from_safetensors)
/// gives the type, for those that are read).
pub fn safetensors_headers(path: impl AsRef<Path>) -> crate::Result<Vec<SafetensorsFile>> {
    let path = path.as_ref();
    let files = match path.is_dir() {
        true => crate::io::safetensors_files(path)?,
        false => vec![path.to_path_buf()],
    };
    let mut headers = Vec::with_capacity(files.len());
    for file in files {
        let header = crate::io::read_header(&file)?;
        let bad = |what: String| crate::Error::new(format!("{}: not a safetensors file: {what}", file.display()));
        let value: Value = serde_json::from_slice(&header.raw).map_err(|e| bad(format!("its header: {e}")))?;
        let entries = entries_of(&value).map_err(|_| bad(String::from("the places of its arrays")))?;
        let metadata = value
            .get("__metadata__")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
            .filter_map(|(key, value)| Some((key.clone(), value.as_str()?.to_string())))
            .collect();
        headers.push(SafetensorsFile {
            path: file,
            bytes: header.size,
            data: 8 + header.raw.len() as u64,
            entries,
            metadata,
        });
    }
    Ok(headers)
}
