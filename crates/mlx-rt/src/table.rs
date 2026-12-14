//! Chosen rows of an array that stays in its safetensors file.
//!
//! A table of many gigabytes of which a model reads a few rows per token (a hashed embedding, a
//! stack of experts of which few are used) need not be in memory. [`StoredArrays`] reads the
//! headers of a checkpoint's files and nothing else; a [`RowTable`] over one array, or over a table
//! split into several, reads the rows asked for with `pread` at the places the header gives, and
//! hands them back as MLX arrays: unpacked, or as a small quantized table of their own.
//!
//! ```no_run
//! # use mlx_rt::{Quantization, Result, StoredArrays};
//! # fn rows() -> Result<()> {
//! let stored = StoredArrays::from_dir("model")?;
//! // a table in 4 bits in groups of 32, split over two arrays: weight, scales and biases of each
//! let scheme = Quantization::Affine { group_size: 32, bits: 4 };
//! let table = stored.quantized_table(&["table.shards.0", "table.shards.1"], scheme)?;
//! let rows = table.take(&[7, 1_250_030, 7])?; // [3, features], unpacked by MLX
//! # Ok(()) }
//! ```
//!
//! The model that owns such a table leaves its arrays out of its [`Params`](crate::Params) (with
//! [`Params::ignore`](crate::Params::ignore), so that they are never evaluated, which is what
//! would read them) and asks for rows here.
//!
//! # What a call costs
//!
//! [`RowTable::read`] sorts the rows asked for by their place in the files and reads each distinct
//! row once: one `pread` per row and stored array, so three for a row of a quantized table with
//! biases (its packed elements, its scales, its biases). Rows that lie within 4 KiB of each other
//! in one array are read together. The bytes go through the system's file cache: a row read
//! before, or sharing a page with one, costs a system call and a copy; a row read for the first
//! time costs a read of its pages from the disk. Memory beyond the rows returned is one small
//! buffer per reader. As a table is made, nothing is kept between calls, no thread is started and
//! nothing is read ahead. Ask for all the rows of a step in one call: the reads are then in the
//! order of the file.
//!
//! What can be asked for on top of that, each off until it is:
//!
//! - **Readers** ([`RowTable::with_readers`]). Reads that come from the disk take tens of
//!   microseconds each and the disk serves many at a time; reads that the file cache answers take
//!   less than one, and sharing them out only costs. A call therefore starts on the calling
//!   thread and times its reads, the first two each on its own: while they are fast it goes on
//!   alone, and when they are slow it shares the rest with up to that many readers, a reader for
//!   every two reads. The call after one that found the disk slow shares at once. The readers are
//!   threads the table keeps, started the first time they are needed and asleep between calls.
//! - **A cache of rows** ([`RowTable::with_cache`]): the bytes of the rows read last, as the
//!   files have them. A row that is in it costs a look and a copy on the calling thread, no
//!   system call; only the rows that are not are read. Its memory is the rows it holds and 12
//!   bytes for each.
//! - **Reading ahead** ([`RowTable::prefetch`]): the rows are read by the table's threads into
//!   the row cache (and the file cache) while the caller does something else.
//! - **One record per row** ([`RowTable::write_records`], [`StoredArrays::record_table`]): a
//!   second file in which the pieces of a row lie together, so that a row is one read and one
//!   page instead of one per stored array.
//! - **No file cache** ([`RowTable::without_file_cache`]): reads that leave nothing in the
//!   system's file cache, for a table with a row cache of its own.
//! - **Unpacking on the host** ([`Rows::unpack_on_host`]): the values of quantized rows computed
//!   here and handed to MLX as one array, which for the few rows of a token is cheaper than an
//!   operation of the graph.
//!
//! # Threads
//!
//! [`StoredArrays`], [`RowTable`] and [`Rows`] hold no MLX array and can be sent to and shared
//! between threads; reading keeps no position in a file, so calls on several threads do not wait
//! for each other except for the moments in which they look into the row cache. The rows of a
//! prompt can therefore be read on another thread while the worker computes. Making arrays of
//! them ([`Rows::unpack`], [`Rows::unpack_on_host`], [`Rows::arrays`], [`Rows::embedding`],
//! [`RowTable::take`]) belongs to the thread that computes with MLX, like every array.
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::array::Array;
use crate::dtype::{Bf16, Dtype};
use crate::error::{Error, Result};
use crate::io::{read_header, safetensors_files};
use crate::layers::Embedding;
use crate::quant::{dequantize, Quantization};

/// Rows closer than this in one array are read with one call.
const TOGETHER: u64 = 4096;

/// A read slower than this, on average over the reads timed together, came from the disk.
const SLOW_READ: Duration = Duration::from_micros(8);

/// The first two reads of a call came from the disk if each was slower than this: a read that
/// the file cache answers takes a microsecond or two, one from the disk 70 and more.
const SLOW_FIRST_READ: Duration = Duration::from_micros(20);

/// Reads shared among the readers came from the disk if the time of the call, times its readers,
/// is more than this for each: readers that get in each other's way over reads the file cache
/// answers reach 10 to 20 microseconds by that count.
const SLOW_SHARED_READ: Duration = Duration::from_micros(30);

/// The reads a call times together to see whether they are slow, after its first two.
const TIMED_TOGETHER: usize = 16;

/// The reads each reader is called for when the disk is slow.
const READS_PER_READER: usize = 2;

/// The slots of the row cache that a row can be in.
const WAYS: usize = 4;

/// The rows a read ahead takes at a time, so that a call that waits for its rows gets the
/// readers between two of them.
const AHEAD_TOGETHER: usize = 1024;

/// The key of a file's metadata that says what its records are made of.
const RECORDS_KEY: &str = "mlx_rt.records";

/// An open safetensors file.
pub(crate) struct Source {
    pub(crate) file: File,
    pub(crate) path: PathBuf,
}

/// Where one array lies.
#[derive(Clone)]
pub(crate) struct Stored {
    pub(crate) source: Arc<Source>,
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<u64>,
    /// Its first byte, from the start of the file
    pub(crate) start: u64,
}

impl Stored {
    /// The bytes of one row: an index along the first axis.
    pub(crate) fn row_bytes(&self) -> u64 {
        self.shape[1..].iter().product::<u64>() * self.dtype.size() as u64
    }
}

/// The arrays of one or more safetensors files as their headers describe them: names, element
/// types, shapes and places. Opening reads the headers only.
pub struct StoredArrays {
    arrays: HashMap<String, Stored>,
    /// For an array of records, the element type and shape of each piece of a row
    records: HashMap<String, Vec<(Dtype, Vec<i32>)>>,
}

/// The names safetensors headers have for the element types.
const DTYPE_NAMES: [(&str, Dtype); 14] = [
    ("BOOL", Dtype::Bool),
    ("U8", Dtype::Uint8),
    ("U16", Dtype::Uint16),
    ("U32", Dtype::Uint32),
    ("U64", Dtype::Uint64),
    ("I8", Dtype::Int8),
    ("I16", Dtype::Int16),
    ("I32", Dtype::Int32),
    ("I64", Dtype::Int64),
    ("F16", Dtype::Float16),
    ("BF16", Dtype::Bfloat16),
    ("F32", Dtype::Float32),
    ("F64", Dtype::Float64),
    ("C64", Dtype::Complex64),
];

/// The element type a safetensors header names.
pub(crate) fn dtype_of(name: &str) -> Option<Dtype> {
    DTYPE_NAMES.iter().find(|(known, _)| *known == name).map(|&(_, dtype)| dtype)
}

/// The name a safetensors header has for an element type.
pub(crate) fn name_of(dtype: Dtype) -> &'static str {
    DTYPE_NAMES.iter().find(|&&(_, known)| known == dtype).map_or("", |&(name, _)| name)
}

/// What a file's metadata says its records are made of, if it says so: the element type and
/// shape of each piece of a row, in the order they lie in a record.
fn records_of(raw: &[u8]) -> Option<Vec<(Dtype, Vec<i32>)>> {
    // the header was parsed once already; looking for the key first spares most files a second
    if !raw.windows(RECORDS_KEY.len()).any(|window| window == RECORDS_KEY.as_bytes()) {
        return None;
    }
    let header: serde_json::Value = serde_json::from_slice(raw).ok()?;
    let pieces: serde_json::Value = serde_json::from_str(header["__metadata__"][RECORDS_KEY].as_str()?).ok()?;
    pieces
        .as_array()?
        .iter()
        .map(|piece| {
            let shape: Option<Vec<i32>> =
                piece[1].as_array()?.iter().map(|n| n.as_u64().and_then(|n| i32::try_from(n).ok())).collect();
            Some((dtype_of(piece[0].as_str()?)?, shape?))
        })
        .collect()
}

impl StoredArrays {
    /// The arrays of these safetensors files. A name that is in two of the files is an error, and
    /// so is an array whose bytes are not as many as its shape and element type need.
    pub fn open<P: AsRef<Path>>(files: &[P]) -> Result<StoredArrays> {
        let mut arrays = HashMap::new();
        let mut records = HashMap::new();
        for file in files {
            let path = file.as_ref();
            let header = read_header(path)?;
            let pieces = records_of(&header.raw);
            let bad = |name: &str, what: &str| Error::new(format!("{}: {name}: {what}", path.display()));
            let source = Arc::new(Source { file: header.handle, path: path.to_path_buf() });
            for (name, start, end, entry) in header.arrays {
                let dtype = entry["dtype"].as_str().unwrap_or("");
                let dtype = dtype_of(dtype).ok_or_else(|| bad(&name, &format!("element type {dtype:?}")))?;
                let shape: Option<Vec<u64>> =
                    entry["shape"].as_array().and_then(|shape| shape.iter().map(|n| n.as_u64()).collect());
                let shape = shape.ok_or_else(|| bad(&name, "no shape"))?;
                let bytes = shape.iter().try_fold(dtype.size() as u64, |bytes, &n| bytes.checked_mul(n));
                if bytes != Some(end - start) || shape.iter().any(|&n| n > i32::MAX as u64) {
                    return Err(bad(&name, &format!("{} bytes for shape {shape:?} of {dtype:?}", end - start)));
                }
                if let (Some(pieces), true) = (&pieces, name.ends_with(".records")) {
                    records.insert(name.clone(), pieces.clone());
                }
                let stored = Stored { source: Arc::clone(&source), dtype, shape, start };
                if arrays.insert(name.clone(), stored).is_some() {
                    return Err(bad(&name, "is in a file read before as well"));
                }
            }
        }
        Ok(StoredArrays { arrays, records })
    }

    /// The arrays of every `.safetensors` file of a model directory.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<StoredArrays> {
        StoredArrays::open(&safetensors_files(dir.as_ref())?)
    }

    /// The names of the arrays, in order.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.arrays.keys().cloned().collect();
        names.sort();
        names
    }

    /// The element type and shape of the array of this name, if there is one.
    pub fn describe(&self, name: &str) -> Option<(Dtype, Vec<usize>)> {
        self.arrays.get(name).map(|stored| (stored.dtype, stored.shape.iter().map(|&n| n as usize).collect()))
    }

    pub(crate) fn get(&self, name: &str) -> Result<&Stored> {
        self.arrays.get(name).ok_or_else(|| Error::new(format!("the files have no array named {name}")))
    }

    /// A table of plain rows: the arrays of these names one after the other along their first
    /// axis, which counts the rows. One name is one array; several are a table stored in parts,
    /// which must agree in element type and in the shape of a row.
    pub fn table(&self, names: &[&str]) -> Result<RowTable> {
        let mut parts = Vec::new();
        for name in names {
            parts.push((name.to_string(), vec![self.get(name)?.clone()]));
        }
        RowTable::new(parts, None)
    }

    /// A table of quantized rows: for each path its `weight`, `scales` and, for a scheme that has
    /// them, `biases` (`<path>.weight` and so on), as a quantized layer is stored. Several paths
    /// are a table stored in parts. The arrays are checked against `scheme` as
    /// [`Linear::load`](crate::Linear::load) checks a layer's. The groups of a scheme lie along the
    /// last axis, so every row is unpacked on its own.
    pub fn quantized_table(&self, paths: &[&str], scheme: Quantization) -> Result<RowTable> {
        let affine = matches!(scheme, Quantization::Affine { .. });
        let mut parts = Vec::new();
        for path in paths {
            let mut columns = vec![self.get(&format!("{path}.weight"))?.clone()];
            columns.push(self.get(&format!("{path}.scales"))?.clone());
            match (affine, self.arrays.get(&format!("{path}.biases"))) {
                (true, Some(biases)) => columns.push(biases.clone()),
                (false, None) => {}
                (true, None) => {
                    return Err(Error::new(format!("{path} is not packed as {scheme:?}: it has no biases")))
                }
                (false, Some(_)) => {
                    return Err(Error::new(format!("{path} is not packed as {scheme:?}: it has biases")))
                }
            }
            parts.push((path.to_string(), columns));
        }
        RowTable::new(parts, Some(scheme))
    }

    /// A table stored one record per row, as [`RowTable::write_records`] writes it: for each path
    /// its `<path>.records`, in a file whose metadata says what the pieces of a record are. With
    /// the paths and the scheme of the table the file was written from, its rows are that
    /// table's, bit for bit; a row is one read instead of one per stored array.
    pub fn record_table(&self, paths: &[&str], scheme: Option<Quantization>) -> Result<RowTable> {
        let first = paths.first().ok_or_else(|| Error::new("a table of no arrays"))?;
        let name = |path: &str| format!("{path}.records");
        let columns = self.records.get(&name(first));
        let columns = columns.ok_or_else(|| Error::new(format!("the files have no records named {}", name(first))))?;
        let layout = Layout { columns: columns.clone(), scheme };
        let mut parts = Vec::new();
        for path in paths {
            let stored = self.get(&name(path))?;
            let same = self.records.get(&name(path)) == Some(columns);
            if !same || stored.shape.len() != 2 || stored.row_bytes() != layout.row_bytes() as u64 {
                return Err(Error::new(format!(
                    "{} has records of {:?} with {:?} in each, which are not rows like those of {first} ({columns:?})",
                    name(path),
                    stored.shape,
                    self.records.get(&name(path)),
                )));
            }
            let pieces = vec![Piece { stored: stored.clone(), at: 0, size: layout.row_bytes() }];
            parts.push(Part { name: path.to_string(), pieces });
        }
        match scheme {
            Some(scheme) => {
                let pieces = if matches!(scheme, Quantization::Affine { .. }) { 3 } else { 2 };
                if layout.columns.len() != pieces {
                    return Err(Error::new(format!(
                        "{first} is not packed as {scheme:?}: its records are {columns:?}"
                    )));
                }
                check_packing(first, &layout, scheme)?;
            }
            None if layout.columns.len() != 1 => {
                return Err(Error::new(format!("{first} has records of {columns:?}, which are not plain rows")));
            }
            None => {}
        }
        Ok(RowTable::of(parts, layout))
    }
}

impl std::fmt::Debug for StoredArrays {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "StoredArrays({} arrays)", self.arrays.len())
    }
}

/// A piece of every row of one part of a table: the stored array it is in, and where it lies in
/// the row as the table hands it out.
struct Piece {
    stored: Stored,
    /// Its first byte in a row's bytes
    at: usize,
    /// Its bytes: those of a row in `stored`
    size: usize,
}

/// One part of a table: the stored arrays of which every row has a piece. One for plain rows;
/// packed elements, scales and biases for quantized ones; one again for a table stored as records,
/// whose piece is the whole row.
struct Part {
    name: String,
    pieces: Vec<Piece>,
}

/// What a table's rows are, apart from where they lie.
#[derive(Debug, Clone, PartialEq)]
struct Layout {
    /// Element type and shape of each piece of a row: one for plain rows; packed elements, scales
    /// and biases for quantized ones
    columns: Vec<(Dtype, Vec<i32>)>,
    scheme: Option<Quantization>,
}

impl Layout {
    fn column_bytes(&self, column: usize) -> usize {
        let (dtype, shape) = &self.columns[column];
        shape.iter().map(|&n| n as usize).product::<usize>() * dtype.size()
    }

    /// Where a piece starts in a row's bytes: the pieces lie one after the other.
    fn column_at(&self, column: usize) -> usize {
        (0..column).map(|before| self.column_bytes(before)).sum()
    }

    fn row_bytes(&self) -> usize {
        self.column_at(self.columns.len())
    }

    /// The shape of a row's values: for quantized rows, unpacked.
    fn row_shape(&self) -> Vec<i32> {
        let mut shape = self.columns[0].1.clone();
        if let (Some(scheme), Some(last)) = (self.scheme, shape.last_mut()) {
            *last = *last * 32 / scheme.bits();
        }
        shape
    }
}

/// What a [`RowTable`] is, shared with the threads that read for it.
struct Inner {
    parts: Vec<Part>,
    /// The number of rows up to and including each part
    ends: Vec<u64>,
    layout: Layout,
    /// The most threads that read at once, the caller's among them
    readers: usize,
    cache: Option<Cache>,
    pool: Pool,
    /// Whether the last call that timed its reads found them slow
    slow: AtomicBool,
}

/// A table whose rows are read from its files when asked for. See the [module](self) for what a
/// call costs and what may be shared between threads.
pub struct RowTable {
    inner: Arc<Inner>,
}

impl RowTable {
    fn new(parts: Vec<(String, Vec<Stored>)>, scheme: Option<Quantization>) -> Result<RowTable> {
        let (first_name, first) = parts.first().ok_or_else(|| Error::new("a table of no arrays"))?;
        let piece = |stored: &Stored| (stored.dtype, stored.shape[1..].iter().map(|&n| n as i32).collect::<Vec<_>>());
        for (name, columns) in &parts {
            if columns.iter().any(|stored| stored.shape.is_empty()) {
                return Err(Error::new(format!("{name} has an array without axes, so no rows")));
            }
        }
        let layout = Layout { columns: first.iter().map(piece).collect(), scheme };
        for (name, columns) in &parts {
            let count = columns[0].shape[0];
            let same = columns.iter().map(piece).eq(layout.columns.iter().cloned());
            if !same || columns.iter().any(|stored| stored.shape[0] != count) {
                let shapes: Vec<_> = columns.iter().map(|stored| (stored.dtype, &stored.shape)).collect();
                return Err(Error::new(format!(
                    "{name} has arrays of {shapes:?}, which are not rows like those of {first_name} ({:?})",
                    layout.columns
                )));
            }
        }
        if let Some(scheme) = scheme {
            check_packing(first_name, &layout, scheme)?;
        }
        let parts = parts
            .into_iter()
            .map(|(name, columns)| {
                let pieces = columns.into_iter().enumerate().map(|(column, stored)| Piece {
                    stored,
                    at: layout.column_at(column),
                    size: layout.column_bytes(column),
                });
                Part { name, pieces: pieces.collect() }
            })
            .collect();
        Ok(RowTable::of(parts, layout))
    }

    /// The table of these parts, each with the same rows' pieces as `layout` describes them.
    fn of(parts: Vec<Part>, layout: Layout) -> RowTable {
        let mut ends = Vec::new();
        let mut rows = 0u64;
        for part in &parts {
            rows += part.pieces[0].stored.shape[0];
            ends.push(rows);
        }
        let slow = AtomicBool::new(false);
        RowTable { inner: Arc::new(Inner { parts, ends, layout, readers: 1, cache: None, pool: Pool::new(), slow }) }
    }

    /// The table with something about it changed: when nothing of it is being read ahead any more.
    fn changed(mut self, change: impl FnOnce(&mut Inner)) -> RowTable {
        loop {
            if let Some(inner) = Arc::get_mut(&mut self.inner) {
                change(inner);
                return self;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Reads with up to `readers` threads at once, the calling one among them; 1, the default,
    /// reads on the calling thread alone. The other readers are called when a call finds its
    /// reads slow, which is when the rows are not in the file cache: see the [module](self).
    pub fn with_readers(self, readers: usize) -> RowTable {
        self.changed(|inner| inner.readers = readers.max(1))
    }

    /// Has the first call share its reads among the readers at once, instead of timing two of them
    /// first: for a table opened where its rows cannot be in the file cache, as after a model of
    /// many gigabytes was loaded. Calls after the first go by what the one before found.
    pub fn expecting_slow_reads(self) -> RowTable {
        self.changed(|inner| inner.slow.store(true, Ordering::Relaxed))
    }

    /// Keeps the rows read last, up to `rows` of them rounded up to a power of two, as the bytes
    /// the files have for them; 0, the default, keeps none. A row asked for again while it is kept
    /// is copied from there on the calling thread, with no system call. A row has four places it
    /// can be kept in, and takes that of the one among them that was asked for longest ago.
    /// The memory is [`RowTable::row_bytes`] and 12 bytes for each row that fits, taken from the
    /// system as rows come in.
    pub fn with_cache(self, rows: usize) -> RowTable {
        self.changed(|inner| {
            inner.cache = (rows > 0).then(|| Cache::new(rows, inner.layout.row_bytes()));
        })
    }

    /// Reads without the system's file cache: what is read is not kept by the system and does not
    /// push other pages out of memory, and a row read again comes from the disk again. For a
    /// table with a row cache of its own ([`RowTable::with_cache`]) and prompts whose rows would
    /// fill gigabytes of file cache; slower otherwise. The table opens its files a second time for
    /// this. On systems other than macOS the reads are as before.
    pub fn without_file_cache(self) -> Result<RowTable> {
        let mut opened: HashMap<PathBuf, Arc<Source>> = HashMap::new();
        let mut sources = Vec::new();
        for piece in self.inner.parts.iter().flat_map(|part| &part.pieces) {
            let path = &piece.stored.source.path;
            if let Some(source) = opened.get(path) {
                sources.push(Arc::clone(source));
                continue;
            }
            let failed = |e: std::io::Error| Error::new(format!("{}: {e}", path.display()));
            let file = File::open(path).map_err(failed)?;
            no_file_cache(&file).map_err(failed)?;
            let source = Arc::new(Source { file, path: path.clone() });
            opened.insert(path.clone(), Arc::clone(&source));
            sources.push(source);
        }
        Ok(self.changed(|inner| {
            let pieces = inner.parts.iter_mut().flat_map(|part| part.pieces.iter_mut());
            for (piece, source) in pieces.zip(sources) {
                piece.stored.source = source;
            }
        }))
    }

    /// The number of rows.
    pub fn rows(&self) -> u64 {
        self.inner.rows()
    }

    /// The shape of one row as [`RowTable::take`] gives it: for a quantized table, unpacked.
    pub fn row_shape(&self) -> Vec<i32> {
        self.inner.layout.row_shape()
    }

    /// How the rows are packed; `None` for plain ones.
    pub fn quantization(&self) -> Option<Quantization> {
        self.inner.layout.scheme
    }

    /// The bytes one row has in the files.
    pub fn row_bytes(&self) -> usize {
        self.inner.layout.row_bytes()
    }

    /// Reads the rows of these numbers, in this order; a number may repeat. This is the part that
    /// touches the files and may run on any thread; an error if a number is not a row of the table
    /// or a read fails.
    pub fn read(&self, rows: &[u64]) -> Result<Rows> {
        let mut records = Bytes::new(rows.len() * self.row_bytes());
        self.inner.fetch(rows, records.as_mut_slice(), true)?;
        Ok(Rows { count: rows.len(), records, layout: self.inner.layout.clone() })
    }

    /// [`RowTable::read`] and [`Rows::unpack`]: the rows of these numbers as one array,
    /// `[rows.len(), ...]` with the shape of a row after it, a quantized table's unpacked by MLX.
    pub fn take(&self, rows: &[u64]) -> Result<Array> {
        self.read(rows)?.unpack()
    }

    /// [`RowTable::read`] and [`Rows::unpack_on_host`]: the same array as [`RowTable::take`], a
    /// quantized table's unpacked here where the host can.
    pub fn take_on_host(&self, rows: &[u64]) -> Result<Array> {
        self.read(rows)?.unpack_on_host()
    }

    /// Reads these rows ahead, on the table's own threads, and returns at once. With a row cache
    /// the rows are in it afterwards, as far as they fit; without one they are in the system's
    /// file cache. A call that asks for some of them before they have arrived reads those itself.
    /// The rows are taken in order, about a thousand at a time, and a call of [`RowTable::read`]
    /// in between gets the readers first.
    pub fn prefetch(&self, rows: &[u64]) -> Prefetch {
        let state = Arc::new((Mutex::new(None), Condvar::new()));
        let (inner, rows, done) = (Arc::clone(&self.inner), rows.to_vec(), Arc::clone(&state));
        self.inner.pool.start(Box::new(move || {
            let size = inner.layout.row_bytes();
            let mut scratch = vec![0u8; AHEAD_TOGETHER.min(rows.len()) * size];
            let mut some = rows.chunks(AHEAD_TOGETHER);
            let result = some.try_for_each(|some| inner.fetch(some, &mut scratch[..some.len() * size], false));
            // the table may end with this thread's hold on it: before the caller is told
            drop(inner);
            *done.0.lock().unwrap() = Some(result);
            done.1.notify_all();
        }));
        Prefetch { state }
    }

    /// How the row cache has been used since the table was made; `None` without one.
    pub fn cache_use(&self) -> Option<CacheUse> {
        self.inner.cache.as_ref().map(|cache| CacheUse {
            hits: cache.hits.load(Ordering::Relaxed),
            misses: cache.misses.load(Ordering::Relaxed),
            rows: cache.slots,
            bytes: cache.slots * (cache.size + 12),
        })
    }

    /// Writes the table as one record per row into a safetensors file: for each part an array
    /// `<path>.records` of bytes, `[rows, row_bytes]`, a row's pieces one after the other, and in
    /// the file's metadata what the pieces are. [`StoredArrays::record_table`] opens it. The file
    /// is as large as the table; it is written from front to back, reading the table in order.
    pub fn write_records(&self, file: impl AsRef<Path>) -> Result<()> {
        self.inner.write_records(file.as_ref())
    }
}

impl std::fmt::Debug for RowTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RowTable")
            .field("rows", &self.rows())
            .field("row_shape", &self.row_shape())
            .field("quantization", &self.inner.layout.scheme)
            .field("parts", &self.inner.parts.len())
            .finish()
    }
}

/// Rows being read ahead: see [`RowTable::prefetch`].
pub struct Prefetch {
    state: Arc<(Mutex<Option<Result<()>>>, Condvar)>,
}

impl Prefetch {
    /// Whether the rows have all been read, or a read has failed.
    pub fn is_done(&self) -> bool {
        self.state.0.lock().unwrap().is_some()
    }

    /// Waits until the rows have been read: an error if a number was not a row of the table or a
    /// read failed.
    pub fn wait(self) -> Result<()> {
        let mut result = self.state.0.lock().unwrap();
        loop {
            match result.take() {
                Some(result) => return result,
                None => result = self.state.1.wait(result).unwrap(),
            }
        }
    }
}

impl std::fmt::Debug for Prefetch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Prefetch(done: {})", self.is_done())
    }
}

/// How a table's row cache has been used: see [`RowTable::cache_use`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheUse {
    /// Rows asked for that were in the cache
    pub hits: u64,
    /// Rows asked for that were not, and were read
    pub misses: u64,
    /// The rows that fit
    pub rows: usize,
    /// The memory of the cache when it is full
    pub bytes: usize,
}

/// Turns the system's file cache off for the reads of this file.
#[cfg(target_os = "macos")]
fn no_file_cache(file: &File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn fcntl(fd: std::ffi::c_int, cmd: std::ffi::c_int, ...) -> std::ffi::c_int;
    }
    const F_NOCACHE: std::ffi::c_int = 48;
    // SAFETY: the descriptor is open, and F_NOCACHE takes one int
    match unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1 as std::ffi::c_int) } {
        -1 => Err(std::io::Error::last_os_error()),
        _ => Ok(()),
    }
}

#[cfg(not(target_os = "macos"))]
fn no_file_cache(_file: &File) -> std::io::Result<()> {
    Ok(())
}

/// The place the rows of a call go to, shared by the readers: each writes the bytes of its own
/// rows and nothing else.
#[derive(Clone, Copy)]
struct Out {
    start: *mut u8,
    len: usize,
}

// SAFETY: the readers of one call write to ranges that do not overlap (the positions of a read are
// its own), and the call does not return before they are done
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    /// The bytes from `at`, `len` of them.
    ///
    /// # Safety
    /// No other thread may read or write this range while the slice lives.
    #[allow(clippy::mut_from_ref)]
    unsafe fn range(&self, at: usize, len: usize) -> &mut [u8] {
        assert!(at + len <= self.len);
        std::slice::from_raw_parts_mut(self.start.add(at), len)
    }
}

impl Inner {
    fn rows(&self) -> u64 {
        *self.ends.last().unwrap_or(&0)
    }

    /// Reads the rows of these numbers into `out`, a row's bytes after the other in the order
    /// asked for. `first` is a call that someone waits for; the others read rows ahead.
    fn fetch(&self, rows: &[u64], out: &mut [u8], first: bool) -> Result<()> {
        let total = self.rows();
        if let Some(row) = rows.iter().find(|&&row| row >= total) {
            return Err(Error::new(format!("row {row} of a table of {total} rows")));
        }
        // the rows still to read: all of them, or those the cache does not have
        let mut order: Vec<u32> = match &self.cache {
            Some(cache) => cache.lookup(rows, out, first),
            None => (0..rows.len() as u32).collect(),
        };
        if order.is_empty() {
            return Ok(());
        }
        // in the order of the files: part by part, and within a part by number
        order.sort_unstable_by_key(|&at| rows[at as usize]);
        let mut reads = Vec::new();
        let mut begin = 0;
        while begin < order.len() {
            let part = self.ends.partition_point(|&end| end <= rows[order[begin] as usize]);
            let below = if part == 0 { 0 } else { self.ends[part - 1] };
            let mut end = begin;
            while end < order.len() && rows[order[end] as usize] < self.ends[part] {
                end += 1;
            }
            for piece in &self.parts[part].pieces {
                plan(piece, below, rows, &order[begin..end], begin, &mut reads);
            }
            begin = end;
        }
        self.run(&reads, rows, &order, Out { start: out.as_mut_ptr(), len: out.len() }, first)?;
        if let Some(cache) = &self.cache {
            cache.insert(rows, &order, out);
        }
        Ok(())
    }

    /// Carries the reads out, on this thread and, when they are slow, shared with the readers.
    fn run(&self, reads: &[Read<'_>], rows: &[u64], order: &[u32], out: Out, first: bool) -> Result<()> {
        let size = self.layout.row_bytes();
        let one = |read: &Read<'_>, buffer: &mut Vec<u8>| -> Result<()> {
            let failed = |e: std::io::Error| Error::new(format!("{}: {e}", read.source.path.display()));
            if read.count == 1 {
                // one row: straight to its place
                let at = order[read.first] as usize * size + read.at;
                // SAFETY: this position's piece is this read's alone
                let into = unsafe { out.range(at, read.size) };
                return read.source.file.read_exact_at(into, read.offset).map_err(failed);
            }
            buffer.resize(read.bytes(), 0);
            read.source.file.read_exact_at(buffer, read.offset).map_err(failed)?;
            for &at in &order[read.first..read.first + read.count] {
                let from = (rows[at as usize] - read.row) as usize * read.size;
                // SAFETY: as above; a row asked for twice has two positions
                let into = unsafe { out.range(at as usize * size + read.at, read.size) };
                into.copy_from_slice(&buffer[from..from + read.size]);
            }
            Ok(())
        };
        let enough = |left: usize| self.readers > 1 && left >= 2 * READS_PER_READER;
        let next = AtomicUsize::new(0);
        let mut share = enough(reads.len()) && self.slow.load(Ordering::Relaxed);
        if !share {
            // alone, timing the reads: the first two one by one, then every few together
            let mut buffer = Vec::new();
            let (mut timed, mut until, mut since) = (0, 1, Instant::now());
            loop {
                let at = next.fetch_add(1, Ordering::Relaxed);
                let Some(read) = reads.get(at) else { break };
                one(read, &mut buffer)?;
                if at + 1 < until || self.readers == 1 {
                    continue;
                }
                let slow = match until - timed {
                    1 => since.elapsed() > SLOW_FIRST_READ,
                    reads => since.elapsed() > SLOW_READ * reads as u32,
                };
                if slow && until == 1 {
                    // the first read of a table is slow whatever the disk is like (the file's
                    // first use): the second, timed alone as well, says which it was
                    (timed, until, since) = (1, 2, Instant::now());
                    continue;
                }
                if slow && enough(reads.len() - until) {
                    share = true;
                    break;
                }
                self.slow.store(slow, Ordering::Relaxed);
                (timed, until, since) = (until, until + TIMED_TOGETHER, Instant::now());
            }
        }
        if !share {
            return Ok(());
        }
        // the rest among the readers, this thread one of them
        let left = reads.len() - next.load(Ordering::Relaxed).min(reads.len());
        let helpers = (left / READS_PER_READER).min(self.readers - 1);
        let grab = (left / (helpers + 1) / 64).clamp(1, 64);
        let failed: Mutex<Option<Error>> = Mutex::new(None);
        let stop = AtomicBool::new(false);
        let work = || {
            let mut buffer = Vec::new();
            while !stop.load(Ordering::Relaxed) {
                let from = next.fetch_add(grab, Ordering::Relaxed);
                if from >= reads.len() {
                    break;
                }
                for read in &reads[from..(from + grab).min(reads.len())] {
                    if let Err(error) = one(read, &mut buffer) {
                        stop.store(true, Ordering::Relaxed);
                        failed.lock().unwrap().get_or_insert(error);
                        return;
                    }
                }
            }
        };
        let since = Instant::now();
        self.pool.share(helpers, self.readers, first, &work);
        // what a read took, had they been one after the other
        let each = since.elapsed() * (helpers + 1) as u32 / left.max(1) as u32;
        self.slow.store(each > SLOW_SHARED_READ, Ordering::Relaxed);
        match failed.into_inner().unwrap() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn write_records(&self, file: &Path) -> Result<()> {
        const ROWS_TOGETHER: u64 = 1 << 16;
        let failed = |e: std::io::Error| Error::new(format!("{}: {e}", file.display()));
        let size = self.layout.row_bytes();
        // the header: the pieces of a record in the metadata, and an array of bytes for each part
        let pieces: Vec<serde_json::Value> =
            self.layout.columns.iter().map(|(dtype, shape)| serde_json::json!([name_of(*dtype), shape])).collect();
        let mut metadata = serde_json::Map::new();
        metadata
            .insert(String::from(RECORDS_KEY), serde_json::Value::String(serde_json::Value::Array(pieces).to_string()));
        let mut header = serde_json::Map::new();
        header.insert(String::from("__metadata__"), serde_json::Value::Object(metadata));
        let mut at = 0u64;
        for part in &self.parts {
            let rows = part.pieces[0].stored.shape[0];
            let end = at + rows * size as u64;
            let entry = serde_json::json!({"dtype": "U8", "shape": [rows, size], "data_offsets": [at, end]});
            if header.insert(format!("{}.records", part.name), entry).is_some() {
                return Err(Error::new(format!("{} is a part of the table twice", part.name)));
            }
            at = end;
        }
        let mut header = serde_json::Value::Object(header).to_string().into_bytes();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut to = std::io::BufWriter::with_capacity(1 << 22, File::create(file).map_err(failed)?);
        to.write_all(&(header.len() as u64).to_le_bytes()).map_err(failed)?;
        to.write_all(&header).map_err(failed)?;
        let (mut records, mut column) = (Vec::new(), Vec::new());
        for part in &self.parts {
            let rows = part.pieces[0].stored.shape[0];
            let mut row = 0;
            while row < rows {
                let count = ROWS_TOGETHER.min(rows - row) as usize;
                records.resize(count * size, 0);
                for piece in &part.pieces {
                    let source = &piece.stored.source;
                    column.resize(count * piece.size, 0);
                    let offset = piece.stored.start + row * piece.size as u64;
                    let read = source.file.read_exact_at(&mut column, offset);
                    read.map_err(|e| Error::new(format!("{}: {e}", source.path.display())))?;
                    for (record, bytes) in records.chunks_mut(size).zip(column.chunks(piece.size)) {
                        record[piece.at..piece.at + piece.size].copy_from_slice(bytes);
                    }
                }
                to.write_all(&records).map_err(failed)?;
                row += count as u64;
            }
        }
        to.into_inner().map_err(|e| failed(e.into_error()))?.sync_all().map_err(failed)
    }
}

/// The reads of one piece for the rows `order` (positions in `rows`, ascending by row, all in the
/// piece's part, whose first row is `below`): rows near each other together.
fn plan<'a>(piece: &'a Piece, below: u64, rows: &[u64], order: &[u32], first: usize, reads: &mut Vec<Read<'a>>) {
    let stored = &piece.stored;
    let size = piece.size as u64;
    let mut current: Option<Read<'a>> = None;
    for (index, &at) in order.iter().enumerate() {
        let row = rows[at as usize];
        // the gap to the last row read is small: one read reaches this row too
        if let Some(read) = current.as_mut().filter(|read| (row - read.last) * size <= TOGETHER + size) {
            read.last = row;
            read.count += 1;
            continue;
        }
        reads.extend(current.take());
        let offset = stored.start + (row - below) * size;
        let source: &Source = &stored.source;
        let (at, size) = (piece.at, piece.size);
        current = Some(Read { source, at, offset, size, row, last: row, first: first + index, count: 1 });
    }
    reads.extend(current);
}

/// That the pieces of a row can be what `scheme` says they are: the checks of a quantized layer.
fn check_packing(name: &str, layout: &Layout, scheme: Quantization) -> Result<()> {
    let wrong = |why: String| Error::new(format!("{name} is not packed as {scheme:?}: {why}"));
    let (weight, scales) = (&layout.columns[0], &layout.columns[1]);
    if weight.0 != Dtype::Uint32 {
        return Err(wrong(format!("its weight has elements of {:?}, not packed uint32", weight.0)));
    }
    let affine = matches!(scheme, Quantization::Affine { .. });
    if affine == (scales.0 == Dtype::Uint8) {
        return Err(wrong(format!("its scales have elements of {:?}", scales.0)));
    }
    let (Some(&packed), Some(&groups)) = (weight.1.last(), scales.1.last()) else {
        return Err(wrong(String::from("its arrays have one axis, so its rows have none to pack along")));
    };
    if packed as i64 * 32 != groups as i64 * scheme.group_size() as i64 * scheme.bits() as i64
        || weight.1[..weight.1.len() - 1] != scales.1[..scales.1.len() - 1]
        || layout.columns.get(2).is_some_and(|biases| biases != scales)
    {
        return Err(wrong(format!(
            "rows of {:?} packed elements with scales of {:?} do not have the same length under it",
            weight.1, scales.1
        )));
    }
    Ok(())
}

/// One call of `pread`: `count` rows of the request, from row `row` to row `last` of one stored
/// array, in one piece.
struct Read<'a> {
    source: &'a Source,
    /// Where the piece lies in a row's bytes
    at: usize,
    offset: u64,
    /// The bytes of a row in this array
    size: usize,
    row: u64,
    last: u64,
    /// The rows it serves: `count` positions of the sorted order from `first`
    first: usize,
    count: usize,
}

impl Read<'_> {
    fn bytes(&self) -> usize {
        (self.last - self.row + 1) as usize * self.size
    }
}

/// The rows read last, as the files have them. A row has [`WAYS`] slots it can be in, next to
/// each other; a row that comes in takes an empty one of them, or that of the row asked for
/// longest ago.
struct Cache {
    /// The slots, a power of two
    slots: usize,
    /// The bytes of a row
    size: usize,
    state: Mutex<Slots>,
    hits: AtomicU64,
    misses: AtomicU64,
}

struct Slots {
    /// The row in each slot, plus one; 0 for none
    tags: Vec<u64>,
    /// The call that asked for the slot's row last
    used: Vec<u32>,
    data: Vec<u8>,
    /// Counts the calls
    call: u32,
}

impl Cache {
    fn new(rows: usize, size: usize) -> Cache {
        let slots = rows.max(WAYS).next_power_of_two();
        // zeroed memory that the system hands over page by page as rows are written
        let state = Slots { tags: vec![0; slots], used: vec![0; slots], data: vec![0; slots * size], call: 0 };
        Cache { slots, size, state: Mutex::new(state), hits: AtomicU64::new(0), misses: AtomicU64::new(0) }
    }

    /// The first of the slots a row can be in.
    fn set(&self, row: u64) -> usize {
        let sets = (self.slots / WAYS) as u64;
        // the high bits of a product with an odd constant: rows near each other spread out
        let mixed = row.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
        ((mixed * sets) >> 32) as usize * WAYS
    }

    /// Copies the rows the cache has to their places in `out` and returns the positions of the
    /// others. `counted` calls are those someone waits for, whose rows count as used and as hits.
    fn lookup(&self, rows: &[u64], out: &mut [u8], counted: bool) -> Vec<u32> {
        let size = self.size;
        let mut missing = Vec::new();
        let mut slots = self.state.lock().unwrap();
        let slots = &mut *slots;
        if counted {
            slots.call = slots.call.wrapping_add(1);
        }
        for (at, &row) in rows.iter().enumerate() {
            let set = self.set(row);
            match slots.tags[set..set + WAYS].iter().position(|&tag| tag == row + 1) {
                Some(way) => {
                    let slot = set + way;
                    out[at * size..][..size].copy_from_slice(&slots.data[slot * size..][..size]);
                    if counted {
                        slots.used[slot] = slots.call;
                    }
                }
                None => missing.push(at as u32),
            }
        }
        if counted {
            self.hits.fetch_add((rows.len() - missing.len()) as u64, Ordering::Relaxed);
            self.misses.fetch_add(missing.len() as u64, Ordering::Relaxed);
        }
        missing
    }

    /// Takes in the rows at the positions `order` (ascending by row), whose bytes are in `out`.
    fn insert(&self, rows: &[u64], order: &[u32], out: &[u8]) {
        let size = self.size;
        let mut slots = self.state.lock().unwrap();
        let slots = &mut *slots;
        let mut last = None;
        for &at in order {
            let row = rows[at as usize];
            if last.replace(row) == Some(row) {
                continue;
            }
            let set = self.set(row);
            // where it is already (another call brought it), an empty slot, or the one used
            // longest ago: by the calls since, which may have wrapped around
            let free = slots.tags[set..set + WAYS].iter().position(|&tag| tag == row + 1 || tag == 0);
            let way = free.unwrap_or_else(|| {
                let age = |way: &usize| slots.call.wrapping_sub(slots.used[set + way]);
                (0..WAYS).max_by_key(age).unwrap_or(0)
            });
            let slot = set + way;
            slots.tags[slot] = row + 1;
            slots.used[slot] = slots.call;
            slots.data[slot * size..][..size].copy_from_slice(&out[at as usize * size..][..size]);
        }
    }
}

/// Something for one of the table's threads to do.
enum Task {
    /// A share of the reads of a call that waits for them
    Help(Arc<Help>),
    /// Rows to read ahead
    Run(Box<dyn FnOnce() + Send>),
}

/// The reads of one call, for the threads that help with them.
struct Help {
    /// Reads until none are left. The call it borrows from does not return while `left` is not 0.
    work: *const (dyn Fn() + Sync),
    /// The helpers called for that have not finished: waiting for a thread, or reading
    left: Mutex<usize>,
    done: Condvar,
}

// SAFETY: `work` is `Sync`, and outlives every use: see `Pool::share`
unsafe impl Send for Help {}
unsafe impl Sync for Help {}

/// The threads a table keeps for reading: started when first needed, asleep when there is nothing
/// to read, and gone some time after the table is.
struct Pool {
    shared: Arc<Shared>,
    /// The threads started
    threads: Mutex<usize>,
}

struct Shared {
    tasks: Mutex<VecDeque<Task>>,
    wake: Condvar,
    over: AtomicBool,
}

impl Shared {
    /// What a thread of the pool does: tasks, until the pool is over and none are left.
    fn serve(&self) {
        loop {
            let task = {
                let mut tasks = self.tasks.lock().unwrap();
                loop {
                    if let Some(task) = tasks.pop_front() {
                        break task;
                    }
                    if self.over.load(Ordering::Relaxed) {
                        return;
                    }
                    tasks = self.wake.wait(tasks).unwrap();
                }
            };
            match task {
                Task::Run(run) => run(),
                Task::Help(help) => {
                    // SAFETY: the call this belongs to waits for `left` to reach 0
                    unsafe { (*help.work)() };
                    *help.left.lock().unwrap() -= 1;
                    help.done.notify_all();
                }
            }
        }
    }
}

impl Pool {
    fn new() -> Pool {
        let shared = Shared { tasks: Mutex::new(VecDeque::new()), wake: Condvar::new(), over: AtomicBool::new(false) };
        Pool { shared: Arc::new(shared), threads: Mutex::new(0) }
    }

    /// Has `count` threads or more from now on, if the system gives them; the number it has.
    fn at_least(&self, count: usize) -> usize {
        let mut threads = self.threads.lock().unwrap();
        while *threads < count {
            let shared = Arc::clone(&self.shared);
            let thread = std::thread::Builder::new().name(String::from("mlx-rt-rows"));
            if thread.spawn(move || shared.serve()).is_err() {
                // no more threads to be had: the readers there are do the work
                break;
            }
            *threads += 1;
        }
        *threads
    }

    /// Hands a task to a thread of the pool, which has one at least from now on.
    fn start(&self, run: Box<dyn FnOnce() + Send>) {
        if self.at_least(1) == 0 {
            // no thread could be started: here and now
            return run();
        }
        self.shared.tasks.lock().unwrap().push_back(Task::Run(run));
        self.shared.wake.notify_one();
    }

    /// Runs `work` on this thread and on up to `helpers` of the pool's at once, and returns when
    /// all of them have. The pool grows to `most` threads for it at most. `first` puts the call
    /// before those that wait for a thread already.
    fn share(&self, helpers: usize, most: usize, first: bool, work: &(dyn Fn() + Sync)) {
        // a thread that reads ahead may be the caller, and is not there to help itself
        self.at_least((helpers + 1).min(most));
        // SAFETY: only the lifetime changes; the guard below keeps this call from returning,
        // by any way out, before every helper has finished or been called off
        let work: *const (dyn Fn() + Sync) = unsafe { std::mem::transmute(work as *const (dyn Fn() + Sync + '_)) };
        let help = Arc::new(Help { work, left: Mutex::new(helpers), done: Condvar::new() });
        {
            let mut tasks = self.shared.tasks.lock().unwrap();
            for _ in 0..helpers {
                match first {
                    true => tasks.push_front(Task::Help(Arc::clone(&help))),
                    false => tasks.push_back(Task::Help(Arc::clone(&help))),
                }
            }
        }
        self.shared.wake.notify_all();
        struct Wait<'a>(&'a Shared, &'a Arc<Help>);
        impl Drop for Wait<'_> {
            fn drop(&mut self) {
                // the helpers no thread has taken up are called off; the others are waited for
                let mut tasks = self.0.tasks.lock().unwrap();
                let before = tasks.len();
                tasks.retain(|task| !matches!(task, Task::Help(help) if Arc::ptr_eq(help, self.1)));
                let called_off = before - tasks.len();
                drop(tasks);
                let mut left = self.1.left.lock().unwrap();
                *left -= called_off;
                while *left > 0 {
                    left = self.1.done.wait(left).unwrap();
                }
            }
        }
        let _wait = Wait(&self.shared, &help);
        // SAFETY: the pointer is the reference this call was given
        unsafe { (*work)() };
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // the threads end when they have nothing left to do; nobody waits for them, since the
        // last hold on a table may be that of one of them
        self.shared.over.store(true, Ordering::Relaxed);
        let _tasks = self.shared.tasks.lock().unwrap();
        self.shared.wake.notify_all();
    }
}

/// Bytes that start where any element type can.
struct Bytes {
    words: Vec<u64>,
    len: usize,
}

impl Bytes {
    fn new(len: usize) -> Bytes {
        Bytes { words: vec![0; len.div_ceil(8)], len }
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: the words are `len` bytes or more of initialised memory, and any byte is a u8
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as in `as_slice`, and any u8 written leaves the words valid
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast(), self.len) }
    }
}

/// Rows read from a [`RowTable`], as the bytes the files have for them. No MLX array is in it: it
/// can be made on one thread and turned into arrays on the thread that computes.
pub struct Rows {
    count: usize,
    /// A row's pieces one after the other, row after row
    records: Bytes,
    layout: Layout,
}

impl Rows {
    /// The number of rows.
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The bytes held.
    pub fn bytes(&self) -> usize {
        self.records.len
    }

    fn column(&self, column: usize) -> Result<Array> {
        let (dtype, shape) = &self.layout.columns[column];
        let shape = [&[self.count as i32][..], shape].concat();
        if self.count == 0 {
            return Array::zeros(&shape, *dtype);
        }
        if self.layout.columns.len() == 1 {
            return Array::from_bytes(self.records.as_slice(), &shape, *dtype);
        }
        // the piece of every row, together
        let (at, size) = (self.layout.column_at(column), self.layout.column_bytes(column));
        let mut pieces = Bytes::new(self.count * size);
        let records = self.records.as_slice().chunks(self.layout.row_bytes());
        for (piece, record) in pieces.as_mut_slice().chunks_mut(size).zip(records) {
            piece.copy_from_slice(&record[at..at + size]);
        }
        Array::from_bytes(pieces.as_slice(), &shape, *dtype)
    }

    /// The rows as they are stored, `[rows, ...]`: one array of plain rows; of quantized rows the
    /// packed elements, the scales and the biases if the scheme has them, a small quantized
    /// matrix or stack to compute with as it is (see [`Linear::quantized`](crate::Linear::quantized)
    /// and [`SwitchLinear::quantized`](crate::moe::SwitchLinear::quantized)).
    pub fn arrays(&self) -> Result<(Array, Option<Array>, Option<Array>)> {
        let other = |column: usize| match column < self.layout.columns.len() {
            true => self.column(column).map(Some),
            false => Ok(None),
        };
        Ok((self.column(0)?, other(1)?, other(2)?))
    }

    /// The rows' values, `[rows, ...]` with the shape of a row after it: plain rows as stored,
    /// quantized rows unpacked by MLX ([`dequantize`]), in the element type of their scales for
    /// the affine scheme.
    pub fn unpack(&self) -> Result<Array> {
        let (weight, scales, biases) = self.arrays()?;
        match (self.layout.scheme, scales) {
            (Some(scheme), Some(scales)) if self.count > 0 => dequantize(&weight, &scales, biases.as_ref(), scheme),
            (Some(scheme), Some(scales)) => {
                // MLX has nothing to unpack; the shape and element type are what it would give
                let mut shape = weight.shape();
                if let Some(last) = shape.last_mut() {
                    *last = *last * 32 / scheme.bits();
                }
                let affine = matches!(scheme, Quantization::Affine { .. });
                Array::zeros(&shape, if affine { scales.dtype().unwrap_or(Dtype::Float32) } else { Dtype::Bfloat16 })
            }
            _ => Ok(weight),
        }
    }

    /// The same array as [`Rows::unpack`], to the bit, with the values of quantized rows computed
    /// on this thread and handed to MLX as one array: no operation is left for MLX to run, which
    /// for the few rows of a token costs more than the arithmetic. The host unpacks the affine
    /// scheme with scales in bfloat16, where an element times its scale is exact in single
    /// precision, so that the result does not depend on how the product and the sum are put
    /// together; every other table is unpacked by MLX as before.
    pub fn unpack_on_host(&self) -> Result<Array> {
        let (Some(Quantization::Affine { group_size, bits }), 3) = (self.layout.scheme, self.layout.columns.len())
        else {
            return self.unpack();
        };
        if self.layout.columns[1].0 != Dtype::Bfloat16 || self.count == 0 || !(1..=8).contains(&bits) {
            return self.unpack();
        }
        let (bits, group) = (bits as usize, group_size as usize);
        let (row, packed) = (self.layout.row_bytes(), self.layout.column_bytes(0));
        let (scales_at, biases_at) = (self.layout.column_at(1), self.layout.column_at(2));
        let elements = packed * 8 / bits;
        // whole bytes for every group, so that a group's elements start at a byte
        let bytes = if group * bits % 8 == 0 { bits } else { 0 };
        let mut values = vec![Bf16::default(); self.count * elements];
        let half = |bytes: &[u8], at: usize| Bf16::from_bits(u16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]]));
        for (record, values) in self.records.as_slice().chunks(row).zip(values.chunks_mut(elements)) {
            let (weight, scales, biases) = (&record[..packed], &record[scales_at..], &record[biases_at..]);
            for (at, values) in values.chunks_mut(group).enumerate() {
                let (scale, bias) = (half(scales, at).to_f32(), half(biases, at).to_f32());
                let value = |element: u8| Bf16::from_f32(element as f32 * scale + bias);
                let first = at * group;
                match bytes {
                    4 => {
                        for (pair, &byte) in values.chunks_mut(2).zip(&weight[first / 2..]) {
                            pair[0] = value(byte & 15);
                            pair[1] = value(byte >> 4);
                        }
                    }
                    8 => {
                        for (out, &byte) in values.iter_mut().zip(&weight[first..]) {
                            *out = value(byte);
                        }
                    }
                    _ => {
                        // element `i` is bits `i * bits` and up of the bytes, the low ones first
                        for (index, out) in values.iter_mut().enumerate() {
                            let bit = (first + index) * bits;
                            let low = weight[bit / 8] as u16;
                            let high = weight.get(bit / 8 + 1).copied().unwrap_or(0) as u16;
                            *out = value((((high << 8 | low) >> (bit % 8)) & ((1 << bits) - 1)) as u8);
                        }
                    }
                }
            }
        }
        let shape = [&[self.count as i32][..], &self.layout.row_shape()].concat();
        Array::from_slice(&values, &shape)
    }

    /// The rows as a table of their own, row `i` of it the `i`-th row read: plain, or quantized as
    /// the table they come from, for [`Embedding::rows`] to unpack what is asked of it.
    pub fn embedding(&self) -> Result<Embedding> {
        let (weight, scales, biases) = self.arrays()?;
        match (self.layout.scheme, scales) {
            (Some(scheme), Some(scales)) => Embedding::quantized(weight, scales, biases, scheme),
            _ => Ok(Embedding::new(weight)),
        }
    }
}

impl std::fmt::Debug for Rows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Rows({} rows, {} bytes)", self.count, self.bytes())
    }
}
