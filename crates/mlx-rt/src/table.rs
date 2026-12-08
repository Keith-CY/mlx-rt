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
//! time costs a read of its pages from the disk. Memory beyond the rows returned is one buffer of
//! the bytes read. Nothing is kept between calls, no thread is started unless
//! [`RowTable::with_readers`] asked for more than one, and nothing is read ahead. Ask for all the
//! rows of a step in one call: the reads are then in the order of the file and, with several
//! readers, at the same time.
//!
//! # Threads
//!
//! [`StoredArrays`], [`RowTable`] and [`Rows`] hold no MLX array and can be sent to and shared
//! between threads; reading keeps no position in a file, so calls on several threads do not wait
//! for each other. The rows of a prompt can therefore be read on another thread while the worker
//! computes. Making arrays of them ([`Rows::unpack`], [`Rows::arrays`], [`Rows::embedding`],
//! [`RowTable::take`]) belongs to the thread that computes with MLX, like every array.
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::io::{read_header, safetensors_files};
use crate::layers::Embedding;
use crate::quant::{dequantize, Quantization};

/// Rows closer than this in one array are read with one call.
const TOGETHER: u64 = 4096;

/// Fewer reads than this per reader are not worth a thread.
const READS_PER_READER: usize = 8;

/// An open safetensors file.
struct Source {
    file: File,
    path: PathBuf,
}

/// Where one array lies.
#[derive(Clone)]
struct Stored {
    source: Arc<Source>,
    dtype: Dtype,
    shape: Vec<u64>,
    /// Its first byte, from the start of the file
    start: u64,
}

impl Stored {
    /// The bytes of one row: an index along the first axis.
    fn row_bytes(&self) -> u64 {
        self.shape[1..].iter().product::<u64>() * self.dtype.size() as u64
    }
}

/// The arrays of one or more safetensors files as their headers describe them: names, element
/// types, shapes and places. Opening reads the headers only.
pub struct StoredArrays {
    arrays: HashMap<String, Stored>,
}

/// The element type a safetensors header names.
fn dtype_of(name: &str) -> Option<Dtype> {
    Some(match name {
        "BOOL" => Dtype::Bool,
        "U8" => Dtype::Uint8,
        "U16" => Dtype::Uint16,
        "U32" => Dtype::Uint32,
        "U64" => Dtype::Uint64,
        "I8" => Dtype::Int8,
        "I16" => Dtype::Int16,
        "I32" => Dtype::Int32,
        "I64" => Dtype::Int64,
        "F16" => Dtype::Float16,
        "BF16" => Dtype::Bfloat16,
        "F32" => Dtype::Float32,
        "F64" => Dtype::Float64,
        "C64" => Dtype::Complex64,
        _ => return None,
    })
}

impl StoredArrays {
    /// The arrays of these safetensors files. A name that is in two of the files is an error, and
    /// so is an array whose bytes are not as many as its shape and element type need.
    pub fn open<P: AsRef<Path>>(files: &[P]) -> Result<StoredArrays> {
        let mut arrays = HashMap::new();
        for file in files {
            let path = file.as_ref();
            let header = read_header(path)?;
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
                let stored = Stored { source: Arc::clone(&source), dtype, shape, start };
                if arrays.insert(name.clone(), stored).is_some() {
                    return Err(bad(&name, "is in a file read before as well"));
                }
            }
        }
        Ok(StoredArrays { arrays })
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

    fn get(&self, name: &str) -> Result<&Stored> {
        self.arrays.get(name).ok_or_else(|| Error::new(format!("the files have no array named {name}")))
    }

    /// A table of plain rows: the arrays of these names one after the other along their first
    /// axis, which counts the rows. One name is one array; several are a table stored in parts,
    /// which must agree in element type and in the shape of a row.
    pub fn table(&self, names: &[&str]) -> Result<RowTable> {
        let mut parts = Vec::new();
        for name in names {
            parts.push(Part { name: name.to_string(), columns: vec![self.get(name)?.clone()] });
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
            parts.push(Part { name: path.to_string(), columns });
        }
        RowTable::new(parts, Some(scheme))
    }
}

impl std::fmt::Debug for StoredArrays {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "StoredArrays({} arrays)", self.arrays.len())
    }
}

/// One part of a table: the stored arrays of which every row has a piece. One for plain rows;
/// packed elements, scales and biases for quantized ones.
struct Part {
    name: String,
    columns: Vec<Stored>,
}

/// What a table's rows are, apart from where they lie.
#[derive(Debug, Clone, PartialEq)]
struct Layout {
    /// Element type and shape of a row's piece in each stored array
    columns: Vec<(Dtype, Vec<i32>)>,
    scheme: Option<Quantization>,
}

impl Layout {
    fn column_bytes(&self, column: usize) -> usize {
        let (dtype, shape) = &self.columns[column];
        shape.iter().map(|&n| n as usize).product::<usize>() * dtype.size()
    }
}

/// A table whose rows are read from its files when asked for. See the [module](self) for what a
/// call costs and what may be shared between threads.
pub struct RowTable {
    parts: Vec<Part>,
    /// The number of rows up to and including each part
    ends: Vec<u64>,
    layout: Layout,
    readers: usize,
}

impl RowTable {
    fn new(parts: Vec<Part>, scheme: Option<Quantization>) -> Result<RowTable> {
        let first = parts.first().ok_or_else(|| Error::new("a table of no arrays"))?;
        let piece = |stored: &Stored| (stored.dtype, stored.shape[1..].iter().map(|&n| n as i32).collect::<Vec<_>>());
        for part in &parts {
            if part.columns.iter().any(|stored| stored.shape.is_empty()) {
                return Err(Error::new(format!("{} has an array without axes, so no rows", part.name)));
            }
        }
        let layout = Layout { columns: first.columns.iter().map(piece).collect(), scheme };
        let mut ends = Vec::new();
        let mut rows = 0u64;
        for part in &parts {
            let count = part.columns[0].shape[0];
            let same = part.columns.iter().map(piece).eq(layout.columns.iter().cloned());
            if !same || part.columns.iter().any(|stored| stored.shape[0] != count) {
                let shapes: Vec<_> = part.columns.iter().map(|stored| (stored.dtype, &stored.shape)).collect();
                return Err(Error::new(format!(
                    "{} has arrays of {shapes:?}, which are not rows like those of {} ({:?})",
                    part.name, first.name, layout.columns
                )));
            }
            rows += count;
            ends.push(rows);
        }
        if let Some(scheme) = scheme {
            check_packing(&first.name, &layout, scheme)?;
        }
        Ok(RowTable { parts, ends, layout, readers: 1 })
    }

    /// Reads with up to `readers` threads at once, for the calls that have enough rows to share
    /// out; 1, the default, reads on the calling thread. More readers help where the rows are not
    /// in the file cache and the disk serves several requests at a time.
    pub fn with_readers(mut self, readers: usize) -> RowTable {
        self.readers = readers.max(1);
        self
    }

    /// The number of rows.
    pub fn rows(&self) -> u64 {
        *self.ends.last().unwrap_or(&0)
    }

    /// The shape of one row as [`RowTable::take`] gives it: for a quantized table, unpacked.
    pub fn row_shape(&self) -> Vec<i32> {
        let mut shape = self.layout.columns[0].1.clone();
        if let (Some(scheme), Some(last)) = (self.layout.scheme, shape.last_mut()) {
            *last = *last * 32 / scheme.bits();
        }
        shape
    }

    /// How the rows are packed; `None` for plain ones.
    pub fn quantization(&self) -> Option<Quantization> {
        self.layout.scheme
    }

    /// The bytes one row has in the files.
    pub fn row_bytes(&self) -> usize {
        (0..self.layout.columns.len()).map(|column| self.layout.column_bytes(column)).sum()
    }

    /// Reads the rows of these numbers, in this order; a number may repeat. This is the part that
    /// touches the files and may run on any thread; an error if a number is not a row of the table
    /// or a read fails.
    pub fn read(&self, rows: &[u64]) -> Result<Rows> {
        let total = self.rows();
        if let Some(row) = rows.iter().find(|&&row| row >= total) {
            return Err(Error::new(format!("row {row} of a table of {total} rows")));
        }
        // the rows in the order of the files: part by part, and within a part by number
        let mut order: Vec<u32> = (0..rows.len() as u32).collect();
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
            for column in 0..self.layout.columns.len() {
                self.plan(part, column, below, rows, &order[begin..end], begin, &mut reads);
            }
            begin = end;
        }
        let buffers = self.run(&reads)?;
        // every row's pieces to its place in the answer
        let mut columns: Vec<Bytes> =
            (0..self.layout.columns.len()).map(|c| Bytes::new(rows.len() * self.layout.column_bytes(c))).collect();
        let mut pieces: Vec<&[u8]> = Vec::with_capacity(reads.len());
        for (done, buffer) in &buffers {
            let mut at = 0;
            for read in done.iter() {
                pieces.push(&buffer[at..at + read.bytes()]);
                at += read.bytes();
            }
        }
        for (read, bytes) in reads.iter().zip(pieces) {
            let size = self.layout.column_bytes(read.column);
            let out = columns[read.column].as_mut_slice();
            for &at in &order[read.first..read.first + read.count] {
                let from = (rows[at as usize] - read.row) as usize * size;
                out[at as usize * size..][..size].copy_from_slice(&bytes[from..from + size]);
            }
        }
        Ok(Rows { count: rows.len(), columns, layout: self.layout.clone() })
    }

    /// The reads of one stored array for the rows `order` (positions in `rows`, ascending by row,
    /// all in `part`): rows near each other together.
    #[allow(clippy::too_many_arguments)]
    fn plan<'a>(
        &'a self,
        part: usize,
        column: usize,
        below: u64,
        rows: &[u64],
        order: &[u32],
        first: usize,
        reads: &mut Vec<Read<'a>>,
    ) {
        let stored = &self.parts[part].columns[column];
        let size = stored.row_bytes();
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
            current = Some(Read { source, column, offset, size, row, last: row, first: first + index, count: 1 });
        }
        reads.extend(current);
    }

    /// Carries the reads out, on this thread or shared among the readers: the reads each reader
    /// did, with their bytes one after the other.
    fn run<'a, 'b>(&self, reads: &'b [Read<'a>]) -> Result<Vec<(&'b [Read<'a>], Vec<u8>)>> {
        let readers = self.readers.min(reads.len() / READS_PER_READER).max(1);
        let one = |reads: &'b [Read<'a>]| -> Result<(&'b [Read<'a>], Vec<u8>)> {
            let mut buffer = vec![0u8; reads.iter().map(Read::bytes).sum()];
            let mut at = 0;
            for read in reads {
                let into = &mut buffer[at..at + read.bytes()];
                read.source
                    .file
                    .read_exact_at(into, read.offset)
                    .map_err(|e| Error::new(format!("{}: {e}", read.source.path.display())))?;
                at += read.bytes();
            }
            Ok((reads, buffer))
        };
        if readers == 1 {
            return Ok(vec![one(reads)?]);
        }
        let share = reads.len().div_ceil(readers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = reads.chunks(share).map(|chunk| scope.spawn(move || one(chunk))).collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap_or_else(|_| Err(Error::new("a reader of table rows panicked"))))
                .collect()
        })
    }

    /// [`RowTable::read`] and [`Rows::unpack`]: the rows of these numbers as one array,
    /// `[rows.len(), ...]` with the shape of a row after it, a quantized table's unpacked by MLX.
    pub fn take(&self, rows: &[u64]) -> Result<Array> {
        self.read(rows)?.unpack()
    }
}

impl std::fmt::Debug for RowTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RowTable")
            .field("rows", &self.rows())
            .field("row_shape", &self.row_shape())
            .field("quantization", &self.layout.scheme)
            .field("parts", &self.parts.len())
            .finish()
    }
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
    column: usize,
    offset: u64,
    /// The bytes of a row in this array
    size: u64,
    row: u64,
    last: u64,
    /// The rows it serves: `count` positions of the sorted order from `first`
    first: usize,
    count: usize,
}

impl Read<'_> {
    fn bytes(&self) -> usize {
        ((self.last - self.row + 1) * self.size) as usize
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
    columns: Vec<Bytes>,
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
        self.columns.iter().map(|column| column.len).sum()
    }

    fn column(&self, column: usize) -> Result<Array> {
        let (dtype, shape) = &self.layout.columns[column];
        let shape = [&[self.count as i32][..], shape].concat();
        match self.count {
            0 => Array::zeros(&shape, *dtype),
            _ => Array::from_bytes(self.columns[column].as_slice(), &shape, *dtype),
        }
    }

    /// The rows as they are stored, `[rows, ...]`: one array of plain rows; of quantized rows the
    /// packed elements, the scales and the biases if the scheme has them, a small quantized
    /// matrix or stack to compute with as it is (see [`Linear::quantized`](crate::Linear::quantized)
    /// and [`SwitchLinear::quantized`](crate::moe::SwitchLinear::quantized)).
    pub fn arrays(&self) -> Result<(Array, Option<Array>, Option<Array>)> {
        let other = |column: usize| match column < self.columns.len() {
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
