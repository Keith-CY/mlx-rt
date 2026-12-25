//! The disk tier: named blocks kept in files once they leave memory, found again by name.
//!
//! Two safetensors files per block at most: `<name>.block.safetensors` with its keys and values,
//! and, when a snapshot of the recurrent layers' state was kept at its end,
//! `<name>.snapshot.safetensors` with that state alone, so that a prefix is read back with the one
//! snapshot it resumes from and not with every snapshot on the way. Each has the model's
//! fingerprint, the version of the format and a checksum of the data in its metadata. A thread of
//! the tier writes and reads the files: the worker evaluates what is to be written and lends the
//! tier's thread the bytes where they are, and wraps the bytes read back as an array without
//! copying them ([`Array::from_external`]). A file that fails its checksum or fingerprint, that
//! the codec cannot open, or that another version of the format wrote, is a miss, and is removed.
//!
//! The checksum is CRC-32C over four lanes ([`super::crc`]), computed with the processor's
//! instructions as the file is read, a part at a time. The files of the version before, whose
//! checksum was SipHash-2-4, are misses like those of any other version.
//! The directory has a size limit, the least recently used files going first, and its index is
//! rebuilt from the file names when the tier is opened; the files of the first version of the
//! format (`<name>.safetensors`, `<name>.state.safetensors`) are removed then.
//!
//! The tier counts the bytes it writes ([`DiskTier::bytes_written`]), and may be given the most
//! to write in a period ([`WriteBudget`]): a file that would go over it is not written, and its
//! block is recomputed when asked for again.
use std::alloc::{alloc, dealloc, Layout};
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::external::page_size;
use crate::wait::{Wait, Waker};

use super::crc::{self, Lanes};
use super::name::BlockName;

/// Transforms a block file's bytes on their way to the disk and back, for a caller who needs the
/// files sealed (encrypted, signed, compressed). The library chooses no key: the codec holds it.
pub trait BlockCodec: Send + Sync {
    /// The bytes to write, from the safetensors bytes of a block.
    fn seal(&self, bytes: Vec<u8>) -> Result<Vec<u8>>;
    /// The safetensors bytes of a block, from the bytes read. An error is a miss.
    fn open(&self, bytes: Vec<u8>) -> Result<Vec<u8>>;
}

/// The most bytes a disk tier writes in a period, for a caller who bounds the wear of the disk
/// or what a background cache may write ([`DiskTier::set_write_budget`]). A period starts with
/// the first file written after the one before it ended; a file that would take the bytes
/// written in the period over `bytes` is not written, and is counted
/// ([`DiskTier::over_budget`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteBudget {
    pub bytes: u64,
    pub period: Duration,
}

/// A tier's write budget and what is spent of it in the period that runs.
#[derive(Default)]
struct Spending {
    budget: Option<WriteBudget>,
    /// When the period started, and the bytes written in it
    since: Option<Instant>,
    spent: u64,
    /// The bytes of the writes sent to the tier's thread and not over yet, counted by their
    /// arrays: what [`DiskTier::write_room`] has not left for further writes
    sent: u64,
}

impl Spending {
    /// The bytes that may still be written at `now`: `None` without a budget.
    fn room(&mut self, now: Instant) -> Option<u64> {
        let budget = self.budget?;
        if self.since.is_some_and(|since| now.duration_since(since) >= budget.period) {
            (self.since, self.spent) = (None, 0);
        }
        Some(budget.bytes.saturating_sub(self.spent))
    }

    /// Counts `bytes` as written at `now`, in the period that runs or in one that starts with
    /// them.
    fn spend(&mut self, bytes: u64, now: Instant) {
        if self.room(now).is_some() {
            self.since.get_or_insert(now);
            self.spent += bytes;
        }
    }
}

/// The version of the files' format, in their metadata: a file of another version is a miss.
/// Version 3 has the checksum CRC-32C over four lanes ([`super::crc`]); version 2 had SipHash-2-4.
const FORMAT: &str = "3";

/// The bytes read and checked at a time: what stays in the processor's cache between the two.
const READ_PART: usize = 1 << 20;

/// Which of a block's two files.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Part {
    /// The keys and values of the block
    Block,
    /// The state of the recurrent layers at the end of the block
    State,
}

impl Part {
    fn suffix(self) -> &'static str {
        match self {
            Part::Block => ".block.safetensors",
            Part::State => ".snapshot.safetensors",
        }
    }

    fn partial(self) -> &'static str {
        match self {
            Part::Block => ".block.partial",
            Part::State => ".snapshot.partial",
        }
    }
}

/// The bytes of an evaluated array where MLX keeps them, read on the tier's thread while the
/// worker keeps the array: see [`Lease`].
pub(crate) struct Lent {
    ptr: *const u8,
    len: usize,
}

// SAFETY: the bytes are only read, and whoever made the `Lent` keeps them valid and unchanged
// until the `Lease` sent with it is gone (`Lent::new`)
unsafe impl Send for Lent {}

impl Lent {
    /// # Safety
    ///
    /// `ptr` must point to `len` bytes that stay valid and unchanged until every clone of the
    /// [`Lease`] that travels with this value has been dropped.
    pub unsafe fn new(ptr: *const u8, len: usize) -> Lent {
        Lent { ptr, len }
    }
}

/// The bytes of one array on their way to the disk.
pub(crate) enum Bytes {
    Owned(Vec<u8>),
    Lent(Lent),
}

impl Bytes {
    fn len(&self) -> usize {
        match self {
            Bytes::Owned(bytes) => bytes.len(),
            Bytes::Lent(lent) => lent.len,
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Bytes::Owned(bytes) => bytes,
            Bytes::Lent(lent) if lent.len == 0 => &[],
            // SAFETY: valid and unchanged while the job that holds this holds its lease
            Bytes::Lent(lent) => unsafe { std::slice::from_raw_parts(lent.ptr, lent.len) },
        }
    }
}

/// Held by every write of a batch whose bytes are lent; when the last is dropped, written or not,
/// the lender is told and may let go of the arrays.
pub(crate) struct Lease {
    done: Box<dyn Fn() + Send + Sync>,
}

impl Lease {
    /// A lease that calls `done` when its last clone is dropped, and what tells the lender, without
    /// keeping the lease alive, whether that has happened.
    pub fn new(done: impl Fn() + Send + Sync + 'static) -> (Arc<Lease>, LentWatch) {
        let lease = Arc::new(Lease { done: Box::new(done) });
        let watch = LentWatch(Arc::downgrade(&lease));
        (lease, watch)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        (self.done)();
    }
}

/// Whether the writes of a batch are over: see [`Lease::new`].
pub(crate) struct LentWatch(Weak<Lease>);

impl LentWatch {
    /// True once no write holds the lease any more: nothing reads the lent bytes from then on.
    pub fn over(&self) -> bool {
        self.0.strong_count() == 0
    }
}

/// One array of a block on its way to the disk.
pub(crate) struct Tensor {
    pub key: String,
    pub dtype: Dtype,
    pub shape: Vec<i32>,
    pub bytes: Bytes,
}

impl Tensor {
    /// The bytes of `array`, evaluated, in row-major order.
    pub fn of(key: String, array: &Array) -> Result<Tensor> {
        let dtype = array.dtype().ok_or_else(|| Error::new("an array of no element type"))?;
        let bytes = array.view(Dtype::Uint8)?.to_vec::<u8>()?;
        Ok(Tensor { key, dtype, shape: array.shape().to_vec(), bytes: Bytes::Owned(bytes) })
    }
}

/// Memory aligned to a page, as [`Array::from_external`] takes without a copy.
struct Aligned {
    ptr: *mut u8,
    layout: Layout,
}

// the memory is owned, and only moved between threads whole
unsafe impl Send for Aligned {}

impl Aligned {
    fn new(len: usize) -> Result<Aligned> {
        let page = page_size().max(4096);
        let size = len.max(1).div_ceil(page) * page;
        let layout = Layout::from_size_align(size, page).map_err(|e| Error::new(e.to_string()))?;
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            return Err(Error::new(format!("could not allocate {size} bytes")));
        }
        Ok(Aligned { ptr, layout })
    }

    fn slice_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }
}

struct Placed {
    key: String,
    dtype: Dtype,
    shape: Vec<i32>,
    start: usize,
    end: usize,
}

/// A block read back: its data in one page-aligned buffer, and where each array lies in it.
pub(crate) struct Loaded {
    data: Aligned,
    len: usize,
    tensors: Vec<Placed>,
}

impl Loaded {
    /// The arrays, by key, over the buffer read (no copy when Metal takes it as it is).
    pub fn arrays(mut self) -> Result<Vec<(String, Array)>> {
        if self.tensors.is_empty() {
            return Ok(Vec::new());
        }
        let ptr = std::mem::replace(&mut self.data.ptr, std::ptr::null_mut());
        let layout = self.data.layout;
        let address = ptr as usize;
        let (flat, _) = unsafe {
            Array::from_external(ptr, layout.size(), &[self.len as i32], Dtype::Uint8, move || {
                dealloc(address as *mut u8, layout)
            })?
        };
        self.tensors
            .iter()
            .map(|t| {
                let array = flat.range(0, t.start as i32..t.end as i32)?.view(t.dtype)?.reshape(&t.shape)?;
                Ok((t.key.clone(), array))
            })
            .collect()
    }
}

fn dtype_name(dtype: Dtype) -> Result<&'static str> {
    Ok(match dtype {
        Dtype::Bool => "BOOL",
        Dtype::Uint8 => "U8",
        Dtype::Uint16 => "U16",
        Dtype::Uint32 => "U32",
        Dtype::Uint64 => "U64",
        Dtype::Int8 => "I8",
        Dtype::Int16 => "I16",
        Dtype::Int32 => "I32",
        Dtype::Int64 => "I64",
        Dtype::Float16 => "F16",
        Dtype::Bfloat16 => "BF16",
        Dtype::Float32 => "F32",
        Dtype::Float64 => "F64",
        other => return Err(Error::new(format!("no safetensors name for {other:?}"))),
    })
}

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
        _ => return None,
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The bytes of the arrays of a file to write.
pub(crate) fn tensor_bytes(tensors: &[Tensor]) -> u64 {
    tensors.iter().map(|tensor| tensor.bytes.len() as u64).sum()
}

/// The safetensors bytes of a block.
fn encode(name: &BlockName, fingerprint: [u8; 16], tensors: &[Tensor]) -> Result<Vec<u8>> {
    let mut data = Vec::with_capacity(tensors.iter().map(|t| t.bytes.as_slice().len()).sum());
    let mut header = serde_json::Map::new();
    for tensor in tensors {
        let start = data.len();
        data.extend_from_slice(tensor.bytes.as_slice());
        header.insert(
            tensor.key.clone(),
            serde_json::json!({
                "dtype": dtype_name(tensor.dtype)?,
                "shape": tensor.shape,
                "data_offsets": [start, data.len()],
            }),
        );
    }
    header.insert(
        "__metadata__".into(),
        serde_json::json!({
            "name": name.hex(),
            "format": FORMAT,
            "fingerprint": hex(&fingerprint),
            "checksum": hex(&crc::checksum(&data)),
        }),
    );
    let mut text = serde_json::to_vec(&header).map_err(|e| Error::new(e.to_string()))?;
    while text.len() % 8 != 0 {
        text.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + text.len() + data.len());
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(&text);
    out.extend_from_slice(&data);
    Ok(out)
}

/// The arrays a header describes, checked against the name and fingerprint expected; the checksum
/// is checked by the caller as it reads the data.
fn parse_header(
    text: &[u8],
    name: &BlockName,
    fingerprint: [u8; 16],
    data_len: usize,
) -> Result<(Vec<Placed>, String)> {
    let bad = |what: &str| Error::new(format!("block file {}: {what}", name.hex()));
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(text).map_err(|e| bad(&e.to_string()))?;
    let metadata = header.get("__metadata__").ok_or_else(|| bad("no metadata"))?;
    let field = |key: &str| metadata.get(key).and_then(|v| v.as_str()).map(str::to_string);
    if field("format").as_deref() != Some(FORMAT) {
        return Err(bad("another version of the format"));
    }
    if field("name").as_deref() != Some(name.hex().as_str()) {
        return Err(bad("another block's name"));
    }
    if field("fingerprint").as_deref() != Some(hex(&fingerprint).as_str()) {
        return Err(bad("another model's fingerprint"));
    }
    let checksum = field("checksum").ok_or_else(|| bad("no checksum"))?;
    let mut tensors = Vec::new();
    for (key, value) in &header {
        if key == "__metadata__" {
            continue;
        }
        let dtype = value.get("dtype").and_then(|d| d.as_str()).and_then(dtype_of).ok_or_else(|| bad("a dtype"))?;
        let shape: Vec<i32> = value
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| bad("a shape"))?
            .iter()
            .map(|d| d.as_i64().map(|d| d as i32))
            .collect::<Option<_>>()
            .ok_or_else(|| bad("a shape"))?;
        let offsets = value.get("data_offsets").and_then(|o| o.as_array()).ok_or_else(|| bad("offsets"))?;
        let (Some(start), Some(end)) =
            (offsets.first().and_then(|o| o.as_u64()), offsets.get(1).and_then(|o| o.as_u64()))
        else {
            return Err(bad("offsets"));
        };
        let (start, end) = (start as usize, end as usize);
        let elements: usize = shape.iter().map(|&d| d.max(0) as usize).product();
        if start > end || end > data_len || end - start != elements * dtype.size() {
            return Err(bad("offsets out of the data"));
        }
        tensors.push(Placed { key: key.clone(), dtype, shape, start, end });
    }
    // in the order they were written
    tensors.sort_by_key(|t| t.start);
    Ok((tensors, checksum))
}

/// Reads a block file: the header and then the data straight into page-aligned memory, checked
/// a part at a time as it comes; or, with a codec, the whole file opened by the codec and then
/// copied there.
fn read_file(path: &Path, name: &BlockName, fingerprint: [u8; 16], codec: Option<&dyn BlockCodec>) -> Result<Loaded> {
    let failed = |e: std::io::Error| Error::new(e.to_string());
    let mismatch = || Error::new(format!("block file {}: the checksum does not match", name.hex()));
    match codec {
        Some(codec) => {
            let bytes = codec.open(fs::read(path).map_err(failed)?)?;
            let size = header_size(&bytes)?;
            let body = bytes.get(8 + size..).ok_or_else(|| Error::new("a short block file"))?;
            let (tensors, checksum) = parse_header(&bytes[8..8 + size], name, fingerprint, body.len())?;
            if hex(&crc::checksum(body)) != checksum {
                return Err(mismatch());
            }
            let mut data = Aligned::new(body.len())?;
            data.slice_mut()[..body.len()].copy_from_slice(body);
            Ok(Loaded { data, len: body.len(), tensors })
        }
        None => {
            let mut file = fs::File::open(path).map_err(failed)?;
            let total = file.metadata().map_err(failed)?.len() as usize;
            let mut first = [0u8; 8];
            file.read_exact(&mut first).map_err(failed)?;
            let size = header_size(&first)?;
            let len = total.checked_sub(8 + size).ok_or_else(|| Error::new("a short block file"))?;
            let mut text = vec![0u8; size];
            file.read_exact(&mut text).map_err(failed)?;
            let (tensors, checksum) = parse_header(&text, name, fingerprint, len)?;
            let mut data = Aligned::new(len)?;
            let mut lanes = Lanes::new();
            for part in data.slice_mut()[..len].chunks_mut(READ_PART) {
                file.read_exact(part).map_err(failed)?;
                lanes.update(part);
            }
            if hex(&lanes.finish()) != checksum {
                return Err(mismatch());
            }
            Ok(Loaded { data, len, tensors })
        }
    }
}

fn header_size(bytes: &[u8]) -> Result<usize> {
    let first: [u8; 8] =
        bytes.get(..8).and_then(|b| b.try_into().ok()).ok_or_else(|| Error::new("a short block file"))?;
    let size = u64::from_le_bytes(first) as usize;
    if size > 100 << 20 {
        return Err(Error::new("a block file header of more than 100 MB"));
    }
    if bytes.len() > 8 && bytes.len() < 8 + size {
        return Err(Error::new("a short block file"));
    }
    Ok(size)
}

struct Entry {
    bytes: u64,
    tick: u64,
}

struct Index {
    entries: HashMap<(BlockName, Part), Entry>,
    total: u64,
    tick: u64,
}

impl Index {
    fn forget(&mut self, dir: &Path, name: &BlockName, part: Part) {
        if let Some(entry) = self.entries.remove(&(*name, part)) {
            self.total -= entry.bytes;
            let _ = fs::remove_file(path_of(dir, name, part));
        }
    }
}

fn path_of(dir: &Path, name: &BlockName, part: Part) -> PathBuf {
    dir.join(format!("{}{}", name.hex(), part.suffix()))
}

struct Shared {
    dir: PathBuf,
    limit: u64,
    codec: Option<Arc<dyn BlockCodec>>,
    index: Mutex<Index>,
    /// Bytes of the files read so far
    read: AtomicU64,
    /// Bytes of the files written so far
    written: AtomicU64,
    spending: Mutex<Spending>,
    /// Files not written for the write budget, and their bytes
    over_budget: AtomicU64,
    over_budget_bytes: AtomicU64,
    /// Files that could not be written
    failed: AtomicU64,
    /// Files not written for being larger than the limit, and the bytes of the largest
    too_large: AtomicU64,
    largest: AtomicU64,
}

/// A write on the tier's thread, over when dropped, however it ended: the bytes it was counted as
/// on its way are given back and those of its file, if written, spent, in the same instant, so
/// that it is always counted as one or the other by [`DiskTier::write_room`].
struct Writing<'a> {
    shared: &'a Shared,
    sent: u64,
    written: u64,
}

impl Drop for Writing<'_> {
    fn drop(&mut self) {
        let mut spending = self.shared.spending();
        spending.sent = spending.sent.saturating_sub(self.sent);
        if self.written > 0 {
            spending.spend(self.written, Instant::now());
        }
    }
}

impl Shared {
    fn index(&self) -> MutexGuard<'_, Index> {
        self.index.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn spending(&self) -> MutexGuard<'_, Spending> {
        self.spending.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn path(&self, name: &BlockName, part: Part) -> PathBuf {
        path_of(&self.dir, name, part)
    }

    fn has(&self, name: &BlockName, part: Part) -> bool {
        self.index().entries.contains_key(&(*name, part))
    }

    /// Writes one of a block's files; `sent` is what it was counted as on its way to the tier's
    /// thread ([`DiskTier::write_later`]), given back once the write is over.
    fn write(&self, name: &BlockName, part: Part, fingerprint: [u8; 16], tensors: &[Tensor], sent: u64) -> Result<()> {
        let mut writing = Writing { shared: self, sent, written: 0 };
        let mut bytes = encode(name, fingerprint, tensors)?;
        if let Some(codec) = &self.codec {
            bytes = codec.seal(bytes)?;
        }
        let size = bytes.len() as u64;
        if size > self.limit {
            self.too_large.fetch_add(1, Ordering::Relaxed);
            self.largest.fetch_max(size, Ordering::Relaxed);
            return Ok(());
        }
        if self.spending().room(Instant::now()).is_some_and(|room| size > room) {
            self.over_budget.fetch_add(1, Ordering::Relaxed);
            self.over_budget_bytes.fetch_add(size, Ordering::Relaxed);
            return Ok(());
        }
        self.remove(name, part);
        let path = self.path(name, part);
        let partial = self.dir.join(format!("{}{}", name.hex(), part.partial()));
        let written = (|| -> std::io::Result<()> {
            let mut file = fs::File::create(&partial)?;
            file.write_all(&bytes)?;
            fs::rename(&partial, &path)
        })();
        if let Err(error) = written {
            let _ = fs::remove_file(&partial);
            self.failed.fetch_add(1, Ordering::Relaxed);
            return Err(Error::new(format!("writing block file {}: {error}", name.hex())));
        }
        self.written.fetch_add(size, Ordering::Relaxed);
        writing.written = size;
        let mut index = self.index();
        index.tick += 1;
        let tick = index.tick;
        index.entries.insert((*name, part), Entry { bytes: size, tick });
        index.total += size;
        // the least recently used first, until under the limit; a snapshot goes with its block
        while index.total > self.limit {
            let Some((&(oldest, part), _)) = index.entries.iter().min_by_key(|(_, e)| e.tick) else { break };
            index.forget(&self.dir, &oldest, part);
            if part == Part::Block {
                index.forget(&self.dir, &oldest, Part::State);
            }
        }
        Ok(())
    }

    fn remove(&self, name: &BlockName, part: Part) {
        self.index().forget(&self.dir, name, part);
    }

    /// The file's arrays, or `None` (and the file removed when it was bad).
    fn read(&self, name: &BlockName, part: Part, fingerprint: [u8; 16]) -> Option<Loaded> {
        self.read_or_bad(name, part, fingerprint).ok().flatten()
    }

    /// [`Shared::read`], telling a file that was bad (`Err`, the file removed) from none (`Ok(None)`).
    fn read_or_bad(
        &self,
        name: &BlockName,
        part: Part,
        fingerprint: [u8; 16],
    ) -> std::result::Result<Option<Loaded>, ()> {
        let bytes = {
            let mut index = self.index();
            index.tick += 1;
            let tick = index.tick;
            let Some(entry) = index.entries.get_mut(&(*name, part)) else { return Ok(None) };
            entry.tick = tick;
            entry.bytes
        };
        match read_file(&self.path(name, part), name, fingerprint, self.codec.as_deref()) {
            Ok(loaded) => {
                self.read.fetch_add(bytes, Ordering::Relaxed);
                Ok(Some(loaded))
            }
            Err(_) => {
                self.remove(name, part);
                Err(())
            }
        }
    }
}

/// What a read for a prefix gives: an entry per block asked for, `None` for a miss and for every
/// block after one (a prefix ends at its first missing block); and the snapshot asked for, `None`
/// for a miss, when none was asked for, and when a block was missed.
pub(crate) struct Restored {
    pub blocks: Vec<Option<Loaded>>,
    pub state: Option<Loaded>,
}

pub(crate) type Reply = Arc<Mutex<Option<Restored>>>;

enum Job {
    Write {
        name: BlockName,
        part: Part,
        fingerprint: [u8; 16],
        tensors: Vec<Tensor>,
        /// Dropped once the write is over, whether the file was written or not
        _lease: Option<Arc<Lease>>,
        /// What the write is counted as until it is over (`Spending::sent`)
        sent: u64,
    },
    Read {
        blocks: Vec<BlockName>,
        state: Option<BlockName>,
        fingerprint: [u8; 16],
        reply: Reply,
        waker: Waker,
    },
    Flush(Sender<()>),
}

struct Thread {
    jobs: Mutex<Option<Sender<Job>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for Thread {
    fn drop(&mut self) {
        // the writes sent are finished first
        self.jobs.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(handle) = self.handle.lock().unwrap_or_else(PoisonError::into_inner).take() {
            let _ = handle.join();
        }
    }
}

/// Named blocks kept in a directory once they leave memory (see [`BatcherOptions::disk`]).
/// `Clone`, `Send` and `Sync`; the clones share the directory, its index and its thread, which ends
/// once the last clone is dropped, after the writes sent to it.
///
/// [`BatcherOptions::disk`]: super::BatcherOptions::disk
#[derive(Clone)]
pub struct DiskTier {
    shared: Arc<Shared>,
    thread: Arc<Thread>,
}

impl std::fmt::Debug for DiskTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DiskTier({}, {} files, {} bytes)", self.shared.dir.display(), self.len(), self.bytes())
    }
}

/// The name in a file name of the first version of the format, which had one file per block.
fn first_version(file: &str) -> bool {
    let stem = file.strip_suffix(".state.safetensors").or_else(|| file.strip_suffix(".safetensors"));
    stem.is_some_and(|stem| BlockName::from_hex(stem).is_some())
}

impl DiskTier {
    /// The tier in `dir`, made if it does not exist, holding at most `limit` bytes of files. The
    /// files already there are indexed, the most recently changed as the most recently used; files
    /// left half written, and the files of an earlier version of the format, are removed.
    pub fn open(dir: impl AsRef<Path>, limit: u64) -> Result<DiskTier> {
        DiskTier::open_with(dir, limit, None)
    }

    /// [`DiskTier::open`], with the files sealed by `codec`.
    pub fn with_codec(dir: impl AsRef<Path>, limit: u64, codec: Arc<dyn BlockCodec>) -> Result<DiskTier> {
        DiskTier::open_with(dir, limit, Some(codec))
    }

    fn open_with(dir: impl AsRef<Path>, limit: u64, codec: Option<Arc<dyn BlockCodec>>) -> Result<DiskTier> {
        let dir = dir.as_ref().to_path_buf();
        let shown = dir.display().to_string();
        let error = |e: std::io::Error| Error::new(format!("disk tier {shown}: {e}"));
        fs::create_dir_all(&dir).map_err(error)?;
        let mut found = Vec::new();
        for entry in fs::read_dir(&dir).map_err(error)? {
            let entry = entry.map_err(error)?;
            let file = entry.file_name().to_string_lossy().into_owned();
            let part = [Part::Block, Part::State].into_iter().find_map(|part| {
                let name = BlockName::from_hex(file.strip_suffix(part.suffix())?)?;
                Some((name, part))
            });
            let Some((name, part)) = part else {
                if file.ends_with(".partial") || first_version(&file) {
                    let _ = fs::remove_file(entry.path());
                }
                continue;
            };
            let Ok(metadata) = entry.metadata() else { continue };
            let changed = metadata.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
            found.push((changed.unwrap_or_default(), name, part == Part::State, metadata.len()));
        }
        found.sort();
        let mut index = Index { entries: HashMap::new(), total: 0, tick: 0 };
        for (_, name, state, bytes) in found {
            index.tick += 1;
            index.total += bytes;
            let part = if state { Part::State } else { Part::Block };
            index.entries.insert((name, part), Entry { bytes, tick: index.tick });
        }
        let shared = Arc::new(Shared {
            dir,
            limit,
            codec,
            index: Mutex::new(index),
            read: AtomicU64::new(0),
            written: AtomicU64::new(0),
            spending: Mutex::new(Spending::default()),
            over_budget: AtomicU64::new(0),
            over_budget_bytes: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            too_large: AtomicU64::new(0),
            largest: AtomicU64::new(0),
        });
        let (jobs, receive) = channel::<Job>();
        let worker = shared.clone();
        let handle = std::thread::Builder::new()
            .name("mlx-rt disk tier".into())
            .spawn(move || {
                for job in receive {
                    match job {
                        Job::Write { name, part, fingerprint, tensors, _lease, sent } => {
                            // a block that cannot be written is one that will be recomputed
                            let _ = worker.write(&name, part, fingerprint, &tensors, sent);
                        }
                        Job::Read { blocks, state, fingerprint, reply, waker } => {
                            // after a bad file the files that follow it in the prefix are
                            // checked: what damaged one may have damaged them, and a bad file left
                            // there would stand for its block until a request read as far, one
                            // file a request. The bad ones are removed, for the request to write
                            // them anew with the blocks it computes; the good ones stay
                            let (mut whole, mut bad) = (true, false);
                            let mut read = |name: &BlockName, part: Part| {
                                // a snapshot asked for after a bad file was checked with its block
                                if bad && part == Part::State {
                                    return None;
                                }
                                let loaded = match (whole, bad) {
                                    (true, _) => worker.read_or_bad(name, part, fingerprint).unwrap_or_else(|()| {
                                        bad = true;
                                        None
                                    }),
                                    (false, true) => {
                                        let _ = worker.read_or_bad(name, part, fingerprint);
                                        None
                                    }
                                    (false, false) => None,
                                };
                                if bad && part == Part::Block {
                                    let _ = worker.read_or_bad(name, Part::State, fingerprint);
                                }
                                whole = loaded.is_some();
                                loaded
                            };
                            let blocks: Vec<Option<Loaded>> =
                                blocks.iter().map(|name| read(name, Part::Block)).collect();
                            let state = state.and_then(|name| read(&name, Part::State));
                            *reply.lock().unwrap_or_else(PoisonError::into_inner) = Some(Restored { blocks, state });
                            waker.wake();
                        }
                        Job::Flush(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            })
            .map_err(error)?;
        let thread = Thread { jobs: Mutex::new(Some(jobs)), handle: Mutex::new(Some(handle)) };
        Ok(DiskTier { shared, thread: Arc::new(thread) })
    }

    /// The number of files: one per block, and one more for each that has a snapshot.
    pub fn len(&self) -> usize {
        self.shared.index().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bytes of the files.
    pub fn bytes(&self) -> u64 {
        self.shared.index().total
    }

    /// The bytes of the files read back so far, the misses not counted.
    pub fn bytes_read(&self) -> u64 {
        self.shared.read.load(Ordering::Relaxed)
    }

    /// The bytes of the files written since the tier was opened, as they are on the disk (sealed,
    /// with a codec), whether the files are still there or not: what the tier has cost the disk
    /// in writes. Files that could not be written whole are not counted.
    pub fn bytes_written(&self) -> u64 {
        self.shared.written.load(Ordering::Relaxed)
    }

    /// Sets the most the tier writes in a period, or `None` (the default) for no bound. A file
    /// that would go over it is not written: its block is recomputed when asked for again, as
    /// one whose write failed, and [`DiskTier::over_budget`] counts it. The period that runs
    /// goes on with what was written in it, under the new budget's bytes and length. The
    /// batcher sends the tier no more than the budget has left less what it sent that is not
    /// written yet, by the bytes of the arrays (a file is a header more), the blocks at the heads
    /// of prefixes first.
    pub fn set_write_budget(&self, budget: Option<WriteBudget>) {
        self.shared.spending().budget = budget;
    }

    /// The write budget, if one is set.
    pub fn write_budget(&self) -> Option<WriteBudget> {
        self.shared.spending().budget
    }

    /// How many files were not written because the write budget had not their bytes left in its
    /// period, and their bytes.
    pub fn over_budget(&self) -> (u64, u64) {
        (self.shared.over_budget.load(Ordering::Relaxed), self.shared.over_budget_bytes.load(Ordering::Relaxed))
    }

    /// The bytes the write budget has left in its period now for writes not sent yet, those sent
    /// and not over counted by the bytes of their arrays: `None` without a budget.
    pub(crate) fn write_room(&self) -> Option<u64> {
        let mut spending = self.shared.spending();
        let sent = spending.sent;
        spending.room(Instant::now()).map(|room| room.saturating_sub(sent))
    }

    /// The files that could not be written so far (the directory gone or read-only, the disk
    /// full): their blocks are recomputed when asked for again, and nobody else is told.
    pub fn write_failures(&self) -> u64 {
        self.shared.failed.load(Ordering::Relaxed)
    }

    /// How many files were not written for being larger than the tier's limit, and the bytes
    /// of the largest of them.
    pub fn too_large(&self) -> (u64, u64) {
        (self.shared.too_large.load(Ordering::Relaxed), self.shared.largest.load(Ordering::Relaxed))
    }

    /// Whether a file holds the block of that name: `Some(true)` if another holds a snapshot of
    /// the state at its end too.
    pub fn contains(&self, name: &BlockName) -> Option<bool> {
        let index = self.shared.index();
        index.entries.contains_key(&(*name, Part::Block)).then(|| index.entries.contains_key(&(*name, Part::State)))
    }

    pub(crate) fn has(&self, name: &BlockName, part: Part) -> bool {
        self.shared.has(name, part)
    }

    /// Writes `arrays` as the block `name`, now, on this thread (the batcher writes on the tier's
    /// thread instead). Keys are the arrays' positions, `"0"`, `"1"`, ...
    pub fn save(&self, name: &BlockName, fingerprint: [u8; 16], arrays: &[Array]) -> Result<()> {
        let tensors =
            arrays.iter().enumerate().map(|(i, a)| Tensor::of(i.to_string(), a)).collect::<Result<Vec<_>>>()?;
        self.shared.write(name, Part::Block, fingerprint, &tensors, 0)
    }

    /// The arrays [`DiskTier::save`] wrote as `name`, read now, on this thread. `None` when there is
    /// no such file, or it is not whole, or it was written for another fingerprint (it is removed
    /// then).
    pub fn load(&self, name: &BlockName, fingerprint: [u8; 16]) -> Result<Option<Vec<Array>>> {
        let Some(loaded) = self.shared.read(name, Part::Block, fingerprint) else { return Ok(None) };
        let mut arrays = loaded.arrays()?;
        arrays.sort_by_key(|(key, _)| key.parse::<usize>().unwrap_or(usize::MAX));
        Ok(Some(arrays.into_iter().map(|(_, a)| a).collect()))
    }

    /// The path of the file of the block `name`, if there is one.
    pub fn path(&self, name: &BlockName) -> Option<PathBuf> {
        self.has(name, Part::Block).then(|| self.shared.path(name, Part::Block))
    }

    /// Returns once the writes sent to the tier's thread so far are on the disk.
    pub fn flush(&self) {
        let (done, wait) = channel();
        self.send(Job::Flush(done));
        let _ = wait.recv();
    }

    /// Whether the job was sent: not once the tier's thread is gone.
    fn send(&self, job: Job) -> bool {
        match &*self.thread.jobs.lock().unwrap_or_else(PoisonError::into_inner) {
            Some(jobs) => jobs.send(job).is_ok(),
            None => false,
        }
    }

    /// Writes one of a block's files on the tier's thread. With bytes that are lent, `lease` is
    /// what tells their lender that the write is over. Until it is, the bytes of `tensors` are
    /// not left for others by [`DiskTier::write_room`].
    pub(crate) fn write_later(
        &self,
        name: BlockName,
        part: Part,
        fingerprint: [u8; 16],
        tensors: Vec<Tensor>,
        lease: Option<Arc<Lease>>,
    ) {
        // counted before it is sent, for the tier's thread may be done with it at once
        let sent = tensor_bytes(&tensors);
        self.shared.spending().sent += sent;
        if !self.send(Job::Write { name, part, fingerprint, tensors, _lease: lease, sent }) {
            let mut spending = self.shared.spending();
            spending.sent = spending.sent.saturating_sub(sent);
        }
    }

    /// Reads the blocks, in order, and then the snapshot of `state` if one is asked for, on the
    /// tier's thread; the wait is woken when the reply is in. Nothing is read after a miss.
    pub(crate) fn read_later(
        &self,
        blocks: Vec<BlockName>,
        state: Option<BlockName>,
        fingerprint: [u8; 16],
    ) -> (Reply, Wait) {
        let reply: Reply = Arc::new(Mutex::new(None));
        let (wait, waker) = Wait::new();
        self.send(Job::Read { blocks, state, fingerprint, reply: reply.clone(), waker });
        (reply, wait)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::sync::Condvar;

    use super::*;

    fn scratch(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mlx-rt-disk-unit-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn tensor(key: &str, bytes: Bytes) -> Tensor {
        let len = bytes.as_slice().len() as i32;
        Tensor { key: key.into(), dtype: Dtype::Uint8, shape: vec![len], bytes }
    }

    const PRINT: [u8; 16] = [5; 16];

    #[test]
    fn lent_bytes_are_written_before_their_lender_is_told() {
        let dir = scratch("lent");
        let disk = DiskTier::open(&dir, 1 << 20).unwrap();
        let data: Vec<u8> = (0..=255).collect();
        let told = Arc::new(AtomicBool::new(false));
        let (lease, watch) = Lease::new({
            let (told, disk) = (told.clone(), disk.clone());
            // by the time the lender is told, the file is in the index
            move || told.store(disk.has(&BlockName([1; 16]), Part::State), Ordering::SeqCst)
        });
        for (name, part) in [(BlockName([1; 16]), Part::Block), (BlockName([1; 16]), Part::State)] {
            let lent = unsafe { Lent::new(data.as_ptr(), data.len()) };
            disk.write_later(name, part, PRINT, vec![tensor("kv.0", Bytes::Lent(lent))], Some(lease.clone()));
        }
        drop(lease);
        disk.flush();
        assert!(watch.over());
        assert!(told.load(Ordering::SeqCst));
        assert_eq!(disk.contains(&BlockName([1; 16])), Some(true));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_lease_ends_when_the_tier_cannot_take_the_write() {
        let dir = scratch("gone");
        let disk = DiskTier::open(&dir, 1 << 20).unwrap();
        // the tier's thread has ended: the write is dropped where it is sent
        disk.thread.jobs.lock().unwrap().take();
        let (lease, watch) = Lease::new(|| {});
        disk.write_later(BlockName([2; 16]), Part::Block, PRINT, Vec::new(), Some(lease));
        assert!(watch.over());
        // and a flush does not wait for a thread that is gone
        disk.flush();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_read_stops_at_the_first_miss_and_reads_one_snapshot() {
        let dir = scratch("read");
        let disk = DiskTier::open(&dir, 1 << 20).unwrap();
        let names: Vec<BlockName> = (1..=4).map(|n| BlockName([n; 16])).collect();
        for (i, name) in names.iter().enumerate() {
            if i != 2 {
                disk.write_later(
                    *name,
                    Part::Block,
                    PRINT,
                    vec![tensor("kv.0", Bytes::Owned(vec![i as u8; 64]))],
                    None,
                );
            }
            disk.write_later(*name, Part::State, PRINT, vec![tensor("state.0", Bytes::Owned(vec![9; 128]))], None);
        }
        disk.flush();
        assert_eq!(disk.len(), 7);
        assert_eq!(disk.bytes_read(), 0);
        // two blocks and the snapshot of the second: the snapshot of the first is not read
        let (reply, _) = disk.read_later(names[..2].to_vec(), Some(names[1]), PRINT);
        disk.flush();
        let restored = reply.lock().unwrap().take().unwrap();
        assert!(restored.blocks.iter().all(Option::is_some) && restored.state.is_some());
        let whole = disk.bytes_read();
        let block = fs::metadata(disk.path(&names[0]).unwrap()).unwrap().len();
        let state = fs::metadata(path_of(&dir, &names[1], Part::State)).unwrap().len();
        assert_eq!(whole, 2 * block + state);
        // the third block has no file: the fourth and the snapshot are not read
        let (reply, _) = disk.read_later(names.clone(), Some(names[3]), PRINT);
        disk.flush();
        let restored = reply.lock().unwrap().take().unwrap();
        let found: Vec<bool> = restored.blocks.iter().map(Option::is_some).collect();
        assert_eq!(found, [true, true, false, false]);
        assert!(restored.state.is_none());
        assert_eq!(disk.bytes_read(), whole + 2 * block);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn after_a_bad_file_the_bad_files_of_the_prefix_go_and_the_good_ones_stay() {
        let dir = scratch("bad");
        let disk = DiskTier::open(&dir, 1 << 20).unwrap();
        let names: Vec<BlockName> = (1..=4).map(|n| BlockName([n; 16])).collect();
        for name in &names {
            disk.write_later(*name, Part::Block, PRINT, vec![tensor("kv.0", Bytes::Owned(vec![7; 64]))], None);
            disk.write_later(*name, Part::State, PRINT, vec![tensor("state.0", Bytes::Owned(vec![9; 64]))], None);
        }
        disk.flush();
        assert_eq!(disk.len(), 8);
        // the files of the second block and of the fourth, and the third's snapshot, are cut short
        let cut = |path: PathBuf| {
            let whole = fs::read(&path).unwrap();
            fs::write(&path, &whole[..whole.len() / 2]).unwrap();
        };
        cut(disk.path(&names[1]).unwrap());
        cut(disk.path(&names[3]).unwrap());
        cut(path_of(&dir, &names[2], Part::State));
        let (reply, _) = disk.read_later(names.clone(), Some(names[3]), PRINT);
        disk.flush();
        let restored = reply.lock().unwrap().take().unwrap();
        let found: Vec<bool> = restored.blocks.iter().map(Option::is_some).collect();
        assert_eq!(found, [true, false, false, false]);
        assert!(restored.state.is_none());
        // the bad files are gone, to be written again; the good ones stay, the third block's
        // and the snapshots of the second and the fourth among them
        assert_eq!(disk.len(), 5);
        assert_eq!(disk.contains(&names[0]), Some(true));
        assert_eq!(disk.contains(&names[1]), None);
        assert!(disk.has(&names[1], Part::State));
        assert_eq!(disk.contains(&names[2]), Some(false));
        assert_eq!(disk.contains(&names[3]), None);
        assert!(disk.has(&names[3], Part::State));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_file_larger_than_the_limit_is_counted_and_not_written() {
        let dir = scratch("large");
        let disk = DiskTier::open(&dir, 200).unwrap();
        disk.write_later(
            BlockName([1; 16]),
            Part::Block,
            PRINT,
            vec![tensor("kv.0", Bytes::Owned(vec![1; 4096]))],
            None,
        );
        disk.flush();
        let (count, largest) = disk.too_large();
        assert_eq!((disk.len(), count, disk.write_failures()), (0, 1, 0));
        assert!(largest > 4096, "{largest}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_bytes_written_are_counted_whatever_becomes_of_the_files() {
        let dir = scratch("written");
        let disk = DiskTier::open(&dir, 1 << 20).unwrap();
        assert_eq!(disk.bytes_written(), 0);
        let write = |n: u8| {
            let name = BlockName([n; 16]);
            disk.write_later(name, Part::Block, PRINT, vec![tensor("kv.0", Bytes::Owned(vec![n; 1000]))], None);
            disk.flush();
        };
        write(1);
        let one = disk.bytes();
        assert!(one > 1000);
        assert_eq!(disk.bytes_written(), one);
        // written again, and a second file: three files' bytes written, two files there
        write(1);
        write(2);
        assert_eq!((disk.len(), disk.bytes(), disk.bytes_written()), (2, 2 * one, 3 * one));
        // a file that is too large, and one read back, are not writes
        disk.write_later(
            BlockName([3; 16]),
            Part::Block,
            PRINT,
            vec![tensor("kv.0", Bytes::Owned(vec![0; 2 << 20]))],
            None,
        );
        disk.flush();
        assert!(disk.shared.read(&BlockName([2; 16]), Part::Block, PRINT).is_some());
        assert_eq!(disk.bytes_written(), 3 * one);
        // a new tier on the directory starts at nothing
        drop(disk);
        let disk = DiskTier::open(&dir, 1 << 20).unwrap();
        assert_eq!((disk.len(), disk.bytes_written()), (2, 0));
        drop(disk);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_write_budget_holds_what_a_period_writes() {
        let dir = scratch("budget");
        let disk = DiskTier::open(&dir, 1 << 20).unwrap();
        assert_eq!((disk.write_budget(), disk.write_room()), (None, None));
        let write = |n: u8| {
            let name = BlockName([n; 16]);
            disk.write_later(name, Part::Block, PRINT, vec![tensor("kv.0", Bytes::Owned(vec![n; 1000]))], None);
            disk.flush();
            disk.has(&name, Part::Block)
        };
        // without a budget everything is written
        assert!(write(1));
        let one = disk.bytes();
        // room for two files and a half in a period that does not end here
        let budget = WriteBudget { bytes: 2 * one + one / 2, period: Duration::from_secs(3600) };
        disk.set_write_budget(Some(budget));
        assert_eq!((disk.write_budget(), disk.write_room()), (Some(budget), Some(budget.bytes)));
        assert!(write(2) && write(3));
        assert_eq!(disk.write_room(), Some(one / 2));
        // the third is not written, and is counted; what is there stays, and is read
        assert!(!write(4));
        assert!(!write(5));
        assert_eq!(disk.over_budget(), (2, 2 * one));
        assert_eq!((disk.len(), disk.bytes_written(), disk.write_failures()), (3, 3 * one, 0));
        assert!(disk.shared.read(&BlockName([2; 16]), Part::Block, PRINT).is_some());
        // a period that has ended: the next write starts another
        disk.set_write_budget(Some(WriteBudget { period: Duration::ZERO, ..budget }));
        assert!(write(4) && write(5) && write(6));
        // and no budget again
        disk.set_write_budget(None);
        assert!(write(7));
        assert_eq!(disk.over_budget(), (2, 2 * one));
        drop(disk);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Holds the tier's thread at each write while shut.
    #[derive(Default)]
    struct Shut {
        shut: Mutex<bool>,
        opened: Condvar,
    }

    impl Shut {
        fn set(&self, shut: bool) {
            *self.shut.lock().unwrap() = shut;
            self.opened.notify_all();
        }
    }

    impl BlockCodec for Arc<Shut> {
        fn seal(&self, bytes: Vec<u8>) -> Result<Vec<u8>> {
            let mut shut = self.shut.lock().unwrap();
            while *shut {
                shut = self.opened.wait(shut).unwrap();
            }
            Ok(bytes)
        }

        fn open(&self, bytes: Vec<u8>) -> Result<Vec<u8>> {
            Ok(bytes)
        }
    }

    #[test]
    fn writes_sent_and_not_over_take_from_the_room_of_a_write_budget() {
        let dir = scratch("budget-sent");
        let shut = Arc::new(Shut::default());
        let disk = DiskTier::with_codec(&dir, 1 << 20, Arc::new(shut.clone())).unwrap();
        let send = |n: u8| {
            let tensors = vec![tensor("kv.0", Bytes::Owned(vec![n; 1000]))];
            disk.write_later(BlockName([n; 16]), Part::Block, PRINT, tensors, None);
        };
        send(1);
        disk.flush();
        let one = disk.bytes();
        // room for three files and a half; two on their way, held before they are written: the
        // room left is the budget less their arrays' bytes
        let budget = WriteBudget { bytes: 3 * one + one / 2, period: Duration::from_secs(3600) };
        disk.set_write_budget(Some(budget));
        shut.set(true);
        send(2);
        send(3);
        assert_eq!(disk.write_room(), Some(budget.bytes - 2000));
        assert_eq!(disk.bytes_written(), one);
        // written, they take their files' bytes instead
        shut.set(false);
        disk.flush();
        assert_eq!(disk.write_room(), Some(budget.bytes - 2 * one));
        // one more is written and the next is not; neither takes anything once it is over
        send(4);
        send(5);
        disk.flush();
        assert_eq!(disk.over_budget(), (1, one));
        assert_eq!((disk.write_room(), disk.len()), (Some(one / 2), 4));
        drop(disk);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_period_of_a_write_budget_starts_with_its_first_write() {
        let start = Instant::now();
        let at = |seconds: u64| start + Duration::from_secs(seconds);
        let mut spending = Spending::default();
        assert_eq!(spending.room(at(0)), None);
        spending.spend(1 << 40, at(0));
        spending.budget = Some(WriteBudget { bytes: 100, period: Duration::from_secs(10) });
        // what was written without a budget is not counted, and no period runs before a write,
        // however long it has been
        assert_eq!(spending.room(at(50)), Some(100));
        spending.spend(60, at(50));
        assert_eq!(spending.room(at(55)), Some(40));
        spending.spend(40, at(59));
        assert_eq!(spending.room(at(59)), Some(0));
        // ten seconds after the first write of the period, not after the last
        assert_eq!(spending.room(at(60)), Some(100));
        spending.spend(100, at(75));
        assert_eq!(spending.room(at(84)), Some(0));
        assert_eq!(spending.room(at(85)), Some(100));
    }

    #[test]
    fn a_file_that_cannot_be_written_is_counted() {
        let dir = scratch("failures");
        let disk = DiskTier::open(&dir, 1 << 20).unwrap();
        let names = [BlockName([1; 16]), BlockName([2; 16])];
        disk.write_later(names[0], Part::Block, PRINT, vec![tensor("kv.0", Bytes::Owned(vec![1; 64]))], None);
        disk.flush();
        assert_eq!((disk.len(), disk.write_failures()), (1, 0));
        // the directory goes away under the tier
        fs::remove_dir_all(&dir).unwrap();
        disk.write_later(names[1], Part::Block, PRINT, vec![tensor("kv.0", Bytes::Owned(vec![2; 64]))], None);
        disk.flush();
        assert_eq!((disk.len(), disk.write_failures()), (1, 1));
    }

    #[test]
    fn files_of_the_first_version_are_removed_and_other_versions_are_misses() {
        let dir = scratch("versions");
        fs::create_dir_all(&dir).unwrap();
        let name = BlockName([7; 16]);
        // the first version's two kinds of file, a file left half written, and somebody else's
        for file in [format!("{}.safetensors", name.hex()), format!("{}.state.safetensors", name.hex())] {
            fs::write(dir.join(file), b"old").unwrap();
        }
        fs::write(dir.join(format!("{}.block.partial", name.hex())), b"half").unwrap();
        fs::write(dir.join("notes.safetensors"), b"not the tier's").unwrap();
        let disk = DiskTier::open(&dir, 1 << 20).unwrap();
        assert!(disk.is_empty());
        let left: Vec<String> =
            fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(left, ["notes.safetensors"]);
        // a file that says another version in its metadata: a miss, and removed
        disk.write_later(name, Part::Block, PRINT, vec![tensor("kv.0", Bytes::Owned(vec![1; 64]))], None);
        disk.flush();
        let path = disk.path(&name).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        let field = b"\"format\":\"3\"";
        let at = bytes.windows(field.len()).position(|w| w == field).expect("the format is in the metadata");
        bytes[at + field.len() - 2] = b'9';
        fs::write(&path, bytes).unwrap();
        let (reply, _) = disk.read_later(vec![name], None, PRINT);
        disk.flush();
        assert!(reply.lock().unwrap().take().unwrap().blocks[0].is_none());
        assert!(!path.exists() && disk.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    /// The bytes of a file as the version before (2) wrote it: the same file with that version in
    /// its metadata and its checksum then, SipHash-2-4 of the data with this key.
    fn as_the_version_before(bytes: &[u8]) -> Vec<u8> {
        const KEY_BEFORE: [u64; 2] = [0x6b62_6c6f_636b_2d31, 0x0000_6469_736b_2d74];
        let size = header_size(bytes).unwrap();
        let (header, data) = bytes.split_at(8 + size);
        let mut header = String::from_utf8(header[8..].to_vec()).unwrap();
        let now = format!("\"format\":\"{FORMAT}\"");
        assert!(header.contains(&now), "{header}");
        header = header.replace(&now, "\"format\":\"2\"");
        let (crc, sip) = (hex(&crc::checksum(data)), hex(&crate::serve::siphash128(KEY_BEFORE, data)));
        assert!(header.contains(&crc) && crc.len() == sip.len(), "{header}");
        header = header.replace(&crc, &sip);
        let mut out = bytes[..8].to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        assert_eq!(out.len(), bytes.len());
        out
    }

    #[test]
    fn files_of_the_version_before_are_misses_and_are_removed() {
        let dir = scratch("before");
        let disk = DiskTier::open(&dir, 1 << 20).unwrap();
        let data: Vec<u8> = (0..3000u32).map(|i| (i * 31 % 251) as u8).collect();
        let (first, second) = (BlockName([1; 16]), BlockName([2; 16]));
        let write = |name: BlockName| {
            disk.write_later(name, Part::Block, PRINT, vec![tensor("kv.0", Bytes::Owned(data.clone()))], None);
            disk.flush();
            disk.path(&name).unwrap()
        };
        // two blocks of a prefix, the first as the version before wrote it, whole, its checksum
        // right: the prefix ends before it, and the old file is removed; the second stays
        let path = write(first);
        write(second);
        fs::write(&path, as_the_version_before(&fs::read(&path).unwrap())).unwrap();
        let (reply, _) = disk.read_later(vec![first, second], None, PRINT);
        disk.flush();
        let restored = reply.lock().unwrap().take().unwrap();
        assert!(restored.blocks.iter().all(Option::is_none));
        assert!(!path.exists());
        assert_eq!((disk.len(), disk.contains(&first), disk.contains(&second)), (1, None, Some(false)));
        // written again by this version, the prefix is read whole
        write(first);
        let (reply, _) = disk.read_later(vec![first, second], None, PRINT);
        disk.flush();
        let restored = reply.lock().unwrap().take().unwrap();
        assert!(restored.blocks.iter().all(Option::is_some));
        let read = restored.blocks[0].as_ref().unwrap();
        assert_eq!(unsafe { std::slice::from_raw_parts(read.data.ptr, read.len) }, &data[..]);
        drop(restored);
        drop(disk);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_changed_byte_or_a_cut_anywhere_in_a_file_read_in_parts_is_a_miss() {
        let dir = scratch("parts");
        let disk = DiskTier::open(&dir, 1 << 24).unwrap();
        // two parts and some: the checksum is taken as the parts are read
        let len = 2 * READ_PART + 12345;
        let data: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let name = BlockName([4; 16]);
        let write = || {
            disk.write_later(name, Part::Block, PRINT, vec![tensor("kv.0", Bytes::Owned(data.clone()))], None);
            disk.flush();
            disk.path(&name).unwrap()
        };
        let path = write();
        let whole = fs::read(&path).unwrap();
        let read = disk.shared.read(&name, Part::Block, PRINT).expect("the file as written is read");
        assert_eq!(unsafe { std::slice::from_raw_parts(read.data.ptr, read.len) }, &data[..]);
        drop(read);
        let start = whole.len() - len;
        let places = [0, 1, 31, 32, READ_PART - 1, READ_PART, READ_PART + 7, 2 * READ_PART + 5, len - 9, len - 1];
        for at in places {
            let mut bytes = whole.clone();
            bytes[start + at] ^= 1 << (at % 8);
            fs::write(&path, bytes).unwrap();
            assert!(disk.shared.read(&name, Part::Block, PRINT).is_none(), "a bit changed in byte {at}");
            assert!(!path.exists());
            write();
        }
        for cut in [1, 8, 32, 4096, READ_PART + 3, len] {
            fs::write(&path, &whole[..whole.len() - cut]).unwrap();
            assert!(disk.shared.read(&name, Part::Block, PRINT).is_none(), "{cut} bytes cut off");
            write();
        }
        // two bytes exchanged far apart, and a part of zeros where the data was
        let mut bytes = whole.clone();
        bytes.swap(start + 100, start + READ_PART + 100);
        assert_ne!(bytes, whole);
        fs::write(&path, bytes).unwrap();
        assert!(disk.shared.read(&name, Part::Block, PRINT).is_none());
        write();
        let mut bytes = whole.clone();
        bytes[start + 4096..start + 8192].fill(0);
        fs::write(&path, bytes).unwrap();
        assert!(disk.shared.read(&name, Part::Block, PRINT).is_none());
        drop(disk);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_snapshot_goes_with_its_block_under_the_size_limit() {
        let dir = scratch("pair");
        let probe = DiskTier::open(dir.join("probe"), 1 << 20).unwrap();
        let write = |disk: &DiskTier, n: u8, part: Part| {
            let key = if part == Part::Block { "kv.0" } else { "state.0" };
            disk.write_later(BlockName([n; 16]), part, PRINT, vec![tensor(key, Bytes::Owned(vec![n; 256]))], None);
            disk.flush();
        };
        write(&probe, 0, Part::Block);
        write(&probe, 0, Part::State);
        let pair = probe.bytes();
        // room for one pair and one more file
        let disk = DiskTier::open(dir.join("tier"), pair + pair / 2 + 8).unwrap();
        write(&disk, 1, Part::Block);
        write(&disk, 1, Part::State);
        write(&disk, 2, Part::Block);
        assert_eq!((disk.contains(&BlockName([1; 16])), disk.contains(&BlockName([2; 16]))), (Some(true), Some(false)));
        // one more: the oldest file is the first block's, and its snapshot is of no use without it
        write(&disk, 2, Part::State);
        assert_eq!((disk.contains(&BlockName([1; 16])), disk.contains(&BlockName([2; 16]))), (None, Some(true)));
        assert!(!disk.has(&BlockName([1; 16]), Part::State));
        let _ = fs::remove_dir_all(&dir);
    }
}
