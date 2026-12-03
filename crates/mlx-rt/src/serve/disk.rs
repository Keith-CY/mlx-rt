//! The disk tier: named blocks kept in files once they leave memory, found again by name.
//!
//! One safetensors file per block, `<name>.safetensors` (`<name>.state.safetensors` when it holds a
//! snapshot of the recurrent layers' state too), with the model's fingerprint and a checksum of the
//! data in the metadata. A thread of the tier writes and reads the files; the worker only copies a
//! block's bytes out, and wraps the bytes read back as an array without copying them
//! ([`Array::from_external`]). A file that fails its checksum or fingerprint, or that the codec
//! cannot open, is a miss, and is removed. The directory has a size limit, the least recently used
//! files going first, and its index is rebuilt from the file names when the tier is opened.
use std::alloc::{alloc, dealloc, Layout};
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use crate::array::Array;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::external::page_size;
use crate::wait::{Wait, Waker};

use super::name::{siphash128, BlockName};

/// Transforms a block file's bytes on their way to the disk and back, for a caller who needs the
/// files sealed (encrypted, signed, compressed). The library chooses no key: the codec holds it.
pub trait BlockCodec: Send + Sync {
    /// The bytes to write, from the safetensors bytes of a block.
    fn seal(&self, bytes: Vec<u8>) -> Result<Vec<u8>>;
    /// The safetensors bytes of a block, from the bytes read. An error is a miss.
    fn open(&self, bytes: Vec<u8>) -> Result<Vec<u8>>;
}

const CHECKSUM_KEY: [u64; 2] = [0x6b62_6c6f_636b_2d31, 0x0000_6469_736b_2d74];

/// One array of a block on its way to the disk.
pub(crate) struct Tensor {
    pub key: String,
    pub dtype: Dtype,
    pub shape: Vec<i32>,
    pub bytes: Vec<u8>,
}

impl Tensor {
    /// The bytes of `array`, evaluated, in row-major order.
    pub fn of(key: String, array: &Array) -> Result<Tensor> {
        let dtype = array.dtype().ok_or_else(|| Error::new("an array of no element type"))?;
        let bytes = array.view(Dtype::Uint8)?.to_vec::<u8>()?;
        Ok(Tensor { key, dtype, shape: array.shape().to_vec(), bytes })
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

/// The safetensors bytes of a block.
fn encode(name: &BlockName, fingerprint: [u8; 16], tensors: &[Tensor]) -> Result<Vec<u8>> {
    let mut data = Vec::with_capacity(tensors.iter().map(|t| t.bytes.len()).sum());
    let mut header = serde_json::Map::new();
    for tensor in tensors {
        let start = data.len();
        data.extend_from_slice(&tensor.bytes);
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
            "fingerprint": hex(&fingerprint),
            "checksum": hex(&siphash128(CHECKSUM_KEY, &data)),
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
/// is checked by the caller, once the data is read.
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

/// Reads a block file: the header and then the data straight into page-aligned memory, or, with a
/// codec, the whole file opened by the codec and then copied there.
fn read_file(path: &Path, name: &BlockName, fingerprint: [u8; 16], codec: Option<&dyn BlockCodec>) -> Result<Loaded> {
    let (text, data, len) = match codec {
        Some(codec) => {
            let bytes = codec.open(fs::read(path).map_err(|e| Error::new(e.to_string()))?)?;
            let size = header_size(&bytes)?;
            let body = bytes.get(8 + size..).ok_or_else(|| Error::new("a short block file"))?;
            let mut data = Aligned::new(body.len())?;
            data.slice_mut()[..body.len()].copy_from_slice(body);
            (bytes[8..8 + size].to_vec(), data, body.len())
        }
        None => {
            let mut file = fs::File::open(path).map_err(|e| Error::new(e.to_string()))?;
            let total = file.metadata().map_err(|e| Error::new(e.to_string()))?.len() as usize;
            let mut first = [0u8; 8];
            file.read_exact(&mut first).map_err(|e| Error::new(e.to_string()))?;
            let size = header_size(&first)?;
            let len = total.checked_sub(8 + size).ok_or_else(|| Error::new("a short block file"))?;
            let mut text = vec![0u8; size];
            file.read_exact(&mut text).map_err(|e| Error::new(e.to_string()))?;
            let mut data = Aligned::new(len)?;
            file.read_exact(&mut data.slice_mut()[..len]).map_err(|e| Error::new(e.to_string()))?;
            (text, data, len)
        }
    };
    let (tensors, checksum) = parse_header(&text, name, fingerprint, len)?;
    let read = unsafe { std::slice::from_raw_parts(data.ptr, len) };
    if hex(&siphash128(CHECKSUM_KEY, read)) != checksum {
        return Err(Error::new(format!("block file {}: the checksum does not match", name.hex())));
    }
    Ok(Loaded { data, len, tensors })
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
    state: bool,
}

struct Index {
    entries: HashMap<BlockName, Entry>,
    total: u64,
    tick: u64,
}

struct Shared {
    dir: PathBuf,
    limit: u64,
    codec: Option<Arc<dyn BlockCodec>>,
    index: Mutex<Index>,
}

impl Shared {
    fn index(&self) -> MutexGuard<'_, Index> {
        self.index.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn path(&self, name: &BlockName, state: bool) -> PathBuf {
        let suffix = if state { ".state.safetensors" } else { ".safetensors" };
        self.dir.join(format!("{}{suffix}", name.hex()))
    }

    fn write(&self, name: &BlockName, fingerprint: [u8; 16], tensors: &[Tensor], state: bool) -> Result<()> {
        let mut bytes = encode(name, fingerprint, tensors)?;
        if let Some(codec) = &self.codec {
            bytes = codec.seal(bytes)?;
        }
        let size = bytes.len() as u64;
        if size > self.limit {
            return Ok(());
        }
        self.remove(name);
        let path = self.path(name, state);
        let partial = self.dir.join(format!("{}.partial", name.hex()));
        let written = (|| -> std::io::Result<()> {
            let mut file = fs::File::create(&partial)?;
            file.write_all(&bytes)?;
            fs::rename(&partial, &path)
        })();
        if let Err(error) = written {
            let _ = fs::remove_file(&partial);
            return Err(Error::new(format!("writing block file {}: {error}", name.hex())));
        }
        let mut index = self.index();
        index.tick += 1;
        let tick = index.tick;
        index.entries.insert(*name, Entry { bytes: size, tick, state });
        index.total += size;
        // the least recently used first, until under the limit
        while index.total > self.limit {
            let Some((&oldest, _)) = index.entries.iter().min_by_key(|(_, e)| e.tick) else { break };
            if let Some(entry) = index.entries.remove(&oldest) {
                index.total -= entry.bytes;
                let _ = fs::remove_file(self.path(&oldest, entry.state));
            }
        }
        Ok(())
    }

    fn remove(&self, name: &BlockName) {
        let mut index = self.index();
        if let Some(entry) = index.entries.remove(name) {
            index.total -= entry.bytes;
            let _ = fs::remove_file(self.path(name, entry.state));
        }
    }

    /// The block, or `None` (and the file removed when it was bad).
    fn read(&self, name: &BlockName, fingerprint: [u8; 16]) -> Option<Loaded> {
        let state = {
            let mut index = self.index();
            index.tick += 1;
            let tick = index.tick;
            let entry = index.entries.get_mut(name)?;
            entry.tick = tick;
            entry.state
        };
        match read_file(&self.path(name, state), name, fingerprint, self.codec.as_deref()) {
            Ok(loaded) => Some(loaded),
            Err(_) => {
                self.remove(name);
                None
            }
        }
    }
}

/// What a read of several blocks gives: one entry per name asked for, `None` for a miss.
pub(crate) type Reply = Arc<Mutex<Option<Vec<Option<Loaded>>>>>;

enum Job {
    Write { name: BlockName, fingerprint: [u8; 16], tensors: Vec<Tensor>, state: bool },
    Read { names: Vec<BlockName>, fingerprint: [u8; 16], reply: Reply, waker: Waker },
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

impl DiskTier {
    /// The tier in `dir`, made if it does not exist, holding at most `limit` bytes of files. The
    /// files already there are indexed, the most recently changed as the most recently used; files
    /// left half written are removed.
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
            if file.ends_with(".partial") {
                let _ = fs::remove_file(entry.path());
                continue;
            }
            let (stem, state) = match file.strip_suffix(".state.safetensors") {
                Some(stem) => (stem, true),
                None => match file.strip_suffix(".safetensors") {
                    Some(stem) => (stem, false),
                    None => continue,
                },
            };
            let Some(name) = BlockName::from_hex(stem) else { continue };
            let Ok(metadata) = entry.metadata() else { continue };
            let changed = metadata.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
            found.push((changed.unwrap_or_default(), name, metadata.len(), state));
        }
        found.sort();
        let mut index = Index { entries: HashMap::new(), total: 0, tick: 0 };
        for (_, name, bytes, state) in found {
            index.tick += 1;
            index.total += bytes;
            index.entries.insert(name, Entry { bytes, tick: index.tick, state });
        }
        let shared = Arc::new(Shared { dir, limit, codec, index: Mutex::new(index) });
        let (jobs, receive) = channel::<Job>();
        let worker = shared.clone();
        let handle = std::thread::Builder::new()
            .name("mlx-rt disk tier".into())
            .spawn(move || {
                for job in receive {
                    match job {
                        Job::Write { name, fingerprint, tensors, state } => {
                            // a block that cannot be written is one that will be recomputed
                            let _ = worker.write(&name, fingerprint, &tensors, state);
                        }
                        Job::Read { names, fingerprint, reply, waker } => {
                            let loaded = names.iter().map(|name| worker.read(name, fingerprint)).collect();
                            *reply.lock().unwrap_or_else(PoisonError::into_inner) = Some(loaded);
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

    /// The number of block files.
    pub fn len(&self) -> usize {
        self.shared.index().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bytes of the block files.
    pub fn bytes(&self) -> u64 {
        self.shared.index().total
    }

    /// Whether a file holds the block of that name: `Some(true)` if it holds a snapshot of the
    /// state too.
    pub fn contains(&self, name: &BlockName) -> Option<bool> {
        self.shared.index().entries.get(name).map(|e| e.state)
    }

    /// Writes `arrays` as the block `name`, now, on this thread (the batcher writes on the tier's
    /// thread instead). Keys are the arrays' positions, `"0"`, `"1"`, ...
    pub fn save(&self, name: &BlockName, fingerprint: [u8; 16], arrays: &[Array]) -> Result<()> {
        let tensors =
            arrays.iter().enumerate().map(|(i, a)| Tensor::of(i.to_string(), a)).collect::<Result<Vec<_>>>()?;
        self.shared.write(name, fingerprint, &tensors, false)
    }

    /// The arrays [`DiskTier::save`] wrote as `name`, read now, on this thread. `None` when there is
    /// no such file, or it is not whole, or it was written for another fingerprint (it is removed
    /// then).
    pub fn load(&self, name: &BlockName, fingerprint: [u8; 16]) -> Result<Option<Vec<Array>>> {
        let Some(loaded) = self.shared.read(name, fingerprint) else { return Ok(None) };
        let mut arrays = loaded.arrays()?;
        arrays.sort_by_key(|(key, _)| key.parse::<usize>().unwrap_or(usize::MAX));
        Ok(Some(arrays.into_iter().map(|(_, a)| a).collect()))
    }

    /// The path of the file of `name`, if there is one.
    pub fn path(&self, name: &BlockName) -> Option<PathBuf> {
        self.contains(name).map(|state| self.shared.path(name, state))
    }

    /// Returns once the writes sent to the tier's thread so far are on the disk.
    pub fn flush(&self) {
        let (done, wait) = channel();
        self.send(Job::Flush(done));
        let _ = wait.recv();
    }

    fn send(&self, job: Job) {
        if let Some(jobs) = &*self.thread.jobs.lock().unwrap_or_else(PoisonError::into_inner) {
            let _ = jobs.send(job);
        }
    }

    /// Writes the block on the tier's thread.
    pub(crate) fn write_later(&self, name: BlockName, fingerprint: [u8; 16], tensors: Vec<Tensor>, state: bool) {
        self.send(Job::Write { name, fingerprint, tensors, state });
    }

    /// Reads the blocks on the tier's thread; the wait is woken when the reply is in.
    pub(crate) fn read_later(&self, names: Vec<BlockName>, fingerprint: [u8; 16]) -> (Reply, Wait) {
        let reply: Reply = Arc::new(Mutex::new(None));
        let (wait, waker) = Wait::new();
        self.send(Job::Read { names, fingerprint, reply: reply.clone(), waker });
        (reply, wait)
    }
}
