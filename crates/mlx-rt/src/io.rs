//! Reading and writing arrays: weights in the safetensors format, and NumPy's `.npy` and `.npz`
//! files, from and to a path or bytes in memory.
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs::File;
use std::hash::Hasher;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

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

/// [`load_safetensors`] for a file's bytes in memory: what was downloaded, read from an archive
/// or embedded in the program. The bytes are kept until every array has been evaluated, which
/// copies its values out of them.
pub fn load_safetensors_bytes(bytes: Vec<u8>) -> Result<(HashMap<String, Array>, HashMap<String, String>)> {
    install_handler();
    let reader = Reader::new(Region::whole(Source::Memory(bytes), "safetensors bytes"))?;
    let mut arrays = ArrayMap::new();
    let mut metadata = TextMap::new();
    let stream = Stream::default_cpu();
    check(unsafe { sys::mlx_load_safetensors_reader(&mut arrays.raw, &mut metadata.raw, reader.raw, stream.raw) })?;
    Ok((arrays.entries()?, metadata.entries()?))
}

/// The array of a NumPy `.npy` file, with the element type and shape it was saved with.
///
/// MLX reads the format's versions 1 and 2 and the element types it has itself (not float128,
/// complex128, strings or records); a big-endian file is converted. As with
/// [`load_safetensors`], the values are read when the array is first evaluated, and the file
/// stays open until then.
pub fn load_npy(path: impl AsRef<Path>) -> Result<Array> {
    install_handler();
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    load_npy_region(Region::whole(Source::File(file), &path.display().to_string()))
}

/// [`load_npy`] for a file's bytes in memory. The bytes are kept until the array is evaluated.
pub fn load_npy_bytes(bytes: Vec<u8>) -> Result<Array> {
    install_handler();
    load_npy_region(Region::whole(Source::Memory(bytes), "npy bytes"))
}

/// Writes one array, evaluating it first, to a `.npy` file that NumPy and MLX read. An existing
/// file is replaced once the new one is complete. The path has to end in `.npy`: MLX would
/// otherwise write to that path with the extension added.
pub fn save_npy(path: impl AsRef<Path>, array: &Array) -> Result<()> {
    install_handler();
    let path = path.as_ref();
    if path.extension().is_none_or(|e| e != "npy") {
        return Err(Error::new(format!("{} does not end in .npy", path.display())));
    }
    let file = c_path(path)?;
    check(unsafe { sys::mlx_save(file.as_ptr(), array.raw) })
}

/// [`save_npy`] into memory: the bytes of the `.npy` file of one array, which is evaluated
/// first. They are what [`save_npy`] writes to a file, for sending, for putting into an archive
/// or for [`load_npy_bytes`]. The bytes are a copy: for a while the values are held twice.
pub fn save_npy_bytes(array: &Array) -> Result<Vec<u8>> {
    install_handler();
    let writer = Writer::new()?;
    check(unsafe { sys::mlx_save_writer(writer.raw, array.raw) })?;
    Ok(writer.into_bytes())
}

/// The arrays of a NumPy `.npz` file (`np.savez`, `mx.savez`) by name: a zip archive of `.npy`
/// files, each array under its file's name without the `.npy`. Other files in the archive are
/// left out.
///
/// The arrays are read as by [`load_npy`], each from its place in the file when it is first
/// evaluated. Archives written with compression (`np.savez_compressed`) need the `npz-deflate`
/// cargo feature, and are an error that says so without it; their arrays are unpacked into
/// memory here and checked against the archive's checksum; the checksums of arrays stored
/// without compression are not verified, since those are not read here.
pub fn load_npz(path: impl AsRef<Path>) -> Result<HashMap<String, Array>> {
    install_handler();
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    load_npz_region(Region::whole(Source::File(file), &path.display().to_string()))
}

/// [`load_npz`] for an archive's bytes in memory. The bytes are kept until every array has been
/// evaluated.
pub fn load_npz_bytes(bytes: Vec<u8>) -> Result<HashMap<String, Array>> {
    install_handler();
    load_npz_region(Region::whole(Source::Memory(bytes), "npz bytes"))
}

/// Where the bytes of a file being read are.
enum Source {
    Memory(Vec<u8>),
    File(File),
}

impl Source {
    fn len(&self) -> std::io::Result<u64> {
        match self {
            Source::Memory(bytes) => Ok(bytes.len() as u64),
            Source::File(file) => Ok(file.metadata()?.len()),
        }
    }

    /// Fills `out` from position `at`; false when the source ends before it is full, or fails.
    fn read_at(&self, out: &mut [u8], at: u64) -> bool {
        match self {
            Source::Memory(bytes) => {
                let found = usize::try_from(at).ok().and_then(|at| bytes.get(at..)?.get(..out.len()));
                found.map(|found| out.copy_from_slice(found)).is_some()
            }
            Source::File(file) => file.read_exact_at(out, at).is_ok(),
        }
    }
}

/// A run of bytes of a source, read as a file of its own: a whole file, or one file of an
/// archive. MLX reads it through [`Reader`], also from the thread of its CPU stream, so the
/// position is atomic and the source shared.
struct Region {
    source: Arc<Source>,
    start: u64,
    len: u64,
    /// The position of the next sequential read, from the start of the region
    at: AtomicU64,
    label: CString,
}

impl Region {
    /// All of `source`. A source whose size cannot be read is empty, and fails as such.
    fn whole(source: Source, label: &str) -> Region {
        let len = source.len().unwrap_or(0);
        Region::part(Arc::new(source), 0, len, label)
    }

    fn part(source: Arc<Source>, start: u64, len: u64, label: &str) -> Region {
        // a label is only shown in MLX's messages
        let label = CString::new(label.replace('\0', " ")).unwrap_or_default();
        Region { source, start, len, at: AtomicU64::new(0), label }
    }

    fn name(&self) -> String {
        self.label.to_string_lossy().into_owned()
    }

    /// Fills `out` from position `at` of the region; false when that goes past its end.
    fn read_at(&self, out: &mut [u8], at: u64) -> bool {
        match at.checked_add(out.len() as u64) {
            Some(end) if end <= self.len => self.source.read_at(out, self.start + at),
            _ => false,
        }
    }

    fn bytes(&self, at: u64, count: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; count];
        match self.read_at(&mut out, at) {
            true => Ok(out),
            false => Err(Error::new(format!("{}: ends before byte {}", self.name(), at + count as u64))),
        }
    }
}

/// A [`Region`] as an mlx-c reader. MLX holds the region for as long as an array that has not
/// been read refers to it, and frees it, on whatever thread, when the last one has.
struct Reader {
    raw: sys::mlx_io_reader,
}

impl Reader {
    fn new(region: Region) -> Result<Reader> {
        let table = sys::mlx_io_vtable {
            is_open: Some(reader_is_open),
            good: Some(reader_good),
            tell: Some(reader_tell),
            seek: Some(reader_seek),
            read: Some(reader_read),
            read_at_offset: Some(reader_read_at),
            write: Some(reader_write),
            label: Some(reader_label),
            free: Some(reader_free),
        };
        let region = Box::into_raw(Box::new(region));
        let raw = unsafe { sys::mlx_io_reader_new(region.cast(), table) };
        if raw.ctx.is_null() {
            // mlx-c made nothing that would free it
            drop(unsafe { Box::from_raw(region) });
            check(1)?;
            return Err(Error::new("MLX returned no reader"));
        }
        Ok(Reader { raw })
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        // this handle's reference; the arrays that still have to be read keep their own
        unsafe { sys::mlx_io_reader_free(self.raw) };
    }
}

/// # Safety
/// For all of these: `region` is the pointer [`Reader::new`] gave mlx-c, alive until
/// `reader_free`, and `data` points to `n` bytes.
unsafe extern "C" fn reader_is_open(_region: *mut c_void) -> bool {
    true
}

unsafe extern "C" fn reader_good(_region: *mut c_void) -> bool {
    true
}

unsafe extern "C" fn reader_tell(region: *mut c_void) -> usize {
    (*region.cast::<Region>()).at.load(Ordering::SeqCst) as usize
}

unsafe extern "C" fn reader_seek(region: *mut c_void, offset: i64, whence: c_int) -> c_int {
    let region = &*region.cast::<Region>();
    let from = match whence {
        0 => 0,
        1 => region.at.load(Ordering::SeqCst) as i64,
        2 => region.len as i64,
        _ => return -1,
    };
    match from.checked_add(offset) {
        Some(to) if to >= 0 => {
            region.at.store(to as u64, Ordering::SeqCst);
            0
        }
        _ => -1,
    }
}

unsafe extern "C" fn reader_read(region: *mut c_void, data: *mut c_char, n: usize) -> usize {
    let region = &*region.cast::<Region>();
    let at = region.at.load(Ordering::SeqCst);
    let read = reader_read_at(region as *const Region as *mut c_void, data, n, at as usize);
    region.at.store(at + read as u64, Ordering::SeqCst);
    read
}

/// All `n` bytes or none: MLX takes anything less as a failure.
unsafe extern "C" fn reader_read_at(region: *mut c_void, data: *mut c_char, n: usize, offset: usize) -> usize {
    let region = &*region.cast::<Region>();
    if n == 0 {
        return 0;
    }
    let out = std::slice::from_raw_parts_mut(data.cast::<u8>(), n);
    match region.read_at(out, offset as u64) {
        true => n,
        false => 0,
    }
}

unsafe extern "C" fn reader_write(_region: *mut c_void, _data: *const c_char, _n: usize) -> usize {
    0
}

unsafe extern "C" fn reader_label(region: *mut c_void) -> *const c_char {
    (*region.cast::<Region>()).label.as_ptr()
}

unsafe extern "C" fn reader_free(region: *mut c_void) {
    drop(Box::from_raw(region.cast::<Region>()));
}

/// Reads the `.npy` file that `region` is, after checking that all of its values are there:
/// MLX reads them only when the array is evaluated, and would fail then.
fn load_npy_region(region: Region) -> Result<Array> {
    let name = region.name();
    let bad = |what: &str| Error::new(format!("{name}: not a .npy file: {what}"));
    // the magic string, the version, and the length of the header in two bytes or in four
    let start = region.bytes(0, 10).map_err(|_| bad("shorter than 10 bytes"))?;
    if &start[..6] != b"\x93NUMPY" {
        return Err(bad("it does not start with NumPy's magic string"));
    }
    let values = match start[6] {
        1 => 10 + u16::from_le_bytes([start[8], start[9]]) as u64,
        2 => {
            let rest = region.bytes(10, 2).map_err(|_| bad("shorter than 12 bytes"))?;
            12 + u32::from_le_bytes([start[8], start[9], rest[0], rest[1]]) as u64
        }
        version => return Err(bad(&format!("version {version} of the format, where MLX reads 1 and 2"))),
    };
    let len = region.len;
    let reader = Reader::new(region)?;
    let array = Array::build_on(Stream::default_cpu(), |res, s| unsafe { sys::mlx_load_reader(res, reader.raw, s) })?;
    let needed = array.dtype().map(|dtype| dtype.size() as u64).unwrap_or(1).saturating_mul(array.len() as u64);
    if values.saturating_add(needed) > len {
        return Err(bad(&format!(
            "its header promises {needed} bytes of values and the file has {}",
            len.saturating_sub(values)
        )));
    }
    Ok(array)
}

/// One file of a zip archive, from its central directory.
struct Entry {
    name: String,
    /// 0 for stored, 8 for deflate
    method: u16,
    encrypted: bool,
    compressed: u64,
    size: u64,
    /// Where its local header starts
    header: u64,
    /// The CRC-32 of the file's bytes when unpacked
    checksum: u32,
}

fn le16(bytes: &[u8], at: usize) -> u64 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]]) as u64
}

fn le32(bytes: &[u8], at: usize) -> u64 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as u64
}

fn le64(bytes: &[u8], at: usize) -> u64 {
    let mut eight = [0u8; 8];
    eight.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(eight)
}

/// The files of the zip archive that `region` is: the end record, the zip64 one when the archive
/// has more than 65535 files or 4 GiB, and the central directory. What NumPy writes and reads;
/// archives in several parts are not.
fn zip_entries(region: &Region) -> Result<Vec<Entry>> {
    let name = region.name();
    let bad = |what: &str| Error::new(format!("{name}: not a .npz file: {what}"));
    // the end record is the last thing in the file, before a comment of at most 65535 bytes
    let tail_len = region.len.min(22 + 65535);
    let tail_start = region.len - tail_len;
    let tail = region.bytes(tail_start, tail_len as usize)?;
    let end = (0..tail.len().saturating_sub(21))
        .rev()
        .find(|&at| tail[at..at + 4] == [0x50, 0x4b, 0x05, 0x06])
        .ok_or_else(|| bad("no end record of a zip archive"))?;
    let (mut count, mut size, mut offset) = (le16(&tail, end + 10), le32(&tail, end + 12), le32(&tail, end + 16));
    if count == 0xffff || size == 0xffff_ffff || offset == 0xffff_ffff {
        // zip64: a locator just before the end record says where the larger record is
        let locator = (tail_start + end as u64).checked_sub(20).ok_or_else(|| bad("no zip64 locator"))?;
        let locator = region.bytes(locator, 20)?;
        if locator[..4] != [0x50, 0x4b, 0x06, 0x07] {
            return Err(bad("no zip64 locator"));
        }
        let record = region.bytes(le64(&locator, 8), 56).map_err(|_| bad("no zip64 end record"))?;
        if record[..4] != [0x50, 0x4b, 0x06, 0x06] {
            return Err(bad("no zip64 end record"));
        }
        (count, size, offset) = (le64(&record, 32), le64(&record, 40), le64(&record, 48));
    }
    if offset.checked_add(size).is_none_or(|end| end > region.len) || count > size / 46 {
        return Err(bad("its directory is not inside the file"));
    }
    let directory = region.bytes(offset, size as usize)?;
    let mut entries = Vec::with_capacity(count as usize);
    let mut at = 0usize;
    for _ in 0..count {
        if directory.len() < at + 46 || directory[at..at + 4] != [0x50, 0x4b, 0x01, 0x02] {
            return Err(bad("a damaged directory"));
        }
        let (flags, method) = (le16(&directory, at + 8), le16(&directory, at + 10) as u16);
        let (mut compressed, mut size) = (le32(&directory, at + 20), le32(&directory, at + 24));
        let (name_len, extra_len, comment_len) = (
            le16(&directory, at + 28) as usize,
            le16(&directory, at + 30) as usize,
            le16(&directory, at + 32) as usize,
        );
        let mut header = le32(&directory, at + 42);
        let next = at + 46 + name_len + extra_len + comment_len;
        if directory.len() < next {
            return Err(bad("a damaged directory"));
        }
        let file = String::from_utf8_lossy(&directory[at + 46..at + 46 + name_len]).into_owned();
        // the zip64 field has, in this order, the values that did not fit above
        let mut extra = &directory[at + 46 + name_len..at + 46 + name_len + extra_len];
        while extra.len() >= 4 {
            let (id, len) = (le16(extra, 0), le16(extra, 2) as usize);
            let Some(mut field) = extra.get(4..4 + len) else { break };
            if id == 1 {
                for value in [&mut size, &mut compressed, &mut header] {
                    if *value == 0xffff_ffff && field.len() >= 8 {
                        *value = le64(field, 0);
                        field = &field[8..];
                    }
                }
            }
            extra = &extra[4 + len..];
        }
        let checksum = le32(&directory, at + 16) as u32;
        entries.push(Entry { name: file, method, encrypted: flags & 1 == 1, compressed, size, header, checksum });
        at = next;
    }
    Ok(entries)
}

fn load_npz_region(region: Region) -> Result<HashMap<String, Array>> {
    let name = region.name();
    let bad = |what: String| Error::new(format!("{name}: {what}"));
    let mut arrays = HashMap::new();
    for entry in zip_entries(&region)? {
        let Some(key) = entry.name.strip_suffix(".npy") else { continue };
        if entry.encrypted {
            return Err(bad(format!("{} is encrypted", entry.name)));
        }
        // the values start after the file's local header, whose name and extra field can differ
        // in length from the directory's
        let local =
            region.bytes(entry.header, 30).map_err(|_| bad(format!("{} is not inside the file", entry.name)))?;
        if local[..4] != [0x50, 0x4b, 0x03, 0x04] {
            return Err(bad(format!("{} has no local header", entry.name)));
        }
        let start = entry.header + 30 + le16(&local, 26) + le16(&local, 28);
        if start.checked_add(entry.compressed).is_none_or(|end| end > region.len) {
            return Err(bad(format!("{} is not inside the file", entry.name)));
        }
        let label = format!("{name}: {}", entry.name);
        let file = match entry.method {
            0 => Region::part(region.source.clone(), region.start + start, entry.compressed, &label),
            8 => {
                let packed = region.bytes(start, entry.compressed as usize)?;
                let bytes = inflate(&packed, entry.size).map_err(|e| bad(format!("{}: {e}", entry.name)))?;
                // deflate has no check of its own: damaged bytes can unpack to other values
                if crc32(&bytes) != entry.checksum {
                    return Err(bad(format!("{} does not have the checksum the archive says", entry.name)));
                }
                Region::whole(Source::Memory(bytes), &label)
            }
            method => return Err(bad(format!("{} is compressed with method {method}, not deflate", entry.name))),
        };
        arrays.insert(key.to_string(), load_npy_region(file)?);
    }
    Ok(arrays)
}

/// Unpacks a deflate stream of `size` bytes when unpacked.
#[cfg(feature = "npz-deflate")]
fn inflate(packed: &[u8], size: u64) -> std::result::Result<Vec<u8>, String> {
    let size = usize::try_from(size).map_err(|_| String::from("larger than this machine addresses"))?;
    let bytes = miniz_oxide::inflate::decompress_to_vec_with_limit(packed, size)
        .map_err(|e| format!("its compressed bytes are damaged ({e})"))?;
    match bytes.len() == size {
        true => Ok(bytes),
        false => Err(format!("it unpacks to {} bytes, not the {size} the archive says", bytes.len())),
    }
}

/// The CRC-32 of zip archives (polynomial 0xedb88320, reflected).
fn crc32(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0u32; 256];
        let mut n = 0;
        while n < 256 {
            let mut value = n as u32;
            let mut bit = 0;
            while bit < 8 {
                value = if value & 1 == 1 { 0xedb8_8320 ^ (value >> 1) } else { value >> 1 };
                bit += 1;
            }
            table[n] = value;
            n += 1;
        }
        table
    };
    !bytes.iter().fold(!0u32, |crc, &byte| TABLE[((crc ^ byte as u32) & 0xff) as usize] ^ (crc >> 8))
}

#[cfg(not(feature = "npz-deflate"))]
fn inflate(_packed: &[u8], _size: u64) -> std::result::Result<Vec<u8>, String> {
    Err(String::from("it is compressed (np.savez_compressed), which needs the `npz-deflate` cargo feature of mlx-rt"))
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
    let (array_map, text_map) = safetensors_maps(arrays, metadata)?;
    check(unsafe { sys::mlx_save_safetensors(file.as_ptr(), array_map.raw, text_map.raw) })
}

/// [`save_safetensors`] into memory: the bytes of the safetensors file of the arrays, which are
/// evaluated first, and the metadata, for sending or for [`load_safetensors_bytes`]. The bytes
/// are a copy: for a while the values are held twice.
///
/// The order of the arrays in the file is MLX's and not a function of their names: the same
/// arrays may give other bytes on another call, which hold the same file to a reader.
pub fn save_safetensors_bytes(arrays: &HashMap<String, Array>, metadata: &HashMap<String, String>) -> Result<Vec<u8>> {
    install_handler();
    let (array_map, text_map) = safetensors_maps(arrays, metadata)?;
    let writer = Writer::new()?;
    check(unsafe { sys::mlx_save_safetensors_writer(writer.raw, array_map.raw, text_map.raw) })?;
    Ok(writer.into_bytes())
}

/// The arrays and the metadata of a safetensors file as mlx-c's maps.
fn safetensors_maps(
    arrays: &HashMap<String, Array>,
    metadata: &HashMap<String, String>,
) -> Result<(ArrayMap, TextMap)> {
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
    Ok((array_map, text_map))
}

/// What MLX writes, kept in memory: the bytes so far and the position of the next write.
#[derive(Default)]
struct Sink {
    written: Mutex<(Vec<u8>, usize)>,
}

impl Sink {
    fn written(&self) -> MutexGuard<'_, (Vec<u8>, usize)> {
        // nothing panics while it is held
        self.written.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// A [`Sink`] as an mlx-c writer. mlx-c holds one reference to the sink and this handle another.
struct Writer {
    raw: sys::mlx_io_writer,
    sink: Arc<Sink>,
}

impl Writer {
    fn new() -> Result<Writer> {
        let table = sys::mlx_io_vtable {
            is_open: Some(writer_is_open),
            good: Some(writer_is_open),
            tell: Some(writer_tell),
            seek: Some(writer_seek),
            read: Some(writer_read),
            read_at_offset: Some(writer_read_at),
            write: Some(writer_write),
            label: Some(writer_label),
            free: Some(writer_free),
        };
        let sink = Arc::new(Sink::default());
        let shared = Arc::into_raw(sink.clone());
        let raw = unsafe { sys::mlx_io_writer_new(shared.cast_mut().cast(), table) };
        if raw.ctx.is_null() {
            // mlx-c made nothing that would free it
            drop(unsafe { Arc::from_raw(shared) });
            check(1)?;
            return Err(Error::new("MLX returned no writer"));
        }
        Ok(Writer { raw, sink })
    }

    /// What was written.
    fn into_bytes(self) -> Vec<u8> {
        std::mem::take(&mut self.sink.written().0)
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        unsafe { sys::mlx_io_writer_free(self.raw) };
    }
}

/// # Safety
/// For all of these: `sink` is the pointer [`Writer::new`] gave mlx-c, alive until
/// `writer_free`, and `data` points to `n` bytes.
unsafe extern "C" fn writer_is_open(_sink: *mut c_void) -> bool {
    true
}

unsafe extern "C" fn writer_tell(sink: *mut c_void) -> usize {
    (*sink.cast::<Sink>()).written().1
}

unsafe extern "C" fn writer_seek(sink: *mut c_void, offset: i64, whence: c_int) -> c_int {
    let mut written = (*sink.cast::<Sink>()).written();
    let from = match whence {
        0 => 0,
        1 => written.1 as i64,
        2 => written.0.len() as i64,
        _ => return -1,
    };
    match from.checked_add(offset).map(usize::try_from) {
        Some(Ok(to)) => {
            written.1 = to;
            0
        }
        _ => -1,
    }
}

unsafe extern "C" fn writer_read(_sink: *mut c_void, _data: *mut c_char, _n: usize) -> usize {
    0
}

unsafe extern "C" fn writer_read_at(_sink: *mut c_void, _data: *mut c_char, _n: usize, _offset: usize) -> usize {
    0
}

/// All `n` bytes at the position, over what is there and past its end, or none when there is no
/// memory for them: MLX takes anything less than `n` as a failure.
unsafe extern "C" fn writer_write(sink: *mut c_void, data: *const c_char, n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let mut written = (*sink.cast::<Sink>()).written();
    let (bytes, at) = &mut *written;
    let Some(end) = at.checked_add(n) else { return 0 };
    if end > bytes.len() {
        if bytes.try_reserve(end - bytes.len()).is_err() {
            return 0;
        }
        // a position past the end leaves zeros between
        bytes.resize((*at).max(bytes.len()), 0);
    }
    let data = std::slice::from_raw_parts(data.cast::<u8>(), n);
    let over = (bytes.len() - *at).min(n);
    bytes[*at..*at + over].copy_from_slice(&data[..over]);
    bytes.extend_from_slice(&data[over..]);
    *at = end;
    n
}

unsafe extern "C" fn writer_label(_sink: *mut c_void) -> *const c_char {
    c"memory".as_ptr()
}

unsafe extern "C" fn writer_free(sink: *mut c_void) {
    drop(Arc::from_raw(sink.cast::<Sink>().cast_const()));
}

/// Writes the arrays, evaluating them first, to a NumPy `.npz` file, for [`load_npz`], NumPy's
/// `np.load` and Python MLX's `mx.load`: a zip archive with one `.npy` file per array, named by
/// the array's name with `.npy` added, as `np.savez` and `mx.savez` write it.
///
/// The arrays are stored without compression, in the order of their names, each as
/// [`save_npy_bytes`] gives it, and the same arrays give the same bytes on every call: the
/// archive carries no time (its files are dated 1 January 1980, the first day the format has).
/// Archives and arrays past 4 GiB are written in the zip64 layout. One array's file at a time is
/// held in memory.
///
/// An existing file is replaced once the new one is complete (through a link, the file it
/// points to). The path has to end in `.npz`, as [`save_npy`]'s in `.npy`. A name longer than
/// 65531 bytes does not fit the format and is an error, and so is an empty name, which Python
/// MLX would read back as `.npy`.
pub fn save_npz(path: impl AsRef<Path>, arrays: &HashMap<String, Array>) -> Result<()> {
    save_npz_file(path.as_ref(), arrays, false)
}

/// [`save_npz`] into memory: the archive's bytes, for sending or for [`load_npz_bytes`].
pub fn save_npz_bytes(arrays: &HashMap<String, Array>) -> Result<Vec<u8>> {
    write_npz(Vec::new(), arrays, false, false)
}

/// [`save_npz`] with each array's file compressed (deflate), as `np.savez_compressed` and
/// `mx.savez_compressed` write it. It needs the `npz-deflate` cargo feature, and is an error
/// that says so without it.
pub fn save_npz_compressed(path: impl AsRef<Path>, arrays: &HashMap<String, Array>) -> Result<()> {
    save_npz_file(path.as_ref(), arrays, true)
}

/// [`save_npz_compressed`] into memory.
pub fn save_npz_compressed_bytes(arrays: &HashMap<String, Array>) -> Result<Vec<u8>> {
    write_npz(Vec::new(), arrays, true, false)
}

/// Writes the archive to a file beside `path` and puts it in `path`'s place when it is complete.
fn save_npz_file(path: &Path, arrays: &HashMap<String, Array>, compress: bool) -> Result<()> {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    if path.extension().is_none_or(|e| e != "npz") {
        return Err(Error::new(format!("{} does not end in .npz", path.display())));
    }
    let failed = |e: std::io::Error| Error::new(format!("{}: {e}", path.display()));
    // as MLX's own saves do: the file a link points to is replaced, not the link
    let path = &std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut beside = path.as_os_str().to_owned();
    beside.push(format!(".{}-{}.tmp", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed)));
    let beside = PathBuf::from(beside);
    let file = File::create(&beside).map_err(failed)?;
    let written = write_npz(std::io::BufWriter::new(file), arrays, compress, false)
        .and_then(|out| out.into_inner().map_err(|e| failed(e.into_error())))
        .and_then(|_| std::fs::rename(&beside, path).map_err(failed));
    if written.is_err() {
        let _ = std::fs::remove_file(&beside);
    }
    written
}

/// The largest value of a 32-bit field of a zip archive; it also stands for "in the zip64 field".
const ZIP_WIDE: u64 = 0xffff_ffff;

/// Writes the `.npz` archive of `arrays` to `out`. With `wide`, every size, place and count is
/// written the way archives past 4 GiB have them (zip64), whatever its value.
fn write_npz<W: std::io::Write>(mut out: W, arrays: &HashMap<String, Array>, compress: bool, wide: bool) -> Result<W> {
    install_handler();
    if compress && !cfg!(feature = "npz-deflate") {
        return Err(Error::new("writing a compressed .npz file needs the `npz-deflate` cargo feature of mlx-rt"));
    }
    let failed = |e: std::io::Error| Error::new(format!("writing a .npz file: {e}"));
    let mut names: Vec<&String> = arrays.keys().collect();
    names.sort();
    // where the next byte goes, and the archive's directory, written after the files
    let (mut at, mut directory, mut count) = (0u64, Vec::new(), 0u64);
    for name in names {
        let file = format!("{name}.npy");
        if name.is_empty() || file.len() > 0xffff {
            return Err(Error::new(format!(
                "the name of an array is {} bytes long, where a .npz file holds names of 1 to 65531 bytes",
                name.len()
            )));
        }
        let plain = save_npy_bytes(&arrays[name])?;
        let (checksum, size) = (crc32(&plain), plain.len() as u64);
        let stored = if compress { deflate(&plain) } else { plain };
        let packed = stored.len() as u64;
        // a name outside ASCII is marked as UTF-8
        let flags: u16 = if file.is_ascii() { 0 } else { 0x0800 };
        let method: u16 = if compress { 8 } else { 0 };
        let narrow = |value: u64, wide: bool| if wide { ZIP_WIDE as u32 } else { value as u32 };
        // method, time (midnight), date (1 January 1980), checksum
        let mut common = Vec::with_capacity(12);
        common.extend_from_slice(&method.to_le_bytes());
        common.extend_from_slice(&[0, 0, 0x21, 0]);
        common.extend_from_slice(&checksum.to_le_bytes());

        // the file's own header: its sizes in the zip64 field when either does not fit
        let wide_sizes = wide || size >= ZIP_WIDE || packed >= ZIP_WIDE;
        let extra: Vec<u8> = match wide_sizes {
            true => [&[1u8, 0, 16, 0][..], &size.to_le_bytes(), &packed.to_le_bytes()].concat(),
            false => Vec::new(),
        };
        let needed: u16 = if wide_sizes { 45 } else { 20 };
        let mut header = vec![0x50, 0x4b, 0x03, 0x04];
        header.extend_from_slice(&needed.to_le_bytes());
        header.extend_from_slice(&flags.to_le_bytes());
        header.extend_from_slice(&common);
        header.extend_from_slice(&narrow(packed, wide_sizes).to_le_bytes());
        header.extend_from_slice(&narrow(size, wide_sizes).to_le_bytes());
        header.extend_from_slice(&(file.len() as u16).to_le_bytes());
        header.extend_from_slice(&(extra.len() as u16).to_le_bytes());
        header.extend_from_slice(file.as_bytes());
        header.extend_from_slice(&extra);
        out.write_all(&header).map_err(failed)?;
        out.write_all(&stored).map_err(failed)?;

        // its entry in the directory: in the zip64 field, in this order, what does not fit
        let wide_place = wide || at >= ZIP_WIDE;
        let mut extra = Vec::new();
        for (value, wide) in [(size, wide_sizes), (packed, wide_sizes), (at, wide_place)] {
            if wide {
                extra.extend_from_slice(&value.to_le_bytes());
            }
        }
        if !extra.is_empty() {
            extra.splice(0..0, [1u8, 0, extra.len() as u8, 0]);
        }
        let needed: u16 = if wide_sizes || wide_place { 45 } else { 20 };
        // made by this version of the format on Unix, where the file's mode is kept
        directory.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02, needed as u8, 3]);
        directory.extend_from_slice(&needed.to_le_bytes());
        directory.extend_from_slice(&flags.to_le_bytes());
        directory.extend_from_slice(&common);
        directory.extend_from_slice(&narrow(packed, wide_sizes).to_le_bytes());
        directory.extend_from_slice(&narrow(size, wide_sizes).to_le_bytes());
        directory.extend_from_slice(&(file.len() as u16).to_le_bytes());
        directory.extend_from_slice(&(extra.len() as u16).to_le_bytes());
        // no comment, the first disk, no internal attributes
        directory.extend_from_slice(&[0; 6]);
        // a regular file that its owner writes and everyone reads
        directory.extend_from_slice(&(0o100644u32 << 16).to_le_bytes());
        directory.extend_from_slice(&narrow(at, wide_place).to_le_bytes());
        directory.extend_from_slice(file.as_bytes());
        directory.extend_from_slice(&extra);

        at += header.len() as u64 + packed;
        count += 1;
    }
    let (start, size) = (at, directory.len() as u64);
    out.write_all(&directory).map_err(failed)?;
    let mut end = Vec::new();
    let wide_end = wide || count >= 0xffff || size >= ZIP_WIDE || start >= ZIP_WIDE;
    if wide_end {
        // the zip64 end record, and the locator that says where it is
        end.extend_from_slice(&[0x50, 0x4b, 0x06, 0x06]);
        end.extend_from_slice(&44u64.to_le_bytes());
        end.extend_from_slice(&[45, 3, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        end.extend_from_slice(&count.to_le_bytes());
        end.extend_from_slice(&count.to_le_bytes());
        end.extend_from_slice(&size.to_le_bytes());
        end.extend_from_slice(&start.to_le_bytes());
        end.extend_from_slice(&[0x50, 0x4b, 0x06, 0x07, 0, 0, 0, 0]);
        end.extend_from_slice(&(start + size).to_le_bytes());
        end.extend_from_slice(&1u32.to_le_bytes());
    }
    // the end record: one disk, and what fits of the count, the directory's size and its place
    let few = if wide || count >= 0xffff { 0xffff } else { count as u16 };
    end.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0]);
    end.extend_from_slice(&few.to_le_bytes());
    end.extend_from_slice(&few.to_le_bytes());
    end.extend_from_slice(&(if wide { ZIP_WIDE } else { size.min(ZIP_WIDE) } as u32).to_le_bytes());
    end.extend_from_slice(&(if wide { ZIP_WIDE } else { start.min(ZIP_WIDE) } as u32).to_le_bytes());
    end.extend_from_slice(&[0, 0]);
    out.write_all(&end).map_err(failed)?;
    Ok(out)
}

/// A file's bytes as a deflate stream, at the level NumPy's `savez_compressed` uses.
#[cfg(feature = "npz-deflate")]
fn deflate(plain: &[u8]) -> Vec<u8> {
    miniz_oxide::deflate::compress_to_vec(plain, 6)
}

/// Not reached: [`write_npz`] refuses to compress without the feature.
#[cfg(not(feature = "npz-deflate"))]
fn deflate(plain: &[u8]) -> Vec<u8> {
    plain.to_vec()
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

pub(crate) fn c_path(path: &Path) -> Result<CString> {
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
pub(crate) struct ArrayMap {
    pub(crate) raw: sys::mlx_map_string_to_array,
}

impl ArrayMap {
    pub(crate) fn new() -> Self {
        ArrayMap { raw: unsafe { sys::mlx_map_string_to_array_new() } }
    }

    /// A map of `named`, with references of its own to the arrays. Of two entries with one name
    /// the later one is kept.
    pub(crate) fn of(named: &[(&str, &Array)]) -> Result<Self> {
        let map = ArrayMap::new();
        for (name, array) in named {
            let name = c_string(name)?;
            check(unsafe { sys::mlx_map_string_to_array_insert(map.raw, name.as_ptr(), array.raw) })?;
        }
        Ok(map)
    }

    /// Every entry, each array as a new handle that outlives the map.
    pub(crate) fn entries(&self) -> Result<HashMap<String, Array>> {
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

    /// The layout of archives past 4 GiB, which no test writes at its real size: forced, and
    /// read back. With `MLX_RT_WRITTEN_DIR` set the archive is left there for
    /// tools/read_written.py, which has Python read it.
    #[test]
    fn an_archive_in_the_zip64_layout_is_read_back() {
        let arrays = HashMap::from([
            ("a".to_string(), Array::from_f32(&[1.0, 2.0, 3.0], &[3]).unwrap()),
            ("b/c".to_string(), Array::from_slice(&[7i64, 8], &[2, 1]).unwrap()),
        ]);
        let wide = write_npz(Vec::new(), &arrays, false, true).unwrap();
        let narrow = write_npz(Vec::new(), &arrays, false, false).unwrap();
        // per file 20 bytes more in its header and 28 in the directory, and the 76 of the zip64
        // end record and its locator
        assert_eq!(wide.len(), narrow.len() + 2 * (20 + 28) + 76);
        if let Some(dir) = std::env::var_os("MLX_RT_WRITTEN_DIR") {
            std::fs::write(Path::new(&dir).join("zip64.npz"), &wide).unwrap();
        }
        for archive in [wide, narrow] {
            let back = load_npz_bytes(archive).unwrap();
            assert_eq!(back.len(), 2);
            assert_eq!(back["a"].to_vec_f32().unwrap(), vec![1.0, 2.0, 3.0]);
            assert_eq!((back["b/c"].shape(), back["b/c"].to_vec::<i64>().unwrap()), (vec![2, 1], vec![7, 8]));
        }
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
