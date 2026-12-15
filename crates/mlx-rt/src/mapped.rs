//! Rows of stored arrays computed with where they lie in a file: each row that is asked for is
//! mapped, and each of its pieces becomes an array over its pages, without a copy
//! ([`Array::from_external`]). Nothing of a row is in memory before the row is used, and what is
//! in memory then is the system's copy of the file, not memory of the process.
//!
//! For stacks too large to keep whole whose rows are used a few at a time, such as the experts
//! of a mixture of experts: a layer of Qwen4-35B-A3B has 256 experts and a token uses 8 of them.
//!
//! # One mapping per row
//!
//! Metal keeps the whole of a buffer in memory while a kernel uses any of it, so an array over a
//! whole stack would bring the whole stack in at its first use. An array over one row brings
//! in that row.
//!
//! # What stays mapped is the caller's choice
//!
//! The system does not take the pages of a mapped file back readily: measured on an Apple M6
//! with 32 GB, it compressed and swapped other processes' memory before it took one of them,
//! while it gave up the pages of files that nothing mapped at once. So the rows in use are
//! counted here, by a [`MappedPool`] that every table of a model shares, and past the pool's
//! limit the rows used least recently are let go: their arrays are dropped, and once the GPU
//! work that read them has completed they are unmapped. Their pages are then the system's file
//! cache like those of any file read: kept while memory is to spare, where a row used again
//! comes back without the disk, and given up when something else needs the memory.
//!
//! # The file
//!
//! The pieces of a row must start on page boundaries, which the arrays of a checkpoint do not.
//! [`StoredArrays::pack_rows`] writes the rows of arrays that have the same first axis to a file
//! of its own: a header, then row after row, each piece of a row padded to whole pages.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::table::{dtype_of, name_of};
use crate::{page_size, Array, Dtype, Error, Result, StoredArrays};

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}
const PROT_READ: i32 = 1;
const MAP_SHARED: i32 = 1;

const MAGIC: &[u8; 16] = b"mlx-rt rows 1\n\0\0";

impl StoredArrays {
    /// Writes the rows of the arrays of these names, which must have the same number of rows
    /// (their first axis), to `file` for [`MappedPool::open`]: row after row, the pieces of a
    /// row in the order of `names`, each padded to whole pages.
    pub fn pack_rows(&self, names: &[&str], file: impl AsRef<Path>) -> Result<()> {
        let page = page_size();
        let mut pieces = Vec::new();
        let mut rows = None;
        for name in names {
            let stored = self.get(name)?;
            let count = *stored.shape.first().ok_or_else(|| Error::new(format!("{name} is a scalar")))?;
            if *rows.get_or_insert(count) != count {
                return Err(Error::new(format!("{name} has {count} rows, and {} has {}", names[0], rows.unwrap_or(0))));
            }
            pieces.push(stored);
        }
        let rows = rows.ok_or_else(|| Error::new("rows of no arrays"))?;
        let described: Vec<serde_json::Value> = pieces
            .iter()
            .zip(names)
            .map(|(piece, name)| serde_json::json!({"name": name, "dtype": name_of(piece.dtype), "shape": piece.shape[1..]}))
            .collect();
        let header = serde_json::json!({"rows": rows, "page": page, "pieces": described}).to_string();
        let failed = |e: std::io::Error| Error::new(format!("writing {}: {e}", file.as_ref().display()));
        let mut out = BufWriter::with_capacity(8 << 20, File::create(&file).map_err(failed)?);
        let mut head = MAGIC.to_vec();
        head.extend((header.len() as u64).to_le_bytes());
        head.extend(header.as_bytes());
        head.resize(head.len().next_multiple_of(page), 0);
        out.write_all(&head).map_err(failed)?;
        let mut buffer = Vec::new();
        for row in 0..rows {
            for piece in &pieces {
                let size = piece.row_bytes() as usize;
                buffer.clear();
                buffer.resize(size.next_multiple_of(page), 0);
                let read = piece.source.file.read_exact_at(&mut buffer[..size], piece.start + row * size as u64);
                read.map_err(|e| Error::new(format!("reading {}: {e}", piece.source.path.display())))?;
                out.write_all(&buffer).map_err(failed)?;
            }
        }
        out.flush().map_err(failed)
    }
}

/// One piece of a row: its element type, the shape it has in a row, and where it starts in the
/// row's bytes.
struct Piece {
    name: String,
    dtype: Dtype,
    shape: Vec<i32>,
    at: usize,
    /// Its bytes, padded to whole pages
    padded: usize,
}

/// A file of rows.
struct Table {
    file: File,
    /// Where the first row starts
    first: usize,
    record: usize,
    rows: usize,
    pieces: Vec<Piece>,
    /// The arrays of each row in use, and when it was last used
    live: Vec<Option<(Rc<[Array]>, u64)>>,
}

/// One row, mapped: unmapped when the last of its arrays is released.
struct Mapping {
    base: usize,
    len: usize,
    shared: Arc<Shared>,
}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe { munmap(self.base as *mut c_void, self.len) };
        self.shared.mapped.fetch_sub(self.len as u64, Ordering::Relaxed);
    }
}

/// What has been counted, shared with the callbacks MLX calls when it lets go of a row's memory,
/// on whatever thread that is.
#[derive(Default)]
struct Shared {
    lookups: AtomicU64,
    opened: AtomicU64,
    let_go: AtomicU64,
    copied: AtomicU64,
    mapped: AtomicU64,
}

/// Whether the pool's counts are printed now and then (`MLX_RT_MAPPED_LOG` is set).
fn logged() -> bool {
    static LOGGED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LOGGED.get_or_init(|| std::env::var_os("MLX_RT_MAPPED_LOG").is_some())
}

struct State {
    tables: Vec<Table>,
    /// The rows in use by when they were last used: (table, row)
    order: BTreeMap<u64, (usize, usize)>,
    clock: u64,
    limit: u64,
    /// The bytes of the rows in use
    held: u64,
}

/// What the tables of a pool have done: rows asked for, of those the rows that were not in use
/// and were mapped, rows let go for the limit, pieces MLX copied in place of taking them as they
/// lie (none on Apple silicon unless Metal refuses the memory), and the bytes mapped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MappedUse {
    pub lookups: u64,
    pub opened: u64,
    pub let_go: u64,
    pub copied: u64,
    pub bytes_mapped: u64,
}

/// See the [module](self). A pool and its tables stay on the thread that made them, as arrays do.
#[derive(Clone)]
pub struct MappedPool {
    state: Rc<RefCell<State>>,
    shared: Arc<Shared>,
}

/// The rows of one file of a [`MappedPool`].
#[derive(Clone)]
pub struct MappedRows {
    pool: MappedPool,
    table: usize,
}

/// A handle to a pool's counts, for any thread.
#[derive(Clone)]
pub struct MappedWatch(Arc<Shared>);

impl MappedWatch {
    pub fn get(&self) -> MappedUse {
        let count = |n: &AtomicU64| n.load(Ordering::Relaxed);
        let s = &self.0;
        MappedUse {
            lookups: count(&s.lookups),
            opened: count(&s.opened),
            let_go: count(&s.let_go),
            copied: count(&s.copied),
            bytes_mapped: count(&s.mapped),
        }
    }
}

impl MappedPool {
    /// A pool whose rows in use are let go past `limit` bytes, the least recently used first.
    /// The rows of one computation all stay mapped until it is evaluated, whatever the limit.
    pub fn new(limit: u64) -> MappedPool {
        let state = State { tables: Vec::new(), order: BTreeMap::new(), clock: 0, limit, held: 0 };
        MappedPool { state: Rc::new(RefCell::new(state)), shared: Arc::default() }
    }

    pub fn watch(&self) -> MappedWatch {
        MappedWatch(self.shared.clone())
    }

    pub fn used(&self) -> MappedUse {
        self.watch().get()
    }

    /// Opens a file that [`StoredArrays::pack_rows`] wrote. Nothing of it is read but its header.
    pub fn open(&self, path: impl AsRef<Path>) -> Result<MappedRows> {
        let path = path.as_ref();
        let wrong = |what: String| Error::new(format!("{}: {what}", path.display()));
        let mut file = File::open(path).map_err(|e| wrong(e.to_string()))?;
        let mut start = [0u8; 24];
        file.read_exact(&mut start).map_err(|e| wrong(e.to_string()))?;
        if &start[..16] != MAGIC {
            return Err(wrong("not a file of rows".into()));
        }
        let length = u64::from_le_bytes(start[16..].try_into().unwrap_or_default()) as usize;
        let mut text = vec![0u8; length];
        file.read_exact(&mut text).map_err(|e| wrong(e.to_string()))?;
        let header: serde_json::Value = serde_json::from_slice(&text).map_err(|e| wrong(e.to_string()))?;
        let page = page_size();
        if header["page"].as_u64() != Some(page as u64) {
            return Err(wrong(format!("written for pages of {}, and this system's are {page}", header["page"])));
        }
        let rows = header["rows"].as_u64().ok_or_else(|| wrong("no rows".into()))? as usize;
        let mut pieces = Vec::new();
        let mut at = 0;
        for piece in header["pieces"].as_array().ok_or_else(|| wrong("no pieces".into()))? {
            let dtype =
                piece["dtype"].as_str().and_then(dtype_of).ok_or_else(|| wrong("a piece's element type".into()))?;
            let shape: Option<Vec<i32>> =
                piece["shape"].as_array().and_then(|s| s.iter().map(|n| n.as_i64().map(|n| n as i32)).collect());
            let shape = shape.ok_or_else(|| wrong("a piece's shape".into()))?;
            let bytes = shape.iter().map(|&n| n as usize).product::<usize>() * dtype.size();
            let padded = bytes.next_multiple_of(page);
            pieces.push(Piece {
                name: piece["name"].as_str().unwrap_or_default().to_string(),
                dtype,
                shape,
                at,
                padded,
            });
            at += padded;
        }
        let first = (24 + length).next_multiple_of(page);
        let len = file.metadata().map_err(|e| wrong(e.to_string()))?.len() as usize;
        if rows == 0 || at == 0 || len != first + rows * at {
            return Err(wrong(format!("{len} bytes, and its header describes {}", first + rows * at)));
        }
        let mut state = self.state.borrow_mut();
        let live = (0..rows).map(|_| None).collect();
        state.tables.push(Table { file, first, record: at, rows, pieces, live });
        Ok(MappedRows { pool: self.clone(), table: state.tables.len() - 1 })
    }
}

impl MappedRows {
    pub fn rows(&self) -> usize {
        self.pool.state.borrow().tables[self.table].rows
    }

    /// The bytes of one row, each piece padded to whole pages.
    pub fn row_bytes(&self) -> usize {
        self.pool.state.borrow().tables[self.table].record
    }

    /// The names the pieces of a row were written under, in their order.
    pub fn names(&self) -> Vec<String> {
        self.pool.state.borrow().tables[self.table].pieces.iter().map(|piece| piece.name.clone()).collect()
    }

    /// The pieces of row `row`, each an array over its pages of the file. The row counts as in
    /// use from here until the pool lets it go for rows used later.
    pub fn row(&self, row: usize) -> Result<Rc<[Array]>> {
        let shared = &self.pool.shared;
        shared.lookups.fetch_add(1, Ordering::Relaxed);
        let mut let_go = Vec::new();
        let arrays = {
            let mut guard = self.pool.state.borrow_mut();
            let state = &mut *guard;
            state.clock += 1;
            let clock = state.clock;
            let table = &mut state.tables[self.table];
            if row >= table.rows {
                return Err(Error::new(format!("row {row} of {}", table.rows)));
            }
            if let Some((arrays, used)) = &mut table.live[row] {
                state.order.remove(used);
                *used = clock;
                state.order.insert(clock, (self.table, row));
                return Ok(arrays.clone());
            }
            let record = table.record;
            let offset = (table.first + row * record) as i64;
            let base =
                unsafe { mmap(std::ptr::null_mut(), record, PROT_READ, MAP_SHARED, table.file.as_raw_fd(), offset) };
            if base as isize == -1 {
                return Err(Error::new(format!("row {row} not mapped: {}", std::io::Error::last_os_error())));
            }
            shared.mapped.fetch_add(record as u64, Ordering::Relaxed);
            let mapping = Arc::new(Mapping { base: base as usize, len: record, shared: shared.clone() });
            let mut arrays = Vec::with_capacity(table.pieces.len());
            for piece in &table.pieces {
                let held = mapping.clone();
                let at = (mapping.base + piece.at) as *mut u8;
                // SAFETY: the pages stay mapped until the last of the row's arrays is released,
                // and are of a file nothing writes
                let (array, copied) =
                    unsafe { Array::from_external(at, piece.padded, &piece.shape, piece.dtype, move || drop(held))? };
                if copied {
                    shared.copied.fetch_add(1, Ordering::Relaxed);
                }
                arrays.push(array);
            }
            let arrays: Rc<[Array]> = arrays.into();
            table.live[row] = Some((arrays.clone(), clock));
            state.order.insert(clock, (self.table, row));
            shared.opened.fetch_add(1, Ordering::Relaxed);
            state.held += record as u64;
            // past the limit, the rows used least recently go; never the one just taken
            while state.held > state.limit {
                let Some((&oldest, &(t, r))) = state.order.iter().next() else { break };
                if oldest == clock {
                    break;
                }
                state.order.remove(&oldest);
                if let Some((gone, _)) = state.tables[t].live[r].take() {
                    state.held -= state.tables[t].record as u64;
                    let_go.push(gone);
                }
            }
            arrays
        };
        shared.let_go.fetch_add(let_go.len() as u64, Ordering::Relaxed);
        if shared.lookups.load(Ordering::Relaxed) % 8192 == 0 && logged() {
            eprintln!("mapped rows: {:?}", self.pool.used());
        }
        // outside the borrow: dropping an array may call its release at once
        drop(let_go);
        Ok(arrays)
    }
}
