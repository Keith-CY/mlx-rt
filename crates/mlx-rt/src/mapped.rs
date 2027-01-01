//! Rows of stored arrays computed with where they lie in a file: each row that is asked for is
//! mapped, and each of its pieces becomes an array over its pages, without a copy
//! ([`Array::from_external`]). Nothing of a row is in memory before the row is used, and what is
//! in memory then is the system's copy of the file, not memory of the process.
//!
//! A row is one buffer of the device, and its pieces are arrays over parts of that buffer: the
//! device takes and lets go of a buffer at about the same cost whatever its size, and a row's
//! pieces are used together. Using one piece of a row therefore brings in the whole row.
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
//!
//! # Rows that are not in the file cache
//!
//! A row whose pages the system does not have in memory is read from the disk when it is first
//! touched. What a pool does about such rows is [`MappedReading`], set by
//! [`MappedPool::set_reading`]; what it found is [`MappedPool::reads`].
mod reads;

use std::cell::{OnceCell, RefCell};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

pub use self::reads::{MappedReadWith, MappedReading, MappedReads};
use self::reads::{Readers, Records, Request};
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
    /// Shared with the threads that read ([`MappedReading::threads`])
    file: Arc<File>,
    /// Where the first row starts
    first: usize,
    record: usize,
    rows: usize,
    pieces: Vec<Piece>,
    /// The arrays of each row in use, and when it was last used
    live: Vec<Option<(Rc<[Array]>, u64)>>,
    /// The bytes of each row in use that the device took as one buffer
    whole: Vec<Option<Array>>,
    /// The rows [`MappedRows::bring`] looked up that have not been taken into use since
    brought: Vec<bool>,
    /// When each row was last found in the file cache or read into it ([`reads::Recent`])
    seen: Arc<[AtomicU32]>,
    /// The bytes read for each row ahead of its use that nothing has used yet
    fetched: Arc<[AtomicU32]>,
}

impl Table {
    fn records(&self) -> Records<'_> {
        Records { file: &self.file, first: self.first as u64, record: self.record, recent: None }
    }

    /// [`Table::records`] for rows being taken into use, on the clock that began at `epoch`:
    /// those found in the file cache a moment ago are not looked up again.
    fn records_at(&self, epoch: std::time::Instant) -> Records<'_> {
        let recent = reads::Recent { seen: &self.seen, now: reads::clock(epoch), fetched: &self.fetched };
        Records { recent: Some(recent), ..self.records() }
    }
}

/// An error of looking rows up in the file cache.
fn not_looked(error: std::io::Error) -> Error {
    Error::new(format!("rows not looked up in the file cache: {error}"))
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
    /// MLX copied a row given to it whole: the rows after it are given piece by piece
    pieces_alone: AtomicBool,
    mapped: AtomicU64,
    checked: AtomicU64,
    cached: AtomicU64,
    pages_missing: AtomicU64,
    check_micros: AtomicU64,
    requests: AtomicU64,
    bytes_read: AtomicU64,
    read_micros: AtomicU64,
    ahead: AtomicU64,
    ahead_bytes: AtomicU64,
    late: AtomicU64,
    recent: AtomicU64,
    ahead_read: AtomicU64,
    ahead_used: AtomicU64,
    ahead_used_bytes: AtomicU64,
    in_use: AtomicU64,
    in_use_missing: AtomicU64,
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
    /// The slots made of the tables' rows ([`MappedRows::slots`])
    slots: Vec<Weak<RefCell<SlotState>>>,
    reading: MappedReading,
    /// The threads that read, once there was something for them to read
    readers: OnceCell<Readers>,
    /// When the clock began by which rows were last found in the file cache
    epoch: std::time::Instant,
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

    /// What the pool found of its rows in the file cache ([`MappedPool::reads`]).
    pub fn reads(&self) -> MappedReads {
        let count = |n: &AtomicU64| n.load(Ordering::Relaxed);
        let s = &self.0;
        MappedReads {
            checked: count(&s.checked),
            cached: count(&s.cached),
            pages_missing: count(&s.pages_missing),
            check_micros: count(&s.check_micros),
            requests: count(&s.requests),
            bytes_read: count(&s.bytes_read),
            read_micros: count(&s.read_micros),
            ahead: count(&s.ahead),
            ahead_bytes: count(&s.ahead_bytes),
            late: count(&s.late),
            recent: count(&s.recent),
            ahead_read: count(&s.ahead_read),
            ahead_used: count(&s.ahead_used),
            ahead_used_bytes: count(&s.ahead_used_bytes),
            in_use: count(&s.in_use),
            in_use_missing: count(&s.in_use_missing),
        }
    }
}

impl MappedPool {
    /// A pool whose rows in use are let go past `limit` bytes, the least recently used first.
    /// The rows of one computation all stay mapped until it is evaluated, whatever the limit.
    pub fn new(limit: u64) -> MappedPool {
        let state = State {
            tables: Vec::new(),
            order: BTreeMap::new(),
            clock: 0,
            limit,
            held: 0,
            slots: Vec::new(),
            reading: MappedReading::default(),
            readers: OnceCell::new(),
            epoch: std::time::Instant::now(),
        };
        MappedPool { state: Rc::new(RefCell::new(state)), shared: Arc::default() }
    }

    /// The bytes of rows in use past which the rows used least recently are let go.
    pub fn limit(&self) -> u64 {
        self.state.borrow().limit
    }

    /// Sets the limit; the rows in use beyond it are let go when a row is next taken into use.
    pub fn set_limit(&self, limit: u64) {
        self.state.borrow_mut().limit = limit;
    }

    /// Sets what the pool does about the rows that are not in the system's file cache when
    /// they are taken into use. What is computed from the rows is the same whatever is set.
    pub fn set_reading(&self, reading: MappedReading) {
        let mut state = self.state.borrow_mut();
        if state.reading != reading {
            state.reading = reading;
            // the threads that read are started again, as many as are asked for now, when
            // they are next needed
            state.readers = OnceCell::new();
        }
    }

    pub fn reading(&self) -> MappedReading {
        self.state.borrow().reading
    }

    /// What the pool found of the rows it took into use, where [`MappedReading`] has it look.
    pub fn reads(&self) -> MappedReads {
        self.watch().reads()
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
        let (file, brought) = (Arc::new(file), vec![false; rows]);
        let seen = (0..rows).map(|_| AtomicU32::new(0)).collect();
        let fetched = (0..rows).map(|_| AtomicU32::new(0)).collect();
        let whole = vec![None; rows];
        state.tables.push(Table { file, first, record: at, rows, pieces, live, whole, brought, seen, fetched });
        Ok(MappedRows { pool: self.clone(), table: state.tables.len() - 1 })
    }

    /// Gives up the slots every table of the pool filled past what it keeps
    /// ([`MappedRows::slots`]), once what was computed from them has been: for a caller that
    /// goes on without slots, where no next call on slots would give them up.
    pub fn trim_slots(&self) -> Result<()> {
        self.trim_slots_but(None)
    }

    /// [`MappedPool::trim_slots`], but for the slots `but`.
    fn trim_slots_but(&self, but: Option<&Rc<RefCell<SlotState>>>) -> Result<()> {
        let all: Vec<Rc<RefCell<SlotState>>> = {
            let mut pool = self.state.borrow_mut();
            pool.slots.retain(|slots| slots.strong_count() > 0);
            pool.slots.iter().filter_map(|slots| slots.upgrade()).collect()
        };
        for slots in all {
            if but.is_some_and(|but| Rc::ptr_eq(but, &slots)) {
                continue;
            }
            let mut slots = slots.borrow_mut();
            if slots.held.len() > slots.keep {
                slots.settle()?;
                let record = self.state.borrow().tables[slots.table].record;
                let before = slots.held.len();
                let keep = slots.keep;
                slots.shorten(keep)?;
                self.shared.mapped.fetch_sub(((before - keep) * record) as u64, Ordering::Relaxed);
                self.shared.let_go.fetch_add((before - keep) as u64, Ordering::Relaxed);
            }
        }
        Ok(())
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
        let mut let_go_whole = Vec::new();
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
            // a row not looked up with others is looked up alone
            if state.reading.looks() && !std::mem::take(&mut table.brought[row]) {
                let (reading, readers) = (&state.reading, &state.readers);
                let records = table.records_at(state.epoch);
                reads::bring(reading, records, &[row], shared, readers, false).map_err(not_looked)?;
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
            // the row is one buffer of the device and its pieces are parts of it: a buffer costs
            // the device about as much to take and to let go whatever its size, so one a row is
            // cheaper than one a piece. Where MLX copies memory in place of taking it, the
            // pieces are given to it one by one as they were, each copied alone.
            if !shared.pieces_alone.load(Ordering::Relaxed) && record <= i32::MAX as usize {
                let held = mapping.clone();
                // SAFETY: as for the pieces below
                let (whole, copied) = unsafe {
                    Array::from_external(base as *mut u8, record, &[record as i32], Dtype::Uint8, move || drop(held))?
                };
                match copied {
                    true => shared.pieces_alone.store(true, Ordering::Relaxed),
                    false => {
                        for piece in &table.pieces {
                            arrays.push(whole.part(piece.at, &piece.shape, piece.dtype)?);
                        }
                        table.whole[row] = Some(whole);
                    }
                }
            }
            for piece in table.pieces.iter().skip(arrays.len()) {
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
                    let_go_whole.push(state.tables[t].whole[r].take());
                }
            }
            arrays
        };
        shared.let_go.fetch_add(let_go.len() as u64, Ordering::Relaxed);
        if shared.lookups.load(Ordering::Relaxed) % 8192 == 0 && logged() {
            eprintln!("mapped rows: {:?}", self.pool.used());
        }
        // outside the borrow: dropping an array may call its release at once
        drop((let_go, let_go_whole));
        Ok(arrays)
    }

    /// The bytes of row `row` as one array of uint8, for a kernel that reads several pieces of
    /// several rows in one call: where the row is in use ([`MappedRows::row`], which is what
    /// counts it as used) and the device took its memory as one buffer. The pieces start at
    /// [`MappedRows::places`] in it. `None` for a row that is not in use, and where MLX copies
    /// the memory it is given.
    pub fn bytes(&self, row: usize) -> Option<Array> {
        self.pool.state.borrow().tables[self.table].whole.get(row).cloned().flatten()
    }

    /// Where each piece starts in the bytes of a row, in the order of [`MappedRows::names`].
    pub fn places(&self) -> Vec<usize> {
        self.pool.state.borrow().tables[self.table].pieces.iter().map(|piece| piece.at).collect()
    }

    /// How many of `rows` have every page in the system's file cache now, each row counted
    /// once. Nothing is read, and nothing is added to [`MappedPool::reads`].
    pub fn cached(&self, rows: &[u32]) -> Result<usize> {
        let state = self.pool.state.borrow();
        let table = &state.tables[self.table];
        let mut asked: Vec<usize> = rows.iter().map(|&row| row as usize).collect();
        asked.sort_unstable();
        asked.dedup();
        if let Some(&row) = asked.last().filter(|&&row| row >= table.rows) {
            return Err(Error::new(format!("row {row} of {}", table.rows)));
        }
        let looked = reads::look(table.records(), &asked, &Shared::default()).map_err(not_looked)?;
        Ok(asked.len() - looked.rows.len())
    }

    /// Does for those of `rows` that are not in use what [`MappedReading`] has done for a row
    /// taken into use, for all of them at once: what [`MappedRows::row`] then does one row at
    /// a time is done here for the rows of a pass together. With [`MappedReading::in_use`]
    /// the rows that are in use are looked up and read with them. Returns how many of the
    /// rows looked up lacked pages in the file cache; 0 with nothing set.
    pub fn bring(&self, rows: &[u32]) -> Result<usize> {
        Ok(self.brought(rows, false)?.missing.len())
    }

    /// [`MappedRows::bring`] without waiting for what is read: the rows that lacked pages are
    /// read on the pool's threads from here on, and [`MappedBringing::wait`] returns when they
    /// have been. Between the two, a caller computes from the rows that lacked nothing.
    pub fn begin(&self, rows: &[u32]) -> Result<MappedBringing> {
        self.brought(rows, true)
    }

    /// Asks for `rows` ahead of their use: those that are not in use are looked up in the
    /// file cache and read into it where they lack pages, on the pool's threads
    /// ([`MappedReading::threads`], at least one) when those have nothing to read for rows
    /// being taken into use. Returns at once. Rows no thread got to within `within` are
    /// dropped, to be read when they are used, if they are. Nothing is mapped and nothing is
    /// taken into use: what is computed later is the same with this and without it.
    pub fn ahead(&self, rows: &[u32], within: std::time::Duration) -> Result<()> {
        let state = self.pool.state.borrow();
        let table = &state.tables[self.table];
        let mut asked: Vec<usize> = rows.iter().map(|&row| row as usize).collect();
        asked.sort_unstable();
        asked.dedup();
        if let Some(&row) = asked.last().filter(|&&row| row >= table.rows) {
            return Err(Error::new(format!("row {row} of {}", table.rows)));
        }
        asked.retain(|&row| table.live[row].is_none());
        if asked.is_empty() {
            return Ok(());
        }
        let by = std::time::Instant::now() + within;
        let (records, shared) = (table.records_at(state.epoch), &self.pool.shared);
        reads::ahead(&state.readers, state.reading.threads, records, &asked, by, shared, state.epoch)
            .map_err(|e| Error::new(format!("rows not asked for ahead: {e}")))
    }

    fn brought(&self, rows: &[u32], later: bool) -> Result<MappedBringing> {
        let mut guard = self.pool.state.borrow_mut();
        let state = &mut *guard;
        let mut bringing = MappedBringing { missing: Vec::new(), begun: None, shared: self.pool.shared.clone() };
        if !state.reading.looks() {
            return Ok(bringing);
        }
        let table = &mut state.tables[self.table];
        // the rows in use are looked up too where they are read like the others: the system
        // may have given up the pages of a row that stays in use
        let in_use = state.reading.reads_in_use();
        let mut asked = Vec::with_capacity(rows.len());
        let mut held = 0u64;
        for &row in rows {
            let row = row as usize;
            if row >= table.rows {
                return Err(Error::new(format!("row {row} of {}", table.rows)));
            }
            match table.live[row].is_some() {
                true if in_use => {
                    held += 1;
                    asked.push(row);
                }
                false if !table.brought[row] => {
                    table.brought[row] = true;
                    asked.push(row);
                }
                _ => {}
            }
        }
        if asked.is_empty() {
            return Ok(bringing);
        }
        let (reading, shared) = (&state.reading, &self.pool.shared);
        let records = table.records_at(state.epoch);
        let (looked, begun) =
            reads::bring(reading, records, &asked, shared, &state.readers, later).map_err(not_looked)?;
        if held > 0 {
            let lacking = looked.rows.iter().filter(|&&row| table.live[row].is_some()).count();
            shared.in_use.fetch_add(held, Ordering::Relaxed);
            shared.in_use_missing.fetch_add(lacking as u64, Ordering::Relaxed);
        }
        bringing.missing = looked.rows.iter().map(|&row| row as u32).collect();
        bringing.begun = begun;
        Ok(bringing)
    }
}

/// Rows being read into the file cache ([`MappedRows::begin`]).
pub struct MappedBringing {
    /// The rows that lacked pages in the file cache, in order
    pub missing: Vec<u32>,
    begun: Option<Arc<reads::Batch>>,
    shared: Arc<Shared>,
}

impl MappedBringing {
    /// Waits until the rows have been read; at once where none is being read.
    pub fn wait(self) -> Result<()> {
        let Some(begun) = self.begun else { return Ok(()) };
        let at = std::time::Instant::now();
        let read = begun.wait();
        self.shared.read_micros.fetch_add(at.elapsed().as_micros() as u64, Ordering::Relaxed);
        read.map_err(not_looked)
    }
}

const PROT_NONE: i32 = 0;
const PROT_WRITE: i32 = 2;
const MAP_PRIVATE: i32 = 2;
const MAP_FIXED: i32 = 0x10;
const MAP_ANON: i32 = 0x1000;

/// The memory the slots of one piece are in: reserved for every row of the file, so that a
/// stack of any number of slots is one stretch of it. Given back when the last array over it
/// is gone.
struct Region {
    base: usize,
    len: usize,
}

impl Drop for Region {
    fn drop(&mut self) {
        unsafe { munmap(self.base as *mut c_void, self.len) };
    }
}

/// A row in a slot, and when it was last asked for.
#[derive(Clone, Copy)]
struct Held {
    row: usize,
    used: u64,
}

struct SlotState {
    table: usize,
    /// How many slots stay filled between calls
    keep: usize,
    /// Whether a slot is the file's pages (every piece fills whole pages) or a copy of them
    lying: bool,
    /// Of each piece: its memory, and the bytes from one slot to the next
    regions: Vec<(Arc<Region>, usize)>,
    /// The slot of each row, or `u32::MAX`
    slot_of: Vec<u32>,
    /// The rows in the slots `0..held.len()`
    held: Vec<Held>,
    /// The stacks over the filled slots, until the slots change
    arrays: Option<Rc<[Array]>>,
    /// Results computed from the stacks that may not have been evaluated yet
    readers: Vec<Array>,
    clock: u64,
}

/// Rows of a file of a [`MappedPool`] in the slots of stacks: each piece of the rows is one
/// array `[slots, ..]`, and a computation picks rows by their slots, as it would pick them from
/// the whole stack in memory. See [`MappedRows::slots`].
#[derive(Clone)]
pub struct MappedSlots {
    pool: MappedPool,
    state: Rc<RefCell<SlotState>>,
}

/// Rows placed in slots ([`MappedSlots::place`]).
pub struct Placed {
    /// The slot of each row asked for, in the order asked
    pub slots: Vec<u32>,
    /// The stacks, a piece each in the order of the file's pieces: `[filled slots, ..]`
    pub stacks: Rc<[Array]>,
}

impl MappedRows {
    /// The rows in slots of stacks, of which `keep` stay filled between calls (no more than
    /// the file has rows; with none, the slots are filled for a call and given up after it).
    ///
    /// Where every piece of a row fills whole pages, a slot is the pages of the file, mapped
    /// where the stack has the slot: nothing is copied, and what is in memory is the system's
    /// copy of the file. Otherwise, or with `copied`, a slot is memory of the process the row
    /// is read into.
    ///
    /// A call that asks for more rows than `keep` has its stacks as long as it needs; the slots
    /// past `keep` are given up at the next call on any slots of the pool, or by
    /// [`MappedPool::trim_slots`].
    pub fn slots(&self, keep: usize, copied: bool) -> Result<MappedSlots> {
        let page = page_size();
        let mut pool = self.pool.state.borrow_mut();
        let table = &pool.tables[self.table];
        let exact = |piece: &Piece| piece.shape.iter().map(|&n| n as usize).product::<usize>() * piece.dtype.size();
        let lying = !copied && table.pieces.iter().all(|piece| exact(piece) == piece.padded);
        let mut regions = Vec::new();
        for piece in &table.pieces {
            let stride = if lying { piece.padded } else { exact(piece) };
            let len = (stride * table.rows).next_multiple_of(page);
            let (prot, what) = if lying { (PROT_NONE, "reserved") } else { (PROT_READ | PROT_WRITE, "allocated") };
            let base = unsafe { mmap(std::ptr::null_mut(), len, prot, MAP_PRIVATE | MAP_ANON, -1, 0) };
            if base as isize == -1 {
                return Err(Error::new(format!("slots not {what}: {}", std::io::Error::last_os_error())));
            }
            regions.push((Arc::new(Region { base: base as usize, len }), stride));
        }
        let state = Rc::new(RefCell::new(SlotState {
            table: self.table,
            keep: keep.min(table.rows),
            lying,
            regions,
            slot_of: vec![u32::MAX; table.rows],
            held: Vec::new(),
            arrays: None,
            readers: Vec::new(),
            clock: 0,
        }));
        pool.slots.push(Rc::downgrade(&state));
        Ok(MappedSlots { pool: self.pool.clone(), state })
    }
}

impl SlotState {
    /// Waits for everything computed from the stacks: after it the slots may change.
    fn settle(&mut self) -> Result<()> {
        let readers = std::mem::take(&mut self.readers);
        if !readers.is_empty() {
            crate::eval_all(&readers.iter().collect::<Vec<_>>())?;
        }
        Ok(())
    }

    /// Puts `row` of `table` in `slot`. With `later`, a row that is copied into its slot is not
    /// read here: the requests that read it are added to `later`.
    fn fill(&mut self, table: &Table, slot: usize, row: usize, mut later: Option<&mut Vec<Request>>) -> Result<()> {
        let start = table.first + row * table.record;
        for (piece, (region, stride)) in table.pieces.iter().zip(&self.regions) {
            let at = region.base + slot * stride;
            if self.lying {
                let offset = (start + piece.at) as i64;
                let flags = MAP_SHARED | MAP_FIXED;
                let got = unsafe { mmap(at as *mut c_void, *stride, PROT_READ, flags, table.file.as_raw_fd(), offset) };
                if got as isize == -1 {
                    return Err(Error::new(format!("row {row} not mapped: {}", std::io::Error::last_os_error())));
                }
            } else if let Some(later) = later.as_deref_mut() {
                // the slot is `stride` bytes of the region, which nothing reads until the
                // requests are done
                let (file, offset) = (table.file.clone(), (start + piece.at) as u64);
                later.push(Request { file, offset, len: *stride, with: MappedReadWith::Read, into: at });
            } else {
                // SAFETY: the slot is `stride` bytes of the region, which nothing reads now
                let into = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, *stride) };
                let read = table.file.read_exact_at(into, (start + piece.at) as u64);
                read.map_err(|e| Error::new(format!("row {row} not read: {e}")))?;
            }
        }
        Ok(())
    }

    /// Gives up the slots from `keep` on. Only after [`SlotState::settle`].
    fn shorten(&mut self, keep: usize) -> Result<()> {
        if self.held.len() <= keep {
            return Ok(());
        }
        self.arrays = None;
        for held in self.held.drain(keep..) {
            self.slot_of[held.row] = u32::MAX;
        }
        for (region, stride) in &self.regions {
            let from = (keep * stride).next_multiple_of(page_size());
            let len = region.len - from;
            if len == 0 {
                continue;
            }
            let at = (region.base + from) as *mut c_void;
            // pages of the file are let go of, and memory of the process is given back, by new
            // pages of nothing in their place
            let prot = if self.lying { PROT_NONE } else { PROT_READ | PROT_WRITE };
            let got = unsafe { mmap(at, len, prot, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) };
            if got as isize == -1 {
                return Err(Error::new(format!("slots not given up: {}", std::io::Error::last_os_error())));
            }
        }
        Ok(())
    }
}

impl MappedSlots {
    /// How many slots stay filled between calls.
    pub fn keep(&self) -> usize {
        self.state.borrow().keep
    }

    /// Whether a slot is the pages of the file where they lie, and not a copy of them.
    pub fn lying(&self) -> bool {
        self.state.borrow().lying
    }

    /// The original row index currently held in each filled slot (`0..filled`), in slot order.
    pub fn held_rows(&self) -> Vec<u32> {
        self.state.borrow().held.iter().map(|held| held.row as u32).collect()
    }

    /// Puts every row of `rows` in a slot, the rows asked for least recently giving up theirs,
    /// and returns the slot of each and the stacks to pick them from. The stacks are good for
    /// computations built before the next call; a result computed from them is given to
    /// [`MappedSlots::read_by`], so that the slots change only once it has been computed.
    pub fn place(&self, rows: &[u32]) -> Result<Placed> {
        let shared = &self.pool.shared;
        shared.lookups.fetch_add(rows.len() as u64, Ordering::Relaxed);
        // slots another table took past what it keeps go first
        self.pool.trim_slots_but(Some(&self.state))?;
        let pool = self.pool.state.borrow();
        let mut guard = self.state.borrow_mut();
        let state = &mut *guard;
        let table = &pool.tables[state.table];
        state.clock += 1;
        let clock = state.clock;
        let mut wanted: Vec<usize> = Vec::new();
        // the rows found in slots, where a slot is the file's pages and such rows are read
        // like the others: the system may have given up the pages of a row that kept its slot
        let mut placed = (state.lying && pool.reading.reads_in_use()).then(Vec::new);
        for &row in rows {
            let row = row as usize;
            if row >= table.rows {
                return Err(Error::new(format!("row {row} of {}", table.rows)));
            }
            match state.slot_of[row] {
                u32::MAX => {
                    if !wanted.contains(&row) {
                        wanted.push(row);
                    }
                }
                slot => {
                    state.held[slot as usize].used = clock;
                    if let Some(placed) = &mut placed {
                        placed.push(row);
                    }
                }
            }
        }
        if let Some(placed) = placed.filter(|placed| !placed.is_empty()) {
            let records = table.records_at(pool.epoch);
            let (looked, _) =
                reads::bring(&pool.reading, records, &placed, shared, &pool.readers, false).map_err(not_looked)?;
            shared.in_use.fetch_add(placed.len() as u64, Ordering::Relaxed);
            shared.in_use_missing.fetch_add(looked.rows.len() as u64, Ordering::Relaxed);
        }
        let needed = state.held.iter().filter(|held| held.used == clock).count() + wanted.len();
        let most = needed.max(state.keep);
        if !wanted.is_empty() || state.held.len() > most {
            state.settle()?;
            state.arrays = None;
            let before = state.held.len();
            if before > most {
                // the rows of this call that were past what is kept are placed again
                for held in &state.held[most..] {
                    if held.used == clock && !wanted.contains(&held.row) {
                        wanted.push(held.row);
                    }
                }
                state.shorten(most)?;
                shared.mapped.fetch_sub(((before - most) * table.record) as u64, Ordering::Relaxed);
                shared.let_go.fetch_add((before - most) as u64, Ordering::Relaxed);
            }
            // the rows that lack pages in the file cache are read before any is mapped; rows
            // copied into their slots are read by the copying
            let reading = match state.lying {
                true => pool.reading,
                false => pool.reading.of_copies(),
            };
            if reading.looks() {
                let records = table.records_at(pool.epoch);
                reads::bring(&reading, records, &wanted, shared, &pool.readers, false).map_err(not_looked)?;
            }
            // with threads that read, the rows copied into slots are read side by side
            let mut copies = (!state.lying && reading.threads > 1).then(Vec::new);
            for row in wanted {
                let slot = if state.held.len() < most {
                    state.held.push(Held { row, used: clock });
                    shared.mapped.fetch_add(table.record as u64, Ordering::Relaxed);
                    state.held.len() - 1
                } else {
                    let oldest = state.held.iter().enumerate().filter(|(_, held)| held.used != clock);
                    let Some((slot, _)) = oldest.min_by_key(|(_, held)| held.used) else {
                        return Err(Error::new("more rows than slots"));
                    };
                    state.slot_of[state.held[slot].row] = u32::MAX;
                    state.held[slot] = Held { row, used: clock };
                    shared.let_go.fetch_add(1, Ordering::Relaxed);
                    slot
                };
                state.slot_of[row] = slot as u32;
                state.fill(table, slot, row, copies.as_mut())?;
                shared.opened.fetch_add(1, Ordering::Relaxed);
            }
            if let Some(copies) = copies {
                reads::run(reading.threads, copies, &pool.readers)
                    .map_err(|e| Error::new(format!("rows not read into their slots: {e}")))?;
            }
        }
        let stacks = match &state.arrays {
            Some(stacks) => stacks.clone(),
            None => {
                let filled = state.held.len();
                let mut stacks = Vec::with_capacity(table.pieces.len());
                for (piece, (region, stride)) in table.pieces.iter().zip(&state.regions) {
                    let held = region.clone();
                    let mut shape = vec![filled as i32];
                    shape.extend(&piece.shape);
                    let length = (filled * stride).next_multiple_of(page_size());
                    // SAFETY: the region lives until the last array over it is released, and
                    // its slots change only after what was computed from them
                    let (array, copied) = unsafe {
                        Array::from_external(region.base as *mut u8, length, &shape, piece.dtype, move || drop(held))?
                    };
                    if copied {
                        shared.copied.fetch_add(1, Ordering::Relaxed);
                    }
                    stacks.push(array);
                }
                let stacks: Rc<[Array]> = stacks.into();
                state.arrays = Some(stacks.clone());
                stacks
            }
        };
        let slots = rows.iter().map(|&row| state.slot_of[row as usize]).collect();
        Ok(Placed { slots, stacks })
    }

    /// Where the slots kept are as many as the file has rows: the stacks with every row in the
    /// slot of its own number, filled at the first call and never changed after it, so that a
    /// computation picks rows by their numbers and nothing is asked of the host. `None` where
    /// fewer slots are kept.
    pub fn whole(&self) -> Result<Option<Rc<[Array]>>> {
        let rows = {
            let state = self.state.borrow();
            if state.keep < state.slot_of.len() {
                return Ok(None);
            }
            if let (Some(stacks), true) = (&state.arrays, state.held.len() == state.slot_of.len()) {
                return Ok(Some(stacks.clone()));
            }
            state.slot_of.len() as u32
        };
        // slots are filled in the order the rows are asked for
        let placed = self.place(&(0..rows).collect::<Vec<u32>>())?;
        match placed.slots.iter().enumerate().all(|(row, &slot)| slot as usize == row) {
            true => Ok(Some(placed.stacks)),
            false => Ok(None),
        }
    }

    /// Says that `result` is computed from the stacks of the last [`MappedSlots::place`]: the
    /// slots do not change before it has been computed.
    pub fn read_by(&self, result: &Array) -> Result<()> {
        let mut state = self.state.borrow_mut();
        // slots that hold every row never change
        if state.keep >= state.slot_of.len() {
            return Ok(());
        }
        state.readers.push(result.clone());
        // not without end: results long computed are let go of
        if state.readers.len() >= 32 {
            state.settle()?;
        }
        Ok(())
    }
}
