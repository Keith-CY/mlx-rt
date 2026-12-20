//! Where the rows of a file are before they are computed: in the system's file cache, from
//! where a row is computed without the disk, or only on the disk.
//!
//! A row that is mapped and not in the cache is read by the page faults of whatever touches it
//! first, a few pages a fault. [`MappedReading`] says what a pool does about that; with nothing
//! set it does nothing, and rows are read by their faults.
use std::cell::OnceCell;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use super::{mmap, munmap, Shared, MAP_SHARED, PROT_READ};
use crate::page_size;

extern "C" {
    fn mincore(addr: *const c_void, len: usize, vec: *mut u8) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    fn fcntl(fd: i32, command: i32, ...) -> i32;
}
/// The bit `mincore` sets for a page that is in memory
const MINCORE_INCORE: u8 = 1;
const MADV_WILLNEED: i32 = 3;
const F_RDADVISE: i32 = 44;

/// What `fcntl(F_RDADVISE)` takes: `struct radvisory`.
#[repr(C)]
struct Radvisory {
    offset: i64,
    count: i32,
}

/// How pages are asked into the file cache ([`MappedReading::with`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MappedReadWith {
    /// Read into memory that is dropped: the request returns when the pages are in the cache.
    #[default]
    Read,
    /// `fcntl(F_RDADVISE)`: the system is told the stretch will be read, and the request
    /// returns before it has been.
    Advise,
    /// `madvise(MADV_WILLNEED)` on a mapping of the stretch: likewise.
    WillNeed,
}

/// What a pool does about the rows that are not in the system's file cache when they are asked
/// for ([`super::MappedPool::set_reading`]). Nothing by default;
/// [`MappedReading::read_ahead`] is what a pool of rows read from a disk is best given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MappedReading {
    /// Whether the rows taken into use are looked up in the file cache and counted
    /// ([`MappedReads`]). A row is looked up by its first and last pages, and page by page
    /// only where one of those is missing; one found there, or read, is not looked up again
    /// within a second.
    pub count: bool,
    /// Whether a row taken into use that lacks pages in the file cache is read into it first,
    /// by requests of the row's missing stretches, in place of by the page faults of whatever
    /// touches it: the row is looked up as with [`MappedReading::count`], and what is computed
    /// from it then finds every page in memory. Rows that have their pages are used at once.
    pub ahead: bool,
    /// With [`MappedReading::ahead`]: whether the missing stretches of rows that follow each
    /// other in the file are read by one request, of at most 4 MiB, in place of a request a
    /// row.
    pub merged: bool,
    /// How many threads read: the requests of the rows taken into use together, and the rows
    /// copied into slots ([`super::MappedRows::slots`]), which are then read into their slots
    /// side by side whether or not anything else is set. 0 or 1 reads on the thread that asks.
    /// The threads read files and nothing else.
    pub threads: usize,
    /// With [`MappedReading::ahead`]: how the pages are asked into the file cache.
    pub with: MappedReadWith,
    /// With [`MappedReading::ahead`]: whether the rows asked for together that are in use
    /// already ([`super::MappedRows::bring`], [`super::MappedRows::begin`], and the rows a
    /// call of [`super::MappedSlots::place`] finds in slots over the file's pages) are looked
    /// up and read as those being taken into use are. A row stays in use until the pool's
    /// limit lets it go, and the system may give up its pages before that: under a limit near
    /// the memory of the machine most rows asked for are in use and many lack pages, which
    /// without this come back by the page faults of the computation.
    pub in_use: bool,
}

impl MappedReading {
    /// Rows that lack pages in the file cache read into it before they are computed, the
    /// neighbours together, by `fcntl(F_RDADVISE)` on the thread that asks: on an Apple M6 the
    /// fastest way measured of bringing rows in from the disk, a thread as fast as four, and
    /// within 2 % of doing nothing where every row is in the cache already. The rows in use
    /// are looked up with those being taken into use ([`MappedReading::in_use`]).
    pub const fn read_ahead() -> MappedReading {
        MappedReading {
            count: false,
            ahead: true,
            merged: true,
            threads: 0,
            with: MappedReadWith::Advise,
            in_use: true,
        }
    }

    /// Whether the rows in use are looked up and read with the others.
    pub(super) fn reads_in_use(&self) -> bool {
        self.ahead && self.in_use
    }

    /// Whether rows are looked up in the file cache at all.
    pub(super) fn looks(&self) -> bool {
        self.count || self.ahead
    }

    /// This, for rows that are read into memory of the process whatever is set: looked up if
    /// they are counted, and not read twice.
    pub(super) fn of_copies(&self) -> MappedReading {
        MappedReading { ahead: false, ..*self }
    }
}

/// What a pool found of the rows it took into use, with [`MappedReading`] set: how many it
/// looked up in the file cache, how many of those had every page there, the pages the others
/// lacked, and the microseconds the lookups took; then the requests it read missing pages by,
/// their bytes, and the microseconds the caller waited for them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MappedReads {
    pub checked: u64,
    pub cached: u64,
    pub pages_missing: u64,
    pub check_micros: u64,
    pub requests: u64,
    pub bytes_read: u64,
    pub read_micros: u64,
    /// The rows asked for ahead of their use ([`super::MappedRows::ahead`]), the bytes read
    /// for them, and the rows that were dropped because no thread got to them in time
    pub ahead: u64,
    pub ahead_bytes: u64,
    pub late: u64,
    /// The rows asked for that were not looked up, having been found in the file cache or
    /// read into it within the second before
    pub recent: u64,
    /// Of the rows asked for ahead, those that lacked pages and had them read; of those, the
    /// rows taken into use since, and the bytes that had been read for them. The rest of
    /// [`MappedReads::ahead_bytes`] was read for rows nothing has used, or used before the
    /// read was done. Counted where rows taken into use are looked up
    /// ([`MappedReading::count`], [`MappedReading::ahead`]).
    pub ahead_read: u64,
    pub ahead_used: u64,
    pub ahead_used_bytes: u64,
    /// The rows that were in use when they were asked for with others
    /// ([`MappedReading::in_use`]), and those of them that lacked pages in the file cache.
    /// They are among the rows of the counts above: looked up ([`MappedReads::checked`]) or
    /// trusted ([`MappedReads::recent`]), and read where they lacked pages.
    pub in_use: u64,
    pub in_use_missing: u64,
}

/// Bytes of a file, from a page boundary on, mapped for questions about the file cache and
/// unmapped when dropped: `mincore` answers for the pages of the file whichever mapping asks,
/// and mapping reads nothing.
struct Span {
    base: usize,
    len: usize,
    offset: u64,
}

impl Span {
    fn of(file: &File, offset: u64, len: usize) -> io::Result<Span> {
        let base = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), offset as i64) };
        match base as isize {
            -1 => Err(io::Error::last_os_error()),
            _ => Ok(Span { base: base as usize, len, offset }),
        }
    }

    /// Whether the page of the byte `at` bytes into the span is in the file cache.
    fn has(&self, at: usize) -> io::Result<bool> {
        let page = page_size();
        let at = at / page * page;
        let mut seen = 0u8;
        match unsafe { mincore((self.base + at) as *const c_void, page.min(self.len - at), &mut seen) } {
            0 => Ok(seen & MINCORE_INCORE != 0),
            _ => Err(io::Error::last_os_error()),
        }
    }

    /// Adds to `out` the stretches of the `len` bytes `at` bytes into the span, whole pages,
    /// that are not in the file cache: where they are in the file and their bytes, a stretch
    /// that follows the last of `out` made one with it.
    fn missing(&self, at: usize, len: usize, out: &mut Vec<(u64, usize)>) -> io::Result<()> {
        let page = page_size();
        let mut seen = vec![0u8; len.div_ceil(page)];
        if unsafe { mincore((self.base + at) as *const c_void, len, seen.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        for (i, flags) in seen.iter().enumerate() {
            if flags & MINCORE_INCORE != 0 {
                continue;
            }
            let from = self.offset + (at + i * page) as u64;
            let bytes = page.min(len - i * page);
            match out.last_mut() {
                Some((start, so_far)) if *start + *so_far as u64 == from => *so_far += bytes,
                _ => out.push((from, bytes)),
            }
        }
        Ok(())
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        unsafe { munmap(self.base as *mut c_void, self.len) };
    }
}

/// The rows of a file: where the first starts, and the bytes of each.
#[derive(Clone, Copy)]
pub(super) struct Records<'a> {
    pub file: &'a Arc<File>,
    pub first: u64,
    pub record: usize,
    /// When each row was last found in the file cache, to not look it up again at once
    pub recent: Option<Recent<'a>>,
}

/// Of each row of a file, when it was last found in the file cache or read into it, and the
/// time now: milliseconds on a clock of the pool's, 0 for never.
#[derive(Clone, Copy)]
pub(super) struct Recent<'a> {
    pub seen: &'a Arc<[AtomicU32]>,
    pub now: u32,
    /// Of each row, the bytes read for it ahead of its use that nothing has used yet
    pub fetched: &'a Arc<[AtomicU32]>,
}

impl Recent<'_> {
    /// Counts those of `rows`, being taken into use, that were read ahead of this.
    fn used(&self, rows: &[usize], shared: &Shared) {
        for &row in rows {
            // most rows were not: nothing is written for them
            if self.fetched[row].load(Ordering::Relaxed) == 0 {
                continue;
            }
            let bytes = self.fetched[row].swap(0, Ordering::Relaxed);
            if bytes > 0 {
                shared.ahead_used.fetch_add(1, Ordering::Relaxed);
                shared.ahead_used_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
            }
        }
    }

    /// Whether `row` was found in the file cache, or read into it, a moment ago.
    fn has(&self, row: usize) -> bool {
        let seen = self.seen[row].load(Ordering::Relaxed);
        seen != 0 && self.now.wrapping_sub(seen) < TRUSTED_MS
    }

    fn saw(&self, row: usize) {
        self.seen[row].store(self.now, Ordering::Relaxed);
    }
}

/// The milliseconds since `epoch`, from 1: the time [`Recent`] keeps.
pub(super) fn clock(epoch: Instant) -> u32 {
    epoch.elapsed().as_millis() as u32 + 1
}

/// For how many milliseconds a row found in the file cache is not looked up again: the system
/// does not give up within a second what was just used, and a prompt read in pieces takes the
/// same rows into use piece after piece.
const TRUSTED_MS: u32 = 1000;

/// What [`look`] found.
pub(super) struct Looked {
    /// The rows that lack pages, in order
    pub rows: Vec<usize>,
    /// The stretches of the file they lack, in order, neighbours as one
    pub stretches: Vec<(u64, usize)>,
}

/// Looks `rows` up in the file cache, and counts what it finds.
pub(super) fn look(records: Records<'_>, rows: &[usize], shared: &Shared) -> io::Result<Looked> {
    let at = Instant::now();
    let mut sorted = rows.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let Records { file, first, record, recent } = records;
    let mut looked = Looked { rows: Vec::new(), stretches: Vec::new() };
    // a row found there a moment ago is there
    if let Some(recent) = recent {
        let asked = sorted.len();
        sorted.retain(|&row| !recent.has(row));
        shared.recent.fetch_add((asked - sorted.len()) as u64, Ordering::Relaxed);
    }
    let (Some(&low), Some(&high)) = (sorted.first(), sorted.last()) else { return Ok(looked) };
    let span = Span::of(file, first + (low * record) as u64, (high - low + 1) * record)?;
    for &row in &sorted {
        // a row whose first and last pages are there is taken to have them all: the pages
        // of a row are read together and last used together, and looking every one up
        // costs as much as computing from the row
        let at = (row - low) * record;
        if span.has(at)? && span.has(at + record - 1)? {
            continue;
        }
        looked.rows.push(row);
        span.missing(at, record, &mut looked.stretches)?;
    }
    if let Some(recent) = recent {
        let mut lacking = looked.rows.iter().peekable();
        for &row in &sorted {
            match lacking.peek() == Some(&&row) {
                true => _ = lacking.next(),
                false => recent.saw(row),
            }
        }
    }
    let pages: usize = looked.stretches.iter().map(|stretch| stretch.1.div_ceil(page_size())).sum();
    shared.checked.fetch_add(sorted.len() as u64, Ordering::Relaxed);
    shared.cached.fetch_add((sorted.len() - looked.rows.len()) as u64, Ordering::Relaxed);
    shared.pages_missing.fetch_add(pages as u64, Ordering::Relaxed);
    shared.check_micros.fetch_add(at.elapsed().as_micros() as u64, Ordering::Relaxed);
    Ok(looked)
}

/// The most bytes one request reads.
const REQUEST: usize = 4 << 20;

thread_local! {
    /// What a thread reads into when the bytes are wanted in the file cache and nowhere else
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// One request: `len` bytes at `offset` of `file`, into the memory at `into` or, with 0, into
/// the file cache alone by the way `with` says.
pub(super) struct Request {
    pub file: Arc<File>,
    pub offset: u64,
    pub len: usize,
    pub with: MappedReadWith,
    pub into: usize,
}

fn perform(request: &Request) -> io::Result<()> {
    let Request { file, offset, len, .. } = request;
    let (offset, len) = (*offset, *len);
    if request.into != 0 {
        // SAFETY: whoever made the request keeps these bytes for it until it is done
        let into = unsafe { std::slice::from_raw_parts_mut(request.into as *mut u8, len) };
        return file.read_exact_at(into, offset);
    }
    match request.with {
        MappedReadWith::Read => SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            if scratch.len() < len {
                scratch.resize(len, 0);
            }
            file.read_exact_at(&mut scratch[..len], offset)
        }),
        MappedReadWith::Advise => {
            let advisory = Radvisory { offset: offset as i64, count: len as i32 };
            match unsafe { fcntl(file.as_raw_fd(), F_RDADVISE, &advisory as *const Radvisory) } {
                -1 => Err(io::Error::last_os_error()),
                _ => Ok(()),
            }
        }
        MappedReadWith::WillNeed => {
            let fd = file.as_raw_fd();
            let base = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, fd, offset as i64) };
            if base as isize == -1 {
                return Err(io::Error::last_os_error());
            }
            let failed = match unsafe { madvise(base, len, MADV_WILLNEED) } {
                0 => None,
                _ => Some(io::Error::last_os_error()),
            };
            unsafe { munmap(base, len) };
            failed.map_or(Ok(()), Err)
        }
    }
}

/// The requests that read `stretches`: (offset, bytes), none longer than [`REQUEST`]; a row's
/// part of a stretch each unless `merged`, where neighbouring rows are read as one.
fn requests(stretches: &[(u64, usize)], records: Records<'_>, merged: bool) -> Vec<(u64, usize)> {
    let mut out = Vec::new();
    for &(mut offset, mut bytes) in stretches {
        while bytes > 0 {
            let in_row = (offset - records.first) as usize % records.record;
            let request = match merged {
                true => bytes.min(REQUEST),
                false => bytes.min(REQUEST).min(records.record - in_row),
            };
            out.push((offset, request));
            offset += request as u64;
            bytes -= request;
        }
    }
    out
}

/// Requests made together, and waited for together.
pub(super) struct Batch {
    /// How many are not done, and the first error
    state: Mutex<(usize, Option<io::Error>)>,
    done: Condvar,
}

impl Batch {
    fn finished(&self, result: io::Result<()>) {
        let mut state = self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        state.0 -= 1;
        if let (Err(error), None) = (result, &state.1) {
            state.1 = Some(error);
        }
        if state.0 == 0 {
            self.done.notify_all();
        }
    }

    pub(super) fn wait(&self) -> io::Result<()> {
        let mut state = self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.0 > 0 {
            state = self.done.wait(state).unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        state.1.take().map_or(Ok(()), Err)
    }
}

/// Rows asked for ahead of their use ([`ahead`]): `len` bytes at `offset`, looked up in the
/// file cache when a thread gets to them and read where they lack pages, or dropped where that
/// is after `by`.
struct Ahead {
    file: Arc<File>,
    /// Where the first of the rows starts in the file, which row it is, and how many follow it
    offset: u64,
    low: usize,
    rows: usize,
    record: usize,
    by: Instant,
    shared: Arc<Shared>,
    /// When each row of the file was last found in the file cache, on the clock from `epoch`
    seen: Arc<[AtomicU32]>,
    epoch: Instant,
    /// Of each row of the file, the bytes read ahead that nothing has used yet
    fetched: Arc<[AtomicU32]>,
}

impl Ahead {
    fn read(&self) {
        if Instant::now() > self.by {
            self.shared.late.fetch_add(self.rows as u64, Ordering::Relaxed);
            return;
        }
        // an error here is left to whoever takes the rows into use
        let _ = self.bring();
    }

    fn bring(&self) -> io::Result<()> {
        let span = Span::of(&self.file, self.offset, self.rows * self.record)?;
        for i in 0..self.rows {
            let at = i * self.record;
            let mut stretches = Vec::new();
            // looked up as a row taken into use is: by its first and last pages
            if !(span.has(at)? && span.has(at + self.record - 1)?) {
                span.missing(at, self.record, &mut stretches)?;
            }
            let mut read = 0;
            for (mut offset, mut bytes) in stretches {
                while bytes > 0 {
                    let len = bytes.min(REQUEST);
                    let (file, with) = (self.file.clone(), MappedReadWith::Read);
                    perform(&Request { file, offset, len, with, into: 0 })?;
                    self.shared.ahead_bytes.fetch_add(len as u64, Ordering::Relaxed);
                    read += len;
                    offset += len as u64;
                    bytes -= len;
                }
            }
            if read > 0 && self.fetched[self.low + i].fetch_add(read as u32, Ordering::Relaxed) == 0 {
                self.shared.ahead_read.fetch_add(1, Ordering::Relaxed);
            }
            Recent { seen: &self.seen, now: clock(self.epoch), fetched: &self.fetched }.saw(self.low + i);
        }
        Ok(())
    }
}

enum Job {
    Now(Request, Arc<Batch>),
    Ahead(Ahead),
}

#[derive(Default)]
struct Jobs {
    now: VecDeque<(Request, Arc<Batch>)>,
    /// Taken when there is nothing in `now`
    ahead: VecDeque<Ahead>,
    closed: bool,
}

#[derive(Default)]
struct Queue {
    jobs: Mutex<Jobs>,
    wake: Condvar,
}

/// The threads of a pool that read: they read from files and touch nothing of MLX.
pub(super) struct Readers {
    queue: Arc<Queue>,
}

impl Readers {
    fn new(threads: usize) -> io::Result<Readers> {
        let queue = Arc::new(Queue::default());
        let readers = Readers { queue };
        for _ in 0..threads.max(1) {
            let queue = readers.queue.clone();
            std::thread::Builder::new().name("mlx-rt rows".into()).spawn(move || work(&queue))?;
        }
        Ok(readers)
    }

    /// The readers of `cell`, started with `threads` threads if they have not been.
    fn of(cell: &OnceCell<Readers>, threads: usize) -> io::Result<&Readers> {
        if cell.get().is_none() {
            let _ = cell.set(Readers::new(threads)?);
        }
        cell.get().ok_or_else(|| io::Error::other("no threads to read"))
    }

    fn submit(&self, requests: Vec<Request>) -> Arc<Batch> {
        let batch = Arc::new(Batch { state: Mutex::new((requests.len(), None)), done: Condvar::new() });
        let mut jobs = self.queue.jobs.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        jobs.now.extend(requests.into_iter().map(|request| (request, batch.clone())));
        drop(jobs);
        self.queue.wake.notify_all();
        batch
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        self.queue.jobs.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).closed = true;
        self.queue.wake.notify_all();
    }
}

fn work(queue: &Queue) {
    loop {
        let job = {
            let mut jobs = queue.jobs.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            loop {
                if let Some((request, batch)) = jobs.now.pop_front() {
                    break Job::Now(request, batch);
                }
                if jobs.closed {
                    return;
                }
                if let Some(ahead) = jobs.ahead.pop_front() {
                    break Job::Ahead(ahead);
                }
                jobs = queue.wake.wait(jobs).unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        };
        match job {
            Job::Now(request, batch) => batch.finished(perform(&request)),
            Job::Ahead(ahead) => ahead.read(),
        }
    }
}

/// Has the readers' threads bring `rows`, in order and each once, into the file cache when
/// they have nothing else to read, and no later than `by`. Returns at once.
pub(super) fn ahead(
    readers: &OnceCell<Readers>,
    threads: usize,
    records: Records<'_>,
    rows: &[usize],
    by: Instant,
    shared: &Arc<Shared>,
    epoch: Instant,
) -> io::Result<()> {
    // rows found in the file cache a moment ago are not asked for
    let Some(recent) = records.recent else { return Ok(()) };
    let rows: Vec<usize> = rows.iter().copied().filter(|&row| !recent.has(row)).collect();
    if rows.is_empty() {
        return Ok(());
    }
    let readers = Readers::of(readers, threads)?;
    // neighbouring rows are one job, of no more than a request's bytes where a row is less
    let most = (REQUEST / records.record).max(1);
    let mut asked = Vec::new();
    let mut start = 0;
    while start < rows.len() {
        let mut end = start + 1;
        while end < rows.len() && end - start < most && rows[end] == rows[end - 1] + 1 {
            end += 1;
        }
        asked.push(Ahead {
            file: records.file.clone(),
            offset: records.first + (rows[start] * records.record) as u64,
            low: rows[start],
            rows: end - start,
            record: records.record,
            by,
            shared: shared.clone(),
            seen: recent.seen.clone(),
            epoch,
            fetched: recent.fetched.clone(),
        });
        start = end;
    }
    shared.ahead.fetch_add(rows.len() as u64, Ordering::Relaxed);
    readers.queue.jobs.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).ahead.extend(asked);
    readers.queue.wake.notify_all();
    Ok(())
}

/// Performs `requests` and waits for them: on the readers' threads where `threads` is more
/// than 1 and there is more than one request, on this thread otherwise.
pub(super) fn run(threads: usize, requests: Vec<Request>, readers: &OnceCell<Readers>) -> io::Result<()> {
    if threads <= 1 || requests.len() <= 1 {
        return requests.iter().try_for_each(perform);
    }
    Readers::of(readers, threads)?.submit(requests).wait()
}

/// Looks `rows` up in the file cache ([`look`]), and with [`MappedReading::ahead`] reads what
/// they lack: before returning, or with `later` on the readers' threads, where the requests
/// that were begun are returned to be waited for.
pub(super) fn bring(
    reading: &MappedReading,
    records: Records<'_>,
    rows: &[usize],
    shared: &Shared,
    readers: &OnceCell<Readers>,
    later: bool,
) -> io::Result<(Looked, Option<Arc<Batch>>)> {
    if let Some(recent) = records.recent {
        recent.used(rows, shared);
    }
    let looked = look(records, rows, shared)?;
    let mut begun = None;
    if reading.ahead && !looked.stretches.is_empty() {
        let at = Instant::now();
        let requests = requests(&looked.stretches, records, reading.merged);
        let bytes: usize = requests.iter().map(|request| request.1).sum();
        shared.requests.fetch_add(requests.len() as u64, Ordering::Relaxed);
        shared.bytes_read.fetch_add(bytes as u64, Ordering::Relaxed);
        let requests = requests
            .into_iter()
            .map(|(offset, len)| Request { file: records.file.clone(), offset, len, with: reading.with, into: 0 })
            .collect();
        match later {
            true => begun = Some(Readers::of(readers, reading.threads)?.submit(requests)),
            false => run(reading.threads, requests, readers)?,
        }
        // read, or being read: there for a moment from now
        if let Some(recent) = records.recent {
            looked.rows.iter().for_each(|&row| recent.saw(row));
        }
        shared.read_micros.fetch_add(at.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    Ok((looked, begun))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_follow_the_rows_or_take_neighbours_together() {
        let file = Arc::new(File::open("/dev/null").unwrap());
        let records = Records { file: &file, first: 100, record: 10, recent: None };
        // rows 0 to 2 whole, and the second half of row 5
        let stretches = [(100, 30), (155, 5)];
        assert_eq!(requests(&stretches, records, false), [(100, 10), (110, 10), (120, 10), (155, 5)]);
        assert_eq!(requests(&stretches, records, true), [(100, 30), (155, 5)]);
        // from the middle of a row into the next
        assert_eq!(requests(&[(104, 9)], records, false), [(104, 6), (110, 3)]);
        // no request is longer than the most one reads
        let records = Records { file: &file, first: 0, record: 3 * REQUEST, recent: None };
        let long = [(0, 2 * REQUEST + 7)];
        let expected = [(0, REQUEST), (REQUEST as u64, REQUEST), (2 * REQUEST as u64, 7)];
        assert_eq!(requests(&long, records, true), expected);
        assert_eq!(requests(&long, records, false), expected);
    }

    #[test]
    fn requests_on_threads_are_all_done_and_an_error_is_told() {
        let dir = std::env::temp_dir().join(format!("mlx-rt-reads-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bytes");
        let bytes: Vec<u8> = (0..64 * 1024u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        let readers = OnceCell::new();
        let mut into = vec![0u8; bytes.len()];
        let request = |offset: usize, len: usize, into: usize| Request {
            file: file.clone(),
            offset: offset as u64,
            len,
            with: MappedReadWith::Read,
            into,
        };
        let at = into.as_mut_ptr() as usize;
        let pieces: Vec<Request> = (0..64).map(|i| request(i * 1024, 1024, at + i * 1024)).collect();
        run(4, pieces, &readers).unwrap();
        assert_eq!(into, bytes);
        // into the cache alone, by each way of asking
        for with in [MappedReadWith::Read, MappedReadWith::Advise, MappedReadWith::WillNeed] {
            let page = page_size();
            let pieces: Vec<Request> =
                (0..2).map(|i| Request { with, ..request(i * page, page.min(bytes.len() / 2), 0) }).collect();
            run(4, pieces, &readers).unwrap();
        }
        // past the end of the file
        let pieces = vec![request(0, 1024, at), request(bytes.len(), 1024, at + 1024)];
        assert!(run(4, pieces, &readers).is_err());
        assert!(run(1, vec![request(bytes.len(), 1024, at)], &readers).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
