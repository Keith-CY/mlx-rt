//! Where the rows of a file are before they are computed: in the system's file cache, from
//! where a row is computed without the disk, or only on the disk.
//!
//! A row that is mapped and not in the cache is read by the page faults of whatever touches it
//! first, a few pages a fault. [`MappedReading`] says what a pool does about that; with nothing
//! set it does nothing, and rows are read by their faults.
use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::{mmap, munmap, Shared, MAP_SHARED, PROT_READ};
use crate::page_size;

extern "C" {
    fn mincore(addr: *const c_void, len: usize, vec: *mut u8) -> i32;
}
/// The bit `mincore` sets for a page that is in memory
const MINCORE_INCORE: u8 = 1;

/// What a pool does about the rows that are not in the system's file cache when they are asked
/// for ([`super::MappedPool::set_reading`]). Nothing by default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MappedReading {
    /// Whether the rows taken into use are looked up in the file cache and counted
    /// ([`MappedReads`]): one call of the system for each run of neighbouring rows.
    pub count: bool,
    /// Whether a row taken into use that lacks pages in the file cache is read into it first,
    /// by requests of the row's missing stretches, in place of by the page faults of whatever
    /// touches it: the row is looked up as with [`MappedReading::count`], and what is computed
    /// from it then finds every page in memory. Rows that have their pages are used at once.
    pub ahead: bool,
}

impl MappedReading {
    /// Whether rows are looked up in the file cache at all.
    pub(super) fn looks(&self) -> bool {
        self.count || self.ahead
    }

    /// This, for rows that are read into memory of the process whatever is set: looked up if
    /// they are counted, and not read twice.
    pub(super) fn of_copies(&self) -> MappedReading {
        MappedReading { count: self.count, ahead: false }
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
}

/// The stretches of the `len` bytes at `offset` of `file`, both whole pages, that are not in
/// the file cache: (offset, bytes) in order, neighbouring pages as one stretch.
///
/// The bytes are mapped for the question and unmapped after it: `mincore` answers for the pages
/// of the file whichever mapping asks, and mapping reads nothing.
pub(super) fn missing(file: &File, offset: u64, len: usize) -> io::Result<Vec<(u64, usize)>> {
    let page = page_size();
    let base = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), offset as i64) };
    if base as isize == -1 {
        return Err(io::Error::last_os_error());
    }
    let mut seen = vec![0u8; len.div_ceil(page)];
    let failed = match unsafe { mincore(base, len, seen.as_mut_ptr()) } {
        0 => None,
        _ => Some(io::Error::last_os_error()),
    };
    unsafe { munmap(base, len) };
    if let Some(error) = failed {
        return Err(error);
    }
    let mut out: Vec<(u64, usize)> = Vec::new();
    for (i, flags) in seen.iter().enumerate() {
        if flags & MINCORE_INCORE != 0 {
            continue;
        }
        let at = offset + (i * page) as u64;
        let bytes = page.min(len - i * page);
        match out.last_mut() {
            Some((start, so_far)) if *start + *so_far as u64 == at => *so_far += bytes,
            _ => out.push((at, bytes)),
        }
    }
    Ok(out)
}

/// The rows of a file: where the first starts, and the bytes of each.
#[derive(Clone, Copy)]
pub(super) struct Records<'a> {
    pub file: &'a File,
    pub first: u64,
    pub record: usize,
}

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
    let Records { file, first, record } = records;
    let mut looked = Looked { rows: Vec::new(), stretches: Vec::new() };
    let mut start = 0;
    while start < sorted.len() {
        // a run of neighbouring rows is one question
        let mut end = start + 1;
        while end < sorted.len() && sorted[end] == sorted[end - 1] + 1 {
            end += 1;
        }
        let offset = first + (sorted[start] * record) as u64;
        for (from, bytes) in missing(file, offset, (end - start) * record)? {
            let rows_from = ((from - first) as usize) / record;
            let rows_to = ((from - first) as usize + bytes - 1) / record;
            for row in rows_from..=rows_to {
                if looked.rows.last() != Some(&row) {
                    looked.rows.push(row);
                }
            }
            match looked.stretches.last_mut() {
                Some((start, so_far)) if *start + *so_far as u64 == from => *so_far += bytes,
                _ => looked.stretches.push((from, bytes)),
            }
        }
        start = end;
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

/// Reads `len` bytes at `offset` of `file` and drops them: they are in the file cache after it.
fn read(file: &File, offset: u64, len: usize) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        if scratch.len() < len {
            scratch.resize(len, 0);
        }
        file.read_exact_at(&mut scratch[..len], offset)
    })
}

/// The requests that read `stretches`: (offset, bytes), a row's part of a stretch each, none
/// longer than [`REQUEST`].
fn requests(stretches: &[(u64, usize)], records: Records<'_>) -> Vec<(u64, usize)> {
    let mut out = Vec::new();
    for &(mut offset, mut bytes) in stretches {
        while bytes > 0 {
            let in_row = (offset - records.first) as usize % records.record;
            let request = bytes.min(REQUEST).min(records.record - in_row);
            out.push((offset, request));
            offset += request as u64;
            bytes -= request;
        }
    }
    out
}

/// Looks `rows` up in the file cache ([`look`]), and with [`MappedReading::ahead`] reads what
/// they lack before returning.
pub(super) fn bring(
    reading: &MappedReading,
    records: Records<'_>,
    rows: &[usize],
    shared: &Shared,
) -> io::Result<Looked> {
    let looked = look(records, rows, shared)?;
    if reading.ahead && !looked.stretches.is_empty() {
        let at = Instant::now();
        let requests = requests(&looked.stretches, records);
        for &(offset, bytes) in &requests {
            read(records.file, offset, bytes)?;
        }
        let bytes: usize = requests.iter().map(|request| request.1).sum();
        shared.requests.fetch_add(requests.len() as u64, Ordering::Relaxed);
        shared.bytes_read.fetch_add(bytes as u64, Ordering::Relaxed);
        shared.read_micros.fetch_add(at.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    Ok(looked)
}
