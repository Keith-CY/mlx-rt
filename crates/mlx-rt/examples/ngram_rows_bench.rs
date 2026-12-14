//! What reading the rows of a hashed n-gram table costs, on a real checkpoint or on files made
//! here: a quantized table of 128 features in 4 bits in groups of 32, stored as shards of three
//! arrays each (`….shards.N.weight`, `.scales`, `.biases`: 64 + 8 + 8 bytes a row), 16 rows per
//! token. `rows_bench` measures [`mlx_rt::RowTable`] as it is; this measures what a reader could
//! do differently: one record per row instead of three arrays, reads that bypass the file cache,
//! the number of reader threads for rows that are and are not in the file cache, and unpacking
//! on the host.
//!
//! ```sh
//! cargo run --release -p mlx-rt --example ngram_rows_bench -- make <directory> <GiB>
//! cargo run --release -p mlx-rt --example ngram_rows_bench -- cold <table> [options]
//! cargo run --release -p mlx-rt --example ngram_rows_bench -- warm <table> [options]
//! cargo run --release -p mlx-rt --example ngram_rows_bench -- unpack <table> [options]
//! cargo run --release -p mlx-rt --example ngram_rows_bench -- gap <table> [options]
//! cargo run --release -p mlx-rt --example ngram_rows_bench -- resident <table>
//! cargo run --release -p mlx-rt --example ngram_rows_bench -- ballast <GiB> <seconds>
//! ```
//!
//! `<table>` is a directory of safetensors files with the shards (a checkpoint), one such file, or
//! a file of 80-byte records (`one.bin`, as `make` writes it: weight, scales, biases of a row one
//! after the other). `make` writes the same rows both ways, `three.safetensors` and `one.bin`.
//!
//! Options: `--tokens N` (16 rows each, default 1024), `--threads T` (default 1), `--reps R`
//! (default 3), `--seed S` (which random rows; a seed not used before in this boot gives rows not
//! read before), `--mode cached|nocache|direct` (`nocache`: the same reads on a descriptor with
//! `F_NOCACHE`; `direct`: with `F_NOCACHE`, whole pages into a page-aligned buffer), `--evict`
//! (before each cold read put the files out of the file cache with `msync(MS_INVALIDATE)`: only
//! for files made here).
//!
//! `cold` prints, for each repetition with new rows: the share of the pages the rows lie on that
//! is in the file cache before, the time of the read, the same share after, and the time of the
//! same read again. `warm` reads rows once and then times reading them again with 1, 4, 16 and 32
//! threads. `unpack` compares unpacking on the host (one thread) with MLX's, and checks that both
//! give the same bits. `gap` times one read that bypasses the file cache, and the 48 reads of a
//! token with `--threads` threads, after the disk was left alone for 0 to 100 ms. `resident` prints
//! how much of the table's files is in the file cache.
//! `ballast` holds memory for a while, to see what a file cache under pressure keeps.
//!
//! The same through the library's [`mlx_rt::RowTable`], with `--threads` as its readers, `--cache
//! ROWS` as its row cache, `--slow` for a first call that shares its reads at once, and `--mode
//! nocache` for reads without the file cache: `lib-cold` (a prompt's rows read for the first
//! time, and again), `lib-warm` (rows read before, read again, for 1 to `--tokens` tokens),
//! `lib-token` (one token's rows after `--pause` ms without a read, again, and unpacked on the
//! host), `lib-ahead` (rows read ahead). `convert <table> <file>` writes the table as one record
//! per row with the library; the file is a `<table>` here too. `awake` reads a token's rows every
//! 24 ms (`--pause` for another step) with and without a small read every 10 ms beside it.
//! `simulate <stream>` gives the share of a stream of row numbers a row cache has, by its size
//! and by the places a row can be kept in.
use std::alloc::Layout;
use std::collections::{BTreeMap, HashSet};
use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mlx_rt::{Bf16, Dtype, Error, Quantization, Result, RowTable, StoredArrays};

const ROWS_PER_TOKEN: usize = 16;
/// The bytes a row has in each of its three arrays, and together.
const WIDTHS: [u64; 3] = [64, 8, 8];
const RECORD: u64 = 80;
const SCHEME: Quantization = Quantization::Affine { group_size: 32, bits: 4 };
const MAKE_PARTS: u64 = 16;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn msync(addr: *mut c_void, len: usize, flags: i32) -> i32;
    fn mincore(addr: *const c_void, len: usize, vec: *mut u8) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

fn failed(e: std::io::Error) -> Error {
    Error::new(e.to_string())
}

/// xorshift64*: the next of a sequence of numbers that look random.
fn next(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Where the rows of one shard lie: the file, and the first byte of each of its arrays; for
/// records, the first byte of the first record.
struct Shard {
    file: usize,
    rows: u64,
    at: [u64; 3],
}

/// A table on disk, as three arrays a shard or as records.
struct Table {
    paths: Vec<PathBuf>,
    /// Each file opened twice: through the file cache, and with `F_NOCACHE`
    files: Vec<File>,
    uncached: Vec<File>,
    shards: Vec<Shard>,
    /// The number of rows up to and including each shard
    ends: Vec<u64>,
    records: bool,
}

/// One read: bytes of one file.
#[derive(Clone, Copy)]
struct Piece {
    file: u32,
    offset: u64,
    len: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Cached,
    NoCache,
    Direct,
}

impl Table {
    fn open(path: &Path) -> Result<Table> {
        let mut paths = Vec::new();
        if path.is_dir() {
            for entry in std::fs::read_dir(path).map_err(failed)? {
                let entry = entry.map_err(failed)?.path();
                if entry.extension().is_some_and(|e| e == "safetensors") {
                    paths.push(entry);
                }
            }
            paths.sort();
        } else {
            paths.push(path.to_path_buf());
        }
        let mut records = paths.len() == 1 && paths[0].extension().is_some_and(|e| e == "bin");
        let mut shards: BTreeMap<u64, (usize, u64, [u64; 3])> = BTreeMap::new();
        let mut used = Vec::new();
        if records {
            let len = std::fs::metadata(&paths[0]).map_err(failed)?.len();
            shards.insert(0, (0, len / RECORD, [0, 0, 0]));
            used.push(paths[0].clone());
        } else {
            for path in &paths {
                let mut file = File::open(path).map_err(failed)?;
                let mut size = [0u8; 8];
                file.read_exact(&mut size).map_err(failed)?;
                let size = u64::from_le_bytes(size);
                let mut header = vec![0u8; size as usize];
                file.read_exact(&mut header).map_err(failed)?;
                let header: serde_json::Value =
                    serde_json::from_slice(&header).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
                let mut any = false;
                for (name, entry) in header.as_object().into_iter().flatten() {
                    let mut parts = name.rsplitn(3, '.');
                    let (Some(what), Some(number), Some(before)) = (parts.next(), parts.next(), parts.next()) else {
                        continue;
                    };
                    let column = match what {
                        "weight" => 0,
                        "scales" => 1,
                        "biases" => 2,
                        // one record per row, as the library writes them
                        "records" => 3,
                        _ => continue,
                    };
                    let (true, Ok(number)) = (before.ends_with(".shards"), number.parse::<u64>()) else { continue };
                    let rows = entry["shape"][0].as_u64().unwrap_or(0);
                    let width = entry["shape"][1].as_u64().unwrap_or(0) * [4, 2, 2, 1][column];
                    let expected = if column == 3 { RECORD } else { WIDTHS[column] };
                    if width != expected {
                        return Err(Error::new(format!("{name}: rows of {width} bytes, not {expected}")));
                    }
                    records |= column == 3;
                    let column = column % 3;
                    let start = 8 + size + entry["data_offsets"][0].as_u64().unwrap_or(0);
                    let shard = shards.entry(number).or_insert((used.len(), rows, [0; 3]));
                    if shard.0 != used.len() || shard.1 != rows {
                        return Err(Error::new(format!("{name}: a shard in two files, or of two lengths")));
                    }
                    shard.2[column] = start;
                    any = true;
                }
                if any {
                    used.push(path.clone());
                }
            }
        }
        if shards.is_empty() {
            return Err(Error::new(format!("{}: no shards of a table", path.display())));
        }
        let mut files = Vec::new();
        let mut uncached = Vec::new();
        for path in &used {
            files.push(File::open(path).map_err(failed)?);
            let file = File::open(path).map_err(failed)?;
            const F_NOCACHE: i32 = 48;
            // SAFETY: a flag of an open descriptor
            if unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1i32) } != 0 {
                return Err(Error::new("F_NOCACHE was refused"));
            }
            uncached.push(file);
        }
        let mut ends = Vec::new();
        let mut total = 0;
        let shards: Vec<Shard> = shards
            .into_values()
            .map(|(file, rows, at)| {
                total += rows;
                ends.push(total);
                Shard { file, rows, at }
            })
            .collect();
        Ok(Table { paths: used, files, uncached, shards, ends, records })
    }

    fn rows(&self) -> u64 {
        *self.ends.last().unwrap()
    }

    /// The reads of these rows, in the order of the files.
    fn pieces(&self, rows: &[u64]) -> Vec<Piece> {
        let mut pieces = Vec::with_capacity(rows.len() * 3);
        for &row in rows {
            let shard = self.ends.partition_point(|&end| end <= row);
            let local = row - if shard == 0 { 0 } else { self.ends[shard - 1] };
            let shard = &self.shards[shard];
            debug_assert!(local < shard.rows);
            if self.records {
                pieces.push(Piece {
                    file: shard.file as u32,
                    offset: shard.at[0] + local * RECORD,
                    len: RECORD as u32,
                });
            } else {
                for (at, width) in shard.at.iter().zip(WIDTHS) {
                    pieces.push(Piece { file: shard.file as u32, offset: at + local * width, len: width as u32 });
                }
            }
        }
        pieces.sort_unstable_by_key(|piece| (piece.file, piece.offset));
        pieces
    }

    /// The bytes of these rows as records (weight, scales, biases), in the order asked, read on
    /// this thread through the file cache.
    fn records_of(&self, rows: &[u64]) -> Result<Vec<u8>> {
        let mut out = vec![0u8; rows.len() * RECORD as usize];
        for (&row, out) in rows.iter().zip(out.chunks_mut(RECORD as usize)) {
            let shard = self.ends.partition_point(|&end| end <= row);
            let local = row - if shard == 0 { 0 } else { self.ends[shard - 1] };
            let shard = &self.shards[shard];
            if self.records {
                self.files[shard.file].read_exact_at(out, shard.at[0] + local * RECORD).map_err(failed)?;
            } else {
                let mut at = 0;
                for (start, width) in shard.at.iter().zip(WIDTHS) {
                    let into = &mut out[at..at + width as usize];
                    self.files[shard.file].read_exact_at(into, start + local * width).map_err(failed)?;
                    at += width as usize;
                }
            }
        }
        Ok(out)
    }

    /// Carries the reads out with `threads` threads, each a run of consecutive reads, and returns
    /// the seconds it took and a sum of the bytes read.
    fn read(&self, pieces: &[Piece], threads: usize, mode: Mode) -> Result<(f64, u64)> {
        let files = if mode == Mode::Cached { &self.files } else { &self.uncached };
        let page = mlx_rt::page_size() as u64;
        let one = |pieces: &[Piece]| -> Result<u64> {
            let mut sum = 0u64;
            if mode == Mode::Direct {
                // whole pages into a page-aligned buffer: what the system reads without its cache
                let layout = Layout::from_size_align(2 * page as usize, page as usize).unwrap();
                // SAFETY: a buffer of two pages, freed below, written by the reads before it is read
                let buffer =
                    unsafe { std::slice::from_raw_parts_mut(std::alloc::alloc_zeroed(layout), 2 * page as usize) };
                let mut result = Ok(());
                for piece in pieces {
                    let start = piece.offset / page * page;
                    let end = (piece.offset + piece.len as u64).div_ceil(page) * page;
                    let into = &mut buffer[..(end - start) as usize];
                    // the last page of a file is short
                    let got = match files[piece.file as usize].read_at(into, start) {
                        Ok(got) => got,
                        Err(e) => {
                            result = Err(failed(e));
                            break;
                        }
                    };
                    let from = (piece.offset - start) as usize;
                    if got < from + piece.len as usize {
                        result = Err(Error::new("a short read"));
                        break;
                    }
                    sum += into[from..from + piece.len as usize].iter().map(|&b| b as u64).sum::<u64>();
                }
                // SAFETY: allocated above with this layout
                unsafe { std::alloc::dealloc(buffer.as_mut_ptr(), layout) };
                result?;
            } else {
                let mut buffer = vec![0u8; pieces.iter().map(|piece| piece.len as usize).sum()];
                let mut at = 0;
                for piece in pieces {
                    let into = &mut buffer[at..at + piece.len as usize];
                    files[piece.file as usize].read_exact_at(into, piece.offset).map_err(failed)?;
                    at += piece.len as usize;
                }
                sum = buffer.iter().map(|&b| b as u64).sum();
            }
            Ok(sum)
        };
        let start = Instant::now();
        let sum = if threads <= 1 {
            one(pieces)?
        } else {
            let share = pieces.len().div_ceil(threads).max(1);
            std::thread::scope(|scope| {
                let handles: Vec<_> = pieces.chunks(share).map(|chunk| scope.spawn(|| one(chunk))).collect();
                let mut sum = 0u64;
                for handle in handles {
                    sum += handle.join().map_err(|_| Error::new("a reader panicked"))??;
                }
                Ok::<u64, Error>(sum)
            })?
        };
        Ok((start.elapsed().as_secs_f64(), sum))
    }

    /// For each file, which of its pages are in the file cache; with `evict`, after asking the
    /// system to drop them.
    fn resident(&self, evict: bool) -> Result<Vec<Vec<u8>>> {
        const PROT_READ: i32 = 1;
        const MAP_SHARED: i32 = 1;
        const MS_INVALIDATE: i32 = 2;
        let page = mlx_rt::page_size();
        let mut all = Vec::new();
        for file in &self.files {
            let len = file.metadata().map_err(failed)?.len() as usize;
            let mut resident = vec![0u8; len.div_ceil(page)];
            // SAFETY: a read-only shared mapping of a file that stays open, unmapped before
            // returning; mincore reads no page
            unsafe {
                let addr = mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0);
                if addr as isize == -1 {
                    return Err(Error::new("mmap failed"));
                }
                if evict {
                    msync(addr, len, MS_INVALIDATE);
                }
                mincore(addr, len, resident.as_mut_ptr());
                munmap(addr, len);
            }
            all.push(resident);
        }
        Ok(all)
    }
}

/// The pages these reads touch: how many, and how many of them `resident` has.
fn pages_of(pieces: &[Piece], resident: &[Vec<u8>]) -> (usize, usize) {
    let page = mlx_rt::page_size() as u64;
    let mut pages = HashSet::new();
    for piece in pieces {
        for at in piece.offset / page..=(piece.offset + piece.len as u64 - 1) / page {
            pages.insert((piece.file, at));
        }
    }
    let there = pages.iter().filter(|(file, at)| resident[*file as usize][*at as usize] & 1 != 0).count();
    (pages.len(), there)
}

fn resident_bytes(resident: &[Vec<u8>]) -> u64 {
    let count: usize = resident.iter().map(|file| file.iter().filter(|&&page| page & 1 != 0).count()).sum();
    count as u64 * mlx_rt::page_size() as u64
}

/// `count` distinct rows of the table.
fn random_rows(table: &Table, count: usize, state: &mut u64) -> Vec<u64> {
    let mut seen = HashSet::with_capacity(count);
    let mut rows = Vec::with_capacity(count);
    while rows.len() < count {
        let row = next(state) % table.rows();
        if seen.insert(row) {
            rows.push(row);
        }
    }
    rows
}

struct Options {
    tokens: usize,
    threads: usize,
    reps: usize,
    seed: u64,
    mode: Mode,
    evict: bool,
    /// The rows of the library's row cache
    cache: usize,
    /// Whether the library's first call shares its reads at once
    slow: bool,
    /// Milliseconds the disk is left alone before a timed read
    pause: u64,
}

fn options(args: &[&str]) -> Result<Options> {
    let mut options = Options {
        tokens: 1024,
        threads: 1,
        reps: 3,
        seed: 1,
        mode: Mode::Cached,
        evict: false,
        cache: 0,
        slow: false,
        pause: 0,
    };
    let mut args = args.iter();
    while let Some(&arg) = args.next() {
        let mut number = || -> Result<u64> {
            args.next().and_then(|value| value.parse().ok()).ok_or_else(|| Error::new(format!("{arg} takes a number")))
        };
        match arg {
            "--tokens" => options.tokens = number()? as usize,
            "--threads" => options.threads = number()? as usize,
            "--reps" => options.reps = number()? as usize,
            "--seed" => options.seed = number()?,
            "--evict" => options.evict = true,
            "--cache" => options.cache = number()? as usize,
            "--pause" => options.pause = number()?,
            "--slow" => options.slow = true,
            "--mode" => {
                options.mode = match args.next() {
                    Some(&"cached") => Mode::Cached,
                    Some(&"nocache") => Mode::NoCache,
                    Some(&"direct") => Mode::Direct,
                    _ => return Err(Error::new("--mode cached|nocache|direct")),
                }
            }
            _ => return Err(Error::new(format!("unknown option {arg}"))),
        }
    }
    Ok(options)
}

fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::Cached => "cached",
        Mode::NoCache => "nocache",
        Mode::Direct => "direct",
    }
}

fn cold(table: &Table, options: &Options) -> Result<()> {
    let mut state = options.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let layout = if table.records { "records" } else { "three" };
    println!(
        "layout | mode | threads | tokens | rows | reads | pages | in cache before | first read | rows/s | us/page read | in cache after | cache grew | read again"
    );
    for _ in 0..options.reps {
        let rows = random_rows(table, options.tokens * ROWS_PER_TOKEN, &mut state);
        let pieces = table.pieces(&rows);
        let before = table.resident(options.evict)?;
        let (pages, there) = pages_of(&pieces, &before);
        let (first, sum) = table.read(&pieces, options.threads, options.mode)?;
        let after = table.resident(false)?;
        let (_, there_after) = pages_of(&pieces, &after);
        let (again, sum_again) = table.read(&pieces, options.threads, options.mode)?;
        if sum != sum_again {
            return Err(Error::new("two reads of the same rows differ"));
        }
        let grew = resident_bytes(&after) as f64 - resident_bytes(&before) as f64;
        println!(
            "{layout} | {} | {:2} | {:5} | {:6} | {:6} | {:6} | {:5.1} % | {:9.3} ms | {:8.0} | {:7.1} | {:5.1} % | {:8.1} MiB | {:9.3} ms",
            mode_name(options.mode),
            options.threads,
            options.tokens,
            rows.len(),
            pieces.len(),
            pages,
            there as f64 / pages as f64 * 100.0,
            first * 1e3,
            rows.len() as f64 / first,
            first * 1e6 / (pages - there).max(1) as f64,
            there_after as f64 / pages as f64 * 100.0,
            grew / (1 << 20) as f64,
            again * 1e3,
        );
    }
    Ok(())
}

fn warm(table: &Table, options: &Options) -> Result<()> {
    let mut state = options.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let layout = if table.records { "records" } else { "three" };
    let rows = random_rows(table, options.tokens * ROWS_PER_TOKEN, &mut state);
    let pieces = table.pieces(&rows);
    table.read(&pieces, 16, Mode::Cached)?;
    let (pages, there) = pages_of(&pieces, &table.resident(false)?);
    println!(
        "{layout}: {} rows, {} reads, {:.1} % of their pages in the file cache",
        rows.len(),
        pieces.len(),
        there as f64 / pages as f64 * 100.0
    );
    println!("layout | mode | threads | tokens | least | median | most | rows/s at the median | us/read");
    for mode in [Mode::Cached, options.mode] {
        for threads in [1, 2, 4, 8, 16, 32] {
            let mut times = Vec::new();
            for _ in 0..options.reps.max(5) {
                times.push(table.read(&pieces, threads, mode)?.0);
            }
            times.sort_by(f64::total_cmp);
            let median = times[times.len() / 2];
            println!(
                "{layout} | {} | {threads:2} | {:5} | {:8.3} ms | {:8.3} ms | {:8.3} ms | {:9.0} | {:6.2}",
                mode_name(mode),
                options.tokens,
                times[0] * 1e3,
                median * 1e3,
                times[times.len() - 1] * 1e3,
                rows.len() as f64 / median,
                median * 1e6 / pieces.len() as f64,
            );
        }
        if options.mode == Mode::Cached {
            break;
        }
    }
    Ok(())
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// One record unpacked into 128 values: element `i` is bits `4 i` to `4 i + 3` of the packed
/// words, times the scale of its group of 32, plus the bias of the group.
fn unpack_record(record: &[u8], out: &mut [f32]) {
    for group in 0..4 {
        let scale = bf16_to_f32(u16::from_le_bytes([record[64 + 2 * group], record[65 + 2 * group]]));
        let bias = bf16_to_f32(u16::from_le_bytes([record[72 + 2 * group], record[73 + 2 * group]]));
        for byte in 0..16 {
            let packed = record[group * 16 + byte];
            out[group * 32 + byte * 2] = (packed & 15) as f32 * scale + bias;
            out[group * 32 + byte * 2 + 1] = (packed >> 4) as f32 * scale + bias;
        }
    }
}

fn unpack(table: &Table, path: &Path, options: &Options) -> Result<()> {
    let mut state = options.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    println!(
        "rows | host, to float32 | host, to bfloat16 | ns/row | MLX unpack, first | MLX unpack, again | same bits"
    );
    for tokens in [1usize, 16, 256, 1024, 4096] {
        let rows = random_rows(table, tokens * ROWS_PER_TOKEN, &mut state);
        let records = table.records_of(&rows)?;
        let mut best = [f64::MAX; 2];
        let mut values = vec![0f32; rows.len() * 128];
        let mut halves = vec![Bf16::from_bits(0); rows.len() * 128];
        for _ in 0..options.reps.max(5) {
            let start = Instant::now();
            for (record, out) in records.chunks(RECORD as usize).zip(values.chunks_mut(128)) {
                unpack_record(record, out);
            }
            best[0] = best[0].min(start.elapsed().as_secs_f64());
            let start = Instant::now();
            let mut row = [0f32; 128];
            for (record, out) in records.chunks(RECORD as usize).zip(halves.chunks_mut(128)) {
                unpack_record(record, &mut row);
                for (out, &value) in out.iter_mut().zip(&row) {
                    *out = Bf16::from_f32(value);
                }
            }
            best[1] = best[1].min(start.elapsed().as_secs_f64());
        }
        std::hint::black_box(&values);
        // MLX's own, for the same rows, where the table is one mlx_rt can open
        let mut mlx = [f64::NAN; 2];
        let mut same = String::from("-");
        if !table.records {
            let stored = if path.is_dir() { StoredArrays::from_dir(path)? } else { StoredArrays::open(&[path])? };
            let mut names: Vec<(u64, String)> = stored
                .names()
                .into_iter()
                .filter_map(|name| {
                    let shard = name.strip_suffix(".weight")?;
                    let (before, number) = shard.rsplit_once('.')?;
                    before.ends_with(".shards").then(|| Some((number.parse().ok()?, shard.to_string())))?
                })
                .collect();
            names.sort();
            let names: Vec<&str> = names.iter().map(|(_, name)| name.as_str()).collect();
            let library = stored.quantized_table(&names, SCHEME)?;
            let read = library.read(&rows)?;
            let mut out = None;
            for time in &mut mlx {
                let start = Instant::now();
                let unpacked = read.unpack()?;
                unpacked.eval()?;
                *time = start.elapsed().as_secs_f64();
                out = Some(unpacked);
            }
            let out = out.unwrap();
            let theirs: Vec<Bf16> = match out.dtype() {
                Some(Dtype::Bfloat16) => out.to_vec()?,
                other => return Err(Error::new(format!("MLX unpacked to {other:?}"))),
            };
            let differ = theirs.iter().zip(&halves).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            same = if differ == 0 { String::from("yes") } else { format!("{differ} of {} differ", theirs.len()) };
        }
        println!(
            "{:6} | {:9.3} ms | {:9.3} ms | {:6.1} | {:9.3} ms | {:9.3} ms | {same}",
            rows.len(),
            best[0] * 1e3,
            best[1] * 1e3,
            best[1] * 1e9 / rows.len() as f64,
            mlx[0] * 1e3,
            mlx[1] * 1e3,
        );
    }
    Ok(())
}

/// What a read costs after a pause: a disk left alone answers its next read late.
fn gap(table: &Table, options: &Options) -> Result<()> {
    let mut state = options.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let reps = options.reps.max(20);
    println!("pause | reads | threads | least | median | 9 in 10 under | most");
    for (rows, threads) in [(1usize, 1usize), (ROWS_PER_TOKEN, 1), (ROWS_PER_TOKEN, options.threads.max(2))] {
        for pause in [0u64, 1, 5, 25, 100] {
            let mut times = Vec::new();
            for _ in 0..reps {
                let chosen = random_rows(table, rows, &mut state);
                let mut pieces = table.pieces(&chosen);
                if rows == 1 {
                    pieces.truncate(1);
                }
                std::thread::sleep(std::time::Duration::from_millis(pause));
                times.push(table.read(&pieces, threads, Mode::NoCache)?.0);
            }
            times.sort_by(f64::total_cmp);
            println!(
                "{pause:3} ms | {:2} | {threads:2} | {:7.3} ms | {:7.3} ms | {:7.3} ms | {:7.3} ms",
                if rows == 1 { 1 } else { rows * if table.records { 1 } else { 3 } },
                times[0] * 1e3,
                times[reps / 2] * 1e3,
                times[reps * 9 / 10] * 1e3,
                times[reps - 1] * 1e3
            );
        }
    }
    Ok(())
}

fn resident(table: &Table) -> Result<()> {
    let resident = table.resident(false)?;
    for (path, pages) in table.paths.iter().zip(&resident) {
        let there = pages.iter().filter(|&&page| page & 1 != 0).count();
        println!(
            "{}: {:.1} MiB of {:.1} MiB in the file cache",
            path.file_name().unwrap_or_default().to_string_lossy(),
            (there * mlx_rt::page_size()) as f64 / (1 << 20) as f64,
            (pages.len() * mlx_rt::page_size()) as f64 / (1 << 20) as f64
        );
    }
    println!("{:.1} MiB in all, {} rows", resident_bytes(&resident) as f64 / (1 << 20) as f64, table.rows());
    Ok(())
}

fn make(dir: &Path, gib: f64) -> Result<()> {
    let rows = ((gib * (1u64 << 30) as f64) as u64 / RECORD / MAKE_PARTS).max(1);
    let mut entries = serde_json::Map::new();
    let mut at = 0u64;
    for part in 0..MAKE_PARTS {
        for (what, dtype, width, bytes) in
            [("weight", "U32", 16, 64), ("scales", "BF16", 4, 8), ("biases", "BF16", 4, 8)]
        {
            let entry =
                serde_json::json!({"dtype": dtype, "shape": [rows, width], "data_offsets": [at, at + rows * bytes]});
            entries.insert(format!("table.shards.{part}.{what}"), entry);
            at += rows * bytes;
        }
    }
    let header = serde_json::Value::Object(entries).to_string().into_bytes();
    std::fs::create_dir_all(dir).map_err(failed)?;
    let mut three = std::io::BufWriter::new(File::create(dir.join("three.safetensors")).map_err(failed)?);
    let mut one = std::io::BufWriter::new(File::create(dir.join("one.bin")).map_err(failed)?);
    three.write_all(&(header.len() as u64).to_le_bytes()).map_err(failed)?;
    three.write_all(&header).map_err(failed)?;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..MAKE_PARTS {
        // a shard at a time in memory: packed elements of any bits, scales and biases near 0.01 and -0.08
        let mut columns =
            [vec![0u8; (rows * 64) as usize], vec![0u8; (rows * 8) as usize], vec![0u8; (rows * 8) as usize]];
        for (column, high) in columns.iter_mut().zip([None, Some(0x3C), Some(0xBD)]) {
            for chunk in column.chunks_mut(8) {
                let mut word = next(&mut state).to_le_bytes();
                if let Some(high) = high {
                    (word[1], word[3], word[5], word[7]) = (high, high, high, high);
                }
                chunk.copy_from_slice(&word[..chunk.len()]);
            }
            three.write_all(column).map_err(failed)?;
        }
        for row in 0..rows as usize {
            one.write_all(&columns[0][row * 64..row * 64 + 64]).map_err(failed)?;
            one.write_all(&columns[1][row * 8..row * 8 + 8]).map_err(failed)?;
            one.write_all(&columns[2][row * 8..row * 8 + 8]).map_err(failed)?;
        }
    }
    three.flush().map_err(failed)?;
    one.flush().map_err(failed)?;
    println!("{} rows in {MAKE_PARTS} shards, {:.2} GiB each way", rows * MAKE_PARTS, at as f64 / (1u64 << 30) as f64);
    Ok(())
}

fn ballast(gib: f64, seconds: u64) {
    let page = mlx_rt::page_size();
    let mut memory = vec![0u8; (gib * (1u64 << 30) as f64) as usize];
    for at in (0..memory.len()).step_by(page) {
        memory[at] = (at / page) as u8 | 1;
    }
    println!("holding {gib} GiB for {seconds} s");
    let end = Instant::now() + std::time::Duration::from_secs(seconds);
    // touched now and then, so that it stays resident and is not compressed away for good
    while Instant::now() < end {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let mut sum = 0u64;
        for at in (0..memory.len()).step_by(page) {
            sum += memory[at] as u64;
        }
        std::hint::black_box(sum);
    }
    memory[0] = 0;
}

/// The library's table over the files of `path`: the shards' three arrays, or their records.
fn library(table: &Table, path: &Path, options: &Options) -> Result<RowTable> {
    let stored = if path.is_dir() { StoredArrays::from_dir(path)? } else { StoredArrays::open(&[path])? };
    let suffix = if table.records { ".records" } else { ".weight" };
    let mut names: Vec<(u64, String)> = stored
        .names()
        .into_iter()
        .filter_map(|name| {
            let shard = name.strip_suffix(suffix)?;
            let (before, number) = shard.rsplit_once('.')?;
            before.ends_with(".shards").then(|| Some((number.parse().ok()?, shard.to_string())))?
        })
        .collect();
    names.sort();
    let names: Vec<&str> = names.iter().map(|(_, name)| name.as_str()).collect();
    let table = {
        let table = match table.records {
            true => stored.record_table(&names, Some(SCHEME))?,
            false => stored.quantized_table(&names, SCHEME)?,
        };
        let table = table.with_readers(options.threads).with_cache(options.cache);
        let table = if options.slow { table.expecting_slow_reads() } else { table };
        if options.mode == Mode::Cached {
            table
        } else {
            table.without_file_cache()?
        }
    };
    Ok(table)
}

/// The most memory the process has had resident, in MiB.
fn peak_resident() -> f64 {
    extern "C" {
        fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
    }
    let mut usage = [0i64; 18];
    // SAFETY: `rusage` is 18 words on this system: two times of two words each and 14 counts
    unsafe { getrusage(0, &mut usage) };
    usage[4] as f64 / (1 << 20) as f64
}

fn median(times: &mut [f64]) -> (f64, f64, f64, f64) {
    times.sort_by(f64::total_cmp);
    (times[0], times[times.len() / 2], times[times.len() * 9 / 10], times[times.len() - 1])
}

/// The library's read of a prompt's rows that are not all in the file cache, and the same read
/// again: what `cold` measures of the bench's own reader.
fn library_cold(table: &Table, path: &Path, options: &Options) -> Result<()> {
    let mut state = options.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let layout = if table.records { "records" } else { "three" };
    println!(
        "layout | mode | readers | row cache | tokens | rows | pages | in cache before | first read | rows/s | us/page read | cache grew | read again"
    );
    // one table for all repetitions, as a model has: what a call learns of the disk the next knows
    let rows_table = library(table, path, options)?;
    for _ in 0..options.reps {
        let rows = random_rows(table, options.tokens * ROWS_PER_TOKEN, &mut state);
        let pieces = table.pieces(&rows);
        let before = table.resident(options.evict)?;
        let (pages, there) = pages_of(&pieces, &before);
        let start = Instant::now();
        let read = rows_table.read(&rows)?;
        let first = start.elapsed().as_secs_f64();
        let after = table.resident(false)?;
        let start = Instant::now();
        let again = rows_table.read(&rows)?;
        let second = start.elapsed().as_secs_f64();
        std::hint::black_box((read.len(), again.len()));
        let grew = resident_bytes(&after) as f64 - resident_bytes(&before) as f64;
        println!(
            "{layout} | {} | {:2} | {:8} | {:5} | {:6} | {:6} | {:5.1} % | {:9.3} ms | {:8.0} | {:7.1} | {:8.1} MiB | {:9.3} ms",
            mode_name(options.mode),
            options.threads,
            options.cache,
            options.tokens,
            rows.len(),
            pages,
            there as f64 / pages as f64 * 100.0,
            first * 1e3,
            rows.len() as f64 / first,
            first * 1e6 / (pages - there).max(1) as f64,
            grew / (1 << 20) as f64,
            second * 1e3,
        );
    }
    Ok(())
}

/// The library's read of rows it has read before: from the file cache, or from its row cache.
fn library_warm(table: &Table, path: &Path, options: &Options) -> Result<()> {
    let mut state = options.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let layout = if table.records { "records" } else { "three" };
    let rows_table = library(table, path, options)?;
    println!("layout | readers | row cache | tokens | least | median | 9 in 10 under | most | us/row at the median");
    for tokens in [1usize, 16, 256, 1024, 4096, 16384] {
        if tokens > options.tokens {
            break;
        }
        let rows = random_rows(table, tokens * ROWS_PER_TOKEN, &mut state);
        rows_table.read(&rows)?;
        let mut times = Vec::new();
        for _ in 0..options.reps.max(9) {
            let start = Instant::now();
            std::hint::black_box(rows_table.read(&rows)?.len());
            times.push(start.elapsed().as_secs_f64());
        }
        let (least, middle, most_often, most) = median(&mut times);
        println!(
            "{layout} | {:2} | {:8} | {tokens:5} | {:8.4} ms | {:8.4} ms | {:8.4} ms | {:8.4} ms | {:6.3}",
            options.threads,
            options.cache,
            least * 1e3,
            middle * 1e3,
            most_often * 1e3,
            most * 1e3,
            middle * 1e6 / rows.len() as f64,
        );
    }
    if let Some(used) = rows_table.cache_use() {
        println!(
            "row cache: {} rows fit, {:.1} MiB when full, {} hits, {} misses",
            used.rows,
            used.bytes as f64 / (1 << 20) as f64,
            used.hits,
            used.misses
        );
    }
    println!("the process had {:.1} MiB resident at most", peak_resident());
    Ok(())
}

/// The rows of one token through the library: read for the first time after `--pause` ms without
/// a read, read again, and unpacked on the host.
fn library_token(table: &Table, path: &Path, options: &Options) -> Result<()> {
    let mut state = options.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let layout = if table.records { "records" } else { "three" };
    let rows_table = library(table, path, options)?;
    let reps = options.reps.max(40);
    let (mut first, mut again, mut unpacked) = (Vec::new(), Vec::new(), Vec::new());
    // the rows of every repetition, and how many of their pages are not in the file cache, before
    // any is read: looking that up between two reads would leave the disk alone for a while
    let chosen: Vec<Vec<u64>> = (0..reps).map(|_| random_rows(table, ROWS_PER_TOKEN, &mut state)).collect();
    let resident = table.resident(false)?;
    let mut cold_pages = 0usize;
    for rows in &chosen {
        let (pages, there) = pages_of(&table.pieces(rows), &resident);
        cold_pages += pages - there;
    }
    drop(resident);
    for rows in &chosen {
        std::thread::sleep(std::time::Duration::from_millis(options.pause));
        let start = Instant::now();
        let read = rows_table.read(rows)?;
        first.push(start.elapsed().as_secs_f64());
        let start = Instant::now();
        std::hint::black_box(rows_table.read(rows)?.len());
        again.push(start.elapsed().as_secs_f64());
        let start = Instant::now();
        std::hint::black_box(read.unpack_on_host()?);
        unpacked.push(start.elapsed().as_secs_f64());
        std::hint::black_box(read.len());
    }
    println!(
        "{layout}, {} readers, row cache of {}, {} ms before each read, {:.1} pages a token not in the file cache",
        options.threads,
        options.cache,
        options.pause,
        cold_pages as f64 / reps as f64
    );
    println!("what | least | median | 9 in 10 under | most");
    for (what, times) in
        [("first read", &mut first), ("read again", &mut again), ("unpacked on the host", &mut unpacked)]
    {
        let (least, middle, most_often, most) = median(times);
        println!(
            "{what} | {:7.4} ms | {:7.4} ms | {:7.4} ms | {:7.4} ms",
            least * 1e3,
            middle * 1e3,
            most_often * 1e3,
            most * 1e3
        );
    }
    Ok(())
}

/// Rows read ahead while the caller does something else: how long until they are all there, and
/// what reading them then costs.
fn library_ahead(table: &Table, path: &Path, options: &Options) -> Result<()> {
    let mut state = options.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let layout = if table.records { "records" } else { "three" };
    let rows_table = library(table, path, options)?;
    println!("layout | readers | row cache | tokens | in cache before | prefetch returned | all read after | read then | hits");
    for _ in 0..options.reps {
        let rows = random_rows(table, options.tokens * ROWS_PER_TOKEN, &mut state);
        let pieces = table.pieces(&rows);
        let (pages, there) = pages_of(&pieces, &table.resident(options.evict)?);
        let before = rows_table.cache_use().map_or(0, |used| used.hits);
        let start = Instant::now();
        let ahead = rows_table.prefetch(&rows);
        let returned = start.elapsed().as_secs_f64();
        ahead.wait()?;
        let all = start.elapsed().as_secs_f64();
        let start = Instant::now();
        std::hint::black_box(rows_table.read(&rows)?.len());
        let then = start.elapsed().as_secs_f64();
        let hits = rows_table.cache_use().map_or(0, |used| used.hits) - before;
        println!(
            "{layout} | {:2} | {:8} | {:5} | {:5.1} % | {:7.4} ms | {:9.3} ms | {:8.3} ms | {hits} of {}",
            options.threads,
            options.cache,
            options.tokens,
            there as f64 / pages as f64 * 100.0,
            returned * 1e3,
            all * 1e3,
            then * 1e3,
            rows.len()
        );
    }
    Ok(())
}

/// Whether a small read every 10 ms keeps the disk from answering a token's reads late: steps
/// 24 ms apart, each reading the rows of one token for the first time through the library, in
/// blocks with and without the small reads.
fn awake(table: &Table, path: &Path, options: &Options) -> Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut state = options.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let rows_table = library(table, path, options)?;
    let step = std::time::Duration::from_millis(if options.pause == 0 { 24 } else { options.pause });
    let (blocks, steps) = (options.reps.max(4), 60);
    let mut times = [Vec::new(), Vec::new()];
    for block in 0..2 * blocks {
        let kept = block % 2 == 1;
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| -> Result<()> {
            if kept {
                let (stop, file) = (&stop, &table.uncached[0]);
                let size = file.metadata().map_err(failed)?.len();
                scope.spawn(move || {
                    let mut seed = 0x1234_5678_9ABC_DEF1u64;
                    let mut page = vec![0u8; 4096];
                    while !stop.load(Ordering::Relaxed) {
                        let offset = next(&mut seed) % (size / 4096 - 1) * 4096;
                        let _ = file.read_exact_at(&mut page, offset);
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                });
            }
            let mut at = Instant::now();
            for _ in 0..steps {
                let rows = random_rows(table, ROWS_PER_TOKEN, &mut state);
                at += step;
                std::thread::sleep(at.saturating_duration_since(Instant::now()));
                let start = Instant::now();
                std::hint::black_box(rows_table.read(&rows)?.len());
                times[kept as usize].push(start.elapsed().as_secs_f64());
            }
            stop.store(true, Ordering::Relaxed);
            Ok(())
        })?;
    }
    println!(
        "{} readers, a token's rows every {} ms, {} steps each way",
        options.threads,
        step.as_millis(),
        blocks * steps
    );
    println!("small reads every 10 ms | least | median | 9 in 10 under | most | mean");
    for (what, times) in ["no", "yes"].into_iter().zip(&mut times) {
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        let (least, middle, most_often, most) = median(times);
        println!(
            "{what} | {:7.4} ms | {:7.4} ms | {:7.4} ms | {:7.4} ms | {:7.4} ms",
            least * 1e3,
            middle * 1e3,
            most_often * 1e3,
            most * 1e3,
            mean * 1e3
        );
    }
    Ok(())
}

/// How many of a stream of rows (16 a token, as `token_statistics.py --rows` writes them: 64-bit
/// numbers) a row cache has when they are asked for, by its size and by the places a row can be
/// kept in, the one asked for longest ago giving way: the library's rule, a token a call.
fn simulate(stream: &Path) -> Result<()> {
    let bytes = std::fs::read(stream).map_err(failed)?;
    let rows: Vec<u64> = bytes.chunks_exact(8).map(|row| u64::from_le_bytes(row.try_into().unwrap())).collect();
    println!("{} rows asked for, {} tokens", rows.len(), rows.len() / ROWS_PER_TOKEN);
    println!("rows that fit | MiB of rows | 1 place | 2 places | 4 places | 8 places | ns a row looked up, 4 places");
    for bits in [16u32, 18, 19, 20, 21, 22] {
        let slots = 1usize << bits;
        let mut line = format!("2^{bits} | {:4.0}", (slots * RECORD as usize) as f64 / (1 << 20) as f64);
        let mut took = 0.0;
        for ways in [1usize, 2, 4, 8] {
            let sets = (slots / ways) as u64;
            let (mut tags, mut used) = (vec![0u64; slots], vec![0u32; slots]);
            let mut hits = 0u64;
            let start = Instant::now();
            for (call, token) in rows.chunks(ROWS_PER_TOKEN).enumerate() {
                let call = call as u32 + 1;
                for &row in token {
                    let mixed = row.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                    let set = ((mixed * sets) >> 32) as usize * ways;
                    let slot = match tags[set..set + ways].iter().position(|&tag| tag == row + 1) {
                        Some(way) => {
                            hits += 1;
                            set + way
                        }
                        None => {
                            let free = tags[set..set + ways].iter().position(|&tag| tag == 0);
                            let way = free.unwrap_or_else(|| {
                                (0..ways).max_by_key(|way| call.wrapping_sub(used[set + way])).unwrap_or(0)
                            });
                            tags[set + way] = row + 1;
                            set + way
                        }
                    };
                    used[slot] = call;
                }
            }
            if ways == 4 {
                took = start.elapsed().as_secs_f64() * 1e9 / rows.len() as f64;
            }
            line += &format!(" | {:5.2} %", hits as f64 / rows.len() as f64 * 100.0);
        }
        println!("{line} | {took:5.1}");
    }
    Ok(())
}

/// Writes the table as one record per row with the library, says how long it took, and compares
/// rows of the file written with the same rows of the table.
fn convert(table: &Table, path: &Path, to: &Path) -> Result<()> {
    let options = options(&[])?;
    let from = library(table, path, &options)?;
    let start = Instant::now();
    from.write_records(to)?;
    let size = std::fs::metadata(to).map_err(failed)?.len();
    println!(
        "{} rows, {:.2} GiB, written in {:.1} s",
        table.rows(),
        size as f64 / (1u64 << 30) as f64,
        start.elapsed().as_secs_f64()
    );
    let written = library(&Table::open(to)?, to, &options)?;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rows = random_rows(table, 1 << 16, &mut state);
    rows.extend([0, table.rows() - 1]);
    let (theirs, ours) = (from.read(&rows)?, written.read(&rows)?);
    let packed = |rows: &mlx_rt::Rows| -> Result<(Vec<u32>, Vec<u16>)> {
        let unpacked: Vec<Bf16> = rows.unpack_on_host()?.to_vec()?;
        Ok((rows.arrays()?.0.to_vec()?, unpacked.iter().map(|value| value.to_bits()).collect()))
    };
    match packed(&theirs)? == packed(&ours)? {
        true => println!("{} rows of the file are those of the table, to the bit", rows.len()),
        false => return Err(Error::new("the rows of the file written are not those of the table")),
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let number = |text: &str| text.parse::<f64>().map_err(|_| Error::new(format!("{text} is not a number")));
    match args[..] {
        ["make", dir, gib] => make(Path::new(dir), number(gib)?),
        ["ballast", gib, seconds] => {
            ballast(number(gib)?, number(seconds)? as u64);
            Ok(())
        }
        ["resident", path] => resident(&Table::open(Path::new(path))?),
        ["cold", path, ref rest @ ..] => cold(&Table::open(Path::new(path))?, &options(rest)?),
        ["gap", path, ref rest @ ..] => gap(&Table::open(Path::new(path))?, &options(rest)?),
        ["warm", path, ref rest @ ..] => warm(&Table::open(Path::new(path))?, &options(rest)?),
        ["unpack", path, ref rest @ ..] => unpack(&Table::open(Path::new(path))?, Path::new(path), &options(rest)?),
        ["lib-cold", path, ref rest @ ..] => {
            library_cold(&Table::open(Path::new(path))?, Path::new(path), &options(rest)?)
        }
        ["lib-warm", path, ref rest @ ..] => {
            library_warm(&Table::open(Path::new(path))?, Path::new(path), &options(rest)?)
        }
        ["lib-token", path, ref rest @ ..] => {
            library_token(&Table::open(Path::new(path))?, Path::new(path), &options(rest)?)
        }
        ["lib-ahead", path, ref rest @ ..] => {
            library_ahead(&Table::open(Path::new(path))?, Path::new(path), &options(rest)?)
        }
        ["awake", path, ref rest @ ..] => awake(&Table::open(Path::new(path))?, Path::new(path), &options(rest)?),
        ["simulate", stream] => simulate(Path::new(stream)),
        ["convert", path, to] => convert(&Table::open(Path::new(path))?, Path::new(path), Path::new(to)),
        _ => Err(Error::new(
            "usage: ngram_rows_bench make|cold|warm|gap|unpack|resident|ballast|lib-cold|lib-warm|lib-token|lib-ahead|awake|simulate|convert ...; see the first lines of the file",
        )),
    }
}
