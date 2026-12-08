//! How fast rows come out of a table that stays on disk (`mlx_rt::RowTable`): a quantized table of
//! 128 features in 4 bits in groups of 32 (80 bytes a row: 64 of packed elements, 8 of scales, 8
//! of biases), in parts, as a hashed embedding of many gigabytes is stored; 16 rows per token.
//!
//! ```sh
//! cargo run --release -p mlx-rt --example rows_bench -- make <directory> <GiB>
//! cargo run --release -p mlx-rt --example rows_bench -- run <directory>
//! ```
//!
//! `make` writes the table (random bytes; scales and biases of a sane size) as one safetensors
//! file. `run` prints, for each number of tokens and of readers, the time to read 16 rows per token
//! that are not in the file cache, the time to read the same rows again, and the time MLX takes to
//! unpack them, each for three sets of random rows. Before a cold read the file is put out of the
//! file cache the way a process without privileges can (`msync` with `MS_INVALIDATE` on a shared
//! mapping) and the share of it still resident is printed.
use std::ffi::c_void;
use std::fs::File;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::time::Instant;

use mlx_rt::{Error, Quantization, Result, StoredArrays};

const PARTS: u64 = 16;
const ROWS_PER_TOKEN: usize = 16;
const SCHEME: Quantization = Quantization::Affine { group_size: 32, bits: 4 };

/// xorshift64*: the next of a sequence of numbers that look random.
fn next(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

fn failed(e: std::io::Error) -> Error {
    Error::new(e.to_string())
}

fn make(dir: &Path, gib: f64) -> Result<()> {
    let rows = ((gib * (1u64 << 30) as f64) as u64 / 80 / PARTS).max(1);
    let mut entries = serde_json::Map::new();
    let mut at = 0u64;
    for part in 0..PARTS {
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
    let mut file = std::io::BufWriter::new(File::create(dir.join("table.safetensors")).map_err(failed)?);
    file.write_all(&(header.len() as u64).to_le_bytes()).map_err(failed)?;
    file.write_all(&header).map_err(failed)?;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut buffer = vec![0u8; 1 << 22];
    for _ in 0..PARTS {
        // packed elements: any bits; scales and biases: bfloat16 values near 0.01 and -0.08
        for (bytes, high) in [(rows * 64, None), (rows * 8, Some(0x3C)), (rows * 8, Some(0xBD))] {
            let mut left = bytes as usize;
            while left > 0 {
                let now = left.min(buffer.len());
                for chunk in buffer[..now].chunks_mut(8) {
                    let mut word = next(&mut state).to_le_bytes();
                    if let Some(high) = high {
                        (word[1], word[3], word[5], word[7]) = (high, high, high, high);
                    }
                    chunk.copy_from_slice(&word[..chunk.len()]);
                }
                file.write_all(&buffer[..now]).map_err(failed)?;
                left -= now;
            }
        }
    }
    file.flush().map_err(failed)?;
    println!(
        "{} rows in {PARTS} parts, {:.2} GiB",
        rows * PARTS,
        (at + header.len() as u64) as f64 / (1u64 << 30) as f64
    );
    Ok(())
}

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn msync(addr: *mut c_void, len: usize, flags: i32) -> i32;
    fn mincore(addr: *const c_void, len: usize, vec: *mut u8) -> i32;
}

/// Puts the file out of the file cache and returns the share of its pages still resident.
fn evict(path: &Path) -> Result<f64> {
    const PROT_READ: i32 = 1;
    const MAP_SHARED: i32 = 1;
    const MS_INVALIDATE: i32 = 2;
    let file = File::open(path).map_err(failed)?;
    let len = file.metadata().map_err(failed)?.len() as usize;
    let page = mlx_rt::page_size();
    let mut resident = vec![0u8; len.div_ceil(page)];
    // SAFETY: a read-only shared mapping of a file that stays open, unmapped before returning
    unsafe {
        let addr = mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0);
        if addr as isize == -1 {
            return Err(Error::new("mmap failed"));
        }
        msync(addr, len, MS_INVALIDATE);
        mincore(addr, len, resident.as_mut_ptr());
        munmap(addr, len);
    }
    Ok(resident.iter().filter(|&&page| page & 1 != 0).count() as f64 / resident.len() as f64)
}

fn run(dir: &Path) -> Result<()> {
    let path = dir.join("table.safetensors");
    let stored = StoredArrays::open(&[&path])?;
    let parts: Vec<String> = (0..PARTS).map(|part| format!("table.shards.{part}")).collect();
    let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    println!("tokens | rows | readers | set | resident before | cold read | cached read | unpack | cold rows/s | cached rows/s");
    for readers in [1, 4, 16] {
        let table = stored.quantized_table(&parts, SCHEME)?.with_readers(readers);
        // the kernels MLX compiles at first use are not what is measured
        table.take(&[0, 1])?.eval()?;
        for tokens in [1usize, 16, 256, 4096] {
            for set in 0..3 {
                let count = tokens * ROWS_PER_TOKEN;
                let rows: Vec<u64> = (0..count).map(|_| next(&mut state) % table.rows()).collect();
                let resident = evict(&path)?;
                let start = Instant::now();
                let cold_rows = table.read(&rows)?;
                let cold = start.elapsed().as_secs_f64();
                let start = Instant::now();
                let again = table.read(&rows)?;
                let cached = start.elapsed().as_secs_f64();
                let start = Instant::now();
                again.unpack()?.eval()?;
                let unpack = start.elapsed().as_secs_f64();
                drop(cold_rows);
                println!(
                    "{tokens:6} | {count:6} | {readers:2} | {set} | {:5.2} % | {:9.3} ms | {:9.3} ms | {:8.3} ms | {:9.0} | {:9.0}",
                    resident * 100.0,
                    cold * 1e3,
                    cached * 1e3,
                    unpack * 1e3,
                    count as f64 / cold,
                    count as f64 / cached
                );
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["make", dir, gib] => make(Path::new(dir), gib.parse().map_err(|_| Error::new("the size in GiB"))?),
        ["run", dir] => run(Path::new(dir)),
        _ => Err(Error::new("usage: rows_bench make <directory> <GiB> | rows_bench run <directory>")),
    }
}
