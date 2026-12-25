//! How fast the disk tier of the prefix cache writes block files and reads them back, beside
//! reading the same files with nothing done to their bytes: what the tier's checksum and its
//! copies cost.
//!
//! ```sh
//! cargo run --release -p mlx-rt --example disk_tier_bench -- <directory> [--mib 64] [--files 48] [--rounds 5]
//! ```
//!
//! It writes `files` files of `mib` MiB each (a snapshot of a hybrid model's state is tens of
//! MiB, a block of keys and values about one) into a directory of its own under `<directory>`,
//! then for each round reads them all back through the tier ([`DiskTier::load`]: the file read
//! into page-aligned memory, its checksum checked, the arrays wrapped) and all again with
//! `std::fs::read`. It prints one line of JSON: the GiB per second of the writes, and of each
//! round's reads. The files stay in the system's file cache between the rounds, so the reads
//! are those of files just written or read, not of a cold disk. The directory is removed at the
//! end.
use std::path::PathBuf;
use std::time::Instant;

use mlx_rt::serve::{BlockName, DiskTier};
use mlx_rt::{Array, Dtype, Error, Result};

const GIB: f64 = (1u64 << 30) as f64;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let root = PathBuf::from(args.next().ok_or_else(|| Error::new("the first argument is a directory"))?);
    let (mut mib, mut files, mut rounds) = (64usize, 48usize, 5usize);
    while let Some(flag) = args.next() {
        let value = args.next().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0);
        let value = value.ok_or_else(|| Error::new(format!("{flag} takes a number above 0")))?;
        match flag.as_str() {
            "--mib" => mib = value,
            "--files" => files = value,
            "--rounds" => rounds = value,
            other => return Err(Error::new(format!("unknown argument {other}"))),
        }
    }
    let dir = root.join(format!("mlx-rt-disk-tier-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let len = mib << 20;
    let total = (files * len) as u64;
    let disk = DiskTier::open(&dir, 2 * total + (1 << 20))?;
    let fingerprint = [9u8; 16];
    let name = |i: usize| BlockName((i as u128 + 1).to_le_bytes());
    // bytes that differ from file to file and are not all alike
    let mut bytes = vec![0u8; len];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for chunk in bytes.chunks_mut(8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        chunk.copy_from_slice(&state.to_le_bytes()[..chunk.len()]);
    }
    let mut written = 0.0;
    for i in 0..files {
        bytes[..8].copy_from_slice(&(i as u64).to_le_bytes());
        let array = Array::from_slice(&bytes, &[len as i32])?;
        array.eval()?;
        let start = Instant::now();
        disk.save(&name(i), fingerprint, &[array])?;
        written += start.elapsed().as_secs_f64();
    }
    let paths: Vec<PathBuf> = (0..files).filter_map(|i| disk.path(&name(i))).collect();
    if paths.len() != files {
        return Err(Error::new(format!("{} of {files} files were written", paths.len())));
    }
    let (mut tier, mut plain) = (Vec::new(), Vec::new());
    for _ in 0..rounds {
        let start = Instant::now();
        for i in 0..files {
            let arrays = disk.load(&name(i), fingerprint)?.ok_or_else(|| Error::new("a file was not read back"))?;
            if arrays.len() != 1 || arrays[0].dtype() != Some(Dtype::Uint8) || arrays[0].shape() != [len as i32] {
                return Err(Error::new("a file came back as other arrays"));
            }
        }
        tier.push(total as f64 / GIB / start.elapsed().as_secs_f64());
        let start = Instant::now();
        for path in &paths {
            let read = std::fs::read(path).map_err(|e| Error::new(e.to_string()))?;
            std::hint::black_box(&read);
        }
        plain.push(total as f64 / GIB / start.elapsed().as_secs_f64());
    }
    let rounded = |values: &[f64]| values.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>().join(", ");
    println!(
        "{{\"mib\": {mib}, \"files\": {files}, \"write_gib_s\": {:.2}, \"tier_read_gib_s\": [{}], \"plain_read_gib_s\": [{}]}}",
        total as f64 / GIB / written,
        rounded(&tier),
        rounded(&plain)
    );
    drop(disk);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
