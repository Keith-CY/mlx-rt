//! The disk tier of the batcher's cache: block files written and read back to the same bits, bad
//! files treated as misses, the size limit, the index rebuilt at start, and a codec.
use std::path::PathBuf;
use std::sync::Arc;

use mlx_rt::serve::{BlockCodec, BlockName, DiskTier};
use mlx_rt::{random, Array, Dtype, Result};

/// A directory of its own under the system's temporary directory, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("mlx-rt-disk-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn arrays(seed: u64) -> Vec<Array> {
    let key = random::key(seed).unwrap();
    let a = random::normal(&[2, 8, 32], Dtype::Float32, 0.0, 1.0, Some(&key)).unwrap();
    vec![a.clone(), a.astype(Dtype::Bfloat16).unwrap(), a.astype(Dtype::Float16).unwrap().reshape(&[16, 32]).unwrap()]
}

fn bits(array: &Array) -> (Option<Dtype>, Vec<i32>, Vec<u8>) {
    (array.dtype(), array.shape().to_vec(), array.view(Dtype::Uint8).unwrap().to_vec::<u8>().unwrap())
}

fn same(a: &[Array], b: &[Array]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!(bits(a), bits(b));
    }
}

const PRINT: [u8; 16] = [3; 16];

#[test]
fn blocks_come_back_to_the_same_bits_even_after_a_restart() {
    let dir = Scratch::new("round");
    let name = BlockName([1; 16]);
    let written = arrays(1);
    {
        let disk = DiskTier::open(&dir.0, 1 << 20).unwrap();
        disk.save(&name, PRINT, &written).unwrap();
        assert_eq!(disk.len(), 1);
        same(&disk.load(&name, PRINT).unwrap().unwrap(), &written);
        // another model's fingerprint: a miss
        assert!(disk.load(&name, [4; 16]).unwrap().is_none());
        assert_eq!(disk.len(), 0, "the file of another fingerprint is removed");
        disk.save(&name, PRINT, &written).unwrap();
    }
    let disk = DiskTier::open(&dir.0, 1 << 20).unwrap();
    assert_eq!(disk.contains(&name), Some(false));
    same(&disk.load(&name, PRINT).unwrap().unwrap(), &written);
}

#[test]
fn a_corrupted_file_is_a_miss() {
    let dir = Scratch::new("corrupt");
    let disk = DiskTier::open(&dir.0, 1 << 20).unwrap();
    for (n, cut) in [(1u8, false), (2, true)] {
        let name = BlockName([n; 16]);
        disk.save(&name, PRINT, &arrays(n as u64)).unwrap();
        let path = disk.path(&name).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        if cut {
            bytes.truncate(bytes.len() - 10);
        } else {
            // one bit of the last value
            let last = bytes.len() - 1;
            bytes[last] ^= 1;
        }
        std::fs::write(&path, bytes).unwrap();
        assert!(disk.load(&name, PRINT).unwrap().is_none());
        assert!(!path.exists());
    }
    assert!(disk.is_empty());
}

#[test]
fn the_least_recently_used_files_go_first() {
    let dir = Scratch::new("limit");
    let probe = DiskTier::open(dir.0.join("probe"), 1 << 20).unwrap();
    probe.save(&BlockName([0; 16]), PRINT, &arrays(0)).unwrap();
    let one = probe.bytes();
    let disk = DiskTier::open(dir.0.join("tier"), 2 * one + one / 2).unwrap();
    let (a, b, c) = (BlockName([1; 16]), BlockName([2; 16]), BlockName([3; 16]));
    disk.save(&a, PRINT, &arrays(1)).unwrap();
    disk.save(&b, PRINT, &arrays(2)).unwrap();
    // a used again: b is the oldest
    assert!(disk.load(&a, PRINT).unwrap().is_some());
    disk.save(&c, PRINT, &arrays(3)).unwrap();
    assert_eq!((disk.contains(&a), disk.contains(&b), disk.contains(&c)), (Some(false), None, Some(false)));
    assert!(disk.bytes() <= 2 * one + one / 2);
}

/// Not a cipher: enough to show the bytes pass through the codec both ways.
struct Flip;

impl BlockCodec for Flip {
    fn seal(&self, bytes: Vec<u8>) -> Result<Vec<u8>> {
        Ok(bytes.into_iter().map(|b| b ^ 0x5a).collect())
    }

    fn open(&self, bytes: Vec<u8>) -> Result<Vec<u8>> {
        self.seal(bytes)
    }
}

#[test]
fn a_codec_transforms_the_files() {
    let dir = Scratch::new("codec");
    let name = BlockName([9; 16]);
    let written = arrays(9);
    let sealed = DiskTier::with_codec(&dir.0, 1 << 20, Arc::new(Flip)).unwrap();
    sealed.save(&name, PRINT, &written).unwrap();
    let bytes = std::fs::read(sealed.path(&name).unwrap()).unwrap();
    assert!(!bytes.windows(12).any(|w| w == b"__metadata__"), "the header is sealed");
    same(&sealed.load(&name, PRINT).unwrap().unwrap(), &written);
    drop(sealed);
    // without the codec the file is a miss
    let plain = DiskTier::open(&dir.0, 1 << 20).unwrap();
    assert!(plain.load(&name, PRINT).unwrap().is_none());
}
