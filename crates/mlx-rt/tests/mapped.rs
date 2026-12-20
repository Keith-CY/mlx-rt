//! Rows computed with where they lie in a file (`StoredArrays::pack_rows`, `MappedPool`) against
//! the same rows of the arrays loaded whole.
use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rt::{
    load_safetensors, random, save_safetensors, Array, Dtype, MappedPool, MappedReading, MappedReads, StoredArrays,
};

/// A directory of this test's own under the system's temporary one, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mlx-rt-mapped-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn normal(shape: &[i32], seed: u64, dtype: Dtype) -> Array {
    random::normal(shape, Dtype::Float32, 0.0, 1.0, Some(&random::key(seed).unwrap())).unwrap().astype(dtype).unwrap()
}

/// A checkpoint of two arrays of `rows` rows, one of which fills no whole number of pages a row,
/// packed into a file of rows: the directory, the arrays as loaded whole, and the file.
fn packed(name: &str, rows: i32) -> (Scratch, HashMap<String, Array>, PathBuf) {
    let scratch = Scratch::new(name);
    let mut arrays = HashMap::new();
    arrays.insert("a.weight".to_string(), normal(&[rows, 24, 700], 1, Dtype::Float32));
    arrays.insert("a.scales".to_string(), normal(&[rows, 5, 3], 2, Dtype::Bfloat16));
    let checkpoint = scratch.0.join("model.safetensors");
    save_safetensors(&checkpoint, &arrays, &HashMap::new()).unwrap();
    let file = scratch.0.join("a.rows");
    StoredArrays::open(&[&checkpoint]).unwrap().pack_rows(&["a.weight", "a.scales"], &file).unwrap();
    let (arrays, _) = load_safetensors(&checkpoint).unwrap();
    (scratch, arrays, file)
}

fn same(got: &Array, expected: &Array, what: &str) {
    assert_eq!(got.shape(), expected.shape(), "{what}");
    assert_eq!(got.dtype(), expected.dtype(), "{what}");
    let bits =
        |array: &Array| -> Vec<f32> { array.astype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap().to_vec().unwrap() };
    assert!(bits(got).iter().zip(bits(expected)).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}");
}

#[test]
fn rows_are_the_arrays_rows_without_a_copy() {
    let (_scratch, arrays, file) = packed("rows", 6);
    let pool = MappedPool::new(u64::MAX);
    let rows = pool.open(&file).unwrap();
    assert_eq!(rows.rows(), 6);
    assert_eq!(rows.names(), ["a.weight", "a.scales"]);
    for row in [5, 0, 3, 0] {
        let pieces = rows.row(row).unwrap();
        same(&pieces[0], &arrays["a.weight"].at(0, row as i32).unwrap(), "weight");
        same(&pieces[1], &arrays["a.scales"].at(0, row as i32).unwrap(), "scales");
        // computed with on the device as any array is
        same(
            &pieces[0].add(&pieces[0]).unwrap(),
            &arrays["a.weight"].at(0, row as i32).unwrap().mul_scalar(2.0).unwrap(),
            "sum",
        );
    }
    let used = pool.used();
    assert_eq!((used.lookups, used.opened, used.let_go, used.copied), (4, 3, 0, 0));
    assert_eq!(used.bytes_mapped, 3 * rows.row_bytes() as u64);
    assert!(rows.row(6).is_err());
    // a row in use is also there as its bytes, the pieces at their places in them
    let places = rows.places();
    assert_eq!((places.len(), places[0]), (2, 0));
    assert!(places[1] >= 24 * 700 * 4 && places[1] % mlx_rt::page_size() == 0);
    assert!(rows.bytes(1).is_none() && rows.bytes(6).is_none());
    if let Some(bytes) = rows.bytes(3) {
        assert_eq!((bytes.shape(), bytes.dtype()), (vec![rows.row_bytes() as i32], Some(Dtype::Uint8)));
        let at = places[1] as i32;
        let scales: Vec<u8> = bytes.slice_axis(0, at, at + 30, 1).unwrap().to_vec().unwrap();
        let stored = arrays["a.scales"].at(0, 3).unwrap().reshape(&[-1]).unwrap().view(Dtype::Uint8).unwrap();
        assert_eq!(scales, stored.to_vec::<u8>().unwrap());
    }
}

#[test]
fn rows_past_the_limit_are_let_go_and_come_back() {
    let (_scratch, arrays, file) = packed("limit", 8);
    let first = MappedPool::new(u64::MAX).open(&file).unwrap().row_bytes() as u64;
    // room for two rows
    let pool = MappedPool::new(2 * first);
    let rows = pool.open(&file).unwrap();
    for row in [0, 1, 2, 3, 0, 1] {
        let pieces = rows.row(row).unwrap();
        same(&pieces[1], &arrays["a.scales"].at(0, row as i32).unwrap(), "scales");
    }
    mlx_rt::synchronize().unwrap();
    let used = pool.used();
    assert_eq!((used.opened, used.let_go), (6, 4));
    assert_eq!(used.bytes_mapped, 2 * first, "rows let go are unmapped once nothing reads them");
    // a row still held by its user stays mapped after the pool lets it go
    let kept = rows.row(7).unwrap();
    rows.row(6).unwrap();
    rows.row(5).unwrap();
    assert_eq!(pool.used().bytes_mapped, 3 * first);
    same(&kept[0], &arrays["a.weight"].at(0, 7).unwrap(), "a row the pool let go");
    drop(kept);
    assert_eq!(pool.used().bytes_mapped, 2 * first);
    // one piece of a row keeps the row's memory, which the pieces share, and reads its own part
    let scales = rows.row(4).unwrap()[1].clone();
    rows.row(3).unwrap();
    rows.row(2).unwrap();
    assert_eq!(pool.used().bytes_mapped, 3 * first);
    same(&scales, &arrays["a.scales"].at(0, 4).unwrap(), "the second piece of a row the pool let go");
    drop(scales);
    mlx_rt::synchronize().unwrap();
    assert_eq!(pool.used().bytes_mapped, 2 * first);
}

#[test]
fn a_file_that_is_not_of_rows_is_refused() {
    let scratch = Scratch::new("refused");
    let file = scratch.0.join("other.rows");
    std::fs::write(&file, vec![7u8; 40000]).unwrap();
    assert!(MappedPool::new(1).open(&file).is_err());
    let (_scratch, _, packed) = packed("short", 3);
    let mut bytes = std::fs::read(&packed).unwrap();
    bytes.truncate(bytes.len() - 1);
    std::fs::write(&file, bytes).unwrap();
    assert!(MappedPool::new(1).open(&file).is_err());
}

/// A checkpoint of two arrays of `rows` rows whose rows fill whole pages (a row of 16 pages and
/// one of 1 where pages are 16 KiB), packed into a file of rows.
fn packed_whole_pages(name: &str, rows: i32) -> (Scratch, HashMap<String, Array>, PathBuf) {
    let scratch = Scratch::new(name);
    let page = mlx_rt::page_size() as i32;
    let mut arrays = HashMap::new();
    arrays.insert("a.weight".to_string(), normal(&[rows, 16, page / 4], 3, Dtype::Float32));
    arrays.insert("a.scales".to_string(), normal(&[rows, 8, page / 16], 4, Dtype::Bfloat16));
    let checkpoint = scratch.0.join("model.safetensors");
    save_safetensors(&checkpoint, &arrays, &HashMap::new()).unwrap();
    let file = scratch.0.join("a.rows");
    StoredArrays::open(&[&checkpoint]).unwrap().pack_rows(&["a.weight", "a.scales"], &file).unwrap();
    let (arrays, _) = load_safetensors(&checkpoint).unwrap();
    (scratch, arrays, file)
}

/// The rows asked for are in the slots the call says, in stacks as long as the slots filled.
fn slots_hold(
    slots: &mlx_rt::MappedSlots,
    arrays: &HashMap<String, Array>,
    rows: &[u32],
    what: &str,
) -> (Vec<u32>, Vec<Array>) {
    let placed = slots.place(rows).unwrap();
    assert_eq!(placed.slots.len(), rows.len(), "{what}");
    let at = Array::from_slice(&placed.slots, &[rows.len() as i32]).unwrap();
    let asked = Array::from_slice(rows, &[rows.len() as i32]).unwrap();
    let mut results = Vec::new();
    for (stack, name) in placed.stacks.iter().zip(["a.weight", "a.scales"]) {
        assert!(placed.slots.iter().all(|&slot| (slot as i32) < stack.shape()[0]), "{what}");
        let picked = stack.take(&at, 0).unwrap();
        same(&picked, &arrays[name].take(&asked, 0).unwrap(), &format!("{what}: {name}"));
        // a result left to be computed: the slots may not change under it
        let lazy = stack.take(&at, 0).unwrap().add(&stack.take(&at, 0).unwrap()).unwrap();
        slots.read_by(&lazy).unwrap();
        results.push(lazy);
    }
    (placed.slots.clone(), results)
}

#[test]
fn rows_in_slots_are_picked_by_their_slots() {
    for (whole_pages, copied) in [(true, false), (true, true), (false, false)] {
        let (_scratch, arrays, file) = match whole_pages {
            true => packed_whole_pages(&format!("slots-{copied}"), 12),
            false => packed("slots-part", 12),
        };
        let pool = MappedPool::new(0);
        let rows = pool.open(&file).unwrap();
        let slots = rows.slots(4, copied).unwrap();
        let what = format!("whole pages {whole_pages}, copies asked for {copied}");
        // rows that fill whole pages lie where the file has them unless copies are asked for
        assert_eq!(slots.lying(), whole_pages && !copied, "{what}");
        assert_eq!(slots.keep(), 4);
        let mut pending = Vec::new();
        let mut expected = Vec::new();
        // fewer rows than slots, rows that stay, rows that take the place of the oldest, a row
        // asked for twice, and more rows than are kept
        for asked in [
            vec![3u32, 7],
            vec![7, 1],
            vec![0, 3, 7, 1],
            vec![5, 5, 1],
            vec![9, 10, 11, 2],
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            vec![11],
            vec![11, 4, 8, 0, 6],
            vec![2, 3],
        ] {
            let (placed, lazy) = slots_hold(&slots, &arrays, &asked, &what);
            let mut distinct = placed.clone();
            distinct.sort_unstable();
            distinct.dedup();
            let mut rows_asked = asked.clone();
            rows_asked.sort_unstable();
            rows_asked.dedup();
            assert_eq!(distinct.len(), rows_asked.len(), "{what}: a slot a row");
            let at = Array::from_slice(&asked, &[asked.len() as i32]).unwrap();
            for (result, name) in lazy.into_iter().zip(["a.weight", "a.scales"]) {
                expected.push(arrays[name].take(&at, 0).unwrap().mul_scalar(2.0).unwrap());
                pending.push(result);
            }
        }
        // what was left to compute was computed from the rows its slots had then
        for (i, (got, expected)) in pending.iter().zip(&expected).enumerate() {
            same(got, expected, &format!("{what}: result {i}"));
        }
        let used = pool.used();
        assert_eq!(used.copied, 0, "{what}: MLX takes a stack as it is");
        assert!(used.opened > 12 && used.let_go > 0, "{what}: {used:?}");
        // two rows are asked for last: the slots kept are filled, and no more
        assert_eq!(used.bytes_mapped, 4 * rows.row_bytes() as u64, "{what}");
    }
}

/// Slots another table of the pool filled past what it keeps are given up when the next table
/// places its rows.
#[test]
fn slots_past_what_is_kept_go_at_the_next_call() {
    let (_first, arrays, file) = packed_whole_pages("slots-wide-a", 10);
    let (_second, others, other_file) = packed_whole_pages("slots-wide-b", 10);
    let pool = MappedPool::new(0);
    let (a, b) = (pool.open(&file).unwrap(), pool.open(&other_file).unwrap());
    let record = a.row_bytes() as u64;
    let (a, b) = (a.slots(2, false).unwrap(), b.slots(3, false).unwrap());
    slots_hold(&a, &arrays, &[0, 1, 2, 3, 4, 5, 6, 7, 8], "nine rows of ten");
    assert_eq!(pool.used().bytes_mapped, 9 * record);
    slots_hold(&b, &others, &[4], "a row of the other table");
    assert_eq!(pool.used().bytes_mapped, (2 + 1) * record);
    slots_hold(&a, &arrays, &[8, 9], "two rows after nine");
    slots_hold(&b, &others, &[1, 2, 3, 5, 6], "five rows where three are kept");
    slots_hold(&a, &arrays, &[9], "a row kept");
    assert_eq!(pool.used().bytes_mapped, (2 + 3) * record);
    assert!(a.place(&[10]).is_err());
}

/// Slots that keep nothing hold rows for the calls that ask, and the pool gives them up when it
/// is told that what follows takes no slots; rows read one by one stay.
#[test]
fn slots_that_keep_nothing_are_given_up() {
    let (_scratch, arrays, file) = packed_whole_pages("slots-none", 10);
    let pool = MappedPool::new(0);
    let rows = pool.open(&file).unwrap();
    let record = rows.row_bytes() as u64;
    let slots = rows.slots(0, false).unwrap();
    assert_eq!(slots.keep(), 0);
    let (_, lazy) = slots_hold(&slots, &arrays, &[1, 4, 6], "three rows");
    assert_eq!(pool.used().bytes_mapped, 3 * record);
    pool.trim_slots().unwrap();
    assert_eq!(pool.used().bytes_mapped, 0);
    // what was left to compute was computed before the slots went
    let at = Array::from_slice(&[1u32, 4, 6], &[3]).unwrap();
    for (result, name) in lazy.iter().zip(["a.weight", "a.scales"]) {
        same(result, &arrays[name].take(&at, 0).unwrap().mul_scalar(2.0).unwrap(), name);
    }
    let row = rows.row(2).unwrap();
    slots_hold(&slots, &arrays, &[6, 2], "rows after the slots were given up");
    assert_eq!(pool.used().bytes_mapped, (1 + 2) * record);
    pool.trim_slots().unwrap();
    assert_eq!(pool.used().bytes_mapped, record);
    same(&row[0], &arrays["a.weight"].at(0, 2).unwrap(), "the row read alone");
    // nothing to give up is nothing done
    pool.trim_slots().unwrap();
    assert_eq!(pool.used().bytes_mapped, record);
}

use std::ffi::c_void;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn msync(addr: *mut c_void, len: usize, flags: i32) -> i32;
}

/// Asks the system to give up its copy of `file`. It may keep some of it.
fn given_up(file: &std::path::Path) {
    use std::os::fd::AsRawFd;
    let opened = std::fs::File::open(file).unwrap();
    opened.sync_all().unwrap();
    let len = opened.metadata().unwrap().len() as usize;
    // PROT_READ, MAP_SHARED; MS_INVALIDATE
    let base = unsafe { mmap(std::ptr::null_mut(), len, 1, 1, opened.as_raw_fd(), 0) };
    assert_ne!(base as isize, -1);
    unsafe { msync(base, len, 2) };
    unsafe { munmap(base, len) };
}

/// With `count`, the rows taken into use are looked up in the file cache, each once; without
/// it nothing is.
#[test]
fn rows_taken_into_use_are_looked_up_in_the_file_cache() {
    let (_scratch, arrays, file) = packed_whole_pages("looked", 12);
    let pool = MappedPool::new(u64::MAX);
    let rows = pool.open(&file).unwrap();
    rows.row(0).unwrap();
    assert_eq!(pool.reads(), MappedReads::default(), "nothing is looked up unless asked");
    pool.set_reading(MappedReading { count: true, ..Default::default() });
    assert!(pool.reading().count);
    // read whole, the file is in the cache
    std::fs::read(&file).unwrap();
    let all: Vec<u32> = (0..12).collect();
    assert_eq!(rows.cached(&all).unwrap(), 12);
    assert_eq!(rows.cached(&[3, 3, 7]).unwrap(), 2, "a row counts once");
    assert!(rows.cached(&[12]).is_err());
    assert_eq!(pool.reads(), MappedReads::default(), "a question is not a row taken into use");
    rows.row(1).unwrap();
    let reads = pool.reads();
    assert_eq!((reads.checked, reads.cached, reads.pages_missing), (1, 1, 0));
    // rows 0 and 1 are in use, and are not looked up again
    assert_eq!(rows.bring(&[0, 1, 2, 3, 5]).unwrap(), 0);
    assert_eq!(pool.reads().checked, 4);
    rows.row(2).unwrap();
    rows.row(3).unwrap();
    assert_eq!(pool.reads().checked, 4, "a row looked up with others is not looked up alone");
    rows.row(8).unwrap();
    assert_eq!(pool.reads().checked, 5);
    assert_eq!(pool.reads().cached, 5);

    // what the system gave up is found missing, and computed all the same
    given_up(&file);
    let left = rows.cached(&[9, 10, 11]).unwrap();
    let slots = rows.slots(4, false).unwrap();
    let before = pool.reads();
    slots_hold(&slots, &arrays, &[9, 10, 11], "rows the system may have given up");
    let after = pool.reads();
    assert_eq!(after.checked - before.checked, 3);
    assert_eq!(after.cached - before.cached, left as u64);
    assert_eq!(after.pages_missing > before.pages_missing, left < 3);
    assert_eq!(rows.cached(&[9, 10, 11]).unwrap(), 3, "rows computed are in the cache");
}

/// A row found in the file cache is not looked up again at once.
#[test]
fn a_row_found_in_the_file_cache_is_not_looked_up_again_at_once() {
    let (_scratch, _arrays, file) = packed_whole_pages("recent", 4);
    // every row is let go when the next is taken
    let pool = MappedPool::new(0);
    let rows = pool.open(&file).unwrap();
    pool.set_reading(MappedReading { count: true, ..Default::default() });
    std::fs::read(&file).unwrap();
    for row in [0, 1, 0, 1, 2] {
        rows.row(row).unwrap();
    }
    let reads = pool.reads();
    assert_eq!((reads.checked, reads.cached, reads.recent), (3, 3, 2), "{reads:?}");
}

/// With `ahead`, the rows that lack pages in the file cache are read into it before they are
/// used, one by one and in slots, and what is computed from them is what it was.
#[test]
fn rows_not_in_the_file_cache_are_read_before_they_are_used() {
    let (_scratch, arrays, file) = packed_whole_pages("ahead", 12);
    let pool = MappedPool::new(u64::MAX);
    let rows = pool.open(&file).unwrap();
    pool.set_reading(MappedReading { ahead: true, ..Default::default() });
    let all: Vec<u32> = (0..12).collect();
    given_up(&file);
    let left = rows.cached(&all).unwrap() as u64;
    // the rows of a pass together: every one is in the cache after it
    let lacking = rows.bring(&[1, 2, 3, 6]).unwrap() as u64;
    assert_eq!(rows.cached(&[1, 2, 3, 6]).unwrap(), 4);
    let reads = pool.reads();
    assert_eq!(reads.checked, 4);
    assert_eq!(reads.checked - reads.cached, lacking);
    // a request a row that lacked pages, of the pages it lacked
    assert_eq!(reads.requests, lacking);
    assert_eq!(reads.bytes_read, reads.pages_missing * mlx_rt::page_size() as u64);
    assert!(rows.cached(&all).unwrap() as u64 >= left);
    for row in [1usize, 6] {
        same(&rows.row(row).unwrap()[0], &arrays["a.weight"].at(0, row as i32).unwrap(), "a row brought");
    }
    // a row alone
    same(&rows.row(9).unwrap()[1], &arrays["a.scales"].at(0, 9).unwrap(), "a row read alone");
    assert_eq!(pool.reads().checked, 5);
    assert_eq!(rows.cached(&[9]).unwrap(), 1);
    // rows in slots
    given_up(&file);
    let slots = rows.slots(2, false).unwrap();
    let before = pool.reads();
    slots.place(&[10, 11, 4]).unwrap();
    assert_eq!(rows.cached(&[10, 11, 4]).unwrap(), 3, "read before anything is computed from them");
    let after = pool.reads();
    assert_eq!(after.checked - before.checked, 3);
    assert_eq!(after.requests - before.requests, (after.checked - after.cached) - (before.checked - before.cached));
    slots_hold(&slots, &arrays, &[10, 11, 4], "rows read before they were mapped");
    // copies are read by the copying, and not twice
    let copies = rows.slots(2, true).unwrap();
    let before = pool.reads();
    slots_hold(&copies, &arrays, &[0, 5, 7], "rows copied");
    assert_eq!(pool.reads().requests, before.requests);
}

/// With `in_use`, the rows of a pass that are in use already, or in slots, are looked up with
/// the others and read where the system gave up their pages; without it they are left to
/// their page faults. What is computed from them is what it was either way.
#[test]
fn rows_in_use_that_lost_their_pages_are_read_before_they_are_used() {
    let (_scratch, arrays, file) = packed_whole_pages("in-use", 12);
    let asked = [1u32, 2, 3, 6];
    // longer than a row found in the file cache is trusted to be there
    let trusted = std::time::Duration::from_millis(1100);
    for in_use in [false, true] {
        let pool = MappedPool::new(u64::MAX);
        let rows = pool.open(&file).unwrap();
        pool.set_reading(MappedReading { ahead: true, in_use, ..Default::default() });
        rows.bring(&asked).unwrap();
        // taken into use, and kept
        let held: Vec<_> = asked.iter().map(|&row| rows.row(row as usize).unwrap()).collect();
        assert_eq!(pool.reads().in_use, 0, "none was in use when it was first asked for");
        std::thread::sleep(trusted);
        given_up(&file);
        let lacking = (asked.len() - rows.cached(&asked).unwrap()) as u64;
        let before = pool.reads();
        let missing = rows.bring(&asked).unwrap() as u64;
        let after = pool.reads();
        match in_use {
            true => {
                assert_eq!(missing, lacking);
                assert_eq!((after.in_use, after.in_use_missing), (4, lacking), "{after:?}");
                assert_eq!(after.checked - before.checked, 4);
                assert_eq!(after.requests > before.requests, lacking > 0, "read where pages were lacking");
                assert_eq!(rows.cached(&asked).unwrap(), 4, "read before anything is computed from them");
                // found there a moment ago: counted, and not looked up again
                rows.bring(&asked).unwrap();
                let again = pool.reads();
                assert_eq!((again.in_use, again.checked), (8, after.checked), "{again:?}");
                assert_eq!(again.recent - after.recent, 4);
            }
            false => {
                assert_eq!(missing, 0);
                assert_eq!(after, before, "rows in use are not looked up unless asked");
            }
        }
        for (pieces, &row) in held.iter().zip(&asked) {
            same(&pieces[0], &arrays["a.weight"].at(0, row as i32).unwrap(), "a row in use");
            same(&pieces[1], &arrays["a.scales"].at(0, row as i32).unwrap(), "a row in use");
        }
        assert_eq!(pool.used().opened, 4, "nothing was taken into use twice");

        // rows that kept their slots
        let slots = rows.slots(4, false).unwrap();
        assert!(slots.lying());
        slots_hold(&slots, &arrays, &[10, 11, 4], "rows placed");
        std::thread::sleep(trusted);
        given_up(&file);
        let lacking = (3 - rows.cached(&[10, 11, 4]).unwrap()) as u64;
        let before = pool.reads();
        slots.place(&[10, 11, 4]).unwrap();
        let after = pool.reads();
        match in_use {
            true => {
                assert_eq!((after.in_use - before.in_use, after.in_use_missing - before.in_use_missing), (3, lacking));
                assert_eq!(after.checked - before.checked, 3);
                assert_eq!(rows.cached(&[10, 11, 4]).unwrap(), 3, "read before anything is computed from them");
            }
            false => assert_eq!(after, before, "rows in slots are not looked up unless asked"),
        }
        slots_hold(&slots, &arrays, &[10, 11, 4], "rows that kept their slots");
    }
}

/// Rows asked for ahead of their use come into the file cache without being taken into use,
/// those no thread got to in time are dropped, and the rows computed after are the rows.
#[test]
fn rows_asked_for_ahead_are_read_and_change_nothing() {
    use std::time::{Duration, Instant};
    let (_scratch, arrays, file) = packed_whole_pages("ahead-of-use", 12);
    let pool = MappedPool::new(u64::MAX);
    let rows = pool.open(&file).unwrap();
    let in_use = rows.row(3).unwrap();
    given_up(&file);
    rows.ahead(&[0, 1, 2, 3, 7, 7, 9], Duration::from_secs(30)).unwrap();
    let asked = [0u32, 1, 2, 7, 9];
    let at = Instant::now();
    while rows.cached(&asked).unwrap() < 5 && at.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(rows.cached(&asked).unwrap(), 5);
    let reads = pool.reads();
    // the row in use is not asked for, and a row asked for twice is asked for once
    assert_eq!((reads.ahead, reads.late, reads.checked), (5, 0, 0), "{reads:?}");
    assert!(reads.ahead_bytes <= 5 * rows.row_bytes() as u64);
    assert_eq!(pool.used().opened, 1, "nothing is taken into use");
    assert!(rows.ahead(&[12], Duration::from_secs(1)).is_err());
    // rows no thread can get to in time are dropped
    rows.ahead(&[4, 5], Duration::ZERO).unwrap();
    let at = Instant::now();
    while pool.reads().late < 2 && at.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(pool.reads().late, 2);
    assert_eq!(pool.reads().ahead, 7);
    same(&in_use[0], &arrays["a.weight"].at(0, 3).unwrap(), "the row in use");
    for row in [0usize, 4, 9] {
        same(&rows.row(row).unwrap()[0], &arrays["a.weight"].at(0, row as i32).unwrap(), "a row asked for ahead");
    }
    let slots = rows.slots(2, false).unwrap();
    slots_hold(&slots, &arrays, &[1, 2, 5, 7], "rows asked for ahead, in slots");
}

/// What was read ahead for rows counts as used once the rows are taken into use, each once,
/// and what was read for rows nothing takes stays apart.
#[test]
fn rows_read_ahead_are_counted_when_they_are_used() {
    use std::time::{Duration, Instant};
    let (_scratch, _arrays, file) = packed_whole_pages("ahead-used", 12);
    let pool = MappedPool::new(u64::MAX);
    let rows = pool.open(&file).unwrap();
    pool.set_reading(MappedReading { count: true, ..Default::default() });
    given_up(&file);
    let asked = [0u32, 1, 2, 7];
    let lacking = (asked.len() - rows.cached(&asked).unwrap()) as u64;
    rows.ahead(&asked, Duration::from_secs(30)).unwrap();
    let at = Instant::now();
    while rows.cached(&asked).unwrap() < 4 && at.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(2));
    }
    // the last row's count follows its pages
    std::thread::sleep(Duration::from_millis(50));
    let read = pool.reads();
    // a row the system read along with its neighbour had nothing left to read
    assert!(read.ahead == 4 && read.ahead_read <= lacking && (read.ahead_read > 0) == (lacking > 0), "{read:?}");
    assert_eq!((read.ahead_used, read.ahead_used_bytes), (0, 0), "{read:?}");
    // one row alone, two with a row that was not asked for; the fourth is never taken
    rows.row(1).unwrap();
    rows.bring(&[0, 2, 5]).unwrap();
    rows.row(0).unwrap();
    rows.row(1).unwrap();
    let used = pool.reads();
    assert_eq!(used.ahead_read, read.ahead_read, "{used:?}");
    assert!(used.ahead_used <= 3 && used.ahead_used + 1 >= used.ahead_read, "{used:?}");
    assert!(used.ahead_used_bytes <= used.ahead_bytes, "{used:?}");
    assert_eq!(used.ahead_used_bytes == used.ahead_bytes, used.ahead_used == used.ahead_read, "{used:?}");
}

/// Rows begun to be read are in the file cache once they were waited for, and the rows that
/// lacked nothing are computed from in between.
#[test]
fn rows_are_read_while_others_are_computed_from() {
    let (_scratch, arrays, file) = packed_whole_pages("begin", 12);
    let pool = MappedPool::new(u64::MAX);
    let rows = pool.open(&file).unwrap();
    // nothing set: nothing is looked up, and there is nothing to wait for
    let nothing = rows.begin(&[2, 3]).unwrap();
    assert!(nothing.missing.is_empty());
    nothing.wait().unwrap();
    assert_eq!(pool.reads(), MappedReads::default());
    for (round, threads) in [0, 1, 3].into_iter().enumerate() {
        pool.set_reading(MappedReading { ahead: true, merged: true, threads, ..Default::default() });
        given_up(&file);
        let first = 4 * round as u32;
        let asked = [first, first + 1, first + 3];
        // the first of them is read before the others are begun
        rows.bring(&asked[..1]).unwrap();
        let bringing = rows.begin(&asked).unwrap();
        assert!(bringing.missing.iter().all(|row| asked[1..].contains(row)), "{:?}", bringing.missing);
        let ready = rows.row(first as usize).unwrap()[0].add(&rows.row(first as usize).unwrap()[0]).unwrap();
        mlx_rt::async_eval(&[&ready]).unwrap();
        bringing.wait().unwrap();
        assert_eq!(rows.cached(&asked).unwrap(), 3, "{threads} threads");
        same(&ready, &arrays["a.weight"].at(0, first as i32).unwrap().mul_scalar(2.0).unwrap(), "computed meanwhile");
        for &row in &asked[1..] {
            same(&rows.row(row as usize).unwrap()[0], &arrays["a.weight"].at(0, row as i32).unwrap(), "read");
        }
    }
    let reads = pool.reads();
    assert_eq!(reads.bytes_read, reads.pages_missing * mlx_rt::page_size() as u64);
}

/// The rows a pass lacks are read by requests that take neighbouring rows together, on
/// several threads, by each way of asking; rows copied into slots are read side by side.
#[test]
fn missing_rows_are_read_together_on_threads() {
    use mlx_rt::MappedReadWith;
    let page = mlx_rt::page_size() as u64;
    for with in [MappedReadWith::Read, MappedReadWith::Advise, MappedReadWith::WillNeed] {
        for (threads, merged) in [(1, true), (3, true), (3, false)] {
            let what = format!("{with:?}, {threads} threads, merged {merged}");
            let (_scratch, arrays, file) = packed_whole_pages(&format!("merged-{with:?}-{threads}-{merged}"), 12);
            let pool = MappedPool::new(u64::MAX);
            let rows = pool.open(&file).unwrap();
            pool.set_reading(MappedReading { ahead: true, merged, threads, with, ..Default::default() });
            given_up(&file);
            // three runs of neighbours: rows 0 to 2, 5 and 6, and 9
            let asked = [6u32, 0, 1, 9, 2, 5];
            let lacking = rows.bring(&asked).unwrap() as u64;
            let reads = pool.reads();
            assert_eq!(reads.checked - reads.cached, lacking, "{what}");
            assert_eq!(reads.bytes_read, reads.pages_missing * page, "{what}");
            // a row here is 17 pages: where the system gave all six up, the requests are known
            if reads.pages_missing == 6 * 17 {
                assert_eq!(reads.requests, if merged { 3 } else { 6 }, "{what}");
            }
            if with == MappedReadWith::Read {
                assert_eq!(rows.cached(&asked).unwrap(), 6, "{what}");
            }
            for row in [5usize, 9] {
                same(&rows.row(row).unwrap()[0], &arrays["a.weight"].at(0, row as i32).unwrap(), &what);
            }
            let slots = rows.slots(2, false).unwrap();
            slots_hold(&slots, &arrays, &[3, 4, 7, 8, 11], &what);
            let copies = rows.slots(3, true).unwrap();
            slots_hold(&copies, &arrays, &[0, 5, 7, 11], &what);
            slots_hold(&copies, &arrays, &[1, 2], &what);
            slots_hold(&copies, &arrays, &[11, 10, 9, 8, 7, 6, 5, 4, 3], &what);
            assert_eq!(pool.used().copied, 0, "{what}");
        }
    }
}
