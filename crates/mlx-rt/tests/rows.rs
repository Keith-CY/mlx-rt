//! Rows read from a safetensors file by place (`StoredArrays`, `RowTable`) against the same rows
//! of the array loaded whole.
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use mlx_rt::moe::SwitchLinear;
use mlx_rt::{
    dequantize, load_safetensors, quantize, random, save_safetensors, Array, Dtype, Quantization, RowTable, Rows,
    StoredArrays,
};

/// A directory of this test's own under the system's temporary one, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mlx-rt-rows-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    fn save(&self, file: &str, arrays: &HashMap<String, Array>) -> PathBuf {
        let path = self.0.join(file);
        save_safetensors(&path, arrays, &HashMap::new()).unwrap();
        path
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

/// Requires two arrays to have the same shape, element type and values, to the bit.
fn same(got: &Array, expected: &Array, what: &str) {
    assert_eq!(got.shape(), expected.shape(), "{what}");
    assert_eq!(got.dtype(), expected.dtype(), "{what}");
    if got.is_empty() {
        return;
    }
    let bytes = |a: &Array| a.reshape(&[-1]).unwrap().view(Dtype::Uint8).unwrap().to_vec::<u8>().unwrap();
    assert!(bytes(got) == bytes(expected), "{what}: the values differ");
}

fn ids(rows: &[u64]) -> Array {
    Array::from_slice(&rows.iter().map(|&row| row as u32).collect::<Vec<_>>(), &[rows.len() as i32]).unwrap()
}

/// Puts `w` packed with `scheme` under `path`.
fn insert_packed(arrays: &mut HashMap<String, Array>, path: &str, w: &Array, scheme: Quantization) {
    let (packed, scales, biases) = quantize(w, scheme).unwrap();
    arrays.insert(format!("{path}.weight"), packed);
    arrays.insert(format!("{path}.scales"), scales);
    if let Some(biases) = biases {
        arrays.insert(format!("{path}.biases"), biases);
    }
}

/// The rows of a quantized table loaded whole, unpacked.
fn loaded_rows(loaded: &HashMap<String, Array>, path: &str, rows: &Array, scheme: Quantization) -> Array {
    let take = |what: &str| loaded.get(&format!("{path}.{what}")).map(|a| a.take(rows, 0).unwrap());
    dequantize(&take("weight").unwrap(), &take("scales").unwrap(), take("biases").as_ref(), scheme).unwrap()
}

#[test]
fn plain_rows_are_those_of_the_array_loaded_whole() {
    let scratch = Scratch::new("plain");
    let mut arrays = HashMap::new();
    arrays.insert("floats".to_string(), normal(&[50, 7], 1, Dtype::Float32));
    arrays.insert("halves".to_string(), normal(&[40, 3, 5], 2, Dtype::Bfloat16));
    arrays.insert("ints".to_string(), Array::arange(0.0, 60.0, 1.0, Dtype::Int64).unwrap().reshape(&[30, 2]).unwrap());
    arrays.insert("vector".to_string(), Array::arange(0.0, 9.0, 1.0, Dtype::Uint8).unwrap());
    let path = scratch.save("plain.safetensors", &arrays);
    let (loaded, _) = load_safetensors(&path).unwrap();

    let stored = StoredArrays::open(&[&path]).unwrap();
    assert_eq!(stored.names(), ["floats", "halves", "ints", "vector"]);
    assert_eq!(stored.describe("halves"), Some((Dtype::Bfloat16, vec![40, 3, 5])));
    assert_eq!(stored.describe("missing"), None);
    for (name, rows) in [
        ("floats", vec![49u64, 0, 7, 7, 8, 30]),
        ("halves", vec![39, 38, 0, 1, 2, 3, 20]),
        ("ints", vec![29, 0]),
        ("vector", vec![8, 8, 0]),
    ] {
        let table = stored.table(&[name]).unwrap();
        assert_eq!(table.quantization(), None);
        assert_eq!(table.rows() as i32, loaded[name].shape()[0]);
        assert_eq!(table.row_shape(), loaded[name].shape()[1..]);
        assert_eq!(
            table.row_bytes(),
            loaded[name].len() / table.rows() as usize * loaded[name].dtype().unwrap().size()
        );
        same(&table.take(&rows).unwrap(), &loaded[name].take(&ids(&rows), 0).unwrap(), name);
    }
    // the whole table, in order and reversed
    let table = stored.table(&["floats"]).unwrap();
    let all: Vec<u64> = (0..50).collect();
    same(&table.take(&all).unwrap(), &loaded["floats"], "all rows");
    let reversed: Vec<u64> = all.iter().rev().copied().collect();
    same(&table.take(&reversed).unwrap(), &loaded["floats"].take(&ids(&reversed), 0).unwrap(), "reversed");
    // no rows
    let none = table.read(&[]).unwrap();
    assert!(none.is_empty());
    assert_eq!(none.unpack().unwrap().shape(), [0, 7]);
    // rows as a table of their own
    let small = table.read(&[40, 3]).unwrap().embedding().unwrap();
    same(&small.rows(&ids(&[1, 0])).unwrap(), &loaded["floats"].take(&ids(&[3, 40]), 0).unwrap(), "a small table");
}

#[test]
fn quantized_rows_are_those_of_the_table_loaded_whole() {
    let scratch = Scratch::new("quantized");
    let packings = [(4, 32, 128, Dtype::Bfloat16), (3, 64, 128, Dtype::Bfloat16), (8, 128, 256, Dtype::Float32)];
    let mut arrays = HashMap::new();
    for (seed, &(bits, group_size, width, dtype)) in packings.iter().enumerate() {
        let scheme = Quantization::Affine { group_size, bits };
        insert_packed(&mut arrays, &format!("table.{bits}"), &normal(&[300, width], seed as u64 + 1, dtype), scheme);
    }
    insert_packed(&mut arrays, "float", &normal(&[20, 64], 9, Dtype::Float32), Quantization::Mxfp4);
    let path = scratch.save("quantized.safetensors", &arrays);
    let (loaded, _) = load_safetensors(&path).unwrap();
    let stored = StoredArrays::from_dir(&scratch.0).unwrap();

    for (bits, group_size, width, dtype) in packings {
        let scheme = Quantization::Affine { group_size, bits };
        let path = format!("table.{bits}");
        let table = stored.quantized_table(&[path.as_str()], scheme).unwrap();
        assert_eq!((table.rows(), table.row_shape(), table.quantization()), (300, vec![width], Some(scheme)));
        // packed elements, and a scale and a bias for each group
        let element = dtype.size() as i32;
        assert_eq!(table.row_bytes() as i32, width * bits / 8 + 2 * (width / group_size) * element);
        let rows = [299u64, 0, 150, 151, 152, 150, 17];
        let read = table.read(&rows).unwrap();
        assert_eq!((read.len(), read.bytes()), (7, 7 * table.row_bytes()));
        let unpacked = read.unpack().unwrap();
        assert_eq!(unpacked.dtype(), Some(dtype));
        same(&unpacked, &loaded_rows(&loaded, &path, &ids(&rows), scheme), &path);
        // the rows as stored: a small quantized table
        let (weight, scales, biases) = read.arrays().unwrap();
        same(&weight, &loaded[&format!("{path}.weight")].take(&ids(&rows), 0).unwrap(), "packed");
        same(&scales.unwrap(), &loaded[&format!("{path}.scales")].take(&ids(&rows), 0).unwrap(), "scales");
        same(&biases.unwrap(), &loaded[&format!("{path}.biases")].take(&ids(&rows), 0).unwrap(), "biases");
        let small = read.embedding().unwrap();
        assert_eq!(small.quantization(), Some(scheme));
        same(&small.rows(&ids(&[6, 0])).unwrap(), &loaded_rows(&loaded, &path, &ids(&[17, 299]), scheme), "small");
        // every row, which is one read of each of the three arrays
        let all: Vec<u64> = (0..300).collect();
        same(&table.take(&all).unwrap(), &loaded_rows(&loaded, &path, &ids(&all), scheme), "all rows");
        assert_eq!(table.read(&[]).unwrap().unpack().unwrap().shape(), [0, width]);
    }
    // a scheme without biases
    let table = stored.quantized_table(&["float"], Quantization::Mxfp4).unwrap();
    let rows = [3u64, 19, 3];
    same(&table.take(&rows).unwrap(), &loaded_rows(&loaded, "float", &ids(&rows), Quantization::Mxfp4), "mxfp4");
    assert!(table.read(&rows).unwrap().arrays().unwrap().2.is_none());

    // packed otherwise than said, as a layer's loader refuses it
    let four = Quantization::Affine { group_size: 32, bits: 4 };
    let refused = |paths: &[&str], scheme| stored.quantized_table(paths, scheme).unwrap_err().message().to_string();
    assert!(refused(&["table.3"], four).contains("do not have the same length"));
    assert!(refused(&["table.4"], Quantization::Mxfp4).contains("it has biases"));
    assert!(refused(&["float"], four).contains("it has no biases"));
    assert!(refused(&["table.4", "table.8"], four).contains("not rows like those of table.4"));
    assert!(refused(&["table.9"], four).contains("no array named table.9.weight"));
}

#[test]
fn the_matrices_of_a_stack_are_rows_too() {
    // nine experts of 128 to 6 features in 3 bits: a row is one expert's matrix
    let scratch = Scratch::new("stack");
    let scheme = Quantization::Affine { group_size: 64, bits: 3 };
    let mut arrays = HashMap::new();
    insert_packed(&mut arrays, "experts", &normal(&[9, 6, 128], 1, Dtype::Float32), scheme);
    let path = scratch.save("stack.safetensors", &arrays);
    let (loaded, _) = load_safetensors(&path).unwrap();
    let table = StoredArrays::open(&[path]).unwrap().quantized_table(&["experts"], scheme).unwrap();
    assert_eq!((table.rows(), table.row_shape()), (9, vec![6, 128]));
    let rows = [8u64, 2, 3];
    let read = table.read(&rows).unwrap();
    same(&read.unpack().unwrap(), &loaded_rows(&loaded, "experts", &ids(&rows), scheme), "experts");
    // the three experts as a stack of their own, multiplied as the whole stack multiplies
    let (weight, scales, biases) = read.arrays().unwrap();
    let few = SwitchLinear::quantized(weight, scales.unwrap(), biases, None, scheme).unwrap();
    let get = |what: &str| loaded[&format!("experts.{what}")].clone();
    let whole = SwitchLinear::quantized(get("weight"), get("scales"), Some(get("biases")), None, scheme).unwrap();
    let x = normal(&[4, 1, 1, 128], 2, Dtype::Float32);
    let picked = Array::from_slice(&[0u32, 2, 1, 1, 2, 0, 0, 0], &[4, 2]).unwrap();
    let theirs = Array::from_slice(&[8u32, 3, 2, 2, 3, 8, 8, 8], &[4, 2]).unwrap();
    let (ours, expected) = (few.forward(&x, &picked, false).unwrap(), whole.forward(&x, &theirs, false).unwrap());
    assert_eq!(ours.shape(), [4, 2, 1, 6]);
    let off = ours.sub(&expected).unwrap().abs().unwrap().max(None, false).unwrap().item_f32().unwrap();
    assert!(off <= 1e-5, "the products of the experts read are off by {off}");
}

#[test]
fn a_table_in_parts_reads_across_them() {
    // three parts of 20, 35 and 20 rows, in two files
    let scratch = Scratch::new("parts");
    let scheme = Quantization::Affine { group_size: 32, bits: 4 };
    let counts = [20, 35, 20];
    let (mut first, mut second) = (HashMap::new(), HashMap::new());
    for (part, &count) in counts.iter().enumerate() {
        let file = if part < 2 { &mut first } else { &mut second };
        insert_packed(
            file,
            &format!("table.shards.{part}"),
            &normal(&[count, 128], part as u64 + 1, Dtype::Bfloat16),
            scheme,
        );
        file.insert(format!("plain.{part}"), normal(&[count, 4], part as u64 + 10, Dtype::Float32));
    }
    scratch.save("model-00001-of-00002.safetensors", &first);
    scratch.save("model-00002-of-00002.safetensors", &second);
    let mut loaded = HashMap::new();
    for file in ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"] {
        loaded.extend(load_safetensors(scratch.0.join(file)).unwrap().0);
    }
    let whole = |what: &str| {
        let parts: Vec<&Array> = (0..3).map(|part| &loaded[&what.replace("{}", &part.to_string())]).collect();
        mlx_rt::concatenate(&parts, 0).unwrap()
    };
    let stored = StoredArrays::from_dir(&scratch.0).unwrap();

    // the last row of a part and the first of the next, both ends of the table, out of order
    let rows = [19u64, 20, 54, 55, 74, 0, 21, 54, 19, 56];
    let plain = stored.table(&["plain.0", "plain.1", "plain.2"]).unwrap();
    assert_eq!(plain.rows(), 75);
    same(&plain.take(&rows).unwrap(), &whole("plain.{}").take(&ids(&rows), 0).unwrap(), "plain parts");
    let table = stored.quantized_table(&["table.shards.0", "table.shards.1", "table.shards.2"], scheme).unwrap();
    assert_eq!(table.rows(), 75);
    let joined: HashMap<String, Array> = ["weight", "scales", "biases"]
        .iter()
        .map(|what| (format!("table.{what}"), whole(&format!("table.shards.{{}}.{what}"))))
        .collect();
    same(&table.take(&rows).unwrap(), &loaded_rows(&joined, "table", &ids(&rows), scheme), "quantized parts");
    let all: Vec<u64> = (0..75).rev().collect();
    same(&table.take(&all).unwrap(), &loaded_rows(&joined, "table", &ids(&all), scheme), "all rows of the parts");
    // the parts in another order are another table
    let swapped = stored.table(&["plain.2", "plain.0"]).unwrap();
    same(&swapped.take(&[0, 20]).unwrap(), &whole("plain.{}").take(&ids(&[55, 0]), 0).unwrap(), "swapped");

    assert!(plain.take(&[75]).unwrap_err().message().contains("row 75 of a table of 75 rows"));
    assert!(stored.table(&[]).is_err());
    assert!(stored.table(&["plain.0", "table.shards.0.scales"]).unwrap_err().message().contains("not rows like"));
}

/// A request large enough to be shared among several readers, with rows far apart, next to each
/// other and repeated: the same rows whatever the number of readers, and from another thread.
#[test]
fn readers_on_several_threads_give_the_same_rows() {
    let scratch = Scratch::new("readers");
    let scheme = Quantization::Affine { group_size: 32, bits: 4 };
    let mut arrays = HashMap::new();
    insert_packed(&mut arrays, "table", &normal(&[5000, 128], 1, Dtype::Bfloat16), scheme);
    let path = scratch.save("table.safetensors", &arrays);
    let (loaded, _) = load_safetensors(&path).unwrap();
    let stored = StoredArrays::open(&[&path]).unwrap();
    let rows: Vec<u64> =
        (0..700u64).map(|i| (i * 2_654_435_761) % 5000).chain(1000..1100).chain([4999, 0, 4999]).collect();
    let expected = loaded_rows(&loaded, "table", &ids(&rows), scheme);
    for readers in [1, 2, 8] {
        let table = stored.quantized_table(&["table"], scheme).unwrap().with_readers(readers);
        same(&table.take(&rows).unwrap(), &expected, &format!("{readers} readers"));
    }

    fn sendable<T: Send + Sync>() {}
    sendable::<StoredArrays>();
    sendable::<RowTable>();
    sendable::<Rows>();
    // read on two other threads at once, made into arrays here
    let table = stored.quantized_table(&["table"], scheme).unwrap();
    let (a, b) = std::thread::scope(|scope| {
        let first = scope.spawn(|| table.read(&rows[..400]).unwrap());
        let second = scope.spawn(|| table.read(&rows[400..]).unwrap());
        (first.join().unwrap(), second.join().unwrap())
    });
    let both = mlx_rt::concatenate(&[&a.unpack().unwrap(), &b.unpack().unwrap()], 0).unwrap();
    same(&both, &expected, "two threads");
}

#[test]
fn a_file_that_does_not_hold_what_its_header_says_is_an_error() {
    let scratch = Scratch::new("bad");
    let write = |name: &str, header: &str, data: &[u8]| {
        let path = scratch.0.join(name);
        std::fs::write(&path, [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), data].concat()).unwrap();
        path
    };
    let good = write("good.safetensors", r#"{"a":{"dtype":"U8","shape":[2,2],"data_offsets":[0,4]}}"#, &[1, 2, 3, 4]);
    let stored = StoredArrays::open(&[&good]).unwrap();
    assert_eq!(stored.table(&["a"]).unwrap().take(&[1]).unwrap().to_vec::<u8>().unwrap(), [3, 4]);
    // an array without axes has no rows
    let scalar = write("scalar.safetensors", r#"{"s":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}"#, &[0; 4]);
    assert!(StoredArrays::open(&[&scalar]).unwrap().table(&["s"]).unwrap_err().message().contains("no rows"));
    for (name, header) in [
        // six bytes for four elements; an element type that does not exist; no shape; a place past the end
        ("bytes", r#"{"a":{"dtype":"U8","shape":[2,2],"data_offsets":[0,6]}}"#),
        ("dtype", r#"{"a":{"dtype":"U7","shape":[2,2],"data_offsets":[0,4]}}"#),
        ("shape", r#"{"a":{"dtype":"U8","data_offsets":[0,4]}}"#),
        ("place", r#"{"a":{"dtype":"U8","shape":[2,2],"data_offsets":[4,8]}}"#),
    ] {
        let path = write(&format!("{name}.safetensors"), header, &[0; 6]);
        assert!(StoredArrays::open(&[&path]).is_err(), "{name}");
    }
    // the same name in two files
    let twice = StoredArrays::open(&[&good, &good]).unwrap_err();
    assert!(twice.message().contains("is in a file read before as well"), "{twice}");
    assert!(StoredArrays::open(&[scratch.0.join("missing.safetensors")]).is_err());
    // a file cut short after it was opened: the read fails, with the file's name
    let table = stored.table(&["a"]).unwrap();
    std::fs::write(&good, [0u8; 10]).unwrap();
    assert!(table.take(&[1]).unwrap_err().message().contains("good.safetensors"));
}

/// A table of `rows` quantized rows of 128 values in 4 bits, in `parts` parts under `table.<n>`,
/// and the same table loaded whole.
fn four_bit_table(scratch: &Scratch, rows: i32, parts: usize) -> (StoredArrays, Vec<String>, HashMap<String, Array>) {
    let scheme = Quantization::Affine { group_size: 32, bits: 4 };
    let mut arrays = HashMap::new();
    let paths: Vec<String> = (0..parts).map(|part| format!("table.{part}")).collect();
    for (part, path) in paths.iter().enumerate() {
        insert_packed(&mut arrays, path, &normal(&[rows, 128], 40 + part as u64, Dtype::Bfloat16), scheme);
    }
    let file = scratch.save("table.safetensors", &arrays);
    let (loaded, _) = load_safetensors(&file).unwrap();
    (StoredArrays::open(&[file]).unwrap(), paths, loaded)
}

/// The rows of a table in parts of `each` rows, loaded whole, unpacked.
fn loaded_parts(loaded: &HashMap<String, Array>, paths: &[String], each: u64, rows: &[u64]) -> Array {
    let scheme = Quantization::Affine { group_size: 32, bits: 4 };
    let one = |&row: &u64| loaded_rows(loaded, &paths[(row / each) as usize], &ids(&[row % each]), scheme);
    let unpacked: Vec<Array> = rows.iter().map(one).collect();
    mlx_rt::concatenate(&unpacked.iter().collect::<Vec<_>>(), 0).unwrap()
}

/// Rows spread over a table by a fixed rule, some of them twice.
fn spread(count: usize, total: u64, seed: u64) -> Vec<u64> {
    let mut state = seed | 1;
    (0..count)
        .map(|at| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if at % 7 == 6 {
                (state >> 33) % 5
            } else {
                (state >> 33) % total
            }
        })
        .collect()
}

#[test]
fn a_row_cache_gives_the_same_rows_and_reads_each_once() {
    let scratch = Scratch::new("cache");
    let (stored, paths, loaded) = four_bit_table(&scratch, 500, 3);
    let names: Vec<&str> = paths.iter().map(String::as_str).collect();
    let scheme = Quantization::Affine { group_size: 32, bits: 4 };
    let table = stored.quantized_table(&names, scheme).unwrap();
    assert_eq!(table.cache_use(), None);
    let table = table.with_cache(1000);
    let none = table.cache_use().unwrap();
    assert_eq!((none.hits, none.misses, none.rows), (0, 0, 1024));
    assert_eq!(none.bytes, 1024 * (table.row_bytes() + 12));

    let rows = [1499u64, 0, 500, 499, 0, 1000, 7];
    let expected = loaded_parts(&loaded, &paths, 500, &rows);
    same(&table.take(&rows).unwrap(), &expected, "first, from the files");
    // a row asked for twice in a call that has it not is two misses and one read
    let first = table.cache_use().unwrap();
    assert_eq!((first.hits, first.misses), (0, 7));
    same(&table.take(&rows).unwrap(), &expected, "again, from the cache");
    let again = table.cache_use().unwrap();
    assert_eq!((again.hits, again.misses), (7, 7));
    // some from the cache and some from the files, in the order asked for
    let mixed = [3u64, 1499, 4, 500, 5, 0];
    same(&table.take(&mixed).unwrap(), &loaded_parts(&loaded, &paths, 500, &mixed), "mixed");
    let mixed_use = table.cache_use().unwrap();
    assert_eq!((mixed_use.hits, mixed_use.misses), (10, 10));
    assert!(table.read(&[1500]).unwrap_err().message().contains("row 1500 of a table of 1500 rows"));
}

#[test]
fn a_row_cache_smaller_than_the_rows_asked_for_still_gives_them() {
    let scratch = Scratch::new("small-cache");
    let (stored, paths, loaded) = four_bit_table(&scratch, 400, 2);
    let names: Vec<&str> = paths.iter().map(String::as_str).collect();
    let scheme = Quantization::Affine { group_size: 32, bits: 4 };
    // eight rows fit: every call pushes rows of the one before out
    let table = stored.quantized_table(&names, scheme).unwrap().with_cache(8).with_readers(4);
    assert_eq!(table.cache_use().unwrap().rows, 8);
    for round in 0..6 {
        let rows = spread(90, 800, round);
        same(&table.take(&rows).unwrap(), &loaded_parts(&loaded, &paths, 400, &rows), "a round");
    }
    let used = table.cache_use().unwrap();
    assert_eq!(used.hits + used.misses, 6 * 90);
    // the rows asked for last and again at once are there, as many as have a place
    let rows = [10u64, 11, 12];
    table.read(&rows).unwrap();
    let before = table.cache_use().unwrap();
    table.read(&rows).unwrap();
    let after = table.cache_use().unwrap();
    assert_eq!((after.hits - before.hits, after.misses - before.misses), (3, 0));
}

#[test]
fn readers_called_at_once_give_the_same_rows() {
    let scratch = Scratch::new("pool");
    let (stored, paths, loaded) = four_bit_table(&scratch, 600, 4);
    let names: Vec<&str> = paths.iter().map(String::as_str).collect();
    let scheme = Quantization::Affine { group_size: 32, bits: 4 };
    for cache in [0, 4096] {
        // the reads are shared from the first call on, whatever the disk is like
        let table = stored.quantized_table(&names, scheme).unwrap();
        let table = Arc::new(table.with_readers(8).expecting_slow_reads().with_cache(cache));
        for round in 0..4 {
            let rows = spread(700, 2400, 100 + round);
            same(&table.take(&rows).unwrap(), &loaded_parts(&loaded, &paths, 600, &rows), "shared reads");
        }
        // a few rows, which are not worth a reader, and none
        same(&table.take(&[5]).unwrap(), &loaded_parts(&loaded, &paths, 600, &[5]), "one row");
        assert!(table.read(&[]).unwrap().is_empty());
        // calls on several threads at once share the same readers
        let read: Vec<_> = (0..4u64)
            .map(|thread| {
                let table = Arc::clone(&table);
                std::thread::spawn(move || {
                    (0..5)
                        .map(|round| table.read(&spread(300, 2400, 7 * thread + round)).unwrap())
                        .collect::<Vec<Rows>>()
                })
            })
            .collect();
        for (thread, read) in read.into_iter().enumerate() {
            for (round, rows) in read.join().unwrap().into_iter().enumerate() {
                let asked = spread(300, 2400, 7 * thread as u64 + round as u64);
                same(&rows.unpack().unwrap(), &loaded_parts(&loaded, &paths, 600, &asked), "a thread's rows");
            }
        }
    }
}

#[test]
fn rows_read_ahead_are_in_the_cache() {
    let scratch = Scratch::new("ahead");
    let (stored, paths, loaded) = four_bit_table(&scratch, 800, 2);
    let names: Vec<&str> = paths.iter().map(String::as_str).collect();
    let scheme = Quantization::Affine { group_size: 32, bits: 4 };
    let table = stored.quantized_table(&names, scheme).unwrap().with_cache(1 << 16).with_readers(4);
    // more rows than are taken at a time
    let rows = spread(1500, 1600, 3);
    table.prefetch(&rows).wait().unwrap();
    // reading ahead does not count as use
    let ahead = table.cache_use().unwrap();
    assert_eq!((ahead.hits, ahead.misses), (0, 0));
    same(&table.take(&rows).unwrap(), &loaded_parts(&loaded, &paths, 800, &rows), "rows read ahead");
    let used = table.cache_use().unwrap();
    assert_eq!((used.hits, used.misses), (1500, 0));
    // a row that is not one is the error of the one who waits; none are done at once
    assert!(table.prefetch(&[3, 1600]).wait().unwrap_err().message().contains("row 1600"));
    let none = table.prefetch(&[]);
    none.wait().unwrap();
    // without a cache, and without readers, the rows are read all the same
    let plain = stored.quantized_table(&names, scheme).unwrap();
    let ahead = plain.prefetch(&rows);
    same(&plain.take(&rows).unwrap(), &loaded_parts(&loaded, &paths, 800, &rows), "read while read ahead");
    ahead.wait().unwrap();
    // a table given up while it reads ahead finishes on its own
    let given_up = stored.quantized_table(&names, scheme).unwrap().with_cache(64);
    let ahead = given_up.prefetch(&rows);
    drop(given_up);
    ahead.wait().unwrap();
    // settings are changed when nothing is read ahead any more
    let table = table.with_cache(0);
    assert_eq!(table.cache_use(), None);
}

#[test]
fn calls_and_rows_read_ahead_at_once_over_a_small_cache_give_the_same_rows() {
    let scratch = Scratch::new("at-once");
    let (stored, paths, loaded) = four_bit_table(&scratch, 500, 3);
    let names: Vec<&str> = paths.iter().map(String::as_str).collect();
    let scheme = Quantization::Affine { group_size: 32, bits: 4 };
    // a cache that every call pushes rows out of, while others look into it
    let table = stored.quantized_table(&names, scheme).unwrap();
    let table = Arc::new(table.with_cache(64).with_readers(6).expecting_slow_reads());
    let read: Vec<_> = (0..6u64)
        .map(|thread| {
            let table = Arc::clone(&table);
            std::thread::spawn(move || {
                let mut ahead = Vec::new();
                let rows: Vec<Rows> = (0..8)
                    .map(|round| {
                        ahead.push(table.prefetch(&spread(200, 1500, 1000 + 31 * thread + round)));
                        table.read(&spread(250, 1500, 31 * thread + round)).unwrap()
                    })
                    .collect();
                ahead.into_iter().for_each(|ahead| ahead.wait().unwrap());
                rows
            })
        })
        .collect();
    for (thread, read) in read.into_iter().enumerate() {
        for (round, rows) in read.join().unwrap().into_iter().enumerate() {
            let asked = spread(250, 1500, 31 * thread as u64 + round as u64);
            same(&rows.unpack().unwrap(), &loaded_parts(&loaded, &paths, 500, &asked), "a thread's rows");
        }
    }
    let used = table.cache_use().unwrap();
    assert_eq!(used.hits + used.misses, 6 * 8 * 250);
    // the last hold on the table given up while rows are still read ahead
    let ahead = table.prefetch(&spread(1400, 1500, 9));
    drop(table);
    ahead.wait().unwrap();
}

#[test]
fn a_table_written_as_records_has_the_same_rows() {
    let scratch = Scratch::new("records");
    let (stored, paths, loaded) = four_bit_table(&scratch, 300, 3);
    let names: Vec<&str> = paths.iter().map(String::as_str).collect();
    let scheme = Quantization::Affine { group_size: 32, bits: 4 };
    let table = stored.quantized_table(&names, scheme).unwrap();
    let file = scratch.0.join("records").join("table.safetensors");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    table.write_records(&file).unwrap();
    assert_eq!(std::fs::metadata(&file).unwrap().len() % 8, 0);

    let records = StoredArrays::open(&[&file]).unwrap();
    assert_eq!(records.names(), ["table.0.records", "table.1.records", "table.2.records"]);
    assert_eq!(records.describe("table.1.records"), Some((Dtype::Uint8, vec![300, table.row_bytes()])));
    let table_of_records = records.record_table(&names, Some(scheme)).unwrap();
    assert_eq!(
        (table_of_records.rows(), table_of_records.row_shape(), table_of_records.row_bytes()),
        (table.rows(), table.row_shape(), table.row_bytes())
    );
    assert_eq!(table_of_records.quantization(), Some(scheme));
    let all: Vec<u64> = (0..900).collect();
    for rows in [vec![899u64, 0, 300, 299, 0, 600], spread(400, 900, 5), all] {
        let (theirs, ours) = (table.read(&rows).unwrap(), table_of_records.read(&rows).unwrap());
        let (weight, scales, biases) = theirs.arrays().unwrap();
        let (record_weight, record_scales, record_biases) = ours.arrays().unwrap();
        same(&record_weight, &weight, "packed elements");
        same(&record_scales.unwrap(), &scales.unwrap(), "scales");
        same(&record_biases.unwrap(), &biases.unwrap(), "biases");
        same(&ours.unpack().unwrap(), &loaded_parts(&loaded, &paths, 300, &rows), "records unpacked");
    }
    // with a cache, readers and rows read ahead
    let fast =
        records.record_table(&names, Some(scheme)).unwrap().with_cache(512).with_readers(4).expecting_slow_reads();
    let rows = spread(600, 900, 11);
    fast.prefetch(&rows[..300]).wait().unwrap();
    same(&fast.take(&rows).unwrap(), &loaded_parts(&loaded, &paths, 300, &rows), "records, cached");
    // the records written again from the records are the same file
    let again = scratch.0.join("records").join("again.safetensors");
    table_of_records.write_records(&again).unwrap();
    assert!(std::fs::read(&file).unwrap() == std::fs::read(&again).unwrap());

    // plain rows of several axes
    let mut arrays = HashMap::new();
    arrays.insert("plain".to_string(), normal(&[40, 3, 5], 2, Dtype::Bfloat16));
    let plain_file = scratch.save("plain.safetensors", &arrays);
    let (plain_loaded, _) = load_safetensors(&plain_file).unwrap();
    let plain = StoredArrays::open(&[plain_file]).unwrap().table(&["plain"]).unwrap();
    let plain_records = scratch.0.join("records").join("plain.safetensors");
    plain.write_records(&plain_records).unwrap();
    let plain_records = StoredArrays::open(&[plain_records]).unwrap();
    let rows = [39u64, 0, 7, 7];
    let read = plain_records.record_table(&["plain"], None).unwrap().take(&rows).unwrap();
    same(&read, &plain_loaded["plain"].take(&ids(&rows), 0).unwrap(), "plain records");

    // what does not fit is refused
    let refused = |stored: &StoredArrays, paths: &[&str], scheme| {
        stored.record_table(paths, scheme).unwrap_err().message().to_string()
    };
    assert!(refused(&records, &["table.9"], Some(scheme)).contains("no records named table.9.records"));
    assert!(refused(&records, &["table.0", "table.9"], Some(scheme)).contains("no array named table.9.records"));
    assert!(refused(&records, &names, None).contains("not plain rows"));
    assert!(refused(&records, &names, Some(Quantization::Mxfp4)).contains("not packed as Mxfp4"));
    let eight = Quantization::Affine { group_size: 32, bits: 8 };
    assert!(refused(&records, &names, Some(eight)).contains("do not have the same length"));
    assert!(refused(&plain_records, &["plain"], Some(scheme)).contains("not packed as"));
    // the files of the table itself have no records
    assert!(refused(&stored, &names, Some(scheme)).contains("no records named"));
}

#[test]
fn rows_unpacked_on_the_host_are_those_mlx_unpacks() {
    let scratch = Scratch::new("host");
    // (bits, group size, values in a row): whole bytes for a group, and not
    let packings =
        [(2, 32, 128), (3, 64, 128), (4, 32, 128), (4, 64, 256), (5, 64, 128), (6, 32, 96), (8, 32, 64), (8, 128, 256)];
    let mut arrays = HashMap::new();
    for (seed, &(bits, group_size, width)) in packings.iter().enumerate() {
        let scheme = Quantization::Affine { group_size, bits };
        let w = normal(&[200, width], seed as u64 + 1, Dtype::Bfloat16);
        insert_packed(&mut arrays, &format!("half.{bits}.{group_size}"), &w, scheme);
    }
    let three = Quantization::Affine { group_size: 64, bits: 3 };
    insert_packed(&mut arrays, "stack", &normal(&[9, 6, 128], 20, Dtype::Bfloat16), three);
    insert_packed(
        &mut arrays,
        "single",
        &normal(&[50, 64], 21, Dtype::Float32),
        Quantization::Affine { group_size: 32, bits: 4 },
    );
    insert_packed(
        &mut arrays,
        "sixteen",
        &normal(&[50, 64], 22, Dtype::Float16),
        Quantization::Affine { group_size: 32, bits: 4 },
    );
    insert_packed(&mut arrays, "float", &normal(&[20, 64], 23, Dtype::Float32), Quantization::Mxfp4);
    arrays.insert("plain".to_string(), normal(&[30, 7], 24, Dtype::Float32));
    let stored = StoredArrays::open(&[scratch.save("host.safetensors", &arrays)]).unwrap();

    for (bits, group_size, width) in packings {
        let scheme = Quantization::Affine { group_size, bits };
        let table = stored.quantized_table(&[format!("half.{bits}.{group_size}").as_str()], scheme).unwrap();
        let all: Vec<u64> = (0..200).collect();
        for rows in [vec![199u64, 0, 100, 100], all] {
            let read = table.read(&rows).unwrap();
            let (host, theirs) = (read.unpack_on_host().unwrap(), read.unpack().unwrap());
            assert_eq!((host.shape(), host.dtype()), (vec![rows.len() as i32, width], Some(Dtype::Bfloat16)));
            same(&host, &theirs, &format!("{bits} bits in groups of {group_size}"));
        }
        same(&table.take_on_host(&[3, 4]).unwrap(), &table.take(&[3, 4]).unwrap(), "take");
        assert_eq!(table.read(&[]).unwrap().unpack_on_host().unwrap().shape(), [0, width]);
    }
    // rows of two axes
    let stack = stored.quantized_table(&["stack"], three).unwrap().read(&[8, 0, 3]).unwrap();
    assert_eq!(stack.unpack_on_host().unwrap().shape(), [3, 6, 128]);
    same(&stack.unpack_on_host().unwrap(), &stack.unpack().unwrap(), "a stack");
    // what the host does not unpack, MLX does
    let four = Quantization::Affine { group_size: 32, bits: 4 };
    for (path, scheme, dtype) in [
        ("single", four, Dtype::Float32),
        ("sixteen", four, Dtype::Float16),
        ("float", Quantization::Mxfp4, Dtype::Bfloat16),
    ] {
        let read = stored.quantized_table(&[path], scheme).unwrap().read(&[19, 0, 5]).unwrap();
        assert_eq!(read.unpack_on_host().unwrap().dtype(), Some(dtype));
        same(&read.unpack_on_host().unwrap(), &read.unpack().unwrap(), path);
    }
    let plain = stored.table(&["plain"]).unwrap().read(&[29, 1]).unwrap();
    same(&plain.unpack_on_host().unwrap(), &plain.unpack().unwrap(), "plain rows");
}

#[test]
fn rows_read_without_the_file_cache_are_the_same() {
    let scratch = Scratch::new("no-file-cache");
    let (stored, paths, loaded) = four_bit_table(&scratch, 300, 2);
    let names: Vec<&str> = paths.iter().map(String::as_str).collect();
    let scheme = Quantization::Affine { group_size: 32, bits: 4 };
    let table = stored.quantized_table(&names, scheme).unwrap().with_readers(4).without_file_cache().unwrap();
    for round in 0..3 {
        let rows = spread(250, 600, 50 + round);
        same(&table.take(&rows).unwrap(), &loaded_parts(&loaded, &paths, 300, &rows), "no file cache");
    }
    // the table whose files are gone cannot open them again
    let (stored, paths, _) = four_bit_table(&Scratch::new("no-file-cache-gone"), 10, 1);
    let table = stored.quantized_table(&[paths[0].as_str()], scheme).unwrap();
    assert!(table.without_file_cache().is_err());
}
