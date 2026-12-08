//! Rows read from a safetensors file by place (`StoredArrays`, `RowTable`) against the same rows
//! of the array loaded whole.
use std::collections::HashMap;
use std::path::PathBuf;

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
