//! Alone in this file, so no other test allocates in the process while it measures: the pools of a
//! paged cache are written in place, not copied at every step.
use mlx_rt::random::{key, normal};
use mlx_rt::serve::{Attend, Batch, BatchSequence, LayerCache, PagedCache};
use mlx_rt::{eval_all, memory, synchronize, Dtype};

const MIB: usize = 1 << 20;

#[test]
fn decoding_writes_into_the_pools_without_copying_them() {
    // 8 heads of 128 float32 in blocks of 32: 128 KiB per block and pool, 64 MiB per pool
    let (kv_heads, dim, block, blocks) = (8, 128, 32, 512);
    let layer = LayerCache::Attention { kv_heads, head_dim: dim, dtype: Dtype::Float32, window: None };
    let mut cache = PagedCache::new(vec![layer.clone(), layer], block, blocks, 4).unwrap();
    eval_all(&cache.arrays()).unwrap();
    let tables: Vec<Vec<u32>> = (0..4).map(|_| (0..4).map(|_| cache.allocate().unwrap()).collect()).collect();
    let random = |shape: &[i32], seed: u64| normal(shape, Dtype::Float32, 0.0, 1.0, Some(&key(seed).unwrap())).unwrap();

    let mut step = |position: i32| {
        let mut batch = Batch::new(block);
        for table in &tables {
            let sequence = BatchSequence {
                tokens: &[1],
                position,
                table,
                slot: 0,
                fresh: false,
                sample: true,
                bidirectional: &[],
            };
            batch.push(sequence).unwrap();
        }
        let mut view = cache.view(&batch).unwrap();
        let mut outputs = Vec::new();
        for layer in 0..2 {
            let seed = (position * 2 + layer) as u64 * 3;
            let (q, k, v) = (
                random(&[4, 32, dim], seed),
                random(&[4, kv_heads, dim], seed + 1),
                random(&[4, kv_heads, dim], seed + 2),
            );
            outputs.push(view.attend(layer as usize, &q, &k, &v, &Attend::new(0.1)).unwrap());
        }
        let mut arrays = cache.arrays();
        arrays.extend(&outputs);
        eval_all(&arrays).unwrap();
    };
    step(0);
    synchronize().unwrap();
    let before = memory::active().unwrap();
    assert!(before >= 4 * 64 * MIB, "{before} bytes active with four pools of 64 MiB");
    memory::reset_peak().unwrap();
    for position in 1..100 {
        step(position);
    }
    let peak = memory::peak().unwrap();
    synchronize().unwrap();
    let after = memory::active().unwrap();
    println!("active before {before} B, after {after} B, peak {peak} B");
    assert!(peak <= before + 16 * MIB, "peak {peak} bytes with {before} active before: a pool was copied");
    assert!(after <= before + 2 * MIB, "active memory grew from {before} to {after} bytes");
}
