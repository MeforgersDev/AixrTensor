//! End-to-end conformance of compact weights through event-retained host storage.
use aixr_core::Tensor;
use aixr_memory::{BufferPool, PoolConfig};
use aixr_quant::{Accumulation, Granularity, PackedWeights, QuantFormat};

#[test]
fn retained_quantized_weight_snapshot_executes_correctly() {
    let w = Tensor::from_f64(vec![1., 2., -3., 4., -5., 6.], &[2, 3]).unwrap();
    let packed =
        PackedWeights::quantize(&w, QuantFormat::Q4, Granularity::PerBlock { block_size: 2 })
            .unwrap();
    let bytes = packed.to_bytes().unwrap();
    let pool = BufferPool::new(PoolConfig::bounded(4096)).unwrap();
    let mut current = pool.from_bytes(&bytes, 64).unwrap();
    let event = pool.begin_event().unwrap();
    pool.hold_for_event(event, &current).unwrap();
    let original_id = current.id();
    // A distinct logical copy is mutated while the old snapshot is retained.
    current.write(0, &[bytes[0] ^ 0xff]).unwrap();
    assert_ne!(current.id(), original_id);
    assert!(PackedWeights::from_bytes(current.as_slice()).is_err());
    let snapshot = pool.event_read(event, original_id).unwrap();
    let restored = PackedWeights::from_bytes(snapshot.as_slice()).unwrap();
    let x = Tensor::from_f64(vec![0.5, -0.25, 2.0, -1.0, 2.0, 0.25], &[2, 3]).unwrap();
    let result = restored
        .matmul(&x, Accumulation::F64)
        .unwrap()
        .to_vec_f64()
        .unwrap();
    let original = packed
        .matmul(&x, Accumulation::F64)
        .unwrap()
        .to_vec_f64()
        .unwrap();
    assert_eq!(result, original);
    // Independent calculation directly using explicit dequantized scalar values.
    let xv = x.to_vec_f64().unwrap();
    for b in 0..2 {
        for row in 0..2 {
            let expected = (0..3)
                .map(|k| xv[b * 3 + k] * packed.value_f64(row, k).unwrap())
                .sum::<f64>();
            assert!((result[b * 2 + row] - expected).abs() < 1e-12);
        }
    }
    pool.complete_event(event).unwrap();
    drop(snapshot);
    drop(current);
    pool.purge();
    pool.validate_accounting().unwrap();
    assert_eq!(pool.stats().charged_bytes(), 0);
}
