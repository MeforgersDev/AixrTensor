//! Reproducible correctness and storage audit, not a speed benchmark.
use aixr_core::{DType, Tensor};
use aixr_quant::{Accumulation, Granularity, PackedWeights, QuantFormat};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rows = 9usize;
    let columns = 65usize;
    let batches = 7usize;
    let mut state = 0x1037b2a3d45u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 32) % 10_001) as f64 / 1000.0 - 5.0
    };
    let original: Vec<f64> = (0..rows * columns).map(|_| next()).collect();
    let input: Vec<f64> = (0..batches * columns).map(|_| next() / 3.0).collect();
    let original_tensor = Tensor::from_f64(original.clone(), &[rows, columns])?;
    let input_tensor = Tensor::from_f64(input.clone(), &[batches, columns])?;
    let mut reference = Vec::with_capacity(rows * batches);
    // Independent direct scalar oracle using the original dense weights.
    for batch in 0..batches {
        for row in 0..rows {
            reference.push(
                (0..columns)
                    .map(|i| input[batch * columns + i] * original[row * columns + i])
                    .sum::<f64>(),
            );
        }
    }
    for format in [QuantFormat::Q8, QuantFormat::Q4] {
        for granularity in [
            Granularity::PerRow,
            Granularity::PerBlock { block_size: 16 },
            Granularity::PerBlock { block_size: 31 },
        ] {
            let packed = PackedWeights::quantize(&original_tensor, format, granularity)?;
            let storage = packed.storage_report(DType::F32)?;
            let errors = packed.measure_error(&original_tensor)?;
            let fused = packed
                .matmul(&input_tensor, Accumulation::F64)?
                .to_vec_f64()?;
            let bound = packed
                .quantization_matmul_error_bound(&input_tensor)?
                .to_vec_f64()?;
            let mut max_error = 0.0f64;
            let mut max_fraction = 0.0f64;
            for ((&actual, &expected), &limit) in fused.iter().zip(&reference).zip(&bound) {
                let error = (actual - expected).abs();
                max_error = max_error.max(error);
                if limit > 0.0 {
                    max_fraction = max_fraction.max(error / limit);
                }
                assert!(error <= limit + 1e-10);
            }
            assert_eq!(errors.half_scale_bound_violations, 0);
            println!(
                "{format:?} {granularity:?}: dense_F32={}B packed={}B (payload={}B scales={}B) wire={}B ratio={:.3}x max_weight_error={:.8} rmse={:.8} max_matmul_error={:.8} bound_fraction={:.6}",
                storage.dense_reference_bytes,
                storage.packed_storage_bytes,
                storage.payload_bytes,
                storage.scales_bytes,
                storage.serialized_bytes,
                storage.dense_to_packed_ratio.unwrap_or_default(),
                errors.max_abs,
                errors.rmse,
                max_error,
                max_fraction
            );
        }
    }
    Ok(())
}
