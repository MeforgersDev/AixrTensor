use crate::layout::{add, mul};
use crate::{PackedWeights, QuantError, Result};
use aixr_core::{DType, Tensor};

/// Byte counts describe actual encoded numerical storage, not allocator
/// capacity or Rust object overhead. Wire bytes additionally include the
/// serialized format header and shape metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StorageReport {
    pub logical_elements: usize,
    pub payload_bytes: usize,
    pub scales_bytes: usize,
    pub packed_storage_bytes: usize,
    pub dense_reference_bytes: usize,
    pub serialized_bytes: usize,
    pub dense_to_packed_ratio: Option<f64>,
}

/// Measured dequantization error relative to a supplied original tensor.
/// Bounds count nearest-quantization scale-unit violations; arbitrary
/// imported packed weights need not pass them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorReport {
    pub elements: usize,
    pub max_abs: f64,
    pub mean_abs: f64,
    pub rmse: f64,
    pub max_scale_unit_error: f64,
    pub half_scale_bound_violations: usize,
    pub saturation_count: usize,
    pub zero_code_count: usize,
}

impl PackedWeights {
    pub fn storage_report(&self, reference: DType) -> Result<StorageReport> {
        let payload_bytes = self.payload.len();
        let scales_bytes = mul(self.scales.len(), std::mem::size_of::<f32>())?;
        let packed_storage_bytes = add(payload_bytes, scales_bytes)?;
        let dense_reference_bytes = mul(self.numel(), reference.size_bytes())?;
        let serialized_bytes = self.encoded_len()?;
        Ok(StorageReport {
            logical_elements: self.numel(),
            payload_bytes,
            scales_bytes,
            packed_storage_bytes,
            dense_reference_bytes,
            serialized_bytes,
            dense_to_packed_ratio: (packed_storage_bytes != 0)
                .then_some(dense_reference_bytes as f64 / packed_storage_bytes as f64),
        })
    }

    /// Compare each original value to the decoded value without allocating
    /// a dense dequantized buffer. RMS uses an online scaled sum of squares.
    pub fn measure_error(&self, original: &Tensor) -> Result<ErrorReport> {
        if original.shape() != self.shape() {
            return Err(QuantError::InvalidShape(
                "error reference shape differs from packed weight shape".into(),
            ));
        }
        let original = original.to_vec_f64()?;
        if let Some(index) = original.iter().position(|v| !v.is_finite()) {
            return Err(QuantError::NonFiniteInput { index });
        }
        let mut report = ErrorReport {
            elements: self.numel(),
            max_abs: 0.0,
            mean_abs: 0.0,
            rmse: 0.0,
            max_scale_unit_error: 0.0,
            half_scale_bound_violations: 0,
            saturation_count: 0,
            zero_code_count: 0,
        };
        if report.elements == 0 {
            return Ok(report);
        }
        let mut count = 0usize;
        let mut rms_scale = 0f64;
        let mut rms_scaled_squares = 0f64;
        for row in 0..self.rows() {
            for block in 0..self.blocks_per_row() {
                let view = self.block_unchecked(row, block);
                let scale = f64::from(view.scale());
                let start = row * self.columns() + self.layout.block_start(block);
                for i in 0..view.len() {
                    let code = view.code_unchecked(i);
                    let expected = original[start + i];
                    let decoded = scale * f64::from(code);
                    let error = (expected - decoded).abs();
                    count += 1;
                    report.max_abs = report.max_abs.max(error);
                    report.mean_abs += (error - report.mean_abs) / (count as f64);
                    // LAPACK-style scaled sum-of-squares update. No error
                    // square needs to exceed the finite range.
                    if error != 0.0 {
                        if error > rms_scale {
                            let ratio = rms_scale / error;
                            rms_scaled_squares = 1.0 + rms_scaled_squares * ratio * ratio;
                            rms_scale = error;
                        } else {
                            let ratio = error / rms_scale;
                            rms_scaled_squares += ratio * ratio;
                        }
                    }
                    if error.is_infinite() {
                        return Err(QuantError::UnsupportedPrecision(
                            "reference difference is outside finite F64 range".into(),
                        ));
                    }
                    let units = if scale == 0.0 {
                        if error == 0.0 {
                            0.0
                        } else {
                            f64::INFINITY
                        }
                    } else {
                        error / scale
                    };
                    report.max_scale_unit_error = report.max_scale_unit_error.max(units);
                    // Small fixed guard for F64 rounding in scale units.
                    let tolerance = 16.0 * f64::EPSILON * (f64::from(self.format.max_code()) + 1.0);
                    if units > 0.5 + tolerance {
                        report.half_scale_bound_violations += 1;
                    }
                    if code.abs() == self.format.max_code() {
                        report.saturation_count += 1;
                    }
                    if code == 0 {
                        report.zero_code_count += 1;
                    }
                }
            }
        }
        report.rmse = rms_scale * (rms_scaled_squares / (count as f64)).sqrt();
        Ok(report)
    }
}
