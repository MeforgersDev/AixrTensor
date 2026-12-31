//! Actual compact/decode-and-compute CPU matrix multiplication. Operands are
//! accessed directly from compact 16-bit words or immutable F32 core data.
//! No full dense weight/activation conversion or intermediate result matrix.
use crate::{
    error::{add, mul, reserve},
    CompactTensor, FloatFormat, PrecisionError, Result,
};
use aixr_core::{DType, Tensor};
use serde::Serialize;

#[derive(Debug, Clone, Copy)]
pub enum MatmulOperand<'a> {
    Compact(&'a CompactTensor),
    DenseF32(&'a Tensor),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "compact_format", rename_all = "snake_case")]
pub enum MatmulOperandFormat {
    Compact(FloatFormat),
    DenseF32,
}

impl MatmulOperand<'_> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::Compact(t) => t.shape(),
            Self::DenseF32(t) => t.shape(),
        }
    }
    fn format(&self) -> MatmulOperandFormat {
        match self {
            Self::Compact(t) => MatmulOperandFormat::Compact(t.format()),
            Self::DenseF32(_) => MatmulOperandFormat::DenseF32,
        }
    }
    fn logical_bytes(&self) -> Result<usize> {
        match self {
            Self::Compact(t) => Ok(t.payload_bytes()),
            Self::DenseF32(t) => Ok(t.logical_bytes()?),
        }
    }
    fn backing_bytes(&self) -> usize {
        match self {
            Self::Compact(t) => t.payload_bytes(),
            Self::DenseF32(t) => t.storage_bytes(),
        }
    }
    fn shares_backing(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Compact(a), Self::Compact(b)) => std::ptr::eq(*a, *b),
            (Self::DenseF32(a), Self::DenseF32(b)) => a.shares_storage(b),
            _ => false,
        }
    }
}

enum PreparedOperand<'a> {
    Compact(&'a CompactTensor),
    Adjacent(&'a [f32]),
    Strided(&'a Tensor),
}

impl<'a> PreparedOperand<'a> {
    fn new(operand: MatmulOperand<'a>) -> Result<Self> {
        match operand {
            MatmulOperand::Compact(tensor) => Ok(Self::Compact(tensor)),
            MatmulOperand::DenseF32(tensor) => {
                if tensor.dtype() != DType::F32 {
                    return Err(PrecisionError::DType(
                        "dense matmul operand must be f32".into(),
                    ));
                }
                Ok(match tensor.as_f32_slice()? {
                    Some(data) => Self::Adjacent(data),
                    None => Self::Strided(tensor),
                })
            }
        }
    }

    fn read(&self, flat: usize) -> Result<f32> {
        Ok(match self {
            Self::Compact(tensor) => tensor.get_f32(flat)?,
            Self::Adjacent(slice) => *slice
                .get(flat)
                .ok_or_else(|| PrecisionError::Bounds("dense index outside operand".into()))?,
            Self::Strided(tensor) => tensor.get_linear_f64(flat)? as f32,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MatmulConfig {
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
}

impl Default for MatmulConfig {
    fn default() -> Self {
        Self {
            tile_m: 32,
            tile_n: 32,
            tile_k: 32,
        }
    }
}

impl MatmulConfig {
    pub(crate) fn validate(self) -> Result<()> {
        if [self.tile_m, self.tile_n, self.tile_k]
            .iter()
            .any(|&tile| tile == 0 || tile > 4096)
        {
            return Err(PrecisionError::InvalidArgument(
                "tile dimensions must be in 1..=4096".into(),
            ));
        }
        Ok(())
    }
}

/// Logical payload counters, not allocator/RSS/GPU measurements.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MatmulReport {
    pub implementation: &'static str,
    pub accumulation: &'static str,
    pub lhs_format: MatmulOperandFormat,
    pub rhs_format: MatmulOperandFormat,
    pub lhs_shape: [usize; 2],
    pub rhs_shape: [usize; 2],
    pub output_shape: [usize; 2],
    pub config: MatmulConfig,
    pub lhs_logical_bytes: usize,
    pub rhs_logical_bytes: usize,
    pub lhs_backing_payload_bytes: usize,
    pub rhs_backing_payload_bytes: usize,
    pub unique_input_backing_payload_bytes: usize,
    pub output_f32_payload_bytes: usize,
    pub input_output_backing_payload_bytes: usize,
    /// The kernel creates no dense copies of compact operand arrays.
    pub whole_operand_dense_conversion_bytes: usize,
    /// Exact scalar reads of compact words in the tiled loop schedule.
    pub lhs_compact_word_reads: usize,
    pub rhs_compact_word_reads: usize,
    pub multiply_accumulate_terms: usize,
    pub memory_note: &'static str,
}

#[derive(Debug)]
pub struct MatmulResult {
    pub tensor: Tensor,
    pub report: MatmulReport,
}

/// Rank-two matmul. Each output receives products in increasing contraction
/// index order. Multiplication and addition round in FP32; no implicit FMA
/// (the fused part is decoding and multiplication, not fused FP arithmetic).
pub fn matmul(
    lhs: MatmulOperand<'_>,
    rhs: MatmulOperand<'_>,
    config: MatmulConfig,
) -> Result<MatmulResult> {
    config.validate()?;
    let [m, k] = *lhs.shape() else {
        return Err(PrecisionError::Shape("lhs matmul requires rank 2".into()));
    };
    let [rhs_k, n] = *rhs.shape() else {
        return Err(PrecisionError::Shape("rhs matmul requires rank 2".into()));
    };
    if k != rhs_k {
        return Err(PrecisionError::Shape(format!(
            "matmul contraction mismatch {k} != {rhs_k}"
        )));
    }
    let left = PreparedOperand::new(lhs)?;
    let right = PreparedOperand::new(rhs)?;
    let output_elements = mul(m, n, "matmul output element count")?;
    let terms = if output_elements == 0 {
        0
    } else {
        mul(output_elements, k, "matmul work terms")?
    };
    let lhs_backing = lhs.backing_bytes();
    let rhs_backing = rhs.backing_bytes();
    let unique_inputs = if lhs.shares_backing(&rhs) {
        lhs_backing
    } else {
        add(lhs_backing, rhs_backing, "matmul unique input bytes")?
    };
    let output_bytes = mul(output_elements, 4, "matmul output bytes")?;
    let total_bytes = add(unique_inputs, output_bytes, "matmul input and output bytes")?;
    let lhs_reads = if matches!(lhs, MatmulOperand::Compact(_)) && terms != 0 {
        mul(
            mul(m, k, "matmul left compact reads")?,
            n.div_ceil(config.tile_n),
            "matmul left compact reads",
        )?
    } else {
        0
    };
    let rhs_reads = if matches!(rhs, MatmulOperand::Compact(_)) {
        terms
    } else {
        0
    };
    let mut output = reserve(output_elements)?;
    output.resize(output_elements, 0.0_f32);

    if terms != 0 {
        for ii in (0..m).step_by(config.tile_m) {
            for kk in (0..k).step_by(config.tile_k) {
                for jj in (0..n).step_by(config.tile_n) {
                    let i_end = ii.saturating_add(config.tile_m).min(m);
                    let k_end = kk.saturating_add(config.tile_k).min(k);
                    let j_end = jj.saturating_add(config.tile_n).min(n);
                    for i in ii..i_end {
                        for p in kk..k_end {
                            let a = left.read(i * k + p)?;
                            for j in jj..j_end {
                                let b = right.read(p * n + j)?;
                                // Ordinary FP32 multiplication followed by addition.
                                output[i * n + j] += a * b;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(MatmulResult {
        tensor: Tensor::from_f32(output, &[m, n])?,
        report: MatmulReport {
            implementation: "native_cpu_tiled_direct_compact_decode",
            accumulation: "f32_separate_multiply_add_increasing_k",
            lhs_format: lhs.format(),
            rhs_format: rhs.format(),
            lhs_shape: [m, k],
            rhs_shape: [k, n],
            output_shape: [m, n],
            config,
            lhs_logical_bytes: lhs.logical_bytes()?,
            rhs_logical_bytes: rhs.logical_bytes()?,
            lhs_backing_payload_bytes: lhs_backing,
            rhs_backing_payload_bytes: rhs_backing,
            unique_input_backing_payload_bytes: unique_inputs,
            output_f32_payload_bytes: output_bytes,
            input_output_backing_payload_bytes: total_bytes,
            whole_operand_dense_conversion_bytes: 0,
            lhs_compact_word_reads: lhs_reads,
            rhs_compact_word_reads: rhs_reads,
            multiply_accumulate_terms: terms,
            memory_note: "Exact logical backing payload for the operands and output in this call, deduplicated for shared input storage. Excludes allocator overhead/capacity, object/layout metadata, stack scalars, calibration buffers and device memory; not measured peak.",
        },
    })
}

pub fn matmul_compact(
    lhs: &CompactTensor,
    rhs: &CompactTensor,
    config: MatmulConfig,
) -> Result<MatmulResult> {
    matmul(
        MatmulOperand::Compact(lhs),
        MatmulOperand::Compact(rhs),
        config,
    )
}

pub fn matmul_weight_only(
    lhs: &Tensor,
    rhs: &CompactTensor,
    config: MatmulConfig,
) -> Result<MatmulResult> {
    matmul(
        MatmulOperand::DenseF32(lhs),
        MatmulOperand::Compact(rhs),
        config,
    )
}

pub fn matmul_activation_only(
    lhs: &CompactTensor,
    rhs: &Tensor,
    config: MatmulConfig,
) -> Result<MatmulResult> {
    matmul(
        MatmulOperand::Compact(lhs),
        MatmulOperand::DenseF32(rhs),
        config,
    )
}
