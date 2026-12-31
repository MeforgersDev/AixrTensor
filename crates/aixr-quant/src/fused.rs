use crate::layout::numel;
use crate::{filled, reserved, PackedWeights, QuantError, Result};
use aixr_core::{DType, Tensor};

/// Explicit computation and output precision for fused packed products.
/// F32 casts activations to native F32, decodes each weight in F32 and
/// accumulates F32. F64 computes all those steps in F64. Neither mode
/// upcasts silently; nonfinite conversion or accumulation returns an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Accumulation {
    F32,
    F64,
}
impl Accumulation {
    pub const fn dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::F64 => DType::F64,
        }
    }
}

impl PackedWeights {
    fn output_shape(&self, input: &Tensor) -> Result<Vec<usize>> {
        if self.shape().len() != 2 {
            return Err(QuantError::InvalidShape(
                "packed weight matmul requires [N,K] weights".into(),
            ));
        }
        let Some(&k) = input.shape().last() else {
            return Err(QuantError::InvalidShape(
                "matmul input requires rank >= 1".into(),
            ));
        };
        if k != self.columns() {
            return Err(QuantError::InvalidShape(format!(
                "input feature width {k} differs from packed width {}",
                self.columns()
            )));
        }
        let mut shape = input.shape().to_vec();
        *shape.last_mut().expect("rank checked") = self.rows();
        Ok(shape)
    }

    /// Fused linear/matrix product with the packed tensor in output-row
    /// layout. Input [...,K] times weights [N,K] produces [...,N].
    /// A vector [K] therefore produces [N]; zero K returns zeros. Reads
    /// logical input view values, validates finite native activations, and
    /// decodes each packed code directly inside the product loop. Working
    /// allocations contain only activations and output, not dense weights.
    pub fn matmul(&self, input: &Tensor, accumulation: Accumulation) -> Result<Tensor> {
        let shape = self.output_shape(input)?;
        match accumulation {
            Accumulation::F32 => self.matmul_f32(input, &shape),
            Accumulation::F64 => self.matmul_f64(input, &shape),
        }
    }

    /// Rank-one variant with the same implementation and precision policy.
    pub fn matvec(&self, input: &Tensor, accumulation: Accumulation) -> Result<Tensor> {
        if input.shape().len() != 1 {
            return Err(QuantError::InvalidShape(
                "matvec requires rank 1 input".into(),
            ));
        }
        self.matmul(input, accumulation)
    }

    fn matmul_f32(&self, input: &Tensor, shape: &[usize]) -> Result<Tensor> {
        let activations = input.to_vec_f32()?;
        if let Some(index) = activations.iter().position(|x| !x.is_finite()) {
            return Err(QuantError::NonFiniteInput { index });
        }
        let output_len = numel(shape)?;
        let mut output = reserved(output_len)?;
        let k = self.columns();
        let n = self.rows();
        if output_len == 0 || k == 0 {
            output.resize(output_len, 0.0f32);
            return Ok(Tensor::from_f32(output, shape)?);
        }
        for (input_row, activation) in activations.chunks_exact(k).enumerate() {
            for weight_row in 0..n {
                let mut sum = 0f32;
                for block in 0..self.blocks_per_row() {
                    let view = self.block_unchecked(weight_row, block);
                    let start = self.layout.block_start(block);
                    let scale = view.scale();
                    let lane = &activation[start..start + view.len()];
                    for (i, &x) in lane.iter().enumerate() {
                        let weight = scale * f32::from(view.code_unchecked(i));
                        if !weight.is_finite() {
                            return Err(QuantError::UnsupportedPrecision(
                                "decoded weight exceeds finite F32 range".into(),
                            ));
                        }
                        sum += x * weight;
                    }
                }
                if !sum.is_finite() {
                    return Err(QuantError::ArithmeticOverflow {
                        row: input_row,
                        output: weight_row,
                    });
                }
                output.push(sum);
            }
        }
        Ok(Tensor::from_f32(output, shape)?)
    }

    fn matmul_f64(&self, input: &Tensor, shape: &[usize]) -> Result<Tensor> {
        let activations = input.to_vec_f64()?;
        if let Some(index) = activations.iter().position(|x| !x.is_finite()) {
            return Err(QuantError::NonFiniteInput { index });
        }
        let output_len = numel(shape)?;
        let mut output = reserved(output_len)?;
        let k = self.columns();
        let n = self.rows();
        if output_len == 0 || k == 0 {
            output.resize(output_len, 0.0f64);
            return Ok(Tensor::from_f64(output, shape)?);
        }
        for (input_row, activation) in activations.chunks_exact(k).enumerate() {
            for weight_row in 0..n {
                let mut sum = 0f64;
                for block in 0..self.blocks_per_row() {
                    let view = self.block_unchecked(weight_row, block);
                    let start = self.layout.block_start(block);
                    let scale = f64::from(view.scale());
                    let lane = &activation[start..start + view.len()];
                    for (i, &x) in lane.iter().enumerate() {
                        let weight = scale * f64::from(view.code_unchecked(i));
                        sum += x * weight;
                    }
                }
                if !sum.is_finite() {
                    return Err(QuantError::ArithmeticOverflow {
                        row: input_row,
                        output: weight_row,
                    });
                }
                output.push(sum);
            }
        }
        Ok(Tensor::from_f64(output, shape)?)
    }

    /// Per-output theoretical absolute error bounds due to quantization
    /// alone: sum_i |activation_i| * scale(block_i)/2. This is applicable
    /// when weights came from nearest-code quantization of the reference
    /// weights. It does not include FP arithmetic/cast error or assert that
    /// arbitrary imported packed bytes correspond to any reference tensor.
    pub fn quantization_matmul_error_bound(&self, input: &Tensor) -> Result<Tensor> {
        let shape = self.output_shape(input)?;
        let n = numel(&shape)?;
        let activations = input.to_vec_f64()?;
        if let Some(index) = activations.iter().position(|x| !x.is_finite()) {
            return Err(QuantError::NonFiniteInput { index });
        }
        let k = self.columns();
        if n == 0 || k == 0 {
            return Ok(Tensor::from_f64(filled(n, 0.0)?, &shape)?);
        }
        let mut result = reserved(n)?;
        for (input_row, activation) in activations.chunks_exact(k).enumerate() {
            for weight_row in 0..self.rows() {
                let mut sum = 0f64;
                for block in 0..self.blocks_per_row() {
                    let view = self.block_unchecked(weight_row, block);
                    let start = self.layout.block_start(block);
                    let factor = f64::from(view.scale()) * 0.5;
                    for &x in &activation[start..start + view.len()] {
                        sum += x.abs() * factor;
                    }
                }
                if !sum.is_finite() {
                    return Err(QuantError::ArithmeticOverflow {
                        row: input_row,
                        output: weight_row,
                    });
                }
                result.push(sum);
            }
        }
        Ok(Tensor::from_f64(result, &shape)?)
    }
}
