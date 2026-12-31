use crate::fft::{algorithm, transform_in_place, work, Algorithm};
use crate::{zeros, Complex, Direction, Result, SignalError, TransformConfig};
use aixr_core::Tensor;

#[derive(Clone, Debug, PartialEq)]
pub struct ComplexTensor {
    shape: Vec<usize>,
    values: Vec<Complex>,
}

fn numel(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b).ok_or(SignalError::ShapeOverflow)
    })
}
impl ComplexTensor {
    /// Checked shape. Rank zero is one scalar; any zero extent is empty.
    pub fn new(shape: &[usize], values: Vec<Complex>) -> Result<Self> {
        let expected = numel(shape)?;
        if expected != values.len() {
            return Err(SignalError::LengthMismatch {
                expected,
                actual: values.len(),
            });
        }
        if !values.iter().all(|x| x.is_finite()) {
            return Err(SignalError::NonfiniteInput);
        }
        Ok(Self {
            shape: shape.to_vec(),
            values,
        })
    }
    pub fn from_real(tensor: &Tensor) -> Result<Self> {
        let data = tensor
            .to_vec_f64()
            .map_err(|e| SignalError::Core(e.to_string()))?;
        let mut values = zeros(data.len())?;
        for (z, x) in values.iter_mut().zip(data) {
            z.re = x;
        }
        Self::new(tensor.shape(), values)
    }
    pub fn real(&self) -> Result<Tensor> {
        Tensor::from_f64(self.values.iter().map(|z| z.re).collect(), &self.shape)
            .map_err(|e| SignalError::Core(e.to_string()))
    }
    pub fn imag(&self) -> Result<Tensor> {
        Tensor::from_f64(self.values.iter().map(|z| z.im).collect(), &self.shape)
            .map_err(|e| SignalError::Core(e.to_string()))
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn values(&self) -> &[Complex] {
        &self.values
    }
    pub fn numel(&self) -> usize {
        self.values.len()
    }
    pub fn payload_bytes(&self) -> Result<usize> {
        self.numel()
            .checked_mul(std::mem::size_of::<Complex>())
            .ok_or(SignalError::ShapeOverflow)
    }
    /// Apply separable 1D transforms along unique axes in caller-specified order.
    /// Budget is checked across all lines of all axes before any computation.
    /// Empty tensors are returned unchanged after axis validation.
    pub fn transform(
        &self,
        axes: &[usize],
        direction: Direction,
        config: TransformConfig,
    ) -> Result<(Self, Vec<Algorithm>)> {
        let mut selected = vec![false; self.shape.len()];
        let mut terms = 0usize;
        let mut algorithms = Vec::new();
        for &axis in axes {
            if axis >= self.shape.len() {
                return Err(SignalError::InvalidAxis {
                    axis,
                    rank: self.shape.len(),
                });
            }
            if selected[axis] {
                return Err(SignalError::DuplicateAxis(axis));
            }
            selected[axis] = true;
            let n = self.shape[axis];
            algorithms.push(if self.numel() == 0 {
                Algorithm::Identity
            } else {
                algorithm(n)
            });
            if self.numel() != 0 {
                let axis_work = work(n)?
                    .checked_mul(self.numel() / n)
                    .ok_or(SignalError::ShapeOverflow)?;
                terms = terms
                    .checked_add(axis_work)
                    .ok_or(SignalError::ShapeOverflow)?;
            }
        }
        config.require(terms)?;
        let mut values = zeros(self.numel())?;
        values.copy_from_slice(&self.values);
        if !values.is_empty() {
            for &axis in axes {
                let n = self.shape[axis];
                if n <= 1 {
                    continue;
                }
                let stride = numel(&self.shape[axis + 1..])?;
                let span = n.checked_mul(stride).ok_or(SignalError::ShapeOverflow)?;
                let mut line = zeros(n)?;
                for block in values.chunks_exact_mut(span) {
                    for offset in 0..stride {
                        for (j, x) in line.iter_mut().enumerate() {
                            *x = block[j * stride + offset];
                        }
                        transform_in_place(&mut line, direction)?;
                        for (j, &x) in line.iter().enumerate() {
                            block[j * stride + offset] = x;
                        }
                    }
                }
            }
        }
        Ok((
            Self {
                shape: self.shape.clone(),
                values,
            },
            algorithms,
        ))
    }
}
