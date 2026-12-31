use crate::{CpuError, Result};

#[derive(Clone, Copy)]
pub(crate) struct MatrixDims {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

pub(crate) fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(CpuError::Overflow)
}
pub(crate) fn numel(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |x, &d| mul(x, d))
}
fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for (i, d) in out.iter_mut().enumerate() {
        let x = i.checked_sub(rank - a.len()).map_or(1, |idx| a[idx]);
        let y = i.checked_sub(rank - b.len()).map_or(1, |idx| b[idx]);
        *d = if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return Err(CpuError::Shape(format!(
                "batch dimensions {x} and {y} cannot broadcast"
            )));
        };
    }
    Ok(out)
}
pub(crate) fn batch_strides(input: &[usize], batch: &[usize]) -> Result<Vec<usize>> {
    if input.len() > batch.len() {
        return Err(CpuError::InternalShape("batch rank".into()));
    }
    let mut out = vec![0; batch.len()];
    let pad = batch.len() - input.len();
    let mut stride = 1usize;
    for i in (0..input.len()).rev() {
        if input[i] != batch[pad + i] && input[i] != 1 {
            return Err(CpuError::Shape("batch broadcast mismatch".into()));
        }
        if input[i] != 1 {
            out[pad + i] = stride;
        }
        stride = mul(stride, input[i])?;
    }
    Ok(out)
}
pub(crate) fn batch_offset(mut flat: usize, shape: &[usize], strides: &[usize]) -> usize {
    let mut result = 0usize;
    for i in (0..shape.len()).rev() {
        result += (flat % shape[i]) * strides[i];
        flat /= shape[i];
    }
    result
}
#[derive(Debug)]
pub(crate) struct MatmulLayout {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a_batch: Vec<usize>,
    pub b_batch: Vec<usize>,
    pub batch: Vec<usize>,
    pub output: Vec<usize>,
    pub right_vector: bool,
    pub output_len: usize,
}
impl MatmulLayout {
    pub fn new(a: &[usize], b: &[usize]) -> Result<Self> {
        if a.is_empty() || b.is_empty() {
            return Err(CpuError::Shape("matmul requires rank >= 1".into()));
        }
        let left_vector = a.len() == 1;
        let right_vector = b.len() == 1;
        let (m, k, a_batch) = if left_vector {
            (1, a[0], vec![])
        } else {
            (a[a.len() - 2], a[a.len() - 1], a[..a.len() - 2].to_vec())
        };
        let (bk, n, b_batch) = if right_vector {
            (b[0], 1, vec![])
        } else {
            (b[b.len() - 2], b[b.len() - 1], b[..b.len() - 2].to_vec())
        };
        if k != bk {
            return Err(CpuError::Shape(format!(
                "contracting dimensions {k} and {bk} differ"
            )));
        }
        let batch = broadcast(&a_batch, &b_batch)?;
        let mut output = batch.clone();
        if !left_vector {
            output.push(m);
        }
        if !right_vector {
            output.push(n);
        }
        let output_len = numel(&output)?;
        Ok(Self {
            m,
            n,
            k,
            a_batch,
            b_batch,
            batch,
            output,
            right_vector,
            output_len,
        })
    }
}
