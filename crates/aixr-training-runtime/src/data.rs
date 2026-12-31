use super::{Error, Limits, Result, add, finite, reserve};
use aixr_core::{DType, Tensor, ops};
use aixr_nn::SeededRng;

/// Immutable paired regression matrices. The dataset itself is never stored
/// in the checkpoint; resume requires matching logical values and shapes.
#[derive(Debug, Clone)]
pub struct Dataset {
    input: Tensor,
    target: Tensor,
    fingerprint: u64,
}
pub(crate) fn hash_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    hash
}
pub(crate) const HASH_INIT: u64 = 0xcbf29ce484222325;
impl Dataset {
    pub fn new(input: Tensor, target: Tensor, limits: Limits) -> Result<Self> {
        let mut d = Self {
            input,
            target,
            fingerprint: 0,
        };
        d.validate(limits)?;
        let mut h = HASH_INIT;
        for t in [&d.input, &d.target] {
            for &dim in t.shape() {
                h = hash_bytes(
                    h,
                    &u64::try_from(dim)
                        .map_err(|_| Error::Overflow)?
                        .to_le_bytes(),
                );
            }
            for value in t.to_vec_f64()? {
                h = hash_bytes(h, &value.to_bits().to_le_bytes());
            }
        }
        d.fingerprint = h;
        Ok(d)
    }
    pub(crate) fn validate(&self, limits: Limits) -> Result<()> {
        let (x, y) = (&self.input, &self.target);
        if x.dtype() != DType::F64
            || y.dtype() != DType::F64
            || x.rank() != 2
            || y.rank() != 2
            || x.is_empty()
            || y.is_empty()
            || x.shape()[0] != y.shape()[0]
        {
            return Err(Error::Invalid("dataset nonempty paired F64 matrices"));
        }
        if x.shape()[0] > limits.max_rows
            || add(x.numel(), y.numel())? > limits.max_dataset_elements
            || add(x.storage_len(), y.storage_len())? > limits.max_dataset_elements
        {
            return Err(Error::Limit("dataset rows or elements"));
        }
        finite(x, "dataset input")?;
        finite(y, "dataset target")?;
        Ok(())
    }
    pub fn rows(&self) -> usize {
        self.input.shape()[0]
    }
    pub fn input_width(&self) -> usize {
        self.input.shape()[1]
    }
    pub fn output_width(&self) -> usize {
        self.target.shape()[1]
    }
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
    pub(crate) fn batch(&self, indices: &[usize]) -> Result<(Tensor, Tensor)> {
        if indices.is_empty() || indices.iter().any(|&i| i >= self.rows()) {
            return Err(Error::Invalid("batch indices"));
        }
        Ok((
            ops::index_select(&self.input, 0, indices)?,
            ops::index_select(&self.target, 0, indices)?,
        ))
    }
}
pub(crate) fn order(rows: usize, shuffle: bool, rng: &mut SeededRng) -> Result<Vec<usize>> {
    let mut indices = reserve(rows)?;
    indices.extend(0..rows);
    if shuffle {
        rng.shuffle(&mut indices)?;
    }
    Ok(indices)
}
