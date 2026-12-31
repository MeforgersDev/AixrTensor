use crate::{Error, Result};
use aixr_graph::schema::{FloatType, Scalar, TensorData};
use aixr_memory::{Buffer, BufferPool, Request};

fn elements(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d).ok_or(Error::Overflow))
}
pub(crate) fn logical_bytes(shape: &[usize], dtype: FloatType) -> Result<usize> {
    elements(shape)?
        .checked_mul(dtype.byte_size())
        .ok_or(Error::Overflow)
}
/// Actual pooled dense little-endian host representation, independent of graph
/// temporary core storage. Immutable clones share the owning backing allocation.
#[derive(Debug, Clone)]
pub struct PooledTensor {
    shape: Vec<usize>,
    dtype: FloatType,
    buffer: Buffer,
}
impl PooledTensor {
    pub(crate) fn allocate(pool: &BufferPool, shape: Vec<usize>, dtype: FloatType) -> Result<Self> {
        let len = logical_bytes(&shape, dtype)?;
        let buffer = pool.allocate(Request::new(len, dtype.byte_size()))?;
        Ok(Self {
            shape,
            dtype,
            buffer,
        })
    }
    pub(crate) fn encode(&mut self, data: &TensorData) -> Result<()> {
        if data.shape != self.shape
            || data.dtype != self.dtype
            || data.data.len() != elements(&self.shape)?
        {
            return Err(Error::Internal("output/input tensor metadata mismatch"));
        }
        let bytes = self.buffer.try_make_mut()?;
        match self.dtype {
            FloatType::F32 => {
                for (slot, scalar) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&data.data) {
                    slot.copy_from_slice(&(scalar.value() as f32).to_le_bytes());
                }
            }
            FloatType::F64 => {
                for (slot, scalar) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(&data.data) {
                    slot.copy_from_slice(&scalar.value().to_le_bytes());
                }
            }
        }
        Ok(())
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn dtype(&self) -> FloatType {
        self.dtype
    }
    pub fn as_bytes(&self) -> &[u8] {
        self.buffer.as_slice()
    }
    pub fn logical_bytes(&self) -> usize {
        self.buffer.len()
    }
    pub fn capacity_bytes(&self) -> usize {
        self.buffer.capacity_bytes()
    }
    pub fn allocation_id(&self) -> aixr_memory::AllocationId {
        self.buffer.id()
    }
    pub fn to_tensor_data(&self) -> Result<TensorData> {
        let n = elements(&self.shape)?;
        let mut data = Vec::new();
        data.try_reserve_exact(n)
            .map_err(|_| Error::GraphExecution("output scalar allocation failed".into()))?;
        match self.dtype {
            FloatType::F32 => {
                for b in self.as_bytes().as_chunks::<4>().0 {
                    data.push(Scalar::from_value(f64::from(f32::from_le_bytes(*b))));
                }
            }
            FloatType::F64 => {
                for b in self.as_bytes().as_chunks::<8>().0 {
                    data.push(Scalar::from_value(f64::from_le_bytes(*b)));
                }
            }
        }
        if data.len() != n {
            return Err(Error::Internal("decoded output length"));
        }
        Ok(TensorData {
            shape: self.shape.clone(),
            dtype: self.dtype,
            data,
        })
    }
    /// Read a native CPU tensor by checked typed conversion; this is an explicit
    /// copy into aixr-core's separate storage, not a zero-copy or pool-backed core allocation.
    pub fn to_core_tensor(&self) -> Result<aixr_core::Tensor> {
        match self.dtype {
            FloatType::F32 => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(elements(&self.shape)?)
                    .map_err(|_| Error::GraphExecution("F32 readback allocation failed".into()))?;
                for b in self.as_bytes().as_chunks::<4>().0 {
                    values.push(f32::from_le_bytes(*b));
                }
                aixr_core::Tensor::from_f32(values, &self.shape)
                    .map_err(|e| Error::GraphExecution(e.to_string()))
            }
            FloatType::F64 => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(elements(&self.shape)?)
                    .map_err(|_| Error::GraphExecution("F64 readback allocation failed".into()))?;
                for b in self.as_bytes().as_chunks::<8>().0 {
                    values.push(f64::from_le_bytes(*b));
                }
                aixr_core::Tensor::from_f64(values, &self.shape)
                    .map_err(|e| Error::GraphExecution(e.to_string()))
            }
        }
    }
}
