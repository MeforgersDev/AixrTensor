//! Additional checked eager operators and immutable worker-aware packed RHS.
use super::*;
pub use aixr_core::ops::MatmulExecution;

#[derive(Debug)]
pub struct EagerSortResult {
    pub values: EagerTensor,
    /// Same device as values; exact I64 indices.
    pub indices: EagerTensor,
}
#[derive(Debug)]
pub struct EagerMatmulOutcome {
    pub tensor: EagerTensor,
    pub worker_partitions: usize,
    pub folded_shared_rhs: bool,
}
#[derive(Debug, Clone)]
pub struct EagerPreparedMatmul {
    rhs: ops::PreparedMatmul,
}
#[derive(Debug)]
pub struct EagerPreparedOutcome {
    pub tensor: EagerTensor,
    pub worker_partitions: usize,
    pub packed_rhs_bytes: usize,
    pub left_materialized: bool,
}
impl EagerPreparedMatmul {
    /// Retain native packed RHS panels for repeated matching CPU products.
    pub fn new(rhs: &EagerTensor, max_packed_bytes: usize) -> Result<Self> {
        Ok(Self {
            rhs: ops::PreparedMatmul::new(dense(rhs)?, max_packed_bytes)?,
        })
    }
    pub fn shape(&self) -> [usize; 2] {
        self.rhs.shape()
    }
    pub fn dtype(&self) -> ElementType {
        match self.rhs.dtype() {
            DType::F32 => ElementType::F32,
            DType::F64 => ElementType::F64,
        }
    }
    pub fn packed_bytes(&self) -> usize {
        self.rhs.packed_bytes()
    }
    pub fn shares_panels(&self, b: &Self) -> bool {
        self.rhs.shares_panels(&b.rhs)
    }
    pub fn execute(
        &self,
        lhs: &EagerTensor,
        policy: MatmulExecution,
    ) -> Result<EagerPreparedOutcome> {
        let r = self.rhs.execute(dense(lhs)?, policy)?;
        Ok(EagerPreparedOutcome {
            tensor: r.tensor.into(),
            worker_partitions: r.worker_partitions,
            packed_rhs_bytes: r.packed_rhs_bytes,
            left_materialized: r.left_materialized,
        })
    }
}
fn dense(t: &EagerTensor) -> Result<&Tensor> {
    t.as_dense().ok_or_else(|| {
        unsupported("operation requires CPU dense F32/F64; use explicit type/device conversion")
    })
}
fn indices(r: ops::IndexResult) -> Result<EagerTensor> {
    let mut data = Vec::new();
    data.try_reserve_exact(r.indices.len())
        .map_err(|e| Error::Allocation(e.to_string()))?;
    for i in r.indices {
        data.push(i64::try_from(i).map_err(|_| Error::Overflow)?)
    }
    Ok(TypedTensor::from_vec(data, &r.shape)?.into())
}
impl EagerTensor {
    pub fn matmul_with_execution(
        &self,
        b: &Self,
        policy: MatmulExecution,
    ) -> Result<EagerMatmulOutcome> {
        let r = ops::matmul_with_execution(dense(self)?, dense(b)?, policy)?;
        Ok(EagerMatmulOutcome {
            tensor: r.tensor.into(),
            worker_partitions: r.worker_partitions,
            folded_shared_rhs: r.folded_shared_rhs,
        })
    }
    /// CPU dense arg extrema retain the core's first-NaN/first-index tie
    /// policy; GPU TopK ranks NaNs last and is not substituted here.
    pub fn argmax(&self, axis: usize, keepdim: bool) -> Result<Self> {
        indices(ops::argmax(dense(self)?, axis, keepdim)?)
    }
    pub fn argmin(&self, axis: usize, keepdim: bool) -> Result<Self> {
        indices(ops::argmin(dense(self)?, axis, keepdim)?)
    }
    pub fn topk(
        &self,
        axis: usize,
        k: usize,
        largest: bool,
        max_scratch_bytes: u64,
    ) -> Result<EagerSortResult> {
        #[cfg(not(feature = "vulkan"))]
        let _ = max_scratch_bytes;
        match &self.0 {
            Storage::Dense(t) => {
                let r = ops::topk(t, axis, k, largest)?;
                Ok(EagerSortResult {
                    values: r.values.into(),
                    indices: indices(r.indices)?,
                })
            }
            #[cfg(feature = "vulkan")]
            Storage::Gpu(t, b) => {
                let r = b
                    .typed_topk(t, axis, k, largest, max_scratch_bytes)
                    .map_err(gpu_error)?;
                Ok(EagerSortResult {
                    values: Self(Storage::Gpu(r.values, b.clone())),
                    indices: Self(Storage::Gpu(r.indices, b.clone())),
                })
            }
            _ => Err(unsupported(
                "topk requires CPU dense or supported typed resident dtype",
            )),
        }
    }
    pub fn sort(
        &self,
        axis: usize,
        descending: bool,
        max_scratch_bytes: u64,
    ) -> Result<EagerSortResult> {
        let n = *self
            .shape()
            .get(axis)
            .ok_or_else(|| Error::Bounds("sort axis outside rank".into()))?;
        self.topk(axis, n, descending, max_scratch_bytes)
    }
    pub fn variance(&self, axes: &[usize], keepdim: bool, correction: usize) -> Result<Self> {
        Ok(ops::variance(dense(self)?, axes, keepdim, correction)?.into())
    }
    pub fn stddev(&self, axes: &[usize], keepdim: bool, correction: usize) -> Result<Self> {
        Ok(ops::stddev(dense(self)?, axes, keepdim, correction)?.into())
    }
    /// CPU dense or resident typed conditional selection. No implicit transfer.
    pub fn where_select(mask: &Self, a: &Self, b: &Self) -> Result<Self> {
        if !mask.device().same_context(&a.device()) || !a.device().same_context(&b.device()) {
            return Err(unsupported("select crosses device contexts"));
        }
        match (&mask.0, &a.0, &b.0) {
            (Storage::Bool(m), Storage::Dense(a), Storage::Dense(b)) => {
                Ok(ops::where_select(&m.to_vec()?, m.shape(), a, b)?.into())
            }
            #[cfg(feature = "vulkan")]
            (Storage::Gpu(m, _), Storage::Gpu(a, backend), Storage::Gpu(b, _)) => {
                Ok(Self(Storage::Gpu(
                    backend.typed_select(m, a, b).map_err(gpu_error)?,
                    backend.clone(),
                )))
            }
            _ => Err(unsupported(
                "selection requires CPU Boolean/dense or supported typed resident inputs",
            )),
        }
    }
    pub fn index_update(&self, axis: usize, indices: &[usize], values: &Self) -> Result<Self> {
        Ok(ops::index_update(dense(self)?, axis, indices, dense(values)?)?.into())
    }
    pub fn slice_update(&self, axis: usize, start: usize, values: &Self) -> Result<Self> {
        Ok(ops::slice_update(dense(self)?, axis, start, dense(values)?)?.into())
    }
    /// Reproducible CPU uniform random tensor, not a cryptographic RNG.
    pub fn random_uniform(shape: &[usize], dtype: ElementType, seed: u64) -> Result<Self> {
        let d = dtype
            .dense()
            .ok_or_else(|| unsupported("random_uniform requires F32 or F64"))?;
        Ok(ops::random_uniform(shape, d, seed)?.into())
    }
}
