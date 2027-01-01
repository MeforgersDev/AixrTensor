//! Transformer projection offload using canonical encoded weight bytes.
//! F32, compact float and GGML block matrices share the same native kernel
//! path as a resident model. A serialized staging lease bounds each model
//! to one transient projection even with concurrent request sessions.
use super::*;
use aixr_memory::tier::{
    TensorKey, TensorPolicy, TensorTier, TierDType, TierLimits, TierSpec, TierStats,
};
use std::{path::Path, sync::Mutex};

#[derive(Clone, Copy, Debug)]
pub struct ModelOffloadLimits {
    pub tier: TierLimits,
    /// Maximum logical native backing for one staged projection. Actual
    /// allocation size is additionally checked and reported independently.
    pub max_projection_device_bytes: usize,
}
impl Default for ModelOffloadLimits {
    fn default() -> Self {
        Self {
            tier: TierLimits::default(),
            max_projection_device_bytes: 128 << 20,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelOffloadStats {
    pub tier: TierStats,
    pub staged_projections: u64,
    pub total_staged_payload_bytes: u64,
    pub peak_projection_allocation_bytes: u64,
}
struct State {
    projections: u64,
    payload: u64,
    peak: u64,
}
pub(super) struct Offloader {
    tier: TensorTier,
    // Guard is retained through native calculation; no second offloaded
    // projection can allocate in this model until the first is released.
    state: Mutex<State>,
    limits: ModelOffloadLimits,
}
pub(super) struct TieredMatrix {
    owner: Arc<Offloader>,
    key: TensorKey,
    dtype: Type,
    rows: usize,
    cols: usize,
}
fn word_bytes(m: &Matrix<'_>) -> Result<usize> {
    checked_mul(m.bytes().len().div_ceil(4), 4)
}
impl Offloader {
    pub(super) fn new(limits: ModelOffloadLimits, disk: &Path) -> Result<Arc<Self>> {
        if limits.max_projection_device_bytes == 0 {
            return Err(Error::Invalid("offload projection budget"));
        }
        Ok(Arc::new(Self {
            tier: TensorTier::new(limits.tier, Some(disk))?,
            state: Mutex::new(State {
                projections: 0,
                payload: 0,
                peak: 0,
            }),
            limits,
        }))
    }
    pub(super) fn admit(&self, m: &Matrix<'_>) -> Result<usize> {
        let n = word_bytes(m)?;
        if n > self.limits.max_projection_device_bytes
            || m.bytes().len() > self.limits.tier.resident_bytes
            || m.bytes().len() > self.limits.tier.max_axis
            || m.bytes().len() > self.limits.tier.max_elements
        {
            return Err(Error::Limit(
                "offloaded projection cannot fit staging budgets",
            ));
        }
        Ok(n)
    }
    pub(super) fn store(self: &Arc<Self>, m: Matrix<'_>) -> Result<DeviceMatrix> {
        self.admit(&m)?;
        let [rows, cols] = m.shape();
        let key = self.tier.insert(
            TierSpec {
                dtype: TierDType::U8,
                shape: vec![m.bytes().len()],
            },
            m.bytes(),
            TensorPolicy::Spill,
        )?;
        Ok(DeviceMatrix {
            rows,
            cols,
            storage: MatrixStorage::Tiered(TieredMatrix {
                owner: self.clone(),
                key,
                dtype: m.dtype(),
                rows,
                cols,
            }),
        })
    }
    pub(super) fn stats(&self) -> Result<ModelOffloadStats> {
        let s = self
            .state
            .lock()
            .map_err(|_| Error::Invalid("offload lock poisoned"))?;
        Ok(ModelOffloadStats {
            tier: self.tier.stats()?,
            staged_projections: s.projections,
            total_staged_payload_bytes: s.payload,
            peak_projection_allocation_bytes: s.peak,
        })
    }
}
impl TieredMatrix {
    pub(super) fn with_matrix<T>(
        &self,
        gpu: &VulkanBackend,
        run: impl FnOnce(&DeviceMatrix) -> Result<T>,
    ) -> Result<T> {
        let mut state = self
            .owner
            .state
            .lock()
            .map_err(|_| Error::Invalid("offload lock poisoned"))?;
        let lease = self.owner.tier.acquire(self.key)?;
        let matrix = Matrix::new(
            self.dtype,
            self.rows,
            self.cols,
            lease.data(),
            aixr_gguf_matmul::Limits {
                max_weight_elements: checked_mul(self.rows, self.cols)?,
                ..Default::default()
            },
        )
        .map_err(|_| Error::Invalid("offloaded matrix encoded integrity"))?;
        self.owner.admit(&matrix)?;
        let logical = word_bytes(&matrix)? as u64;
        let resident = DeviceMatrix::upload(gpu, matrix)?;
        let allocation = match &resident.storage {
            MatrixStorage::Dense(x) => x.allocation_bytes(),
            MatrixStorage::Compact(x) => x.allocation_bytes(),
            MatrixStorage::Ggml(x) => x.allocation_bytes(),
            MatrixStorage::Tiered(_) => return Err(Error::Invalid("recursive offload")),
        };
        state.peak = state.peak.max(allocation);
        if allocation > self.owner.limits.max_projection_device_bytes as u64 {
            return Err(Error::Limit("offload actual device allocation"));
        }
        state.projections = state.projections.checked_add(1).ok_or(Error::Overflow)?;
        state.payload = state.payload.checked_add(logical).ok_or(Error::Overflow)?;
        let result = run(&resident);
        // Explicit release before returning the activation and unlocking.
        drop(resident);
        drop(lease);
        result
    }
}

impl VulkanModel {
    /// Offload every transformer-layer projection; embedding, output and
    /// small norm/bias/rotary vectors remain resident. The original GGUF
    /// representation is preserved, including packed block formats.
    pub fn upload_with_layer_offload(
        model: &Model<'_>,
        gpu: VulkanBackend,
        limits: Limits,
        cache_format: CacheFormat,
        offload: ModelOffloadLimits,
        disk_parent: &Path,
    ) -> Result<Self> {
        let owner = Offloader::new(offload, disk_parent)?;
        Self::upload_internal(model, gpu, limits, cache_format, Some(owner))
    }
    pub fn layer_offload_stats(&self) -> Result<Option<ModelOffloadStats>> {
        self.offloader.as_ref().map(|o| o.stats()).transpose()
    }
}
