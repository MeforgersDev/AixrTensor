//! Bounded sequential native GPU layer execution over immutable RAM/disk
//! weight storage. Each layer's F32 projections are acquired on demand,
//! uploaded, evaluated using resident activations, and released before the
//! next layer. The host tier supplies real automatic LRU disk spill/reload.
//! This is a reusable dense layer runner, not generic transformer offload.
use aixr_memory::tier::{TensorKey, TensorPolicy, TensorTier, TierDType, TierLimits, TierSpec};
use aixr_vulkan::{GpuBuffer, UnaryOp, VulkanBackend};
use std::path::Path;

#[derive(Debug)]
pub enum OffloadError {
    Tier(aixr_memory::tier::TierError),
    Vulkan(aixr_vulkan::Error),
    Invalid(&'static str),
    Limit(&'static str),
}
impl From<aixr_memory::tier::TierError> for OffloadError {
    fn from(value: aixr_memory::tier::TierError) -> Self {
        Self::Tier(value)
    }
}
impl From<aixr_vulkan::Error> for OffloadError {
    fn from(value: aixr_vulkan::Error) -> Self {
        Self::Vulkan(value)
    }
}
impl std::fmt::Display for OffloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for OffloadError {}
type Result<T> = std::result::Result<T, OffloadError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerActivation {
    Identity,
    Relu,
    Tanh,
    Silu,
}
#[derive(Clone, Copy, Debug)]
pub struct LayerOffloadLimits {
    pub max_layers: usize,
    pub max_device_weight_bytes: u64,
    pub max_terms: u64,
}
impl Default for LayerOffloadLimits {
    fn default() -> Self {
        Self {
            max_layers: 4096,
            max_device_weight_bytes: 128 << 20,
            max_terms: 1 << 32,
        }
    }
}
struct Layer {
    input: usize,
    output: usize,
    weight: TensorKey,
    bias: Option<TensorKey>,
    activation: LayerActivation,
}
pub struct OffloadedLayers {
    tier: TensorTier,
    layers: Vec<Layer>,
    input_width: usize,
    limits: LayerOffloadLimits,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct OffloadReport {
    pub executed_layers: usize,
    pub weight_upload_bytes: u64,
    pub tensor_download_bytes: u64,
    pub peak_layer_allocation_bytes: u64,
    pub disk_reads: u64,
    pub disk_writes: u64,
    pub host_evictions: u64,
}
fn payload(data: &[f32]) -> Result<Vec<u8>> {
    if !data.iter().all(|v| v.is_finite()) {
        return Err(OffloadError::Invalid("nonfinite weight"));
    }
    let size = data
        .len()
        .checked_mul(4)
        .ok_or(OffloadError::Limit("weight bytes"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(size)
        .map_err(|_| OffloadError::Limit("weight staging allocation"))?;
    out.extend(data.iter().flat_map(|v| v.to_le_bytes()));
    Ok(out)
}
impl OffloadedLayers {
    pub fn new(
        input_width: usize,
        tier_limits: TierLimits,
        disk_parent: &Path,
        limits: LayerOffloadLimits,
    ) -> Result<Self> {
        if input_width == 0
            || limits.max_layers == 0
            || limits.max_layers > 4096
            || limits.max_device_weight_bytes == 0
            || limits.max_terms == 0
        {
            return Err(OffloadError::Invalid("layer offload limits"));
        }
        Ok(Self {
            tier: TensorTier::new(tier_limits, Some(disk_parent))?,
            layers: vec![],
            input_width,
            limits,
        })
    }
    pub fn output_width(&self) -> usize {
        self.layers.last().map_or(self.input_width, |l| l.output)
    }
    pub fn tier_stats(&self) -> Result<aixr_memory::tier::TierStats> {
        Ok(self.tier.stats()?)
    }
    /// Register layers in execution order. No GPU weights are allocated at
    /// registration; old host weights spill when the tier is under pressure.
    pub fn push(
        &mut self,
        output: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        activation: LayerActivation,
    ) -> Result<()> {
        let input = self.output_width();
        if output == 0
            || self.layers.len() >= self.limits.max_layers
            || input.checked_mul(output) != Some(weight.len())
            || bias.is_some_and(|v| v.len() != output)
        {
            return Err(OffloadError::Invalid("layer geometry"));
        }
        let bytes = weight
            .len()
            .checked_add(bias.map_or(0, <[f32]>::len))
            .and_then(|n| n.checked_mul(4))
            .ok_or(OffloadError::Limit("layer weight bytes"))?;
        if bytes as u64 > self.limits.max_device_weight_bytes {
            return Err(OffloadError::Limit("layer device weight budget"));
        }
        let wb = payload(weight)?;
        let bb = bias.map(payload).transpose()?;
        self.layers
            .try_reserve(1)
            .map_err(|_| OffloadError::Limit("layer descriptors"))?;
        let weight = self.tier.insert(
            TierSpec {
                dtype: TierDType::F32,
                shape: vec![input, output],
            },
            &wb,
            TensorPolicy::Spill,
        )?;
        let bias = match bb {
            Some(b) => match self.tier.insert(
                TierSpec {
                    dtype: TierDType::F32,
                    shape: vec![output],
                },
                &b,
                TensorPolicy::Spill,
            ) {
                Ok(k) => Some(k),
                Err(e) => {
                    self.tier.remove(weight)?;
                    return Err(e.into());
                }
            },
            None => None,
        };
        self.layers.push(Layer {
            input,
            output,
            weight,
            bias,
            activation,
        });
        Ok(())
    }

    fn upload(&self, gpu: &VulkanBackend, key: TensorKey) -> Result<GpuBuffer> {
        let lease = self.tier.acquire(key)?;
        let data = lease.data().as_chunks::<4>();
        if !data.1.is_empty() {
            return Err(OffloadError::Invalid("stored F32 payload"));
        }
        let mut decoded = Vec::new();
        decoded
            .try_reserve_exact(data.0.len())
            .map_err(|_| OffloadError::Limit("layer upload staging"))?;
        decoded.extend(data.0.iter().map(|v| f32::from_le_bytes(*v)));
        Ok(gpu.upload(&decoded)?)
    }

    pub fn execute(
        &self,
        gpu: &VulkanBackend,
        input: &GpuBuffer,
        rows: usize,
    ) -> Result<(GpuBuffer, OffloadReport)> {
        if rows == 0
            || self.layers.is_empty()
            || rows.checked_mul(self.input_width) != Some(input.len())
        {
            return Err(OffloadError::Invalid("layer runtime input"));
        }
        let terms = self.layers.iter().try_fold(0u64, |sum, l| {
            let count = (rows as u64)
                .checked_mul(l.input as u64)
                .and_then(|v| v.checked_mul(l.output as u64))
                .ok_or(OffloadError::Limit("layer work"))?;
            sum.checked_add(count)
                .ok_or(OffloadError::Limit("layer work"))
        })?;
        if terms > self.limits.max_terms {
            return Err(OffloadError::Limit("layer work cap"));
        }
        let before = self.tier.stats()?;
        let traffic = gpu.stats();
        let mut current = input.clone();
        let mut peak = 0u64;
        for layer in &self.layers {
            let weight = self.upload(gpu, layer.weight)?;
            let bias = layer.bias.map(|k| self.upload(gpu, k)).transpose()?;
            let allocated = weight
                .allocation_bytes()
                .checked_add(bias.as_ref().map_or(0, GpuBuffer::allocation_bytes))
                .ok_or(OffloadError::Limit("actual layer allocation"))?;
            if allocated > self.limits.max_device_weight_bytes {
                return Err(OffloadError::Limit("actual layer device weight budget"));
            }
            peak = peak.max(allocated);
            current = gpu.matmul_buffers(&current, &weight, rows, layer.input, layer.output)?;
            if let Some(bias) = bias {
                current = gpu.add_bias_buffers(&current, &bias, rows, layer.output)?;
            }
            drop(weight);
            current = match layer.activation {
                LayerActivation::Identity => current,
                LayerActivation::Relu => gpu.unary_buffer(UnaryOp::Relu, &current)?,
                LayerActivation::Tanh => gpu.unary_buffer(UnaryOp::Tanh, &current)?,
                LayerActivation::Silu => gpu.unary_buffer(UnaryOp::Silu, &current)?,
            };
        }
        let after = self.tier.stats()?;
        let t = gpu.stats();
        Ok((
            current,
            OffloadReport {
                executed_layers: self.layers.len(),
                weight_upload_bytes: t
                    .tensor_upload_bytes
                    .saturating_sub(traffic.tensor_upload_bytes),
                tensor_download_bytes: t.download_bytes.saturating_sub(traffic.download_bytes),
                peak_layer_allocation_bytes: peak,
                disk_reads: after.disk_reads.saturating_sub(before.disk_reads),
                disk_writes: after.disk_writes.saturating_sub(before.disk_writes),
                host_evictions: after.evictions.saturating_sub(before.evictions),
            },
        ))
    }
}
