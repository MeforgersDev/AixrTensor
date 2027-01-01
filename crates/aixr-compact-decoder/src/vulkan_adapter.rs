//! Native decoder output-head LoRA attachment. Wire is a bounded,
//! project-specific literal F32 adapter format, not a PEFT/safetensors
//! import claim; exact base identity is mandatory.
use super::vulkan_model::{Error, Result};
use sha2::{Digest, Sha256};
const MAGIC: &[u8; 8] = b"AXOLRA01";
#[derive(Debug, Clone, PartialEq)]
pub struct OutputAdapter {
    pub(crate) base: [u8; 32],
    pub(crate) width: usize,
    pub(crate) vocab: usize,
    pub(crate) rank: usize,
    pub(crate) alpha: f32,
    pub(crate) a: Vec<f32>,
    pub(crate) b: Vec<f32>,
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
impl OutputAdapter {
    /// A=[width,rank], B=[rank,vocab], alpha/r scaling.
    pub fn new(
        base: [u8; 32],
        width: usize,
        vocab: usize,
        rank: usize,
        alpha: f32,
        a: Vec<f32>,
        b: Vec<f32>,
    ) -> Result<Self> {
        if width == 0
            || vocab == 0
            || rank == 0
            || rank > width.min(vocab)
            || !alpha.is_finite()
            || alpha <= 0.
            || a.len() != mul(width, rank)?
            || b.len() != mul(rank, vocab)?
            || a.iter().chain(&b).any(|x| !x.is_finite())
        {
            return Err(Error::Invalid("adapter geometry/weight values"));
        }
        Ok(Self {
            base,
            width,
            vocab,
            rank,
            alpha,
            a,
            b,
        })
    }
    pub fn base_identity(&self) -> [u8; 32] {
        self.base
    }
    pub fn shape(&self) -> [usize; 3] {
        [self.width, self.rank, self.vocab]
    }
    pub fn a(&self) -> &[f32] {
        &self.a
    }
    pub fn b(&self) -> &[f32] {
        &self.b
    }
    pub fn alpha(&self) -> f32 {
        self.alpha
    }
    pub fn identity(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(MAGIC);
        h.update(self.base);
        for n in [self.width, self.vocab, self.rank] {
            h.update((n as u64).to_le_bytes());
        }
        h.update(self.alpha.to_bits().to_le_bytes());
        for v in self.a.iter().chain(&self.b) {
            h.update(v.to_bits().to_le_bytes());
        }
        h.finalize().into()
    }
    pub fn encode(&self, max_bytes: usize) -> Result<Vec<u8>> {
        let size = add(
            8 + 32 + 24 + 4 + 32,
            mul(add(self.a.len(), self.b.len())?, 4)?,
        )?;
        if size > max_bytes {
            return Err(Error::Limit("adapter wire bytes"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(size).map_err(|_| Error::Allocation)?;
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.base);
        for n in [self.width, self.vocab, self.rank] {
            out.extend_from_slice(&(n as u64).to_le_bytes());
        }
        out.extend_from_slice(&self.alpha.to_bits().to_le_bytes());
        for v in self.a.iter().chain(&self.b) {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let digest = Sha256::digest(&out);
        out.extend_from_slice(&digest);
        Ok(out)
    }
    pub fn decode(bytes: &[u8], max_bytes: usize, max_elements: usize) -> Result<Self> {
        if bytes.len() > max_bytes || bytes.len() < 100 {
            return Err(Error::Limit("adapter wire bytes"));
        }
        let (payload, checksum) = bytes.split_at(bytes.len() - 32);
        if Sha256::digest(payload).as_slice() != checksum
            || payload.get(..8) != Some(MAGIC.as_slice())
        {
            return Err(Error::Invalid("adapter checksum/magic"));
        }
        let base: [u8; 32] = payload[8..40]
            .try_into()
            .map_err(|_| Error::Invalid("adapter base"))?;
        let n = |offset| -> Result<usize> {
            let v = u64::from_le_bytes(
                payload[offset..offset + 8]
                    .try_into()
                    .map_err(|_| Error::Invalid("adapter dimension"))?,
            );
            usize::try_from(v).map_err(|_| Error::Overflow)
        };
        let (width, vocab, rank) = (n(40)?, n(48)?, n(56)?);
        let alpha = f32::from_le_bytes(
            payload[64..68]
                .try_into()
                .map_err(|_| Error::Invalid("adapter alpha"))?,
        );
        let na = mul(width, rank)?;
        let nb = mul(rank, vocab)?;
        let count = add(na, nb)?;
        if count > max_elements || add(68, mul(count, 4)?)? != payload.len() {
            return Err(Error::Limit("adapter elements/length"));
        }
        let data = |slice: &[u8]| -> Result<Vec<f32>> {
            let mut out = Vec::new();
            out.try_reserve_exact(slice.len() / 4)
                .map_err(|_| Error::Allocation)?;
            out.extend(
                slice
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|v| f32::from_le_bytes(*v)),
            );
            Ok(out)
        };
        let split = add(68, mul(na, 4)?)?;
        Self::new(
            base,
            width,
            vocab,
            rank,
            alpha,
            data(&payload[68..split])?,
            data(&payload[split..])?,
        )
    }
}

/// Native frozen decoder output-head training integration. Initialization
/// explicitly copies the transposed dense base projection once for checked
/// parameter registry setup; features and optimization remain on device.
/// The base model is immutable and is never owned by the optimizer.
#[cfg(feature = "vulkan-adapter-training")]
pub struct HeadTrainer {
    plan: aixr_training_runtime::vulkan_training::LoraPlan,
    trainer: aixr_training_runtime::vulkan_training::Trainer,
    base: [u8; 32],
    width: usize,
    vocab: usize,
    rank: usize,
    alpha: f32,
}
#[cfg(feature = "vulkan-adapter-training")]
impl HeadTrainer {
    pub fn new(
        model: &super::vulkan_model::VulkanModel,
        initial: OutputAdapter,
        batch: usize,
        optimizer: aixr_training_runtime::vulkan_training::AdamW,
        limits: aixr_training_runtime::vulkan_training::Limits,
    ) -> Result<Self> {
        use aixr_training_runtime::vulkan_training::{LoraAdapter, LoraPlan, Trainer};
        if initial.base != model.base_identity()
            || initial.width != model.config().width
            || initial.vocab != model.config().vocab
        {
            return Err(Error::Invalid("head trainer base identity/shape"));
        }
        let plan = LoraPlan::compile(
            batch,
            initial.width,
            initial.vocab,
            vec![LoraAdapter {
                name: "head".into(),
                rank: initial.rank,
                alpha: initial.alpha,
                trainable: true,
            }],
            limits,
        )?;
        let gpu = model.backend();
        // Explicit one-time host snapshot binds the frozen base to checkpoint
        // identity. The actual forward/backward never re-downloads it.
        let base = gpu.download(&model.frozen_dense_output_device()?)?;
        let initial_values = std::collections::BTreeMap::from([
            ("base.weight".into(), base),
            ("head.a".into(), initial.a),
            ("head.b".into(), initial.b),
        ]);
        let trainer = Trainer::new(gpu.clone(), plan.plan.clone(), &initial_values, optimizer)?;
        Ok(Self {
            plan,
            trainer,
            base: initial.base,
            width: initial.width,
            vocab: initial.vocab,
            rank: initial.rank,
            alpha: initial.alpha,
        })
    }
    pub fn step_device(
        &mut self,
        features: &aixr_vulkan::GpuBuffer,
        target: &aixr_vulkan::GpuBuffer,
    ) -> Result<aixr_training_runtime::vulkan_training::Report> {
        Ok(self
            .trainer
            .step_device(&[features.clone(), target.clone()])?)
    }
    pub fn prediction_device(
        &self,
        features: &aixr_vulkan::GpuBuffer,
        target: &aixr_vulkan::GpuBuffer,
    ) -> Result<aixr_vulkan::GpuBuffer> {
        Ok(self
            .trainer
            .evaluate_device(&[features.clone(), target.clone()], self.plan.prediction)?)
    }
    pub fn checkpoint(&self) -> Result<Vec<u8>> {
        Ok(self.trainer.checkpoint()?)
    }
    pub fn restore_checkpoint(&mut self, bytes: &[u8]) -> Result<()> {
        Ok(self.trainer.restore_checkpoint(bytes)?)
    }
    pub fn export_adapter(&self) -> Result<OutputAdapter> {
        OutputAdapter::new(
            self.base,
            self.width,
            self.vocab,
            self.rank,
            self.alpha,
            self.trainer.parameter("head.a")?,
            self.trainer.parameter("head.b")?,
        )
    }
    pub fn step_count(&self) -> u64 {
        self.trainer.step_count()
    }
}
