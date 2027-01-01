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

/// A standard LoRA projection stores A=[rank,input], B=[output,rank].
/// Both matrices are immutable and attached to a specific model identity.
#[derive(Debug, Clone)]
pub struct ProjectionAdapter {
    pub input: usize,
    pub output: usize,
    pub rank: usize,
    pub alpha: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}
impl ProjectionAdapter {
    fn validate(&self) -> Result<()> {
        if self.input == 0
            || self.output == 0
            || self.rank == 0
            || self.rank > self.input.min(self.output)
            || !self.alpha.is_finite()
            || self.alpha <= 0.
            || self.a.len() != mul(self.rank, self.input)?
            || self.b.len() != mul(self.output, self.rank)?
            || self.a.iter().chain(&self.b).any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("projection adapter"));
        }
        Ok(())
    }
    pub fn bytes(&self) -> Result<usize> {
        mul(add(add(self.a.len(), self.b.len())?, self.output)?, 4)
    }
}
#[derive(Debug, Clone)]
pub struct ModelAdapter {
    pub base: [u8; 32],
    /// Canonical GGUF base weight names without ".weight".
    pub projections: std::collections::BTreeMap<String, ProjectionAdapter>,
}
impl ModelAdapter {
    pub fn validate(&self) -> Result<()> {
        if self.projections.is_empty() || self.projections.len() > 4096 {
            return Err(Error::Invalid("adapter projection count"));
        }
        for (name, p) in &self.projections {
            if name.is_empty()
                || name.len() > 128
                || !name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_')
            {
                return Err(Error::Invalid("adapter name"));
            }
            p.validate()?;
        }
        Ok(())
    }
    pub fn identity(&self) -> Result<[u8; 32]> {
        self.validate()?;
        let mut h = Sha256::new();
        h.update(b"AX_MODEL_LORA_01");
        h.update(self.base);
        for (name, p) in &self.projections {
            h.update((name.len() as u64).to_le_bytes());
            h.update(name.as_bytes());
            for v in [p.input, p.output, p.rank] {
                h.update((v as u64).to_le_bytes());
            }
            h.update(p.alpha.to_bits().to_le_bytes());
            for v in p.a.iter().chain(&p.b) {
                h.update(v.to_bits().to_le_bytes());
            }
        }
        Ok(h.finalize().into())
    }
    /// Standard GGUF adapter file: general.type=adapter, adapter.type=lora,
    /// adapter.lora.alpha and paired *.weight.lora_a/*.weight.lora_b.
    /// Caller explicitly binds the external file to the reviewed base digest.
    pub fn from_gguf(
        bytes: &[u8],
        base: [u8; 32],
        limits: &aixr_gguf::Limits,
        max_bytes: usize,
    ) -> Result<Self> {
        use aixr_gguf::Value;
        if bytes.len() > max_bytes {
            return Err(Error::Limit("adapter file bytes"));
        }
        let g = aixr_gguf::parse(bytes, limits).map_err(|_| Error::Invalid("adapter GGUF"))?;
        if g.metadata.get("general.type") != Some(&Value::String("adapter"))
            || g.metadata.get("adapter.type") != Some(&Value::String("lora"))
        {
            return Err(Error::Invalid("adapter GGUF type"));
        }
        let alpha = match g.metadata.get("adapter.lora.alpha") {
            Some(Value::F32(v)) => *v,
            _ => return Err(Error::Invalid("adapter alpha")),
        };
        let mut pairs = std::collections::BTreeMap::<String, [Option<&str>; 2]>::new();
        for d in g.descriptors() {
            let (name, idx) = if let Some(n) = d.name.strip_suffix(".weight.lora_a") {
                (n, 0)
            } else if let Some(n) = d.name.strip_suffix(".weight.lora_b") {
                (n, 1)
            } else {
                return Err(Error::Unsupported("GGUF adapter tensor"));
            };
            if !matches!(
                d.dtype,
                aixr_gguf::Type::F32 | aixr_gguf::Type::F16 | aixr_gguf::Type::Bf16
            ) {
                return Err(Error::Unsupported("adapter dtype"));
            }
            if pairs.entry(name.into()).or_default()[idx]
                .replace(d.name)
                .is_some()
            {
                return Err(Error::Invalid("duplicate adapter tensor"));
            }
        }
        let mut projections = std::collections::BTreeMap::new();
        for (name, pair) in pairs {
            let a = g
                .tensor(pair[0].ok_or(Error::Invalid("missing A"))?)
                .map_err(|_| Error::Invalid("A"))?;
            let b = g
                .tensor(pair[1].ok_or(Error::Invalid("missing B"))?)
                .map_err(|_| Error::Invalid("B"))?;
            let ad = a.descriptor().dimensions.as_slice();
            let bd = b.descriptor().dimensions.as_slice();
            if ad.len() != 2 || bd.len() != 2 || ad[1] != bd[0] {
                return Err(Error::Invalid("adapter dimensions"));
            }
            projections.insert(
                name,
                ProjectionAdapter {
                    input: ad[0],
                    output: bd[1],
                    rank: ad[1],
                    alpha,
                    a: a.decode().map_err(|_| Error::Invalid("A decode"))?,
                    b: b.decode().map_err(|_| Error::Invalid("B decode"))?,
                },
            );
        }
        let x = Self { base, projections };
        x.validate()?;
        Ok(x)
    }
}

impl ModelAdapter {
    pub fn from_peft_config(
        bytes: &[u8],
        config: &[u8],
        base: [u8; 32],
        rope_heads: Option<(usize, usize)>,
        limits: &aixr_model_loader::Limits,
    ) -> Result<Self> {
        let parsed = aixr_model_loader::safetensors::PeftLoraConfig::parse(
            config,
            limits.container.max_header_bytes.min(1 << 20),
        )
        .map_err(|_| Error::Invalid("PEFT config"))?;
        let model = Self::from_peft(bytes, base, parsed.alpha, rope_heads, limits)?;
        if model.projections.values().any(|p| p.rank != parsed.rank) {
            return Err(Error::Invalid("PEFT rank configuration"));
        }
        Ok(model)
    }
    /// Standard PEFT SafeTensors A/B pairs for the Llama-style module
    /// namespace. Explicit alpha and RoPE row convention are metadata
    /// supplied by the caller after inspecting adapter_config.json.
    pub fn from_peft(
        bytes: &[u8],
        base: [u8; 32],
        alpha: f32,
        rope_heads: Option<(usize, usize)>,
        limits: &aixr_model_loader::Limits,
    ) -> Result<Self> {
        use aixr_model_loader::safetensors::TensorView;
        let f = aixr_model_loader::safetensors::parse_file(bytes, limits)
            .map_err(|_| Error::Invalid("PEFT safetensors"))?;
        let mut pairs = std::collections::BTreeMap::<String, [Option<&TensorView<'_>>; 2]>::new();
        for (name, tensor) in &f.tensors {
            let n = name
                .strip_prefix("base_model.model.")
                .ok_or(Error::Unsupported("PEFT prefix"))?;
            let (n, idx) = if let Some(n) = n.strip_suffix(".lora_A.weight") {
                (n, 0)
            } else if let Some(n) = n.strip_suffix(".lora_B.weight") {
                (n, 1)
            } else {
                return Err(Error::Unsupported("PEFT non LoRA parameter"));
            };
            let canonical = if n == "lm_head" {
                "output".to_string()
            } else {
                let n = n
                    .strip_prefix("model.layers.")
                    .ok_or(Error::Unsupported("PEFT layer"))?;
                let (layer, m) = n.split_once('.').ok_or(Error::Invalid("PEFT layer"))?;
                let id = layer
                    .parse::<usize>()
                    .map_err(|_| Error::Invalid("PEFT layer number"))?;
                let p = match m {
                    "self_attn.q_proj" => "attn_q",
                    "self_attn.k_proj" => "attn_k",
                    "self_attn.v_proj" => "attn_v",
                    "self_attn.o_proj" => "attn_output",
                    "mlp.gate_proj" => "ffn_gate",
                    "mlp.up_proj" => "ffn_up",
                    "mlp.down_proj" => "ffn_down",
                    _ => return Err(Error::Unsupported("PEFT module")),
                };
                format!("blk.{id}.{p}")
            };
            if pairs.entry(canonical).or_default()[idx]
                .replace(tensor)
                .is_some()
            {
                return Err(Error::Invalid("duplicate PEFT tensor"));
            }
        }
        let decode = |t: &TensorView<'_>| -> Result<Vec<f32>> {
            let desc = aixr_gguf::BorrowedTensor {
                name: "adapter",
                dimensions: t.shape.iter().rev().copied().collect(),
                dtype: t.dtype,
                bytes: t.bytes,
            };
            let ix =
                aixr_gguf::borrowed_tensor_index(Default::default(), vec![desc], &limits.container)
                    .map_err(|_| Error::Invalid("PEFT adapter layout"))?;
            ix.tensor("adapter")
                .and_then(|t| t.decode())
                .map_err(|_| Error::Invalid("PEFT adapter dtype"))
        };
        let mut projections = std::collections::BTreeMap::new();
        for (name, pair) in pairs {
            let a = pair[0].ok_or(Error::Invalid("PEFT missing A"))?;
            let b = pair[1].ok_or(Error::Invalid("PEFT missing B"))?;
            if a.shape.len() != 2 || b.shape.len() != 2 || a.shape[0] != b.shape[1] {
                return Err(Error::Invalid("PEFT shape"));
            }
            let rank = a.shape[0];
            let output = b.shape[0];
            let mut bdata = decode(b)?;
            let heads = rope_heads.and_then(|(q, k)| {
                if name.ends_with(".attn_q") {
                    Some(q)
                } else if name.ends_with(".attn_k") {
                    Some(k)
                } else {
                    None
                }
            });
            if let Some(heads) = heads {
                if heads == 0 || output % heads != 0 || (output / heads) % 2 != 0 {
                    return Err(Error::Invalid("PEFT rotary shape"));
                }
                let d = output / heads;
                let original = bdata.clone();
                for h in 0..heads {
                    for j in 0..d {
                        let src = h * d + (j % 2) * (d / 2) + j / 2;
                        let dst = h * d + j;
                        bdata[dst * rank..(dst + 1) * rank]
                            .copy_from_slice(&original[src * rank..(src + 1) * rank]);
                    }
                }
            }
            projections.insert(
                name,
                ProjectionAdapter {
                    input: a.shape[1],
                    output,
                    rank,
                    alpha,
                    a: decode(a)?,
                    b: bdata,
                },
            );
        }
        let x = Self { base, projections };
        x.validate()?;
        Ok(x)
    }
}
