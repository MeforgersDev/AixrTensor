//! Explicit resident Vulkan decoder. Every activation, projection, rotary
//! transform, attention, cache update and logit computation is native Vulkan.
//! CPU code validates geometry and constructs immutable coefficient tables.
//! Inference is F32; binary16/BF16 matrices keep compact device storage.
//! Device KV supports immutable dense and packed caches and an explicit
//! shared packed arena with generation-pinned pages.
use crate::load::Layer;
use crate::vulkan_adapter::OutputAdapter;
use crate::Model;
use aixr_decoder::Config;
use aixr_gguf::Type;
use aixr_gguf_matmul::Matrix;
use aixr_precision::{CompactTensor, FloatFormat};
use aixr_vulkan::{
    AttentionOptions, AttentionShape, AxisShape, BinaryOp, GgmlWorkLimit, GpuBuffer,
    GpuCompactOperand, GpuCompactTensor, GpuGgmlMatrix, GpuIndices, GpuPagedPackedKv,
    PackedKvFormat, RowReduction, TransferBudget, UnaryOp, VulkanBackend,
};
use sha2::{Digest, Sha256};
use std::sync::Arc;

mod arena_cache;
use aixr_vulkan::PackedKvArena;
use arena_cache::ArenaHead;
mod cache_snapshot;
mod offload;
pub use offload::{ModelOffloadLimits, ModelOffloadStats};
use offload::{Offloader, TieredMatrix};
mod continuous;
mod request_batch;
pub use continuous::*;
pub use request_batch::{
    append_grouped_requests, append_grouped_requests_device, GroupedBatchLimits, GroupedBatchReport,
};

#[derive(Debug)]
pub enum Error {
    Native(aixr_vulkan::Error),
    Tier(aixr_memory::tier::TierError),
    #[cfg(feature = "vulkan-adapter-training")]
    Training(aixr_training_runtime::vulkan_training::Error),
    Unsupported(&'static str),
    Invalid(&'static str),
    Limit(&'static str),
    InvalidToken(usize),
    NonFinite(&'static str),
    Overflow,
    Allocation,
    Cancelled,
}
impl From<aixr_memory::tier::TierError> for Error {
    fn from(e: aixr_memory::tier::TierError) -> Self {
        Self::Tier(e)
    }
}
impl From<aixr_vulkan::Error> for Error {
    fn from(e: aixr_vulkan::Error) -> Self {
        Self::Native(e)
    }
}
#[cfg(feature = "vulkan-adapter-training")]
impl From<aixr_training_runtime::vulkan_training::Error> for Error {
    fn from(e: aixr_training_runtime::vulkan_training::Error) -> Self {
        Self::Training(e)
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn checked_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn reserve<T>(count: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| Error::Allocation)?;
    Ok(v)
}
fn constant(n: usize, value: f32) -> Result<Vec<f32>> {
    let mut v = reserve(n)?;
    v.resize(n, value);
    Ok(v)
}
fn axis(axis: usize, inner: usize) -> AxisShape {
    AxisShape {
        outer: 1,
        axis,
        inner,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Logical resident model and immutable coefficient payload admission.
    /// The backend additionally enforces actual driver-aligned allocations.
    pub max_resident_bytes: usize,
    pub max_cache_bytes: usize,
    pub max_dot_terms: usize,
    pub max_output_elements: usize,
    pub max_append_tokens: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_resident_bytes: 1 << 29,
            max_cache_bytes: 1 << 28,
            max_dot_terms: 2_000_000_000,
            max_output_elements: 1 << 24,
            max_append_tokens: 4096,
        }
    }
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ResidentReport {
    pub dense_matrix_bytes: usize,
    pub compact_matrix_bytes: usize,
    pub compact_matrix_word_bytes: usize,
    pub ggml_matrix_bytes: usize,
    pub ggml_matrix_word_bytes: usize,
    pub dense_matrix_equivalent_bytes: usize,
    pub vector_bytes: usize,
    pub immutable_rope_and_index_bytes: usize,
    pub tied_embedding_output: bool,
    /// Maximum admitted logical bytes: persistent backing plus one staged
    /// projection for an offloaded model.
    pub resident_logical_bytes: usize,
    pub offloaded_matrix_word_bytes: usize,
    pub offload_peak_projection_bytes: usize,
    pub actual_device_live_delta_bytes: u64,
    pub actual_parameter_upload_bytes: u64,
    /// Backend tensor-upload counter change; includes weights, immutable
    /// coefficient tables and index arrays.
    pub actual_tensor_upload_bytes: u64,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DecodeReport {
    pub tokens: usize,
    pub native_dispatches: u64,
    pub native_submissions: u64,
    pub input_upload_bytes: u64,
    pub backend_parameter_upload_bytes: u64,
    pub explicit_validation_bytes: u64,
    pub backend_validation_bytes: u64,
    pub explicit_logit_readback_bytes: u64,
    pub device_copy_bytes: u64,
    pub cache_payload_bytes: usize,
    /// Prior immutable prefixes copied by native concat; this is logical
    /// traffic derived from completed cache growth, not a GPU bus timestamp.
    pub logical_prefix_copy_bytes: usize,
}

enum MatrixStorage {
    Dense(GpuBuffer),
    Compact(GpuCompactTensor),
    Ggml(GpuGgmlMatrix),
    Tiered(TieredMatrix),
}
struct DeviceMatrix {
    rows: usize,
    cols: usize,
    storage: MatrixStorage,
}
impl DeviceMatrix {
    fn admission(m: &Matrix<'_>, report: &mut ResidentReport) -> Result<()> {
        let [rows, cols] = m.shape();
        let elements = checked_mul(rows, cols)?;
        let raw = checked_mul(elements, 4)?;
        report.dense_matrix_equivalent_bytes =
            checked_add(report.dense_matrix_equivalent_bytes, raw)?;
        match m.dtype() {
            Type::F32 => {
                report.dense_matrix_bytes = checked_add(report.dense_matrix_bytes, raw)?;
            }
            Type::F16 | Type::Bf16 => {
                report.compact_matrix_bytes =
                    checked_add(report.compact_matrix_bytes, checked_mul(elements, 2)?)?;
                report.compact_matrix_word_bytes = checked_add(
                    report.compact_matrix_word_bytes,
                    checked_mul(elements.div_ceil(2), 4)?,
                )?;
                if m.dtype() == Type::Bf16
                    && m.bytes().as_chunks::<2>().0.iter().any(|b| {
                        let bits = u16::from_le_bytes(*b) & 0x7fff;
                        bits != 0 && bits < 0x80
                    })
                {
                    return Err(Error::Unsupported("BF16 subnormal Vulkan arithmetic"));
                }
            }
            Type::Q4_0
            | Type::Q8_0
            | Type::Q2K
            | Type::Q3K
            | Type::Q4K
            | Type::Q5K
            | Type::Q6K
            | Type::Q8K => {
                report.ggml_matrix_bytes = checked_add(report.ggml_matrix_bytes, m.bytes().len())?;
                report.ggml_matrix_word_bytes = checked_add(
                    report.ggml_matrix_word_bytes,
                    checked_mul(m.bytes().len().div_ceil(4), 4)?,
                )?;
            }
            #[allow(unreachable_patterns)]
            _ => return Err(Error::Unsupported("unsupported native Vulkan model dtype")),
        }
        Ok(())
    }

    fn upload(gpu: &VulkanBackend, m: Matrix<'_>) -> Result<Self> {
        let [rows, cols] = m.shape();
        let storage = match m.dtype() {
            Type::F32 => {
                let mut values = reserve(checked_mul(rows, cols)?)?;
                values.extend(
                    m.bytes()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|v| f32::from_le_bytes(*v)),
                );
                MatrixStorage::Dense(gpu.upload(&values)?)
            }
            Type::F16 | Type::Bf16 => {
                let format = if m.dtype() == Type::F16 {
                    FloatFormat::F16
                } else {
                    FloatFormat::Bf16
                };
                let mut bits = reserve(checked_mul(rows, cols)?)?;
                bits.extend(
                    m.bytes()
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|v| u16::from_le_bytes(*v)),
                );
                let compact = CompactTensor::from_bits(format, &[rows, cols], bits)
                    .map_err(|_| Error::Invalid("compact matrix"))?;
                MatrixStorage::Compact(gpu.upload_compact_tensor(&compact)?)
            }
            Type::Q4_0
            | Type::Q8_0
            | Type::Q2K
            | Type::Q3K
            | Type::Q4K
            | Type::Q5K
            | Type::Q6K
            | Type::Q8K => MatrixStorage::Ggml(gpu.upload_ggml_matrix(
                m.dtype(),
                rows,
                cols,
                m.bytes(),
                GgmlWorkLimit::default(),
            )?),
            #[allow(unreachable_patterns)]
            _ => return Err(Error::Unsupported("matrix dtype")),
        };
        Ok(Self {
            rows,
            cols,
            storage,
        })
    }
    fn compact_embedding(&self) -> bool {
        matches!(self.storage, MatrixStorage::Compact(_))
    }
    fn project(&self, gpu: &VulkanBackend, x: &GpuBuffer) -> Result<GpuBuffer> {
        if x.len() != self.cols {
            return Err(Error::Invalid("projection input width"));
        }
        Ok(match &self.storage {
            MatrixStorage::Tiered(t) => t.with_matrix(gpu, |m| m.project(gpu, x))?,
            MatrixStorage::Dense(w) => gpu.matmul_buffers(w, x, self.rows, self.cols, 1)?,
            MatrixStorage::Compact(w) => gpu.compact_matvec_buffers(
                GpuCompactOperand::Compact(w),
                GpuCompactOperand::F32(x),
                self.rows,
                self.cols,
            )?,
            MatrixStorage::Ggml(w) => gpu.ggml_matmul_buffers(x, w, 1, GgmlWorkLimit::default())?,
        })
    }
    fn embedding(&self, gpu: &VulkanBackend, token: usize) -> Result<GpuBuffer> {
        if token >= self.rows {
            return Err(Error::InvalidToken(token));
        }
        Ok(match &self.storage {
            MatrixStorage::Tiered(_) => {
                return Err(Error::Invalid("offloaded embedding unsupported"))
            }
            MatrixStorage::Ggml(w) => gpu.ggml_row_buffer(w, token)?,
            MatrixStorage::Dense(w) => {
                let start = checked_mul(token, self.cols)?;
                gpu.copy_device_buffer(
                    w,
                    start..checked_add(start, self.cols)?,
                    TransferBudget::UNLIMITED,
                )?
                .0
            }
            MatrixStorage::Compact(w) => {
                // Compact row selection uses actual 1×V one-hot input and
                // resident V×D compact weight. It does not expand weights
                // or return them to host. This bounded path intentionally
                // charges V*D dot terms, not a free fast gather claim.
                let mut one = constant(self.rows, 0.)?;
                one[token] = 1.;
                let input = gpu.upload(&one)?;
                gpu.compact_matmul_buffers(
                    GpuCompactOperand::F32(&input),
                    GpuCompactOperand::Compact(w),
                    1,
                    self.rows,
                    self.cols,
                )?
            }
        })
    }
}
struct DeviceLayer {
    attention_norm: GpuBuffer,
    query: DeviceMatrix,
    key: DeviceMatrix,
    value: DeviceMatrix,
    output: DeviceMatrix,
    query_bias: Option<GpuBuffer>,
    key_bias: Option<GpuBuffer>,
    value_bias: Option<GpuBuffer>,
    query_norm: Option<GpuBuffer>,
    key_norm: Option<GpuBuffer>,
    ffn_norm: GpuBuffer,
    gate: DeviceMatrix,
    up: DeviceMatrix,
    down: DeviceMatrix,
}
fn upload_opt(gpu: &VulkanBackend, v: Option<&Vec<f32>>) -> Result<Option<GpuBuffer>> {
    v.map(|a| gpu.upload(a).map_err(Error::from)).transpose()
}
impl DeviceLayer {
    fn upload(
        gpu: &VulkanBackend,
        l: &Layer<'_>,
        offloader: Option<&Arc<Offloader>>,
    ) -> Result<Self> {
        let upload = |m| match offloader {
            Some(o) => o.store(m),
            None => DeviceMatrix::upload(gpu, m),
        };
        Ok(Self {
            attention_norm: gpu.upload(&l.attention_norm)?,
            query: upload(l.query)?,
            key: upload(l.key)?,
            value: upload(l.value)?,
            output: upload(l.output)?,
            query_bias: upload_opt(gpu, l.query_bias.as_ref())?,
            key_bias: upload_opt(gpu, l.key_bias.as_ref())?,
            value_bias: upload_opt(gpu, l.value_bias.as_ref())?,
            query_norm: upload_opt(gpu, l.query_norm.as_ref())?,
            key_norm: upload_opt(gpu, l.key_norm.as_ref())?,
            ffn_norm: gpu.upload(&l.ffn_norm)?,
            gate: upload(l.gate)?,
            up: upload(l.up)?,
            down: upload(l.down)?,
        })
    }
}
struct Rotary {
    cos: GpuBuffer,
    signed_sin: GpuBuffer,
    swap: GpuIndices,
    repeat_q: GpuIndices,
    repeat_kv: GpuIndices,
    hd: usize,
}
struct RotaryStep {
    cos_q: GpuBuffer,
    sin_q: GpuBuffer,
    cos_kv: GpuBuffer,
    sin_kv: GpuBuffer,
}
impl Rotary {
    fn upload(gpu: &VulkanBackend, model: &Model<'_>) -> Result<Self> {
        let c = &model.config;
        let hd = model.head_dim;
        let n = checked_mul(c.max_sequence, hd)?;
        let mut cos = reserve(n)?;
        let mut sin = reserve(n)?;
        let mut swap = reserve(hd)?;
        for j in 0..hd {
            swap.push(if model.split_half_rope {
                (j + hd / 2) % hd
            } else {
                j ^ 1
            });
        }
        for position in 0..c.max_sequence {
            for j in 0..hd {
                let (f, minus) = if model.split_half_rope {
                    (j % (hd / 2), j < hd / 2)
                } else {
                    (j / 2, j % 2 == 0)
                };
                let (s, cc) = (position as f32 * model.frequencies[f]).sin_cos();
                if !s.is_finite() || !cc.is_finite() {
                    return Err(Error::NonFinite("rotary table"));
                }
                cos.push(cc);
                sin.push(if minus { -s } else { s });
            }
        }
        let repeated = |heads: usize| -> Result<Vec<usize>> {
            let len = checked_mul(heads, hd)?;
            let mut v = reserve(len)?;
            v.extend((0..len).map(|i| i % hd));
            Ok(v)
        };
        Ok(Self {
            cos: gpu.upload(&cos)?,
            signed_sin: gpu.upload(&sin)?,
            swap: gpu.upload_indices(&swap)?,
            repeat_q: gpu.upload_indices(&repeated(c.query_heads)?)?,
            repeat_kv: gpu.upload_indices(&repeated(c.kv_heads)?)?,
            hd,
        })
    }
    fn step(&self, gpu: &VulkanBackend, p: usize) -> Result<RotaryStep> {
        let start = checked_mul(p, self.hd)?;
        let end = checked_add(start, self.hd)?;
        let c = gpu
            .copy_device_buffer(&self.cos, start..end, TransferBudget::UNLIMITED)?
            .0;
        let s = gpu
            .copy_device_buffer(&self.signed_sin, start..end, TransferBudget::UNLIMITED)?
            .0;
        let expand = |x: &GpuBuffer, index: &GpuIndices| {
            gpu.index_select_buffers(x, index, axis(self.hd, 1))
                .map_err(Error::from)
        };
        Ok(RotaryStep {
            cos_q: expand(&c, &self.repeat_q)?,
            sin_q: expand(&s, &self.repeat_q)?,
            cos_kv: expand(&c, &self.repeat_kv)?,
            sin_kv: expand(&s, &self.repeat_kv)?,
        })
    }
    fn apply(
        &self,
        gpu: &VulkanBackend,
        x: &GpuBuffer,
        cos: &GpuBuffer,
        sin: &GpuBuffer,
    ) -> Result<GpuBuffer> {
        let swap = gpu.index_select_buffers(
            x,
            &self.swap,
            AxisShape {
                outer: x.len() / self.hd,
                axis: self.hd,
                inner: 1,
            },
        )?;
        let a = gpu.binary_buffers(BinaryOp::Mul, x, cos)?;
        let b = gpu.binary_buffers(BinaryOp::Mul, &swap, sin)?;
        Ok(gpu.binary_buffers(BinaryOp::Add, &a, &b)?)
    }
}
struct GemmaConstants {
    embedding_scale: GpuBuffer,
    query_scale: GpuBuffer,
    one: GpuBuffer,
    half: GpuBuffer,
    gelu_linear: GpuBuffer,
    gelu_cubic: GpuBuffer,
}
impl GemmaConstants {
    fn upload(gpu: &VulkanBackend, model: &Model<'_>) -> Result<Self> {
        let c = &model.config;
        let make = |n, v| -> Result<GpuBuffer> { Ok(gpu.upload(&constant(n, v)?)?) };
        Ok(Self {
            embedding_scale: make(c.width, (c.width as f32).sqrt())?,
            query_scale: make(
                checked_mul(c.query_heads, model.head_dim)?,
                1. / (model.head_dim as f32).sqrt(),
            )?,
            one: make(c.hidden, 1.)?,
            half: make(c.hidden, 0.5)?,
            gelu_linear: make(c.hidden, 0.7978846)?,
            gelu_cubic: make(c.hidden, 0.044715)?,
        })
    }
    fn gelu(&self, gpu: &VulkanBackend, x: &GpuBuffer) -> Result<GpuBuffer> {
        let cubic = gpu.binary_buffers(BinaryOp::Mul, &self.gelu_cubic, x)?;
        let cubic = gpu.binary_buffers(BinaryOp::Mul, &cubic, x)?;
        let factor = gpu.binary_buffers(BinaryOp::Add, &self.one, &cubic)?;
        let linear = gpu.binary_buffers(BinaryOp::Mul, &self.gelu_linear, x)?;
        let z = gpu.binary_buffers(BinaryOp::Mul, &linear, &factor)?;
        let z = gpu.unary_buffer(UnaryOp::Tanh, &z)?;
        let z = gpu.binary_buffers(BinaryOp::Add, &self.one, &z)?;
        let left = gpu.binary_buffers(BinaryOp::Mul, x, &self.half)?;
        Ok(gpu.binary_buffers(BinaryOp::Mul, &left, &z)?)
    }
}

struct NativeAdapter {
    rank: usize,
    a: GpuBuffer,
    b: GpuBuffer,
    scale: f32,
    logits_scale: GpuBuffer,
    identity: [u8; 32],
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterPolicy {
    None,
    OutputUnmerged,
    OutputMergedDense,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdapterReport {
    pub policy: AdapterPolicy,
    pub additional_resident_payload_bytes: usize,
}

/// A resident owned model independent of the source file lifetime.
/// All matrix data and coefficients are immutable native allocations bound
/// to exactly one selected Vulkan context.
#[derive(Debug, Clone, Copy)]
pub struct AdapterBankLimits {
    pub max_entries: usize,
    pub max_bytes: usize,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AdapterBankReport {
    pub resident_entries: usize,
    pub resident_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}
struct RequestProjection {
    a: GpuBuffer,
    b: GpuBuffer,
    scale: GpuBuffer,
    rank: usize,
    output: usize,
    input: usize,
}
struct RequestWeights {
    identity: [u8; 32],
    base: [u8; 32],
    owner: u64,
    projections: std::collections::BTreeMap<String, RequestProjection>,
    bytes: usize,
    terms: usize,
}
/// Request-owned immutable native leases survive cache eviction and fork.
#[derive(Clone)]
pub struct AdapterLease(Arc<RequestWeights>);
impl AdapterLease {
    pub fn identity(&self) -> [u8; 32] {
        self.0.identity
    }
    pub fn resident_bytes(&self) -> usize {
        self.0.bytes
    }
}
pub struct AdapterBank {
    limits: AdapterBankLimits,
    entries: std::collections::VecDeque<Arc<RequestWeights>>,
    report: AdapterBankReport,
}
impl AdapterBank {
    pub fn new(limits: AdapterBankLimits) -> Result<Self> {
        if limits.max_entries == 0 || limits.max_entries > 4096 || limits.max_bytes == 0 {
            return Err(Error::Invalid("adapter bank limits"));
        }
        Ok(Self {
            limits,
            entries: Default::default(),
            report: Default::default(),
        })
    }
    pub fn report(&self) -> AdapterBankReport {
        self.report
    }
    pub fn acquire(
        &mut self,
        model: &VulkanModel,
        adapter: &crate::vulkan_adapter::ModelAdapter,
    ) -> Result<AdapterLease> {
        if model.identity != model.base_identity || adapter.base != model.base_identity {
            return Err(Error::Invalid("request adapter base identity"));
        }
        let id = adapter.identity()?;
        if let Some(i) = self
            .entries
            .iter()
            .position(|e| e.identity == id && e.owner == model.gpu.session_id())
        {
            if checked_add(self.entries[i].bytes, model.report.resident_logical_bytes)?
                > model.limits.max_resident_bytes
            {
                return Err(Error::Limit("request adapter budget"));
            }
            let e = self
                .entries
                .remove(i)
                .ok_or(Error::Invalid("adapter cache"))?;
            self.entries.push_back(e.clone());
            self.report.hits += 1;
            return Ok(AdapterLease(e));
        }
        let mut bytes = 0;
        let mut terms = 0;
        for (name, p) in &adapter.projections {
            let m = model
                .projection(name)
                .ok_or(Error::Unsupported("adapter projection target"))?;
            if p.input != m.cols || p.output != m.rows {
                return Err(Error::Invalid("adapter model dimensions"));
            }
            bytes = checked_add(bytes, p.bytes()?)?;
            terms = checked_add(terms, checked_mul(p.rank, checked_add(p.input, p.output)?)?)?;
        }
        let cap = self.limits.max_bytes.min(
            model
                .limits
                .max_resident_bytes
                .saturating_sub(model.report.resident_logical_bytes),
        );
        if bytes > cap {
            return Err(Error::Limit("request adapter budget"));
        }
        let mut victims = Vec::new();
        let mut projected = checked_add(self.report.resident_bytes, bytes)?;
        let mut count = self.entries.len() + 1;
        for (i, e) in self.entries.iter().enumerate() {
            if projected <= cap && count <= self.limits.max_entries {
                break;
            }
            if Arc::strong_count(e) == 1 {
                victims.push(i);
                projected -= e.bytes;
                count -= 1;
            }
        }
        if projected > cap || count > self.limits.max_entries {
            return Err(Error::Limit("pinned request adapters"));
        }
        // Candidate upload and validation precede any cache mutation.
        let mut projections = std::collections::BTreeMap::new();
        for (name, p) in &adapter.projections {
            let a = model.gpu.upload(&p.a)?;
            let b = model.gpu.upload(&p.b)?;
            let scale = model
                .gpu
                .upload(&constant(p.output, p.alpha / p.rank as f32)?)?;
            projections.insert(
                name.clone(),
                RequestProjection {
                    a,
                    b,
                    scale,
                    rank: p.rank,
                    output: p.output,
                    input: p.input,
                },
            );
        }
        let e = Arc::new(RequestWeights {
            identity: id,
            base: adapter.base,
            owner: model.gpu.session_id(),
            projections,
            bytes,
            terms,
        });
        for i in victims.into_iter().rev() {
            self.entries.remove(i);
            self.report.evictions += 1;
        }
        self.entries.push_back(e.clone());
        self.report.resident_entries = count;
        self.report.resident_bytes = projected;
        self.report.misses += 1;
        Ok(AdapterLease(e))
    }
}

pub struct VulkanModel {
    gpu: VulkanBackend,
    config: Config,
    identity: [u8; 32],
    base_identity: [u8; 32],
    adapter: Option<NativeAdapter>,
    merged_output: Option<DeviceMatrix>,
    adapter_bytes: usize,
    base_projection_terms: usize,
    hd: usize,
    limits: Limits,
    default_cache_format: CacheFormat,
    layers: Vec<DeviceLayer>,
    offloader: Option<Arc<Offloader>>,
    embedding: Arc<DeviceMatrix>,
    output: Arc<DeviceMatrix>,
    final_norm: GpuBuffer,
    output_bias: Option<GpuBuffer>,
    rotary: Rotary,
    gemma: Option<GemmaConstants>,
    projection_terms: usize,
    report: ResidentReport,
}
impl VulkanModel {
    pub fn upload(model: &Model<'_>, gpu: VulkanBackend, limits: Limits) -> Result<Self> {
        Self::upload_for_cache(model, gpu, limits, CacheFormat::F32)
    }
    /// Admit a model against its selected resident KV wire format rather than
    /// requiring a dense cache budget even when only packed execution is used.
    pub fn upload_for_cache(
        model: &Model<'_>,
        gpu: VulkanBackend,
        limits: Limits,
        cache_format: CacheFormat,
    ) -> Result<Self> {
        Self::upload_internal(model, gpu, limits, cache_format, None)
    }
    fn upload_internal(
        model: &Model<'_>,
        gpu: VulkanBackend,
        limits: Limits,
        cache_format: CacheFormat,
        offloader: Option<Arc<Offloader>>,
    ) -> Result<Self> {
        gpu.check_health()?;
        let c = &model.config;
        if model.gemma_fp16_gelu {
            return Err(Error::Unsupported(
                "Gemma binary16 GELU compatibility policy",
            ));
        }
        if model.head_dim == 0
            || !model.head_dim.is_multiple_of(2)
            || model.frequencies.len() != model.head_dim / 2
            || c.query_heads == 0
            || c.kv_heads == 0
            || !c.query_heads.is_multiple_of(c.kv_heads)
            || !(c.epsilon as f32).is_normal()
            || c.epsilon <= 0.
        {
            return Err(Error::Invalid("decoder geometry"));
        }
        let q_width = checked_mul(c.query_heads, model.head_dim)?;
        let kv_width = checked_mul(c.kv_heads, model.head_dim)?;
        let mut report = ResidentReport {
            tied_embedding_output: model.weight_report().tied_output,
            ..Default::default()
        };
        DeviceMatrix::admission(&model.embedding, &mut report)?;
        if !report.tied_embedding_output {
            DeviceMatrix::admission(&model.output, &mut report)?;
        }
        let mut vector_elements = model.final_norm.len();
        vector_elements = checked_add(
            vector_elements,
            model.output_bias.as_ref().map_or(0, Vec::len),
        )?;
        for layer in &model.layers {
            for m in [
                &layer.query,
                &layer.key,
                &layer.value,
                &layer.output,
                &layer.gate,
                &layer.up,
                &layer.down,
            ] {
                DeviceMatrix::admission(m, &mut report)?;
                if let Some(o) = &offloader {
                    let staged = o.admit(m)?;
                    report.offloaded_matrix_word_bytes =
                        checked_add(report.offloaded_matrix_word_bytes, staged)?;
                    report.offload_peak_projection_bytes =
                        report.offload_peak_projection_bytes.max(staged);
                }
            }
            for v in [
                Some(&layer.attention_norm),
                layer.query_bias.as_ref(),
                layer.key_bias.as_ref(),
                layer.value_bias.as_ref(),
                layer.query_norm.as_ref(),
                layer.key_norm.as_ref(),
                Some(&layer.ffn_norm),
            ]
            .into_iter()
            .flatten()
            {
                vector_elements = checked_add(vector_elements, v.len())?;
            }
        }
        report.vector_bytes = checked_mul(vector_elements, 4)?;
        let table_elements = checked_mul(checked_mul(c.max_sequence, model.head_dim)?, 2)?;
        let index_elements = checked_add(model.head_dim, checked_add(q_width, kv_width)?)?;
        report.immutable_rope_and_index_bytes =
            checked_mul(checked_add(table_elements, index_elements)?, 4)?;
        if model.gemma {
            report.vector_bytes = checked_add(
                report.vector_bytes,
                checked_mul(
                    checked_add(checked_add(c.width, q_width)?, checked_mul(c.hidden, 4)?)?,
                    4,
                )?,
            )?;
        }
        report.resident_logical_bytes = checked_add(
            checked_add(
                checked_add(report.dense_matrix_bytes, report.compact_matrix_word_bytes)?,
                report.ggml_matrix_word_bytes,
            )?,
            checked_add(report.vector_bytes, report.immutable_rope_and_index_bytes)?,
        )?;
        report.resident_logical_bytes = checked_add(
            report
                .resident_logical_bytes
                .checked_sub(report.offloaded_matrix_word_bytes)
                .ok_or(Error::Overflow)?,
            report.offload_peak_projection_bytes,
        )?;
        let max_cache =
            cache_format.geometry_payload(c.layers, c.kv_heads, model.head_dim, c.max_sequence)?;
        if report.resident_logical_bytes > limits.max_resident_bytes {
            return Err(Error::Limit("resident weights/table"));
        }
        if max_cache > limits.max_cache_bytes {
            return Err(Error::Limit("configured max KV cache"));
        }
        if limits.max_append_tokens == 0
            || limits.max_dot_terms == 0
            || limits.max_output_elements == 0
        {
            return Err(Error::Invalid("zero work limits"));
        }
        // Validate important per-buffer native index spans before any model upload.
        let max_range = gpu.info().max_storage_buffer_range as usize;
        for bytes in [
            checked_mul(table_elements / 2, 4)?,
            checked_mul(c.vocab, 4)?,
            checked_mul(c.max_sequence, checked_mul(model.head_dim, 4)?)?,
        ] {
            if bytes > max_range {
                return Err(Error::Limit("native buffer range"));
            }
        }
        let before = gpu.stats();
        let memory_before = gpu.memory_usage().device.live_bytes;
        let embedding = Arc::new(DeviceMatrix::upload(&gpu, model.embedding)?);
        let output = if report.tied_embedding_output {
            embedding.clone()
        } else {
            Arc::new(DeviceMatrix::upload(&gpu, model.output)?)
        };
        let mut layers = reserve(model.layers.len())?;
        for layer in &model.layers {
            layers.push(DeviceLayer::upload(&gpu, layer, offloader.as_ref())?);
        }
        let final_norm = gpu.upload(&model.final_norm)?;
        let output_bias = upload_opt(&gpu, model.output_bias.as_ref())?;
        let rotary = Rotary::upload(&gpu, model)?;
        let gemma = if model.gemma {
            Some(GemmaConstants::upload(&gpu, model)?)
        } else {
            None
        };
        let after = gpu.stats();
        report.actual_device_live_delta_bytes = gpu
            .memory_usage()
            .device
            .live_bytes
            .saturating_sub(memory_before);
        report.actual_tensor_upload_bytes = after
            .tensor_upload_bytes
            .saturating_sub(before.tensor_upload_bytes);
        report.actual_parameter_upload_bytes = after
            .parameter_upload_bytes
            .saturating_sub(before.parameter_upload_bytes);
        let projection_terms = checked_add(
            model.projection_terms,
            if embedding.compact_embedding() {
                checked_mul(c.width, c.vocab)?
            } else {
                0
            },
        )?;
        Ok(Self {
            gpu,
            config: c.clone(),
            identity: model.identity(),
            base_identity: model.identity(),
            adapter: None,
            merged_output: None,
            adapter_bytes: 0,
            base_projection_terms: projection_terms,
            hd: model.head_dim,
            limits,
            default_cache_format: cache_format,
            layers,
            offloader,
            embedding,
            output,
            final_norm,
            output_bias,
            rotary,
            gemma,
            projection_terms,
            report,
        })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn default_cache_format(&self) -> CacheFormat {
        self.default_cache_format
    }
    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }
    pub fn base_identity(&self) -> [u8; 32] {
        self.base_identity
    }
    pub fn adapter_report(&self) -> AdapterReport {
        AdapterReport {
            policy: if self.adapter.is_some() {
                AdapterPolicy::OutputUnmerged
            } else if self.merged_output.is_some() {
                AdapterPolicy::OutputMergedDense
            } else {
                AdapterPolicy::None
            },
            additional_resident_payload_bytes: self.adapter_bytes,
        }
    }
    /// Explicit native transpose of the frozen dense output projection for
    /// downstream adapter training. Compact bases are not silently decoded.
    pub fn frozen_dense_output_device(&self) -> Result<GpuBuffer> {
        match &self.output.storage {
            MatrixStorage::Dense(w) => {
                Ok(self
                    .gpu
                    .transpose_matrix_buffer(w, self.config.vocab, self.config.width)?)
            }
            _ => Err(Error::Unsupported(
                "dense output required to expose frozen training projection",
            )),
        }
    }
    /// Native head adapter with exact owner identity. Candidate allocations
    /// must all succeed before the active model policy is changed.
    pub fn attach_output_adapter(&mut self, adapter: &OutputAdapter) -> Result<()> {
        if self.adapter.is_some() || self.merged_output.is_some() {
            return Err(Error::Invalid("detach existing adapter first"));
        }
        if adapter.base != self.base_identity
            || adapter.width != self.config.width
            || adapter.vocab != self.config.vocab
        {
            return Err(Error::Invalid("adapter base identity/shape"));
        }
        let bytes = checked_mul(
            checked_add(
                checked_add(adapter.a.len(), adapter.b.len())?,
                adapter.vocab,
            )?,
            4,
        )?;
        if checked_add(self.report.resident_logical_bytes, bytes)? > self.limits.max_resident_bytes
        {
            return Err(Error::Limit("adapter resident budget"));
        }
        let projection_terms = checked_add(
            self.base_projection_terms,
            checked_mul(adapter.rank, checked_add(adapter.width, adapter.vocab)?)?,
        )?;
        let a = self.gpu.upload(&adapter.a)?;
        let b = self.gpu.upload(&adapter.b)?;
        let scale = adapter.alpha / adapter.rank as f32;
        let logits_scale = self.gpu.upload(&constant(adapter.vocab, scale)?)?;
        let id = adapter.identity();
        let mut h = Sha256::new();
        h.update(b"AIXR_GPU_LORA_UNMERGED_V1");
        h.update(self.base_identity);
        h.update(id);
        self.identity = h.finalize().into();
        self.adapter = Some(NativeAdapter {
            rank: adapter.rank,
            a,
            b,
            scale,
            logits_scale,
            identity: id,
        });
        self.adapter_bytes = bytes;
        self.projection_terms = projection_terms;
        Ok(())
    }
    /// Explicit native dense merge, leaves the original frozen output and
    /// tied token-embedding lease untouched. Unmerged and merged rounding
    /// policies have distinct identities. No compact expansion fallback.
    pub fn merge_output_adapter(&mut self) -> Result<()> {
        let adapter = self
            .adapter
            .as_ref()
            .ok_or(Error::Invalid("no unmerged adapter"))?;
        let MatrixStorage::Dense(base) = &self.output.storage else {
            return Err(Error::Unsupported(
                "dense base required for native adapter merge",
            ));
        };
        let elements = checked_mul(self.config.width, self.config.vocab)?;
        let bytes = checked_mul(elements, 4)?;
        if checked_add(
            checked_add(self.report.resident_logical_bytes, self.adapter_bytes)?,
            bytes,
        )? > self.limits.max_resident_bytes
        {
            return Err(Error::Limit("adapter candidate merge resident budget"));
        }
        let gpu = &self.gpu;
        let delta = gpu.matmul_buffers(
            &adapter.a,
            &adapter.b,
            self.config.width,
            adapter.rank,
            self.config.vocab,
        )?;
        let delta = gpu.transpose_matrix_buffer(&delta, self.config.width, self.config.vocab)?;
        let scale = gpu.upload(&constant(elements, adapter.scale)?)?;
        let delta = gpu.binary_buffers(BinaryOp::Mul, &delta, &scale)?;
        let merged = gpu.binary_buffers(BinaryOp::Add, base, &delta)?;
        let mut validation = 0;
        ensure_finite(gpu, &merged, "merged output adapter", &mut validation)?;
        let mut h = Sha256::new();
        h.update(b"AIXR_GPU_LORA_MERGED_V1");
        h.update(self.base_identity);
        h.update(adapter.identity);
        self.identity = h.finalize().into();
        self.merged_output = Some(DeviceMatrix {
            rows: self.config.vocab,
            cols: self.config.width,
            storage: MatrixStorage::Dense(merged),
        });
        self.adapter = None;
        self.adapter_bytes = bytes;
        self.projection_terms = self.base_projection_terms;
        Ok(())
    }
    pub fn detach_output_adapter(&mut self) {
        self.adapter = None;
        self.merged_output = None;
        self.identity = self.base_identity;
        self.adapter_bytes = 0;
        self.projection_terms = self.base_projection_terms;
    }
    pub fn backend(&self) -> &VulkanBackend {
        &self.gpu
    }
    pub fn report(&self) -> ResidentReport {
        self.report
    }
    fn projection(&self, name: &str) -> Option<&DeviceMatrix> {
        if name == "output" {
            return Some(&self.output);
        }
        let tail = name.strip_prefix("blk.")?;
        let (index, part) = tail.split_once('.')?;
        let layer = self.layers.get(index.parse::<usize>().ok()?)?;
        Some(match part {
            "attn_q" => &layer.query,
            "attn_k" => &layer.key,
            "attn_v" => &layer.value,
            "attn_output" => &layer.output,
            "ffn_gate" => &layer.gate,
            "ffn_up" => &layer.up,
            "ffn_down" => &layer.down,
            _ => return None,
        })
    }
    pub fn session_with_adapter(&self, lease: AdapterLease) -> Result<Session<'_>> {
        self.session_with_adapter_and_cache_format(lease, self.default_cache_format)
    }
    pub fn session_with_adapter_and_cache_format(
        &self,
        lease: AdapterLease,
        cache_format: CacheFormat,
    ) -> Result<Session<'_>> {
        if lease.0.owner != self.gpu.session_id()
            || lease.0.base != self.base_identity
            || self.identity != self.base_identity
        {
            return Err(Error::Invalid("foreign request adapter"));
        }
        if checked_add(lease.0.bytes, self.report.resident_logical_bytes)?
            > self.limits.max_resident_bytes
        {
            return Err(Error::Limit("request adapter budget"));
        }
        let mut s = self.session_with_cache_format(cache_format)?;
        s.request_adapter = Some(lease);
        Ok(s)
    }
    pub fn session(&self) -> Result<Session<'_>> {
        self.session_with_cache_format(self.default_cache_format)
    }
    pub fn session_with_cache_format(&self, cache_format: CacheFormat) -> Result<Session<'_>> {
        let capacity = cache_format.payload_bytes(self, self.config.max_sequence)?;
        if capacity > self.limits.max_cache_bytes {
            return Err(Error::Limit("configured maximum cache format"));
        }
        let mut cache = reserve(self.layers.len())?;
        for _ in &self.layers {
            let mut heads = reserve(self.config.kv_heads)?;
            heads.resize_with(self.config.kv_heads, || None);
            cache.push(heads);
        }
        Ok(Session {
            model: self,
            request_adapter: None,
            cache_format,
            arena: None,
            cache,
            position: 0,
            report: DecodeReport::default(),
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheFormat {
    F32,
    Packed(PackedKvFormat),
}
/// Bounded host page-table entries; each complete device page owns its
/// exact packed payload. No global cross-request allocator is implied.
pub const NATIVE_PACKED_PAGE_ROWS: usize = 32;
impl CacheFormat {
    fn geometry_payload(
        self,
        layers: usize,
        heads: usize,
        hd: usize,
        position: usize,
    ) -> Result<usize> {
        let row = match self {
            Self::F32 => checked_mul(hd, 4)?,
            Self::Packed(fmt) => {
                if position.div_ceil(NATIVE_PACKED_PAGE_ROWS) > 4096 {
                    return Err(Error::Limit("native packed cache page table"));
                }
                fmt.row_bytes(hd)?
            }
        };
        checked_mul(
            checked_mul(checked_mul(checked_mul(position, layers)?, heads)?, row)?,
            2,
        )
    }
    fn payload_bytes(self, model: &VulkanModel, position: usize) -> Result<usize> {
        self.geometry_payload(
            model.config.layers,
            model.config.kv_heads,
            model.hd,
            position,
        )
    }
    fn prefix_copy_bytes(self, model: &VulkanModel, position: usize) -> Result<usize> {
        self.payload_bytes(
            model,
            match self {
                Self::F32 => position,
                Self::Packed(_) => position % NATIVE_PACKED_PAGE_ROWS,
            },
        )
    }
}
#[derive(Clone)]
enum HeadCache {
    F32 {
        key: GpuBuffer,
        value: GpuBuffer,
    },
    Packed {
        key: GpuPagedPackedKv,
        value: GpuPagedPackedKv,
    },
    Arena(ArenaHead),
}
impl HeadCache {
    fn allocation_bytes(&self) -> Result<u64> {
        let (key, value) = match self {
            Self::F32 { key, value } => (key.allocation_bytes(), value.allocation_bytes()),
            Self::Packed { key, value } => (key.allocation_bytes()?, value.allocation_bytes()?),
            Self::Arena(a) => return a.charged_storage(),
        };
        key.checked_add(value).ok_or(Error::Overflow)
    }
    fn payload_bytes(&self) -> Result<u64> {
        let (key, value) = match self {
            Self::F32 { key, value } => (key.logical_bytes(), value.logical_bytes()),
            Self::Packed { key, value } => (key.payload_bytes()?, value.payload_bytes()?),
            Self::Arena(a) => return a.payload(),
        };
        key.checked_add(value).ok_or(Error::Overflow)
    }
    fn prefix(&self, gpu: &VulkanBackend, position: usize, hd: usize) -> Result<Self> {
        Ok(match self {
            Self::F32 { key, value } => {
                let len = checked_mul(position, hd)?;
                Self::F32 {
                    key: gpu
                        .copy_device_buffer(key, 0..len, TransferBudget::UNLIMITED)?
                        .0,
                    value: gpu
                        .copy_device_buffer(value, 0..len, TransferBudget::UNLIMITED)?
                        .0,
                }
            }
            Self::Packed { key, value } => Self::Packed {
                key: gpu.prefix_paged_kv(key, position)?,
                value: gpu.prefix_paged_kv(value, position)?,
            },
            Self::Arena(a) => Self::Arena(a.prefix(gpu, position)?),
        })
    }
    fn attention(
        &self,
        gpu: &VulkanBackend,
        query: &GpuBuffer,
        group: usize,
        rows: usize,
        hd: usize,
        scale: f32,
    ) -> Result<GpuBuffer> {
        Ok(match self {
            Self::F32 { key, value } => gpu.scaled_dot_product_attention_buffers(
                query,
                key,
                value,
                AttentionShape {
                    batches: 1,
                    query_rows: group,
                    key_rows: rows,
                    head_width: hd,
                    value_width: hd,
                },
                AttentionOptions {
                    causal: false,
                    mask: None,
                    scale: Some(scale),
                },
            )?,
            Self::Arena(a) => {
                if a.rows()? != rows || a.arena.width() != hd {
                    return Err(Error::Invalid("arena attention geometry"));
                }
                gpu.packed_arena_attention(
                    &a.arena,
                    &a.pages,
                    query,
                    group,
                    scale,
                    checked_mul(checked_mul(checked_mul(group, rows)?, hd)?, 2)? as u64,
                )?
                .0
            }
            Self::Packed { key, value } => {
                if key.rows() != rows
                    || value.rows() != rows
                    || key.width() != hd
                    || value.width() != hd
                {
                    return Err(Error::Invalid("packed model cache geometry"));
                }
                gpu.paged_packed_kv_attention(query, key, value, group, scale)?
                    .0
            }
        })
    }
}
type Cache = Vec<Vec<Option<HeadCache>>>;

pub struct FeatureLogits {
    pub features: GpuBuffer,
    pub logits: GpuBuffer,
}
struct RunOutput {
    logits: Vec<GpuBuffer>,
    features: Vec<GpuBuffer>,
    host_values: Vec<Vec<f32>>,
}

pub struct Session<'a> {
    model: &'a VulkanModel,
    request_adapter: Option<AdapterLease>,
    cache_format: CacheFormat,
    arena: Option<PackedKvArena>,
    cache: Cache,
    position: usize,
    report: DecodeReport,
}
impl Session<'_> {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn report(&self) -> DecodeReport {
        self.report
    }
    pub fn cache_format(&self) -> CacheFormat {
        self.cache_format
    }
    pub fn cache_payload_bytes(&self) -> Result<usize> {
        let expected = self.cache_format.payload_bytes(self.model, self.position)?;
        let actual = self
            .cache
            .iter()
            .flatten()
            .flatten()
            .try_fold(0u64, |sum, h| {
                sum.checked_add(h.payload_bytes()?).ok_or(Error::Overflow)
            })?;
        if usize::try_from(actual).map_err(|_| Error::Overflow)? != expected {
            return Err(Error::Invalid("cache payload accounting"));
        }
        Ok(expected)
    }
    /// Sum of native allocation accounting for this session's backing.
    /// Shared fork allocations may also be charged to other sessions. In
    /// arena mode this is the fixed-slot payload charge, not the entire pool.
    pub fn cache_allocation_bytes(&self) -> Result<u64> {
        self.cache
            .iter()
            .flatten()
            .flatten()
            .try_fold(0u64, |sum, h| {
                sum.checked_add(h.allocation_bytes()?)
                    .ok_or(Error::Overflow)
            })
    }
    pub fn packed_cache_pages(&self) -> Result<usize> {
        self.cache
            .iter()
            .flatten()
            .flatten()
            .try_fold(0usize, |sum, h| {
                if let HeadCache::Packed { key, value } = h {
                    checked_add(checked_add(sum, key.page_count())?, value.page_count())
                } else if let HeadCache::Arena(a) = h {
                    checked_add(sum, checked_mul(a.pages.len(), 2)?)
                } else {
                    Ok(sum)
                }
            })
    }
    pub fn shared_packed_cache_pages(&self, other: &Self) -> Result<usize> {
        if !std::ptr::eq(self.model, other.model)
            || self.cache_format != other.cache_format
            || self.adapter_identity() != other.adapter_identity()
        {
            return Err(Error::Invalid("packed cache sharing identity"));
        }
        self.cache
            .iter()
            .flatten()
            .zip(other.cache.iter().flatten())
            .try_fold(0usize, |sum, (a, b)| match (a, b) {
                (
                    Some(HeadCache::Packed { key: a, value: av }),
                    Some(HeadCache::Packed { key: b, value: bv }),
                ) => checked_add(
                    checked_add(sum, a.shared_page_count(b))?,
                    av.shared_page_count(bv),
                ),
                (Some(HeadCache::Arena(a)), Some(HeadCache::Arena(b))) => {
                    let count = a
                        .pages
                        .iter()
                        .zip(&b.pages)
                        .filter(|(x, y)| x.shares_slot(y))
                        .count();
                    checked_add(sum, checked_mul(count, 2)?)
                }
                _ => Ok(sum),
            })
    }
    pub fn fork(&self) -> Self {
        Self {
            model: self.model,
            request_adapter: self.request_adapter.clone(),
            cache_format: self.cache_format,
            arena: self.arena.clone(),
            cache: self.cache.clone(),
            position: self.position,
            report: DecodeReport::default(),
        }
    }
    pub fn adapter_identity(&self) -> Option<[u8; 32]> {
        self.request_adapter.as_ref().map(AdapterLease::identity)
    }
    /// Transfer only a compatible request-local cache generation; no
    /// cross-adapter prefix sharing can occur. Candidate rewind is atomic.
    pub fn reuse_prefix_from(&mut self, source: &Self, position: usize) -> Result<()> {
        if !std::ptr::eq(self.model, source.model)
            || self.adapter_identity() != source.adapter_identity()
            || self.cache_format != source.cache_format
            || match (&self.arena, &source.arena) {
                (Some(a), Some(b)) => !a.same_arena(b),
                (None, None) => false,
                _ => true,
            }
        {
            return Err(Error::Invalid("adapter-keyed prefix identity"));
        }
        let mut candidate = source.fork();
        candidate.rewind(position)?;
        self.cache = candidate.cache;
        self.position = candidate.position;
        self.report = DecodeReport::default();
        Ok(())
    }
    pub fn rewind(&mut self, position: usize) -> Result<()> {
        if position > self.position {
            return Err(Error::Invalid("rewind beyond current position"));
        }
        if position == self.position {
            return Ok(());
        }
        let mut new = self.cache.clone();
        for layer in &mut new {
            for head in layer {
                if position == 0 {
                    *head = None;
                    continue;
                }
                let old = head.as_ref().ok_or(Error::Invalid("missing cache head"))?;
                *head = Some(old.prefix(&self.model.gpu, position, self.model.hd)?);
            }
        }
        self.cache = new;
        self.position = position;
        self.report = DecodeReport::default();
        Ok(())
    }
    pub fn reset(&mut self) {
        for h in self.cache.iter_mut().flatten() {
            *h = None;
        }
        self.position = 0;
        self.report = DecodeReport::default();
    }
    fn preflight(&self, tokens: &[usize]) -> Result<()> {
        let m = self.model;
        let c = &m.config;
        let end = checked_add(self.position, tokens.len())?;
        if tokens.len() > m.limits.max_append_tokens
            || end > c.max_sequence
            || checked_mul(tokens.len(), c.vocab)? > m.limits.max_output_elements
        {
            return Err(Error::Limit("sequence/output"));
        }
        if let Some(&token) = tokens.iter().find(|&&t| t >= c.vocab) {
            return Err(Error::InvalidToken(token));
        }
        let mut terms = checked_mul(
            tokens.len(),
            checked_add(
                m.projection_terms,
                self.request_adapter.as_ref().map_or(0, |a| a.0.terms),
            )?,
        )?;
        let per = checked_mul(checked_mul(checked_mul(c.query_heads, m.hd)?, 2)?, c.layers)?;
        for p in self.position..end {
            terms = checked_add(terms, checked_mul(p + 1, per)?)?;
        }
        if terms > m.limits.max_dot_terms {
            return Err(Error::Limit("dot terms"));
        }
        Ok(())
    }
    /// Resident logits with transactionally committed KV state. No full
    /// tensor is downloaded. Scalar guards are intentionally visible in
    /// the report and backend counters.
    pub fn append_device(&mut self, tokens: &[usize]) -> Result<Vec<GpuBuffer>> {
        self.run(tokens, false, false).map(|out| out.logits)
    }
    /// Explicit final output readback; no hidden activation or KV download.
    pub fn append(&mut self, tokens: &[usize]) -> Result<Vec<Vec<f32>>> {
        self.run(tokens, true, false).map(|out| out.host_values)
    }
    pub fn decode(&mut self, token: usize) -> Result<Vec<f32>> {
        self.append(&[token])?
            .pop()
            .ok_or(Error::Invalid("missing logit"))
    }
    /// Explicit device feature+logit output for frozen-head adapter training.
    /// Features originate from actual native final RMS norm.
    pub fn append_features_device(&mut self, tokens: &[usize]) -> Result<Vec<FeatureLogits>> {
        let result = self.run(tokens, false, true)?;
        Ok(result
            .features
            .into_iter()
            .zip(result.logits)
            .map(|(features, logits)| FeatureLogits { features, logits })
            .collect())
    }
    fn run(&mut self, tokens: &[usize], download: bool, keep_features: bool) -> Result<RunOutput> {
        self.preflight(tokens)?;
        let m = self.model;
        if keep_features
            && checked_mul(tokens.len(), checked_add(m.config.width, m.config.vocab)?)?
                > m.limits.max_output_elements
        {
            return Err(Error::Limit("feature/logit output elements"));
        }
        let before = m.gpu.stats();
        let mut working = self.cache.clone();
        let mut outputs = reserve(tokens.len())?;
        let mut features = reserve(if keep_features { tokens.len() } else { 0 })?;
        let mut values = reserve(if download { tokens.len() } else { 0 })?;
        let mut scalar_validation = 0u64;
        let mut prefix_copy = 0usize;
        for (offset, &token) in tokens.iter().enumerate() {
            let position = self.position + offset;
            let (logits, hidden) = native_step(
                m,
                &mut working,
                token,
                position,
                self.cache_format,
                self.arena.as_ref(),
                &mut scalar_validation,
                self.request_adapter.as_ref().map(|a| a.0.as_ref()),
            )?;
            if keep_features {
                features.push(hidden);
            }
            prefix_copy = checked_add(
                prefix_copy,
                self.cache_format.prefix_copy_bytes(m, position)?,
            )?;
            if download {
                let row = m.gpu.download(&logits)?;
                if row.iter().any(|x| !x.is_finite()) {
                    return Err(Error::NonFinite("logit readback"));
                }
                values.push(row);
            } else {
                outputs.push(logits);
            }
        }
        self.cache = working;
        self.position += tokens.len();
        let after = m.gpu.stats();
        self.report = DecodeReport {
            tokens: tokens.len(),
            native_dispatches: after.dispatches.saturating_sub(before.dispatches),
            native_submissions: after.submissions.saturating_sub(before.submissions),
            input_upload_bytes: after
                .tensor_upload_bytes
                .saturating_sub(before.tensor_upload_bytes),
            backend_parameter_upload_bytes: after
                .parameter_upload_bytes
                .saturating_sub(before.parameter_upload_bytes),
            explicit_validation_bytes: scalar_validation,
            backend_validation_bytes: after
                .validation_download_bytes
                .saturating_sub(before.validation_download_bytes),
            explicit_logit_readback_bytes: if download {
                checked_mul(checked_mul(tokens.len(), m.config.vocab)?, 4)? as u64
            } else {
                0
            },
            device_copy_bytes: after
                .device_copy_bytes
                .saturating_sub(before.device_copy_bytes),
            cache_payload_bytes: self.cache_payload_bytes()?,
            logical_prefix_copy_bytes: prefix_copy,
        };
        Ok(RunOutput {
            logits: outputs,
            features,
            host_values: values,
        })
    }
}
/// Ragged request execution with independent native sessions and atomic
/// publication of the batch. This schedules native per-session kernels;
/// it does not claim a fused heterogeneous LoRA batched kernel.
pub fn append_request_batch(
    sessions: &mut [Session<'_>],
    tokens: &[&[usize]],
    max_tokens: usize,
) -> Result<Vec<Vec<Vec<f32>>>> {
    if sessions.len() != tokens.len() {
        return Err(Error::Invalid("request batch arity"));
    }
    let total = tokens
        .iter()
        .try_fold(0usize, |s, t| checked_add(s, t.len()))?;
    if total > max_tokens {
        return Err(Error::Limit("request batch tokens"));
    }
    for (s, t) in sessions.iter().zip(tokens) {
        s.preflight(t)?;
    }
    let mut candidates = sessions.iter().map(Session::fork).collect::<Vec<_>>();
    let mut results = reserve(candidates.len())?;
    for (s, t) in candidates.iter_mut().zip(tokens) {
        results.push(s.append(t)?);
    }
    for (old, new) in sessions.iter_mut().zip(candidates) {
        old.cache = new.cache;
        old.position = new.position;
        old.report = new.report;
    }
    Ok(results)
}
fn ensure_finite(
    gpu: &VulkanBackend,
    x: &GpuBuffer,
    label: &'static str,
    validation: &mut u64,
) -> Result<()> {
    let a = gpu.unary_buffer(UnaryOp::Abs, x)?;
    let scalar = gpu.reduce_rows_buffer(&a, 1, x.len(), RowReduction::Max)?;
    let v = gpu.download(&scalar)?;
    *validation = validation.checked_add(4).ok_or(Error::Overflow)?;
    if v.len() != 1 || !v[0].is_finite() {
        return Err(Error::NonFinite(label));
    }
    Ok(())
}
fn project(
    gpu: &VulkanBackend,
    matrix: &DeviceMatrix,
    input: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    validation: &mut u64,
) -> Result<GpuBuffer> {
    let mut x = matrix.project(gpu, input)?;
    if let Some(b) = bias {
        x = gpu.binary_buffers(BinaryOp::Add, &x, b)?;
    }
    ensure_finite(gpu, &x, "projection", validation)?;
    Ok(x)
}
fn norm(
    gpu: &VulkanBackend,
    input: &GpuBuffer,
    scale: &GpuBuffer,
    rows: usize,
    width: usize,
    eps: f32,
    validation: &mut u64,
) -> Result<GpuBuffer> {
    let x = gpu.rms_norm_rows_affine_buffer(input, rows, width, eps, Some(scale))?;
    ensure_finite(gpu, &x, "RMS normalization", validation)?;
    Ok(x)
}
#[allow(clippy::too_many_arguments)] // explicit device buffers, page geometry and allocation policy
fn append_head(
    gpu: &VulkanBackend,
    old: Option<&HeadCache>,
    k: GpuBuffer,
    v: GpuBuffer,
    position: usize,
    hd: usize,
    format: CacheFormat,
    arena: Option<&PackedKvArena>,
) -> Result<HeadCache> {
    if let Some(arena) = arena {
        if format != CacheFormat::Packed(arena.format()) || arena.width() != hd {
            return Err(Error::Invalid("arena append format"));
        }
        let old = match old {
            Some(HeadCache::Arena(a)) => Some(a),
            None => None,
            _ => return Err(Error::Invalid("arena append storage")),
        };
        return Ok(HeadCache::Arena(ArenaHead::append(
            gpu, arena, old, &k, &v, position,
        )?));
    }
    match (format, old) {
        (CacheFormat::F32, None) if position == 0 => Ok(HeadCache::F32 { key: k, value: v }),
        (CacheFormat::F32, Some(HeadCache::F32 { key, value })) if position > 0 => {
            Ok(HeadCache::F32 {
                key: gpu.concat_axis_buffers(key, &k, axis(position, hd), 1)?,
                value: gpu.concat_axis_buffers(value, &v, axis(position, hd), 1)?,
            })
        }
        (CacheFormat::Packed(fmt), None) if position == 0 => Ok(HeadCache::Packed {
            key: gpu.pack_paged_kv_rows(&k, 1, hd, fmt, NATIVE_PACKED_PAGE_ROWS)?,
            value: gpu.pack_paged_kv_rows(&v, 1, hd, fmt, NATIVE_PACKED_PAGE_ROWS)?,
        }),
        (CacheFormat::Packed(fmt), Some(HeadCache::Packed { key, value }))
            if position > 0
                && key.rows() == position
                && value.rows() == position
                && key.format() == fmt
                && value.format() == fmt =>
        {
            Ok(HeadCache::Packed {
                key: gpu.append_paged_kv_row(key, &k)?,
                value: gpu.append_paged_kv_row(value, &v)?,
            })
        }
        _ => Err(Error::Invalid("KV state position or format")),
    }
}
#[allow(clippy::too_many_arguments)] // explicit execution context and request-owned resources
fn native_step(
    model: &VulkanModel,
    cache: &mut Cache,
    token: usize,
    position: usize,
    cache_format: CacheFormat,
    arena: Option<&PackedKvArena>,
    validation: &mut u64,
    adapter: Option<&RequestWeights>,
) -> Result<(GpuBuffer, GpuBuffer)> {
    let gpu = &model.gpu;
    let adapted = |matrix: &DeviceMatrix,
                   input: &GpuBuffer,
                   bias: Option<&GpuBuffer>,
                   validation: &mut u64,
                   name: &str|
     -> Result<GpuBuffer> {
        let mut out = project(gpu, matrix, input, bias, validation)?;
        if let Some(p) = adapter.and_then(|a| a.projections.get(name)) {
            let hidden = gpu.matmul_buffers(&p.a, input, p.rank, p.input, 1)?;
            let delta = gpu.matmul_buffers(&p.b, &hidden, p.output, p.rank, 1)?;
            let delta = gpu.binary_buffers(BinaryOp::Mul, &delta, &p.scale)?;
            out = gpu.binary_buffers(BinaryOp::Add, &out, &delta)?;
            ensure_finite(gpu, &out, "request adapter projection", validation)?;
        }
        Ok(out)
    };
    let c = &model.config;
    let hd = model.hd;
    let eps = c.epsilon as f32;
    let coefficients = model.rotary.step(gpu, position)?;
    let mut x = model.embedding.embedding(gpu, token)?;
    if let Some(g) = &model.gemma {
        x = gpu.binary_buffers(BinaryOp::Mul, &x, &g.embedding_scale)?;
    }
    ensure_finite(gpu, &x, "embedding", validation)?;
    for (index, (layer, heads)) in model.layers.iter().zip(cache.iter_mut()).enumerate() {
        let n = norm(gpu, &x, &layer.attention_norm, 1, c.width, eps, validation)?;
        let mut q = adapted(
            &layer.query,
            &n,
            layer.query_bias.as_ref(),
            validation,
            &format!("blk.{index}.attn_q"),
        )?;
        let mut k = adapted(
            &layer.key,
            &n,
            layer.key_bias.as_ref(),
            validation,
            &format!("blk.{index}.attn_k"),
        )?;
        let v = adapted(
            &layer.value,
            &n,
            layer.value_bias.as_ref(),
            validation,
            &format!("blk.{index}.attn_v"),
        )?;
        if let Some(w) = &layer.query_norm {
            q = norm(gpu, &q, w, c.query_heads, hd, eps, validation)?;
        }
        if let Some(w) = &layer.key_norm {
            k = norm(gpu, &k, w, c.kv_heads, hd, eps, validation)?;
        }
        q = model
            .rotary
            .apply(gpu, &q, &coefficients.cos_q, &coefficients.sin_q)?;
        k = model
            .rotary
            .apply(gpu, &k, &coefficients.cos_kv, &coefficients.sin_kv)?;
        ensure_finite(gpu, &q, "rotary query", validation)?;
        ensure_finite(gpu, &k, "rotary key", validation)?;
        if let Some(g) = &model.gemma {
            q = gpu.binary_buffers(BinaryOp::Mul, &q, &g.query_scale)?;
        }
        let group = c.query_heads / c.kv_heads;
        let mut combined: Option<GpuBuffer> = None;
        for (h, head) in heads.iter_mut().enumerate() {
            let start = h * hd;
            let end = start + hd;
            let hk = gpu
                .copy_device_buffer(&k, start..end, TransferBudget::UNLIMITED)?
                .0;
            let hv = gpu
                .copy_device_buffer(&v, start..end, TransferBudget::UNLIMITED)?
                .0;
            let next = append_head(
                gpu,
                head.as_ref(),
                hk,
                hv,
                position,
                hd,
                cache_format,
                arena,
            )?;
            let q_start = h * group * hd;
            let q_end = q_start + group * hd;
            let query = gpu
                .copy_device_buffer(&q, q_start..q_end, TransferBudget::UNLIMITED)?
                .0;
            let attended = next.attention(
                gpu,
                &query,
                group,
                position + 1,
                hd,
                if model.gemma.is_some() {
                    1.
                } else {
                    1. / (hd as f32).sqrt()
                },
            )?;
            *head = Some(next);
            combined = Some(match combined {
                None => attended,
                Some(previous) => gpu.concat_axis_buffers(
                    &previous,
                    &attended,
                    axis(previous.len(), 1),
                    attended.len(),
                )?,
            });
        }
        let attended = combined.ok_or(Error::Invalid("empty attention heads"))?;
        ensure_finite(gpu, &attended, "attention", validation)?;
        let a = adapted(
            &layer.output,
            &attended,
            None,
            validation,
            &format!("blk.{index}.attn_output"),
        )?;
        x = gpu.binary_buffers(BinaryOp::Add, &x, &a)?;
        ensure_finite(gpu, &x, "attention residual", validation)?;
        let n = norm(gpu, &x, &layer.ffn_norm, 1, c.width, eps, validation)?;
        let gate = adapted(
            &layer.gate,
            &n,
            None,
            validation,
            &format!("blk.{index}.ffn_gate"),
        )?;
        let up = adapted(
            &layer.up,
            &n,
            None,
            validation,
            &format!("blk.{index}.ffn_up"),
        )?;
        let gate = match &model.gemma {
            None => gpu.unary_buffer(UnaryOp::Silu, &gate)?,
            Some(g) => g.gelu(gpu, &gate)?,
        };
        let ff = gpu.binary_buffers(BinaryOp::Mul, &gate, &up)?;
        ensure_finite(gpu, &ff, "FFN gated activation", validation)?;
        let down = adapted(
            &layer.down,
            &ff,
            None,
            validation,
            &format!("blk.{index}.ffn_down"),
        )?;
        x = gpu.binary_buffers(BinaryOp::Add, &x, &down)?;
        ensure_finite(gpu, &x, "FFN residual", validation)?;
    }
    let n = norm(gpu, &x, &model.final_norm, 1, c.width, eps, validation)?;
    let weight = model.merged_output.as_ref().unwrap_or(&model.output);
    let mut logits = adapted(weight, &n, model.output_bias.as_ref(), validation, "output")?;
    if let Some(adapter) = &model.adapter {
        let hidden = gpu.matmul_buffers(&n, &adapter.a, 1, c.width, adapter.rank)?;
        let delta = gpu.matmul_buffers(&hidden, &adapter.b, 1, adapter.rank, c.vocab)?;
        let scaled = gpu.binary_buffers(BinaryOp::Mul, &delta, &adapter.logits_scale)?;
        logits = gpu.binary_buffers(BinaryOp::Add, &logits, &scaled)?;
        ensure_finite(gpu, &logits, "adapter logits", validation)?;
    }
    Ok((logits, n))
}
