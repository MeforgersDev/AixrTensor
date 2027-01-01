//! Captured native whole-decoder token execution for bounded standard F32
//! Llama-style checkpoints. A fixed-capacity plan is recorded once; token
//! and position are late-bound native data, parameter and COW KV tensors
//! remain native allocations. Unsupported formats fail rather than decode
//! compact matrices to dense or run a host fallback.
use crate::Model;
use aixr_gguf::Type;
use aixr_gguf_matmul::Matrix;
use aixr_vulkan::{
    AddressableBuffer, GeneratedCompiler, GeneratedGraph, GeneratedNode, GeneratedOp, GraphShape,
    RecordedGraph, RecordedGraphStats, VulkanBackend,
};
use std::sync::Mutex;

#[derive(Debug)]
pub enum Error {
    Native(aixr_vulkan::Error),
    Matrix(aixr_gguf_matmul::Error),
    Unsupported(&'static str),
    Limit(&'static str),
    InvalidToken(usize),
    InvalidPosition,
    Nonfinite,
    Overflow,
    Mutex,
    Busy,
    Cancelled,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "recorded decoder: {self:?}")
    }
}
impl std::error::Error for Error {}
impl From<aixr_vulkan::Error> for Error {
    fn from(e: aixr_vulkan::Error) -> Self {
        Self::Native(e)
    }
}
impl From<aixr_gguf_matmul::Error> for Error {
    fn from(e: aixr_gguf_matmul::Error) -> Self {
        Self::Matrix(e)
    }
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub capacity: usize,
    pub max_resident_parameter_bytes: usize,
    pub max_cache_bytes_per_session: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            capacity: 16,
            max_resident_parameter_bytes: 256 * 1024 * 1024,
            max_cache_bytes_per_session: 128 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Report {
    pub resident_parameter_bytes: usize,
    pub capacity: usize,
    pub cache_payload_bytes_per_session: usize,
    pub native_graph_nodes: usize,
    pub native_graph_values: usize,
    pub parameter_upload_bytes: u64,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepReport {
    pub token_and_position_upload_bytes: u64,
    pub graph_address_table_bytes: u64,
    pub cache_update_bytes: u64,
    pub explicit_logits_readback_bytes: u64,
    pub native_validation_readback_bytes: u64,
    pub native_dispatches: u64,
    pub native_submissions: u64,
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn shape(rows: usize, columns: usize) -> GraphShape {
    GraphShape { rows, columns }
}

struct Inputs {
    shapes: Vec<GraphShape>,
    values: Vec<Vec<f32>>,
    bytes: usize,
    max_bytes: usize,
}
impl Inputs {
    fn new(max: usize) -> Self {
        Self {
            shapes: vec![shape(1, 1), shape(1, 1)],
            values: Vec::new(),
            bytes: 0,
            max_bytes: max,
        }
    }
    fn account(&mut self, rows: usize, cols: usize) -> Result<usize> {
        let elements = mul(rows, cols)?;
        let new = add(self.bytes, mul(elements, 4)?)?;
        if new > self.max_bytes {
            return Err(Error::Limit("resident parameter bytes"));
        }
        self.bytes = new;
        Ok(elements)
    }
    fn push(&mut self, rows: usize, cols: usize, values: Vec<f32>) -> Result<usize> {
        if values.len() != self.account(rows, cols)? {
            return Err(Error::Unsupported("parameter shape"));
        }
        self.store(rows, cols, values)
    }
    fn store(&mut self, rows: usize, cols: usize, values: Vec<f32>) -> Result<usize> {
        if !values.iter().all(|v| v.is_finite()) {
            return Err(Error::Nonfinite);
        }
        let id = self.shapes.len();
        self.shapes.push(shape(rows, cols));
        self.values.push(values);
        Ok(id)
    }
    fn matrix(&mut self, m: &Matrix<'_>, transpose: bool) -> Result<usize> {
        if m.dtype() != Type::F32 {
            return Err(Error::Unsupported("capture admits only native F32 weights"));
        }
        let [rows, cols] = m.shape();
        let count = self.account(rows, cols)?;
        let mut values = vec![0f32; count];
        for row in 0..rows {
            let original = m.row(row)?;
            if transpose {
                for (col, v) in original.into_iter().enumerate() {
                    values[col * rows + row] = v;
                }
            } else {
                values[row * cols..(row + 1) * cols].copy_from_slice(&original);
            }
        }
        if transpose {
            self.store(cols, rows, values)
        } else {
            self.store(rows, cols, values)
        }
    }
    fn optional_bias(&mut self, b: Option<&[f32]>) -> Result<Option<usize>> {
        b.map(|v| self.push(1, v.len(), v.to_vec())).transpose()
    }
}
struct LayerInputs {
    norm: usize,
    q: usize,
    qb: Option<usize>,
    k: usize,
    kb: Option<usize>,
    v: usize,
    vb: Option<usize>,
    out: usize,
    ffn_norm: usize,
    gate: usize,
    up: usize,
    down: usize,
}
struct Builder {
    graph: GeneratedGraph,
}
impl Builder {
    fn node(&mut self, op: GeneratedOp) -> usize {
        let id = self.graph.inputs.len() + self.graph.nodes.len();
        self.graph.nodes.push(GeneratedNode { op });
        id
    }
    fn project(&mut self, input: usize, weights: usize, bias: Option<usize>) -> usize {
        let x = self.node(GeneratedOp::Matmul {
            left: input,
            right: weights,
        });
        bias.map_or(x, |bias| self.node(GeneratedOp::BiasAdd { input: x, bias }))
    }
}

/// One recorded command buffer covers the full per-token network,
/// independently of the token ID and active KV position. Sessions can fork
/// without copying native backing; the graph writes a new immutable KV
/// capacity allocation per layer, and old forks retain their buffers.
pub struct RecordedDecoder {
    backend: VulkanBackend,
    plan: Mutex<RecordedGraph>,
    parameters: Vec<AddressableBuffer>,
    config: aixr_decoder::Config,
    identity: [u8; 32],
    kv_width: usize,
    report: Report,
}
impl RecordedDecoder {
    pub fn prepare(
        model: &Model<'_>,
        compiler: &mut GeneratedCompiler,
        limits: Limits,
    ) -> Result<Self> {
        use GeneratedOp::*;
        let c = &model.config;
        if model.gemma
            || model
                .layers
                .iter()
                .any(|l| l.query_norm.is_some() || l.key_norm.is_some())
        {
            return Err(Error::Unsupported(
                "capture currently admits Llama-style normalization and SwiGLU",
            ));
        }
        if model.head_dim.checked_mul(c.query_heads) != Some(c.width)
            || c.kv_heads == 0
            || !c.query_heads.is_multiple_of(c.kv_heads)
            || !model.head_dim.is_multiple_of(2)
        {
            return Err(Error::Unsupported("capture head geometry"));
        }
        if limits.capacity == 0
            || limits.capacity > c.max_sequence
            || limits.capacity > u32::MAX as usize
            || c.vocab > u32::MAX as usize
        {
            return Err(Error::Limit("capture context capacity"));
        }
        let hd = model.head_dim;
        let kv_width = mul(hd, c.kv_heads)?;
        let kv_elements = mul(limits.capacity, kv_width)?;
        let cache_bytes = mul(mul(mul(c.layers, 2)?, kv_elements)?, 4)?;
        if cache_bytes > limits.max_cache_bytes_per_session {
            return Err(Error::Limit("cache capacity bytes"));
        }
        let mut p = Inputs::new(limits.max_resident_parameter_bytes);
        let embedding = p.matrix(&model.embedding, false)?;
        let table_len = mul(limits.capacity, hd)?;
        // Check budget before allocating coefficient tables; parameters
        // are F32 constants for exactly the admitted model and capacity.
        let coefficient_bytes = mul(mul(table_len, 2)?, 4)?;
        if add(p.bytes, coefficient_bytes)? > p.max_bytes {
            return Err(Error::Limit("rotary tables"));
        }
        let mut cos = Vec::with_capacity(table_len);
        let mut sin = Vec::with_capacity(table_len);
        for position in 0..limits.capacity {
            for j in 0..hd {
                let (f, minus) = if model.split_half_rope {
                    (j % (hd / 2), j < hd / 2)
                } else {
                    (j / 2, j % 2 == 0)
                };
                let freq = *model
                    .frequencies
                    .get(f)
                    .ok_or(Error::Unsupported("rotary frequency geometry"))?;
                let (s, cc) = (position as f32 * freq).sin_cos();
                cos.push(cc);
                sin.push(if minus { -s } else { s });
            }
        }
        let cos = p.push(limits.capacity, hd, cos)?;
        let signed_sin = p.push(limits.capacity, hd, sin)?;
        let mut layers = Vec::with_capacity(c.layers);
        for l in &model.layers {
            layers.push(LayerInputs {
                norm: p.push(1, l.attention_norm.len(), l.attention_norm.clone())?,
                q: p.matrix(&l.query, true)?,
                qb: p.optional_bias(l.query_bias.as_deref())?,
                k: p.matrix(&l.key, true)?,
                kb: p.optional_bias(l.key_bias.as_deref())?,
                v: p.matrix(&l.value, true)?,
                vb: p.optional_bias(l.value_bias.as_deref())?,
                out: p.matrix(&l.output, true)?,
                ffn_norm: p.push(1, l.ffn_norm.len(), l.ffn_norm.clone())?,
                gate: p.matrix(&l.gate, true)?,
                up: p.matrix(&l.up, true)?,
                down: p.matrix(&l.down, true)?,
            });
        }
        let final_norm = p.push(1, model.final_norm.len(), model.final_norm.clone())?;
        let output = p.matrix(&model.output, true)?;
        let output_bias = p.optional_bias(model.output_bias.as_deref())?;
        let cache_base = p.shapes.len();
        let cache_count = mul(c.layers, 2)?;
        p.shapes.extend(std::iter::repeat_n(
            shape(limits.capacity, kv_width),
            cache_count,
        ));
        let mut b = Builder {
            graph: GeneratedGraph {
                inputs: p.shapes,
                nodes: Vec::new(),
                outputs: Vec::new(),
            },
        };
        let mut x = b.node(Embed {
            table: embedding,
            token: 0,
        });
        let mut kv_out = Vec::with_capacity(cache_count);
        let eps = c.epsilon as f32;
        for (i, l) in layers.iter().enumerate() {
            let norm = b.node(RmsNorm {
                input: x,
                weight: l.norm,
                epsilon: eps,
            });
            let q = b.project(norm, l.q, l.qb);
            let k = b.project(norm, l.k, l.kb);
            let v = b.project(norm, l.v, l.vb);
            let q = b.node(RopeStep {
                input: q,
                cos,
                signed_sin,
                position: 1,
                split_half: model.split_half_rope,
            });
            let k = b.node(RopeStep {
                input: k,
                cos,
                signed_sin,
                position: 1,
                split_half: model.split_half_rope,
            });
            let key = b.node(KvAppend {
                previous: cache_base + 2 * i,
                row: k,
                position: 1,
            });
            let value = b.node(KvAppend {
                previous: cache_base + 2 * i + 1,
                row: v,
                position: 1,
            });
            kv_out.extend([key, value]);
            let attention = b.node(GqaStep {
                query: q,
                key,
                value,
                position: 1,
                head_dim: hd,
            });
            let projected = b.project(attention, l.out, None);
            x = b.node(Add {
                left: x,
                right: projected,
            });
            let norm = b.node(RmsNorm {
                input: x,
                weight: l.ffn_norm,
                epsilon: eps,
            });
            let gate = b.project(norm, l.gate, None);
            let up = b.project(norm, l.up, None);
            let gate = b.node(Silu { input: gate });
            let ff = b.node(Mul {
                left: gate,
                right: up,
            });
            let down = b.project(ff, l.down, None);
            x = b.node(Add {
                left: x,
                right: down,
            });
        }
        let norm = b.node(RmsNorm {
            input: x,
            weight: final_norm,
            epsilon: eps,
        });
        let logits = b.project(norm, output, output_bias);
        b.graph.outputs.push(logits);
        b.graph.outputs.extend(kv_out);
        // The whole graph is checked before native parameter upload, so
        // unsupported geometry/resource budgets do not publish a partial model.
        let plan = compiler.prepare_checked(&b.graph)?;
        let backend = compiler.backend().clone();
        let before = backend.stats().tensor_upload_bytes;
        let parameters = p
            .values
            .iter()
            .map(|v| backend.upload_addressable(v))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let parameter_upload_bytes = backend.stats().tensor_upload_bytes - before;
        Ok(Self {
            backend,
            plan: Mutex::new(plan),
            parameters,
            config: c.clone(),
            identity: model.fingerprint,
            kv_width,
            report: Report {
                resident_parameter_bytes: p.bytes,
                capacity: limits.capacity,
                cache_payload_bytes_per_session: cache_bytes,
                native_graph_nodes: b.graph.nodes.len(),
                native_graph_values: b.graph.inputs.len() + b.graph.nodes.len(),
                parameter_upload_bytes,
            },
        })
    }
    pub fn report(&self) -> Report {
        self.report
    }
    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }
    pub fn recording_stats(&self) -> Result<RecordedGraphStats> {
        Ok(self.plan.lock().map_err(|_| Error::Mutex)?.stats())
    }
    pub fn session(&self) -> Result<RecordedSession<'_>> {
        let len = mul(self.report.capacity, self.kv_width)?;
        let zero = vec![0f32; len];
        let caches = (0..self.config.layers * 2)
            .map(|_| self.backend.upload_addressable(&zero))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(RecordedSession {
            model: self,
            caches,
            position: 0,
            last_report: StepReport::default(),
        })
    }
}
pub struct RecordedSession<'a> {
    model: &'a RecordedDecoder,
    caches: Vec<AddressableBuffer>,
    position: usize,
    last_report: StepReport,
}
impl<'a> RecordedSession<'a> {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn report(&self) -> StepReport {
        self.last_report
    }
    pub fn fork(&self) -> Self {
        Self {
            model: self.model,
            caches: self.caches.clone(),
            position: self.position,
            last_report: self.last_report,
        }
    }
    /// Future cache rows are ignored by the attention bound and overwritten
    /// on append; retained immutable branches remain independent.
    pub fn rewind(&mut self, position: usize) -> Result<()> {
        if position > self.position {
            return Err(Error::InvalidPosition);
        }
        self.position = position;
        Ok(())
    }
    pub fn step(&mut self, token: usize) -> Result<Vec<f32>> {
        let mut plan = self.model.plan.lock().map_err(|_| Error::Mutex)?;
        self.step_bound(token, &mut plan)
    }
    /// Do not wait behind another session using the same native command
    /// buffer. A busy capture returns before any transfer or mutation.
    pub fn try_step(&mut self, token: usize) -> Result<Vec<f32>> {
        let mut plan = self.model.plan.try_lock().map_err(|e| match e {
            std::sync::TryLockError::WouldBlock => Error::Busy,
            std::sync::TryLockError::Poisoned(_) => Error::Mutex,
        })?;
        self.step_bound(token, &mut plan)
    }
    fn step_bound(&mut self, token: usize, plan: &mut RecordedGraph) -> Result<Vec<f32>> {
        let m = self.model;
        if token >= m.config.vocab {
            return Err(Error::InvalidToken(token));
        }
        if self.position >= m.report.capacity {
            return Err(Error::InvalidPosition);
        }
        let before = m.backend.stats();
        let old = plan.stats();
        let token = m.backend.upload_addressable(&[f32::from_bits(
            u32::try_from(token).map_err(|_| Error::Overflow)?,
        )])?;
        let pos = m.backend.upload_addressable(&[f32::from_bits(
            u32::try_from(self.position).map_err(|_| Error::Overflow)?,
        )])?;
        let mut inputs = Vec::with_capacity(2 + m.parameters.len() + self.caches.len());
        inputs.extend([&token, &pos]);
        inputs.extend(m.parameters.iter());
        inputs.extend(self.caches.iter());
        let mut outputs = plan.execute(&inputs)?;
        if outputs.len() != 1 + self.caches.len() {
            return Err(Error::Unsupported("captured output arity"));
        }
        let logits = m.backend.download_addressable(&outputs.remove(0))?;
        if logits.len() != m.config.vocab || !logits.iter().all(|x| x.is_finite()) {
            return Err(Error::Nonfinite);
        }
        let after = m.backend.stats();
        let new = plan.stats();
        self.last_report = StepReport {
            token_and_position_upload_bytes: 8,
            graph_address_table_bytes: new.address_table_bytes - old.address_table_bytes,
            cache_update_bytes: new.native_cache_update_bytes - old.native_cache_update_bytes,
            explicit_logits_readback_bytes: mul(logits.len(), 4)? as u64,
            native_validation_readback_bytes: new.validation_readback_bytes
                - old.validation_readback_bytes,
            native_dispatches: after.dispatches - before.dispatches,
            native_submissions: after.submissions - before.submissions,
        };
        // Commit state only after actual native completion and finite
        // logits. Old backing is still retained by any fork.
        self.caches = outputs;
        self.position += 1;
        Ok(logits)
    }
    pub fn append(&mut self, tokens: &[usize]) -> Result<Vec<Vec<f32>>> {
        self.append_cancellable(tokens, || false)
    }
    /// Cancellation is observed before issue and after every actual native
    /// fence; submitted work is drained, never killed mid-command. No
    /// partial token state is published if any step fails or is cancelled.
    pub fn append_cancellable(
        &mut self,
        tokens: &[usize],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        if add(self.position, tokens.len())? > self.model.report.capacity {
            return Err(Error::InvalidPosition);
        }
        if let Some(&token) = tokens.iter().find(|&&t| t >= self.model.config.vocab) {
            return Err(Error::InvalidToken(token));
        }
        let mut candidate = self.fork();
        let mut result = Vec::with_capacity(tokens.len());
        if cancelled() {
            return Err(Error::Cancelled);
        }
        for &token in tokens {
            result.push(candidate.step(token)?);
            if cancelled() {
                return Err(Error::Cancelled);
            }
        }
        *self = candidate;
        Ok(result)
    }
}
