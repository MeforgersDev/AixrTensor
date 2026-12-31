//! Strict packed-weight graph dialect. Packed constants cannot become dense
//! graph values or be fetched from paths. Native F32/F64 CPU computation uses
//! fused packed kernels; Vulkan optionally keeps activations and weights resident.
use crate::{
    error::{GraphError as E, Result},
    schema::{FloatType, Limits, Scalar, TensorData, TensorSet},
    validate::{shape_elements, valid_id, validate_tensor_data},
};
use aixr_core::{ops, Tensor};
use aixr_quant::{Accumulation, Granularity, PackedWeights, QuantFormat};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    Q4,
    Q8,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Constant {
    pub id: String,
    pub shape: Vec<usize>,
    pub format: Format,
    /// Omitted for per-row; positive integer for per-block.
    pub block_size: Option<usize>,
    pub scales: Vec<f32>,
    pub payload: Vec<u8>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Node {
    PackedMatmul {
        id: String,
        input: String,
        weights: String,
    },
    Relu {
        id: String,
        input: String,
    },
    Add {
        id: String,
        left: String,
        right: String,
    },
}
impl Node {
    fn id(&self) -> &str {
        match self {
            Self::PackedMatmul { id, .. } | Self::Relu { id, .. } | Self::Add { id, .. } => id,
        }
    }
    fn inputs(&self) -> Vec<&str> {
        match self {
            Self::PackedMatmul { input, .. } | Self::Relu { input, .. } => vec![input],
            Self::Add { left, right, .. } => vec![left, right],
        }
    }
    fn op(&self) -> &'static str {
        match self {
            Self::PackedMatmul { .. } => "packed_matmul",
            Self::Relu { .. } => "relu",
            Self::Add { .. } => "add",
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qi {
    pub id: String,
    pub tensor: TensorData,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantGraph {
    pub version: u32,
    pub inputs: Vec<Qi>,
    pub constants: Vec<Constant>,
    pub nodes: Vec<Node>,
    pub outputs: Vec<String>,
}
#[derive(Debug, Clone, Serialize)]
pub struct Meta {
    pub shape: Vec<usize>,
    pub dtype: FloatType,
}
#[derive(Debug)]
pub struct Plan {
    pub values: BTreeMap<String, Meta>,
    pub weights: BTreeMap<String, PackedWeights>,
    pub estimated_work: u64,
    pub packed_bytes: usize,
}
fn bad(s: impl Into<String>) -> E {
    E::Validation(s.into())
}
fn fail(id: &str, e: impl std::fmt::Display) -> E {
    E::Execution {
        node: id.into(),
        detail: e.to_string(),
    }
}
fn budget(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| E::Limit("quant graph budget overflow".into()))
}
fn insert(ids: &mut BTreeSet<String>, id: &str) -> Result<()> {
    if !valid_id(id) || !ids.insert(id.into()) {
        return Err(bad("invalid or duplicate quant graph identifier"));
    }
    Ok(())
}
pub fn parse(bytes: &[u8], l: &Limits) -> Result<QuantGraph> {
    if bytes.len() > l.graph_file_bytes {
        return Err(E::Limit("quant graph byte limit".into()));
    }
    let g = serde_json::from_slice(bytes).map_err(|e| bad(e.to_string()))?;
    validate(&g, l)?;
    Ok(g)
}
pub fn validate(g: &QuantGraph, l: &Limits) -> Result<Plan> {
    if g.version != 1 || g.inputs.is_empty() || g.outputs.is_empty() {
        return Err(bad("quant graph version or empty input/output"));
    }
    if budget(g.inputs.len(), g.constants.len())? > l.max_inputs
        || g.nodes.len() > l.max_nodes
        || g.outputs.len() > l.max_outputs
    {
        return Err(E::Limit("quant graph count limit".into()));
    }
    let (mut ids, mut values, mut weights) = (BTreeSet::new(), BTreeMap::new(), BTreeMap::new());
    let (mut total, mut packed_bytes, mut work) = (0usize, 0usize, 0u64);
    for i in &g.inputs {
        insert(&mut ids, &i.id)?;
        validate_tensor_data(&i.tensor, l)?;
        total = budget(total, i.tensor.data.len())?;
        values.insert(
            i.id.clone(),
            Meta {
                shape: i.tensor.shape.clone(),
                dtype: i.tensor.dtype,
            },
        );
    }
    for c in &g.constants {
        insert(&mut ids, &c.id)?;
        if c.shape.len() != 2 || c.block_size.is_some_and(|n| n == 0 || n > l.max_dim) {
            return Err(bad("packed constants require rank 2 and valid block size"));
        }
        total = budget(total, shape_elements(&c.shape, l)?)?;
        packed_bytes = budget(
            packed_bytes,
            budget(
                c.payload.len(),
                c.scales
                    .len()
                    .checked_mul(4)
                    .ok_or_else(|| bad("scale bytes overflow"))?,
            )?,
        )?;
        if total > l.max_total_elements || packed_bytes > l.input_file_bytes {
            return Err(E::Limit("packed constant budget".into()));
        }
        let w = PackedWeights::from_packed(
            &c.shape,
            match c.format {
                Format::Q4 => QuantFormat::Q4,
                Format::Q8 => QuantFormat::Q8,
            },
            c.block_size
                .map_or(Granularity::PerRow, |block_size| Granularity::PerBlock {
                    block_size,
                }),
            c.scales.clone(),
            c.payload.clone(),
        )
        .map_err(|e| bad(e.to_string()))?;
        weights.insert(c.id.clone(), w);
    }
    let mut used = BTreeSet::new();
    for n in &g.nodes {
        insert(&mut ids, n.id())?;
        let meta = |id: &str| {
            values
                .get(id)
                .ok_or_else(|| bad(format!("unknown or non-topological tensor {id}")))
        };
        let (out, cost) = match n {
            Node::PackedMatmul {
                input, weights: id, ..
            } => {
                let a = meta(input)?;
                let w = weights
                    .get(id)
                    .ok_or_else(|| bad("unknown packed constant"))?;
                used.insert(id);
                let mut shape = a.shape.clone();
                let k = shape
                    .last_mut()
                    .ok_or_else(|| bad("packed matmul requires rank >=1"))?;
                if *k != w.columns() {
                    return Err(bad("packed matmul feature width mismatch"));
                }
                *k = w.rows();
                let elements = shape_elements(&shape, l)?;
                let cost = elements
                    .checked_mul(w.columns())
                    .and_then(|x| x.checked_mul(2))
                    .ok_or_else(|| E::Limit("packed work overflow".into()))?;
                (
                    Meta {
                        shape,
                        dtype: a.dtype,
                    },
                    budget(cost, budget(shape_elements(&a.shape, l)?, elements)?)?,
                )
            }
            Node::Relu { input, .. } => {
                let a = meta(input)?;
                (a.clone(), shape_elements(&a.shape, l)?)
            }
            Node::Add { left, right, .. } => {
                let a = meta(left)?;
                let b = meta(right)?;
                if a.shape != b.shape || a.dtype != b.dtype {
                    return Err(bad("add requires equal shape and dtype"));
                }
                (a.clone(), shape_elements(&a.shape, l)?)
            }
        };
        total = budget(total, shape_elements(&out.shape, l)?)?;
        work = work
            .checked_add(cost as u64)
            .ok_or_else(|| E::Limit("work overflow".into()))?;
        if total > l.max_total_elements || work > l.max_scalar_work {
            return Err(E::Limit("quant graph work or elements budget".into()));
        }
        values.insert(n.id().into(), out);
    }
    if used.len() != weights.len() {
        return Err(bad("unused packed constant"));
    }
    if total > l.max_total_elements {
        return Err(E::Limit("quant graph total elements".into()));
    }
    let mut out = BTreeSet::new();
    for id in &g.outputs {
        if !values.contains_key(id) || !out.insert(id) {
            return Err(bad("unknown or duplicate output"));
        }
    }
    Ok(Plan {
        values,
        weights,
        estimated_work: work,
        packed_bytes,
    })
}
#[derive(Debug, Serialize)]
pub struct Trace {
    pub id: String,
    pub operation: &'static str,
    pub elapsed_ns: u128,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub device: String,
    pub fallback_used: bool,
    pub packed_bytes: usize,
    pub outputs: TensorSet,
    pub trace: Vec<Trace>,
    pub vulkan: Option<VulkanCounts>,
}
#[derive(Debug, Serialize)]
pub struct VulkanCounts {
    pub physical_gpu: bool,
    pub adapter: String,
    pub dispatches: u64,
    pub tensor_upload_bytes: u64,
    pub packed_upload_bytes: u64,
    pub parameter_upload_bytes: u64,
    pub download_bytes: u64,
    pub validation_download_bytes: u64,
}
fn tensor(t: &TensorData) -> Result<Tensor> {
    match t.dtype {
        FloatType::F32 => {
            Tensor::from_f32(t.data.iter().map(|x| x.value() as f32).collect(), &t.shape)
        }
        FloatType::F64 => Tensor::from_f64(t.data.iter().map(|x| x.value()).collect(), &t.shape),
    }
    .map_err(|e| bad(e.to_string()))
}
fn data(t: &Tensor, m: &Meta) -> Result<TensorData> {
    Ok(TensorData {
        shape: m.shape.clone(),
        dtype: m.dtype,
        data: t
            .to_vec_f64()
            .map_err(|e| bad(e.to_string()))?
            .into_iter()
            .map(Scalar::from_value)
            .collect(),
    })
}
fn uses(g: &QuantGraph) -> BTreeMap<String, usize> {
    let mut p = BTreeMap::new();
    for n in &g.nodes {
        for id in n.inputs() {
            *p.entry(id.into()).or_insert(0) += 1;
        }
    }
    for id in &g.outputs {
        *p.entry(id.clone()).or_insert(0) += 1;
    }
    p
}
fn release<T>(n: &Node, p: &mut BTreeMap<String, usize>, v: &mut BTreeMap<String, T>) {
    for id in n.inputs() {
        if let Some(k) = p.get_mut(id) {
            *k -= 1;
            if *k == 0 {
                v.remove(id);
            }
        }
    }
}
pub fn run_cpu(g: &QuantGraph, l: &Limits) -> Result<Report> {
    let p = validate(g, l)?;
    let mut remaining = uses(g);
    let mut vals = BTreeMap::new();
    for i in &g.inputs {
        if remaining.contains_key(&i.id) {
            vals.insert(i.id.clone(), tensor(&i.tensor)?);
        }
    }
    let mut trace = vec![];
    for n in &g.nodes {
        let start = Instant::now();
        let m = &p.values[n.id()];
        let t = match n {
            Node::PackedMatmul { input, weights, .. } => p.weights[weights]
                .matmul(
                    &vals[input],
                    if m.dtype == FloatType::F32 {
                        Accumulation::F32
                    } else {
                        Accumulation::F64
                    },
                )
                .map_err(|e| fail(n.id(), e))?,
            Node::Relu { input, .. } => ops::relu(&vals[input]).map_err(|e| fail(n.id(), e))?,
            Node::Add { left, right, .. } => {
                ops::add(&vals[left], &vals[right]).map_err(|e| fail(n.id(), e))?
            }
        };
        if t.shape() != m.shape || t.dtype() != m.dtype.core() {
            return Err(fail(n.id(), "native packed graph output metadata mismatch"));
        }
        trace.push(Trace {
            id: n.id().into(),
            operation: n.op(),
            elapsed_ns: start.elapsed().as_nanos(),
        });
        if remaining.contains_key(n.id()) {
            vals.insert(n.id().into(), t);
        }
        release(n, &mut remaining, &mut vals);
    }
    let outputs = g
        .outputs
        .iter()
        .map(|id| Ok((id.clone(), data(&vals[id], &p.values[id])?)))
        .collect::<Result<_>>()?;
    Ok(Report {
        device: "cpu".into(),
        fallback_used: false,
        packed_bytes: p.packed_bytes,
        outputs,
        trace,
        vulkan: None,
    })
}

/// Independent scalar F64 oracle reads one code/scale at a time; neither
/// fused matmul nor a full dense weight array is used.
pub fn reference(g: &QuantGraph, l: &Limits) -> Result<TensorSet> {
    let p = validate(g, l)?;
    let mut vals: BTreeMap<String, Vec<f64>> = g
        .inputs
        .iter()
        .map(|i| {
            (
                i.id.clone(),
                i.tensor
                    .data
                    .iter()
                    .map(|x| i.tensor.dtype.round(x.value()))
                    .collect(),
            )
        })
        .collect();
    let mut remaining = uses(g);
    for n in &g.nodes {
        let m = &p.values[n.id()];
        let out = match n {
            Node::PackedMatmul { input, weights, .. } => {
                let a = &vals[input];
                let w = &p.weights[weights];
                if a.iter().any(|x| !x.is_finite()) {
                    return Err(fail(n.id(), "nonfinite reference activation"));
                }
                let rows = shape_elements(&m.shape[..m.shape.len() - 1], l)?;
                let mut result = Vec::with_capacity(shape_elements(&m.shape, l)?);
                for row in 0..rows {
                    for col in 0..w.rows() {
                        let mut sum = 0.;
                        for k in 0..w.columns() {
                            sum += a[row * w.columns() + k]
                                * w.value_f64(col, k).map_err(|e| fail(n.id(), e))?;
                        }
                        result.push(sum);
                    }
                }
                result
            }
            Node::Relu { input, .. } => vals[input]
                .iter()
                .map(|&v| if v.is_nan() { v } else { v.max(0.) })
                .collect(),
            Node::Add { left, right, .. } => vals[left]
                .iter()
                .zip(&vals[right])
                .map(|(a, b)| a + b)
                .collect(),
        };
        if remaining.contains_key(n.id()) {
            vals.insert(n.id().into(), out);
        }
        release(n, &mut remaining, &mut vals);
    }
    g.outputs
        .iter()
        .map(|id| {
            let m = &p.values[id];
            Ok((
                id.clone(),
                TensorData {
                    shape: m.shape.clone(),
                    dtype: m.dtype,
                    data: vals[id].iter().copied().map(Scalar::from_value).collect(),
                },
            ))
        })
        .collect()
}

#[cfg(feature = "vulkan")]
pub fn run_vulkan(g: &QuantGraph, l: &Limits, index: usize, software: bool) -> Result<Report> {
    use aixr_vulkan::{AdapterPolicy, BinaryOp, UnaryOp, VulkanBackend};
    let p = validate(g, l)?;
    if p.values
        .values()
        .any(|m| m.dtype != FloatType::F32 || m.shape.len() != 2)
    {
        return Err(E::Unsupported(
            "quantized Vulkan graph requires rank-2 F32 activations".into(),
        ));
    }
    if p.weights
        .values()
        .any(|w| w.scales().iter().any(|s| *s != 0. && !s.is_normal()))
    {
        return Err(E::Unsupported(
            "Vulkan packed subnormal scale unsupported".into(),
        ));
    }
    let backend = VulkanBackend::new(
        index,
        if software {
            AdapterPolicy::AnyVulkan
        } else {
            AdapterPolicy::PhysicalGpuOnly
        },
    )
    .map_err(|e| fail("adapter", e))?;
    let mut remaining = uses(g);
    let mut vals = BTreeMap::new();
    for i in &g.inputs {
        if remaining.contains_key(&i.id) {
            let a: Vec<f32> = i.tensor.data.iter().map(|s| s.value() as f32).collect();
            vals.insert(
                i.id.clone(),
                backend.upload(&a).map_err(|e| fail(&i.id, e))?,
            );
        }
    }
    let before = backend.stats().tensor_upload_bytes;
    let weights = p
        .weights
        .iter()
        .map(|(id, w)| {
            Ok((
                id.clone(),
                backend
                    .upload_quantized_weights(w)
                    .map_err(|e| fail(id, e))?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let packed_upload_bytes = backend.stats().tensor_upload_bytes - before;
    let mut trace = vec![];
    for n in &g.nodes {
        let start = Instant::now();
        let result = match n {
            Node::PackedMatmul {
                input, weights: id, ..
            } => backend.quantized_matmul_buffers(
                &vals[input],
                &weights[id],
                p.values[input].shape[0],
            ),
            Node::Relu { input, .. } => backend.unary_buffer(UnaryOp::Relu, &vals[input]),
            Node::Add { left, right, .. } => {
                backend.binary_buffers(BinaryOp::Add, &vals[left], &vals[right])
            }
        }
        .map_err(|e| fail(n.id(), e))?;
        if result.len() != shape_elements(&p.values[n.id()].shape, l)? {
            return Err(fail(n.id(), "Vulkan result length mismatch"));
        }
        trace.push(Trace {
            id: n.id().into(),
            operation: n.op(),
            elapsed_ns: start.elapsed().as_nanos(),
        });
        if remaining.contains_key(n.id()) {
            vals.insert(n.id().into(), result);
        }
        release(n, &mut remaining, &mut vals);
    }
    let outputs = g
        .outputs
        .iter()
        .map(|id| {
            Ok((
                id.clone(),
                TensorData {
                    dtype: FloatType::F32,
                    shape: p.values[id].shape.clone(),
                    data: backend
                        .download(&vals[id])
                        .map_err(|e| fail(id, e))?
                        .into_iter()
                        .map(|v| Scalar::from_value(f64::from(v)))
                        .collect(),
                },
            ))
        })
        .collect::<Result<_>>()?;
    let s = backend.stats();
    Ok(Report {
        device: format!("vulkan:{index}"),
        fallback_used: false,
        packed_bytes: p.packed_bytes,
        outputs,
        trace,
        vulkan: Some(VulkanCounts {
            physical_gpu: backend.info().kind.is_physical_gpu(),
            adapter: backend.info().name.clone(),
            dispatches: s.dispatches,
            tensor_upload_bytes: s.tensor_upload_bytes,
            packed_upload_bytes,
            parameter_upload_bytes: s.parameter_upload_bytes,
            download_bytes: s.download_bytes,
            validation_download_bytes: s.validation_download_bytes,
        }),
    })
}
