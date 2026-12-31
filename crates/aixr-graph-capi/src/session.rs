use crate::error::*;
use aixr_graph::{
    io::{encode_safetensors, parse_graph, parse_json_inputs, parse_safetensors},
    schema::{FloatType, TensorData, TensorSet},
    Graph, Limits, RunReport, ValidatedGraph,
};
use serde::Serialize;
use std::io::{self, Write};

pub const FORMAT_NONE: u32 = 0;
pub const FORMAT_JSON: u32 = 1;
pub const FORMAT_SAFETENSORS: u32 = 2;
pub const BACKEND_CPU: u32 = 1;
pub const F32: u32 = 1;
pub const F64: u32 = 2;
pub fn dtype(t: FloatType) -> u32 {
    match t {
        FloatType::F32 => F32,
        FloatType::F64 => F64,
    }
}
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub struct_size: usize,
    pub max_graph_bytes: usize,
    pub max_input_bytes: usize,
    pub max_header_bytes: usize,
    pub max_inputs: usize,
    pub max_nodes: usize,
    pub max_outputs: usize,
    pub max_rank: usize,
    pub max_dim: usize,
    pub max_elements: usize,
    pub max_total_elements: usize,
    pub max_scalar_work: u64,
    pub max_result_bytes: usize,
    pub max_trace_bytes: usize,
}
impl Default for Config {
    fn default() -> Self {
        let l = Limits::default();
        Self {
            struct_size: std::mem::size_of::<Self>(),
            max_graph_bytes: l.graph_file_bytes,
            max_input_bytes: l.input_file_bytes,
            max_header_bytes: l.header_bytes,
            max_inputs: l.max_inputs,
            max_nodes: l.max_nodes,
            max_outputs: l.max_outputs,
            max_rank: l.max_rank,
            max_dim: l.max_dim,
            max_elements: l.max_elements,
            max_total_elements: l.max_total_elements,
            max_scalar_work: l.max_scalar_work,
            max_result_bytes: 64 * 1024 * 1024,
            max_trace_bytes: 4 * 1024 * 1024,
        }
    }
}
impl Config {
    pub fn check(self) -> Result<Self> {
        if self.struct_size != std::mem::size_of::<Self>() {
            return Err(err(ABI_MISMATCH, "graph config size mismatch"));
        }
        let d = Self::default();
        macro_rules! cap{($($f:ident),+)=>{if $(self.$f==0||self.$f>d.$f)||+ {return Err(err(INVALID,"graph limits must be positive and no larger than defaults"));}}}
        cap!(
            max_graph_bytes,
            max_input_bytes,
            max_header_bytes,
            max_inputs,
            max_nodes,
            max_outputs,
            max_rank,
            max_dim,
            max_elements,
            max_total_elements,
            max_scalar_work,
            max_result_bytes,
            max_trace_bytes
        );
        Ok(self)
    }
    pub fn limits(&self) -> Limits {
        Limits {
            graph_file_bytes: self.max_graph_bytes,
            input_file_bytes: self.max_input_bytes,
            header_bytes: self.max_header_bytes,
            max_inputs: self.max_inputs,
            max_nodes: self.max_nodes,
            max_outputs: self.max_outputs,
            max_rank: self.max_rank,
            max_dim: self.max_dim,
            max_elements: self.max_elements,
            max_total_elements: self.max_total_elements,
            max_scalar_work: self.max_scalar_work,
        }
    }
}
#[derive(Debug, Clone)]
pub struct Port {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: FloatType,
    pub elements: usize,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortInfo {
    pub dtype: u32,
    pub rank: usize,
    pub elements: usize,
    pub logical_bytes: usize,
}
impl Port {
    pub fn info(&self) -> Result<PortInfo> {
        Ok(PortInfo {
            dtype: dtype(self.dtype),
            rank: self.shape.len(),
            elements: self.elements,
            logical_bytes: bytes(self.elements, self.dtype)?,
        })
    }
}
fn bytes(n: usize, t: FloatType) -> Result<usize> {
    n.checked_mul(t.byte_size())
        .ok_or_else(|| err(OVERFLOW, "tensor byte count overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| err(OVERFLOW, "byte accounting overflow"))
}
fn set_bytes(set: &TensorSet) -> Result<usize> {
    set.values()
        .try_fold(0, |s, t| add(s, bytes(t.data.len(), t.dtype)?))
}
fn parse_set(format: u32, data: &[u8], limits: &Limits) -> Result<TensorSet> {
    match format {
        FORMAT_NONE if data.is_empty() => Ok(TensorSet::new()),
        FORMAT_NONE => Err(err(INVALID, "NONE format requires empty input")),
        FORMAT_JSON => Ok(parse_json_inputs(data, limits)?),
        FORMAT_SAFETENSORS => Ok(parse_safetensors(data, limits)?),
        _ => Err(err(UNSUPPORTED, "unknown graph tensor input format")),
    }
}
fn ports(
    graph: &Graph,
    validation: &ValidatedGraph,
    weights: &TensorSet,
) -> Result<(Vec<Port>, Vec<Port>)> {
    for (name, t) in weights {
        let d = graph
            .inputs
            .iter()
            .find(|i| &i.id == name)
            .ok_or_else(|| err(VALIDATION, "weight is not a declared input"))?;
        if d.data.is_some() || d.shape != t.shape || d.dtype != t.dtype {
            return Err(err(
                VALIDATION,
                "weight conflicts with inline input or metadata",
            ));
        }
    }
    let mut required = Vec::new();
    let mut outputs = Vec::new();
    for i in graph
        .inputs
        .iter()
        .filter(|i| i.data.is_none() && !weights.contains_key(&i.id))
    {
        let v = validation
            .values
            .get(&i.id)
            .ok_or_else(|| err(INTERNAL, "missing inferred input"))?;
        required.push(Port {
            name: i.id.clone(),
            shape: v.shape.clone(),
            dtype: v.dtype,
            elements: v.elements,
        });
    }
    for name in &graph.outputs {
        let v = validation
            .values
            .get(name)
            .ok_or_else(|| err(INTERNAL, "missing inferred output"))?;
        outputs.push(Port {
            name: name.clone(),
            shape: v.shape.clone(),
            dtype: v.dtype,
            elements: v.elements,
        });
    }
    Ok((required, outputs))
}
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionInfo {
    pub input_count: usize,
    pub required_input_count: usize,
    pub output_count: usize,
    pub node_count: usize,
    pub estimated_scalar_work: u64,
    pub registered_logical_charge: usize,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResultInfo {
    pub backend: u32,
    pub fallback_used: u8,
    pub output_count: usize,
    pub node_count: usize,
    pub elapsed_host_ns: u64,
    pub logical_output_bytes: usize,
    pub trace_bytes: usize,
}
#[derive(Debug)]
pub struct Session {
    graph: Graph,
    weights: TensorSet,
    config: Config,
    pub required: Vec<Port>,
    pub output_ports: Vec<Port>,
    pub info: SessionInfo,
}
impl Session {
    pub fn create(
        graph_data: &[u8],
        weight_format: u32,
        weight_data: &[u8],
        config: Config,
    ) -> Result<Self> {
        let limits = config.limits();
        let graph = parse_graph(graph_data, &limits)?;
        let validation = aixr_graph::validate(&graph, &limits)?;
        let weights = parse_set(weight_format, weight_data, &limits)?;
        let (required, output_ports) = ports(&graph, &validation, &weights)?;
        let expected_output = output_ports
            .iter()
            .try_fold(0, |s, p| add(s, p.info()?.logical_bytes))?;
        if expected_output > config.max_result_bytes {
            return Err(err(LIMIT, "predicted result bytes exceed limit"));
        }
        // Accounting is deliberately logical/serialized, not process RSS.
        let registered = add(
            add(graph_data.len(), weight_data.len())?,
            set_bytes(&weights)?,
        )?;
        let info = SessionInfo {
            input_count: graph.inputs.len(),
            required_input_count: required.len(),
            output_count: output_ports.len(),
            node_count: graph.nodes.len(),
            estimated_scalar_work: validation.estimated_scalar_work,
            registered_logical_charge: registered,
        };
        Ok(Self {
            graph,
            weights,
            config,
            required,
            output_ports,
            info,
        })
    }
    pub fn config(&self) -> Config {
        self.config
    }
    pub fn run(&self, backend: u32, format: u32, input: &[u8]) -> Result<GraphResult> {
        if backend != BACKEND_CPU {
            return Err(err(
                UNSUPPORTED,
                "only explicit native CPU graph dispatch is registered",
            ));
        }
        let limits = self.config.limits();
        let runtime = parse_set(format, input, &limits)?;
        let mut merged = self.weights.clone();
        for (name, t) in runtime {
            if merged.insert(name, t).is_some() {
                return Err(err(
                    VALIDATION,
                    "runtime input attempted to replace immutable session weight",
                ));
            }
        }
        // The existing graph executor resolves declarations strictly; no fallback.
        let report = aixr_graph::execute(&self.graph, &merged, &limits)?;
        GraphResult::new(report, self.output_ports.clone(), self.config)
    }
}
pub struct GraphResult {
    outputs: TensorSet,
    pub ports: Vec<Port>,
    pub info: ResultInfo,
    pub trace_json: Vec<u8>,
    config: Config,
}
impl GraphResult {
    fn new(report: RunReport, ports: Vec<Port>, config: Config) -> Result<Self> {
        if report.device != "cpu" || report.fallback_used || report.vulkan.is_some() {
            return Err(err(INTERNAL, "native CPU report identity mismatch"));
        }
        if report.outputs.len() != ports.len() {
            return Err(err(INTERNAL, "output count mismatch"));
        }
        for p in &ports {
            let t = report
                .outputs
                .get(&p.name)
                .ok_or_else(|| err(INTERNAL, "output absent"))?;
            if t.dtype != p.dtype || t.shape != p.shape || t.data.len() != p.elements {
                return Err(err(INTERNAL, "output metadata mismatch"));
            }
        }
        let logical_output_bytes = set_bytes(&report.outputs)?;
        if logical_output_bytes > config.max_result_bytes {
            return Err(err(LIMIT, "output byte limit exceeded"));
        }
        let trace_json = bounded_json(&report.trace, config.max_trace_bytes)?;
        let info = ResultInfo {
            backend: BACKEND_CPU,
            fallback_used: 0,
            output_count: ports.len(),
            node_count: report.trace.len(),
            elapsed_host_ns: u64::try_from(report.elapsed_ns)
                .map_err(|_| err(OVERFLOW, "host elapsed overflow"))?,
            logical_output_bytes,
            trace_bytes: trace_json.len(),
        };
        Ok(Self {
            outputs: report.outputs,
            ports,
            info,
            trace_json,
            config,
        })
    }
    pub fn tensor(&self, index: usize) -> Result<&TensorData> {
        let port = self
            .ports
            .get(index)
            .ok_or_else(|| err(BOUNDS, "output index out of range"))?;
        self.outputs
            .get(&port.name)
            .ok_or_else(|| err(INTERNAL, "output missing"))
    }
    pub fn logical_charge(&self) -> Result<usize> {
        add(self.info.logical_output_bytes, self.info.trace_bytes)
    }
    pub fn serialize(&self, format: u32) -> Result<Vec<u8>> {
        match format {
            FORMAT_JSON => bounded_json(&self.outputs, self.config.max_result_bytes),
            FORMAT_SAFETENSORS => {
                let mut limits = self.config.limits();
                limits.input_file_bytes = self.config.max_result_bytes;
                Ok(encode_safetensors(&self.outputs, &limits)?)
            }
            _ => Err(err(UNSUPPORTED, "unsupported graph result serialization")),
        }
    }
}
struct BoundedWriter {
    bytes: Vec<u8>,
    cap: usize,
    limited: bool,
    allocation: bool,
}
impl Write for BoundedWriter {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        if b.len() > self.cap - self.bytes.len() {
            self.limited = true;
            return Err(io::Error::other("serialization byte limit"));
        }
        if self.bytes.try_reserve(b.len()).is_err() {
            self.allocation = true;
            return Err(io::Error::other("serialization allocation"));
        }
        self.bytes.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
fn bounded_json(x: &impl Serialize, cap: usize) -> Result<Vec<u8>> {
    let mut writer = BoundedWriter {
        bytes: Vec::new(),
        cap,
        limited: false,
        allocation: false,
    };
    match serde_json::to_writer(&mut writer, x) {
        Ok(()) => Ok(writer.bytes),
        Err(_) if writer.limited => Err(err(LIMIT, "serialized JSON exceeds byte limit")),
        Err(_) if writer.allocation => Err(err(ALLOCATION, "serialized JSON allocation failed")),
        Err(e) => Err(Error::new(INTERNAL, e.to_string())),
    }
}
