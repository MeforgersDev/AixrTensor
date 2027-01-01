//! Native shader generation for a closed typed F32 graph dialect. No arbitrary
//! user GLSL, pointers or source are accepted. A trusted explicit compiler
//! executable produces Vulkan 1.1 SPIR-V; cache paths are application-owned.
//! Recording retains frozen descriptor tables and pipelines, but tensor
//! addresses are rebound at replay under an observed completion fence.
use super::*;
use crate::{context::NativeRecording, pipeline::Descriptors};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
};

const ABI: &[u8] = b"aixr-generated-f32-physical-address-table-v1";
const CACHE_MAGIC: &[u8; 8] = b"AXGSPV01";
const MAX_SPV: usize = 2 * 1024 * 1024;
const MAX_COMPILER: u64 = 128 * 1024 * 1024;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn bad(message: &str) -> Error {
    Error::InvalidShape(message.into())
}
fn shader_error(message: &str) -> Error {
    Error::InvalidShader(format!("generated graph: {message}"))
}
fn io_error(error: std::io::Error) -> Error {
    Error::Internal(format!("generated graph I/O: {error}"))
}
fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|v| format!("{v:02x}")).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphShape {
    pub rows: usize,
    pub columns: usize,
}
impl GraphShape {
    fn elements(self) -> Result<usize> {
        if self.rows == 0 || self.columns == 0 {
            return Err(bad("generated graph does not admit empty shapes"));
        }
        self.rows.checked_mul(self.columns).ok_or(Error::Overflow)
    }
}
/// Closed typed operations only: scalar width/broadcast are explicit in the
/// shape and operation, not inferred from a user shader or memory pointer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GeneratedOp {
    Add {
        left: usize,
        right: usize,
    },
    Sub {
        left: usize,
        right: usize,
    },
    Mul {
        left: usize,
        right: usize,
    },
    Neg {
        input: usize,
    },
    Silu {
        input: usize,
    },
    Relu {
        input: usize,
    },
    Scale {
        input: usize,
        value: f32,
    },
    BiasAdd {
        input: usize,
        bias: usize,
    },
    Matmul {
        left: usize,
        right: usize,
    },
    /// Token ID encoded as a raw u32 word in a one-element buffer. Out of
    /// bounds IDs produce zero; the decoder API prevalidates host token IDs.
    Embed {
        table: usize,
        token: usize,
    },
    RopeStep {
        input: usize,
        cos: usize,
        signed_sin: usize,
        position: usize,
        split_half: bool,
    },
    KvAppend {
        previous: usize,
        row: usize,
        position: usize,
    },
    GqaStep {
        query: usize,
        key: usize,
        value: usize,
        position: usize,
        head_dim: usize,
    },
    SumRows {
        input: usize,
    },
    SoftmaxRows {
        input: usize,
    },
    RmsNorm {
        input: usize,
        weight: usize,
        epsilon: f32,
    },
}
impl GeneratedOp {
    fn inputs(self) -> Vec<usize> {
        match self {
            Self::Add { left, right }
            | Self::Sub { left, right }
            | Self::Mul { left, right }
            | Self::Matmul { left, right } => vec![left, right],
            Self::Neg { input }
            | Self::Relu { input }
            | Self::Silu { input }
            | Self::Scale { input, .. }
            | Self::SumRows { input }
            | Self::SoftmaxRows { input } => vec![input],
            Self::BiasAdd { input, bias } => vec![input, bias],
            Self::RmsNorm { input, weight, .. } => vec![input, weight],
            Self::Embed { table, token } => vec![table, token],
            Self::RopeStep {
                input,
                cos,
                signed_sin,
                position,
                ..
            } => vec![input, cos, signed_sin, position],
            Self::KvAppend {
                previous,
                row,
                position,
            } => vec![previous, row, position],
            Self::GqaStep {
                query,
                key,
                value,
                position,
                ..
            } => vec![query, key, value, position],
        }
    }
}
#[derive(Debug, Clone)]
pub struct GeneratedNode {
    pub op: GeneratedOp,
}
#[derive(Debug, Clone)]
pub struct GeneratedGraph {
    pub inputs: Vec<GraphShape>,
    /// Node IDs are implicit: inputs then topologically ordered nodes;
    /// future/self references fail before any compilation or allocation.
    pub nodes: Vec<GeneratedNode>,
    pub outputs: Vec<usize>,
}
#[derive(Debug, Clone, Copy)]
pub struct GeneratedLimits {
    pub max_nodes: usize,
    pub max_inputs: usize,
    pub max_values: usize,
    pub max_elements_per_value: usize,
    pub max_live_payload_bytes: u64,
    pub max_scalar_terms: u64,
    pub max_cached_pipelines: usize,
    pub max_disk_artifacts: usize,
    pub max_disk_bytes: u64,
    pub local_size: u32,
    /// Reuse a same-size internal native range only after its last read.
    pub reuse_intermediates: bool,
}
impl Default for GeneratedLimits {
    fn default() -> Self {
        Self {
            max_nodes: 128,
            max_inputs: 64,
            max_values: 192,
            max_elements_per_value: 16 * 1024 * 1024,
            max_live_payload_bytes: 512 * 1024 * 1024,
            max_scalar_terms: 1_000_000_000,
            max_cached_pipelines: 256,
            max_disk_artifacts: 4096,
            max_disk_bytes: 512 * 1024 * 1024,
            local_size: 64,
            reuse_intermediates: true,
        }
    }
}
impl GeneratedLimits {
    fn validate(self, backend: &VulkanBackend) -> Result<()> {
        if self.max_nodes == 0
            || self.max_nodes > 1024
            || self.max_inputs == 0
            || self.max_inputs > 1024
            || self.max_values == 0
            || self.max_values > 2048
            || self.max_elements_per_value == 0
            || self.max_live_payload_bytes == 0
            || self.max_scalar_terms == 0
            || self.max_cached_pipelines == 0
            || self.max_cached_pipelines > 1024
            || self.max_disk_artifacts == 0
            || self.max_disk_artifacts > 16384
            || !(80..=1024 * 1024 * 1024).contains(&self.max_disk_bytes)
            || !self.local_size.is_power_of_two()
            || self.local_size > backend.info().max_compute_work_group_size[0]
            || self.local_size > backend.info().max_compute_work_group_invocations
        {
            return Err(bad("generated graph invalid admission limits"));
        }
        Ok(())
    }
}
#[derive(Debug, Clone)]
struct ValidatedNode {
    op: GeneratedOp,
    shape: GraphShape,
    output_id: usize,
    dispatch_words: usize,
}
#[derive(Debug, Clone)]
struct ValidatedGraph {
    shapes: Vec<GraphShape>,
    nodes: Vec<ValidatedNode>,
    outputs: Vec<usize>,
    input_count: usize,
    live_bytes: u64,
    scalar_terms: u64,
    native_cache_update_bytes: u64,
    value_slots: Vec<usize>,
    slot_elements: Vec<usize>,
    uncolored_bytes: u64,
}
impl GeneratedGraph {
    fn validate(&self, limits: GeneratedLimits, backend: &VulkanBackend) -> Result<ValidatedGraph> {
        if self.inputs.is_empty()
            || self.nodes.is_empty()
            || self.outputs.is_empty()
            || self.inputs.len() > limits.max_inputs
            || self.nodes.len() > limits.max_nodes
            || self.outputs.len() > limits.max_values
        {
            return Err(bad("graph cardinality outside admission limits"));
        }
        let value_count = self
            .inputs
            .len()
            .checked_add(self.nodes.len())
            .ok_or(Error::Overflow)?;
        if value_count > limits.max_values {
            return Err(bad("graph value limit"));
        }
        let mut shapes = self.inputs.clone();
        let mut live_bytes = 0u64;
        let mut terms = 0u64;
        let mut native_cache_update_bytes = 0u64;
        let element_bytes = |shape: GraphShape| -> Result<u64> {
            let n = shape.elements()?;
            if n > limits.max_elements_per_value || n > u32::MAX as usize {
                return Err(bad("generated graph element limit"));
            }
            memory::f32_buffer_bytes(n, backend.info().max_storage_buffer_range)
        };
        for &shape in &shapes {
            live_bytes = live_bytes
                .checked_add(element_bytes(shape)?)
                .ok_or(Error::Overflow)?;
        }
        let mut nodes = Vec::with_capacity(self.nodes.len());
        for n in &self.nodes {
            let id = shapes.len();
            let get = |i: usize| {
                shapes
                    .get(i)
                    .copied()
                    .ok_or_else(|| bad("generated graph forward or invalid value reference"))
            };
            let (shape, work, dispatch) = match n.op {
                GeneratedOp::Add { left, right }
                | GeneratedOp::Sub { left, right }
                | GeneratedOp::Mul { left, right } => {
                    let a = get(left)?;
                    let b = get(right)?;
                    if a != b {
                        return Err(bad("pointwise exact shapes required"));
                    }
                    (a, a.elements()?, a.elements()?)
                }
                GeneratedOp::Neg { input }
                | GeneratedOp::Silu { input }
                | GeneratedOp::Relu { input } => {
                    let a = get(input)?;
                    (a, a.elements()?, a.elements()?)
                }
                GeneratedOp::Scale { input, value } => {
                    if !value.is_finite() {
                        return Err(bad("nonfinite scalar constant"));
                    }
                    let a = get(input)?;
                    (a, a.elements()?, a.elements()?)
                }
                GeneratedOp::BiasAdd { input, bias } => {
                    let a = get(input)?;
                    let b = get(bias)?;
                    if b.rows != 1 || b.columns != a.columns {
                        return Err(bad("row bias shape"));
                    }
                    (a, a.elements()?, a.elements()?)
                }
                GeneratedOp::Matmul { left, right } => {
                    let l = get(left)?;
                    let r = get(right)?;
                    if l.columns != r.rows {
                        return Err(bad("matmul inner extent mismatch"));
                    }
                    let o = GraphShape {
                        rows: l.rows,
                        columns: r.columns,
                    };
                    let count = o.elements()?;
                    (
                        o,
                        count.checked_mul(l.columns).ok_or(Error::Overflow)?,
                        count,
                    )
                }
                GeneratedOp::Embed { table, token } => {
                    let a = get(table)?;
                    let t = get(token)?;
                    if t != (GraphShape {
                        rows: 1,
                        columns: 1,
                    }) {
                        return Err(bad("embedding token scalar"));
                    }
                    (
                        GraphShape {
                            rows: 1,
                            columns: a.columns,
                        },
                        a.columns,
                        a.columns,
                    )
                }
                GeneratedOp::RopeStep {
                    input,
                    cos,
                    signed_sin,
                    position,
                    ..
                } => {
                    let x = get(input)?;
                    let c = get(cos)?;
                    let f = get(signed_sin)?;
                    if x.rows != 1
                        || c != f
                        || c.columns % 2 != 0
                        || !x.columns.is_multiple_of(c.columns)
                        || get(position)?
                            != (GraphShape {
                                rows: 1,
                                columns: 1,
                            })
                    {
                        return Err(bad("rotary graph dimensions"));
                    }
                    (
                        x,
                        x.columns.checked_mul(3).ok_or(Error::Overflow)?,
                        x.columns,
                    )
                }
                GeneratedOp::KvAppend {
                    previous,
                    row,
                    position,
                } => {
                    let a = get(previous)?;
                    let x = get(row)?;
                    if x.rows != 1
                        || x.columns != a.columns
                        || get(position)?
                            != (GraphShape {
                                rows: 1,
                                columns: 1,
                            })
                    {
                        return Err(bad("KV append layout"));
                    }
                    let n = a.elements()?;
                    native_cache_update_bytes = native_cache_update_bytes
                        .checked_add(element_bytes(a)?)
                        .ok_or(Error::Overflow)?;
                    (a, n, n)
                }
                GeneratedOp::GqaStep {
                    query,
                    key,
                    value,
                    position,
                    head_dim,
                } => {
                    let q = get(query)?;
                    let k = get(key)?;
                    let v = get(value)?;
                    if head_dim == 0
                        || q.rows != 1
                        || k != v
                        || !q.columns.is_multiple_of(head_dim)
                        || !k.columns.is_multiple_of(head_dim)
                        || !q.columns.is_multiple_of(k.columns)
                        || get(position)?
                            != (GraphShape {
                                rows: 1,
                                columns: 1,
                            })
                    {
                        return Err(bad("GQA graph dimensions"));
                    }
                    let work = q
                        .columns
                        .checked_mul(k.rows)
                        .and_then(|v| v.checked_mul(head_dim.checked_mul(4)?.checked_add(8)?))
                        .ok_or(Error::Overflow)?;
                    (q, work, q.columns)
                }
                GeneratedOp::SumRows { input } => {
                    let a = get(input)?;
                    (
                        GraphShape {
                            rows: a.rows,
                            columns: 1,
                        },
                        a.elements()?,
                        a.rows,
                    )
                }
                GeneratedOp::SoftmaxRows { input } => {
                    let a = get(input)?;
                    (
                        a,
                        a.elements()?.checked_mul(3).ok_or(Error::Overflow)?,
                        a.rows,
                    )
                }
                GeneratedOp::RmsNorm {
                    input,
                    weight,
                    epsilon,
                } => {
                    let a = get(input)?;
                    let w = get(weight)?;
                    if !epsilon.is_normal()
                        || epsilon <= 0.0
                        || w.rows != 1
                        || w.columns != a.columns
                    {
                        return Err(bad("RMS weight or epsilon"));
                    }
                    (
                        a,
                        a.elements()?.checked_mul(3).ok_or(Error::Overflow)?,
                        a.rows,
                    )
                }
            };
            live_bytes = live_bytes
                .checked_add(element_bytes(shape)?)
                .ok_or(Error::Overflow)?;
            terms = terms
                .checked_add(u64::try_from(work).map_err(|_| Error::Overflow)?)
                .ok_or(Error::Overflow)?;
            let groups = [
                groups_for(
                    u32::try_from(dispatch).map_err(|_| Error::Overflow)?,
                    limits.local_size,
                ),
                1,
                1,
            ];
            check_dispatch(groups, backend.info().max_compute_work_group_count)?;
            shapes.push(shape);
            nodes.push(ValidatedNode {
                op: n.op,
                shape,
                output_id: id,
                dispatch_words: dispatch,
            });
        }
        // Output aliasing is read-only and explicit; duplicate output IDs
        // would confuse ownership accounting, so reject it.
        let mut seen = std::collections::BTreeSet::new();
        for &i in &self.outputs {
            if i < self.inputs.len() || i >= value_count || !seen.insert(i) {
                return Err(bad("invalid or duplicate graph output ID"));
            }
        }
        let table_bytes = u64::try_from(value_count.checked_mul(8).ok_or(Error::Overflow)?)
            .map_err(|_| Error::Overflow)?;
        let uncolored_bytes = live_bytes.checked_add(table_bytes).ok_or(Error::Overflow)?;
        let input_count = self.inputs.len();
        let (value_slots, slot_elements) = color_native_ranges(
            input_count,
            &nodes,
            &shapes,
            &self.outputs,
            limits.reuse_intermediates,
        )?;
        let mut live_bytes = table_bytes;
        for &shape in &shapes[..input_count] {
            live_bytes = live_bytes
                .checked_add(element_bytes(shape)?)
                .ok_or(Error::Overflow)?;
        }
        for &elements in &slot_elements {
            live_bytes = live_bytes
                .checked_add(memory::f32_buffer_bytes(
                    elements,
                    backend.info().max_storage_buffer_range,
                )?)
                .ok_or(Error::Overflow)?;
        }
        if live_bytes > limits.max_live_payload_bytes || terms > limits.max_scalar_terms {
            return Err(bad("generated graph resource bound"));
        }
        Ok(ValidatedGraph {
            shapes,
            nodes,
            outputs: self.outputs.clone(),
            input_count,
            live_bytes,
            scalar_terms: terms,
            native_cache_update_bytes,
            value_slots,
            slot_elements,
            uncolored_bytes,
        })
    }
}
/// Interval color the immutable SSA outputs. Inputs never alias graph-owned
/// allocations; output slots are pinned through completion and publication.
/// Only values whose full last-read interval ended before the next dispatch
/// may borrow a slot. The recorded shader->shader execution barriers also
/// establish WAR execution order, not merely visibility for RAW edges.
fn color_native_ranges(
    input_count: usize,
    nodes: &[ValidatedNode],
    shapes: &[GraphShape],
    outputs: &[usize],
    reuse: bool,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let mut last = (0..shapes.len())
        .map(|v| v.saturating_sub(input_count))
        .collect::<Vec<_>>();
    for (i, node) in nodes.iter().enumerate() {
        for input in node.op.inputs() {
            last[input] = last[input].max(i);
        }
    }
    for &out in outputs {
        last[out] = nodes.len();
    }
    let mut slots = Vec::<(usize, usize)>::new();
    let mut value_slots = Vec::with_capacity(nodes.len());
    for (i, node) in nodes.iter().enumerate() {
        let elements = node.shape.elements()?;
        let free = if reuse {
            slots
                .iter()
                .position(|&(capacity, until)| capacity == elements && until < i)
        } else {
            None
        };
        if let Some(slot) = free {
            slots[slot].1 = last[node.output_id];
            value_slots.push(slot);
        } else {
            value_slots.push(slots.len());
            slots.push((elements, last[node.output_id]));
        }
    }
    // Independently verify full interval non-overlap, exact capacity, and
    // the no-in-place invariant before any native allocation or recording.
    for (i, &slot) in value_slots.iter().enumerate() {
        if slots[slot].0 != shapes[input_count + i].elements()? {
            return Err(bad("native range color size mismatch"));
        }
        for (j, &other) in value_slots.iter().enumerate().skip(i + 1) {
            if slot == other && last[input_count + i] >= j {
                return Err(bad("native range color lifetime overlap"));
            }
        }
    }
    Ok((value_slots, slots.into_iter().map(|s| s.0).collect()))
}
fn get_expr(id: usize, index: &str) -> String {
    format!("t.p{id}.data[{index}]")
}
fn store_expr(id: usize, index: &str, value: &str) -> String {
    format!("write_value(t.p{id},{index},{value});")
}
fn source(
    node: &ValidatedNode,
    shapes: &[GraphShape],
    local: u32,
    checked: bool,
) -> Result<String> {
    let o = node.output_id;
    let mut body = String::new();
    let invalid = if checked {
        "uintBitsToFloat(2143289344u)"
    } else {
        "0.0"
    };
    match node.op {
        GeneratedOp::Add { left, right }
        | GeneratedOp::Sub { left, right }
        | GeneratedOp::Mul { left, right } => {
            let op = match node.op {
                GeneratedOp::Add { .. } => "+",
                GeneratedOp::Sub { .. } => "-",
                _ => "*",
            };
            body.push_str(&store_expr(
                o,
                "i",
                &format!("{}{}{}", get_expr(left, "i"), op, get_expr(right, "i")),
            ));
        }
        GeneratedOp::Neg { input } => {
            body.push_str(&store_expr(o, "i", &format!("-{}", get_expr(input, "i"))))
        }
        GeneratedOp::Silu { input } => {
            body.push_str(&format!("float x={};", get_expr(input, "i")));
            body.push_str(&store_expr(o, "i", "x/(1.0+exp(-x))"));
        }
        GeneratedOp::Relu { input } => body.push_str(&store_expr(
            o,
            "i",
            &format!("max({},0.0)", get_expr(input, "i")),
        )),
        GeneratedOp::Scale { input, value } => body.push_str(&store_expr(
            o,
            "i",
            &format!(
                "{}*uintBitsToFloat({}u)",
                get_expr(input, "i"),
                value.to_bits()
            ),
        )),
        GeneratedOp::BiasAdd { input, bias } => body.push_str(&store_expr(
            o,
            "i",
            &format!(
                "{}+{}",
                get_expr(input, "i"),
                get_expr(bias, &format!("i%{}u", node.shape.columns))
            ),
        )),
        GeneratedOp::Matmul { left, right } => {
            let k = shapes[left].columns;
            let n = node.shape.columns;
            body.push_str(&format!("uint row=i/{n}u,col=i%{n}u; precise float sum=0.0; for(uint p=0u;p<{k}u;++p){{precise float product={}*{};sum+=product;}}",get_expr(left,&format!("row*{k}u+p")),get_expr(right,&format!("p*{n}u+col"))));
            body.push_str(&store_expr(o, "i", "sum"));
        }
        GeneratedOp::Embed { table, token } => {
            let a = shapes[table];
            body.push_str(&format!(
                "uint token=floatBitsToUint({}); float result={invalid};if(token<{}u){{result={};}}",
                get_expr(token, "0"),
                a.rows,
                get_expr(table, &format!("token*{}u+i", a.columns))
            ));
            body.push_str(&store_expr(o, "i", "result"));
        }
        GeneratedOp::RopeStep {
            input,
            cos,
            signed_sin,
            position,
            split_half,
        } => {
            let c = shapes[cos];
            let hd = c.columns;
            let swap = if split_half {
                format!("((j+{}u)%{hd}u)", hd / 2)
            } else {
                "(j^1u)".into()
            };
            body.push_str(&format!("uint p=floatBitsToUint({});uint j=i%{hd}u, base=i-j;float result={invalid};if(p<{}u){{precise float a={}*{};precise float b={}*{};result=a+b;}}",get_expr(position,"0"),c.rows,get_expr(input,"i"),get_expr(cos,&format!("p*{hd}u+j")),get_expr(input,&format!("base+{swap}")),get_expr(signed_sin,&format!("p*{hd}u+j"))));
            body.push_str(&store_expr(o, "i", "result"));
        }
        GeneratedOp::KvAppend {
            previous,
            row,
            position,
        } => {
            let a = shapes[previous];
            let c = a.columns;
            // Distinct output allocation, actual full-capacity COW update.
            body.push_str(&format!("uint p=floatBitsToUint({});uint r=i/{c}u;float result={};if(p<{}u&&r==p){{result={};}}",get_expr(position,"0"),get_expr(previous,"i"),a.rows,get_expr(row,&format!("i%{c}u"))));
            if checked {
                body.push_str(&format!("if(p>={}u){{result={invalid};}}", a.rows));
            }
            body.push_str(&store_expr(o, "i", "result"));
        }
        GeneratedOp::GqaStep {
            query,
            key,
            value,
            position,
            head_dim,
        } => {
            let k = shapes[key];
            let q = shapes[query];
            let hd = head_dim;
            let groups = q.columns / k.columns;
            let kw = k.columns;
            let dot=format!("precise float score=0.0;for(uint d=0u;d<{hd}u;++d){{precise float x={}*{};score+=x;}}score*=inversesqrt(float({hd}u));",get_expr(query,&format!("qh*{hd}u+d")),get_expr(key,&format!("p*{kw}u+kh*{hd}u+d")));
            body.push_str(&format!("uint valid_count=floatBitsToUint({});float result={invalid};if(valid_count<{}u){{valid_count+=1u;uint qh=i/{hd}u;uint kh=qh/{groups}u;uint j=i%{hd}u;float m=-3.402823466e38;for(uint p=0u;p<valid_count;++p){{{dot}m=max(m,score);}}precise float total=0.0;precise float accum=0.0;for(uint p=0u;p<valid_count;++p){{{dot}float w=exp(score-m);total+=w;precise float z=w*{};accum+=z;}}result=accum/total;}}",get_expr(position,"0"),k.rows,get_expr(value,&format!("p*{kw}u+kh*{hd}u+j"))));
            body.push_str(&store_expr(o, "i", "result"));
        }
        GeneratedOp::SumRows { input } => {
            let c = shapes[input].columns;
            body.push_str(&format!(
                "precise float sum=0.0;for(uint j=0u;j<{c}u;++j){{sum+={};}}",
                get_expr(input, &format!("i*{c}u+j"))
            ));
            body.push_str(&store_expr(o, "i", "sum"));
        }
        GeneratedOp::SoftmaxRows { input } => {
            let c = node.shape.columns;
            let x = get_expr(input, &format!("i*{c}u+j"));
            body.push_str(&format!("float m={}; for(uint j=1u;j<{c}u;++j){{m=max(m,{x});}} precise float sum=0.0;for(uint j=0u;j<{c}u;++j){{sum+=exp({x}-m);}} for(uint j=0u;j<{c}u;++j){{{} }}",get_expr(input,&format!("i*{c}u")),store_expr(o,&format!("i*{c}u+j"),&format!("exp({x}-m)/sum"))));
        }
        GeneratedOp::RmsNorm {
            input,
            weight,
            epsilon,
        } => {
            let c = node.shape.columns;
            let x = get_expr(input, &format!("i*{c}u+j"));
            body.push_str(&format!("precise float sum=0.0;for(uint j=0u;j<{c}u;++j){{precise float v={x};precise float q=v*v;sum+=q;}} float inv=inversesqrt(sum/float({c}u)+uintBitsToFloat({}u));for(uint j=0u;j<{c}u;++j){{{} }}",epsilon.to_bits(),store_expr(o,&format!("i*{c}u+j"),&format!("{x}*inv*{}",get_expr(weight,"j")))));
        }
    }
    let n = node.dispatch_words;
    let table_fields = (0..shapes.len())
        .map(|i| format!("V p{i};"))
        .collect::<String>();
    let flag_type = if checked {
        "layout(buffer_reference,std430,buffer_reference_align=4) buffer Flags { uint status; };"
    } else {
        ""
    };
    let flag_field = if checked { "Flags flag;" } else { "" };
    let check = if checked {
        "if(isnan(emitted_value)||isinf(emitted_value))atomicOr(t.flag.status,1u);"
    } else {
        ""
    };
    Ok(format!("#version 460\n#extension GL_EXT_buffer_reference : require\nlayout(local_size_x={local},local_size_y=1,local_size_z=1) in;\nlayout(buffer_reference,std430,buffer_reference_align=4) buffer V {{ float data[]; }};\n{flag_type}\nlayout(set=0,binding=0,std430) readonly buffer Table {{ {table_fields} {flag_field} }} t;\n#define write_value(destination,index,value) {{float emitted_value=(value); destination.data[index]=emitted_value;{check}}}\nvoid main() {{ uint i=gl_GlobalInvocationID.x;if(i>={n}u)return;{body} }}\n"))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GeneratedCompilerStats {
    pub generated_sources: u64,
    pub compiler_processes: u64,
    pub disk_hits: u64,
    pub in_memory_hits: u64,
    pub created_pipelines: u64,
    pub evictions: u64,
    pub actual_compiler_wall_ns: u64,
    pub actual_disk_load_wall_ns: u64,
    pub actual_pipeline_create_wall_ns: u64,
    pub verified_artifact_bytes: u64,
}
struct CompilerTemp(PathBuf);
impl Drop for CompilerTemp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn temporary(parent: &Path) -> Result<CompilerTemp> {
    for _ in 0..16 {
        let id = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(".aixr-generate-{}-{id}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(CompilerTemp(path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io_error(e)),
        }
    }
    Err(shader_error("temporary directory collision"))
}
/// Serialize no-clobber publication and budget admission across processes.
/// A crash while holding this short-lived lock leaves an explicit stale-lock
/// error; the trusted cache-directory owner can remove that lock only after
/// ensuring no writer is active. No file is silently deleted to free space.
struct PublicationLock(PathBuf);
impl Drop for PublicationLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
impl PublicationLock {
    fn take(dir: &Path) -> Result<Self> {
        let lock = dir.join(".aixr-generated-publication.lock");
        for _ in 0..100 {
            match OpenOptions::new().create_new(true).write(true).open(&lock) {
                Ok(mut file) => {
                    let guard = Self(lock);
                    writeln!(file, "{}", std::process::id()).map_err(io_error)?;
                    return Ok(guard);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    std::thread::sleep(Duration::from_millis(10))
                }
                Err(e) => return Err(io_error(e)),
            }
        }
        Err(shader_error("cache publication lock busy or stale"))
    }
}
fn enforce_disk_budget(dir: &Path, additional: usize, limits: GeneratedLimits) -> Result<()> {
    let mut count = 0usize;
    let mut bytes = 0u64;
    for (scanned, entry) in fs::read_dir(dir).map_err(io_error)?.enumerate() {
        if scanned
            >= limits
                .max_disk_artifacts
                .saturating_mul(2)
                .saturating_add(64)
        {
            return Err(shader_error("cache directory scan bound"));
        }
        let entry = entry.map_err(io_error)?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if let Some(prefix) = name.strip_suffix(".spv.cache") {
            if prefix.len() != 64 || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(shader_error("invalid cache artifact name"));
            }
            let meta = entry.metadata().map_err(io_error)?;
            if !meta.is_file() || entry.file_type().map_err(io_error)?.is_symlink() {
                return Err(shader_error("invalid cache artifact type"));
            }
            count = count.checked_add(1).ok_or(Error::Overflow)?;
            bytes = bytes.checked_add(meta.len()).ok_or(Error::Overflow)?;
        }
    }
    if count >= limits.max_disk_artifacts
        || bytes
            .checked_add(additional as u64)
            .ok_or(Error::Overflow)?
            > limits.max_disk_bytes
    {
        return Err(shader_error("persistent cache budget exhausted"));
    }
    Ok(())
}
fn bounded_read(path: &Path, max: usize) -> Result<Vec<u8>> {
    let file = File::open(path).map_err(io_error)?;
    if file.metadata().map_err(io_error)?.len() > max as u64 {
        return Err(shader_error("file exceeds size limit"));
    }
    let mut bytes = Vec::new();
    file.take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() > max {
        return Err(shader_error("file exceeds size limit"));
    }
    Ok(bytes)
}
fn compiler_digest(path: &Path) -> Result<[u8; 32]> {
    let mut f = File::open(path).map_err(io_error)?;
    if f.metadata().map_err(io_error)?.len() > MAX_COMPILER {
        return Err(shader_error("compiler exceeds identity cap"));
    }
    let mut hash = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let size = f.read(&mut buf).map_err(io_error)?;
        if size == 0 {
            break;
        }
        total += size as u64;
        if total > MAX_COMPILER {
            return Err(shader_error("compiler exceeds identity cap"));
        }
        hash.update(&buf[..size]);
    }
    Ok(hash.finalize().into())
}
fn validate_spv(bytes: &[u8]) -> Result<()> {
    if bytes.len() < 20
        || bytes.len() > MAX_SPV
        || !bytes.len().is_multiple_of(4)
        || bytes[..4] != 0x07230203u32.to_le_bytes()
        || u32::from_le_bytes(bytes[4..8].try_into().unwrap()) > 0x00010300
    {
        return Err(shader_error("invalid SPIR-V wire"));
    }
    let words: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    if words[3] == 0 || words[3] > 262144 || words[4] != 0 {
        return Err(shader_error("invalid SPIR-V bound/schema"));
    }
    let mut at = 5usize;
    let mut shader = false;
    let mut physical = false;
    let mut entry = false;
    let mut memory = false;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || n > words.len() - at {
            return Err(shader_error("truncated SPIR-V instruction"));
        }
        let op = words[at] & 0xffff;
        match op {
            17 => {
                // OpCapability
                if n != 2 {
                    return Err(shader_error("malformed capability"));
                }
                match words[at + 1] {
                    1 => shader = true,
                    5347 => physical = true,
                    _ => return Err(shader_error("unexpected generated shader capability")),
                }
            }
            10 => {
                // OpExtension
                let encoded = words[at + 1..at + n]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>();
                if encoded.split(|&v| v == 0).next() != Some(b"SPV_KHR_physical_storage_buffer") {
                    return Err(shader_error("unexpected generated shader extension"));
                }
            }
            14 => {
                // OpMemoryModel
                if memory || n != 3 || words[at + 1] != 5348 || words[at + 2] != 1 {
                    return Err(shader_error("unexpected memory model"));
                }
                memory = true;
            }
            15 => {
                // OpEntryPoint
                if entry
                    || n < 5
                    || words[at + 1] != 5
                    || words[at + 3] != u32::from_le_bytes(*b"main")
                    || words[at + 4] != 0
                {
                    return Err(shader_error("unexpected native entry point"));
                }
                entry = true;
            }
            _ => {}
        }
        at += n;
    }
    if !shader || !physical || !entry || !memory {
        return Err(shader_error(
            "required generated SPIR-V declarations missing",
        ));
    }
    Ok(())
}
fn elapsed_ns(start: std::time::Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}
fn encode_spv(key: [u8; 32], bytes: &[u8]) -> Result<Vec<u8>> {
    validate_spv(bytes)?;
    let mut result = Vec::with_capacity(80 + bytes.len());
    result.extend(CACHE_MAGIC);
    result.extend(key);
    result.extend((bytes.len() as u64).to_le_bytes());
    result.extend(digest(bytes));
    result.extend(bytes);
    Ok(result)
}
fn decode_spv(key: [u8; 32], wire: &[u8]) -> Result<Vec<u8>> {
    if wire.len() < 80
        || &wire[..8] != CACHE_MAGIC
        || wire[8..40] != key
        || u64::from_le_bytes(wire[40..48].try_into().unwrap()) != ((wire.len() - 80) as u64)
        || wire[48..80] != digest(&wire[80..])
    {
        return Err(shader_error(
            "artifact identity, length or checksum mismatch",
        ));
    }
    validate_spv(&wire[80..])?;
    Ok(wire[80..].to_vec())
}

/// Device-scoped generated pipeline executor. The compiler and cache
/// directory must be trusted by the application, never an untrusted model.
pub struct GeneratedCompiler {
    backend: VulkanBackend,
    compiler: PathBuf,
    compiler_key: [u8; 32],
    driver_cache_uuid: [u8; 16],
    cache_directory: PathBuf,
    limits: GeneratedLimits,
    pipelines: std::collections::VecDeque<([u8; 32], Arc<Pipeline>)>,
    stats: GeneratedCompilerStats,
}
impl GeneratedCompiler {
    pub fn new(
        backend: &VulkanBackend,
        compiler: &Path,
        cache_directory: &Path,
        limits: GeneratedLimits,
    ) -> Result<Self> {
        backend.check_health()?;
        if !backend.ctx.buffer_address_extension {
            return Err(Error::Unsupported(
                "generated graph requires buffer device address".into(),
            ));
        }
        limits.validate(backend)?;
        let compiler = fs::canonicalize(compiler).map_err(io_error)?;
        let compiler_key = compiler_digest(&compiler)?;
        let driver_cache_uuid = unsafe {
            backend
                .ctx
                .instance
                .as_ref()
                .ok_or_else(|| shader_error("missing Vulkan instance"))?
                .instance
                .get_physical_device_properties(backend.ctx.physical)
        }
        .pipeline_cache_uuid;
        fs::create_dir_all(cache_directory).map_err(io_error)?;
        let cache_directory = fs::canonicalize(cache_directory).map_err(io_error)?;
        Ok(Self {
            backend: backend.clone(),
            compiler,
            compiler_key,
            driver_cache_uuid,
            cache_directory,
            limits,
            pipelines: Default::default(),
            stats: Default::default(),
        })
    }
    pub fn backend(&self) -> &VulkanBackend {
        &self.backend
    }
    pub fn stats(&self) -> GeneratedCompilerStats {
        self.stats
    }
    pub fn clear_resident_pipelines(&mut self) {
        self.pipelines.clear();
    }
    fn key(&self, source: &str) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(ABI);
        hash.update(digest(include_bytes!("generated_graph.rs")));
        hash.update(std::env::consts::OS.as_bytes());
        hash.update([0]);
        hash.update(std::env::consts::ARCH.as_bytes());
        hash.update([0]);
        hash.update(self.driver_cache_uuid);
        hash.update(self.compiler_key);
        let d = self.backend.info();
        hash.update(d.uuid);
        for n in [
            d.vendor_id,
            d.device_id,
            d.driver_version,
            d.api_version,
            self.limits.local_size,
        ] {
            hash.update(n.to_le_bytes());
        }
        hash.update(source.as_bytes());
        hash.finalize().into()
    }
    fn compile_file(&mut self, source: &str, key: [u8; 32]) -> Result<Vec<u8>> {
        let path = self
            .cache_directory
            .join(format!("{}.spv.cache", hex(&key)));
        if path.exists() {
            let started = std::time::Instant::now();
            let data = bounded_read(&path, MAX_SPV + 80)?;
            let bytes = decode_spv(key, &data)?;
            self.stats.disk_hits = self.stats.disk_hits.saturating_add(1);
            self.stats.actual_disk_load_wall_ns = self
                .stats
                .actual_disk_load_wall_ns
                .saturating_add(elapsed_ns(started));
            self.stats.verified_artifact_bytes = self
                .stats
                .verified_artifact_bytes
                .saturating_add(bytes.len() as u64);
            return Ok(bytes);
        }
        // The compiler executable is checked again immediately before
        // invocation to detect replacement. This is not a sandbox for an
        // attacker-controlled executable or shared cache directory.
        if compiler_digest(&self.compiler)? != self.compiler_key {
            return Err(shader_error("compiler executable changed"));
        }
        let temp = temporary(&self.cache_directory)?;
        let input = temp.0.join("kernel.comp");
        let output = temp.0.join("kernel.spv");
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&input)
            .map_err(io_error)?;
        file.write_all(source.as_bytes()).map_err(io_error)?;
        drop(file);
        self.stats.compiler_processes = self.stats.compiler_processes.saturating_add(1);
        let started = std::time::Instant::now();
        let log_path = temp.0.join("compiler.log");
        let log = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&log_path)
            .map_err(io_error)?;
        let err_log = log.try_clone().map_err(io_error)?;
        let status = Command::new(&self.compiler)
            .args(["-V", "--target-env", "vulkan1.1", "-S", "comp", "-o"])
            .arg(&output)
            .arg(&input)
            .stdout(log)
            .stderr(err_log)
            .status()
            .map_err(io_error)?;
        self.stats.actual_compiler_wall_ns = self
            .stats
            .actual_compiler_wall_ns
            .saturating_add(elapsed_ns(started));
        if !status.success() {
            let detail = bounded_read(&log_path, 8192)
                .ok()
                .map(|s| String::from_utf8_lossy(&s).into_owned())
                .unwrap_or_else(|| "diagnostic exceeded limit".into());
            return Err(shader_error(&format!("native compiler failed: {detail}")));
        }
        let bytes = bounded_read(&output, MAX_SPV)?;
        let artifact = encode_spv(key, &bytes)?;
        // Compile outside the lock, then atomically admit the actual
        // artifact bytes under the cross-process directory budget.
        let _publication = PublicationLock::take(&self.cache_directory)?;
        if path.exists() {
            let winner = decode_spv(key, &bounded_read(&path, MAX_SPV + 80)?)?;
            if winner != bytes {
                return Err(shader_error("concurrent artifact mismatch"));
            }
        } else {
            enforce_disk_budget(&self.cache_directory, artifact.len(), self.limits)?;
            crate::pipeline_cache::write_new(&path, &artifact)?;
        }
        self.stats.verified_artifact_bytes = self
            .stats
            .verified_artifact_bytes
            .saturating_add(bytes.len() as u64);
        Ok(bytes)
    }
    fn pipeline(&mut self, source: &str) -> Result<Arc<Pipeline>> {
        self.stats.generated_sources = self.stats.generated_sources.saturating_add(1);
        let key = self.key(source);
        if let Some(index) = self.pipelines.iter().position(|(k, _)| *k == key) {
            let entry = self.pipelines.remove(index).unwrap();
            let result = entry.1.clone();
            self.pipelines.push_back(entry);
            self.stats.in_memory_hits = self.stats.in_memory_hits.saturating_add(1);
            return Ok(result);
        }
        let bytes = self.compile_file(source, key)?;
        let started = std::time::Instant::now();
        let p = Arc::new(Pipeline::new_generated(
            self.backend.ctx.clone(),
            &bytes,
            1,
        )?);
        self.stats.actual_pipeline_create_wall_ns = self
            .stats
            .actual_pipeline_create_wall_ns
            .saturating_add(elapsed_ns(started));
        self.stats.created_pipelines = self.stats.created_pipelines.saturating_add(1);
        if self.pipelines.len() == self.limits.max_cached_pipelines {
            self.pipelines.pop_front();
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        self.pipelines.push_back((key, p.clone()));
        Ok(p)
    }
    pub fn prepare(&mut self, graph: &GeneratedGraph) -> Result<RecordedGraph> {
        self.prepare_mode(graph, false)
    }
    /// Native finite-output guard for every generated stage, including
    /// values whose physical slots will later be overwritten. One scalar
    /// is read after completion; failure publishes no output handles.
    pub fn prepare_checked(&mut self, graph: &GeneratedGraph) -> Result<RecordedGraph> {
        self.prepare_mode(graph, true)
    }
    fn prepare_mode(&mut self, graph: &GeneratedGraph, checked: bool) -> Result<RecordedGraph> {
        let mut graph = graph.validate(self.limits, &self.backend)?;
        let extra = if checked { 12 } else { 0 }; // 8-byte address and native 4-byte flag
        graph.live_bytes = graph.live_bytes.checked_add(extra).ok_or(Error::Overflow)?;
        graph.uncolored_bytes = graph
            .uncolored_bytes
            .checked_add(extra)
            .ok_or(Error::Overflow)?;
        if graph.live_bytes > self.limits.max_live_payload_bytes {
            return Err(bad("checked graph resource bound"));
        }
        let table_words = graph
            .shapes
            .len()
            .checked_add(usize::from(checked))
            .and_then(|v| v.checked_mul(2))
            .ok_or(Error::Overflow)?;
        let table = self.backend.empty_or_output(table_words)?;
        let status = if checked {
            Some(self.backend.empty_addressable(1)?)
        } else {
            None
        };
        let mut passes = Vec::with_capacity(graph.nodes.len());
        for node in &graph.nodes {
            let src = source(node, &graph.shapes, self.limits.local_size, checked)?;
            let pipeline = self.pipeline(&src)?;
            let desc = pipeline.descriptors(&[&table.allocation])?;
            let groups = [
                groups_for(
                    u32::try_from(node.dispatch_words).map_err(|_| Error::Overflow)?,
                    self.limits.local_size,
                ),
                1,
                1,
            ];
            passes.push((pipeline, desc, groups));
        }
        let ctx = &self.backend.ctx;
        let native = ctx.record_reusable(|cmd| unsafe {
            if let Some(flag) = &status {
                ctx.device
                    .cmd_fill_buffer(cmd, flag.buffer.allocation.buffer, 0, 4, 0);
            }
            let initial = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &initial,
                &[],
                &[],
            );
            for (pipeline, desc, groups) in &passes {
                ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.pipeline,
                );
                ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.layout,
                    0,
                    &[desc.set],
                    &[],
                );
                ctx.device
                    .cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_READ,
                    )];
                ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
            }
        })?;
        let stats = RecordedGraphStats {
            recordings: 1,
            dispatches_per_replay: passes.len() as u64,
            declared_live_payload_bytes: graph.live_bytes,
            uncolored_payload_bytes: graph.uncolored_bytes,
            native_slot_count: graph.slot_elements.len() as u64,
            reused_intermediate_values: (graph.nodes.len() - graph.slot_elements.len()) as u64,
            declared_scalar_terms: graph.scalar_terms,
            ..Default::default()
        };
        Ok(RecordedGraph {
            native,
            _passes: passes,
            table,
            status,
            backend: self.backend.clone(),
            graph,
            stats,
        })
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RecordedGraphStats {
    pub recordings: u64,
    pub replays: u64,
    pub dispatches_per_replay: u64,
    /// No host/device staging of payload in replay; cache updates are separately counted.
    pub payload_copy_bytes: u64,
    pub native_cache_update_bytes: u64,
    pub validation_readback_bytes: u64,
    pub rejected_nonfinite_replays: u64,
    pub address_table_bytes: u64,
    pub declared_live_payload_bytes: u64,
    pub uncolored_payload_bytes: u64,
    pub native_slot_count: u64,
    pub reused_intermediate_values: u64,
    pub declared_scalar_terms: u64,
}
pub struct RecordedGraph {
    // Drop reusable command before descriptor/pipeline backing.
    native: NativeRecording,
    _passes: Vec<(Arc<Pipeline>, Descriptors, [u32; 3])>,
    table: GpuBuffer,
    status: Option<AddressableBuffer>,
    backend: VulkanBackend,
    graph: ValidatedGraph,
    stats: RecordedGraphStats,
}
impl RecordedGraph {
    pub fn stats(&self) -> RecordedGraphStats {
        self.stats
    }
    pub fn output_shapes(&self) -> Vec<GraphShape> {
        self.graph
            .outputs
            .iter()
            .map(|&i| self.graph.shapes[i])
            .collect()
    }
    pub fn execute(&mut self, inputs: &[&AddressableBuffer]) -> Result<Vec<AddressableBuffer>> {
        if inputs.len() != self.graph.input_count {
            return Err(bad("recorded graph input arity"));
        }
        for (input, shape) in inputs.iter().zip(&self.graph.shapes) {
            self.backend.check(&input.buffer)?;
            if input.len() != shape.elements()? {
                return Err(bad("recorded graph input shape"));
            }
        }
        let mut values = Vec::with_capacity(self.graph.slot_elements.len());
        for &elements in &self.graph.slot_elements {
            values.push(Some(self.backend.empty_addressable(elements)?));
        }
        let mut words =
            Vec::with_capacity((self.graph.shapes.len() + usize::from(self.status.is_some())) * 2);
        for input in inputs
            .iter()
            .copied()
            .chain(
                self.graph
                    .value_slots
                    .iter()
                    .map(|&i| values[i].as_ref().unwrap()),
            )
            .chain(self.status.iter())
        {
            let address = input.address.to_ne_bytes();
            words.push(f32::from_bits(u32::from_ne_bytes(
                address[..4].try_into().unwrap(),
            )));
            words.push(f32::from_bits(u32::from_ne_bytes(
                address[4..].try_into().unwrap(),
            )));
        }
        self.backend.upload_values(&self.table, &words)?;
        let duration = self.native.replay()?;
        self.backend.stats.completed(duration);
        add_counter(
            &self.backend.stats.dispatches,
            self.stats.dispatches_per_replay,
        );
        self.stats.replays = self.stats.replays.saturating_add(1);
        self.stats.native_cache_update_bytes = self
            .stats
            .native_cache_update_bytes
            .saturating_add(self.graph.native_cache_update_bytes);
        self.stats.address_table_bytes = self
            .stats
            .address_table_bytes
            .saturating_add((words.len() * 4) as u64);
        if let Some(status) = &self.status {
            let flag = self.backend.download_addressable(status)?;
            add_counter(&self.backend.stats.validation_download_bytes, 4);
            self.stats.validation_readback_bytes =
                self.stats.validation_readback_bytes.saturating_add(4);
            if flag[0].to_bits() != 0 {
                self.stats.rejected_nonfinite_replays =
                    self.stats.rejected_nonfinite_replays.saturating_add(1);
                return Err(Error::NonFinite {
                    operation: "generated recorded graph",
                });
            }
        }
        Ok(self
            .graph
            .outputs
            .iter()
            .map(|&i| {
                values[self.graph.value_slots[i - self.graph.input_count]]
                    .take()
                    .unwrap()
            })
            .collect())
    }
}
