//! Optional lane-isolated checked execution. The source graph and ordinary
//! native fail-fast dispatch are unchanged. A batch plan admits every lane
//! and branch before executing; only the selected branches are evaluated.
//! Unlike the vectorized fast path this mode deliberately invokes native
//! operations on each lane, allowing a failed lane to yield an error value.
use super::*;
use crate::{Input, ValueInfo};
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub enum Region {
    Graph(Graph),
    If {
        id: String,
        predicate: String,
        yes: Box<Region>,
        no: Box<Region>,
    },
}
#[derive(Clone, Debug)]
pub struct BatchLimits {
    pub graph: Limits,
    pub max_lanes: usize,
    pub max_regions: usize,
    pub max_depth: usize,
    pub max_total_work: u64,
    pub max_total_bytes: usize,
}
impl Default for BatchLimits {
    fn default() -> Self {
        Self {
            graph: Limits::default(),
            max_lanes: 1024,
            max_regions: 128,
            max_depth: 16,
            max_total_work: 1_000_000_000,
            max_total_bytes: 512 << 20,
        }
    }
}
#[derive(Clone, Debug)]
pub struct BatchSpec {
    pub lanes: usize,
    /// Source external IDs mapped to an axis of the supplied batch tensor,
    /// or None for an unmapped input shared with every lane.
    pub axes: BTreeMap<String, Option<usize>>,
    /// Functional NaN checks are opt-in. Checked native errors always become
    /// error values, even when IEEE floating NaNs and infinities are allowed.
    pub check_nan: bool,
    pub check_float_division: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    DivideByZero,
    NaN,
    OutOfBounds,
    Overflow,
    NonFinite,
    Native,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneError {
    pub lane: usize,
    pub source: String,
    pub branch_path: Vec<(String, bool)>,
    pub kind: ErrorKind,
    pub detail: String,
}
#[derive(Debug)]
pub enum LaneValue {
    Output(TensorSet),
    Error(LaneError),
}
#[derive(Debug)]
pub struct BatchReport {
    pub lanes: Vec<LaneValue>,
    pub completed_nodes: usize,
    pub attempted_nodes: usize,
    pub branch_visits: BTreeMap<(String, bool), usize>,
}
#[derive(Debug)]
enum PlanNode {
    Graph(ValidatedGraph),
    If {
        id: String,
        predicate: String,
        yes: Box<PlanNode>,
        no: Box<PlanNode>,
    },
}
#[derive(Debug)]
pub struct BatchPlan {
    root: PlanNode,
    inputs: BTreeMap<String, ValueInfo>,
    spec: BatchSpec,
    limits: BatchLimits,
}
type Signature = BTreeMap<String, ValueInfo>;
fn signature_inputs(g: &ValidatedGraph) -> Signature {
    g.graph
        .inputs
        .iter()
        .filter(|i| i.constant.is_none())
        .map(|i| (i.id.clone(), g.values[&i.id].clone()))
        .collect()
}
fn signature_outputs(g: &ValidatedGraph) -> Signature {
    g.graph
        .outputs
        .iter()
        .map(|i| (i.clone(), g.values[i].clone()))
        .collect()
}
struct Build {
    remaining: usize,
    branches: BTreeSet<String>,
}
impl Build {
    fn lower(
        &mut self,
        r: &Region,
        l: &BatchLimits,
        depth: usize,
    ) -> Result<(PlanNode, Signature, Signature, u64, usize)> {
        if depth > l.max_depth || self.remaining == 0 {
            return Err(bad("functional region limit"));
        }
        self.remaining -= 1;
        match r {
            Region::Graph(g) => {
                let v = crate::validate(g, &l.graph)?;
                let i = signature_inputs(&v);
                let o = signature_outputs(&v);
                let w = v.estimated_scalar_work();
                let b = v.total_logical_bytes();
                Ok((PlanNode::Graph(v), i, o, w, b))
            }
            Region::If {
                id,
                predicate,
                yes,
                no,
            } => {
                if id.is_empty()
                    || id.len() > l.graph.max_id_bytes
                    || !self.branches.insert(id.clone())
                {
                    return Err(bad("functional branch ID"));
                }
                let (a, ai, ao, aw, ab) = self.lower(yes, l, depth + 1)?;
                let (b, bi, bo, bw, bb) = self.lower(no, l, depth + 1)?;
                if ai != bi || ao != bo {
                    return Err(bad("functional branch signature mismatch"));
                }
                let p = ai
                    .get(predicate)
                    .ok_or_else(|| bad("missing branch predicate"))?;
                if p.dtype != DType::Bool || !p.shape.is_empty() {
                    return Err(bad("branch predicate must be scalar bool"));
                }
                Ok((
                    PlanNode::If {
                        id: id.clone(),
                        predicate: predicate.clone(),
                        yes: Box::new(a),
                        no: Box::new(b),
                    },
                    ai,
                    ao,
                    aw.max(bw)
                        .checked_add(1)
                        .ok_or_else(|| bad("functional work overflow"))?,
                    ab.max(bb),
                ))
            }
        }
    }
}
pub fn compile(region: &Region, spec: BatchSpec, limits: BatchLimits) -> Result<BatchPlan> {
    if spec.lanes > limits.max_lanes {
        return Err(bad("functional lane limit"));
    }
    let (root, inputs, _outputs, work, bytes) = Build {
        remaining: limits.max_regions,
        branches: BTreeSet::new(),
    }
    .lower(region, &limits, 0)?;
    if spec.axes.len() != inputs.len() || inputs.keys().any(|id| !spec.axes.contains_key(id)) {
        return Err(bad("functional axes signature"));
    }
    for (id, v) in &inputs {
        if let Some(a) = spec.axes[id] {
            if a > v.shape.len() || v.shape.len() >= limits.graph.max_rank {
                return Err(bad("functional axis limit"));
            }
        }
    }
    if work
        .checked_mul(spec.lanes as u64)
        .ok_or_else(|| bad("functional work overflow"))?
        > limits.max_total_work
        || bytes
            .checked_mul(spec.lanes)
            .ok_or_else(|| bad("functional byte overflow"))?
            > limits.max_total_bytes
    {
        return Err(bad("functional aggregate admission"));
    }
    Ok(BatchPlan {
        root,
        inputs,
        spec,
        limits,
    })
}
fn pick_data(data: &Data, indices: &[usize]) -> Data {
    macro_rules! pick {
        ($v:ident,$vty:ident) => {
            Data::$vty(indices.iter().map(|&i| $v[i]).collect())
        };
    }
    match data {
        Data::F32(v) => pick!(v, F32),
        Data::F64(v) => pick!(v, F64),
        Data::I32(v) => pick!(v, I32),
        Data::I64(v) => pick!(v, I64),
        Data::U8(v) => pick!(v, U8),
        Data::Bool(v) => pick!(v, Bool),
    }
}
fn classify(op: &Op, detail: &str) -> ErrorKind {
    let s = detail.to_ascii_lowercase();
    // Errors emitted at a prevalidated native kernel boundary. Preserve every
    // native detail and use Native for a future/unclassified error.
    if s.contains("division by zero") || s.contains("remainder by zero") {
        ErrorKind::DivideByZero
    } else if s.starts_with("bounds error:")
        || s.contains("index")
            && (s.contains("bound")
                || s.contains("negative")
                || s.contains("range")
                || s.contains("representable"))
    {
        ErrorKind::OutOfBounds
    } else if s.contains("overflow") {
        ErrorKind::Overflow
    } else if s.contains("nonfinite")
        || s.contains("non-finite")
        || matches!(op, Op::FloatAssertFinite)
    {
        ErrorKind::NonFinite
    } else {
        ErrorKind::Native
    }
}
fn any_float(v: &Value, test: impl Fn(f64) -> bool) -> Result<bool> {
    match v {
        Value::Float(x) => Ok(x.to_vec_f64()?.into_iter().any(test)),
        _ => Ok(false),
    }
}
impl BatchPlan {
    pub fn execute(&self, external: &TensorSet) -> Result<BatchReport> {
        // Validate all supplied tensors before starting any lane (including
        // batches of length zero). No partial report on malformed admission.
        if external.len() != self.inputs.len() {
            return Err(bad("functional external count"));
        }
        for (id, v) in &self.inputs {
            let x = external
                .get(id)
                .ok_or_else(|| bad("functional external missing"))?;
            let mut expected = v.shape.clone();
            if let Some(a) = self.spec.axes[id] {
                expected.insert(a, self.spec.lanes);
            }
            let meta = crate::native_value_info(expected.clone(), v.dtype, &self.limits.graph)?;
            if x.shape != expected {
                return Err(bad("functional external shape"));
            }
            crate::validate::data_valid(&x.data, &meta)?;
        }
        let mut report = BatchReport {
            lanes: Vec::with_capacity(self.spec.lanes),
            attempted_nodes: 0,
            completed_nodes: 0,
            branch_visits: BTreeMap::new(),
        };
        for lane in 0..self.spec.lanes {
            let mut inputs = TensorSet::new();
            for (id, v) in &self.inputs {
                let x = &external[id];
                let data = match self.spec.axes[id] {
                    None => x.data.clone(),
                    Some(axis) => {
                        let suffix = v.shape[axis..].iter().try_fold(1usize, |a, b| {
                            a.checked_mul(*b)
                                .ok_or_else(|| bad("functional suffix overflow"))
                        })?;
                        let mut indices = Vec::with_capacity(v.elements);
                        if v.elements > 0 {
                            for i in 0..v.elements {
                                let p = i / suffix;
                                let q = i % suffix;
                                let mapped = (p * self.spec.lanes + lane) * suffix + q;
                                indices.push(mapped);
                            }
                        }
                        pick_data(&x.data, &indices)
                    }
                };
                inputs.insert(
                    id.clone(),
                    Literal {
                        shape: v.shape.clone(),
                        data,
                    },
                );
            }
            let value = self.run(&self.root, &inputs, lane, &mut Vec::new(), &mut report)?;
            report.lanes.push(value);
        }
        Ok(report)
    }
    fn run(
        &self,
        node: &PlanNode,
        inputs: &TensorSet,
        lane: usize,
        path: &mut Vec<(String, bool)>,
        report: &mut BatchReport,
    ) -> Result<LaneValue> {
        match node {
            PlanNode::If {
                id,
                predicate,
                yes,
                no,
            } => {
                let Data::Bool(bits) = &inputs[predicate].data else {
                    return Err(bad("compiled predicate dtype"));
                };
                let selected = bits[0];
                *report
                    .branch_visits
                    .entry((id.clone(), selected))
                    .or_default() += 1;
                path.push((id.clone(), selected));
                let result = self.run(if selected { yes } else { no }, inputs, lane, path, report);
                path.pop();
                result
            }
            PlanNode::Graph(g) => {
                let err = |source: &str, kind, detail: String| {
                    LaneValue::Error(LaneError {
                        lane,
                        source: source.into(),
                        branch_path: path.clone(),
                        kind,
                        detail,
                    })
                };
                let mut values = BTreeMap::new();
                for Input {
                    id,
                    shape,
                    constant,
                    ..
                } in &g.graph.inputs
                {
                    let value =
                        Value::read(shape, constant.as_ref().unwrap_or_else(|| &inputs[id].data))?;
                    if self.spec.check_nan && any_float(&value, f64::is_nan)? {
                        return Ok(err(id, ErrorKind::NaN, "NaN input".into()));
                    }
                    values.insert(id.clone(), value);
                }
                for &i in &g.order {
                    let n = &g.graph.nodes[i];
                    let args: Vec<_> = n.inputs.iter().map(|id| &values[id]).collect();
                    report.attempted_nodes += 1;
                    if self.spec.check_float_division
                        && g.values[&n.id].elements > 0
                        && matches!(n.op, Op::FloatBinary { op: Binary::Div })
                        && any_float(args[1], |v| v == 0.)?
                    {
                        return Ok(err(
                            &n.id,
                            ErrorKind::DivideByZero,
                            "floating denominator zero".into(),
                        ));
                    }
                    let out = match dispatch(&n.op, &args) {
                        Ok(v) => v,
                        Err(e) => {
                            let detail = e.to_string();
                            return Ok(err(&n.id, classify(&n.op, &detail), detail));
                        }
                    };
                    let meta = &g.values[&n.id];
                    if out.shape() != meta.shape || out.dtype() != meta.dtype {
                        return Err(bad("functional native result metadata"));
                    }
                    if self.spec.check_nan && any_float(&out, f64::is_nan)? {
                        return Ok(err(&n.id, ErrorKind::NaN, "native result NaN".into()));
                    }
                    report.completed_nodes += 1;
                    values.insert(n.id.clone(), out);
                }
                let outputs = g
                    .graph
                    .outputs
                    .iter()
                    .map(|id| Ok((id.clone(), values[id].literal()?)))
                    .collect::<Result<TensorSet>>()?;
                Ok(LaneValue::Output(outputs))
            }
        }
    }
}
