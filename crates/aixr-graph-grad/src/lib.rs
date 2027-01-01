//! Strict static graph lowering into the native reverse-mode tape. Every
//! graph node is admitted before execution. Unsupported operations are
//! errors even when dead or constant; there is no inference-only fallback.
use aixr_autograd::{Tape, Var};
use aixr_core::{DType, Tensor, ops};
use aixr_graph::{
    Graph, ValidatedGraph,
    execute::resolve_inputs,
    schema::{FloatType, Operation, Scalar, TensorData, TensorSet},
    validate,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

mod accumulation;
pub use accumulation::{
    AccumulatedStep, AccumulatingTrainer, AccumulationConfig, AccumulationLimits,
    AccumulationStatistics, BatchSample, BatchSource, DatasetConfig, DatasetLimits, DatasetMetrics,
    DatasetStep, DatasetTrainer, DistributedConfig, DistributedStatistics, DistributedStep,
    GraphOptimizer, InMemorySource, JsonLinesLimits, JsonLinesSource, LearningRateSchedule,
    LossScaleConfig, LossScaleState, ManagedStep, ManagedTrainer, Microbatch, ParameterStorage,
    PrecisionStatistics, TailPolicy, TrainingCancellation, TrainingPolicy,
};
pub use accumulation::{
    CheckpointEntry, CheckpointPolicy, CheckpointRanking, CheckpointVault, GroupAlgorithm,
    GroupSlot, ParameterGroup, WindowConfig, WindowProgress, WindowTrainer,
};
mod advanced;
mod checkpoint;
mod lowering;
mod rematerialize;
mod scan;
pub use accumulation::{HalfAppend, HalfExecutionLimits, HalfStatistics, HalfWindowTrainer};
pub use accumulation::{WindowDatasetProgress, WindowDatasetTrainer, WindowDatasetUpdate};
pub use advanced::Expansion;
pub use rematerialize::{
    OffloadConfig, OffloadStatistics, OffloadedGradients, RecomputeConfig, RecomputeStatistics,
    RecomputedGradients,
};
pub use scan::{
    CarryBinding, PredicateGraph, ScanForward, ScanInput, ScanLimits, ScanOutput, ScanPlan,
    ScanRegion, ScanSpec, ScanStatistics,
};
mod trainer;
pub use trainer::{SgdConfig, Step, Trainer};

#[derive(Debug)]
pub enum Error {
    Graph(aixr_graph::GraphError),
    Core(aixr_core::Error),
    Json(serde_json::Error),
    Io(std::io::Error),
    Collective(aixr_collective::Error),
    Invalid(String),
    Unsupported {
        node: String,
        operation: &'static str,
        reason: &'static str,
    },
    Limit(&'static str),
    NonFinite(String),
    Corrupt(&'static str),
    Overflow,
    Allocation,
    Cancelled,
    ScaledGradientOverflow,
}
impl From<aixr_graph::GraphError> for Error {
    fn from(e: aixr_graph::GraphError) -> Self {
        Self::Graph(e)
    }
}
impl From<aixr_collective::Error> for Error {
    fn from(e: aixr_collective::Error) -> Self {
        Self::Collective(e)
    }
}
impl From<aixr_core::Error> for Error {
    fn from(e: aixr_core::Error) -> Self {
        Self::Core(e)
    }
}
impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(e) => e.fmt(f),
            Self::Core(e) => e.fmt(f),
            Self::Json(e) => e.fmt(f),
            Self::Io(e) => e.fmt(f),
            Self::Collective(e) => e.fmt(f),
            Self::Invalid(s) => write!(f, "graph grad invalid: {s}"),
            Self::Unsupported {
                node,
                operation,
                reason,
            } => write!(f, "graph grad unsupported {node} ({operation}): {reason}"),
            Self::Limit(s) => write!(f, "graph grad limit: {s}"),
            Self::NonFinite(s) => write!(f, "graph grad nonfinite: {s}"),
            Self::Corrupt(s) => write!(f, "graph grad checkpoint corrupt: {s}"),
            Self::Overflow => f.write_str("graph grad size overflow"),
            Self::Allocation => f.write_str("graph grad allocation failed"),
            Self::Cancelled => f.write_str("graph grad training cancelled"),
            Self::ScaledGradientOverflow => {
                f.write_str("scaled training gradient or loss is nonfinite")
            }
        }
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
fn invalid(s: impl Into<String>) -> Error {
    Error::Invalid(s.into())
}
pub(crate) fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    Ok(v)
}
pub(crate) fn finite(t: &Tensor, id: &str) -> Result<()> {
    if t.to_vec_f64()?.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite(id.into()));
    }
    Ok(())
}
pub(crate) fn from_data(v: &TensorData) -> Result<Tensor> {
    let t = match v.dtype {
        FloatType::F32 => {
            Tensor::from_f32(v.data.iter().map(|n| n.value() as f32).collect(), &v.shape)?
        }
        FloatType::F64 => Tensor::from_f64(v.data.iter().map(|n| n.value()).collect(), &v.shape)?,
    };
    Ok(t)
}
pub(crate) fn to_data(t: &Tensor) -> Result<TensorData> {
    Ok(TensorData {
        shape: t.shape().to_vec(),
        dtype: match t.dtype() {
            DType::F32 => FloatType::F32,
            DType::F64 => FloatType::F64,
        },
        data: t
            .to_vec_f64()?
            .into_iter()
            .map(Scalar::from_value)
            .collect(),
    })
}

#[derive(Debug, Clone)]
pub struct Limits {
    pub graph: aixr_graph::Limits,
    pub max_trainable_elements: usize,
    pub max_advanced_elements: usize,
    pub max_expanded_tape_nodes: usize,
    pub max_spatial_groups: usize,
    pub max_attention_batches: usize,
    pub max_reverse_passes: usize,
    /// Forward-equivalent scalar-work estimate, not actual hardware FLOPs.
    pub max_training_work: u64,
    pub max_checkpoint_bytes: usize,
    pub max_steps: u64,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            graph: aixr_graph::Limits::default(),
            max_trainable_elements: 4_194_304,
            max_advanced_elements: 16_777_216,
            max_expanded_tape_nodes: 100_000,
            max_spatial_groups: 4096,
            max_attention_batches: 1024,
            max_reverse_passes: 16,
            max_training_work: 8_000_000_000,
            max_checkpoint_bytes: 64 * 1024 * 1024,
            max_steps: u64::MAX,
        }
    }
}
/// All trainable inputs are explicit external input IDs. Inline constants and
/// nontrainable external feeds do not get parameter slots. Static graph and
/// trainable list are bound to the parameter-only checkpoint.
#[derive(Debug)]
pub struct GraphGrad {
    graph: Graph,
    validated: ValidatedGraph,
    expansion: Expansion,
    trainable: BTreeSet<String>,
    limits: Limits,
    fingerprint: u64,
}
impl GraphGrad {
    pub fn compile(graph: Graph, trainable: &[String], limits: Limits) -> Result<Self> {
        let validated = validate(&graph, &limits.graph)?;
        for input in &graph.inputs {
            if let Some(data) = &input.data
                && data
                    .iter()
                    .any(|v| !input.dtype.round(v.value()).is_finite())
            {
                return Err(Error::NonFinite(input.id.clone()));
            }
        }
        if trainable.is_empty() {
            return Err(invalid("no trainable external inputs"));
        }
        if trainable.len() > limits.graph.max_inputs {
            return Err(Error::Limit("trainable inputs"));
        }
        if limits.max_reverse_passes == 0 {
            return Err(Error::Limit("reverse passes"));
        }
        let mut trainable_set = BTreeSet::new();
        let mut total = 0usize;
        for id in trainable {
            let declaration = graph
                .inputs
                .iter()
                .find(|i| &i.id == id)
                .ok_or_else(|| invalid(format!("unknown trainable input {id}")))?;
            if declaration.data.is_some() {
                return Err(invalid(format!("inline input {id} must remain constant")));
            }
            if !trainable_set.insert(id.clone()) {
                return Err(invalid(format!("duplicate trainable {id}")));
            }
            total = total
                .checked_add(validated.values[id].elements)
                .ok_or(Error::Overflow)?;
            if total > limits.max_trainable_elements {
                return Err(Error::Limit("trainable elements"));
            }
        }
        for &i in &validated.node_order {
            lowering::admit(&graph.nodes[i], &validated)?;
        }
        // Work estimate covers declared graph values as well as operations
        // (important for view-only graphs and graph-input outputs).
        let expansion = advanced::plan(&graph, &validated, &limits)?;
        let plan = Self {
            fingerprint: checkpoint::fingerprint(&graph, &trainable_set, &limits)?,
            graph,
            validated,
            expansion,
            trainable: trainable_set,
            limits,
        };
        plan.check_work(0)?;
        Ok(plan)
    }
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn validation(&self) -> &ValidatedGraph {
        &self.validated
    }
    pub fn expansion(&self) -> Expansion {
        self.expansion
    }
    pub fn trainable_ids(&self) -> impl Iterator<Item = &str> {
        self.trainable.iter().map(String::as_str)
    }
    fn check_work(&self, passes: usize) -> Result<()> {
        if passes > self.limits.max_reverse_passes {
            return Err(Error::Limit("reverse passes"));
        }
        let per = self
            .validated
            .estimated_scalar_work
            .checked_add(
                u64::try_from(self.validated.total_logical_elements)
                    .map_err(|_| Error::Overflow)?,
            )
            .and_then(|v| v.checked_add(u64::try_from(self.expansion.logical_elements).ok()?))
            .ok_or(Error::Overflow)?;
        let factor = u64::try_from(passes)
            .map_err(|_| Error::Overflow)?
            .checked_mul(3)
            .and_then(|x| x.checked_add(1))
            .ok_or(Error::Overflow)?;
        if per.checked_mul(factor).ok_or(Error::Overflow)? > self.limits.max_training_work {
            return Err(Error::Limit("estimated training work"));
        }
        Ok(())
    }
    /// Complete actual native forward and native Tape recording in validated
    /// topological order. Shape/dtype/contiguity checked for every result.
    pub fn forward(&self, external: &TensorSet) -> Result<Forward<'_>> {
        self.check_work(0)?;
        self.validate_feed(external)?;
        let resolved = resolve_inputs(&self.graph, external, &self.limits.graph)?;
        let mut tape = Tape::new();
        let mut vars = BTreeMap::new();
        for (id, value) in resolved {
            let t = from_data(&value)?;
            finite(&t, &id)?;
            let v = tape.leaf(t, self.trainable.contains(&id))?;
            vars.insert(id, v);
        }
        for &i in &self.validated.node_order {
            let n = &self.graph.nodes[i];
            let args = n
                .inputs
                .iter()
                .map(|id| {
                    vars.get(id)
                        .cloned()
                        .ok_or_else(|| invalid("missing lowered operand"))
                })
                .collect::<Result<Vec<_>>>()?;
            let v = lowering::lower(&mut tape, n, &args, &self.validated, &self.limits)?;
            if tape.len() > self.expansion.tape_nodes {
                return Err(Error::Limit("expanded tape estimate exceeded"));
            }
            let t = tape.value(&v)?;
            let expected = &self.validated.values[&n.id];
            if t.shape() != expected.shape
                || t.dtype() != expected.dtype.core()
                || t.numel() != expected.elements
                || t.is_contiguous() != expected.contiguous
            {
                return Err(invalid(format!("lowered metadata mismatch {}", n.id)));
            }
            finite(t, &n.id)?;
            vars.insert(n.id.clone(), v);
        }
        Ok(Forward {
            plan: self,
            tape,
            vars,
        })
    }
    pub(crate) fn validate_feed(&self, external: &TensorSet) -> Result<()> {
        if external.len() > self.limits.graph.max_inputs {
            return Err(Error::Limit("external inputs"));
        }
        for (id, data) in external {
            let input = self
                .graph
                .inputs
                .iter()
                .find(|input| input.id == *id)
                .ok_or_else(|| invalid(format!("undeclared external {id}")))?;
            if input.data.is_some() || input.shape != data.shape || input.dtype != data.dtype {
                return Err(invalid(format!(
                    "external input metadata or inline conflict {id}"
                )));
            }
            aixr_graph::validate::validate_tensor_data(data, &self.limits.graph)?;
            if data
                .data
                .iter()
                .any(|v| !data.dtype.round(v.value()).is_finite())
            {
                return Err(Error::NonFinite(id.clone()));
            }
        }
        Ok(())
    }
    pub(crate) fn validate_parameters(&self, set: &TensorSet) -> Result<()> {
        if set.len() != self.trainable.len() || set.keys().any(|id| !self.trainable.contains(id)) {
            return Err(invalid("checkpoint/initial parameter IDs differ"));
        }
        for (id, data) in set {
            aixr_graph::validate::validate_tensor_data(data, &self.limits.graph)?;
            let expected = &self.validated.values[id];
            if data.shape != expected.shape || data.dtype != expected.dtype {
                return Err(invalid(format!("parameter metadata mismatch {id}")));
            }
            finite(&from_data(data)?, id)?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Forward<'a> {
    plan: &'a GraphGrad,
    tape: Tape,
    vars: BTreeMap<String, Var>,
}
pub struct OutputSeed<'a> {
    pub id: &'a str,
    /// None denotes implicit rank-zero scalar seed 1; otherwise exact shape/dtype.
    pub seed: Option<&'a Tensor>,
}
#[derive(Debug)]
pub struct GradientReport {
    /// None means no path from any seeded output. Connected but zero-valued
    /// gradients are Some(zero) and may still receive optimizer decay.
    pub trainable: BTreeMap<String, Option<Tensor>>,
    pub reverse_passes: usize,
    pub tape_nodes: usize,
}
impl Forward<'_> {
    fn output_var(&self, id: &str) -> Result<&Var> {
        if !self.plan.graph.outputs.iter().any(|name| name == id) {
            return Err(invalid(format!("not a declared output: {id}")));
        }
        self.vars
            .get(id)
            .ok_or_else(|| invalid("missing lowered output"))
    }
    pub fn output(&self, id: &str) -> Result<&Tensor> {
        Ok(self.tape.value(self.output_var(id)?)?)
    }
    pub fn output_data(&self) -> Result<TensorSet> {
        self.plan
            .graph
            .outputs
            .iter()
            .map(|id| Ok((id.clone(), to_data(self.output(id)?)?)))
            .collect()
    }
    pub fn backward_scalar(&self, id: &str) -> Result<GradientReport> {
        self.backward(&[OutputSeed { id, seed: None }])
    }
    /// One explicit native reverse sweep per seeded dependent output.
    /// Per-input contributions are accumulated deterministically in seed order.
    /// Duplicate output seeds are rejected to avoid ambiguous objectives.
    pub fn backward(&self, seeds: &[OutputSeed<'_>]) -> Result<GradientReport> {
        if seeds.is_empty() {
            return Err(invalid("no output seeds"));
        }
        self.plan.check_work(seeds.len())?;
        let mut seen = BTreeSet::new();
        for s in seeds {
            if !seen.insert(s.id) {
                return Err(invalid("duplicate output seed"));
            }
            let value = self.output(s.id)?;
            match s.seed {
                None if !value.shape().is_empty() => {
                    return Err(invalid("implicit seed requires scalar output"));
                }
                Some(seed) => {
                    if seed.shape() != value.shape() || seed.dtype() != value.dtype() {
                        return Err(invalid("seed metadata mismatch"));
                    }
                    if seed.storage_len() > self.plan.limits.graph.max_elements {
                        return Err(Error::Limit("seed storage"));
                    }
                    finite(seed, "seed")?;
                }
                None => {}
            }
        }
        let mut result: BTreeMap<String, Option<Tensor>> = self
            .plan
            .trainable
            .iter()
            .map(|id| (id.clone(), None))
            .collect();
        let mut reverse_passes = 0;
        for s in seeds {
            let v = self.output_var(s.id)?;
            if !self.tape.requires_grad(v)? {
                continue;
            }
            let g = match s.seed {
                Some(seed) => self.tape.backward_with_seed(v, seed)?,
                None => self.tape.backward(v)?,
            };
            reverse_passes += 1;
            for (id, slot) in &mut result {
                if let Some(contribution) = g.get(&self.vars[id])? {
                    let t = match slot {
                        Some(old) => ops::add(old, contribution)?,
                        None => contribution.clone(),
                    };
                    finite(&t, id)?;
                    *slot = Some(t);
                }
            }
        }
        Ok(GradientReport {
            trainable: result,
            reverse_passes,
            tape_nodes: self.tape.len(),
        })
    }
}
