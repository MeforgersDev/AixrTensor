//! Bounded differentiable tuple-carry scan and loop regions. All actual
//! floating computations use the same native graph-to-Tape lowering as static
//! training. Every iteration shares one tape, so reverse propagation crosses
//! carry boundaries and shared parameters naturally; no detached per-step
//! numerical gradients or finite-difference implementation.
//!
//! Region predicates and iteration termination are discrete control decisions.
//! Gradients are pathwise for the executed branches/iterations. There is no
//! derivative of the discrete predicate or trip count at a boundary.
use super::*;
use aixr_graph::schema::Input;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScanRegion {
    Graph {
        graph: Graph,
    },
    If {
        id: String,
        predicate: PredicateGraph,
        yes: Box<ScanRegion>,
        no: Box<ScanRegion>,
    },
}

/// A native primal-only subgraph with exactly one declared scalar output
/// containing numerical 0 or 1. Other scalar values are not truthy.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredicateGraph {
    pub graph: Graph,
    pub output: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CarryBinding {
    pub input: String,
    pub body_output: String,
    pub result: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScanInput {
    pub input: String,
    pub axis: usize,
    #[serde(default)]
    pub reverse: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScanOutput {
    pub body_output: String,
    pub result: String,
    pub axis: usize,
    #[serde(default)]
    pub reverse: bool,
}

/// External body inputs not named in carries or scanned_inputs are shared
/// across all iterations. The termination predicate sees selected body
/// outputs by their declared names, after the iteration's yields.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScanSpec {
    pub body: ScanRegion,
    pub carries: Vec<CarryBinding>,
    #[serde(default)]
    pub scanned_inputs: Vec<ScanInput>,
    #[serde(default)]
    pub scanned_outputs: Vec<ScanOutput>,
    #[serde(default)]
    pub continue_if: Option<PredicateGraph>,
}

#[derive(Debug, Clone)]
pub struct ScanLimits {
    pub training: Limits,
    pub max_iterations: usize,
    pub max_regions: usize,
    pub max_region_depth: usize,
    /// Conservative invocation-total logical elements, including all
    /// iteration-local graph values and output stacking; not allocator bytes.
    pub max_total_logical_elements: usize,
}
impl Default for ScanLimits {
    fn default() -> Self {
        Self {
            training: Limits::default(),
            max_iterations: 1024,
            max_regions: 128,
            max_region_depth: 16,
            max_total_logical_elements: 16_777_216,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Cost {
    nodes: usize,
    elements: usize,
    work: u64,
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn work(n: usize) -> Result<u64> {
    u64::try_from(n).map_err(|_| Error::Overflow)
}
impl Cost {
    fn add(self, b: Self) -> Result<Self> {
        Ok(Self {
            nodes: add(self.nodes, b.nodes)?,
            elements: add(self.elements, b.elements)?,
            work: self.work.checked_add(b.work).ok_or(Error::Overflow)?,
        })
    }
    fn repeat(self, n: usize) -> Result<Self> {
        Ok(Self {
            nodes: mul(self.nodes, n)?,
            elements: mul(self.elements, n)?,
            work: self.work.checked_mul(work(n)?).ok_or(Error::Overflow)?,
        })
    }
    fn worst(self, b: Self) -> Self {
        Self {
            nodes: self.nodes.max(b.nodes),
            elements: self.elements.max(b.elements),
            work: self.work.max(b.work),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Ty {
    shape: Vec<usize>,
    dtype: FloatType,
}
type Signature = BTreeMap<String, Ty>;
impl Ty {
    fn elements(&self, l: &Limits) -> Result<usize> {
        Ok(aixr_graph::validate::shape_elements(&self.shape, &l.graph)?)
    }
    fn agrees(&self, t: &Tensor) -> bool {
        t.shape() == self.shape && t.dtype() == self.dtype.core()
    }
}
fn input_sig(graph: &Graph) -> Signature {
    graph
        .inputs
        .iter()
        .filter(|i| i.data.is_none())
        .map(|i| {
            (
                i.id.clone(),
                Ty {
                    shape: i.shape.clone(),
                    dtype: i.dtype,
                },
            )
        })
        .collect()
}
fn output_sig(graph: &Graph, v: &ValidatedGraph) -> Signature {
    graph
        .outputs
        .iter()
        .map(|id| {
            let t = &v.values[id];
            (
                id.clone(),
                Ty {
                    shape: t.shape.clone(),
                    dtype: t.dtype,
                },
            )
        })
        .collect()
}
fn validate_constant(input: &Input) -> Result<()> {
    if input
        .data
        .as_ref()
        .is_some_and(|d| d.iter().any(|n| !input.dtype.round(n.value()).is_finite()))
    {
        return Err(Error::NonFinite(input.id.clone()));
    }
    Ok(())
}

#[derive(Debug)]
struct Leaf {
    graph: Graph,
    validation: ValidatedGraph,
    expansion: Expansion,
}
impl Leaf {
    fn compile(graph: Graph, l: &Limits) -> Result<(Self, Signature, Signature, Cost)> {
        let validation = validate(&graph, &l.graph)?;
        for input in &graph.inputs {
            validate_constant(input)?;
        }
        for &i in &validation.node_order {
            lowering::admit(&graph.nodes[i], &validation)?;
        }
        let expansion = advanced::plan(&graph, &validation, l)?;
        let inputs = input_sig(&graph);
        let outputs = output_sig(&graph, &validation);
        let boundary = inputs
            .values()
            .try_fold(0usize, |n, t| add(n, t.elements(l)?))?;
        let elements = add(
            add(
                validation.total_logical_elements,
                expansion.logical_elements,
            )?,
            boundary,
        )?;
        let cost = Cost {
            // External values may be non-contiguous carried views; a checked
            // materialization adds at most one node for each external input.
            nodes: add(expansion.tape_nodes, inputs.len())?,
            elements,
            work: validation
                .estimated_scalar_work
                .checked_add(work(elements)?)
                .ok_or(Error::Overflow)?,
        };
        Ok((
            Self {
                graph,
                validation,
                expansion,
            },
            inputs,
            outputs,
            cost,
        ))
    }

    fn evaluate(
        &self,
        tape: &mut Tape,
        external: &BTreeMap<String, Var>,
        l: &Limits,
    ) -> Result<BTreeMap<String, Var>> {
        let start = tape.len();
        let mut vars = BTreeMap::new();
        for input in &self.graph.inputs {
            let v = if let Some(data) = &input.data {
                let t = from_data(&TensorData {
                    shape: input.shape.clone(),
                    dtype: input.dtype,
                    data: data.clone(),
                })?;
                tape.constant(t)?
            } else {
                let v = external
                    .get(&input.id)
                    .ok_or_else(|| invalid("missing scan body external"))?;
                let value = tape.value(v)?;
                if value.shape() != input.shape || value.dtype() != input.dtype.core() {
                    return Err(invalid("scan body external metadata changed"));
                }
                if value.is_contiguous() {
                    v.clone()
                } else {
                    tape.contiguous(v)?
                }
            };
            vars.insert(input.id.clone(), v);
        }
        for &i in &self.validation.node_order {
            let n = &self.graph.nodes[i];
            let args = n
                .inputs
                .iter()
                .map(|id| vars[id].clone())
                .collect::<Vec<_>>();
            let v = lowering::lower(tape, n, &args, &self.validation, l)?;
            if tape.len() - start > add(self.expansion.tape_nodes, external.len())? {
                return Err(Error::Limit("scan body expanded tape estimate exceeded"));
            }
            let value = tape.value(&v)?;
            let expected = &self.validation.values[&n.id];
            if value.shape() != expected.shape
                || value.dtype() != expected.dtype.core()
                || value.numel() != expected.elements
                || value.is_contiguous() != expected.contiguous
            {
                return Err(invalid(format!(
                    "scan body lowered metadata mismatch {}",
                    n.id
                )));
            }
            finite(value, &n.id)?;
            vars.insert(n.id.clone(), v);
        }
        self.graph
            .outputs
            .iter()
            .map(|id| Ok((id.clone(), vars[id].clone())))
            .collect()
    }
}

#[derive(Debug)]
struct Predicate {
    graph: Graph,
    output: String,
    inputs: Signature,
    cost: Cost,
}
impl Predicate {
    fn compile(spec: PredicateGraph, source: &Signature, l: &Limits) -> Result<Self> {
        let validation = validate(&spec.graph, &l.graph)?;
        for input in &spec.graph.inputs {
            validate_constant(input)?;
        }
        if spec.graph.outputs.as_slice() != [spec.output.as_str()] {
            return Err(invalid("predicate must declare exactly its scalar output"));
        }
        let output = &validation.values[&spec.output];
        if !output.shape.is_empty() {
            return Err(invalid("predicate must be scalar"));
        }
        let inputs = input_sig(&spec.graph);
        for (id, ty) in &inputs {
            if source.get(id) != Some(ty) {
                return Err(invalid(format!("predicate input signature mismatch {id}")));
            }
        }
        let transfer_elements = inputs
            .values()
            .try_fold(0usize, |n, t| add(n, t.elements(l)?))?;
        let elements = add(validation.total_logical_elements, transfer_elements)?;
        let cost = Cost {
            nodes: 0,
            elements,
            work: validation
                .estimated_scalar_work
                .checked_add(work(elements)?)
                .ok_or(Error::Overflow)?,
        };
        Ok(Self {
            graph: spec.graph,
            output: spec.output,
            inputs,
            cost,
        })
    }

    fn evaluate(&self, tape: &Tape, vars: &BTreeMap<String, Var>, l: &Limits) -> Result<bool> {
        let inputs = self
            .inputs
            .keys()
            .map(|id| {
                let v = vars
                    .get(id)
                    .ok_or_else(|| invalid("missing predicate input"))?;
                Ok((id.clone(), to_data(tape.value(v)?)?))
            })
            .collect::<Result<TensorSet>>()?;
        // Predicates are intentionally native primal values, not discarded
        // approximations to a differentiable op. Only 0/1 controls a branch.
        let output = aixr_graph::execute(&self.graph, &inputs, &l.graph)?;
        let v = output.outputs[&self.output].data[0].value();
        match v {
            0. => Ok(false),
            1. => Ok(true),
            _ => Err(invalid("predicate must return numerical zero or one")),
        }
    }
}

#[derive(Debug)]
enum RegionPlan {
    Graph(Box<Leaf>),
    If {
        id: String,
        predicate: Box<Predicate>,
        yes: Box<RegionPlan>,
        no: Box<RegionPlan>,
    },
}
struct Builder {
    remaining: usize,
    ids: BTreeSet<String>,
}
impl Builder {
    fn compile(
        &mut self,
        r: ScanRegion,
        l: &ScanLimits,
        depth: usize,
    ) -> Result<(RegionPlan, Signature, Signature, Cost)> {
        if depth > l.max_region_depth || self.remaining == 0 {
            return Err(Error::Limit("scan region count or depth"));
        }
        self.remaining -= 1;
        match r {
            ScanRegion::Graph { graph } => {
                let (leaf, inputs, outputs, cost) = Leaf::compile(graph, &l.training)?;
                Ok((RegionPlan::Graph(Box::new(leaf)), inputs, outputs, cost))
            }
            ScanRegion::If {
                id,
                predicate,
                yes,
                no,
            } => {
                if !aixr_graph::validate::valid_id(&id) || !self.ids.insert(id.clone()) {
                    return Err(invalid("invalid or duplicate scan branch ID"));
                }
                let (yes, yi, yo, ycost) = self.compile(*yes, l, depth + 1)?;
                let (no, ni, no_sig, ncost) = self.compile(*no, l, depth + 1)?;
                if yi != ni || yo != no_sig {
                    return Err(invalid("scan branch input/output signature mismatch"));
                }
                let predicate = Predicate::compile(predicate, &yi, &l.training)?;
                let cost = predicate.cost.add(ycost.worst(ncost))?;
                Ok((
                    RegionPlan::If {
                        id,
                        predicate: Box::new(predicate),
                        yes: Box::new(yes),
                        no: Box::new(no),
                    },
                    yi,
                    yo,
                    cost,
                ))
            }
        }
    }
}
impl RegionPlan {
    fn evaluate(
        &self,
        tape: &mut Tape,
        inputs: &BTreeMap<String, Var>,
        stats: &mut ScanStatistics,
        l: &Limits,
    ) -> Result<BTreeMap<String, Var>> {
        match self {
            Self::Graph(leaf) => leaf.evaluate(tape, inputs, l),
            Self::If {
                id,
                predicate,
                yes,
                no,
            } => {
                let choose = predicate.evaluate(tape, inputs, l)?;
                stats.predicate_checks = add(stats.predicate_checks, 1)?;
                let count = stats.branch_visits.entry((id.clone(), choose)).or_default();
                *count = add(*count, 1)?;
                if choose {
                    yes.evaluate(tape, inputs, stats, l)
                } else {
                    no.evaluate(tape, inputs, stats, l)
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ScanStatistics {
    pub planned_iterations: usize,
    pub executed_iterations: usize,
    pub early_stopped: bool,
    pub predicate_checks: usize,
    pub branch_visits: BTreeMap<(String, bool), usize>,
    pub admitted_logical_elements: usize,
    pub admitted_tape_nodes: usize,
    pub forward_equivalent_work: u64,
    pub tape_nodes: usize,
}

#[derive(Debug)]
pub struct ScanPlan {
    body: RegionPlan,
    inputs: Signature,
    outputs: Signature,
    carries: Vec<CarryBinding>,
    scanned_inputs: Vec<ScanInput>,
    scanned_outputs: Vec<ScanOutput>,
    continue_if: Option<Predicate>,
    trainable: BTreeSet<String>,
    limits: ScanLimits,
    step: Cost,
}
impl ScanPlan {
    pub fn compile(spec: ScanSpec, trainable: &[String], limits: ScanLimits) -> Result<Self> {
        let ScanSpec {
            body,
            carries,
            scanned_inputs,
            scanned_outputs,
            continue_if,
        } = spec;
        if carries.is_empty() && scanned_outputs.is_empty() {
            return Err(invalid("scan must return a carry or scan value"));
        }
        if add(carries.len(), scanned_outputs.len())? > limits.training.graph.max_outputs {
            return Err(Error::Limit("scan results"));
        }
        let (body, inputs, outputs, mut step) = Builder {
            remaining: limits.max_regions,
            ids: BTreeSet::new(),
        }
        .compile(body, &limits, 0)?;
        let mut bound = BTreeSet::new();
        let mut result_ids = BTreeSet::new();
        for c in &carries {
            if !bound.insert(c.input.clone()) {
                return Err(invalid("duplicate carry input"));
            }
            let i = inputs
                .get(&c.input)
                .ok_or_else(|| invalid("unknown carry input"))?;
            if outputs.get(&c.body_output) != Some(i) {
                return Err(invalid("carry signature must be invariant"));
            }
            if !aixr_graph::validate::valid_id(&c.result) || !result_ids.insert(c.result.clone()) {
                return Err(invalid("invalid or duplicate carry result ID"));
            }
        }
        for s in &scanned_inputs {
            if !bound.insert(s.input.clone()) {
                return Err(invalid("duplicate scan or carry input"));
            }
            let ty = inputs
                .get(&s.input)
                .ok_or_else(|| invalid("unknown scanned input"))?;
            if s.axis > ty.shape.len() || ty.shape.len() >= limits.training.graph.max_rank {
                return Err(invalid("scan input axis or rank out of bounds"));
            }
            // Slice, optional contiguous materialization, reshape.
            let n = mul(ty.elements(&limits.training)?, 3)?;
            step = step.add(Cost {
                nodes: 3,
                elements: n,
                work: work(n)?,
            })?;
        }
        for s in &scanned_outputs {
            let ty = outputs
                .get(&s.body_output)
                .ok_or_else(|| invalid("unknown scanned output"))?;
            if s.axis > ty.shape.len() || ty.shape.len() >= limits.training.graph.max_rank {
                return Err(invalid("scan output axis or rank out of bounds"));
            }
            if !aixr_graph::validate::valid_id(&s.result) || !result_ids.insert(s.result.clone()) {
                return Err(invalid("invalid or duplicate scan result ID"));
            }
            // Stack copies one logical output per executed iteration.
            let n = ty.elements(&limits.training)?;
            step = step.add(Cost {
                nodes: 0,
                elements: n,
                work: work(n)?,
            })?;
        }
        let continue_if = continue_if
            .map(|p| Predicate::compile(p, &outputs, &limits.training))
            .transpose()?;
        if let Some(p) = &continue_if {
            step = step.add(p.cost)?;
        }
        let mut tracked = BTreeSet::new();
        for id in trainable {
            if !inputs.contains_key(id) || !tracked.insert(id.clone()) {
                return Err(invalid("unknown or duplicate scan trainable input"));
            }
        }
        if tracked.is_empty() {
            return Err(invalid("no trainable scan inputs"));
        }
        if limits.training.max_reverse_passes == 0 {
            return Err(Error::Limit("scan reverse passes"));
        }
        Ok(Self {
            body,
            inputs,
            outputs,
            carries,
            scanned_inputs,
            scanned_outputs,
            continue_if,
            trainable: tracked,
            limits,
            step,
        })
    }

    /// Validate all invocation metadata and worst-case costs before creating
    /// any native forward tensors. With scan inputs the common axis extent is
    /// the maximum trip count. A loop without sequence inputs requires an
    /// explicit finite trip bound and may optionally stop after a predicate.
    fn admit(&self, feeds: &TensorSet, trip_count: Option<usize>) -> Result<(usize, Cost)> {
        let l = &self.limits.training;
        if feeds.len() != self.inputs.len() {
            return Err(invalid("scan external input signature"));
        }
        let mut steps = None;
        let mut total = 0usize;
        let mut trainable = 0usize;
        for (id, ty) in &self.inputs {
            let value = feeds
                .get(id)
                .ok_or_else(|| invalid("missing scan external input"))?;
            if value.dtype != ty.dtype {
                return Err(invalid("scan input dtype mismatch"));
            }
            if let Some(s) = self.scanned_inputs.iter().find(|s| &s.input == id) {
                if value.shape.len() != ty.shape.len() + 1 {
                    return Err(invalid("scanned input rank mismatch"));
                }
                let mut shape = value.shape.clone();
                let n = shape.remove(s.axis);
                if shape != ty.shape || steps.is_some_and(|prior| prior != n) {
                    return Err(invalid("scanned input extent or slice shape mismatch"));
                }
                steps = Some(n);
            } else if value.shape != ty.shape {
                return Err(invalid("scan carry/shared shape mismatch"));
            }
            aixr_graph::validate::validate_tensor_data(value, &l.graph)?;
            if value
                .data
                .iter()
                .any(|v| !value.dtype.round(v.value()).is_finite())
            {
                return Err(Error::NonFinite(id.clone()));
            }
            total = add(total, value.data.len())?;
            if self.trainable.contains(id) {
                trainable = add(trainable, value.data.len())?;
            }
        }
        if trainable > l.max_trainable_elements {
            return Err(Error::Limit("scan trainable elements"));
        }
        let steps = match (steps, trip_count) {
            (Some(n), None) => n,
            (Some(n), Some(m)) if n == m => n,
            (Some(_), Some(_)) => {
                return Err(invalid("trip count disagrees with scan axis extent"));
            }
            (None, Some(n)) => n,
            (None, None) => {
                return Err(invalid(
                    "loop without scan inputs requires explicit trip count",
                ));
            }
        };
        if steps > self.limits.max_iterations {
            return Err(Error::Limit("scan iterations"));
        }
        for s in &self.scanned_outputs {
            let ty = &self.outputs[&s.body_output];
            let mut shape = ty.shape.clone();
            shape.insert(s.axis, steps);
            aixr_graph::validate::shape_elements(&shape, &l.graph)?;
        }
        let outer = Cost {
            nodes: add(feeds.len(), self.scanned_outputs.len())?,
            elements: total,
            work: work(total)?,
        };
        let cost = outer.add(self.step.repeat(steps)?)?;
        if cost.nodes > l.max_expanded_tape_nodes {
            return Err(Error::Limit("scan aggregate tape nodes"));
        }
        if cost.elements > self.limits.max_total_logical_elements {
            return Err(Error::Limit("scan aggregate elements"));
        }
        if cost.work > l.max_training_work {
            return Err(Error::Limit("scan aggregate work"));
        }
        Ok((steps, cost))
    }

    pub fn forward(
        &self,
        feeds: &TensorSet,
        trip_count: Option<usize>,
        initial_continue: bool,
    ) -> Result<ScanForward<'_>> {
        let (steps, cost) = self.admit(feeds, trip_count)?;
        let l = &self.limits.training;
        let mut tape = Tape::new();
        let mut input_vars = BTreeMap::new();
        for (id, value) in feeds {
            input_vars.insert(
                id.clone(),
                tape.leaf(from_data(value)?, self.trainable.contains(id))?,
            );
        }
        let mut carry = self
            .carries
            .iter()
            .map(|c| (c.input.clone(), input_vars[&c.input].clone()))
            .collect::<BTreeMap<_, _>>();
        let mut stacked: Vec<Vec<Var>> = (0..self.scanned_outputs.len())
            .map(|_| reserve(steps))
            .collect::<Result<_>>()?;
        let mut stats = ScanStatistics {
            planned_iterations: steps,
            admitted_logical_elements: cost.elements,
            admitted_tape_nodes: cost.nodes,
            forward_equivalent_work: cost.work,
            ..ScanStatistics::default()
        };
        let mut enabled = initial_continue;
        for i in 0..steps {
            if !enabled {
                break;
            }
            let mut args = input_vars.clone();
            for (id, v) in &carry {
                args.insert(id.clone(), v.clone());
            }
            for s in &self.scanned_inputs {
                let source = &input_vars[&s.input];
                let index = if s.reverse { steps - i - 1 } else { i };
                let slice = tape.slice(source, s.axis, index, index + 1, 1)?;
                let contiguous = if tape.value(&slice)?.is_contiguous() {
                    slice
                } else {
                    tape.contiguous(&slice)?
                };
                let value = tape.reshape(&contiguous, &self.inputs[&s.input].shape)?;
                args.insert(s.input.clone(), value);
            }
            let yields = self.body.evaluate(&mut tape, &args, &mut stats, l)?;
            for c in &self.carries {
                let v = &yields[&c.body_output];
                if !self.inputs[&c.input].agrees(tape.value(v)?) {
                    return Err(invalid("scan invariant carry metadata drift"));
                }
                carry.insert(c.input.clone(), v.clone());
            }
            for (s, values) in self.scanned_outputs.iter().zip(&mut stacked) {
                values.push(yields[&s.body_output].clone());
            }
            stats.executed_iterations += 1;
            if let Some(p) = &self.continue_if {
                enabled = p.evaluate(&tape, &yields, l)?;
                stats.predicate_checks = add(stats.predicate_checks, 1)?;
            }
            if tape.len() > cost.nodes {
                return Err(Error::Limit("scan actual tape nodes exceed admission"));
            }
        }
        let mut results = BTreeMap::new();
        for c in &self.carries {
            results.insert(c.result.clone(), carry[&c.input].clone());
        }
        for (s, mut pieces) in self.scanned_outputs.iter().zip(stacked) {
            if s.reverse {
                pieces.reverse();
            }
            let value = if pieces.is_empty() {
                let ty = &self.outputs[&s.body_output];
                let mut shape = ty.shape.clone();
                shape.insert(s.axis, 0);
                tape.constant(Tensor::zeros(&shape, ty.dtype.core())?)?
            } else {
                tape.stack(&pieces, s.axis)?
            };
            results.insert(s.result.clone(), value);
        }
        if tape.len() > cost.nodes {
            return Err(Error::Limit("scan result tape nodes exceed admission"));
        }
        stats.tape_nodes = tape.len();
        stats.early_stopped = stats.executed_iterations < steps;
        Ok(ScanForward {
            plan: self,
            tape,
            inputs: input_vars,
            results,
            stats,
        })
    }
}

#[derive(Debug)]
pub struct ScanForward<'a> {
    plan: &'a ScanPlan,
    tape: Tape,
    inputs: BTreeMap<String, Var>,
    results: BTreeMap<String, Var>,
    stats: ScanStatistics,
}
impl ScanForward<'_> {
    pub fn statistics(&self) -> &ScanStatistics {
        &self.stats
    }
    fn output_var(&self, id: &str) -> Result<&Var> {
        self.results
            .get(id)
            .ok_or_else(|| invalid("unknown scan result ID"))
    }
    pub fn output(&self, id: &str) -> Result<&Tensor> {
        Ok(self.tape.value(self.output_var(id)?)?)
    }
    pub fn output_data(&self) -> Result<TensorSet> {
        self.results
            .keys()
            .map(|id| Ok((id.clone(), to_data(self.output(id)?)?)))
            .collect()
    }
    pub fn backward(&self, seeds: &[OutputSeed<'_>]) -> Result<GradientReport> {
        let l = &self.plan.limits.training;
        if seeds.is_empty() || seeds.len() > l.max_reverse_passes {
            return Err(Error::Limit("scan reverse passes"));
        }
        let factor = work(seeds.len())?
            .checked_mul(3)
            .and_then(|n| n.checked_add(1))
            .ok_or(Error::Overflow)?;
        if self
            .stats
            .forward_equivalent_work
            .checked_mul(factor)
            .ok_or(Error::Overflow)?
            > l.max_training_work
        {
            return Err(Error::Limit("scan reverse work"));
        }
        let mut seen = BTreeSet::new();
        for seed in seeds {
            if !seen.insert(seed.id) {
                return Err(invalid("duplicate scan result seed"));
            }
            let output = self.output(seed.id)?;
            match seed.seed {
                Some(value) => {
                    if value.shape() != output.shape() || value.dtype() != output.dtype() {
                        return Err(invalid("scan seed shape/dtype mismatch"));
                    }
                    if value.storage_len() > l.graph.max_elements {
                        return Err(Error::Limit("scan seed storage"));
                    }
                    finite(value, "scan seed")?;
                }
                None if !output.shape().is_empty() => {
                    return Err(invalid("implicit scan seed needs scalar output"));
                }
                None => {}
            }
        }
        let mut trainable = self
            .plan
            .trainable
            .iter()
            .map(|id| (id.clone(), None::<Tensor>))
            .collect::<BTreeMap<_, _>>();
        let mut passes = 0;
        for seed in seeds {
            let output = self.output_var(seed.id)?;
            if !self.tape.requires_grad(output)? {
                continue;
            }
            let adj = match seed.seed {
                Some(v) => self.tape.backward_with_seed(output, v)?,
                None => self.tape.backward(output)?,
            };
            passes += 1;
            for (id, slot) in &mut trainable {
                if let Some(v) = adj.get(&self.inputs[id])? {
                    let updated = match slot {
                        Some(prior) => ops::add(prior, v)?,
                        None => v.clone(),
                    };
                    finite(&updated, id)?;
                    *slot = Some(updated);
                }
            }
        }
        Ok(GradientReport {
            trainable,
            reverse_passes: passes,
            tape_nodes: self.tape.len(),
        })
    }
}
