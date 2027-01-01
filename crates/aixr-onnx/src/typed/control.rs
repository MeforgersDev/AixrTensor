//! Native CPU region execution for the bounded ONNX If/Loop profile. Control
//! decisions read only canonical Bool/I64 scalars; arithmetic in each stage is
//! the same prevalidated native typed executor. Both branches and loop bodies
//! are statically shape-checked before any arithmetic, even if not taken.
use super::*;
use tg::{BinaryLiteral, BinaryTensorSet, DType, Data, Limits, ValueInfo};
#[derive(Debug, Clone, Copy)]
pub struct RegionLimits {
    pub max_depth: usize,
    pub max_loop_iterations: usize,
    pub max_native_stages: u64,
    pub max_logical_bytes: usize,
    pub max_scalar_work: u64,
}
impl Default for RegionLimits {
    fn default() -> Self {
        Self {
            max_depth: 4,
            max_loop_iterations: 128,
            max_native_stages: 8192,
            max_logical_bytes: 512 * 1024 * 1024,
            max_scalar_work: 1_000_000_000,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct RegionTrace {
    pub native_stages: u64,
    pub native_nodes: u64,
    pub then_branches: u64,
    pub else_branches: u64,
    pub loop_iterations: u64,
    /// Actual native stages skipped by immutable value-number facts.
    pub dominating_expression_reuses: u64,
    pub branch_expression_reuses: u64,
    pub local_expression_reuses: u64,
    pub branch_value_exports: u64,
}
/// Optimizations performed while constructing this region SSA plan. These
/// are compile-time counts, not measured runtime stage reductions; a nested
/// region in an untaken branch can still be validated and analyzed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct RegionOptimizationTrace {
    pub scalar_predicates_folded: u64,
    pub known_if_regions_pruned: u64,
    pub duplicate_scalar_predicates_eliminated: u64,
    pub zero_iteration_loops_eliminated: u64,
}
#[derive(Debug)]
pub struct RegionReport {
    pub outputs: BinaryTensorSet,
    pub trace: RegionTrace,
    pub optimization: RegionOptimizationTrace,
    pub validated_worst_case_stages: u64,
    pub validated_worst_case_scalar_work: u64,
    /// Conservative sum of logical byte admissions across all compiled
    /// stages including worst-case repeats. Not measured physical memory.
    pub validated_worst_case_logical_bytes: usize,
}
pub struct TypedControlModel {
    model: Model,
    limits: Limits,
    region: RegionLimits,
}
pub fn import_control(
    bytes: &[u8],
    limits: &Limits,
    region: RegionLimits,
) -> Result<TypedControlModel> {
    if region.max_depth == 0
        || region.max_depth > 8
        || region.max_loop_iterations > 1_000_000
        || region.max_native_stages == 0
        || region.max_logical_bytes == 0
        || region.max_scalar_work == 0
    {
        return Err(invalid("invalid ONNX region execution limits"));
    }
    let model = typed_proto::model(bytes, limits)?;
    if model.opset != 13 {
        return Err(invalid("control profile requires opset13"));
    }
    let mut budget = 0usize;
    check_nested(&model, 0, &region, &mut budget, limits.max_nodes)?;
    Ok(TypedControlModel {
        model,
        limits: limits.clone(),
        region,
    })
}
pub fn load_control(
    path: &Path,
    limits: &Limits,
    region: RegionLimits,
) -> Result<TypedControlModel> {
    import_control(
        &aixr_graph::io::read_bounded(path, limits.max_file_bytes)?,
        limits,
        region,
    )
}
fn check_nested(
    m: &Model,
    depth: usize,
    l: &RegionLimits,
    total: &mut usize,
    max_nodes: usize,
) -> Result<()> {
    if depth > l.max_depth {
        return Err(invalid("ONNX region nesting limit"));
    }
    *total = add(*total, m.nodes.len())?;
    count(*total, max_nodes, "aggregate regional nodes")?;
    for node in &m.nodes {
        for a in node.attrs.values() {
            if let Attr::Graph(g) = a {
                check_nested(g, depth + 1, l, total, max_nodes)?;
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Cost {
    stages: u64,
    work: u64,
    bytes: usize,
}
fn checked_u64(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| invalid("regional work/stage overflow"))
}
impl Cost {
    fn plus(self, v: Self) -> Result<Self> {
        Ok(Self {
            stages: checked_u64(self.stages, v.stages)?,
            work: checked_u64(self.work, v.work)?,
            bytes: add(self.bytes, v.bytes)?,
        })
    }
    fn repeats(self, n: usize) -> Result<Self> {
        let k = u64::try_from(n).map_err(|_| invalid("region repeat overflow"))?;
        Ok(Self {
            stages: self
                .stages
                .checked_mul(k)
                .ok_or_else(|| invalid("regional repeat stages overflow"))?,
            work: self
                .work
                .checked_mul(k)
                .ok_or_else(|| invalid("regional repeat work overflow"))?,
            bytes: self
                .bytes
                .checked_mul(n)
                .ok_or_else(|| invalid("regional repeat bytes overflow"))?,
        })
    }
    fn check(self, l: &RegionLimits) -> Result<()> {
        if self.stages > l.max_native_stages
            || self.work > l.max_scalar_work
            || self.bytes > l.max_logical_bytes
        {
            return Err(invalid("ONNX regional worst-case work/byte/stage budget"));
        }
        Ok(())
    }
}
type Store = BTreeMap<String, Arc<BinaryLiteral>>;
#[derive(Clone, Default)]
struct Scope {
    meta: BTreeMap<String, ValueInfo>,
    constants: BTreeMap<String, Arc<tg::Literal>>,
}
impl Scope {
    fn info(&self, id: &str) -> Result<&ValueInfo> {
        self.meta
            .get(id)
            .ok_or_else(|| invalid(format!("regional input {id} undefined")))
    }
    fn value(&mut self, id: String, meta: ValueInfo) -> Result<()> {
        if self.meta.insert(id, meta).is_some() {
            return Err(invalid("regional duplicate/shadowed value"));
        }
        Ok(())
    }
    fn constant(&mut self, id: String, lit: tg::Literal, l: &Limits) -> Result<()> {
        let meta = tg::native_value_info(lit.shape.clone(), lit.data.dtype(), l).map_err(err)?;
        self.value(id.clone(), meta)?;
        self.constants.insert(id, Arc::new(lit));
        Ok(())
    }
    fn bool_constant(&self, id: &str) -> Option<bool> {
        let lit = self.constants.get(id)?;
        match &lit.data {
            Data::Bool(v) if lit.shape.is_empty() && v.len() == 1 => Some(v[0]),
            _ => None,
        }
    }
    fn i64_constant(&self, id: &str) -> Option<i64> {
        let lit = self.constants.get(id)?;
        match &lit.data {
            Data::I64(v) if lit.shape.is_empty() && v.len() == 1 => Some(v[0]),
            _ => None,
        }
    }
}
struct Plan {
    scope: Scope,
    inherited_names: BTreeSet<String>,
    own_constants: Store,
    steps: Vec<Step>,
    outputs: Vec<String>,
    cost: Cost,
}
enum Step {
    Native {
        plan: Arc<tg::ValidatedGraph>,
        feeds: Vec<String>,
        output: String,
        memo: Option<PredicateKey>,
    },
    If {
        cond: String,
        then: Box<Plan>,
        otherwise: Box<Plan>,
        output: String,
    },
    KnownIf {
        take_then: bool,
        branch: Box<Plan>,
        output: String,
    },
    Alias {
        source: String,
        output: String,
    },
    Loop {
        trip: String,
        cond: String,
        initial: String,
        body: Box<Plan>,
        body_inputs: [String; 3],
        output: String,
    },
}
fn literal_bytes(lit: &tg::Literal) -> BinaryLiteral {
    let data = match &lit.data {
        Data::F32(v) => v
            .iter()
            .flat_map(|x| (x.value() as f32).to_bits().to_le_bytes())
            .collect(),
        Data::F64(v) => v
            .iter()
            .flat_map(|x| x.value().to_bits().to_le_bytes())
            .collect(),
        Data::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Data::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Data::U8(v) => v.clone(),
        Data::Bool(v) => v.iter().map(|x| u8::from(*x)).collect(),
    };
    BinaryLiteral {
        shape: lit.shape.clone(),
        dtype: lit.data.dtype(),
        bytes: data,
    }
}
fn matches_meta(value: &BinaryLiteral, info: &ValueInfo) -> bool {
    value.shape == info.shape
        && value.dtype == info.dtype
        && value.bytes.len() == info.logical_bytes
}
fn scalar(info: &ValueInfo, dtype: DType) -> Result<()> {
    if info.dtype != dtype || !info.shape.is_empty() {
        return Err(invalid("control scalar dtype/rank mismatch"));
    }
    Ok(())
}
fn graph_attr(n: &mut Node, key: &str) -> Result<Box<Model>> {
    match n.attrs.remove(key) {
        Some(Attr::Graph(m)) => Ok(m),
        _ => Err(invalid(format!("missing or invalid graph attribute {key}"))),
    }
}
fn output_meta(p: &Plan, index: usize) -> Result<ValueInfo> {
    let id = p
        .outputs
        .get(index)
        .ok_or_else(|| invalid("regional output index"))?;
    Ok(p.scope.info(id)?.clone())
}
fn info_cost(meta: &ValueInfo) -> Cost {
    Cost {
        stages: 0,
        work: meta.elements as u64,
        bytes: meta.logical_bytes,
    }
}
struct Optimization {
    enabled: bool,
    trace: RegionOptimizationTrace,
}
type PredicateKey = (String, Vec<String>);
/// Speculation and reuse are limited to immutable, scalar, total Boolean
/// expressions. In particular Div, Gather, casts and user-visible checks
/// are not eligible even when operands are constants. The regional verifier
/// still shape-checks all branches and all source stages before pruning.
fn predicate_key(node: &Node, output: &ValueInfo) -> Option<PredicateKey> {
    (output.shape.is_empty()
        && output.dtype == DType::Bool
        && node.attrs.is_empty()
        && matches!(
            node.op.as_str(),
            "Identity"
                | "Not"
                | "And"
                | "Or"
                | "Xor"
                | "Equal"
                | "Greater"
                | "Less"
                | "GreaterOrEqual"
                | "LessOrEqual"
        ))
    .then(|| (node.op.clone(), node.inputs.clone()))
}
/// A native expression value number is ordered and only available after its
/// original stage has successfully executed. Region facts never move an
/// operation to a new path. Restrict to immutable pure total comparisons,
/// and selected float operations with the identical native operand order.
/// No integer checked arithmetic, Div, Gather, cast, custom op or uncertain
/// domain/effect is eligible even when its operands happen to be valid.
fn memo_key(node: &Node, output: &ValueInfo) -> Option<PredicateKey> {
    predicate_key(node, output).or_else(|| {
        (output.dtype.is_float()
            && node.attrs.is_empty()
            && matches!(
                node.op.as_str(),
                "Identity" | "Neg" | "Abs" | "Add" | "Sub" | "Mul" | "Relu"
            ))
        .then(|| (node.op.clone(), node.inputs.clone()))
    })
}
fn memo_metadata_charge(key: &PredicateKey) -> Result<usize> {
    key.1.iter().try_fold(add(256, key.0.len())?, |sum, id| {
        add(sum, add(64, id.len())?)
    })
}

fn compile(
    m: &Model,
    inherited: &Scope,
    parameters: &[ValueInfo],
    limits: &Limits,
    region: &RegionLimits,
    depth: usize,
    opt: &mut Optimization,
) -> Result<Plan> {
    if depth > region.max_depth || m.inputs.len() != parameters.len() {
        return Err(invalid("regional input arity/depth mismatch"));
    }
    let metadata_bytes = inherited.meta.iter().try_fold(0usize, |sum, (id, info)| {
        add(
            sum,
            add(
                128 + id.len(),
                info.shape
                    .len()
                    .checked_mul(8)
                    .ok_or_else(|| invalid("scope metadata overflow"))?,
            )?,
        )
    })?;
    let initial_cost = Cost {
        bytes: metadata_bytes,
        ..Cost::default()
    };
    initial_cost.check(region)?;
    let mut p = Plan {
        scope: inherited.clone(),
        inherited_names: inherited.meta.keys().cloned().collect(),
        own_constants: BTreeMap::new(),
        steps: vec![],
        outputs: vec![],
        cost: initial_cost,
    };
    let mut bindings = BTreeMap::new();
    // SSA identifiers cannot be redefined; this table is scoped to one
    // region invocation. No sharing across branches or loop iterations.
    let mut predicates = BTreeMap::<PredicateKey, String>::new();
    for (d, meta) in m.inputs.iter().zip(parameters) {
        declare(d, meta, &mut bindings, &BTreeMap::new())?;
        p.scope.value(d.name.clone(), meta.clone())?;
        p.cost = p.cost.plus(info_cost(meta))?;
    }
    for (id, lit) in &m.constants {
        p.scope.constant(id.clone(), lit.clone(), limits)?;
        p.own_constants
            .insert(id.clone(), Arc::new(literal_bytes(lit)));
        p.cost = p.cost.plus(info_cost(p.scope.info(id)?))?;
    }
    for n in &m.nodes {
        if n.outputs.len() != 1 {
            return Err(invalid("control profile requires single-output nodes"));
        }
        if p.scope.meta.contains_key(&n.output) {
            return Err(invalid("duplicate regional output name"));
        }
        match n.op.as_str() {
            "If" => {
                Compiler::arity(n, 1, 1)?;
                scalar(p.scope.info(&n.inputs[0])?, DType::Bool)?;
                let mut n = n.clone();
                let t = graph_attr(&mut n, "then_branch")?;
                let f = graph_attr(&mut n, "else_branch")?;
                if !n.attrs.is_empty()
                    || !t.inputs.is_empty()
                    || !f.inputs.is_empty()
                    || t.outputs.len() != 1
                    || f.outputs.len() != 1
                {
                    return Err(invalid("bounded If requires two single-output lexical capture branches, no extra attrs/inputs"));
                }
                let t = compile(&t, &p.scope, &[], limits, region, depth + 1, opt)?;
                let f = compile(&f, &p.scope, &[], limits, region, depth + 1, opt)?;
                let info = output_meta(&t, 0)?;
                if info != output_meta(&f, 0)? {
                    return Err(invalid("If branch output dtype/shape mismatch"));
                }
                p.cost = p.cost.plus(t.cost)?.plus(f.cost)?.plus(info_cost(&info))?;
                p.scope.value(n.output.clone(), info)?;
                if let Some(take_then) = opt
                    .enabled
                    .then(|| p.scope.bool_constant(&n.inputs[0]))
                    .flatten()
                {
                    let branch = if take_then { t } else { f };
                    // The branch still runs (unless it has no work), even
                    // if it yields a known value. Hidden checked producer
                    // failures must remain observable when selected.
                    if let Some(lit) = branch.scope.constants.get(&branch.outputs[0]) {
                        p.scope.constants.insert(n.output.clone(), lit.clone());
                    }
                    opt.trace.known_if_regions_pruned =
                        checked_u64(opt.trace.known_if_regions_pruned, 1)?;
                    p.steps.push(Step::KnownIf {
                        take_then,
                        branch: Box::new(branch),
                        output: n.output,
                    });
                } else {
                    p.steps.push(Step::If {
                        cond: n.inputs[0].clone(),
                        then: Box::new(t),
                        otherwise: Box::new(f),
                        output: n.output,
                    });
                }
            }
            "Loop" => {
                Compiler::arity(n, 3, 3)?;
                scalar(p.scope.info(&n.inputs[0])?, DType::I64)?;
                scalar(p.scope.info(&n.inputs[1])?, DType::Bool)?;
                let mut n = n.clone();
                let body = graph_attr(&mut n, "body")?;
                let init = p.scope.info(&n.inputs[2])?.clone();
                if !n.attrs.is_empty() || body.inputs.len() != 3 || body.outputs.len() != 2 {
                    return Err(invalid("bounded Loop requires trip count, condition and one invariant-shape carried tensor, no scan outputs"));
                }
                let names: [String; 3] = body
                    .inputs
                    .iter()
                    .map(|d| d.name.clone())
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap();
                let iter = tg::native_value_info(vec![], DType::I64, limits).map_err(err)?;
                let cond = tg::native_value_info(vec![], DType::Bool, limits).map_err(err)?;
                let body = compile(
                    &body,
                    &p.scope,
                    &[iter, cond, init.clone()],
                    limits,
                    region,
                    depth + 1,
                    opt,
                )?;
                scalar(&output_meta(&body, 0)?, DType::Bool)?;
                if output_meta(&body, 1)? != init {
                    return Err(invalid("Loop carried shape/dtype changes"));
                }
                p.cost = p
                    .cost
                    .plus(body.cost.repeats(region.max_loop_iterations)?)?
                    .plus(info_cost(&init))?;
                p.scope.value(n.output.clone(), init)?;
                let static_trip = p
                    .scope
                    .i64_constant(&n.inputs[0])
                    .and_then(|v| usize::try_from(v).ok());
                let no_iterations = static_trip.is_some_and(|v| {
                    v <= region.max_loop_iterations
                        && (v == 0 || p.scope.bool_constant(&n.inputs[1]) == Some(false))
                });
                if opt.enabled && no_iterations {
                    // Preserve compile-time body type checks and conservative
                    // resource admission. Runtime trip validation is only
                    // omitted for a statically known valid nonnegative count.
                    if let Some(lit) = p.scope.constants.get(&n.inputs[2]) {
                        p.scope.constants.insert(n.output.clone(), lit.clone());
                    }
                    opt.trace.zero_iteration_loops_eliminated =
                        checked_u64(opt.trace.zero_iteration_loops_eliminated, 1)?;
                    p.steps.push(Step::Alias {
                        source: n.inputs[2].clone(),
                        output: n.output,
                    });
                } else {
                    p.steps.push(Step::Loop {
                        trip: n.inputs[0].clone(),
                        cond: n.inputs[1].clone(),
                        initial: n.inputs[2].clone(),
                        body: Box::new(body),
                        body_inputs: names,
                        output: n.output,
                    });
                }
            }
            _ => {
                let mut c = Compiler::new(m, limits);
                // Only actual named operands become native stage inputs.
                // Metadata-only constants (including Shape) are admitted
                // through the normal graph constant contract.
                let mut feeds = Vec::new();
                let mut seen = BTreeSet::new();
                for id in n.inputs.iter().filter(|x| !x.is_empty()) {
                    if !seen.insert(id.clone()) {
                        continue;
                    }
                    if let Some(lit) = p.scope.constants.get(id) {
                        c.constant(id.clone(), lit.as_ref().clone())?;
                    } else {
                        let info = p.scope.info(id)?;
                        c.input(id.clone(), info.shape.clone(), info.dtype, None)?;
                        feeds.push(id.clone());
                    }
                }
                c.lower(n.clone())?;
                let meta = c.info(&n.output)?.clone();
                if let Some(lit) = c.constants.get(&n.output) {
                    p.scope.constant(n.output.clone(), lit.clone(), limits)?;
                    p.own_constants
                        .insert(n.output.clone(), Arc::new(literal_bytes(lit)));
                    p.cost = p.cost.plus(info_cost(&meta))?;
                } else {
                    c.graph.outputs = vec![n.output.clone()];
                    let plan = tg::validate(&c.graph, limits).map_err(err)?;
                    p.cost = p.cost.plus(Cost {
                        stages: 1,
                        work: plan.estimated_scalar_work(),
                        bytes: plan
                            .total_logical_bytes()
                            .checked_mul(3)
                            .ok_or_else(|| invalid("regional logical bound overflow"))?,
                    })?;
                    let key = if opt.enabled {
                        predicate_key(n, &meta)
                    } else {
                        None
                    };
                    let memo = if opt.enabled {
                        memo_key(n, &meta)
                    } else {
                        None
                    };
                    if let Some(ref key) = memo {
                        // Conservative metadata allowance for local and
                        // copied/merged fact entries across one region nesting.
                        let bytes = memo_metadata_charge(key)?
                            .checked_mul(region.max_depth + 2)
                            .ok_or_else(|| invalid("regional fact metadata overflow"))?;
                        p.cost = p.cost.plus(Cost {
                            bytes,
                            ..Cost::default()
                        })?;
                    }
                    if let Some(key) = key {
                        if feeds.is_empty() {
                            // Native evaluation of a proven-total scalar
                            // predicate; no speculation of checked data ops.
                            let mut result = tg::execute_binary_validated(
                                &plan,
                                &BinaryTensorSet::new(),
                                limits,
                            )
                            .map_err(err)?;
                            let v = result
                                .remove(&n.output)
                                .ok_or_else(|| invalid("folded predicate missing output"))?;
                            if !matches_meta(&v, &meta) || v.bytes.len() != 1 || v.bytes[0] > 1 {
                                return Err(invalid("folded predicate metadata mismatch"));
                            }
                            let literal = tg::Literal {
                                shape: vec![],
                                data: Data::Bool(vec![v.bytes[0] != 0]),
                            };
                            p.scope.constant(n.output.clone(), literal, limits)?;
                            p.own_constants.insert(n.output.clone(), Arc::new(v));
                            opt.trace.scalar_predicates_folded =
                                checked_u64(opt.trace.scalar_predicates_folded, 1)?;
                        } else if let Some(prior) = predicates.get(&key) {
                            p.scope.value(n.output.clone(), meta)?;
                            p.steps.push(Step::Alias {
                                source: prior.clone(),
                                output: n.output.clone(),
                            });
                            opt.trace.duplicate_scalar_predicates_eliminated =
                                checked_u64(opt.trace.duplicate_scalar_predicates_eliminated, 1)?;
                        } else {
                            p.scope.value(n.output.clone(), meta)?;
                            p.steps.push(Step::Native {
                                plan: Arc::new(plan),
                                feeds,
                                output: n.output.clone(),
                                memo,
                            });
                            predicates.insert(key, n.output.clone());
                        }
                    } else {
                        p.scope.value(n.output.clone(), meta)?;
                        p.steps.push(Step::Native {
                            plan: Arc::new(plan),
                            feeds,
                            output: n.output.clone(),
                            memo,
                        });
                    }
                }
            }
        }
        p.cost.check(region)?;
    }
    let mut names = BTreeSet::new();
    for d in &m.outputs {
        if !names.insert(d.name.clone()) {
            return Err(invalid("duplicate regional output"));
        }
        declare(d, p.scope.info(&d.name)?, &mut bindings, &BTreeMap::new())?;
        p.outputs.push(d.name.clone());
    }
    for d in &m.intermediates {
        declare(d, p.scope.info(&d.name)?, &mut bindings, &BTreeMap::new())?;
    }
    p.cost.check(region)?;
    Ok(p)
}
fn get<'a>(store: &'a Store, id: &str) -> Result<&'a BinaryLiteral> {
    store
        .get(id)
        .map(AsRef::as_ref)
        .ok_or_else(|| invalid("regional result/input unavailable"))
}
fn condition(store: &Store, id: &str) -> Result<bool> {
    let v = get(store, id)?;
    if v.dtype != DType::Bool || !v.shape.is_empty() || v.bytes.len() != 1 || v.bytes[0] > 1 {
        return Err(invalid("invalid regional bool scalar"));
    }
    Ok(v.bytes[0] != 0)
}
fn trip(store: &Store, id: &str, l: &RegionLimits) -> Result<usize> {
    let v = get(store, id)?;
    if v.dtype != DType::I64 || !v.shape.is_empty() || v.bytes.len() != 8 {
        return Err(invalid("invalid regional trip scalar"));
    }
    let n = usize::try_from(i64::from_le_bytes(v.bytes.as_slice().try_into().unwrap()))
        .map_err(|_| invalid("negative/overflow loop trip count"))?;
    if n > l.max_loop_iterations {
        return Err(invalid("loop trip exceeds configured max iterations"));
    }
    Ok(n)
}
fn put(store: &mut Store, id: String, value: Arc<BinaryLiteral>, plan: &Plan) -> Result<()> {
    if !matches_meta(&value, plan.scope.info(&id)?) || store.insert(id, value).is_some() {
        return Err(invalid(
            "regional output metadata or duplicate invariant failure",
        ));
    }
    Ok(())
}
#[derive(Clone, Copy)]
enum FactOrigin {
    Local,
    Dominating,
    Branch,
}
#[derive(Clone)]
struct Fact {
    value: Arc<BinaryLiteral>,
    origin: FactOrigin,
}
type Facts = BTreeMap<PredicateKey, Fact>;
struct RegionOutcome {
    outputs: Store,
    facts: Facts,
}
/// Only value numbers composed entirely of dominating immutable captures
/// cross lexical scopes. Branch-local names (even identical names in sibling
/// branches) and loop-iteration parameters cannot leak.
fn in_scope(plan: &Plan, key: &PredicateKey) -> bool {
    key.1.iter().all(|id| plan.inherited_names.contains(id))
}
fn inherited_facts(plan: &Plan, facts: &Facts) -> Facts {
    facts
        .iter()
        .filter(|(key, _)| in_scope(plan, key))
        .map(|(key, f)| {
            (
                key.clone(),
                Fact {
                    value: f.value.clone(),
                    origin: FactOrigin::Dominating,
                },
            )
        })
        .collect()
}
fn receive_branch_facts(parent: &mut Facts, branch: Facts, trace: &mut RegionTrace) -> Result<()> {
    for (key, fact) in branch {
        if let Some(previous) = parent.get(&key) {
            if previous.value != fact.value {
                return Err(invalid("native immutable expression fact changed"));
            }
        } else {
            parent.insert(
                key,
                Fact {
                    value: fact.value,
                    origin: FactOrigin::Branch,
                },
            );
            trace.branch_value_exports = checked_u64(trace.branch_value_exports, 1)?;
        }
    }
    Ok(())
}
fn execute(
    plan: &Plan,
    mut store: Store,
    l: &Limits,
    r: &RegionLimits,
    trace: &mut RegionTrace,
    mut facts: Facts,
) -> Result<RegionOutcome> {
    for (id, v) in &plan.own_constants {
        put(&mut store, id.clone(), v.clone(), plan)?;
    }
    for step in &plan.steps {
        match step {
            Step::Native {
                plan: native,
                feeds,
                output,
                memo,
            } => {
                // PRE is path-sensitive: a selected branch may make an
                // expression available, whereas the other path may not.
                // On a missing fact the original stage still runs HERE.
                if let Some(fact) = memo.as_ref().and_then(|key| facts.get(key)) {
                    let counter = match fact.origin {
                        FactOrigin::Local => &mut trace.local_expression_reuses,
                        FactOrigin::Dominating => &mut trace.dominating_expression_reuses,
                        FactOrigin::Branch => &mut trace.branch_expression_reuses,
                    };
                    *counter = checked_u64(*counter, 1)?;
                    put(&mut store, output.clone(), fact.value.clone(), plan)?;
                    continue;
                }
                let input = feeds
                    .iter()
                    .map(|id| Ok((id.clone(), get(&store, id)?.clone())))
                    .collect::<Result<BinaryTensorSet>>()?;
                let mut values = tg::execute_binary_validated(native, &input, l).map_err(err)?;
                let v = values
                    .remove(output)
                    .ok_or_else(|| invalid("native stage missing output"))?;
                trace.native_stages = checked_u64(trace.native_stages, 1)?;
                trace.native_nodes = checked_u64(trace.native_nodes, native.order().len() as u64)?;
                let v = Arc::new(v);
                if let Some(key) = memo {
                    facts.insert(
                        key.clone(),
                        Fact {
                            value: v.clone(),
                            origin: FactOrigin::Local,
                        },
                    );
                }
                put(&mut store, output.clone(), v, plan)?;
            }
            Step::If {
                cond,
                then,
                otherwise,
                output,
            } => {
                let branch = if condition(&store, cond)? {
                    trace.then_branches = checked_u64(trace.then_branches, 1)?;
                    then
                } else {
                    trace.else_branches = checked_u64(trace.else_branches, 1)?;
                    otherwise
                };
                let mut result = execute(
                    branch,
                    store.clone(),
                    l,
                    r,
                    trace,
                    inherited_facts(branch, &facts),
                )?;
                let v = result
                    .outputs
                    .remove(&branch.outputs[0])
                    .ok_or_else(|| invalid("conditional branch missing output"))?;
                receive_branch_facts(&mut facts, result.facts, trace)?;
                put(&mut store, output.clone(), v, plan)?;
            }
            Step::KnownIf {
                take_then,
                branch,
                output,
            } => {
                if *take_then {
                    trace.then_branches = checked_u64(trace.then_branches, 1)?;
                } else {
                    trace.else_branches = checked_u64(trace.else_branches, 1)?;
                }
                let mut result = execute(
                    branch,
                    store.clone(),
                    l,
                    r,
                    trace,
                    inherited_facts(branch, &facts),
                )?;
                let value = result
                    .outputs
                    .remove(&branch.outputs[0])
                    .ok_or_else(|| invalid("known branch missing output"))?;
                receive_branch_facts(&mut facts, result.facts, trace)?;
                put(&mut store, output.clone(), value, plan)?;
            }
            Step::Alias { source, output } => {
                let value = store
                    .get(source)
                    .cloned()
                    .ok_or_else(|| invalid("regional alias source unavailable"))?;
                put(&mut store, output.clone(), value, plan)?;
            }
            Step::Loop {
                trip: limit,
                cond,
                initial,
                body,
                body_inputs,
                output,
            } => {
                let max = trip(&store, limit, r)?;
                let mut active = condition(&store, cond)?;
                let mut value = store
                    .get(initial)
                    .cloned()
                    .ok_or_else(|| invalid("loop initial state missing"))?;
                for i in 0..max {
                    if !active {
                        break;
                    }
                    trace.loop_iterations = checked_u64(trace.loop_iterations, 1)?;
                    let mut state = store.clone();
                    state.insert(
                        body_inputs[0].clone(),
                        Arc::new(BinaryLiteral {
                            shape: vec![],
                            dtype: DType::I64,
                            bytes: (i as i64).to_le_bytes().to_vec(),
                        }),
                    );
                    state.insert(
                        body_inputs[1].clone(),
                        Arc::new(BinaryLiteral {
                            shape: vec![],
                            dtype: DType::Bool,
                            bytes: vec![u8::from(active)],
                        }),
                    );
                    state.insert(body_inputs[2].clone(), value);
                    let mut result =
                        execute(body, state, l, r, trace, inherited_facts(body, &facts))?;
                    active = condition(&result.outputs, &body.outputs[0])?;
                    value = result
                        .outputs
                        .remove(&body.outputs[1])
                        .ok_or_else(|| invalid("loop body missing carried output"))?;
                }
                put(&mut store, output.clone(), value, plan)?;
            }
        }
        if trace.native_stages > r.max_native_stages {
            return Err(invalid("actual regional stage count limit"));
        }
    }
    let outputs = plan
        .outputs
        .iter()
        .map(|id| {
            Ok((
                id.clone(),
                store
                    .get(id)
                    .cloned()
                    .ok_or_else(|| invalid("region missing requested output"))?,
            ))
        })
        .collect::<Result<Store>>()?;
    // The actual path, not union of branch possibilities: only evaluated
    // values whose operands are all lexical captures may leave this region.
    facts.retain(|key, _| in_scope(plan, key));
    Ok(RegionOutcome { outputs, facts })
}
impl TypedControlModel {
    pub fn run_binary(&self, inputs: &BinaryTensorSet) -> Result<RegionReport> {
        self.run_with_optimization(inputs, true)
    }
    /// Comparison/debugging entry: execute the same bounded regional
    /// semantics without predicate SCCP/CSE/known-branch pruning.
    pub fn run_binary_unoptimized(&self, inputs: &BinaryTensorSet) -> Result<RegionReport> {
        self.run_with_optimization(inputs, false)
    }
    fn run_with_optimization(
        &self,
        inputs: &BinaryTensorSet,
        optimize: bool,
    ) -> Result<RegionReport> {
        if inputs.len() != self.model.inputs.len() {
            return Err(invalid("control input count mismatch"));
        }
        // Canonical codec validates all external byte/shape/dtype claims,
        // including BOOL and aggregate budgets, before compiling.
        tg::encode_binary(inputs, &self.limits).map_err(err)?;
        let mut parameters = Vec::new();
        let mut store = Store::new();
        for d in &self.model.inputs {
            let lit = inputs
                .get(&d.name)
                .ok_or_else(|| invalid("missing regional external input"))?;
            let info =
                tg::native_value_info(lit.shape.clone(), lit.dtype, &self.limits).map_err(err)?;
            parameters.push(info);
            store.insert(d.name.clone(), Arc::new(lit.clone()));
        }
        let mut optimization = Optimization {
            enabled: optimize,
            trace: RegionOptimizationTrace::default(),
        };
        let p = compile(
            &self.model,
            &Scope::default(),
            &parameters,
            &self.limits,
            &self.region,
            0,
            &mut optimization,
        )?;
        let mut trace = RegionTrace::default();
        let values = execute(
            &p,
            store,
            &self.limits,
            &self.region,
            &mut trace,
            Facts::new(),
        )?;
        let outputs = values
            .outputs
            .into_iter()
            .map(|(id, v)| (id, Arc::unwrap_or_clone(v)))
            .collect();
        Ok(RegionReport {
            outputs,
            trace,
            optimization: optimization.trace,
            validated_worst_case_stages: p.cost.stages,
            validated_worst_case_scalar_work: p.cost.work,
            validated_worst_case_logical_bytes: p.cost.bytes,
        })
    }
}

#[cfg(feature = "vulkan-coverage")]
mod vulkan;
#[cfg(feature = "vulkan-coverage")]
pub use vulkan::ResidentRegionReport;
