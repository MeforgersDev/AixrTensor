//! Native SSA bufferization for callable regions. Functional versions are
//! immutable in the source. A whole-module call-context expansion precedes
//! exact address-liveness analysis; a destructive write is admitted only if
//! no future demand of any alias conflicts. No speculative writes or external
//! pointers. I64 native checked-add and set constitute this bounded dialect.
use crate::{OptError, Result};
use aixr_typed_graph as t;
use std::collections::{BTreeMap, BTreeSet};

fn bad(s: impl Into<String>) -> OptError {
    OptError::Invariant(s.into())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or(OptError::ArithmeticOverflow("region memory"))
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or(OptError::ArithmeticOverflow("region memory"))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    pub shape: Vec<usize>,
    pub strides: Vec<i64>,
    pub offset: usize,
}
impl View {
    pub fn contiguous(size: usize) -> Self {
        Self {
            shape: vec![size],
            strides: vec![1],
            offset: 0,
        }
    }
    fn addresses(&self, extent: usize, max: usize) -> Result<Vec<usize>> {
        if self.shape.len() != self.strides.len() || self.shape.len() > 16 {
            return Err(bad("view rank"));
        }
        let count = if self.shape.contains(&0) {
            0
        } else {
            self.shape.iter().try_fold(1usize, |a, b| mul(a, *b))?
        };
        if count > max {
            return Err(bad("view elements cap"));
        }
        let mut result = Vec::with_capacity(count);
        for linear in 0..count {
            let mut index = linear;
            let mut addr = self.offset as i128;
            for (d, stride) in self.shape.iter().zip(&self.strides).rev() {
                let coord = index % d;
                index /= d;
                addr = addr
                    .checked_add(
                        (coord as i128)
                            .checked_mul(*stride as i128)
                            .ok_or_else(|| bad("view stride overflow"))?,
                    )
                    .ok_or_else(|| bad("view address overflow"))?;
            }
            let addr = usize::try_from(addr).map_err(|_| bad("negative view address"))?;
            if addr >= extent {
                return Err(bad("view out of bounds"));
            }
            result.push(addr);
        }
        Ok(result)
    }
}
#[derive(Clone, Debug)]
pub enum Update {
    Set(Vec<i64>),
    CheckedAdd(Vec<i64>),
}
impl Update {
    fn values(&self) -> &[i64] {
        match self {
            Self::Set(v) | Self::CheckedAdd(v) => v,
        }
    }
}
#[derive(Clone, Debug)]
pub enum Op {
    Write {
        id: String,
        base: String,
        view: View,
        update: Update,
    },
    /// The expected handle is an earlier view observation. A conflict between
    /// its reaching definitions and the base's is rejected; disjoint changes
    /// elsewhere are legal.
    CheckedWrite {
        id: String,
        base: String,
        expected: String,
        view: View,
        update: Update,
    },
    Read {
        id: String,
        version: String,
        view: View,
    },
    Call {
        id: String,
        callee: String,
        args: Vec<String>,
        results: Vec<String>,
    },
    If {
        id: String,
        condition: String,
        yes: String,
        no: String,
        args: Vec<String>,
        results: Vec<String>,
    },
    /// Both calls receive identical pre-region arguments. Functional semantics
    /// are independent even though CPU executes in deterministic ordinal order.
    Parallel {
        id: String,
        left: String,
        right: String,
        args: Vec<String>,
        left_results: Vec<String>,
        right_results: Vec<String>,
    },
}
#[derive(Clone, Debug)]
pub struct Region {
    pub args: Vec<String>,
    pub ops: Vec<Op>,
    pub yields: Vec<String>,
}
#[derive(Clone, Debug)]
pub struct Module {
    pub regions: BTreeMap<String, Region>,
    pub entry: String,
    /// Initial owned storage, supplied independently at execution.
    pub inputs: BTreeMap<String, usize>,
    /// Branch names are external scalar Booleans; all combinations are
    /// analyzed, not merely the path selected by an execution.
    pub conditions: Vec<String>,
}
#[derive(Clone, Debug)]
pub struct Limits {
    pub max_regions: usize,
    pub max_depth: usize,
    pub max_paths: usize,
    pub max_steps: usize,
    pub max_proof_entries: usize,
    pub max_proof_work: usize,
    pub max_invocations: usize,
    pub max_view_elements: usize,
    pub max_owned_bytes: usize,
    pub max_result_bytes: usize,
    pub max_total_native_work: u64,
    pub native: t::Limits,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_regions: 64,
            max_depth: 16,
            max_paths: 256,
            max_steps: 4096,
            max_proof_entries: 2_000_000,
            max_proof_work: 50_000_000,
            max_invocations: 16_384,
            max_view_elements: 1_048_576,
            max_owned_bytes: 128 << 20,
            max_result_bytes: 128 << 20,
            max_total_native_work: 100_000_000,
            native: Default::default(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Definition {
    pub context: String,
    pub operation: String,
}
#[derive(Clone, Debug)]
struct Version {
    root: String,
    extent: usize,
    defs: Vec<Definition>,
}
#[derive(Clone, Debug)]
enum Step {
    Read {
        context: String,
        id: String,
        version: usize,
        addresses: Vec<usize>,
    },
    Write {
        context: String,
        id: String,
        base: usize,
        out: usize,
        addresses: Vec<usize>,
        update: Update,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhiEvidence {
    pub context: String,
    pub site: String,
    pub selected_arm: bool,
    pub selected_definitions: Vec<Vec<Definition>>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AccessMode {
    Read,
    ReadModifyWrite,
    Write,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccessEvidence {
    pub context: String,
    pub operation: String,
    pub root: String,
    pub mode: AccessMode,
    pub version: usize,
    pub addresses: Vec<usize>,
    pub reaching: Vec<Definition>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallSummary {
    pub context: String,
    pub callee: String,
    pub argument_versions: Vec<usize>,
    pub yield_versions: Vec<usize>,
    /// Includes nested calls in actual source effect order. Branch summaries
    /// cover the selected arm of each statically admitted path.
    pub ordered_accesses: Vec<AccessEvidence>,
}
#[derive(Clone, Debug)]
struct Trace {
    calls: Vec<CallSummary>,
    invocation_count: usize,
    expanded_ops: usize,
    proof_work: usize,
    versions: Vec<Version>,
    steps: Vec<Step>,
    outputs: Vec<usize>,
    phis: Vec<PhiEvidence>,
    proof_entries: usize,
}
struct Expand<'a> {
    module: &'a Module,
    limits: &'a Limits,
    flags: &'a BTreeMap<String, bool>,
    stack: Vec<String>,
    trace: Trace,
}
fn lookup(env: &BTreeMap<String, usize>, id: &str) -> Result<usize> {
    env.get(id)
        .copied()
        .ok_or_else(|| bad(format!("unknown value {id}")))
}
fn bind(env: &mut BTreeMap<String, usize>, id: &str, v: usize) -> Result<()> {
    if id.is_empty() || id.len() > 128 || env.insert(id.into(), v).is_some() {
        return Err(bad("duplicate/invalid SSA binding"));
    }
    Ok(())
}
fn resolve(env: &BTreeMap<String, usize>, names: &[String]) -> Result<Vec<usize>> {
    names.iter().map(|x| lookup(env, x)).collect()
}
fn bind_many(env: &mut BTreeMap<String, usize>, names: &[String], ids: Vec<usize>) -> Result<()> {
    if names.len() != ids.len() {
        return Err(bad("region result arity"));
    }
    for (name, id) in names.iter().zip(ids) {
        bind(env, name, id)?;
    }
    Ok(())
}
impl Expand<'_> {
    fn charge(&mut self, n: usize) -> Result<()> {
        self.trace.proof_entries = add(self.trace.proof_entries, n)?;
        if self.trace.proof_entries > self.limits.max_proof_entries {
            return Err(bad("memory SSA proof cap"));
        }
        Ok(())
    }
    fn step(&mut self, step: Step) -> Result<()> {
        if self.trace.steps.len() >= self.limits.max_steps {
            return Err(bad("regional expanded step cap"));
        }
        self.trace.steps.push(step);
        Ok(())
    }
    fn write(
        &mut self,
        context: &str,
        id: &str,
        base: usize,
        expected: Option<usize>,
        view: &View,
        update: &Update,
    ) -> Result<usize> {
        let extent = self.trace.versions[base].extent;
        let addresses = view.addresses(extent, self.limits.max_view_elements)?;
        if addresses.len() != update.values().len() {
            return Err(bad("write payload shape mismatch"));
        }
        let unique: BTreeSet<_> = addresses.iter().copied().collect();
        if unique.len() != addresses.len() {
            return Err(bad("non-injective write view"));
        }
        if let Some(old) = expected {
            let other = &self.trace.versions[old];
            if other.root != self.trace.versions[base].root
                || other.extent != extent
                || addresses
                    .iter()
                    .any(|&i| other.defs[i] != self.trace.versions[base].defs[i])
            {
                return Err(bad(format!("stale conflicting effect {context}/{id}")));
            }
        }
        self.charge(add(extent, addresses.len())?)?;
        let mut defs = self.trace.versions[base].defs.clone();
        for &i in &addresses {
            defs[i] = Definition {
                context: context.into(),
                operation: id.into(),
            };
        }
        let out = self.trace.versions.len();
        self.trace.versions.push(Version {
            root: self.trace.versions[base].root.clone(),
            extent,
            defs,
        });
        self.step(Step::Write {
            context: context.into(),
            id: id.into(),
            base,
            out,
            addresses,
            update: update.clone(),
        })?;
        Ok(out)
    }
    fn invoke(&mut self, name: &str, args: Vec<usize>, ctx: &str) -> Result<Vec<usize>> {
        if self.stack.len() >= self.limits.max_depth || self.stack.iter().any(|s| s == name) {
            return Err(bad("recursive or overdeep mutable region"));
        }
        self.trace.invocation_count = add(self.trace.invocation_count, 1)?;
        if self.trace.invocation_count > self.limits.max_invocations {
            return Err(bad("mutable region invocation cap"));
        }
        let first_step = self.trace.steps.len();
        let argument_versions = args.clone();
        let r = self
            .module
            .regions
            .get(name)
            .ok_or_else(|| bad("unknown mutable region"))?
            .clone();
        if r.args.len() != args.len() {
            return Err(bad("region argument arity"));
        }
        self.stack.push(name.into());
        let mut env = BTreeMap::new();
        bind_many(&mut env, &r.args, args)?;
        let mut sites = BTreeSet::new();
        for op in &r.ops {
            self.trace.expanded_ops = add(self.trace.expanded_ops, 1)?;
            if self.trace.expanded_ops > self.limits.max_steps {
                return Err(bad("expanded region source op cap"));
            }
            let id = match op {
                Op::Write { id, .. }
                | Op::CheckedWrite { id, .. }
                | Op::Read { id, .. }
                | Op::Call { id, .. }
                | Op::If { id, .. }
                | Op::Parallel { id, .. } => id,
            };
            if id.is_empty() || id.contains('/') || id.len() > 128 || !sites.insert(id.clone()) {
                return Err(bad("invalid or duplicated operation ID"));
            }
            match op {
                Op::Write {
                    id,
                    base,
                    view,
                    update,
                } => {
                    let out = self.write(ctx, id, lookup(&env, base)?, None, view, update)?;
                    bind(&mut env, id, out)?;
                }
                Op::CheckedWrite {
                    id,
                    base,
                    expected,
                    view,
                    update,
                } => {
                    let out = self.write(
                        ctx,
                        id,
                        lookup(&env, base)?,
                        Some(lookup(&env, expected)?),
                        view,
                        update,
                    )?;
                    bind(&mut env, id, out)?;
                }
                Op::Read { id, version, view } => {
                    let version = lookup(&env, version)?;
                    let addresses = view.addresses(
                        self.trace.versions[version].extent,
                        self.limits.max_view_elements,
                    )?;
                    self.charge(addresses.len())?;
                    self.step(Step::Read {
                        context: ctx.into(),
                        id: id.clone(),
                        version,
                        addresses,
                    })?;
                }
                Op::Call {
                    id,
                    callee,
                    args,
                    results,
                } => {
                    let ys = self.invoke(callee, resolve(&env, args)?, &format!("{ctx}/{id}"))?;
                    bind_many(&mut env, results, ys)?;
                }
                Op::If {
                    id,
                    condition,
                    yes,
                    no,
                    args,
                    results,
                } => {
                    let selected = *self
                        .flags
                        .get(condition)
                        .ok_or_else(|| bad("unknown condition"))?;
                    let ys = self.invoke(
                        if selected { yes } else { no },
                        resolve(&env, args)?,
                        &format!("{ctx}/{id}/{}", if selected { "yes" } else { "no" }),
                    )?;
                    let entries = ys
                        .iter()
                        .try_fold(0usize, |n, y| add(n, self.trace.versions[*y].extent))?;
                    self.charge(entries)?;
                    self.trace.phis.push(PhiEvidence {
                        context: ctx.into(),
                        site: id.clone(),
                        selected_arm: selected,
                        selected_definitions: ys
                            .iter()
                            .map(|i| self.trace.versions[*i].defs.clone())
                            .collect(),
                    });
                    bind_many(&mut env, results, ys)?;
                }
                Op::Parallel {
                    id,
                    left,
                    right,
                    args,
                    left_results,
                    right_results,
                } => {
                    let xs = resolve(&env, args)?;
                    let left = self.invoke(left, xs.clone(), &format!("{ctx}/{id}/left"))?;
                    let right = self.invoke(right, xs, &format!("{ctx}/{id}/right"))?;
                    bind_many(&mut env, left_results, left)?;
                    bind_many(&mut env, right_results, right)?;
                }
            }
        }
        let ys = resolve(&env, &r.yields)?;
        let entries = self.trace.steps[first_step..]
            .iter()
            .try_fold(0usize, |n, s| {
                let addresses = match s {
                    Step::Read { addresses, .. } | Step::Write { addresses, .. } => addresses,
                };
                add(n, mul(addresses.len(), 2)?)
            })?;
        self.charge(entries)?;
        let mut accessed = vec![];
        for pos in first_step..self.trace.steps.len() {
            let (context, operation, version, addresses, mode) = match &self.trace.steps[pos] {
                Step::Read {
                    context,
                    id,
                    version,
                    addresses,
                } => (context, id, *version, addresses, AccessMode::Read),
                Step::Write {
                    context,
                    id,
                    base,
                    addresses,
                    update,
                    ..
                } => (
                    context,
                    id,
                    *base,
                    addresses,
                    if matches!(update, Update::CheckedAdd(_)) {
                        AccessMode::ReadModifyWrite
                    } else {
                        AccessMode::Write
                    },
                ),
            };
            let v = &self.trace.versions[version];
            accessed.push(AccessEvidence {
                context: context.clone(),
                operation: operation.clone(),
                root: v.root.clone(),
                mode,
                version,
                addresses: addresses.clone(),
                reaching: addresses.iter().map(|&i| v.defs[i].clone()).collect(),
            });
        }

        self.trace.calls.push(CallSummary {
            context: ctx.into(),
            callee: name.into(),
            argument_versions,
            yield_versions: ys.clone(),
            ordered_accesses: accessed,
        });
        self.stack.pop();
        Ok(ys)
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferDecision {
    pub context: String,
    pub operation: String,
    pub version: usize,
    pub backing: usize,
    pub base_backing: usize,
    pub copied_bytes: usize,
    pub new_backing: bool,
    pub allocated_bytes: usize,
    pub copied_cells: Vec<usize>,
    pub conflicting_versions: Vec<usize>,
}
#[derive(Clone, Debug)]
struct PathPlan {
    trace: Trace,
    slots: Vec<usize>,
    decisions: Vec<BufferDecision>,
    copied_bytes: usize,
    total_owned_bytes: usize,
}
fn plan(mut trace: Trace, initial: usize, limits: &Limits) -> Result<PathPlan> {
    // last demand of each version/cell; 0 means no demand. Step numbering
    // starts at 1, so a same-step read before a destructive write is safe.
    let mut work = trace.proof_entries;
    for step in &trace.steps {
        if let Step::Write { out, addresses, .. } = step {
            work = add(
                work,
                add(trace.versions[*out].extent, mul(*out, addresses.len())?)?,
            )?;
        }
    }
    if work > limits.max_proof_work {
        return Err(bad("memory SSA proof work cap"));
    }
    trace.proof_work = work;
    if trace.outputs.len() > limits.native.max_outputs {
        return Err(bad("mutable output count cap"));
    }
    let mut result_bytes = trace
        .outputs
        .iter()
        .try_fold(0usize, |n, v| add(n, mul(trace.versions[*v].extent, 8)?))?;
    let mut native_work = 0u64;
    for step in &trace.steps {
        match step {
            Step::Read { addresses, .. } => {
                result_bytes = add(result_bytes, mul(addresses.len(), 8)?)?
            }
            Step::Write {
                addresses,
                update: Update::CheckedAdd(_),
                ..
            } => {
                // Preflight the actual native checked-add graph per shape
                // before the executable can mutate any private backing.
                let v = t::validate(&native_add_graph(addresses.len()), &limits.native)
                    .map_err(|e| bad(e.to_string()))?;
                native_work = native_work
                    .checked_add(v.estimated_scalar_work())
                    .ok_or_else(|| bad("native mutation work overflow"))?;
            }
            _ => {}
        }
        if result_bytes > limits.max_result_bytes || native_work > limits.max_total_native_work {
            return Err(bad("native mutation/result budget"));
        }
    }
    if result_bytes > limits.max_result_bytes {
        return Err(bad("mutable result byte cap"));
    }

    let mut last: Vec<_> = trace
        .versions
        .iter()
        .map(|v| vec![0usize; v.extent])
        .collect();
    let terminal = trace.steps.len() + 1;
    for &v in &trace.outputs {
        last[v].fill(terminal);
    }
    for (index, s) in trace.steps.iter().enumerate().rev() {
        let time = index + 1;
        match s {
            Step::Read {
                version, addresses, ..
            } => {
                for &i in addresses {
                    last[*version][i] = last[*version][i].max(time);
                }
            }
            Step::Write {
                base,
                out,
                addresses,
                update,
                ..
            } => {
                let overwritten: BTreeSet<_> = addresses.iter().copied().collect();
                for i in 0..last[*out].len() {
                    if last[*out][i] > 0 && !overwritten.contains(&i) {
                        last[*base][i] = last[*base][i].max(time);
                    }
                }
                if matches!(update, Update::CheckedAdd(_)) {
                    for &i in addresses {
                        last[*base][i] = last[*base][i].max(time);
                    }
                }
            }
        }
    }
    let mut slots = (0..initial).collect::<Vec<_>>();
    let mut total = trace.versions[..initial]
        .iter()
        .try_fold(0usize, |n, v| add(n, mul(v.extent, 8)?))?;
    if total > limits.max_owned_bytes {
        return Err(bad("initial owned byte cap"));
    }
    let mut next = initial;
    let mut copied = 0usize;
    let mut decisions = vec![];
    for (index, s) in trace.steps.iter().enumerate() {
        let Step::Write {
            context,
            id,
            base,
            out,
            addresses,
            ..
        } = s
        else {
            continue;
        };
        if *out != slots.len() {
            return Err(bad("nonordered version construction"));
        }
        let time = index + 1;
        let base_slot = slots[*base];
        let conflict: Vec<_> = slots
            .iter()
            .enumerate()
            .filter_map(|(v, &slot)| {
                if slot == base_slot && addresses.iter().any(|&i| last[v][i] > time) {
                    Some(v)
                } else {
                    None
                }
            })
            .collect();
        let allocate = !conflict.is_empty();
        let (slot, allocated_bytes, copied_cells) = if !allocate {
            (base_slot, 0, vec![])
        } else {
            let slot = next;
            next = add(next, 1)?;
            let allocated = mul(trace.versions[*out].extent, 8)?;
            total = add(total, allocated)?;
            let overwritten: BTreeSet<_> = addresses.iter().copied().collect();
            // Only demanded, inherited cells need a payload copy. The
            // new backing is fully initialized independently (zero fill),
            // and overwritten cells are filled by the native update.
            let cells = (0..last[*out].len())
                .filter(|&i| last[*out][i] > 0 && !overwritten.contains(&i))
                .collect::<Vec<_>>();
            copied = add(copied, mul(cells.len(), 8)?)?;
            (slot, allocated, cells)
        };
        if total > limits.max_owned_bytes {
            return Err(bad("native bufferization byte cap"));
        }
        let bytes = mul(copied_cells.len(), 8)?;
        slots.push(slot);
        decisions.push(BufferDecision {
            context: context.clone(),
            operation: id.clone(),
            version: *out,
            backing: slot,
            base_backing: base_slot,
            copied_bytes: bytes,
            new_backing: allocate,
            allocated_bytes,
            copied_cells,
            conflicting_versions: conflict,
        });
    }
    Ok(PathPlan {
        trace,
        slots,
        decisions,
        copied_bytes: copied,
        total_owned_bytes: total,
    })
}
#[derive(Debug)]
pub struct CompiledModule {
    paths: BTreeMap<Vec<bool>, PathPlan>,
    inputs: BTreeMap<String, usize>,
    conditions: Vec<String>,
    limits: Limits,
}
pub fn compile(module: &Module, limits: Limits) -> Result<CompiledModule> {
    if module.regions.len() > limits.max_regions
        || module.regions.is_empty()
        || module.conditions.len() >= usize::BITS as usize
    {
        return Err(bad("mutable region count"));
    }
    let count = 1usize << module.conditions.len();
    let unique: BTreeSet<_> = module.conditions.iter().collect();
    if count > limits.max_paths || unique.len() != module.conditions.len() {
        return Err(bad("mutable branch path cap/duplicate"));
    }
    let entry = module
        .regions
        .get(&module.entry)
        .ok_or_else(|| bad("missing entry region"))?;
    if entry.args.len() != module.inputs.len()
        || entry.args.iter().any(|id| !module.inputs.contains_key(id))
    {
        return Err(bad("entry initial input signature"));
    }
    let mut paths = BTreeMap::new();
    let mut aggregate_proof = 0usize;
    let mut aggregate_work = 0usize;
    // Validate every path, including branches not chosen by a later caller.
    let mut shape_signature = None;
    let mut join_shapes: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    for mask in 0..count {
        let key = (0..module.conditions.len())
            .map(|i| (mask >> i) & 1 == 1)
            .collect::<Vec<_>>();
        let flags = module
            .conditions
            .iter()
            .cloned()
            .zip(key.iter().copied())
            .collect();
        let mut e = Expand {
            module,
            limits: &limits,
            flags: &flags,
            stack: vec![],
            trace: Trace {
                calls: vec![],
                invocation_count: 0,
                expanded_ops: 0,
                proof_work: 0,
                versions: vec![],
                steps: vec![],
                outputs: vec![],
                phis: vec![],
                proof_entries: 0,
            },
        };
        for (id, &extent) in &module.inputs {
            e.charge(extent)?;
            e.trace.versions.push(Version {
                root: id.clone(),
                extent,
                defs: vec![
                    Definition {
                        context: "entry".into(),
                        operation: id.clone()
                    };
                    extent
                ],
            });
        }
        let ids = entry
            .args
            .iter()
            .map(|id| {
                module
                    .inputs
                    .keys()
                    .position(|x| x == id)
                    .expect("entry validated")
            })
            .collect();
        e.trace.outputs = e.invoke(&module.entry, ids, "entry")?;
        let signature = e
            .trace
            .outputs
            .iter()
            .map(|i| e.trace.versions[*i].extent)
            .collect::<Vec<_>>();
        if shape_signature.as_ref().is_some_and(|s| s != &signature) {
            return Err(bad("branch entry result shape mismatch"));
        }
        shape_signature = Some(signature);
        for phi in &e.trace.phis {
            let k = (phi.context.clone(), phi.site.clone());
            let shape = phi
                .selected_definitions
                .iter()
                .map(Vec::len)
                .collect::<Vec<_>>();
            if join_shapes.get(&k).is_some_and(|s| s != &shape) {
                return Err(bad("region phi shape mismatch"));
            }
            join_shapes.insert(k, shape);
        }
        aggregate_proof = add(aggregate_proof, e.trace.proof_entries)?;
        if aggregate_proof > limits.max_proof_entries {
            return Err(bad("aggregate MemorySSA proof cap"));
        }
        let planned = plan(e.trace, module.inputs.len(), &limits)?;
        aggregate_work = add(aggregate_work, planned.trace.proof_work)?;
        if aggregate_work > limits.max_proof_work {
            return Err(bad("aggregate memory SSA proof work cap"));
        }
        paths.insert(key, planned);
    }
    Ok(CompiledModule {
        paths,
        inputs: module.inputs.clone(),
        conditions: module.conditions.clone(),
        limits,
    })
}
#[derive(Debug)]
pub struct ReadEvidence {
    pub context: String,
    pub operation: String,
    pub version: usize,
    pub backing: usize,
    pub values: Vec<i64>,
    pub reaching: Vec<Definition>,
}
#[derive(Debug)]
pub struct RunReport {
    pub outputs: Vec<Vec<i64>>,
    pub output_backings: Vec<usize>,
    pub reads: Vec<ReadEvidence>,
    pub phis: Vec<PhiEvidence>,
    pub calls: Vec<CallSummary>,
    pub decisions: Vec<BufferDecision>,
    pub native_add_invocations: usize,
    pub copied_bytes: usize,
    pub actual_owned_bytes: usize,
    pub actual_backing_allocations: usize,
    pub destructive_reuses: usize,
    pub pointer_identity_checks: usize,
}
fn native_add_graph(size: usize) -> t::Graph {
    t::Graph {
        version: 1,
        inputs: vec![
            t::Input {
                id: "a".into(),
                shape: vec![size],
                dtype: t::DType::I64,
                constant: None,
            },
            t::Input {
                id: "b".into(),
                shape: vec![size],
                dtype: t::DType::I64,
                constant: None,
            },
        ],
        nodes: vec![t::Node {
            id: "out".into(),
            inputs: vec!["a".into(), "b".into()],
            op: t::Op::IntegerBinary {
                op: t::IntegerBinary::Add,
                overflow: t::Overflow::Checked,
            },
        }],
        outputs: vec!["out".into()],
    }
}
fn native_add(a: Vec<i64>, b: Vec<i64>, limits: &t::Limits) -> Result<Vec<i64>> {
    let size = a.len();
    let graph = native_add_graph(size);
    let inputs = [
        (
            "a".into(),
            t::Literal {
                shape: vec![size],
                data: t::Data::I64(a),
            },
        ),
        (
            "b".into(),
            t::Literal {
                shape: vec![size],
                data: t::Data::I64(b),
            },
        ),
    ]
    .into_iter()
    .collect();
    let mut result = t::execute(&graph, &inputs, limits).map_err(|e| bad(e.to_string()))?;
    let t::Data::I64(v) = result.outputs.remove("out").expect("native output").data else {
        return Err(bad("native output dtype"));
    };
    Ok(v)
}
impl CompiledModule {
    pub fn path_summaries(
        &self,
    ) -> impl Iterator<Item = (&[bool], &[CallSummary], &[PhiEvidence])> {
        self.paths.iter().map(|(key, p)| {
            (
                key.as_slice(),
                p.trace.calls.as_slice(),
                p.trace.phis.as_slice(),
            )
        })
    }
    pub fn path_count(&self) -> usize {
        self.paths.len()
    }
    pub fn run(
        &self,
        inputs: &BTreeMap<String, Vec<i64>>,
        flags: &BTreeMap<String, bool>,
        copy_all: bool,
    ) -> Result<RunReport> {
        if inputs.len() != self.inputs.len() || flags.len() != self.conditions.len() {
            return Err(bad("mutable module external signature"));
        }
        let key = self
            .conditions
            .iter()
            .map(|id| flags.get(id).copied().ok_or_else(|| bad("missing flag")))
            .collect::<Result<Vec<_>>>()?;
        let p = &self.paths[&key];
        let mut storage = Vec::new();
        for (id, &n) in &self.inputs {
            let data = inputs.get(id).ok_or_else(|| bad("missing native input"))?;
            if data.len() != n {
                return Err(bad("native input extent"));
            }
            storage.push(data.clone());
        }
        let mut owned = storage
            .iter()
            .try_fold(0usize, |n, v| add(n, mul(v.len(), 8)?))?;
        let mut slots = (0..storage.len()).collect::<Vec<_>>();
        let mut reads = vec![];
        let mut decisions = vec![];
        let mut invocations = 0;
        let mut copied = 0usize;
        let mut destructive_reuses = 0;
        let mut pointer_identity_checks = 0;
        for s in &p.trace.steps {
            match s {
                Step::Read {
                    context,
                    id,
                    version,
                    addresses,
                } => {
                    let slot = slots[*version];
                    reads.push(ReadEvidence {
                        context: context.clone(),
                        operation: id.clone(),
                        version: *version,
                        backing: slot,
                        values: addresses.iter().map(|i| storage[slot][*i]).collect(),
                        reaching: addresses
                            .iter()
                            .map(|i| p.trace.versions[*version].defs[*i].clone())
                            .collect(),
                    });
                }
                Step::Write {
                    context,
                    id,
                    base,
                    out,
                    addresses,
                    update,
                } => {
                    let prev = slots[*base];
                    let prev_ptr = storage[prev].as_ptr();
                    let proposed = &p.decisions[decisions.len()];
                    let values = match update {
                        Update::Set(v) => v.clone(),
                        Update::CheckedAdd(v) => {
                            invocations += 1;
                            native_add(
                                addresses.iter().map(|i| storage[prev][*i]).collect(),
                                v.clone(),
                                &self.limits.native,
                            )?
                        }
                    };
                    let allocate = copy_all || proposed.new_backing;
                    let (slot, allocated_bytes, copied_cells) = if allocate {
                        let extent = storage[prev].len();
                        let allocated_bytes = mul(extent, 8)?;
                        owned = add(owned, allocated_bytes)?;
                        if owned > self.limits.max_owned_bytes {
                            return Err(bad("runtime owned byte cap"));
                        }
                        let slot = storage.len();
                        let copied_cells = if copy_all {
                            (0..extent).collect::<Vec<_>>()
                        } else {
                            proposed.copied_cells.clone()
                        };
                        let mut next = vec![0i64; extent];
                        for &i in &copied_cells {
                            next[i] = storage[prev][i];
                        }
                        storage.push(next);
                        copied = add(copied, mul(copied_cells.len(), 8)?)?;
                        (slot, allocated_bytes, copied_cells)
                    } else {
                        (prev, 0, vec![])
                    };
                    let bytes = mul(copied_cells.len(), 8)?;
                    for (&i, &v) in addresses.iter().zip(&values) {
                        storage[slot][i] = v;
                    }
                    if !allocate {
                        destructive_reuses += 1;
                    }
                    if !storage[prev].is_empty() {
                        if (storage[slot].as_ptr() == prev_ptr) == allocate {
                            return Err(bad("owned native allocation pointer identity mismatch"));
                        }
                        pointer_identity_checks += 1;
                    }
                    slots.push(slot);
                    decisions.push(BufferDecision {
                        context: context.clone(),
                        operation: id.clone(),
                        version: *out,
                        backing: slot,
                        base_backing: prev,
                        copied_bytes: bytes,
                        new_backing: allocate,
                        allocated_bytes,
                        copied_cells,
                        conflicting_versions: proposed.conflicting_versions.clone(),
                    });
                }
            }
        }
        if !copy_all
            && (slots != p.slots || copied != p.copied_bytes || owned != p.total_owned_bytes)
        {
            return Err(bad("native backing plan mismatch"));
        }
        let output_backings = p
            .trace
            .outputs
            .iter()
            .map(|v| slots[*v])
            .collect::<Vec<_>>();
        let outputs = output_backings
            .iter()
            .map(|&s| storage[s].clone())
            .collect();
        Ok(RunReport {
            outputs,
            output_backings,
            reads,
            phis: p.trace.phis.clone(),
            calls: p.trace.calls.clone(),
            decisions,
            native_add_invocations: invocations,
            copied_bytes: copied,
            actual_owned_bytes: owned,
            actual_backing_allocations: storage.len(),
            destructive_reuses,
            pointer_identity_checks,
        })
    }
}
