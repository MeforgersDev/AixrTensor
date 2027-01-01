//! Bounded alternative block search over the verified typed DAG. Block
//! quotient graphs must be acyclic, and an explicit effect barrier prevents
//! unsupported interior nodes moving relative to checked operations.
//! Composed blocks lower to the actual native CPU graph/fused unary kernels.
//! Unresolved nodes and the resumable tail are never silently executed.
use crate::{
    typed_fusion::{fuse_unary_chains, UnaryFusionLimits},
    OptError, Result,
};
use aixr_typed_graph as t;
use std::collections::{BTreeMap, BTreeSet};

fn bad(s: impl Into<String>) -> OptError {
    OptError::Invariant(s.into())
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Strategy {
    Forward,
    Reverse,
    Beam,
}
#[derive(Clone, Debug)]
pub struct SearchLimits {
    pub native: t::Limits,
    pub max_nodes_per_block: usize,
    pub max_candidates: usize,
    pub beam_width: usize,
    pub max_boundary_bytes: usize,
}
impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            native: Default::default(),
            max_nodes_per_block: 8,
            max_candidates: 256,
            beam_width: 8,
            max_boundary_bytes: 128 << 20,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    Optimized,
    InteriorUnresolved,
    Tail,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockInfo {
    pub nodes: Vec<String>,
    pub coverage: Coverage,
    pub dispatches: usize,
    pub external_reads: Vec<String>,
    pub external_writes: Vec<String>,
    pub materialized_bytes: usize,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Partition(Vec<Vec<usize>>);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cost {
    pub dispatches: usize,
    pub boundary_bytes: usize,
    pub blocks: usize,
}
impl Cost {
    fn key(&self) -> (usize, usize, usize) {
        (self.dispatches, self.boundary_bytes, self.blocks)
    }
}
#[derive(Clone, Debug)]
pub struct SearchEvidence {
    pub strategy: Strategy,
    pub candidates: usize,
    pub rejected_cycle: usize,
    pub budget_rejections: usize,
    pub candidate_costs: Vec<Cost>,
    pub chosen: Cost,
}
#[derive(Debug)]
struct Block {
    info: BlockInfo,
    g: t::ValidatedGraph,
    /// Graph declares inputs in a separate list for I/O preparation.
    inputs: Vec<t::Input>,
}
#[derive(Debug)]
pub struct Plan {
    original: t::Graph,
    ordered: Vec<t::Node>,
    partition: Partition,
    blocks: Vec<Block>,
    prefix: usize,
    limits: SearchLimits,
    pub evidence: SearchEvidence,
}
fn supported(op: &t::Op) -> bool {
    matches!(
        op,
        t::Op::FloatUnary { .. }
            | t::Op::FloatPowI { .. }
            | t::Op::FloatUnaryChain { .. }
            | t::Op::FloatBinary { .. }
            | t::Op::FloatMatmul
            | t::Op::FloatReduce { .. }
            | t::Op::FloatReduceAxes { .. }
            | t::Op::Reshape { .. }
            | t::Op::Permute { .. }
            | t::Op::Broadcast { .. }
    )
}
fn checked(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or(OptError::ArithmeticOverflow("block search"))
}
struct Context<'a> {
    source: &'a t::Graph,
    ordered: &'a [t::Node],
    meta: &'a BTreeMap<String, t::ValueInfo>,
    edges: Vec<(usize, usize)>,
    data_edges: Vec<(usize, usize)>,
    prefix: usize,
    limits: &'a SearchLimits,
}
impl Context<'_> {
    fn classify(&self, idx: usize) -> Coverage {
        if idx >= self.prefix {
            Coverage::Tail
        } else if supported(&self.ordered[idx].op) {
            Coverage::Optimized
        } else {
            Coverage::InteriorUnresolved
        }
    }
    fn new<'a>(
        source: &'a t::Graph,
        ordered: &'a [t::Node],
        meta: &'a BTreeMap<String, t::ValueInfo>,
        prefix: usize,
        limits: &'a SearchLimits,
    ) -> Result<Context<'a>> {
        let index: BTreeMap<_, _> = ordered
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id.as_str(), i))
            .collect();
        let mut data_edges = BTreeSet::new();
        for (i, n) in ordered.iter().enumerate() {
            for input in &n.inputs {
                if let Some(&p) = index.get(input.as_str()) {
                    data_edges.insert((p, i));
                }
            }
        }
        let mut edges = data_edges.clone();
        let cap = limits
            .native
            .max_edges
            .checked_mul(64)
            .ok_or_else(|| bad("block edge cap overflow"))?;
        // Conservatively maintain complete topological ordering across every
        // unsupported/checked operation; no reordering of first error.
        for i in 0..ordered.len() {
            if !supported(&ordered[i].op) || i >= prefix {
                for j in 0..ordered.len() {
                    if j < i {
                        edges.insert((j, i));
                    } else if j > i {
                        edges.insert((i, j));
                    }
                    if edges.len() > cap {
                        return Err(bad("block scheduling edge cap"));
                    }
                }
            }
        }
        if edges.len() > cap {
            return Err(bad("block scheduling edge cap"));
        }
        Ok(Context {
            source,
            ordered,
            meta,
            edges: edges.into_iter().collect(),
            data_edges: data_edges.into_iter().collect(),
            prefix,
            limits,
        })
    }
    fn owning(&self, p: &Partition) -> Vec<usize> {
        let mut owner = vec![0; self.ordered.len()];
        for (i, b) in p.0.iter().enumerate() {
            for &n in b {
                owner[n] = i;
            }
        }
        owner
    }
    fn order(&self, p: &Partition) -> Option<Vec<usize>> {
        let owner = self.owning(p);
        let mut edges: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); p.0.len()];
        let mut degree = vec![0usize; p.0.len()];
        for &(a, b) in &self.edges {
            let x = owner[a];
            let y = owner[b];
            if x != y && edges[x].insert(y) {
                degree[y] += 1;
            }
        }
        let mut ready: BTreeSet<_> = degree
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (d == 0).then_some(i))
            .collect();
        let mut result = vec![];
        while let Some(i) = ready.pop_first() {
            result.push(i);
            for &v in &edges[i] {
                degree[v] -= 1;
                if degree[v] == 0 {
                    ready.insert(v);
                }
            }
        }
        (result.len() == p.0.len()).then_some(result)
    }
    fn merge(&self, p: &Partition, a: usize, b: usize) -> Partition {
        let mut parts = p.0.clone();
        let mut joined = parts[a].clone();
        joined.extend_from_slice(&parts[b]);
        joined.sort_unstable();
        parts.remove(a.max(b));
        parts.remove(a.min(b));
        parts.push(joined);
        parts.sort();
        Partition(parts)
    }
    fn pairs(&self, p: &Partition, frozen_until: usize) -> Vec<(usize, usize)> {
        let owner = self.owning(p);
        let mut pairs = BTreeSet::new();
        for &(a, b) in &self.data_edges {
            let x = owner[a];
            let y = owner[b];
            if x != y
                && p.0[x].len() + p.0[y].len() <= self.limits.max_nodes_per_block
                && p.0[x]
                    .iter()
                    .chain(&p.0[y])
                    .all(|&i| i >= frozen_until && self.classify(i) == Coverage::Optimized)
            {
                pairs.insert((x.min(y), x.max(y)));
            }
        }
        pairs.into_iter().collect()
    }
    fn block(&self, indices: &[usize]) -> Result<Block> {
        let inside: BTreeSet<_> = indices
            .iter()
            .map(|&i| self.ordered[i].id.as_str())
            .collect();
        let mut incoming = BTreeSet::new();
        let mut outgoing = BTreeSet::new();
        for &i in indices {
            for arg in &self.ordered[i].inputs {
                if !inside.contains(arg.as_str()) {
                    incoming.insert(arg.clone());
                }
            }
        }
        for n in self
            .ordered
            .iter()
            .filter(|n| !inside.contains(n.id.as_str()))
        {
            for arg in &n.inputs {
                if inside.contains(arg.as_str()) {
                    outgoing.insert(arg.clone());
                }
            }
        }
        for output in &self.source.outputs {
            if inside.contains(output.as_str()) {
                outgoing.insert(output.clone());
            }
        }
        // Preserve even a dead checked operation as a standalone executable.
        if outgoing.is_empty() {
            outgoing.insert(
                self.ordered[*indices.last().ok_or_else(|| bad("empty block"))?]
                    .id
                    .clone(),
            );
        }
        let mut inputs = vec![];
        for id in &incoming {
            if let Some(v) = self.source.inputs.iter().find(|i| &i.id == id) {
                inputs.push(v.clone());
            } else {
                let info = &self.meta[id];
                inputs.push(t::Input {
                    id: id.clone(),
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    constant: None,
                });
            }
        }
        let original = t::Graph {
            version: 1,
            inputs: inputs.clone(),
            nodes: indices.iter().map(|&i| self.ordered[i].clone()).collect(),
            outputs: outgoing.iter().cloned().collect(),
        };
        let coverage = self.classify(indices[0]);
        let lowered = if coverage == Coverage::Optimized {
            fuse_unary_chains(&original, &self.limits.native, UnaryFusionLimits::default())?.0
        } else {
            original
        };
        let g = t::validate(&lowered, &self.limits.native).map_err(|e| bad(e.to_string()))?;
        let bytes = outgoing
            .iter()
            .try_fold(0usize, |a, id| checked(a, self.meta[id].logical_bytes))?;
        let info = BlockInfo {
            nodes: indices
                .iter()
                .map(|&i| self.ordered[i].id.clone())
                .collect(),
            coverage,
            dispatches: lowered.nodes.len(),
            external_reads: incoming.into_iter().collect(),
            external_writes: outgoing.into_iter().collect(),
            materialized_bytes: bytes,
        };
        Ok(Block { info, g, inputs })
    }
    fn build(&self, p: &Partition) -> Result<(Cost, Vec<Block>)> {
        let order = self.order(p).ok_or_else(|| bad("cyclic block partition"))?;
        let mut cost = Cost {
            dispatches: 0,
            boundary_bytes: 0,
            blocks: order.len(),
        };
        let mut blocks = vec![];
        for i in order {
            let block = self.block(&p.0[i])?;
            cost.dispatches = checked(cost.dispatches, block.info.dispatches)?;
            cost.boundary_bytes = checked(cost.boundary_bytes, block.info.materialized_bytes)?;
            blocks.push(block);
        }
        if cost.boundary_bytes > self.limits.max_boundary_bytes {
            return Err(bad("block boundary byte cap"));
        }
        Ok((cost, blocks))
    }
}
fn optimize(
    source: &t::Graph,
    prefix: usize,
    strategy: Strategy,
    limits: SearchLimits,
    frozen: Option<&Plan>,
) -> Result<Plan> {
    let v = t::validate(source, &limits.native).map_err(|e| bad(e.to_string()))?;
    let ordered = v
        .order()
        .iter()
        .map(|&i| source.nodes[i].clone())
        .collect::<Vec<_>>();
    if prefix > ordered.len()
        || limits.max_candidates == 0
        || limits.beam_width == 0
        || limits.max_nodes_per_block == 0
    {
        return Err(bad("invalid search limits"));
    }
    let ctx = Context::new(source, &ordered, v.values(), prefix, &limits)?;
    let frozen_until = frozen.map_or(0, |x| x.prefix);
    let initial = if let Some(old) = frozen {
        if prefix < old.prefix {
            return Err(bad("resume cannot unprocess prefix"));
        }
        let mut parts = old
            .partition
            .0
            .iter()
            .filter(|b| b.iter().all(|i| *i < old.prefix))
            .cloned()
            .collect::<Vec<_>>();
        parts.extend((old.prefix..ordered.len()).map(|i| vec![i]));
        parts.sort();
        Partition(parts)
    } else {
        Partition((0..ordered.len()).map(|i| vec![i]).collect())
    };
    let (initial_cost, _) = ctx.build(&initial)?;
    let mut evidence = SearchEvidence {
        strategy,
        candidates: 0,
        rejected_cycle: 0,
        budget_rejections: 0,
        candidate_costs: vec![initial_cost.clone()],
        chosen: initial_cost.clone(),
    };
    let mut best = initial.clone();
    let mut best_cost = initial_cost.clone();
    let mut visited = BTreeSet::from([initial.clone()]);
    let mut frontier = vec![(initial, initial_cost)];
    while !frontier.is_empty() && evidence.candidates < limits.max_candidates {
        let mut next = vec![];
        for (p, cost) in frontier {
            let mut pairs = ctx.pairs(&p, frozen_until);
            if strategy == Strategy::Reverse {
                pairs.reverse();
            }
            for (a, b) in pairs {
                if evidence.candidates >= limits.max_candidates {
                    break;
                }
                let merged = ctx.merge(&p, a, b);
                if !visited.insert(merged.clone()) {
                    continue;
                }
                evidence.candidates += 1;
                if ctx.order(&merged).is_none() {
                    evidence.rejected_cycle += 1;
                    continue;
                }
                let Ok((candidate, _)) = ctx.build(&merged) else {
                    evidence.budget_rejections += 1;
                    continue;
                };
                evidence.candidate_costs.push(candidate.clone());
                if candidate.key() < best_cost.key()
                    || (candidate.key() == best_cost.key() && merged < best)
                {
                    best = merged.clone();
                    best_cost = candidate.clone();
                }
                // Beam explores alternatives including locally neutral
                // or cost-increasing steps. Greedy modes choose first better.
                if strategy == Strategy::Beam || candidate.key() < cost.key() {
                    next.push((merged, candidate));
                    if strategy != Strategy::Beam {
                        break;
                    }
                }
            }
        }
        next.sort_by(|(a, ca), (b, cb)| ca.key().cmp(&cb.key()).then(a.cmp(b)));
        next.truncate(if strategy == Strategy::Beam {
            limits.beam_width
        } else {
            1
        });
        frontier = next;
    }
    let (chosen, blocks) = ctx.build(&best)?;
    evidence.chosen = chosen;
    Ok(Plan {
        original: source.clone(),
        ordered,
        partition: best,
        blocks,
        prefix,
        limits,
        evidence,
    })
}
pub fn search(
    source: &t::Graph,
    prefix: usize,
    strategy: Strategy,
    limits: SearchLimits,
) -> Result<Plan> {
    optimize(source, prefix, strategy, limits, None)
}
#[derive(Debug)]
pub struct RunReport {
    pub outputs: t::TensorSet,
    pub native_dispatches: usize,
    pub native_new_backing_bytes: usize,
    pub peak_boundary_live_bytes: usize,
    pub released_boundary_values: usize,
    pub events: Vec<ExecutionEvent>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionEvent {
    Read { block: usize, value: String },
    Complete { block: usize, coverage: Coverage },
    Produce { block: usize, value: String },
    Release { block: usize, value: String },
}
impl Plan {
    pub fn blocks(&self) -> impl Iterator<Item = &BlockInfo> {
        self.blocks.iter().map(|b| &b.info)
    }
    pub fn resume(&self, prefix: usize, strategy: Strategy) -> Result<Plan> {
        optimize(
            &self.original,
            prefix,
            strategy,
            self.limits.clone(),
            Some(self),
        )
    }
    pub fn prefix(&self) -> usize {
        self.prefix
    }
    pub fn execute(
        &self,
        external: &t::TensorSet,
        allow_explicit_unresolved: bool,
    ) -> Result<RunReport> {
        if self.prefix != self.ordered.len() {
            return Err(bad("unprocessed tail must be resumed"));
        }
        if !allow_explicit_unresolved
            && self
                .blocks
                .iter()
                .any(|b| b.info.coverage != Coverage::Optimized)
        {
            return Err(bad("unresolved block requires explicit admission"));
        }
        let expected = self
            .original
            .inputs
            .iter()
            .filter(|i| i.constant.is_none())
            .count();
        if external.len() != expected {
            return Err(bad("block external signature"));
        }
        // Validate all external tensors, including not-yet-read branches.
        for i in self.original.inputs.iter().filter(|i| i.constant.is_none()) {
            let x = external
                .get(&i.id)
                .ok_or_else(|| bad("missing block input"))?;
            let meta = t::native_value_info(i.shape.clone(), i.dtype, &self.limits.native)
                .map_err(|e| bad(e.to_string()))?;
            if x.shape != i.shape || x.data.dtype() != i.dtype || x.data.len() != meta.elements {
                return Err(bad("block input metadata"));
            }
            if let t::Data::F32(v) | t::Data::F64(v) = &x.data {
                for scalar in v {
                    if let t::FloatScalar::Number(x) = scalar {
                        if !x.is_finite() || (i.dtype == t::DType::F32 && !(*x as f32).is_finite())
                        {
                            return Err(bad("nonfinite numerical literal"));
                        }
                    }
                }
            }
        }
        let named: BTreeSet<_> = self.original.outputs.iter().cloned().collect();
        let mut values = external.clone();
        let mut uses = BTreeMap::<String, usize>::new();
        for b in &self.blocks {
            for i in b.inputs.iter().filter(|i| i.constant.is_none()) {
                *uses.entry(i.id.clone()).or_default() += 1;
            }
        }
        let mut native_dispatches = 0;
        let mut native_new_backing_bytes = 0;
        let mut released = 0;
        let mut events = vec![];
        let mut live = values.values().try_fold(0usize, |n, v| {
            checked(
                n,
                v.data
                    .len()
                    .checked_mul(v.data.dtype().bytes())
                    .ok_or_else(|| bad("boundary byte overflow"))?,
            )
        })?;
        let mut peak = live;
        for (position, b) in self.blocks.iter().enumerate() {
            let mut inputs = t::TensorSet::new();
            for i in b.inputs.iter().filter(|i| i.constant.is_none()) {
                let v = values
                    .get(&i.id)
                    .ok_or_else(|| bad("unresolved block dependency"))?;
                inputs.insert(i.id.clone(), v.clone());
                events.push(ExecutionEvent::Read {
                    block: position,
                    value: i.id.clone(),
                });
            }
            let o = t::execute_observed(&b.g, &inputs);
            let result = o.result.map_err(|e| bad(e.to_string()))?;
            native_dispatches = checked(native_dispatches, result.executed_nodes)?;
            for e in o.progress.events {
                if let t::NodeEvent::Completed {
                    new_result_storage_bytes,
                    ..
                } = e
                {
                    native_new_backing_bytes =
                        checked(native_new_backing_bytes, new_result_storage_bytes)?;
                }
            }
            events.push(ExecutionEvent::Complete {
                block: position,
                coverage: b.info.coverage,
            });
            for (id, value) in result.outputs {
                live = checked(
                    live,
                    value
                        .data
                        .len()
                        .checked_mul(value.data.dtype().bytes())
                        .ok_or_else(|| bad("boundary byte overflow"))?,
                )?;
                events.push(ExecutionEvent::Produce {
                    block: position,
                    value: id.clone(),
                });
                values.insert(id, value);
            }
            peak = peak.max(live);
            for i in b.inputs.iter().filter(|i| i.constant.is_none()) {
                let remaining = uses.get_mut(&i.id).expect("all read counted");
                *remaining -= 1;
                if *remaining == 0 && !named.contains(&i.id) {
                    let v = values
                        .remove(&i.id)
                        .ok_or_else(|| bad("release before producer"))?;
                    live -= v.data.len() * v.data.dtype().bytes();
                    released += 1;
                    events.push(ExecutionEvent::Release {
                        block: position,
                        value: i.id.clone(),
                    });
                }
            }
            for id in &b.info.external_writes {
                if uses.get(id).copied().unwrap_or_default() == 0 && !named.contains(id) {
                    let v = values
                        .remove(id)
                        .ok_or_else(|| bad("missing dead result"))?;
                    live -= v.data.len() * v.data.dtype().bytes();
                    released += 1;
                    events.push(ExecutionEvent::Release {
                        block: position,
                        value: id.clone(),
                    });
                }
            }
        }
        let mut outputs = t::TensorSet::new();
        for id in &self.original.outputs {
            if let Some(v) = values.remove(id) {
                outputs.insert(id.clone(), v);
            } else if let Some(input) = self.original.inputs.iter().find(|i| &i.id == id) {
                let constant = input
                    .constant
                    .clone()
                    .ok_or_else(|| bad("missing graph output"))?;
                outputs.insert(
                    id.clone(),
                    t::Literal {
                        shape: input.shape.clone(),
                        data: constant,
                    },
                );
            } else {
                return Err(bad("missing final output"));
            }
        }
        Ok(RunReport {
            outputs,
            native_dispatches,
            native_new_backing_bytes,
            peak_boundary_live_bytes: peak,
            released_boundary_values: released,
            events,
        })
    }
}

/// Independently validate a caller-specified candidate partition. This is
/// a checker, not a trusted assertion from the search: every source node
/// must appear exactly once, unresolved nodes cannot share a block, and
/// quotient dependency/effect edges must admit a topological order.
pub fn verify_partition(
    source: &t::Graph,
    prefix: usize,
    candidate: &[Vec<String>],
    limits: &SearchLimits,
) -> Result<Vec<BlockInfo>> {
    let v = t::validate(source, &limits.native).map_err(|e| bad(e.to_string()))?;
    let ordered = v
        .order()
        .iter()
        .map(|&i| source.nodes[i].clone())
        .collect::<Vec<_>>();
    if prefix > ordered.len() || candidate.len() > ordered.len() {
        return Err(bad("candidate partition bounds"));
    }
    let ctx = Context::new(source, &ordered, v.values(), prefix, limits)?;
    let ids: BTreeMap<_, _> = ordered
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.as_str(), i))
        .collect();
    let mut used = BTreeSet::new();
    let mut blocks = vec![];
    for b in candidate {
        if b.is_empty() || b.len() > limits.max_nodes_per_block {
            return Err(bad("candidate block size"));
        }
        let mut members = vec![];
        for id in b {
            let i = *ids
                .get(id.as_str())
                .ok_or_else(|| bad("unknown candidate node"))?;
            if !used.insert(i) {
                return Err(bad("duplicated candidate node"));
            }
            if b.len() > 1 && ctx.classify(i) != Coverage::Optimized {
                return Err(bad("unresolved node in merged block"));
            }
            members.push(i);
        }
        members.sort_unstable();
        blocks.push(members);
    }
    if used.len() != ordered.len() {
        return Err(bad("candidate omits source nodes"));
    }
    blocks.sort();
    let (_, validated) = ctx.build(&Partition(blocks))?;
    Ok(validated.into_iter().map(|b| b.info).collect())
}
