//! Strict single-use Matmul -> bias Add -> scale Mul -> ReLU lowering.
//! Only immutable inline rank-2 RHS and inline scalar/feature constants are
//! eligible. No graph-observable intermediate disappears. The transformed
//! graph is revalidated and memory-planned before native execution.
use crate::{add, bad, ext, mul, Result};
use aixr_graph::{
    schema::{FloatType, Graph, Limits, Operation},
    validate::ValidatedGraph,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

#[derive(Debug)]
pub(crate) enum PostOp {
    Bias(Vec<f64>),
    Scale(Vec<f64>),
    Relu,
}

#[derive(Debug)]
pub(crate) struct Epilogue {
    steps: Vec<PostOp>,
    pub removed: usize,
}

impl Epilogue {
    /// Tile bytes already contain strict matmul output. Apply the original
    /// post-ops in original order and dtype, with per-step rounding. This is
    /// one native worker tile, not independent graph dispatch/materialization.
    pub fn apply(
        &self,
        dt: FloatType,
        n: usize,
        range: Range<usize>,
        data: &mut [u8],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<usize> {
        if data.len() != mul(range.len(), dt.byte_size())? || (n == 0 && !range.is_empty()) {
            return Err(bad("fused epilogue extent"));
        }
        for flat in range.clone() {
            if flat % 64 == 0 && cancelled() {
                return Err(bad("fused epilogue cancelled"));
            }
            let col = flat % n;
            let offset = (flat - range.start) * dt.byte_size();
            macro_rules! apply {
                ($t:ty,$bytes:literal) => {{
                    let mut v =
                        <$t>::from_le_bytes(data[offset..offset + $bytes].try_into().unwrap());
                    for op in &self.steps {
                        match op {
                            PostOp::Bias(x) => v += x[if x.len() == 1 { 0 } else { col }] as $t,
                            PostOp::Scale(x) => v *= x[if x.len() == 1 { 0 } else { col }] as $t,
                            PostOp::Relu => {
                                if v <= 0. {
                                    v = 0.;
                                }
                            }
                        }
                    }
                    data[offset..offset + $bytes].copy_from_slice(&v.to_le_bytes());
                }};
            }
            match dt {
                FloatType::F32 => apply!(f32, 4),
                FloatType::F64 => apply!(f64, 8),
            }
        }
        if cancelled() {
            return Err(bad("fused epilogue cancelled"));
        }
        mul(range.len(), self.steps.len())
    }
}

struct Pattern {
    matmul: usize,
    chain: Vec<(usize, Option<usize>)>,
}

fn patterns(g: &Graph, v: &ValidatedGraph) -> Vec<Pattern> {
    let mut users: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (idx, node) in g.nodes.iter().enumerate() {
        for id in &node.inputs {
            users.entry(id).or_default().push(idx);
        }
    }
    let outputs: BTreeSet<_> = g.outputs.iter().map(String::as_str).collect();
    let mut result = Vec::new();
    let input_idx: BTreeMap<_, _> = g
        .inputs
        .iter()
        .enumerate()
        .map(|(i, x)| (x.id.as_str(), i))
        .collect();
    for &idx in &v.node_order {
        let node = &g.nodes[idx];
        if node.op != Operation::Matmul {
            continue;
        }
        let a = &v.values[&node.inputs[0]];
        let b = &v.values[&node.inputs[1]];
        let meta = &v.values[&node.id];
        let Some(&wi) = input_idx.get(node.inputs[1].as_str()) else {
            continue;
        };
        if g.inputs[wi].data.is_none()
            || b.shape.len() != 2
            || a.shape.is_empty()
            || !a.contiguous
            || !b.contiguous
            || a.dtype != b.dtype
        {
            continue;
        }
        let n = b.shape[1];
        let mut current = node.id.as_str();
        let mut chain = Vec::new();
        // At most one Add, then one Mul, then one ReLU. Missing earlier
        // stages allowed. Explicit finite/nonfinite IEEE values preserved.
        let mut stage = 0;
        while !outputs.contains(current) {
            let Some(user) = users.get(current) else {
                break;
            };
            if user.len() != 1 {
                break;
            }
            let next_idx = user[0];
            let next = &g.nodes[next_idx];
            let out = &v.values[&next.id];
            if out.shape != meta.shape || out.dtype != meta.dtype || !out.contiguous {
                break;
            }
            let candidate = match next.op {
                Operation::Add if stage < 1 => 1,
                Operation::Mul if stage < 2 => 2,
                Operation::Relu if stage < 3 => 3,
                _ => break,
            };
            let constant = if candidate == 3 {
                // Exactly the single source verified by graph validation.
                None
            } else {
                let other = if next.inputs[0] == current {
                    &next.inputs[1]
                } else {
                    &next.inputs[0]
                };
                let Some(&input) = input_idx.get(other.as_str()) else {
                    break;
                };
                let data = &g.inputs[input];
                if data.dtype != meta.dtype
                    || data.data.is_none()
                    || !(data.shape.is_empty() || data.shape == [n])
                {
                    break;
                }
                Some(input)
            };
            chain.push((next_idx, constant));
            current = next.id.as_str();
            stage = candidate;
        }
        if !chain.is_empty() {
            result.push(Pattern { matmul: idx, chain });
        }
    }
    result
}

/// Identify just the constants needed by valid fusion chains. Used by a
/// higher-level staging/cache implementation to preserve only those inline
/// values; no dynamic external values are promoted to immutable weights.
pub fn fusion_constant_ids(g: &Graph, l: &Limits) -> Result<BTreeSet<String>> {
    let v = aixr_graph::validate(g, l).map_err(ext)?;
    Ok(patterns(g, &v)
        .iter()
        .flat_map(|p| p.chain.iter())
        .filter_map(|(_, i)| i.map(|i| g.inputs[i].id.clone()))
        .collect())
}

type FusedGraph = (Graph, BTreeMap<String, Epilogue>, usize);
pub(crate) fn lower(g: &Graph, l: &Limits, budget: usize) -> Result<FusedGraph> {
    let v = aixr_graph::validate(g, l).map_err(ext)?;
    // All original limits validated before deleting any nodes. Require the
    // original arena-supported graph, preventing fusion from broadening
    // dtype/layout support or hiding graph admission errors.
    crate::plan_impl(g, l, true)?;
    let mut graph = g.clone();
    let mut eliminated = BTreeSet::new();
    let mut epi = BTreeMap::new();
    let mut bytes = 0;
    for p in patterns(g, &v) {
        let final_idx = p.chain.last().expect("nonempty pattern").0;
        let final_id = g.nodes[final_idx].id.clone();
        let mut steps = Vec::new();
        let mut cap = 0;
        for &(index, constant) in &p.chain {
            let step = if let Some(input) = constant {
                let data = g.inputs[input].data.as_ref().expect("pattern inline check");
                let count = mul(data.len(), 8)?;
                if add(add(bytes, cap)?, count)? > budget {
                    return Err(bad("fused epilogue constant budget"));
                }
                let mut values = Vec::new();
                values.try_reserve_exact(data.len()).map_err(ext)?;
                cap = add(cap, mul(values.capacity(), 8)?)?;
                if add(bytes, cap)? > budget {
                    return Err(bad("actual epilogue constant capacity exceeds budget"));
                }
                values.extend(data.iter().map(|s| s.value()));
                if g.nodes[index].op == Operation::Add {
                    PostOp::Bias(values)
                } else {
                    PostOp::Scale(values)
                }
            } else {
                PostOp::Relu
            };
            steps.push(step);
            eliminated.insert(index);
        }
        graph.nodes[p.matmul].id = final_id.clone();
        bytes = add(bytes, cap)?;
        epi.insert(
            final_id,
            Epilogue {
                steps,
                removed: p.chain.len(),
            },
        );
    }
    graph.nodes = graph
        .nodes
        .into_iter()
        .enumerate()
        .filter_map(|(i, n)| (!eliminated.contains(&i)).then_some(n))
        .collect();
    let after = aixr_graph::validate(&graph, l).map_err(ext)?;
    for (id, info) in &after.values {
        if info != &v.values[id] {
            return Err(bad("fused graph value metadata changed"));
        }
    }
    Ok((graph, epi, bytes))
}
