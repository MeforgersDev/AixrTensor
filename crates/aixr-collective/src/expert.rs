//! Expert parallel CPU execution with actual rank-to-rank tensor ownership
//! transfer. Placement and routing are explicit; no remote GPU or network
//! performance claim. Each worker only receives its local expert weights
//! and the tokens assigned to those replicas.
use super::{add, mul, Error, PeerGroup, PeerLimits, PeerRank, Result, SendReceipt, Tensor};
use aixr_core::DType;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertReplica {
    pub expert: usize,
    pub replica: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertPlacement {
    pub replica: ExpertReplica,
    pub rank: usize,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertRoute {
    pub expert: usize,
    /// None chooses a local replica if available; then lowest scheduled
    /// replica load and deterministic rank/replica tie-break.
    pub replica: Option<usize>,
    /// Explicit nonnegative finite routing weight, not renormalized.
    pub weight: f32,
}
#[derive(Debug, Clone, Copy)]
pub struct ExpertLimits {
    pub max_ranks: usize,
    pub max_replicas: usize,
    pub max_tokens: usize,
    pub max_routes: usize,
    pub max_routes_per_token: usize,
    pub max_routes_per_replica: usize,
    pub max_hidden: usize,
    pub max_weight_bytes: usize,
    pub max_workspace_bytes: usize,
    pub max_dot_terms: usize,
    pub peer: PeerLimits,
}
impl Default for ExpertLimits {
    fn default() -> Self {
        Self {
            max_ranks: 32,
            max_replicas: 256,
            max_tokens: 8192,
            max_routes: 32768,
            max_routes_per_token: 8,
            max_routes_per_replica: 8192,
            max_hidden: 32768,
            max_weight_bytes: 512 * 1024 * 1024,
            max_workspace_bytes: 256 * 1024 * 1024,
            max_dot_terms: 2_000_000_000,
            peer: PeerLimits::default(),
        }
    }
}
#[derive(Debug, Clone)]
pub struct ExpertWeights {
    /// Gate/up [intermediate, width], down [width, intermediate].
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
}
#[derive(Debug)]
pub struct ExpertRankInput {
    pub tokens: Tensor,
    /// One route group per token, in caller's original ordered summation.
    pub routes: Vec<Vec<ExpertRoute>>,
    pub weights: BTreeMap<ExpertReplica, ExpertWeights>,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutedExpert {
    pub source_rank: usize,
    pub token: usize,
    pub route_index: usize,
    pub rank: usize,
    pub replica: ExpertReplica,
    pub weight: f32,
}
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExpertRankStats {
    pub rank: usize,
    pub received_route_rows: usize,
    pub expert_batches: usize,
    pub actual_weight_scalar_loads: usize,
    pub actual_dot_terms: usize,
    pub input_sent_bytes: usize,
    pub output_sent_bytes: usize,
    pub local_route_rows: usize,
    pub output_tokens: usize,
}
#[derive(Debug)]
pub struct ExpertOutput {
    pub ranks: Vec<Tensor>,
    pub assignment: Vec<RoutedExpert>,
    pub rank_stats: Vec<ExpertRankStats>,
    pub peer_stats: super::PeerStats,
    /// Conservative temporary workspace preflight, not physical RSS.
    pub workspace_bound_bytes: usize,
}
struct Plan {
    width: usize,
    records: Vec<RoutedExpert>,
    directions: BTreeMap<(usize, usize), Vec<usize>>,
    origins: Vec<Vec<Vec<usize>>>,
    work_bound: usize,
    workspace_bound: usize,
}
fn finite(values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::NonFinite)
    }
}
fn zero_f64(n: usize) -> Result<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Error::Limit("expert allocation"))?;
    v.resize(n, 0.);
    Ok(v)
}
fn zero_f32(n: usize) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Error::Limit("expert allocation"))?;
    v.resize(n, 0.);
    Ok(v)
}
fn matrix_geometry(w: &ExpertWeights, width: usize, limit: usize) -> Result<usize> {
    if w.gate.rank() != 2
        || w.gate.shape()[1] != width
        || w.gate.shape()[0] == 0
        || w.gate.shape()[0] > limit
        || w.up.shape() != w.gate.shape()
        || w.down.shape() != [width, w.gate.shape()[0]]
    {
        return Err(Error::Invalid("expert matrix geometry"));
    }
    for t in [&w.gate, &w.up, &w.down] {
        if t.dtype() != DType::F32 || !t.is_contiguous() || t.first_non_finite().is_some() {
            return Err(Error::Invalid("expert matrix storage"));
        }
    }
    Ok(w.gate.shape()[0])
}
fn same_weights(a: &ExpertWeights, b: &ExpertWeights) -> Result<bool> {
    for (a, b) in [(&a.gate, &b.gate), (&a.up, &b.up), (&a.down, &b.down)] {
        if a.shape() != b.shape()
            || a.as_f32_slice()?
                .ok_or(Error::Mismatch)?
                .iter()
                .map(|v| v.to_bits())
                .ne(b
                    .as_f32_slice()?
                    .ok_or(Error::Mismatch)?
                    .iter()
                    .map(|v| v.to_bits()))
        {
            return Ok(false);
        }
    }
    Ok(true)
}
fn prepare(
    placements: &[ExpertPlacement],
    input: &[ExpertRankInput],
    limits: ExpertLimits,
) -> Result<Plan> {
    let world = input.len();
    if world == 0
        || world > limits.max_ranks.min(limits.peer.max_world_size).min(256)
        || placements.is_empty()
        || placements.len() > limits.max_replicas
    {
        return Err(Error::Limit("expert topology"));
    }
    let mut map = BTreeMap::new();
    let mut by_expert: BTreeMap<usize, Vec<ExpertPlacement>> = BTreeMap::new();
    if input[0].tokens.rank() != 2 {
        return Err(Error::Invalid("expert input rank"));
    }
    let width = input[0].tokens.shape()[1];
    if width == 0 || width > limits.max_hidden {
        return Err(Error::Limit("expert width"));
    }
    let mut geometry = BTreeMap::new();
    let mut reference: BTreeMap<usize, &ExpertWeights> = BTreeMap::new();
    let mut weight_bytes = 0;
    let mut max_hidden = 0;
    for p in placements {
        if p.rank >= world || map.insert(p.replica, p.rank).is_some() {
            return Err(Error::Invalid("expert duplicate/invalid placement"));
        }
        let w = input[p.rank]
            .weights
            .get(&p.replica)
            .ok_or(Error::Invalid("expert not resident at placement"))?;
        let hidden = matrix_geometry(w, width, limits.max_hidden)?;
        max_hidden = max_hidden.max(hidden);
        if let Some(existing) = reference.get(&p.replica.expert) {
            if !same_weights(existing, w)? {
                return Err(Error::Mismatch);
            }
        } else {
            reference.insert(p.replica.expert, w);
        }
        for t in [&w.gate, &w.up, &w.down] {
            weight_bytes = add(weight_bytes, t.storage_bytes())?;
        }
        if weight_bytes > limits.max_weight_bytes {
            return Err(Error::Limit("expert weights"));
        }
        geometry.insert(p.replica, hidden);
        by_expert.entry(p.replica.expert).or_default().push(*p);
    }
    let mut records = Vec::new();
    let mut origins = Vec::new();
    let mut directions: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    let mut loads: BTreeMap<ExpertReplica, usize> = BTreeMap::new();
    let mut token_total = 0;
    let mut work = 0;
    let mut input_bytes = 0;
    for (rank, r) in input.iter().enumerate() {
        if r.tokens.rank() != 2
            || r.tokens.shape()[1] != width
            || r.tokens.dtype() != DType::F32
            || r.tokens.shape()[0] != r.routes.len()
            || !r.tokens.is_contiguous()
        {
            return Err(Error::Invalid("expert rank input"));
        }
        if r.tokens.first_non_finite().is_some() {
            return Err(Error::NonFinite);
        }
        token_total = add(token_total, r.routes.len())?;
        input_bytes = add(input_bytes, r.tokens.storage_bytes())?;
        if token_total > limits.max_tokens {
            return Err(Error::Limit("expert tokens"));
        }
        for replica in r.weights.keys() {
            if map.get(replica) != Some(&rank) {
                return Err(Error::Invalid("unexpected nonlocal expert weights"));
            }
        }
        let mut rows = Vec::new();
        for (token, group) in r.routes.iter().enumerate() {
            if group.is_empty() || group.len() > limits.max_routes_per_token {
                return Err(Error::Invalid("expert route group"));
            }
            let mut seen = BTreeSet::new();
            let mut ids = Vec::new();
            for (route_index, route) in group.iter().enumerate() {
                if !seen.insert(route.expert) || !route.weight.is_finite() || route.weight < 0. {
                    return Err(Error::Invalid("expert route identity/weight"));
                }
                if records.len() >= limits.max_routes {
                    return Err(Error::Limit("expert routes"));
                }
                let replicas = by_expert
                    .get(&route.expert)
                    .ok_or(Error::Invalid("unknown expert"))?;
                let placement = if let Some(replica) = route.replica {
                    replicas
                        .iter()
                        .find(|p| p.replica.replica == replica)
                        .ok_or(Error::Invalid("unknown replica"))?
                } else {
                    replicas
                        .iter()
                        .filter(|p| {
                            loads.get(&p.replica).copied().unwrap_or(0)
                                < limits.max_routes_per_replica
                        })
                        .min_by_key(|p| {
                            (
                                p.rank != rank,
                                loads.get(&p.replica).copied().unwrap_or(0),
                                p.rank,
                                p.replica.replica,
                            )
                        })
                        .ok_or(Error::Limit("expert replica capacity"))?
                };
                let load = loads.entry(placement.replica).or_default();
                *load = add(*load, 1)?;
                if *load > limits.max_routes_per_replica {
                    return Err(Error::Limit("expert replica capacity"));
                }
                let id = records.len();
                records.push(RoutedExpert {
                    source_rank: rank,
                    token,
                    route_index,
                    rank: placement.rank,
                    replica: placement.replica,
                    weight: route.weight,
                });
                ids.push(id);
                directions
                    .entry((rank, placement.rank))
                    .or_default()
                    .push(id);
                work = add(work, mul(mul(3, width)?, geometry[&placement.replica])?)?;
                if work > limits.max_dot_terms {
                    return Err(Error::Limit("expert work"));
                }
            }
            rows.push(ids);
        }
        origins.push(rows);
    }
    // Conservative real payload/temporary bound: source and destination
    // packed rows, expert input/output staging, F64 gate/up/activation/output,
    // final gather and weight-independent route metadata.
    let routes = records.len();
    let workspace = add(
        input_bytes,
        add(
            mul(mul(routes, width)?, 32)?,
            add(
                mul(mul(routes, max_hidden)?, 24)?,
                add(mul(mul(token_total, width)?, 12)?, mul(routes, 128)?)?,
            )?,
        )?,
    )?;
    if workspace > limits.max_workspace_bytes {
        return Err(Error::Limit("expert workspace"));
    }
    // Every direction uses at most one immutable tensor per phase. A
    // conservative both-phase bound prevents try_send from rejecting after
    // workers start; actual pending backing remains measured by PeerGroup.
    let remote_dirs = directions.keys().filter(|(a, b)| a != b).count();
    let remote_rows = directions
        .iter()
        .filter(|((a, b), _)| a != b)
        .try_fold(0, |n, (_, ids)| add(n, ids.len()))?;
    let wire_bytes = mul(mul(remote_rows, width)?, 4)?;
    if mul(remote_dirs, 2)? > limits.peer.max_pending_messages
        || mul(remote_dirs, 2)? > limits.peer.max_directions
        || mul(wire_bytes, 2)? > limits.peer.max_pending_backing_bytes
        || mul(wire_bytes, 2)? > limits.peer.max_pending_logical_bytes
        || directions
            .values()
            .any(|ids| mul(ids.len(), width).map_or(true, |n| n > limits.peer.max_message_elements))
    {
        return Err(Error::Limit("expert peer budget"));
    }
    Ok(Plan {
        width,
        records,
        directions,
        origins,
        work_bound: work,
        workspace_bound: workspace,
    })
}
// Weight-major native batched dot product. Each loaded weight participates
// in all selected token rows, with a fixed accumulation order per result.
fn project(
    input: &[f64],
    rows: usize,
    input_width: usize,
    weight: &Tensor,
    stats: &mut ExpertRankStats,
) -> Result<Vec<f64>> {
    let out_width = weight.shape()[0];
    let w = weight.as_f32_slice()?.ok_or(Error::Mismatch)?;
    let mut out = zero_f64(mul(rows, out_width)?)?;
    for o in 0..out_width {
        for i in 0..input_width {
            let scalar = f64::from(w[o * input_width + i]);
            for t in 0..rows {
                out[t * out_width + o] += input[t * input_width + i] * scalar;
            }
        }
    }
    stats.actual_weight_scalar_loads = add(stats.actual_weight_scalar_loads, w.len())?;
    stats.actual_dot_terms = add(stats.actual_dot_terms, mul(rows, w.len())?)?;
    if out.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(out)
}
fn expert_batch(
    input: &[f32],
    rows: usize,
    width: usize,
    weights: &ExpertWeights,
    stats: &mut ExpertRankStats,
) -> Result<Vec<f32>> {
    let x: Vec<_> = input.iter().map(|&v| f64::from(v)).collect();
    let mut gate = project(&x, rows, width, &weights.gate, stats)?;
    let up = project(&x, rows, width, &weights.up, stats)?;
    let hidden = weights.gate.shape()[0];
    for (g, u) in gate.iter_mut().zip(up) {
        // Stable SiLU, including extreme negative activation.
        let sigmoid = if *g >= 0. {
            1. / (1. + (-*g).exp())
        } else {
            let e = g.exp();
            e / (1. + e)
        };
        *g = *g * sigmoid * u;
    }
    let out: Vec<_> = project(&gate, rows, hidden, &weights.down, stats)?
        .into_iter()
        .map(|v| v as f32)
        .collect();
    finite(&out)?;
    stats.expert_batches = add(stats.expert_batches, 1)?;
    Ok(out)
}
fn send(
    rank: &mut PeerRank,
    destination: usize,
    tensor: Tensor,
    receipts: &mut Vec<SendReceipt>,
) -> Result<()> {
    receipts.push(rank.try_send(destination, tensor).map_err(|e| e.0)?);
    Ok(())
}
fn worker(
    rank: &mut PeerRank,
    input: ExpertRankInput,
    plan: &Plan,
    timeout: Duration,
) -> Result<(Tensor, ExpertRankStats)> {
    let id = rank.id();
    let width = plan.width;
    let mut stats = ExpertRankStats {
        rank: id,
        output_tokens: input.routes.len(),
        ..Default::default()
    };
    let mut receipts = Vec::new();
    // Pack exact source rows in their preflight assigned direction order.
    let src = input.tokens.as_f32_slice()?.ok_or(Error::Mismatch)?;
    let mut local: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    for (&(source, destination), ids) in &plan.directions {
        if source != id {
            continue;
        }
        let mut packed = zero_f32(mul(ids.len(), width)?)?;
        for (i, &route) in ids.iter().enumerate() {
            let t = plan.records[route].token;
            packed[i * width..(i + 1) * width].copy_from_slice(&src[t * width..(t + 1) * width]);
        }
        if destination == id {
            local.insert(id, packed);
            stats.local_route_rows = ids.len();
        } else {
            stats.input_sent_bytes = add(stats.input_sent_bytes, mul(packed.len(), 4)?)?;
            // Tensor owning the packed allocation is moved, not shared
            // through a rank-global weight or input array.
            send(
                rank,
                destination,
                Tensor::from_f32(packed, &[ids.len(), width])?,
                &mut receipts,
            )?;
        }
    }
    for (&(source, destination), ids) in &plan.directions {
        if destination == id && source != id {
            let recv = rank.receive(source, &[ids.len(), width], DType::F32, timeout)?;
            local.insert(source, recv.tensor.to_vec_f32()?);
        }
    }
    for r in receipts.drain(..) {
        r.wait(timeout)?;
    }
    // Group rows by concrete local replica, keeping source and original
    // direction offsets for inverse scatter after expert evaluation.
    let mut groups: BTreeMap<ExpertReplica, Vec<(usize, usize)>> = BTreeMap::new();
    for (&source, values) in &local {
        let ids = &plan.directions[&(source, id)];
        if values.len() != mul(ids.len(), width)? {
            return Err(Error::Mismatch);
        }
        stats.received_route_rows = add(stats.received_route_rows, ids.len())?;
        for (row, &route) in ids.iter().enumerate() {
            let p = plan.records[route];
            if p.rank != id {
                return Err(Error::Mismatch);
            }
            groups.entry(p.replica).or_default().push((source, row));
        }
    }
    let mut returned = BTreeMap::new();
    for (&source, values) in &local {
        returned.insert(source, zero_f32(values.len())?);
    }
    for (replica, positions) in groups {
        let weights = input
            .weights
            .get(&replica)
            .ok_or(Error::Invalid("expert missing on worker"))?;
        let mut rows = zero_f32(mul(positions.len(), width)?)?;
        for (i, &(source, index)) in positions.iter().enumerate() {
            rows[i * width..(i + 1) * width]
                .copy_from_slice(&local[&source][index * width..(index + 1) * width]);
        }
        let results = expert_batch(&rows, positions.len(), width, weights, &mut stats)?;
        for (i, (source, index)) in positions.into_iter().enumerate() {
            returned.get_mut(&source).unwrap()[index * width..(index + 1) * width]
                .copy_from_slice(&results[i * width..(i + 1) * width]);
        }
    }
    drop(local);
    let mut contributions: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    for (destination, result) in returned {
        let ids = &plan.directions[&(destination, id)];
        if destination == id {
            for (&route, row) in ids.iter().zip(result.chunks_exact(width)) {
                contributions.insert(route, row.to_vec());
            }
        } else {
            stats.output_sent_bytes = add(stats.output_sent_bytes, mul(result.len(), 4)?)?;
            send(
                rank,
                destination,
                Tensor::from_f32(result, &[ids.len(), width])?,
                &mut receipts,
            )?;
        }
    }
    for (&(source, destination), ids) in &plan.directions {
        if source == id && destination != id {
            let recv = rank.receive(destination, &[ids.len(), width], DType::F32, timeout)?;
            let values = recv.tensor.as_f32_slice()?.ok_or(Error::Mismatch)?;
            for (&route, row) in ids.iter().zip(values.chunks_exact(width)) {
                contributions.insert(route, row.to_vec());
            }
        }
    }
    for r in receipts {
        r.wait(timeout)?;
    }
    let mut out = zero_f32(mul(plan.origins[id].len(), width)?)?;
    for (token, ids) in plan.origins[id].iter().enumerate() {
        let mut sum = zero_f64(width)?;
        for &route in ids {
            let row = contributions.remove(&route).ok_or(Error::Mismatch)?;
            let w = f64::from(plan.records[route].weight);
            for (sum, v) in sum.iter_mut().zip(row) {
                *sum += w * f64::from(v);
            }
        }
        for (v, s) in out[token * width..(token + 1) * width].iter_mut().zip(sum) {
            *v = s as f32;
        }
    }
    if !contributions.is_empty() {
        return Err(Error::Mismatch);
    }
    finite(&out)?;
    Ok((
        Tensor::from_f32(out, &[plan.origins[id].len(), width])?,
        stats,
    ))
}
/// Execute explicit native expert placement across actual independent CPU
/// threads and bounded directional rank mailboxes. All global validation
/// precedes transport; any worker failure cancels the generation and no
/// partial output is published. No GPU/network fallback.
pub fn execute_expert_parallel(
    placements: &[ExpertPlacement],
    input: Vec<ExpertRankInput>,
    limits: ExpertLimits,
    timeout: Duration,
) -> Result<ExpertOutput> {
    if timeout.is_zero() {
        return Err(Error::Invalid("expert timeout"));
    }
    let plan = prepare(placements, &input, limits)?;
    let (group, ranks) = PeerGroup::new(input.len(), limits.peer)?;
    let results = std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .into_iter()
            .zip(input)
            .map(|(mut rank, input)| {
                let group = group.clone();
                let plan = &plan;
                scope.spawn(move || {
                    let result = worker(&mut rank, input, plan, timeout);
                    if result.is_err() {
                        let _ = group.cancel();
                    }
                    // Keep rank alive until every worker finishes; dropping a
                    // rank while another direction drains aborts PeerGroup.
                    (rank, result)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|t| t.join().map_err(|_| Error::Poisoned))
            .collect::<Result<Vec<_>>>()
    })?;
    // Report the causal worker error ahead of cancellation propagated to
    // earlier-index ranks. All workers have completed, so no result race.
    let failure = results
        .iter()
        .filter_map(|(_, r)| r.as_ref().err())
        .min_by_key(|e| matches!(e, Error::Cancelled | Error::RankDropped(_)));
    if let Some(error) = failure {
        return Err(error.clone());
    }
    let mut ranks = Vec::new();
    let mut outputs = Vec::new();
    let mut stats = Vec::new();
    for (rank, result) in results {
        ranks.push(rank);
        let (out, s) = result?;
        outputs.push(out);
        stats.push(s);
    }
    let peer_stats = group.stats()?;
    if peer_stats.pending_messages != 0
        || peer_stats.pending_backing_bytes != 0
        || peer_stats.pending_logical_bytes != 0
    {
        return Err(Error::Mismatch);
    }
    if stats
        .iter()
        .try_fold(0, |a, s| add(a, s.actual_dot_terms))?
        != plan.work_bound
    {
        return Err(Error::Mismatch);
    }
    Ok(ExpertOutput {
        ranks: outputs,
        assignment: plan.records,
        rank_stats: stats,
        peer_stats,
        workspace_bound_bytes: plan.workspace_bound,
    })
}
