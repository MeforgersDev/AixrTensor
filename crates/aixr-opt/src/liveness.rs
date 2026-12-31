//! Analytic graph-value liveness. The estimates model immutable tensor
//! backing storage and are not observed allocations or device measurements.
use crate::error::{checked_add, checked_mul, checked_sub};
use crate::{OptError, Result};
use aixr_graph::{
    schema::{Graph, Limits, Operation},
    validate::{validate, ValidatedGraph, ValueInfo},
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ValueLifetime {
    pub id: String,
    /// Input stage is 0; node execution steps start at 1.
    pub birth_step: usize,
    /// Held through this step; requested outputs last until final readback.
    pub last_use_step: usize,
    pub output: bool,
    pub logical_bytes: usize,
    /// Same root means storage is shared by a known immutable view.
    pub backing_root: String,
    /// Size of this root's logical backing payload.
    pub backing_bytes: usize,
    /// Zero for a view; root allocation bytes otherwise.
    pub new_backing_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LivenessReport {
    pub methodology: &'static str,
    pub value_lifetimes: Vec<ValueLifetime>,
    /// Peak logical payload counts every live view independently.
    pub peak_live_logical_bytes: usize,
    pub peak_logical_step: usize,
    /// Known aliased backing payload is counted once while live.
    pub estimated_peak_unique_backing_bytes: usize,
    pub peak_backing_step: usize,
    pub cumulative_new_backing_bytes: usize,
    pub view_values: usize,
}

const METHODOLOGY: &str = "Analytic graph value payload; all declared inputs modeled live at stage zero, outputs retained until final readback, births before deaths per execution step. Known immutable view aliases counted once in backing estimate. Excludes allocator overhead/capacity, serialized inputs/outputs, temporary kernel copies/scratch, concurrency and device memory; not measured peak.";

pub fn analyze_liveness(graph: &Graph, limits: &Limits) -> Result<LivenessReport> {
    let validation = validate(graph, limits)?;
    analyze_validated(graph, &validation)
}

fn info<'a>(validation: &'a ValidatedGraph, id: &str) -> Result<&'a ValueInfo> {
    validation
        .values
        .get(id)
        .ok_or_else(|| OptError::Invariant(format!("validated value missing: {id}")))
}

fn bytes(value: &ValueInfo) -> Result<usize> {
    checked_mul(
        value.elements,
        value.dtype.byte_size(),
        "logical value bytes",
    )
}

#[allow(unreachable_patterns)]
fn shares_storage(
    op: Operation,
    node: &aixr_graph::schema::Node,
    source: &ValueInfo,
) -> Result<bool> {
    use Operation::*;
    Ok(match op {
        Reshape | Permute | Transpose | BroadcastTo | Slice => true,
        Contiguous => source.contiguous,
        Cast => node.attrs.dtype == Some(source.dtype),
        Sum | Mean | Max | Min => node.attrs.axes.as_deref() == Some(&[][..]) && source.contiguous,
        Add | Sub | Mul | Div | Matmul | Neg | Abs | Exp | Log | Sqrt | Relu | Sigmoid | Tanh
        | Softmax => false,
        // W2 graph extensions have explicit backing contracts. Names are
        // stable enum-dispatch labels, not JSON operator substitutions; the
        // wildcard keeps this crate compatible with the frozen W1 schema.
        _ => match op.name() {
            "logsumexp" => node.attrs.axes.as_deref() == Some(&[][..]) && source.contiguous,
            "maximum" | "minimum" | "equal" | "greater" | "silu" | "clamp" | "log_softmax"
            | "concat" | "stack" | "index_select" | "gather" | "scatter_add" | "layer_norm"
            | "rms_norm" | "conv2d" | "max_pool2d" | "avg_pool2d" | "attention" => false,
            name => {
                return Err(OptError::Unsupported(format!(
                    "backing-storage semantics not classified for {name}"
                )))
            }
        },
    })
}

pub(crate) fn analyze_validated(
    graph: &Graph,
    validation: &ValidatedGraph,
) -> Result<LivenessReport> {
    let final_step = checked_add(graph.nodes.len(), 1, "liveness final step")?;
    let outputs: BTreeSet<_> = graph.outputs.iter().map(String::as_str).collect();
    let mut birth = BTreeMap::new();
    for input in &graph.inputs {
        birth.insert(input.id.as_str(), 0usize);
    }
    for (pos, &index) in validation.node_order.iter().enumerate() {
        birth.insert(graph.nodes[index].id.as_str(), pos + 1);
    }
    let mut last_use = birth.clone();
    for (pos, &index) in validation.node_order.iter().enumerate() {
        for input in &graph.nodes[index].inputs {
            let entry = last_use
                .get_mut(input.as_str())
                .ok_or_else(|| OptError::Invariant(format!("unknown liveness input {input}")))?;
            *entry = (*entry).max(pos + 1);
        }
    }
    for output in &graph.outputs {
        last_use.insert(output.as_str(), final_step);
    }

    let mut roots = BTreeMap::<String, String>::new();
    let mut lifetimes = Vec::with_capacity(validation.values.len());
    let lifetime = |id: &str, root: &str, new: bool| -> Result<ValueLifetime> {
        let logical = bytes(info(validation, id)?)?;
        let backing = bytes(info(validation, root)?)?;
        Ok(ValueLifetime {
            id: id.into(),
            birth_step: *birth
                .get(id)
                .ok_or_else(|| OptError::Invariant("missing birth".into()))?,
            last_use_step: *last_use
                .get(id)
                .ok_or_else(|| OptError::Invariant("missing last use".into()))?,
            output: outputs.contains(id),
            logical_bytes: logical,
            backing_root: root.into(),
            backing_bytes: backing,
            new_backing_bytes: if new { backing } else { 0 },
        })
    };
    for input in &graph.inputs {
        roots.insert(input.id.clone(), input.id.clone());
        lifetimes.push(lifetime(&input.id, &input.id, true)?);
    }
    for &index in &validation.node_order {
        let node = &graph.nodes[index];
        let source_id = node
            .inputs
            .first()
            .ok_or_else(|| OptError::Invariant("node has no inputs".into()))?;
        let source = info(validation, source_id)?;
        let alias = shares_storage(node.op, node, source)?;
        let root = if alias {
            roots.get(source_id).cloned().ok_or_else(|| {
                OptError::Invariant(format!("backing root absent for {source_id}"))
            })?
        } else {
            node.id.clone()
        };
        lifetimes.push(lifetime(&node.id, &root, !alias)?);
        roots.insert(node.id.clone(), root);
    }
    sweep(lifetimes, final_step)
}

fn sweep(value_lifetimes: Vec<ValueLifetime>, final_step: usize) -> Result<LivenessReport> {
    let steps = checked_add(final_step, 1, "liveness step count")?;
    let mut births = vec![Vec::new(); steps];
    let mut deaths = vec![Vec::new(); steps];
    let mut cumulative_new_backing_bytes = 0usize;
    let mut view_values = 0usize;
    for (i, life) in value_lifetimes.iter().enumerate() {
        if life.last_use_step < life.birth_step || life.last_use_step > final_step {
            return Err(OptError::Invariant("invalid value lifetime".into()));
        }
        births[life.birth_step].push(i);
        deaths[life.last_use_step].push(i);
        cumulative_new_backing_bytes = checked_add(
            cumulative_new_backing_bytes,
            life.new_backing_bytes,
            "cumulative backing allocation estimate",
        )?;
        if life.id != life.backing_root {
            view_values += 1;
        }
    }

    let mut logical_live = 0usize;
    let mut backing_live = 0usize;
    let mut root_counts = BTreeMap::<&str, usize>::new();
    let mut peak_live_logical_bytes = 0usize;
    let mut estimated_peak_unique_backing_bytes = 0usize;
    let mut peak_logical_step = 0usize;
    let mut peak_backing_step = 0usize;
    for step in 0..steps {
        // The result's storage may coexist with arguments until the operation
        // finishes, so births are counted before the same step's last uses.
        for &index in &births[step] {
            let life = &value_lifetimes[index];
            logical_live = checked_add(logical_live, life.logical_bytes, "peak logical liveness")?;
            let count = root_counts.entry(life.backing_root.as_str()).or_default();
            if *count == 0 {
                backing_live =
                    checked_add(backing_live, life.backing_bytes, "peak backing liveness")?;
            }
            *count = checked_add(*count, 1, "live aliases")?;
        }
        if logical_live > peak_live_logical_bytes {
            peak_live_logical_bytes = logical_live;
            peak_logical_step = step;
        }
        if backing_live > estimated_peak_unique_backing_bytes {
            estimated_peak_unique_backing_bytes = backing_live;
            peak_backing_step = step;
        }
        for &index in &deaths[step] {
            let life = &value_lifetimes[index];
            logical_live =
                checked_sub(logical_live, life.logical_bytes, "logical liveness release")?;
            let count = root_counts
                .get_mut(life.backing_root.as_str())
                .ok_or_else(|| {
                    OptError::Invariant(format!(
                        "release without backing root {}",
                        life.backing_root
                    ))
                })?;
            *count = checked_sub(*count, 1, "live alias release")?;
            if *count == 0 {
                backing_live =
                    checked_sub(backing_live, life.backing_bytes, "backing liveness release")?;
            }
        }
    }
    if logical_live != 0 || backing_live != 0 || root_counts.values().any(|&count| count != 0) {
        return Err(OptError::Invariant(
            "liveness sweep did not release all modeled values".into(),
        ));
    }
    Ok(LivenessReport {
        methodology: METHODOLOGY,
        value_lifetimes,
        peak_live_logical_bytes,
        peak_logical_step,
        estimated_peak_unique_backing_bytes,
        peak_backing_step,
        cumulative_new_backing_bytes,
        view_values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn liveness_sweep_overflow_returns_typed_error() {
        let life = |id: &str, size| ValueLifetime {
            id: id.into(),
            birth_step: 0,
            last_use_step: 1,
            output: true,
            logical_bytes: size,
            backing_root: id.into(),
            backing_bytes: size,
            new_backing_bytes: size,
        };
        assert!(matches!(
            sweep(vec![life("a", usize::MAX), life("b", 1)], 1),
            Err(OptError::ArithmeticOverflow(_))
        ));
    }
}
