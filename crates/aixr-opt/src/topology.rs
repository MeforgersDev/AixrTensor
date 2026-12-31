use crate::error::{checked_add, checked_sub};
use crate::{OptError, Result};
use aixr_graph::schema::{Graph, Node};
use std::collections::{BTreeMap, BTreeSet};

/// Kahn sort with lexicographic node-ID choice; independent of input node
/// declaration order. Called only on a fully validated graph.
pub(crate) fn canonical_order(graph: &Graph) -> Result<Vec<usize>> {
    let indices: BTreeMap<_, _> = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.id.as_str(), index))
        .collect();
    let mut indegree = vec![0usize; graph.nodes.len()];
    let mut outgoing = vec![Vec::new(); graph.nodes.len()];
    for (index, node) in graph.nodes.iter().enumerate() {
        for input in &node.inputs {
            if let Some(&parent) = indices.get(input.as_str()) {
                indegree[index] = checked_add(indegree[index], 1, "topology indegree")?;
                outgoing[parent].push(index);
            }
        }
    }
    let mut ready = BTreeSet::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        if indegree[index] == 0 {
            ready.insert((node.id.as_str(), index));
        }
    }
    let mut order = Vec::with_capacity(graph.nodes.len());
    while let Some((_, index)) = ready.pop_first() {
        order.push(index);
        for &child in &outgoing[index] {
            indegree[child] = checked_sub(indegree[child], 1, "topology indegree")?;
            if indegree[child] == 0 {
                ready.insert((graph.nodes[child].id.as_str(), child));
            }
        }
    }
    if order.len() != graph.nodes.len() {
        return Err(OptError::Invariant(
            "canonical order did not visit every validated node".into(),
        ));
    }
    Ok(order)
}

/// Mark all values reachable backwards from graph outputs. Repeated edges
/// and shared subgraphs are visited once.
pub(crate) fn reachable_values(nodes: &[Node], outputs: &[String]) -> BTreeSet<String> {
    let by_id: BTreeMap<_, _> = nodes.iter().map(|node| (node.id.as_str(), node)).collect();
    let mut visited = BTreeSet::new();
    let mut pending = outputs.to_vec();
    while let Some(id) = pending.pop() {
        if visited.insert(id.clone()) {
            if let Some(node) = by_id.get(id.as_str()) {
                pending.extend(node.inputs.iter().cloned());
            }
        }
    }
    visited
}
