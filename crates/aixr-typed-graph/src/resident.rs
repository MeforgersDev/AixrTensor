//! Strict native resident graph region execution. The caller supplies real
//! immutable GPU tensors, and receives real GPU outputs. No implicit host
//! upload of external feeds, no downloads of graph outputs, no CPU fallback.
use crate::{bad, CancellationToken, Graph, Limits, Result, ValidatedGraph};
use aixr_vulkan::{GpuTypedTensor, TypedDType, VulkanBackend};
use std::collections::BTreeMap;

pub type ResidentSet = BTreeMap<String, GpuTypedTensor>;

fn native_type(d: crate::DType) -> TypedDType {
    match d {
        crate::DType::F32 => TypedDType::F32,
        crate::DType::F64 => TypedDType::F64,
        crate::DType::I32 => TypedDType::I32,
        crate::DType::I64 => TypedDType::I64,
        crate::DType::U8 => TypedDType::U8,
        crate::DType::Bool => TypedDType::Bool,
    }
}
pub fn execute_region(
    graph: &Graph,
    external: &ResidentSet,
    limits: &Limits,
    gpu: &VulkanBackend,
    max_resident: u64,
    cancel: &CancellationToken,
) -> Result<ResidentSet> {
    execute_validated_region(
        &crate::validate(graph, limits)?,
        external,
        gpu,
        max_resident,
        cancel,
    )
}
pub fn execute_validated_region(
    validated: &ValidatedGraph,
    external: &ResidentSet,
    gpu: &VulkanBackend,
    max_resident: u64,
    cancel: &CancellationToken,
) -> Result<ResidentSet> {
    let check = || {
        if cancel.is_cancelled() {
            Err(bad("resident region cancelled"))
        } else {
            Ok(())
        }
    };
    check()?;
    crate::validate_vulkan(validated, gpu, max_resident)?;
    let graph = &validated.graph;
    if external.len() != graph.inputs.iter().filter(|i| i.constant.is_none()).count() {
        return Err(bad("resident external input count"));
    }
    // Validate every native lease before any constant upload or dispatch.
    for i in &graph.inputs {
        if i.constant.is_some() {
            if external.contains_key(&i.id) {
                return Err(bad("resident constant override"));
            }
        } else {
            let tensor = external
                .get(&i.id)
                .ok_or_else(|| bad("resident input missing"))?;
            if tensor.shape() != i.shape || tensor.dtype() != native_type(i.dtype) {
                return Err(bad(format!("resident input {} shape/dtype mismatch", i.id)));
            }
            // Metadata-only reshape performs backend's actual context check.
            gpu.typed_reshape(tensor, tensor.shape())
                .map_err(|e| bad(e.to_string()))?;
        }
    }
    let mut uses = BTreeMap::<&str, usize>::new();
    for node in &graph.nodes {
        for id in &node.inputs {
            *uses.entry(id).or_default() += 1;
        }
    }
    for id in &graph.outputs {
        *uses.entry(id).or_default() += 1;
    }
    let mut values = BTreeMap::<&str, GpuTypedTensor>::new();
    for i in &graph.inputs {
        check()?;
        if uses.get(i.id.as_str()).copied().unwrap_or(0) == 0 {
            continue;
        }
        let value = match &i.constant {
            Some(value) => crate::vulkan::upload(gpu, value, &i.shape)?,
            None => external[&i.id].clone(),
        };
        values.insert(&i.id, value);
    }
    for &idx in validated.order() {
        check()?;
        let node = &graph.nodes[idx];
        let args = node
            .inputs
            .iter()
            .map(|id| {
                values
                    .get(id.as_str())
                    .ok_or_else(|| bad("resident missing predecessor"))
            })
            .collect::<Result<Vec<_>>>()?;
        let value = crate::vulkan::dispatch(gpu, &node.op, &args)
            .map_err(|e| bad(format!("resident node {}: {e}", node.id)))?;
        let meta = &validated.values()[&node.id];
        if value.shape() != meta.shape || value.dtype() != native_type(meta.dtype) {
            return Err(bad("native region result metadata disagrees with plan"));
        }
        for id in &node.inputs {
            let left = uses
                .get_mut(id.as_str())
                .ok_or_else(|| bad("resident missing use count"))?;
            *left = left
                .checked_sub(1)
                .ok_or_else(|| bad("resident use count underflow"))?;
            if *left == 0 {
                values.remove(id.as_str());
            }
        }
        if uses.get(node.id.as_str()).copied().unwrap_or(0) != 0 {
            values.insert(&node.id, value);
        }
    }
    check()?;
    graph
        .outputs
        .iter()
        .map(|id| {
            values
                .remove(id.as_str())
                .map(|value| (id.clone(), value))
                .ok_or_else(|| bad("resident output missing"))
        })
        .collect()
}
