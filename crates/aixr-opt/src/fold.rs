use crate::optimizer::{FoldEvent, FoldSkip, OptimizationOptions};
use crate::{OptError, Result};
use aixr_graph::{
    schema::{Graph, Input, Limits, Node, Operation, TensorSet},
    validate::{validate, ValueInfo},
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(crate) struct FoldBudget {
    pub folded_bytes: usize,
    pub charged_work: u64,
}

/// Borrow the optimizer's existing declarations instead of retaining a
/// second copy of every inline tensor payload in the constant table.
pub(crate) struct ConstantLookup<'a> {
    pub declarations: &'a [Input],
    pub indices: &'a BTreeMap<String, usize>,
}

impl ConstantLookup<'_> {
    fn get(&self, id: &str) -> Option<&Input> {
        self.indices
            .get(id)
            .and_then(|&index| self.declarations.get(index))
    }
}

pub(crate) enum FoldAttempt {
    /// Not all arguments are compile-time constants, or the operation is
    /// intentionally outside the folding allowlist.
    NotApplicable,
    Skipped(FoldSkip),
    Folded {
        input: Input,
        event: FoldEvent,
    },
}

fn skipped(node: &Node, reason: impl Into<String>) -> FoldAttempt {
    FoldAttempt::Skipped(FoldSkip {
        node_id: node.id.clone(),
        reason: reason.into(),
    })
}

/// Fold only operations whose graph-visible result has ordinary materialized
/// storage. Views, identical casts, no-axis reductions, nonfinite constants
/// and domain errors are preserved rather than canonicalizing away layout or
/// floating-point categories.
#[allow(unreachable_patterns)]
fn eligible(node: &Node, constants: &ConstantLookup<'_>) -> bool {
    use Operation::*;
    match node.op {
        Add | Sub | Mul | Div | Matmul | Neg | Abs | Exp | Log | Sqrt | Relu | Sigmoid | Tanh
        | Softmax | Maximum | Minimum | Equal | Greater | Silu | Clamp | LogSoftmax | Concat
        | Stack => true,
        Sum | Mean | Max | Min | LogSumExp => node
            .attrs
            .axes
            .as_ref()
            .is_some_and(|axes| !axes.is_empty()),
        Cast => constants
            .get(&node.inputs[0])
            .is_some_and(|input| Some(input.dtype) != node.attrs.dtype),
        Reshape | Permute | Transpose | BroadcastTo | Slice | Contiguous => false,
        // Future operations require a deliberate folding policy.
        _ => false,
    }
}

/// Evaluate one typed node with the actual CPU graph executor. Its temporary
/// graph has bounded inline constants only; no external I/O, no Python and
/// no guessed arithmetic. Validation and runtime metadata checks remain on.
pub(crate) fn try_fold(
    node: &Node,
    constants: &ConstantLookup<'_>,
    expected: &ValueInfo,
    limits: &Limits,
    options: &OptimizationOptions,
    budget: &mut FoldBudget,
) -> Result<FoldAttempt> {
    if !node.inputs.iter().all(|id| constants.get(id).is_some()) || !eligible(node, constants) {
        return Ok(FoldAttempt::NotApplicable);
    }
    if constants.declarations.len() >= limits.max_inputs {
        return Ok(skipped(node, "folded input would exceed graph input limit"));
    }
    if expected.elements > options.max_fold_elements {
        return Ok(skipped(
            node,
            "folded value exceeds per-node element budget",
        ));
    }
    let Some(output_bytes) = expected.elements.checked_mul(expected.dtype.byte_size()) else {
        return Ok(skipped(node, "folded output byte count overflow"));
    };
    let Some(next_bytes) = budget.folded_bytes.checked_add(output_bytes) else {
        return Ok(skipped(node, "cumulative folded byte count overflow"));
    };
    if next_bytes > options.max_folded_bytes {
        return Ok(skipped(node, "cumulative folded payload budget exceeded"));
    }
    // Inline inputs have dense row-major metadata, so replacing the result
    // with a constant is safe only when *exact* strides are preserved.
    let canonical = match aixr_core::Layout::contiguous(&expected.shape) {
        Ok(layout) => layout,
        Err(error) => {
            return Ok(skipped(
                node,
                format!("constant result layout unavailable: {error}"),
            ))
        }
    };
    if !expected.contiguous || expected.strides != canonical.strides() {
        return Ok(skipped(
            node,
            "constant replacement would change output layout",
        ));
    }

    let unique: BTreeSet<_> = node.inputs.iter().map(String::as_str).collect();
    let mut input_elements = 0usize;
    let mut inputs = Vec::with_capacity(unique.len());
    for id in unique {
        let input = constants
            .get(id)
            .ok_or_else(|| OptError::Invariant(format!("compile-time input absent: {id}")))?;
        let data = input
            .data
            .as_ref()
            .ok_or_else(|| OptError::Invariant(format!("compile-time input missing data: {id}")))?;
        let Some(next) = input_elements.checked_add(data.len()) else {
            return Ok(skipped(node, "constant argument element count overflow"));
        };
        if next > options.max_fold_input_elements {
            return Ok(skipped(node, "constant argument element budget exceeded"));
        }
        input_elements = next;
        inputs.push(input);
    }
    // JSON Scalar deliberately does not preserve NaN payload bits. Leave
    // such expressions at runtime rather than serializing their payload or
    // sign into an apparently equivalent constant.
    if inputs.iter().any(|input| {
        input
            .data
            .as_ref()
            .is_none_or(|data| data.iter().any(|scalar| !scalar.value().is_finite()))
    }) {
        return Ok(skipped(
            node,
            "nonfinite compile-time argument preserved at runtime",
        ));
    }
    let mini = Graph {
        version: 1,
        inputs: inputs.into_iter().cloned().collect(),
        nodes: vec![node.clone()],
        outputs: vec![node.id.clone()],
    };
    let validation = match validate(&mini, limits) {
        Ok(validation) => validation,
        Err(error) => {
            return Ok(skipped(
                node,
                format!("constant subgraph validation: {error}"),
            ))
        }
    };
    if validation.values.get(&node.id) != Some(expected) {
        return Ok(skipped(
            node,
            "constant subgraph layout or dtype differs from original inference",
        ));
    }
    let work = validation.estimated_scalar_work;
    let Some(next_work) = budget.charged_work.checked_add(work) else {
        return Ok(skipped(node, "cumulative folding work count overflow"));
    };
    if work > options.max_fold_node_work || next_work > options.max_fold_total_work {
        return Ok(skipped(node, "constant evaluator work budget exceeded"));
    }
    // Charge attempted execution even if it fails or yields a nonfinite
    // result, so repeated unsuccessful folds cannot evade the work budget.
    budget.charged_work = next_work;
    let mut report = match aixr_graph::execute(&mini, &TensorSet::new(), limits) {
        Ok(report) => report,
        Err(error) => {
            return Ok(skipped(
                node,
                format!("constant evaluation preserved runtime operation: {error}"),
            ))
        }
    };
    let Some(output) = report.outputs.remove(&node.id) else {
        return Ok(skipped(
            node,
            "constant evaluation did not return requested value",
        ));
    };
    if output.shape != expected.shape
        || output.dtype != expected.dtype
        || output.data.len() != expected.elements
    {
        return Ok(skipped(
            node,
            "constant output metadata differs from validated graph",
        ));
    }
    if output.data.iter().any(|scalar| !scalar.value().is_finite()) {
        return Ok(skipped(
            node,
            "nonfinite compile-time result preserved at runtime",
        ));
    }
    budget.folded_bytes = next_bytes;
    Ok(FoldAttempt::Folded {
        input: Input {
            id: node.id.clone(),
            shape: output.shape,
            dtype: output.dtype,
            data: Some(output.data),
        },
        event: FoldEvent {
            node_id: node.id.clone(),
            elements: expected.elements,
            payload_bytes: output_bytes,
            estimated_scalar_work: work,
            retained_in_graph: true,
        },
    })
}
