use crate::error::{limit, reserve};
use crate::{
    eval, range, DomainPolicy, FormulaError, FormulaSpec, InputSpec, Interval, Limits, Node,
    NodeId, Operation, Result, Type, Value,
};
use std::collections::HashMap;

pub use crate::range::DomainGuard;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileOptions {
    pub cse: bool,
    pub constant_fold: bool,
    pub policy: DomainPolicy,
}
impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            cse: true,
            constant_fold: true,
            policy: DomainPolicy::Checked,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CompilationStats {
    pub original_nodes: usize,
    pub dead_original_nodes: usize,
    pub live_original_nodes: usize,
    pub folded_operations: usize,
    pub cse_hits: usize,
    pub dead_after_folding: usize,
    pub executable_nodes: usize,
    pub executable_operations: usize,
    pub executable_numeric_operations: usize,
    pub proven_domain_guards: usize,
    pub runtime_domain_guards: usize,
    pub impossible_domain_guards: usize,
}

#[derive(Debug)]
pub struct CompiledFormula {
    pub(crate) inputs: Vec<InputSpec>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) float_dependencies: Vec<bool>,
    pub(crate) outputs: Vec<NodeId>,
    pub(crate) options: CompileOptions,
    pub(crate) limits: Limits,
    stats: CompilationStats,
    // One record for each mathematically guarded original reachable op.
    guards: Vec<(NodeId, DomainGuard)>,
}

fn marks(len: usize, outputs: &[NodeId], nodes: &[Node]) -> Result<Vec<bool>> {
    let mut live = reserve(len, "liveness bitmap")?;
    live.resize(len, false);
    for output in outputs {
        live[output.0] = true;
    }
    // The graph was verified topological. Reverse propagation marks all
    // dependencies without recursion or a duplicate-edge stack.
    for i in (0..len).rev() {
        if live[i] {
            for input in nodes[i].op.operands().into_iter().flatten() {
                live[input.0] = true;
            }
        }
    }
    Ok(live)
}
fn empty_mapping(len: usize) -> Result<Vec<Option<NodeId>>> {
    let mut map = reserve(len, "lowering map")?;
    map.resize(len, None);
    Ok(map)
}
fn mapped(map: &[Option<NodeId>], id: NodeId) -> Result<NodeId> {
    map.get(id.0)
        .and_then(|x| *x)
        .ok_or_else(|| FormulaError::Graph {
            node: Some(id.0),
            message: "missing lowered node".into(),
        })
}
fn is_operation(op: Operation) -> bool {
    !matches!(op, Operation::Input(_) | Operation::Constant(_))
}

impl FormulaSpec {
    /// Verify the complete raw IR, lower only output-reachable nodes,
    /// optionally fold pure constant operations and merge exactly equivalent
    /// instructions, then remove newly dead instructions. No algebraic
    /// reassociation or commutative operand sorting is performed.
    pub fn compile(&self, options: CompileOptions, limits: Limits) -> Result<CompiledFormula> {
        self.verify(limits)?;
        let live = marks(self.nodes.len(), &self.outputs, &self.nodes)?;
        let live_count = live.iter().filter(|&&x| x).count();
        let mut stats = CompilationStats {
            original_nodes: self.nodes.len(),
            dead_original_nodes: self.nodes.len() - live_count,
            live_original_nodes: live_count,
            ..Default::default()
        };
        let mut lowered: Vec<Node> = reserve(live_count, "lowered instructions")?;
        let mut intervals: Vec<Option<Interval>> = reserve(live_count, "interval analysis")?;
        let mut mapping = empty_mapping(self.nodes.len())?;
        let mut known: HashMap<Node, NodeId> = HashMap::new();
        if options.cse {
            known
                .try_reserve(live_count)
                .map_err(|_| FormulaError::Allocation("CSE table"))?;
        }
        let mut guards = reserve(live_count, "domain guard report")?;

        for (index, node) in self.nodes.iter().enumerate() {
            if !live[index] {
                continue;
            }
            let mut op = node.op.remap(|id| mapped(&mapping, id))?;
            let guard = range::guard(op, |id| intervals[id.0]);
            if guard != DomainGuard::NotApplicable {
                guards.push((NodeId(index), guard));
                match guard {
                    DomainGuard::Proven => stats.proven_domain_guards += 1,
                    DomainGuard::Runtime => stats.runtime_domain_guards += 1,
                    DomainGuard::Impossible => {
                        stats.impossible_domain_guards += 1;
                        if options.policy == DomainPolicy::Checked {
                            return Err(FormulaError::Domain {
                                node: index,
                                message:
                                    "declared input interval proves an invalid operation domain"
                                        .into(),
                            });
                        }
                    }
                    DomainGuard::NotApplicable => {}
                }
            }
            if let Operation::Constant(value) = op {
                eval::checked_value(value, options.policy, index)?;
            }
            if options.constant_fold
                && is_operation(op)
                && op
                    .operands()
                    .into_iter()
                    .flatten()
                    .all(|id| matches!(lowered[id.0].op, Operation::Constant(_)))
            {
                let value = eval::operation(
                    op,
                    &[],
                    |id| match lowered[id.0].op {
                        Operation::Constant(v) => Ok(v),
                        _ => Err(FormulaError::Graph {
                            node: Some(index),
                            message: "nonconstant in folding operands".into(),
                        }),
                    },
                    options.policy,
                    index,
                )?;
                if value.ty() != node.ty {
                    return Err(FormulaError::Type {
                        node: Some(index),
                        message: "constant fold type mismatch".into(),
                    });
                }
                op = Operation::Constant(value);
                stats.folded_operations += 1;
            }
            let instruction = Node { ty: node.ty, op };
            if options.cse {
                if let Some(&existing) = known.get(&instruction) {
                    mapping[index] = Some(existing);
                    stats.cse_hits += 1;
                    continue;
                }
            }
            let id = NodeId(lowered.len());
            let r = range::infer_range(op, node.ty, &self.inputs, |id| intervals[id.0]);
            lowered.push(instruction);
            intervals.push(r);
            mapping[index] = Some(id);
            if options.cse {
                known.insert(instruction, id);
            }
        }
        let before_outputs = self
            .outputs
            .iter()
            .map(|id| mapped(&mapping, *id))
            .collect::<Result<Vec<_>>>()?;
        // Constant folds may render materialized constants/branches dead.
        // A second output-driven slice preserves observed strict semantics.
        let keep = marks(lowered.len(), &before_outputs, &lowered)?;
        let kept = keep.iter().filter(|&&x| x).count();
        stats.dead_after_folding = lowered.len() - kept;
        let mut nodes = reserve(kept, "final instructions")?;
        let mut final_map = empty_mapping(lowered.len())?;
        for (i, node) in lowered.into_iter().enumerate() {
            if !keep[i] {
                continue;
            }
            let op = node.op.remap(|id| mapped(&final_map, id))?;
            final_map[i] = Some(NodeId(nodes.len()));
            nodes.push(Node { ty: node.ty, op });
        }
        let outputs = before_outputs
            .into_iter()
            .map(|id| mapped(&final_map, id))
            .collect::<Result<Vec<_>>>()?;
        stats.executable_nodes = nodes.len();
        stats.executable_operations = nodes.iter().filter(|n| is_operation(n.op)).count();
        stats.executable_numeric_operations = nodes
            .iter()
            .filter(|n| n.ty.is_float() && is_operation(n.op))
            .count();
        let mut float_dependencies = reserve(nodes.len(), "floating input dependency bitmap")?;
        for node in &nodes {
            let depends = if !node.ty.is_float() {
                false
            } else {
                match node.op {
                    Operation::Input(_) => true,
                    Operation::Constant(_) => false,
                    Operation::Unary { x, .. } | Operation::Cast { input: x, .. } => {
                        float_dependencies[x.0]
                    }
                    Operation::Binary { a, b, .. } => {
                        float_dependencies[a.0] || float_dependencies[b.0]
                    }
                    Operation::Select {
                        when_true,
                        when_false,
                        ..
                    } => float_dependencies[when_true.0] || float_dependencies[when_false.0],
                    _ => false,
                }
            };
            float_dependencies.push(depends);
        }
        Ok(CompiledFormula {
            inputs: self.inputs.clone(),
            nodes,
            float_dependencies,
            outputs,
            options,
            limits,
            stats,
            guards,
        })
    }
}

impl CompiledFormula {
    pub fn stats(&self) -> &CompilationStats {
        &self.stats
    }
    pub fn instructions(&self) -> &[Node] {
        &self.nodes
    }
    pub fn outputs(&self) -> &[NodeId] {
        &self.outputs
    }
    pub fn inputs(&self) -> &[InputSpec] {
        &self.inputs
    }
    pub fn options(&self) -> CompileOptions {
        self.options
    }
    pub fn output_types(&self) -> impl ExactSizeIterator<Item = Type> + '_ {
        self.outputs.iter().map(|id| self.nodes[id.0].ty)
    }
    /// Guard records refer to original graph indices, even if the instruction
    /// was subsequently folded or deduplicated.
    pub fn domain_guards(&self) -> &[(NodeId, DomainGuard)] {
        &self.guards
    }

    pub(crate) fn work(&self, rows: usize, multiplier: usize) -> Result<()> {
        limit("batch rows", rows, self.limits.max_batch_rows)?;
        let per_row = self
            .nodes
            .len()
            .checked_add(self.inputs.len())
            .and_then(|n| n.checked_add(self.outputs.len()))
            .ok_or(FormulaError::Overflow)?;
        let total = per_row
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(multiplier))
            .ok_or(FormulaError::Overflow)?;
        limit("estimated evaluator work", total, self.limits.max_work)
    }

    pub(crate) fn forward_values(&self, inputs: &[Value]) -> Result<Vec<Value>> {
        eval::validate_inputs(&self.inputs, inputs, self.options.policy)?;
        eval::evaluate_nodes(&self.nodes, inputs, self.options.policy)
    }

    pub fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>> {
        self.work(1, 1)?;
        let values = self.forward_values(inputs)?;
        Ok(self.outputs.iter().map(|id| values[id.0]).collect())
    }

    /// Independently evaluate each row with one checked aggregate work
    /// estimate. A failing row returns an error, not partial successful data.
    pub fn evaluate_batch(&self, rows: &[Vec<Value>]) -> Result<Vec<Vec<Value>>> {
        self.work(rows.len(), 1)?;
        let mut result = reserve(rows.len(), "batch outputs")?;
        for input in rows {
            let values = self.forward_values(input)?;
            result.push(self.outputs.iter().map(|id| values[id.0]).collect());
        }
        Ok(result)
    }
}
