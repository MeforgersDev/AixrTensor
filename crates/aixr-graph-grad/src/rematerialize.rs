//! Deterministic DAG activation checkpointing using actual native Tape VJPs
//! on individual graph nodes. Retained activation backing is measured at
//! completed operation boundaries, deduplicating physical storage aliases.
//! Temporary CPU kernel scratch and gradient backing are not called activation
//! memory. Graph nodes are re-evaluated only from validated immutable feeds.
use super::*;
mod offload;
use crate::TrainingCancellation;
pub use offload::{OffloadConfig, OffloadStatistics, OffloadedGradients};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct RecomputeConfig {
    /// Graph node IDs retained from the initial forward. Declared outputs
    /// and graph inputs are always retained, and do not require inclusion.
    pub checkpoint_nodes: BTreeSet<String>,
    pub max_recomputed_nodes: usize,
    /// Conservative logical work (not hardware FLOPs).
    pub max_work: u64,
    /// Exact represented backing sampled at node boundaries. Individual
    /// kernels may transiently allocate scratch beyond this logical cap.
    pub max_retained_activation_bytes: usize,
}
impl Default for RecomputeConfig {
    fn default() -> Self {
        Self {
            checkpoint_nodes: BTreeSet::new(),
            max_recomputed_nodes: 100_000,
            max_work: 8_000_000_000,
            max_retained_activation_bytes: usize::MAX,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RecomputeStatistics {
    pub initial_forward_nodes: usize,
    pub recomputed_nodes: usize,
    pub reverse_node_tapes: usize,
    pub peak_node_tape_nodes: usize,
    pub retained_checkpoint_backing_bytes: usize,
    pub peak_activation_backing_bytes: usize,
    pub peak_gradient_backing_bytes: usize,
    pub conservative_work: u64,
}
#[derive(Debug)]
pub struct RecomputedGradients {
    pub outputs: TensorSet,
    pub gradients: GradientReport,
    pub statistics: RecomputeStatistics,
}
type Values = BTreeMap<String, Tensor>;
struct Runner<'a> {
    plan: &'a GraphGrad,
    config: &'a RecomputeConfig,
    cancellation: &'a TrainingCancellation,
    nodes: BTreeMap<String, usize>,
    connected: BTreeSet<String>,
    stats: RecomputeStatistics,
    work_per_sweep: u64,
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
impl Runner<'_> {
    fn check_cancel(&self) -> Result<()> {
        if self.cancellation.is_cancelled() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
    fn charge(&mut self, multiple: u64) -> Result<()> {
        self.check_cancel()?;
        let work = self
            .work_per_sweep
            .checked_mul(multiple)
            .ok_or(Error::Overflow)?;
        self.stats.conservative_work = self
            .stats
            .conservative_work
            .checked_add(work)
            .ok_or(Error::Overflow)?;
        if self.stats.conservative_work
            > self.config.max_work.min(self.plan.limits.max_training_work)
        {
            return Err(Error::Limit("rematerialization work"));
        }
        Ok(())
    }
    fn measure(&mut self, values: &Values, tape: Option<&Tape>) -> Result<()> {
        let bytes = if let Some(t) = tape {
            self.stats.peak_node_tape_nodes = self.stats.peak_node_tape_nodes.max(t.len());
            t.retained_backing_bytes(values.values())?
        } else {
            Tensor::unique_storage_bytes(values.values())?
        };
        self.stats.peak_activation_backing_bytes =
            self.stats.peak_activation_backing_bytes.max(bytes);
        if bytes > self.config.max_retained_activation_bytes {
            return Err(Error::Limit("retained activation backing"));
        }
        Ok(())
    }
    fn lower(
        &mut self,
        idx: usize,
        values: &Values,
        reverse: bool,
    ) -> Result<(Tape, Var, BTreeMap<String, Var>)> {
        self.check_cancel()?;
        let node = &self.plan.graph.nodes[idx];
        let mut tape = Tape::new();
        let mut leaves = BTreeMap::new();
        let mut args = reserve(node.inputs.len())?;
        for id in &node.inputs {
            let v = if let Some(v) = leaves.get(id) {
                Var::clone(v)
            } else {
                let value = values
                    .get(id)
                    .ok_or_else(|| invalid("missing rematerialized operand"))?;
                let v = tape.leaf(value.clone(), reverse && self.connected.contains(id))?;
                leaves.insert(id.clone(), v.clone());
                v
            };
            args.push(v);
        }
        let v = lowering::lower(
            &mut tape,
            node,
            &args,
            &self.plan.validated,
            &self.plan.limits,
        )?;
        if tape.len() > self.plan.expansion.tape_nodes {
            return Err(Error::Limit("rematerialized tape nodes"));
        }
        let t = tape.value(&v)?;
        let expected = &self.plan.validated.values[&node.id];
        if t.shape() != expected.shape
            || t.dtype() != expected.dtype.core()
            || t.numel() != expected.elements
            || t.is_contiguous() != expected.contiguous
        {
            return Err(invalid("rematerialized result metadata mismatch"));
        }
        finite(t, &node.id)?;
        self.measure(values, Some(&tape))?;
        Ok((tape, v, leaves))
    }
    fn evaluate(
        &mut self,
        mut values: Values,
        needed: &BTreeSet<usize>,
        keep: &BTreeSet<String>,
        initial: bool,
    ) -> Result<Values> {
        // Count the actual input occurrences for the selected sub-DAG.
        // Checkpoints and targets have pinned liveness.
        let mut uses = BTreeMap::<String, usize>::new();
        for &idx in needed {
            for id in &self.plan.graph.nodes[idx].inputs {
                let n = uses.entry(id.clone()).or_default();
                *n = add(*n, 1)?;
            }
        }
        self.measure(&values, None)?;
        for &idx in &self.plan.validated.node_order {
            if !needed.contains(&idx) {
                continue;
            }
            if initial {
                self.stats.initial_forward_nodes = add(self.stats.initial_forward_nodes, 1)?;
            } else {
                self.stats.recomputed_nodes = add(self.stats.recomputed_nodes, 1)?;
                if self.stats.recomputed_nodes > self.config.max_recomputed_nodes {
                    return Err(Error::Limit("rematerialized node count"));
                }
            }
            let (tape, v, _) = self.lower(idx, &values, false)?;
            let node = &self.plan.graph.nodes[idx];
            let out = tape.value(&v)?.clone();
            drop(tape);
            for input in &node.inputs {
                let left = uses.get_mut(input).expect("counted operand");
                *left -= 1;
                if *left == 0 && !keep.contains(input) {
                    values.remove(input);
                }
            }
            if keep.contains(&node.id) || uses.get(&node.id).is_some_and(|n| *n != 0) {
                values.insert(node.id.clone(), out);
            }
        }
        self.measure(&values, None)?;
        Ok(values)
    }
    fn replay_operands(&mut self, saved: &Values, idx: usize) -> Result<Values> {
        let mut needed = BTreeSet::new();
        let mut stack = self.plan.graph.nodes[idx].inputs.clone();
        while let Some(id) = stack.pop() {
            if saved.contains_key(&id) {
                continue;
            }
            let producer = *self
                .nodes
                .get(&id)
                .ok_or_else(|| invalid("unsaved graph input"))?;
            if needed.insert(producer) {
                // Keep temporary traversal metadata bounded by the same
                // native graph admission limits; no recursive call stack.
                stack.extend(self.plan.graph.nodes[producer].inputs.iter().cloned());
            }
        }
        if needed.is_empty() {
            return Ok(saved.clone());
        }
        self.charge(1)?; // upper-bound each replay by full forward work.
        let mut keep: BTreeSet<_> = saved.keys().cloned().collect();
        keep.extend(self.plan.graph.nodes[idx].inputs.iter().cloned());
        self.evaluate(saved.clone(), &needed, &keep, false)
    }
    fn reverse(
        &mut self,
        saved: &Values,
        seed: OutputSeed<'_>,
    ) -> Result<BTreeMap<String, Tensor>> {
        let mut adjoints = BTreeMap::<String, Tensor>::new();
        if !self.connected.contains(seed.id) {
            return Ok(adjoints);
        }
        let output = &saved[seed.id];
        let seed_tensor = match seed.seed {
            Some(t) if t.shape() == output.shape() && t.dtype() == output.dtype() => {
                finite(t, "rematerialized seed")?;
                if t.storage_len() > self.plan.limits.graph.max_elements {
                    return Err(Error::Limit("seed storage"));
                }
                t.clone()
            }
            Some(_) => return Err(invalid("seed metadata mismatch")),
            None if output.shape().is_empty() => Tensor::ones(&[], output.dtype())?,
            None => return Err(invalid("implicit seed requires scalar output")),
        };
        adjoints.insert(seed.id.to_owned(), seed_tensor);
        self.charge(3)?; // full native backward estimate for this reverse seed.
        for &idx in self.plan.validated.node_order.iter().rev() {
            self.check_cancel()?;
            let node = &self.plan.graph.nodes[idx];
            let Some(seed) = adjoints.remove(&node.id) else {
                continue;
            };
            let values = self.replay_operands(saved, idx)?;
            let (tape, out, leaves) = self.lower(idx, &values, true)?;
            let results = tape.backward_with_seed(&out, &seed)?;
            self.stats.reverse_node_tapes = add(self.stats.reverse_node_tapes, 1)?;
            for (id, var) in leaves {
                if let Some(g) = results.get(&var)? {
                    let value = if let Some(old) = adjoints.remove(&id) {
                        ops::add(&old, g)?
                    } else {
                        g.clone()
                    };
                    finite(&value, &id)?;
                    adjoints.insert(id, value);
                }
            }
            let bytes = Tensor::unique_storage_bytes(adjoints.values())?;
            self.stats.peak_gradient_backing_bytes =
                self.stats.peak_gradient_backing_bytes.max(bytes);
        }
        Ok(adjoints)
    }
}
impl GraphGrad {
    /// Run a native forward and backward with explicit checkpointing.
    /// Independent mini-tapes are released after each node VJP; repeated
    /// input IDs share a leaf, preserving alias/gradient multiplicity.
    /// Shared DAG ancestors are recomputed once within each local replay.
    pub fn backward_recomputed(
        &self,
        external: &TensorSet,
        seeds: &[OutputSeed<'_>],
        config: &RecomputeConfig,
        cancellation: &TrainingCancellation,
    ) -> Result<RecomputedGradients> {
        if seeds.is_empty() {
            return Err(invalid("no output seeds"));
        }
        self.check_work(seeds.len())?;
        self.validate_feed(external)?;
        let mut nodes = BTreeMap::new();
        let mut connected = self.trainable.clone();
        for &idx in &self.validated.node_order {
            let node = &self.graph.nodes[idx];
            nodes.insert(node.id.clone(), idx);
            if node.inputs.iter().any(|id| connected.contains(id)) {
                connected.insert(node.id.clone());
            }
        }
        for id in &config.checkpoint_nodes {
            if !nodes.contains_key(id) {
                return Err(invalid("unknown checkpoint node"));
            }
        }
        let mut seen = BTreeSet::new();
        for seed in seeds {
            if !self.graph.outputs.contains(&seed.id.to_owned()) || !seen.insert(seed.id) {
                return Err(invalid("undeclared or duplicate output seed"));
            }
            let info = &self.validated.values[seed.id];
            match seed.seed {
                Some(t) if t.shape() == info.shape && t.dtype() == info.dtype.core() => {
                    if t.storage_len() > self.limits.graph.max_elements {
                        return Err(Error::Limit("seed storage"));
                    }
                    finite(t, "seed")?;
                }
                Some(_) => return Err(invalid("seed metadata mismatch")),
                None if !info.shape.is_empty() => {
                    return Err(invalid("implicit seed requires scalar output"));
                }
                None => {}
            }
        }
        let initial = resolve_inputs(&self.graph, external, &self.limits.graph)?
            .into_iter()
            .map(|(id, v)| {
                let t = from_data(&v)?;
                finite(&t, &id)?;
                Ok((id, t))
            })
            .collect::<Result<Values>>()?;
        let mut keep: BTreeSet<_> = initial.keys().cloned().collect();
        keep.extend(config.checkpoint_nodes.iter().cloned());
        keep.extend(self.graph.outputs.iter().cloned());
        let mut runner = Runner {
            plan: self,
            config,
            cancellation,
            nodes,
            connected,
            stats: RecomputeStatistics::default(),
            work_per_sweep: self
                .validated
                .estimated_scalar_work
                .checked_add(
                    u64::try_from(self.validated.total_logical_elements)
                        .map_err(|_| Error::Overflow)?,
                )
                .and_then(|x| x.checked_add(u64::try_from(self.expansion.logical_elements).ok()?))
                .ok_or(Error::Overflow)?,
        };
        runner.charge(1)?;
        let selected = self
            .validated
            .node_order
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        let saved = runner.evaluate(initial, &selected, &keep, true)?;
        runner.stats.retained_checkpoint_backing_bytes =
            Tensor::unique_storage_bytes(saved.values())?;
        let outputs = self
            .graph
            .outputs
            .iter()
            .map(|id| Ok((id.clone(), to_data(&saved[id])?)))
            .collect::<Result<_>>()?;
        let mut trainable: BTreeMap<String, Option<Tensor>> =
            self.trainable.iter().map(|id| (id.clone(), None)).collect();
        let mut reverse_passes = 0;
        for seed in seeds {
            if !runner.connected.contains(seed.id) {
                continue;
            }
            reverse_passes += 1;
            let adjoints = runner.reverse(
                &saved,
                OutputSeed {
                    id: seed.id,
                    seed: seed.seed,
                },
            )?;
            for (id, target) in &mut trainable {
                if let Some(g) = adjoints.get(id) {
                    let value = if let Some(previous) = target.as_ref() {
                        ops::add(previous, g)?
                    } else {
                        g.clone()
                    };
                    finite(&value, id)?;
                    *target = Some(value);
                }
            }
        }
        Ok(RecomputedGradients {
            outputs,
            gradients: GradientReport {
                trainable,
                reverse_passes,
                tape_nodes: runner.stats.peak_node_tape_nodes,
            },
            statistics: runner.stats,
        })
    }
}
impl Forward<'_> {
    /// Store-all native Tape baseline, using the same represented unique
    /// backing byte measurement as rematerialization.
    pub fn retained_activation_backing_bytes(&self) -> Result<usize> {
        Ok(self.tape.retained_backing_bytes(std::iter::empty())?)
    }
}
