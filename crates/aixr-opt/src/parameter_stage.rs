//! Native CPU parameter-only transformation extraction across independent
//! module entry points. All graphs are verified before lifting; checked and
//! quantization boundaries remain in their original runtime dependency order.
//! Versioned immutable preparation is explicit and never silently repeated
//! during inference. Logical payload limits are not process RSS estimates.
use crate::{
    typed::{effect, Effect},
    OptError, Result,
};
use aixr_typed_graph as tg;
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

fn err(e: impl ToString) -> OptError {
    OptError::Invariant(e.to_string())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or(OptError::ArithmeticOverflow("parameter stage bytes/count"))
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParameterStageLimits {
    pub max_entries: usize,
    pub max_combined_nodes: usize,
    pub max_module_graph_bytes: usize,
    pub max_key_bytes: usize,
    pub max_parameter_bytes: usize,
    pub max_prepared_bytes: usize,
    pub max_transform_work: u64,
}
impl Default for ParameterStageLimits {
    fn default() -> Self {
        Self {
            max_entries: 16,
            max_combined_nodes: 4096,
            max_module_graph_bytes: 16 << 20,
            max_key_bytes: 16 << 20,
            max_parameter_bytes: 64 << 20,
            max_prepared_bytes: 128 << 20,
            max_transform_work: 100_000_000,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EntryPlan {
    pub name: String,
    pub original_nodes: usize,
    pub runtime_nodes: usize,
    /// Original local node -> shared transformed native output.
    pub lifted_outputs: BTreeMap<String, String>,
    pub retained_parameter_inputs: Vec<String>,
    pub runtime_inputs: Vec<String>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ParameterPlanReport {
    pub entries: Vec<EntryPlan>,
    pub candidate_nodes: usize,
    pub unique_transform_nodes: usize,
    pub deduplicated_transform_nodes: usize,
    pub unique_transformed_outputs: usize,
    pub transformed_payload_bytes: usize,
    pub transform_admission_work: u64,
    pub transform_admission_logical_bytes: usize,
    pub canonical_key_bytes: usize,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ParameterStageStats {
    pub preparation_count: u64,
    pub preparation_hits: u64,
    pub preparation_rejections: u64,
    pub executed_transform_nodes: u64,
    pub runtime_calls: u64,
    pub runtime_failures: u64,
    pub current_version: Option<u64>,
    pub retained_parameter_bytes: usize,
    pub retained_transformed_bytes: usize,
}
struct Entry {
    graph: tg::ValidatedGraph,
    plan: EntryPlan,
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct MetaKey {
    shape: Vec<usize>,
    dtype: u8,
}
impl From<&tg::ValueInfo> for MetaKey {
    fn from(v: &tg::ValueInfo) -> Self {
        Self {
            shape: v.shape.clone(),
            dtype: match v.dtype {
                tg::DType::F32 => 1,
                tg::DType::F64 => 2,
                tg::DType::I32 => 3,
                tg::DType::I64 => 4,
                tg::DType::U8 => 5,
                tg::DType::Bool => 6,
            },
        }
    }
}
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ExpressionKey {
    op: Vec<u8>,
    args: Vec<String>,
    meta: MetaKey,
}
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ConstKey {
    data: Vec<u8>,
    meta: MetaKey,
}
#[derive(Clone)]
struct CanonicalValue {
    id: String,
    depends_parameter: bool,
}
/// This snapshot cannot be fabricated, modified or accepted by another
/// module. A live lease (including an executing caller) prevents replacement
/// of its generation, bounding retained bytes and ensuring stable parameters.
#[derive(Clone)]
pub struct PreparedParameters(Arc<PreparedState>);
struct PreparedState {
    version: u64,
    parameters: tg::BinaryTensorSet,
    transformed: tg::BinaryTensorSet,
}
impl PreparedParameters {
    pub fn version(&self) -> u64 {
        self.0.version
    }
    pub fn transformed_outputs(&self) -> usize {
        self.0.transformed.len()
    }
    pub fn retained_parameter_bytes(&self) -> usize {
        self.0.parameters.values().map(|x| x.bytes.len()).sum()
    }
    pub fn retained_transformed_bytes(&self) -> usize {
        self.0.transformed.values().map(|x| x.bytes.len()).sum()
    }
}
#[derive(Default)]
struct State {
    current: Option<Arc<PreparedState>>,
    stats: ParameterStageStats,
}
pub struct ParameterModule {
    entries: BTreeMap<String, Entry>,
    transform: tg::ValidatedGraph,
    parameters: BTreeMap<String, (String, tg::ValueInfo)>,
    limits: tg::Limits,
    policy: ParameterStageLimits,
    report: ParameterPlanReport,
    state: Mutex<State>,
}

fn graph_bytes(g: &tg::Graph) -> Result<usize> {
    Ok(serde_json::to_vec(g).map_err(err)?.len())
}
fn charge_key(total: &mut usize, bytes: usize, cap: usize) -> Result<()> {
    *total = add(*total, bytes)?;
    if *total > cap {
        return Err(err("parameter canonical key budget exceeded"));
    }
    Ok(())
}
fn names_bytes(names: &[String]) -> Result<usize> {
    names
        .iter()
        .try_fold(0usize, |n, id| add(n, add(32, id.len())?))
}
fn meta_bytes(meta: &MetaKey) -> Result<usize> {
    add(
        64,
        meta.shape
            .len()
            .checked_mul(8)
            .ok_or(OptError::ArithmeticOverflow("parameter metadata"))?,
    )
}
fn actual_binary_matches(lit: &tg::BinaryLiteral, v: &tg::ValueInfo) -> bool {
    lit.shape == v.shape && lit.dtype == v.dtype && lit.bytes.len() == v.logical_bytes
}
impl ParameterModule {
    /// Named immutable module compile. Parameter names refer to external
    /// graph inputs; identical names in different entries must have equal
    /// verified shape/dtype. Ordered structural keys deduplicate actual
    /// parameter-only native work across entries even when local IDs differ.
    pub fn compile(
        graphs: BTreeMap<String, tg::Graph>,
        parameter_names: BTreeSet<String>,
        limits: tg::Limits,
        policy: ParameterStageLimits,
    ) -> Result<Self> {
        if graphs.is_empty()
            || parameter_names.is_empty()
            || graphs.len() > policy.max_entries
            || policy.max_combined_nodes == 0
            || policy.max_key_bytes == 0
            || policy.max_module_graph_bytes == 0
        {
            return Err(err("invalid parameter module limits/input"));
        }
        let mut source_bytes = 0usize;
        let mut declared = BTreeMap::<String, tg::ValueInfo>::new();
        let mut verified = BTreeMap::new();
        for (name, g) in &graphs {
            if name.is_empty() || name.len() > limits.max_id_bytes || name.contains('\0') {
                return Err(err("invalid entry identity"));
            }
            source_bytes = add(source_bytes, graph_bytes(g)?)?;
            if source_bytes > policy.max_module_graph_bytes {
                return Err(err("parameter module graph byte budget"));
            }
            let v = tg::validate(g, &limits).map_err(err)?;
            for input in &g.inputs {
                if !parameter_names.contains(&input.id) {
                    continue;
                }
                if input.constant.is_some() {
                    return Err(err("parameter cannot shadow constant"));
                }
                let info = v.values()[&input.id].clone();
                if declared.get(&input.id).is_some_and(|old| old != &info) {
                    return Err(err("shared parameter signature mismatch"));
                }
                declared.insert(input.id.clone(), info);
            }
            verified.insert(name.clone(), v);
        }
        if declared.len() != parameter_names.len() {
            return Err(err("undeclared module parameter"));
        }
        let raw_bytes = declared
            .values()
            .try_fold(0usize, |sum, v| add(sum, v.logical_bytes))?;
        if raw_bytes > policy.max_parameter_bytes || raw_bytes > policy.max_prepared_bytes {
            return Err(err("parameter payload budget"));
        }
        let mut parameters = BTreeMap::new();
        let mut transform = tg::Graph {
            version: 1,
            inputs: vec![],
            nodes: vec![],
            outputs: vec![],
        };
        for (i, (name, v)) in declared.into_iter().enumerate() {
            let id = format!("parameter_{i}");
            transform.inputs.push(tg::Input {
                id: id.clone(),
                shape: v.shape.clone(),
                dtype: v.dtype,
                constant: None,
            });
            parameters.insert(name, (id, v));
        }
        let mut constants = BTreeMap::<ConstKey, String>::new();
        let mut expressions = BTreeMap::<ExpressionKey, String>::new();
        let mut entry_plans = BTreeMap::new();
        let mut output_ids = BTreeSet::new();
        let mut key_bytes = 0usize;
        let mut candidates = 0usize;
        let mut lifted_parameter_output = false;
        for (name, g) in graphs {
            let v = &verified[&name];
            let mut canon = BTreeMap::<String, CanonicalValue>::new();
            for input in &g.inputs {
                if let Some((id, _)) = parameters.get(&input.id) {
                    canon.insert(
                        input.id.clone(),
                        CanonicalValue {
                            id: id.clone(),
                            depends_parameter: true,
                        },
                    );
                } else if let Some(data) = &input.constant {
                    // JSON source constants are exactly the typed graph's
                    // validated canonical value representation (including
                    // -0.0 and the explicitly supported special tokens).
                    let key = ConstKey {
                        data: serde_json::to_vec(data).map_err(err)?,
                        meta: MetaKey::from(&v.values()[&input.id]),
                    };
                    let id = if let Some(existing) = constants.get(&key) {
                        existing.clone()
                    } else {
                        charge_key(
                            &mut key_bytes,
                            add(key.data.len(), meta_bytes(&key.meta)?)?,
                            policy.max_key_bytes,
                        )?;
                        let id = format!("constant_{}", constants.len());
                        transform.inputs.push(tg::Input {
                            id: id.clone(),
                            shape: input.shape.clone(),
                            dtype: input.dtype,
                            constant: Some(data.clone()),
                        });
                        constants.insert(key, id.clone());
                        id
                    };
                    canon.insert(
                        input.id.clone(),
                        CanonicalValue {
                            id,
                            depends_parameter: false,
                        },
                    );
                }
            }
            let mut lifted = BTreeMap::<String, CanonicalValue>::new();
            let mut retained = Vec::new();
            for &idx in v.order() {
                let node = &g.nodes[idx];
                // No checked-domain, indexing, uncertain operation or QDQ
                // boundary moves from the original runtime path.
                let eligible = effect(&node.op) == Effect::TotalImmutable
                    && node.inputs.iter().all(|x| canon.contains_key(x));
                if !eligible {
                    retained.push(node.clone());
                    continue;
                }
                candidates = add(candidates, 1)?;
                let args = node
                    .inputs
                    .iter()
                    .map(|x| canon[x].id.clone())
                    .collect::<Vec<_>>();
                let depends_parameter = node.inputs.iter().any(|x| canon[x].depends_parameter);
                let key = ExpressionKey {
                    op: serde_json::to_vec(&node.op).map_err(err)?,
                    args: args.clone(),
                    meta: MetaKey::from(&v.values()[&node.id]),
                };
                let id = if let Some(old) = expressions.get(&key) {
                    old.clone()
                } else {
                    if transform.nodes.len() >= policy.max_combined_nodes {
                        return Err(err("combined transform node budget"));
                    }
                    charge_key(
                        &mut key_bytes,
                        add(
                            add(key.op.len(), meta_bytes(&key.meta)?)?,
                            names_bytes(&key.args)?,
                        )?,
                        policy.max_key_bytes,
                    )?;
                    let id = format!("lift_{}", expressions.len());
                    transform.nodes.push(tg::Node {
                        id: id.clone(),
                        inputs: args,
                        op: node.op.clone(),
                    });
                    expressions.insert(key, id.clone());
                    id
                };
                let cv = CanonicalValue {
                    id,
                    depends_parameter,
                };
                canon.insert(node.id.clone(), cv.clone());
                lifted.insert(node.id.clone(), cv);
            }
            // Keep all nonparameter external contracts, including unused
            // feeds. Runtime parameters are required only when still used.
            let used: BTreeSet<_> = retained
                .iter()
                .flat_map(|n| n.inputs.iter().cloned())
                .chain(g.outputs.iter().cloned())
                .collect();
            let mut ri = vec![];
            let mut runtime_inputs = vec![];
            let mut retained_parameter_inputs = vec![];
            for input in &g.inputs {
                if parameters.contains_key(&input.id) {
                    if used.contains(&input.id) {
                        ri.push(input.clone());
                        retained_parameter_inputs.push(input.id.clone());
                    }
                } else if input.constant.is_none() {
                    ri.push(input.clone());
                    runtime_inputs.push(input.id.clone());
                } else if used.contains(&input.id) {
                    ri.push(input.clone());
                }
            }
            let mut bindings = BTreeMap::new();
            for (local, cv) in lifted {
                if used.contains(&local) {
                    let info = &v.values()[&local];
                    ri.push(tg::Input {
                        id: local.clone(),
                        shape: info.shape.clone(),
                        dtype: info.dtype,
                        constant: None,
                    });
                    output_ids.insert(cv.id.clone());
                    bindings.insert(local, cv.id);
                    lifted_parameter_output |= cv.depends_parameter;
                }
            }
            let runtime = tg::Graph {
                version: 1,
                inputs: ri,
                nodes: retained,
                outputs: g.outputs.clone(),
            };
            let native = tg::validate(&runtime, &limits).map_err(err)?;
            for o in &g.outputs {
                if native.values()[o] != v.values()[o] {
                    return Err(err("lifted runtime output metadata changed"));
                }
            }
            let plan = EntryPlan {
                name: name.clone(),
                original_nodes: g.nodes.len(),
                runtime_nodes: runtime.nodes.len(),
                lifted_outputs: bindings,
                retained_parameter_inputs,
                runtime_inputs,
            };
            entry_plans.insert(
                name,
                Entry {
                    graph: native,
                    plan,
                },
            );
        }
        if !lifted_parameter_output {
            return Err(err("no reusable parameter-dependent output"));
        }
        transform.outputs = output_ids.into_iter().collect();
        // Only transformed boundary outputs are retained. Native execution
        // may evaluate additional eligible pure nodes; their transient work
        // is admitted by the normal graph work and byte limits.
        let mut transform_limits = limits.clone();
        transform_limits.max_scalar_work = transform_limits
            .max_scalar_work
            .min(policy.max_transform_work);
        let native = tg::validate(&transform, &transform_limits).map_err(err)?;
        let prepared_bytes = transform
            .outputs
            .iter()
            .try_fold(0usize, |sum, o| add(sum, native.values()[o].logical_bytes))?;
        if add(raw_bytes, prepared_bytes)? > policy.max_prepared_bytes {
            return Err(err("prepared snapshot payload budget"));
        }
        let report = ParameterPlanReport {
            entries: entry_plans.values().map(|e| e.plan.clone()).collect(),
            candidate_nodes: candidates,
            unique_transform_nodes: transform.nodes.len(),
            deduplicated_transform_nodes: candidates - transform.nodes.len(),
            unique_transformed_outputs: transform.outputs.len(),
            transformed_payload_bytes: prepared_bytes,
            transform_admission_work: native.estimated_scalar_work(),
            transform_admission_logical_bytes: native.total_logical_bytes(),
            canonical_key_bytes: key_bytes,
        };
        Ok(Self {
            entries: entry_plans,
            transform: native,
            parameters,
            limits,
            policy,
            report,
            state: Mutex::new(State::default()),
        })
    }
    pub fn report(&self) -> &ParameterPlanReport {
        &self.report
    }
    pub fn stats(&self) -> Result<ParameterStageStats> {
        Ok(self
            .state
            .lock()
            .map_err(|_| err("parameter state poisoned"))?
            .stats)
    }
    /// Atomically prepare one immutable generation; same version with equal
    /// exact bytes shares a lease, stale or mismatched version rejects.
    /// A live older lease prevents new-generation admission (no unbounded
    /// retained versions, no stale transformed weights).
    pub fn prepare(
        &self,
        version: u64,
        weights: &tg::BinaryTensorSet,
    ) -> Result<PreparedParameters> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| err("parameter state poisoned"))?;
        let result = (|| {
            if version == 0 || weights.len() != self.parameters.len() {
                return Err(err("invalid parameter generation/count"));
            }
            let mut raw = 0usize;
            for (name, (_, info)) in &self.parameters {
                let v = weights.get(name).ok_or_else(|| err("parameter absent"))?;
                if !actual_binary_matches(v, info) {
                    return Err(err("parameter signature mismatch"));
                }
                raw = add(raw, v.bytes.len())?;
            }
            if raw > self.policy.max_parameter_bytes
                || add(raw, self.report.transformed_payload_bytes)? > self.policy.max_prepared_bytes
            {
                return Err(err("parameter preparation admission"));
            }
            tg::encode_binary(weights, &self.limits).map_err(err)?;
            if let Some(old) = &state.current {
                if version < old.version {
                    return Err(err("stale parameter version"));
                }
                if version == old.version {
                    if &old.parameters != weights {
                        return Err(err("same parameter version has different bytes"));
                    }
                    return Ok((old.clone(), true));
                }
                if Arc::strong_count(old) > 1 {
                    return Err(err("previous parameter generation still leased"));
                }
                // Atomic replacement must preserve the old snapshot until
                // the new native preparation succeeds. Charge both retained
                // payloads during replacement, not just the final state.
                let both = add(
                    add(raw, self.report.transformed_payload_bytes)?,
                    add(
                        state.stats.retained_parameter_bytes,
                        state.stats.retained_transformed_bytes,
                    )?,
                )?;
                if both > self.policy.max_prepared_bytes {
                    return Err(err("atomic parameter replacement payload budget"));
                }
            }
            let inputs = self
                .parameters
                .iter()
                .map(|(name, (id, _))| (id.clone(), weights[name].clone()))
                .collect::<tg::BinaryTensorSet>();
            let outputs = tg::execute_binary_validated(&self.transform, &inputs, &self.limits)
                .map_err(err)?;
            if outputs.len() != self.report.unique_transformed_outputs
                || outputs.values().map(|v| v.bytes.len()).sum::<usize>()
                    != self.report.transformed_payload_bytes
            {
                return Err(err("native transform output contract mismatch"));
            }
            let snapshot = Arc::new(PreparedState {
                version,
                parameters: weights.clone(),
                transformed: outputs,
            });
            Ok((snapshot, false))
        })();
        match result {
            Ok((snapshot, hit)) => {
                if hit {
                    state.stats.preparation_hits = state.stats.preparation_hits.saturating_add(1);
                } else {
                    state.stats.preparation_count = state.stats.preparation_count.saturating_add(1);
                    state.stats.executed_transform_nodes = state
                        .stats
                        .executed_transform_nodes
                        .saturating_add(self.report.unique_transform_nodes as u64);
                    state.stats.current_version = Some(version);
                    state.stats.retained_parameter_bytes =
                        snapshot.parameters.values().map(|v| v.bytes.len()).sum();
                    state.stats.retained_transformed_bytes = self.report.transformed_payload_bytes;
                    state.current = Some(snapshot.clone());
                }
                Ok(PreparedParameters(snapshot))
            }
            Err(e) => {
                state.stats.preparation_rejections =
                    state.stats.preparation_rejections.saturating_add(1);
                Err(e)
            }
        }
    }
    /// Executes only the retained native runtime graph. A prepared lease
    /// from another module/obsolete generation is not accepted. Shared
    /// source/transform payload bytes are owned and copied through the
    /// existing native binary CPU ingress contract, not advertised zero-copy.
    pub fn run(
        &self,
        entry: &str,
        prepared: &PreparedParameters,
        external: &tg::BinaryTensorSet,
    ) -> Result<tg::BinaryTensorSet> {
        {
            let mut s = self
                .state
                .lock()
                .map_err(|_| err("parameter state poisoned"))?;
            if !s
                .current
                .as_ref()
                .is_some_and(|p| Arc::ptr_eq(p, &prepared.0))
            {
                return Err(err("foreign or stale prepared generation"));
            }
            s.stats.runtime_calls = s.stats.runtime_calls.saturating_add(1);
        }
        let result = (|| {
            let e = self
                .entries
                .get(entry)
                .ok_or_else(|| err("unknown module entry"))?;
            if external.len() != e.plan.runtime_inputs.len()
                || e.plan
                    .runtime_inputs
                    .iter()
                    .any(|id| !external.contains_key(id))
            {
                return Err(err("runtime external input contract mismatch"));
            }
            tg::encode_binary(external, &self.limits).map_err(err)?;
            let mut feeds = external.clone();
            for id in &e.plan.retained_parameter_inputs {
                feeds.insert(id.clone(), prepared.0.parameters[id].clone());
            }
            for (local, id) in &e.plan.lifted_outputs {
                feeds.insert(local.clone(), prepared.0.transformed[id].clone());
            }
            tg::execute_binary_validated(&e.graph, &feeds, &self.limits).map_err(err)
        })();
        if result.is_err() {
            let mut s = self
                .state
                .lock()
                .map_err(|_| err("parameter state poisoned"))?;
            s.stats.runtime_failures = s.stats.runtime_failures.saturating_add(1);
        }
        result
    }
}
