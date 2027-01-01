//! Group selected lanes into native batched execution regions. The branch
//! predicate is a declared scalar Bool input. No unselected region is
//! executed, no lane invokes the source graph individually, and the result
//! is restored to original lane order after native output/mask readback.
use super::{lower_masked, MaskedVmapPlan, MaskedVmapReport};
use crate::vmap::{axis, VmapSpec};
use crate::{bad, ext, Result};
use aixr_typed_graph as t;
use std::collections::BTreeMap;
use t::functional::{self, LaneValue, Region};
use t::{DType, Data, FloatScalar, Input, Literal, TensorSet};

#[derive(Clone, Debug)]
pub struct BranchLimits {
    pub functional: functional::BatchLimits,
    pub max_groups: usize,
    /// Actual gathered input payloads retained across all selected groups.
    pub max_group_input_bytes: usize,
}
impl Default for BranchLimits {
    fn default() -> Self {
        Self {
            functional: Default::default(),
            max_groups: 128,
            max_group_input_bytes: 128 << 20,
        }
    }
}
#[derive(Debug)]
pub struct BranchPlan {
    region: Region,
    inputs: Vec<Input>,
    spec: VmapSpec,
    check_nan: bool,
    check_division: bool,
    limits: BranchLimits,
}
#[derive(Debug)]
pub struct GroupEvidence {
    pub path: Vec<(String, bool)>,
    pub original_lanes: Vec<usize>,
    pub native_nodes: usize,
    pub native_dispatches: Option<u64>,
}
#[derive(Debug)]
pub struct BranchReport {
    pub lanes: Vec<LaneValue>,
    pub groups: Vec<GroupEvidence>,
    pub gathered_input_bytes: usize,
}
struct Selected<'a> {
    graph: &'a t::Graph,
    path: Vec<(String, bool)>,
    lanes: Vec<usize>,
}
struct Group {
    plan: MaskedVmapPlan,
    path: Vec<(String, bool)>,
    lanes: Vec<usize>,
    inputs: TensorSet,
}
fn first(mut r: &Region) -> &t::Graph {
    loop {
        match r {
            Region::Graph(g) => return g,
            Region::If { yes, .. } => r = yes,
        }
    }
}
fn check_leaves(
    r: &Region,
    spec: &VmapSpec,
    nan: bool,
    div: bool,
    limits: &BranchLimits,
    count: &mut usize,
) -> Result<()> {
    match r {
        Region::Graph(g) => {
            *count = count
                .checked_add(1)
                .ok_or_else(|| bad("masked branch leaf overflow"))?;
            if *count > limits.max_groups {
                return Err(bad("masked branch leaf cap"));
            }
            // All source leaves must admit the functional masked dialect
            // and complete full-capacity vectorization before any execution.
            lower_masked(g, spec, nan, div, &limits.functional.graph)?;
            Ok(())
        }
        Region::If { yes, no, .. } => {
            check_leaves(yes, spec, nan, div, limits, count)?;
            check_leaves(no, spec, nan, div, limits, count)
        }
    }
}
pub fn lower_branches(
    region: &Region,
    spec: &VmapSpec,
    check_nan: bool,
    check_division: bool,
    limits: BranchLimits,
) -> Result<BranchPlan> {
    let inputs = first(region)
        .inputs
        .iter()
        .filter(|i| i.constant.is_none())
        .cloned()
        .collect::<Vec<_>>();
    let mut axes = BTreeMap::new();
    for inp in &inputs {
        let v = spec
            .input_axes
            .get(&inp.id)
            .ok_or_else(|| bad("missing branch mapped axis"))?;
        axes.insert(
            inp.id.clone(),
            v.map(|v| axis(v, inp.shape.len() + 1)).transpose()?,
        );
    }
    if axes.len() != spec.input_axes.len() {
        return Err(bad("branch mapped signature mismatch"));
    }
    // Reuse branch signature/depth/byte/work checks, not the isolated
    // evaluator. The actual execution below is exclusively mask DAG groups.
    functional::compile(
        region,
        functional::BatchSpec {
            lanes: spec.batch,
            axes,
            check_nan,
            check_float_division: check_division,
        },
        limits.functional.clone(),
    )
    .map_err(ext)?;
    check_leaves(
        region,
        spec,
        check_nan,
        check_division,
        &limits,
        &mut 0usize,
    )?;
    Ok(BranchPlan {
        region: region.clone(),
        inputs,
        spec: spec.clone(),
        check_nan,
        check_division,
        limits,
    })
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| bad("masked group bytes overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| bad("masked group count overflow"))
}
fn mapped_data(data: &Data, indices: &[usize]) -> Data {
    macro_rules! pick {
        ($v:ident,$d:ident) => {
            Data::$d(indices.iter().map(|&i| $v[i]).collect())
        };
    }
    match data {
        Data::I32(v) => pick!(v, I32),
        Data::I64(v) => pick!(v, I64),
        Data::U8(v) => pick!(v, U8),
        Data::F32(v) => pick!(v, F32),
        Data::F64(v) => pick!(v, F64),
        Data::Bool(v) => pick!(v, Bool),
    }
}
impl BranchPlan {
    fn validate(&self, external: &TensorSet) -> Result<()> {
        if external.len() != self.inputs.len() {
            return Err(bad("masked branch inputs count"));
        }
        for inp in &self.inputs {
            let data = external
                .get(&inp.id)
                .ok_or_else(|| bad("masked branch input missing"))?;
            let mut expected = inp.shape.clone();
            if let Some(a) = self.spec.input_axes[&inp.id] {
                expected.insert(axis(a, expected.len() + 1)?, self.spec.batch);
            }
            let info =
                t::native_value_info(expected.clone(), inp.dtype, &self.limits.functional.graph)
                    .map_err(ext)?;
            if data.shape != expected
                || data.data.dtype() != inp.dtype
                || data.data.len() != info.elements
            {
                return Err(bad("masked branch input metadata"));
            }
            if let Data::F32(v) | Data::F64(v) = &data.data {
                for x in v {
                    if let FloatScalar::Number(x) = x {
                        if !x.is_finite() || (inp.dtype == DType::F32 && !(*x as f32).is_finite()) {
                            return Err(bad("invalid branch numeric literal"));
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn select<'a>(
        &self,
        r: &'a Region,
        lanes: Vec<usize>,
        path: &mut Vec<(String, bool)>,
        external: &TensorSet,
        selected: &mut Vec<Selected<'a>>,
    ) -> Result<()> {
        if lanes.is_empty() {
            return Ok(());
        }
        match r {
            Region::Graph(g) => {
                if selected.len() >= self.limits.max_groups {
                    return Err(bad("selected group cap"));
                }
                selected.push(Selected {
                    graph: g,
                    path: path.clone(),
                    lanes,
                });
            }
            Region::If {
                id,
                predicate,
                yes,
                no,
            } => {
                let Data::Bool(bits) = &external[predicate].data else {
                    return Err(bad("masked branch predicate dtype"));
                };
                let mapped = self.spec.input_axes[predicate].is_some();
                let (left, right): (Vec<_>, Vec<_>) = lanes
                    .into_iter()
                    .partition(|&i| bits[if mapped { i } else { 0 }]);
                path.push((id.clone(), true));
                self.select(yes, left, path, external, selected)?;
                path.pop();
                path.push((id.clone(), false));
                self.select(no, right, path, external, selected)?;
                path.pop();
            }
        }
        Ok(())
    }
    fn prepare(&self, external: &TensorSet) -> Result<(Vec<Group>, usize)> {
        self.validate(external)?;
        let mut selected = vec![];
        self.select(
            &self.region,
            (0..self.spec.batch).collect(),
            &mut vec![],
            external,
            &mut selected,
        )?;
        let mut groups = vec![];
        let mut gathered = 0usize;
        let mut aggregate_work = 0u64;
        let mut aggregate_bytes = 0usize;
        for selection in selected {
            let mut spec = self.spec.clone();
            spec.batch = selection.lanes.len();
            let plan = lower_masked(
                selection.graph,
                &spec,
                self.check_nan,
                self.check_division,
                &self.limits.functional.graph,
            )?;
            let v = t::validate(plan.graph(), &self.limits.functional.graph).map_err(ext)?;
            aggregate_work = aggregate_work
                .checked_add(v.estimated_scalar_work())
                .ok_or_else(|| bad("masked group work overflow"))?;
            aggregate_bytes = add(aggregate_bytes, v.total_logical_bytes())?;
            if aggregate_bytes > self.limits.functional.max_total_bytes {
                return Err(bad("masked group graph bytes cap"));
            }
            if aggregate_work > self.limits.functional.max_total_work {
                return Err(bad("masked group work cap"));
            }
            let mut inputs = TensorSet::new();
            for inp in &self.inputs {
                let data = &external[&inp.id];
                let mut shape = inp.shape.clone();
                let values = if let Some(a) = self.spec.input_axes[&inp.id] {
                    let a = axis(a, shape.len() + 1)?;
                    let source = t::native_value_info(
                        shape.clone(),
                        inp.dtype,
                        &self.limits.functional.graph,
                    )
                    .map_err(ext)?;
                    shape.insert(a, spec.batch);
                    let elements = mul(source.elements, spec.batch)?;
                    gathered = add(gathered, mul(elements, inp.dtype.bytes())?)?;
                    if gathered > self.limits.max_group_input_bytes {
                        return Err(bad("masked group input byte cap"));
                    }
                    let suffix = if source.elements == 0 {
                        1
                    } else {
                        inp.shape[a..].iter().try_fold(1usize, |n, v| mul(n, *v))?
                    };
                    let mut indices = Vec::with_capacity(elements);
                    for p in 0..if source.elements == 0 {
                        0
                    } else {
                        source.elements / suffix
                    } {
                        for &lane in &selection.lanes {
                            let start = (p * self.spec.batch + lane) * suffix;
                            indices.extend(start..start + suffix);
                        }
                    }
                    mapped_data(&data.data, &indices)
                } else {
                    gathered = add(gathered, mul(data.data.len(), inp.dtype.bytes())?)?;
                    if gathered > self.limits.max_group_input_bytes {
                        return Err(bad("masked group input byte cap"));
                    }
                    data.data.clone()
                };
                inputs.insert(
                    inp.id.clone(),
                    Literal {
                        shape,
                        data: values,
                    },
                );
            }
            groups.push(Group {
                plan,
                path: selection.path,
                lanes: selection.lanes,
                inputs,
            });
        }
        Ok((groups, gathered))
    }
    fn collect(
        &self,
        groups: Vec<Group>,
        gathered: usize,
        mut execute: impl FnMut(&MaskedVmapPlan, &TensorSet) -> Result<MaskedVmapReport>,
    ) -> Result<BranchReport> {
        let mut result = (0..self.spec.batch)
            .map(|_| None)
            .collect::<Vec<Option<LaneValue>>>();
        let mut evidence = vec![];
        for group in groups {
            let report = execute(&group.plan, &group.inputs)?;
            if report.lanes.len() != group.lanes.len() {
                return Err(bad("native branch lane count"));
            }
            for (original, mut value) in group.lanes.iter().copied().zip(report.lanes) {
                if let LaneValue::Error(e) = &mut value {
                    e.lane = original;
                    e.branch_path = group.path.clone();
                }
                if result[original].replace(value).is_some() {
                    return Err(bad("duplicate masked branch lane"));
                }
            }
            evidence.push(GroupEvidence {
                path: group.path,
                original_lanes: group.lanes,
                native_nodes: report.native_executed_nodes,
                native_dispatches: report.native_dispatches,
            });
        }
        let lanes = result
            .into_iter()
            .map(|x| x.ok_or_else(|| bad("unreported masked branch lane")))
            .collect::<Result<Vec<_>>>()?;
        Ok(BranchReport {
            lanes,
            groups: evidence,
            gathered_input_bytes: gathered,
        })
    }
    pub fn execute_cpu(&self, external: &TensorSet) -> Result<BranchReport> {
        let (groups, gathered) = self.prepare(external)?;
        self.collect(groups, gathered, |plan, inputs| plan.execute_cpu(inputs))
    }
    #[cfg(feature = "vulkan")]
    pub fn execute_vulkan(
        &self,
        external: &TensorSet,
        gpu: &aixr_vulkan::VulkanBackend,
        max_resident_bytes: u64,
    ) -> Result<BranchReport> {
        let (groups, gathered) = self.prepare(external)?;
        // Strict provider preflight all selected graphs before any device
        // traffic. Unselected branch kernels never execute.
        for group in &groups {
            let v = t::validate(group.plan.graph(), &self.limits.functional.graph).map_err(ext)?;
            t::validate_vulkan(&v, gpu, max_resident_bytes).map_err(ext)?;
        }
        self.collect(groups, gathered, |plan, inputs| {
            plan.execute_vulkan(inputs, gpu, max_resident_bytes)
        })
    }
}
