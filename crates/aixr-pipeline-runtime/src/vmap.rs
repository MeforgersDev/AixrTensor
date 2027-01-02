//! Native graph-wide batching transform. The transformed graph executes
//! once via the ordinary typed CPU or native provider dispatcher. It never
//! implements batching by repeatedly running the source graph on the host.
use crate::{bad, ext, Result};
use aixr_typed_graph as tg;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct VmapSpec {
    pub batch: usize,
    /// Each external input declares a mapped axis in its new rank, or None
    /// for a shared unmapped value. Negative axes are canonicalized.
    pub input_axes: BTreeMap<String, Option<isize>>,
    /// Every source output gets the mapped axis at a selected output position.
    /// Returning an unmapped output requires a separate invariance analysis.
    pub output_axes: BTreeMap<String, isize>,
}
#[derive(Debug)]
pub struct VmapPlan {
    pub graph: tg::Graph,
    /// Maps original output identifiers to generated output identifiers.
    pub outputs: BTreeMap<String, String>,
    pub source_nodes: usize,
    pub transformed_nodes: usize,
    pub batch: usize,
}
fn axis(axis: isize, rank: usize) -> Result<usize> {
    let n = isize::try_from(rank).map_err(ext)?;
    let a = if axis < 0 {
        n.checked_add(axis)
            .ok_or_else(|| bad("vmap axis overflow"))?
    } else {
        axis
    };
    if a < 0 || a >= n {
        return Err(bad("vmap mapped axis outside new rank"));
    }
    Ok(a as usize)
}
fn prefixed(batch: usize, shape: &[usize]) -> Vec<usize> {
    std::iter::once(batch)
        .chain(shape.iter().copied())
        .collect()
}
fn insert_axis(shape: &[usize], pos: usize, value: usize) -> Vec<usize> {
    let mut result = shape.to_vec();
    result.insert(pos, value);
    result
}
fn shift_axes(axes: &[usize]) -> Vec<usize> {
    axes.iter().map(|i| i + 1).collect()
}
fn source_vec_axes(axis: Option<usize>, rank: usize) -> Vec<usize> {
    match axis {
        Some(i) => vec![i + 1],
        None => (1..=rank).collect(),
    }
}
struct Builder<'a> {
    limits: &'a tg::Limits,
    nodes: Vec<tg::Node>,
    values: BTreeMap<String, tg::ValueInfo>,
    names: BTreeSet<String>,
    next: usize,
    edges: usize,
}
impl Builder<'_> {
    fn info(shape: Vec<usize>, dtype: tg::DType) -> Result<tg::ValueInfo> {
        let count = if shape.contains(&0) {
            0
        } else {
            shape.iter().try_fold(1usize, |a, b| {
                a.checked_mul(*b).ok_or_else(|| bad("vmap shape overflow"))
            })?
        };
        Ok(tg::ValueInfo {
            shape,
            dtype,
            elements: count,
            logical_bytes: count
                .checked_mul(dtype.bytes())
                .ok_or_else(|| bad("vmap byte overflow"))?,
        })
    }
    fn name(&mut self) -> Result<String> {
        loop {
            let id = format!("__vm{}", self.next);
            self.next = self
                .next
                .checked_add(1)
                .ok_or_else(|| bad("vmap id overflow"))?;
            if id.len() > self.limits.max_id_bytes {
                return Err(bad("vmap generated id limit"));
            }
            if self.names.insert(id.clone()) {
                return Ok(id);
            }
        }
    }
    fn emit(&mut self, op: tg::Op, inputs: Vec<String>) -> Result<String> {
        if self.nodes.len() >= self.limits.max_nodes {
            return Err(bad("vmap generated node cap"));
        }
        self.edges = self
            .edges
            .checked_add(inputs.len())
            .ok_or_else(|| bad("vmap edge overflow"))?;
        if self.edges > self.limits.max_edges {
            return Err(bad("vmap generated edge cap"));
        }
        let args = inputs
            .iter()
            .map(|id| self.values.get(id).ok_or_else(|| bad("vmap value missing")))
            .collect::<Result<Vec<_>>>()?;
        let info = tg::infer_native_value(&op, &args, self.limits).map_err(ext)?;
        let id = self.name()?;
        self.nodes.push(tg::Node {
            id: id.clone(),
            inputs,
            op,
        });
        self.values.insert(id.clone(), info);
        Ok(id)
    }
    fn reshape(&mut self, id: &str, shape: Vec<usize>) -> Result<String> {
        if self.values[id].shape == shape {
            return Ok(id.to_string());
        }
        self.emit(tg::Op::Reshape { shape }, vec![id.into()])
    }
    fn permute(&mut self, id: &str, axes: Vec<usize>) -> Result<String> {
        if axes.iter().copied().eq(0..axes.len()) {
            return Ok(id.to_string());
        }
        self.emit(tg::Op::Permute { axes }, vec![id.into()])
    }
    fn broadcast(&mut self, id: &str, shape: Vec<usize>) -> Result<String> {
        if self.values[id].shape == shape {
            return Ok(id.to_string());
        }
        self.emit(tg::Op::Broadcast { shape }, vec![id.into()])
    }
    fn rank_align(&mut self, id: &str, rank: usize) -> Result<String> {
        let old = self.values[id].shape.clone();
        let original_rank = old
            .len()
            .checked_sub(1)
            .ok_or_else(|| bad("vmap canonical rank"))?;
        if original_rank > rank {
            return Err(bad("vmap rank alignment invalid"));
        }
        let mut shape = vec![old[0]];
        shape.resize(1 + rank - original_rank, 1);
        shape.extend_from_slice(&old[1..]);
        self.reshape(id, shape)
    }
    fn matmul(
        &mut self,
        op: tg::Op,
        args: &[String],
        original_a: &[usize],
        original_b: &[usize],
        out: &[usize],
    ) -> Result<String> {
        let batch = self.values[&args[0]].shape[0];
        let ar = original_a.len().saturating_sub(2);
        let br = original_b.len().saturating_sub(2);
        let mr = ar.max(br);
        let left = if original_a.len() == 1 {
            self.reshape(&args[0], vec![batch, 1, original_a[0]])?
        } else {
            args[0].clone()
        };
        let right = if original_b.len() == 1 {
            self.reshape(&args[1], vec![batch, original_b[0], 1])?
        } else {
            args[1].clone()
        };
        let a = self.rank_align(&left, mr + 2)?;
        let b = self.rank_align(&right, mr + 2)?;
        let result = self.emit(op, vec![a, b])?;
        self.reshape(&result, prefixed(batch, out))
    }
    /// Batched arbitrary-rank axis gather is translated to native GatherNd
    /// with one batch dimension. Permute selected axis adjacent to batch,
    /// append coordinate tuple extent 1, gather, then move the prefix back.
    fn gather_axis(
        &mut self,
        args: &[String],
        axis: usize,
        data_rank: usize,
        index_rank: usize,
    ) -> Result<String> {
        let mut perm = vec![0, axis + 1];
        perm.extend((1..=data_rank).filter(|v| *v != axis + 1));
        let data = self.permute(&args[0], perm)?;
        let mut ids = self.values[&args[1]].shape.clone();
        ids.push(1);
        let indices = self.reshape(&args[1], ids)?;
        let result = self.emit(tg::Op::GatherNd { batch_dims: 1 }, vec![data, indices])?;
        let mut out = vec![0];
        out.extend((1 + index_rank)..(1 + index_rank + axis));
        out.extend(1..1 + index_rank);
        out.extend((1 + index_rank + axis)..(data_rank + index_rank));
        self.permute(&result, out)
    }
}
/// Validate the source DAG, then lower every node by an explicit supported
/// batching rule. All edges use a canonical leading mapped axis internally.
/// Generated DAG is revalidated with the original resource/shape limits.
pub fn lower(source: &tg::Graph, spec: &VmapSpec, limits: &tg::Limits) -> Result<VmapPlan> {
    lower_with_invariants(source, spec, &BTreeSet::new(), limits)
}

/// The mapped output axes and invariant set form a disjoint partition of
/// source outputs. Invariance is proven structurally: the complete backward
/// dependency cone must be free of mapped inputs. A batch of zero still
/// evaluates requested invariant outputs, without indexing a nonexistent lane.
pub fn lower_with_invariants(
    source: &tg::Graph,
    spec: &VmapSpec,
    invariant_outputs: &BTreeSet<String>,
    limits: &tg::Limits,
) -> Result<VmapPlan> {
    let validated = tg::validate(source, limits).map_err(ext)?;
    let mut invariant = BTreeSet::new();
    for i in &source.inputs {
        if i.constant.is_some() || spec.input_axes.get(&i.id) == Some(&None) {
            invariant.insert(i.id.clone());
        }
    }
    for &index in validated.order() {
        let n = &source.nodes[index];
        if n.inputs.iter().all(|id| invariant.contains(id)) {
            invariant.insert(n.id.clone());
        }
    }
    let mut required = BTreeSet::new();
    for id in invariant_outputs {
        if !source.outputs.contains(id)
            || spec.output_axes.contains_key(id)
            || !invariant.contains(id)
        {
            return Err(bad(format!(
                "vmap output {id} is not provably invariant or is mapped"
            )));
        }
        required.insert(id.clone());
    }
    for &index in validated.order().iter().rev() {
        let n = &source.nodes[index];
        if required.contains(&n.id) {
            required.extend(n.inputs.iter().cloned());
        }
    }
    if spec.batch > limits.max_elements
        || spec.input_axes.len()
            != source
                .inputs
                .iter()
                .filter(|i| i.constant.is_none())
                .count()
        || spec.output_axes.len().checked_add(invariant_outputs.len()) != Some(source.outputs.len())
    {
        return Err(bad("vmap batch cap or mapping arity mismatch"));
    }
    let mut builder = Builder {
        limits,
        nodes: vec![],
        values: BTreeMap::new(),
        names: source
            .inputs
            .iter()
            .map(|i| i.id.clone())
            .chain(source.nodes.iter().map(|n| n.id.clone()))
            .collect(),
        next: 0,
        edges: 0,
    };
    let mut inputs = vec![];
    let mut mapped = BTreeMap::<String, String>::new();
    let mut shared = BTreeSet::new();
    let mut direct = BTreeMap::<String, String>::new();
    for i in &source.inputs {
        if i.constant.is_some() && spec.input_axes.contains_key(&i.id) {
            return Err(bad("vmap constant mapping forbidden"));
        }
        let a = if i.constant.is_some() {
            None
        } else {
            *spec
                .input_axes
                .get(&i.id)
                .ok_or_else(|| bad("vmap missing mapped/unmapped input"))?
        };
        let mut input = i.clone();
        let id = if let Some(a) = a {
            let a = axis(a, i.shape.len() + 1)?;
            input.shape = insert_axis(&i.shape, a, spec.batch);
            builder.values.insert(
                i.id.clone(),
                Builder::info(input.shape.clone(), input.dtype)?,
            );
            let mut perm = vec![a];
            perm.extend((0..input.shape.len()).filter(|&p| p != a));
            builder.permute(&i.id, perm)?
        } else {
            shared.insert(i.id.clone());
            direct.insert(i.id.clone(), i.id.clone());
            builder
                .values
                .insert(i.id.clone(), Builder::info(i.shape.clone(), i.dtype)?);
            let r = builder.reshape(&i.id, prefixed(1, &i.shape))?;
            builder.broadcast(&r, prefixed(spec.batch, &i.shape))?
        };
        mapped.insert(i.id.clone(), id);
        inputs.push(input);
    }
    for &index in validated.order() {
        let n = &source.nodes[index];
        let meta = &validated.values()[&n.id];
        let args = n
            .inputs
            .iter()
            .map(|id| mapped[id].clone())
            .collect::<Vec<_>>();
        let first = &validated.values()[&n.inputs[0]].shape;
        let rank = first.len();
        use tg::Op::*;
        let result = if required.contains(&n.id) {
            let original_args = n.inputs.iter().map(|id| direct[id].clone()).collect();
            let raw = builder.emit(n.op.clone(), original_args)?;
            direct.insert(n.id.clone(), raw.clone());
            let r = builder.reshape(&raw, prefixed(1, &meta.shape))?;
            builder.broadcast(&r, prefixed(spec.batch, &meta.shape))?
        } else {
            match &n.op {
                FloatBinary { .. }
                | IntegerBinary { .. }
                | Compare { .. }
                | Logical { .. }
                | Select => {
                    let aligned = args
                        .iter()
                        .map(|id| builder.rank_align(id, meta.shape.len()))
                        .collect::<Result<Vec<_>>>()?;
                    builder.emit(n.op.clone(), aligned)?
                }
                CumulativeSum {
                    leading_axes,
                    exclusive,
                    reverse,
                    overflow,
                } => {
                    if !shared.contains(&n.inputs[1]) {
                        return Err(bad(format!(
                            "vmap node {} requires shared scalar scan axis",
                            n.id
                        )));
                    }
                    let leading_axes = leading_axes
                        .checked_add(1)
                        .ok_or_else(|| bad("vmap scan rank overflow"))?;
                    builder.emit(
                        CumulativeSum {
                            leading_axes,
                            exclusive: *exclusive,
                            reverse: *reverse,
                            overflow: *overflow,
                        },
                        vec![args[0].clone(), n.inputs[1].clone()],
                    )?
                }
                IntegerRange { .. } | FloatRange { .. } => {
                    if n.inputs.iter().any(|id| !shared.contains(id)) {
                        return Err(bad(format!(
                            "vmap node {} requires shared range scalars",
                            n.id
                        )));
                    }
                    let raw = builder.emit(n.op.clone(), n.inputs.clone())?;
                    let r = builder.reshape(&raw, prefixed(1, &meta.shape))?;
                    builder.broadcast(&r, prefixed(spec.batch, &meta.shape))?
                }
                OneHot { depth, axis } => {
                    if !shared.contains(&n.inputs[1]) {
                        return Err(bad(format!(
                            "vmap node {} requires shared one-hot values",
                            n.id
                        )));
                    }
                    builder.emit(
                        OneHot {
                            depth: *depth,
                            axis: axis + 1,
                        },
                        vec![args[0].clone(), n.inputs[1].clone()],
                    )?
                }
                Triangular { .. } => {
                    if !shared.contains(&n.inputs[1]) {
                        return Err(bad(format!(
                            "vmap node {} requires shared scalar diagonal",
                            n.id
                        )));
                    }
                    builder.emit(n.op.clone(), vec![args[0].clone(), n.inputs[1].clone()])?
                }
                FloatMatmul | IntegerMatmul { .. } => builder.matmul(
                    n.op.clone(),
                    &args,
                    first,
                    &validated.values()[&n.inputs[1]].shape,
                    &meta.shape,
                )?,
                FloatReduce { op, axis } => builder.emit(
                    FloatReduceAxes {
                        op: *op,
                        axes: source_vec_axes(*axis, rank),
                        keepdim: false,
                    },
                    args,
                )?,
                IntegerReduce { op, axis, overflow } => builder.emit(
                    IntegerReduceAxes {
                        op: *op,
                        axes: source_vec_axes(*axis, rank),
                        keepdim: false,
                        overflow: *overflow,
                    },
                    args,
                )?,
                BoolReduce { op, axis } => builder.emit(
                    BoolReduceAxes {
                        op: *op,
                        axes: source_vec_axes(*axis, rank),
                        keepdim: false,
                    },
                    args,
                )?,
                FloatReduceAxes { op, axes, keepdim } => builder.emit(
                    FloatReduceAxes {
                        op: *op,
                        axes: shift_axes(axes),
                        keepdim: *keepdim,
                    },
                    args,
                )?,
                IntegerReduceAxes {
                    op,
                    axes,
                    keepdim,
                    overflow,
                } => builder.emit(
                    IntegerReduceAxes {
                        op: *op,
                        axes: shift_axes(axes),
                        keepdim: *keepdim,
                        overflow: *overflow,
                    },
                    args,
                )?,
                BoolReduceAxes { op, axes, keepdim } => builder.emit(
                    BoolReduceAxes {
                        op: *op,
                        axes: shift_axes(axes),
                        keepdim: *keepdim,
                    },
                    args,
                )?,
                Concat { axis } => builder.emit(Concat { axis: axis + 1 }, args)?,
                Stack { axis } => builder.emit(Stack { axis: axis + 1 }, args)?,
                Slice {
                    axis,
                    start,
                    end,
                    step,
                } => builder.emit(
                    Slice {
                        axis: axis + 1,
                        start: *start,
                        end: *end,
                        step: *step,
                    },
                    args,
                )?,
                Reshape { shape } => builder.reshape(&args[0], prefixed(spec.batch, shape))?,
                Permute { axes } => builder.permute(
                    &args[0],
                    std::iter::once(0).chain(shift_axes(axes)).collect(),
                )?,
                Broadcast { shape } => {
                    let r = builder.rank_align(&args[0], shape.len())?;
                    builder.broadcast(&r, prefixed(spec.batch, shape))?
                }
                IndexSelect { axis } | GatherAxis { axis } => builder.gather_axis(
                    &args,
                    *axis,
                    rank,
                    validated.values()[&n.inputs[1]].shape.len(),
                )?,
                Gather { axis } => builder.emit(Gather { axis: axis + 1 }, args)?,
                GatherNd { batch_dims } => builder.emit(
                    GatherNd {
                        batch_dims: batch_dims + 1,
                    },
                    args,
                )?,
                IntegerScatterNdAdd {
                    batch_dims,
                    overflow,
                } => builder.emit(
                    IntegerScatterNdAdd {
                        batch_dims: batch_dims + 1,
                        overflow: *overflow,
                    },
                    args,
                )?,
                FloatScatterNdAdd { batch_dims } => builder.emit(
                    FloatScatterNdAdd {
                        batch_dims: batch_dims + 1,
                    },
                    args,
                )?,
                ScatterNdSet { batch_dims } => builder.emit(
                    ScatterNdSet {
                        batch_dims: batch_dims + 1,
                    },
                    args,
                )?,
                IntegerScatterAdd { axis, overflow } => builder.emit(
                    IntegerScatterAdd {
                        axis: axis + 1,
                        overflow: *overflow,
                    },
                    args,
                )?,
                FloatScatterAdd { axis } => {
                    builder.emit(FloatScatterAdd { axis: axis + 1 }, args)?
                }
                ScatterSet { axis } => builder.emit(ScatterSet { axis: axis + 1 }, args)?,
                QuantizeLinearU8 { axis } | DequantizeLinearU8 { axis } => {
                    // Native affine kernels accept scalar/per-axis parameters,
                    // not per-lane quantization parameters. A shared direct
                    // parameter input/constant keeps its original rank.
                    if !shared.contains(&n.inputs[1]) || !shared.contains(&n.inputs[2]) {
                        return Err(bad(format!(
                            "vmap node {} requires unmapped direct quantization parameters",
                            n.id
                        )));
                    }
                    let native = if matches!(n.op, QuantizeLinearU8 { .. }) {
                        QuantizeLinearU8 {
                            axis: axis.map(|a| a + 1),
                        }
                    } else {
                        DequantizeLinearU8 {
                            axis: axis.map(|a| a + 1),
                        }
                    };
                    builder.emit(
                        native,
                        vec![args[0].clone(), n.inputs[1].clone(), n.inputs[2].clone()],
                    )?
                }
                FloatUnary { .. }
                | FloatPowI { .. }
                | FloatUnaryChain { .. }
                | FloatAssertFinite
                | IntegerUnary { .. }
                | Not
                | Cast { .. } => builder.emit(n.op.clone(), args)?,
            }
        };
        let actual = &builder.values[&result];
        if actual.shape != prefixed(spec.batch, &meta.shape) || actual.dtype != meta.dtype {
            return Err(bad(format!(
                "vmap batching rule shape/dtype disagreement: {}",
                n.id
            )));
        }
        mapped.insert(n.id.clone(), result);
    }
    let mut outputs = BTreeMap::new();
    let mut graph_outputs = Vec::new();
    for id in &source.outputs {
        if invariant_outputs.contains(id) {
            let raw = direct[id].clone();
            let final_id = if graph_outputs.contains(&raw) {
                builder.emit(
                    tg::Op::Reshape {
                        shape: builder.values[&raw].shape.clone(),
                    },
                    vec![raw],
                )?
            } else {
                raw
            };
            graph_outputs.push(final_id.clone());
            outputs.insert(id.clone(), final_id);
            continue;
        }
        let rank = validated.values()[id].shape.len() + 1;
        let target = axis(
            *spec
                .output_axes
                .get(id)
                .ok_or_else(|| bad("vmap output axis missing"))?,
            rank,
        )?;
        let mut perm = (1..rank).collect::<Vec<_>>();
        perm.insert(target, 0);
        let r = builder.permute(&mapped[id], perm)?;
        // Distinct source output identities may refer to a single canonical
        // value. Retain a distinct generated ID to satisfy native output ABI.
        let final_id = if graph_outputs.contains(&r) {
            let shape = builder.values[&r].shape.clone();
            builder.emit(tg::Op::Reshape { shape }, vec![r])?
        } else {
            r
        };
        graph_outputs.push(final_id.clone());
        outputs.insert(id.clone(), final_id);
    }
    let graph = tg::Graph {
        version: source.version,
        inputs,
        nodes: builder.nodes,
        outputs: graph_outputs,
    };
    tg::validate(&graph, limits).map_err(ext)?;
    Ok(VmapPlan {
        source_nodes: source.nodes.len(),
        transformed_nodes: graph.nodes.len(),
        graph,
        outputs,
        batch: spec.batch,
    })
}

/// Native forward-mode derivative of a supported floating graph, followed
/// by the same graph-wide batch transform. This is a JVP (directional
/// derivative), not a full generic reverse-mode gradient implementation.
pub struct VmapJvpPlan {
    pub vmapped: VmapPlan,
    pub tangent_inputs: BTreeMap<String, String>,
    pub tangent_outputs: BTreeMap<String, String>,
}
pub fn lower_jvp(source: &tg::Graph, spec: &VmapSpec, limits: &tg::Limits) -> Result<VmapJvpPlan> {
    let checked = tg::validate(source, limits).map_err(ext)?;
    if checked.values().values().any(|v| !v.dtype.is_float()) {
        return Err(bad("vmap JVP supports homogeneous floating DAGs only"));
    }
    let mut b = Builder {
        limits,
        nodes: vec![],
        values: BTreeMap::new(),
        names: source
            .inputs
            .iter()
            .map(|i| i.id.clone())
            .chain(source.nodes.iter().map(|n| n.id.clone()))
            .collect(),
        next: 0,
        edges: 0,
    };
    let mut inputs = source.inputs.clone();
    let mut tangents = BTreeMap::new();
    let mut tangent_inputs = BTreeMap::new();
    let mut mapping = spec.clone();
    for i in &source.inputs {
        b.values
            .insert(i.id.clone(), Builder::info(i.shape.clone(), i.dtype)?);
        let id = b.name()?;
        let tid = if i.constant.is_some() {
            let zero = match i.dtype {
                tg::DType::F32 => tg::Data::F32(vec![tg::FloatScalar::Number(0.0)]),
                tg::DType::F64 => tg::Data::F64(vec![tg::FloatScalar::Number(0.0)]),
                _ => return Err(bad("nonfloating tangent constant")),
            };
            inputs.push(tg::Input {
                id: id.clone(),
                shape: vec![],
                dtype: i.dtype,
                constant: Some(zero),
            });
            b.values.insert(id.clone(), Builder::info(vec![], i.dtype)?);
            b.broadcast(&id, i.shape.clone())?
        } else {
            inputs.push(tg::Input {
                id: id.clone(),
                shape: i.shape.clone(),
                dtype: i.dtype,
                constant: None,
            });
            b.values
                .insert(id.clone(), Builder::info(i.shape.clone(), i.dtype)?);
            tangent_inputs.insert(i.id.clone(), id.clone());
            mapping.input_axes.insert(
                id.clone(),
                *spec
                    .input_axes
                    .get(&i.id)
                    .ok_or_else(|| bad("vmap JVP input axis missing"))?,
            );
            id
        };
        tangents.insert(i.id.clone(), tid);
    }
    for &idx in checked.order() {
        let n = &source.nodes[idx];
        let meta = &checked.values()[&n.id];
        if b.nodes.len() >= limits.max_nodes {
            return Err(bad("vmap JVP node cap"));
        }
        b.edges = b
            .edges
            .checked_add(n.inputs.len())
            .ok_or_else(|| bad("vmap JVP edge overflow"))?;
        if b.edges > limits.max_edges {
            return Err(bad("vmap JVP edge cap"));
        }
        b.nodes.push(n.clone());
        b.values.insert(n.id.clone(), meta.clone());
        let t = n
            .inputs
            .iter()
            .map(|id| tangents[id].clone())
            .collect::<Vec<_>>();
        use tg::{Binary, Op::*};
        let id = match &n.op {
            FloatBinary {
                op: Binary::Add | Binary::Sub,
            } => b.emit(n.op.clone(), t)?,
            FloatBinary { op: Binary::Mul } => {
                let l = b.emit(
                    FloatBinary { op: Binary::Mul },
                    vec![t[0].clone(), n.inputs[1].clone()],
                )?;
                let r = b.emit(
                    FloatBinary { op: Binary::Mul },
                    vec![n.inputs[0].clone(), t[1].clone()],
                )?;
                b.emit(FloatBinary { op: Binary::Add }, vec![l, r])?
            }
            FloatBinary { op: Binary::Div } => {
                let l = b.emit(
                    FloatBinary { op: Binary::Mul },
                    vec![t[0].clone(), n.inputs[1].clone()],
                )?;
                let r = b.emit(
                    FloatBinary { op: Binary::Mul },
                    vec![n.inputs[0].clone(), t[1].clone()],
                )?;
                let numerator = b.emit(FloatBinary { op: Binary::Sub }, vec![l, r])?;
                let denominator = b.emit(
                    FloatBinary { op: Binary::Mul },
                    vec![n.inputs[1].clone(), n.inputs[1].clone()],
                )?;
                b.emit(
                    FloatBinary { op: Binary::Div },
                    vec![numerator, denominator],
                )?
            }
            FloatMatmul => {
                let l = b.emit(FloatMatmul, vec![t[0].clone(), n.inputs[1].clone()])?;
                let r = b.emit(FloatMatmul, vec![n.inputs[0].clone(), t[1].clone()])?;
                b.emit(FloatBinary { op: Binary::Add }, vec![l, r])?
            }
            FloatUnary {
                op: tg::FloatUnary::Neg,
            } => b.emit(n.op.clone(), t)?,
            FloatUnary {
                op: tg::FloatUnary::Exp,
            } => b.emit(
                FloatBinary { op: Binary::Mul },
                vec![t[0].clone(), n.id.clone()],
            )?,
            FloatUnary {
                op: tg::FloatUnary::Log,
            } => b.emit(
                FloatBinary { op: Binary::Div },
                vec![t[0].clone(), n.inputs[0].clone()],
            )?,
            FloatUnary {
                op: tg::FloatUnary::Sin | tg::FloatUnary::Cos,
            } => {
                let is_sin = matches!(
                    n.op,
                    FloatUnary {
                        op: tg::FloatUnary::Sin
                    }
                );
                let opposite = b.emit(
                    FloatUnary {
                        op: if is_sin {
                            tg::FloatUnary::Cos
                        } else {
                            tg::FloatUnary::Sin
                        },
                    },
                    vec![n.inputs[0].clone()],
                )?;
                let factor = if is_sin {
                    opposite
                } else {
                    b.emit(
                        FloatUnary {
                            op: tg::FloatUnary::Neg,
                        },
                        vec![opposite],
                    )?
                };
                b.emit(FloatBinary { op: Binary::Mul }, vec![t[0].clone(), factor])?
            }
            Reshape { .. }
            | Permute { .. }
            | Broadcast { .. }
            | Slice { .. }
            | Concat { .. }
            | Stack { .. }
            | FloatReduce {
                op: tg::FloatReduce::Sum | tg::FloatReduce::Mean,
                ..
            }
            | FloatReduceAxes {
                op: tg::FloatReduce::Sum | tg::FloatReduce::Mean,
                ..
            } => b.emit(n.op.clone(), t)?,
            FloatAssertFinite => t[0].clone(),
            _ => {
                return Err(bad(format!(
                    "vmap JVP unsupported derivative rule at {}",
                    n.id
                )))
            }
        };
        if b.values[&id].shape != meta.shape || b.values[&id].dtype != meta.dtype {
            return Err(bad("vmap JVP tangent metadata mismatch"));
        }
        tangents.insert(n.id.clone(), id);
    }
    let mut outputs = source.outputs.clone();
    let mut tangent_outputs = BTreeMap::new();
    for id in &source.outputs {
        let tid = &tangents[id];
        // Always distinct identity so multiple primal outputs with the same
        // tangent value can select arbitrary independent output axes.
        let name = b.emit(
            tg::Op::Reshape {
                shape: b.values[tid].shape.clone(),
            },
            vec![tid.clone()],
        )?;
        outputs.push(name.clone());
        mapping.output_axes.insert(
            name.clone(),
            *spec
                .output_axes
                .get(id)
                .ok_or_else(|| bad("vmap JVP output axis missing"))?,
        );
        tangent_outputs.insert(id.clone(), name);
    }
    let derived = tg::Graph {
        version: source.version,
        inputs,
        nodes: b.nodes,
        outputs,
    };
    let vmapped = lower(&derived, &mapping, limits)?;
    // Map original source outputs directly to the transformed tangent output.
    for name in tangent_outputs.values_mut() {
        *name = vmapped.outputs[name].clone();
    }
    Ok(VmapJvpPlan {
        vmapped,
        tangent_inputs,
        tangent_outputs,
    })
}

mod reverse;
pub use reverse::{lower_vjp, VmapVjpPlan, VmapVjpSpec};

/// Explicit checked lane-value transformation. This path uses the same
/// input-axis convention as native vmap but returns one output TensorSet
/// or structured error per lane (rather than inventing missing output
/// payloads). It is intentionally isolated CPU-native execution, not the
/// single-dispatch vectorized fast path. Default `lower` is unchanged.
pub fn lower_error_values(
    source: &tg::Graph,
    spec: &VmapSpec,
    check_nan: bool,
    check_float_division: bool,
    limits: tg::functional::BatchLimits,
) -> Result<tg::functional::BatchPlan> {
    let v = tg::validate(source, &limits.graph).map_err(ext)?;
    let mut axes = BTreeMap::new();
    for input in source.inputs.iter().filter(|i| i.constant.is_none()) {
        let mapped = spec
            .input_axes
            .get(&input.id)
            .ok_or_else(|| bad("functional vmap missing input axis"))?;
        let mapped = mapped.map(|a| axis(a, input.shape.len() + 1)).transpose()?;
        axes.insert(input.id.clone(), mapped);
    }
    if axes.len() != spec.input_axes.len() || spec.output_axes.len() != source.outputs.len() {
        return Err(bad("functional vmap axes signature"));
    }
    // The output axes are validated but lane reports contain the original
    // shape by contract. There is no fabricated output for a failed lane.
    for id in &source.outputs {
        let a = *spec
            .output_axes
            .get(id)
            .ok_or_else(|| bad("functional vmap missing output axis"))?;
        axis(a, v.values()[id].shape.len() + 1)?;
    }
    tg::functional::compile(
        &tg::functional::Region::Graph(source.clone()),
        tg::functional::BatchSpec {
            lanes: spec.batch,
            axes,
            check_nan,
            check_float_division,
        },
        limits,
    )
    .map_err(ext)
}
pub mod error_masks;
