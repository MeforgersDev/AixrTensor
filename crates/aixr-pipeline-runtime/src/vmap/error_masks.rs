//! Single-native-DAG functional checking for a bounded arithmetic/index
//! subset. Error masks themselves are typed graph values; checked operands
//! are sanitized using actual Compare/Select before potentially failing
//! kernels execute. Decoding masks never invents output for a failed lane.
use super::{axis, lower, VmapPlan, VmapSpec};
use crate::{bad, ext, Result};
use aixr_typed_graph as t;
use std::collections::BTreeSet;
use t::functional::{ErrorKind, LaneError, LaneValue};
use t::{
    Binary, Compare, DType, Data, FloatScalar, Input, IntegerBinary, Logical, Node, Op, Overflow,
};

#[derive(Clone, Debug)]
struct Mask {
    source: String,
    kind: ErrorKind,
    generated: String,
}
#[derive(Debug)]
pub struct MaskedVmapPlan {
    transformed: VmapPlan,
    masks: Vec<Mask>,
    outputs: Vec<(String, usize, Vec<usize>)>,
    limits: t::Limits,
}
#[derive(Debug)]
pub struct MaskedVmapReport {
    pub lanes: Vec<LaneValue>,
    pub native_executed_nodes: usize,
    pub native_dispatches: Option<u64>,
    pub device: &'static str,
}
struct Rewrite<'a> {
    g: t::Graph,
    names: BTreeSet<String>,
    next: usize,
    masks: Vec<Mask>,
    limits: &'a t::Limits,
}
impl Rewrite<'_> {
    fn name(&mut self) -> Result<String> {
        loop {
            let name = format!("__error_mask{}", self.next);
            self.next = self
                .next
                .checked_add(1)
                .ok_or_else(|| bad("mask name overflow"))?;
            if name.len() > self.limits.max_id_bytes {
                return Err(bad("error mask ID cap"));
            }
            if self.names.insert(name.clone()) {
                return Ok(name);
            }
        }
    }
    fn emit(&mut self, op: Op, args: &[&str]) -> Result<String> {
        if self.g.nodes.len() >= self.limits.max_nodes {
            return Err(bad("error mask node cap"));
        }
        let id = self.name()?;
        self.g.nodes.push(Node {
            id: id.clone(),
            op,
            inputs: args.iter().map(|x| x.to_string()).collect(),
        });
        Ok(id)
    }
    fn constant(&mut self, dtype: DType, value: i64) -> Result<String> {
        let data = match dtype {
            DType::I32 => Data::I32(vec![i32::try_from(value).map_err(ext)?]),
            DType::I64 => Data::I64(vec![value]),
            DType::U8 => Data::U8(vec![u8::try_from(value).map_err(ext)?]),
            DType::F32 => Data::F32(vec![FloatScalar::from_value(value as f64)]),
            DType::F64 => Data::F64(vec![FloatScalar::from_value(value as f64)]),
            DType::Bool => return Err(bad("not numeric mask constant")),
        };
        self.const_data(data)
    }
    fn const_data(&mut self, data: Data) -> Result<String> {
        if self.g.inputs.len() >= self.limits.max_inputs {
            return Err(bad("mask input cap"));
        }
        let id = self.name()?;
        self.g.inputs.push(Input {
            id: id.clone(),
            shape: vec![],
            dtype: data.dtype(),
            constant: Some(data),
        });
        Ok(id)
    }
    fn compare(&mut self, op: Compare, a: &str, b: &str) -> Result<String> {
        self.emit(Op::Compare { op }, &[a, b])
    }
    fn logic(&mut self, op: Logical, a: &str, b: &str) -> Result<String> {
        self.emit(Op::Logical { op }, &[a, b])
    }
    fn mask(&mut self, source: &str, kind: ErrorKind, predicate: &str, rank: usize) -> Result<()> {
        let id = if rank == 0 {
            predicate.to_owned()
        } else {
            self.emit(
                Op::BoolReduce {
                    op: t::BoolReduce::Any,
                    axis: None,
                },
                &[predicate],
            )?
        };
        self.masks.push(Mask {
            source: source.into(),
            kind,
            generated: id,
        });
        Ok(())
    }
    fn nan(&mut self, source: &str, rank: usize) -> Result<()> {
        let mask = self.compare(Compare::Ne, source, source)?;
        self.mask(source, ErrorKind::NaN, &mask, rank)
    }
    fn nonfinite(&mut self, source: &str, input: &str, dtype: DType, rank: usize) -> Result<()> {
        let pos = vec![FloatScalar::from_value(f64::INFINITY)];
        let neg = vec![FloatScalar::from_value(f64::NEG_INFINITY)];
        let a = self.const_data(if dtype == DType::F32 {
            Data::F32(pos)
        } else {
            Data::F64(pos)
        })?;
        let b = self.const_data(if dtype == DType::F32 {
            Data::F32(neg)
        } else {
            Data::F64(neg)
        })?;
        let nan = self.compare(Compare::Ne, input, input)?;
        let plus = self.compare(Compare::Eq, input, &a)?;
        let minus = self.compare(Compare::Eq, input, &b)?;
        let inf = self.logic(Logical::Or, &plus, &minus)?;
        let mask = self.logic(Logical::Or, &inf, &nan)?;
        self.mask(source, ErrorKind::NonFinite, &mask, rank)
    }
    /// Integral 0/1 masks select exactly without overflow: (1-m)*x
    /// plus m when replacement=1. Wrapping kernels are safe even for
    /// MIN/MAX because each scalar product is either zero or x and the
    /// additive terms are disjoint. This avoids unimplemented device
    /// general Select while preserving IEEE float Select on CPU.
    fn safe_integer(
        &mut self,
        dtype: DType,
        mask: &str,
        original: &str,
        replacement_one: bool,
    ) -> Result<String> {
        let not = self.emit(Op::Not, &[mask])?;
        let keep = self.emit(
            Op::Cast {
                to: dtype,
                mode: t::CastMode::Exact,
            },
            &[&not],
        )?;
        let payload = self.emit(
            Op::IntegerBinary {
                op: IntegerBinary::Mul,
                overflow: Overflow::Wrapping,
            },
            &[&keep, original],
        )?;
        if !replacement_one {
            return Ok(payload);
        }
        let replace = self.emit(
            Op::Cast {
                to: dtype,
                mode: t::CastMode::Exact,
            },
            &[mask],
        )?;
        self.emit(
            Op::IntegerBinary {
                op: IntegerBinary::Add,
                overflow: Overflow::Wrapping,
            },
            &[&payload, &replace],
        )
    }
    fn safe_divisor(
        &mut self,
        n: &Node,
        source: &t::ValidatedGraph,
        check_float_division: bool,
    ) -> Result<String> {
        let a = &n.inputs[0];
        let b = &n.inputs[1];
        let info = &source.values()[b];
        let shape = &source.values()[&n.id].shape;
        if source.values()[&n.id].elements == 0 {
            return Ok(b.clone());
        }
        let checked_int = matches!(
            n.op,
            Op::IntegerBinary {
                op: IntegerBinary::Div,
                overflow: Overflow::Checked
            }
        );
        if info.dtype.is_float() && !check_float_division {
            return Ok(b.clone());
        }
        let zero = self.constant(info.dtype, 0)?;
        let one = self.constant(info.dtype, 1)?;
        let invalid = self.compare(Compare::Eq, b, &zero)?;
        self.mask(&n.id, ErrorKind::DivideByZero, &invalid, info.shape.len())?;
        let mut all = invalid;
        if checked_int && matches!(info.dtype, DType::I32 | DType::I64) {
            let min = self.constant(
                info.dtype,
                if info.dtype == DType::I32 {
                    i32::MIN as i64
                } else {
                    i64::MIN
                },
            )?;
            let neg = self.constant(info.dtype, -1)?;
            let x = self.compare(Compare::Eq, a, &min)?;
            let y = self.compare(Compare::Eq, b, &neg)?;
            let ov = self.logic(Logical::And, &x, &y)?;
            self.mask(&n.id, ErrorKind::Overflow, &ov, shape.len())?;
            all = self.logic(Logical::Or, &all, &ov)?;
        }
        if info.dtype.is_integer() {
            self.safe_integer(info.dtype, &all, b, true)
        } else {
            self.emit(Op::Select, &[&all, &one, b])
        }
    }
    fn safe_index(&mut self, n: &Node, source: &t::ValidatedGraph, axis: usize) -> Result<String> {
        let x = &source.values()[&n.inputs[0]];
        let ix = &source.values()[&n.inputs[1]];
        if x.shape[axis] == 0 && ix.elements > 0 {
            return Err(bad("masked gather cannot sanitize empty indexed extent"));
        }
        if ix.elements == 0 {
            return Ok(n.inputs[1].clone());
        }
        let zero = self.constant(DType::I64, 0)?;
        let upper = self.constant(DType::I64, i64::try_from(x.shape[axis]).map_err(ext)?)?;
        let neg = self.compare(Compare::Lt, &n.inputs[1], &zero)?;
        let high = self.compare(Compare::Ge, &n.inputs[1], &upper)?;
        let mask = self.logic(Logical::Or, &neg, &high)?;
        self.mask(&n.id, ErrorKind::OutOfBounds, &mask, ix.shape.len())?;
        self.safe_integer(DType::I64, &mask, &n.inputs[1], false)
    }
}
/// A deliberately bounded pure source dialect. Checked arithmetic without
/// a proven safe rewrite is rejected during lowering, never executed
/// fail-fast inside a supposedly functional batch. For general branches and
/// unsupported checked arithmetic, use lower_error_values/functional region.
pub fn lower_masked(
    source: &t::Graph,
    spec: &VmapSpec,
    check_nan: bool,
    check_float_division: bool,
    limits: &t::Limits,
) -> Result<MaskedVmapPlan> {
    let v = t::validate(source, limits).map_err(ext)?;
    let mut r = Rewrite {
        g: t::Graph {
            version: 1,
            inputs: source.inputs.clone(),
            nodes: vec![],
            outputs: source.outputs.clone(),
        },
        names: v.values().keys().cloned().collect(),
        next: 0,
        masks: vec![],
        limits,
    };
    if check_nan {
        for input in &source.inputs {
            if input.dtype.is_float() {
                r.nan(&input.id, input.shape.len())?;
            }
        }
    }
    for &index in v.order() {
        let original = &source.nodes[index];
        let mut node = original.clone();
        match &original.op {
            Op::FloatBinary { op: Binary::Div }
            | Op::IntegerBinary {
                op: IntegerBinary::Div | IntegerBinary::Rem,
                ..
            } => node.inputs[1] = r.safe_divisor(original, &v, check_float_division)?,
            Op::Gather { axis } | Op::GatherAxis { axis } | Op::IndexSelect { axis } => {
                node.inputs[1] = r.safe_index(original, &v, *axis)?
            }
            Op::FloatAssertFinite => {
                let input = &v.values()[&node.inputs[0]];
                r.nonfinite(&node.id, &node.inputs[0], input.dtype, input.shape.len())?;
                node.op = Op::Reshape {
                    shape: input.shape.clone(),
                };
            }
            Op::FloatBinary { .. }
            | Op::FloatUnary { .. }
            | Op::FloatPowI { .. }
            | Op::FloatUnaryChain { .. }
            | Op::FloatMatmul
            | Op::FloatReduce { .. }
            | Op::FloatReduceAxes { .. }
            | Op::Select
            | Op::Compare { .. }
            | Op::Logical { .. }
            | Op::Not
            | Op::BoolReduce { .. }
            | Op::BoolReduceAxes { .. }
            | Op::Reshape { .. }
            | Op::Permute { .. }
            | Op::Broadcast { .. }
            | Op::Concat { .. }
            | Op::Stack { .. }
            | Op::Slice { .. } => {}
            Op::IntegerBinary {
                overflow: Overflow::Wrapping | Overflow::Saturating,
                ..
            }
            | Op::IntegerUnary {
                overflow: Overflow::Wrapping | Overflow::Saturating,
                ..
            }
            | Op::IntegerMatmul {
                overflow: Overflow::Wrapping | Overflow::Saturating,
            }
            | Op::IntegerReduce {
                overflow: Overflow::Wrapping | Overflow::Saturating,
                ..
            }
            | Op::IntegerReduceAxes {
                overflow: Overflow::Wrapping | Overflow::Saturating,
                ..
            } => {}
            _ => return Err(bad(format!("no functional mask lowering for {}", node.id))),
        }
        if r.g.nodes.len() >= limits.max_nodes {
            return Err(bad("mask node cap"));
        }
        r.g.nodes.push(node);
        let info = &v.values()[&original.id];
        if check_nan && info.dtype.is_float() {
            r.nan(&original.id, info.shape.len())?;
        }
    }
    let mut axes = spec.clone();
    let mut outputs = Vec::new();
    for id in &source.outputs {
        let shape = v.values()[id].shape.clone();
        let out_axis = axis(
            *spec
                .output_axes
                .get(id)
                .ok_or_else(|| bad("masked missing output axis"))?,
            shape.len() + 1,
        )?;
        outputs.push((id.clone(), out_axis, shape));
    }
    if spec.output_axes.len() != outputs.len() {
        return Err(bad("masked output axes signature"));
    }
    for mask in &r.masks {
        r.g.outputs.push(mask.generated.clone());
        axes.output_axes.insert(mask.generated.clone(), 0);
    }
    let transformed = lower(&r.g, &axes, limits)?;
    Ok(MaskedVmapPlan {
        transformed,
        masks: r.masks,
        outputs,
        limits: limits.clone(),
    })
}
fn lane_data(data: &Data, lane: usize, axis: usize, shape: &[usize], batch: usize) -> Result<Data> {
    let count = if shape.contains(&0) {
        0
    } else {
        shape.iter().try_fold(1usize, |n, v| {
            n.checked_mul(*v)
                .ok_or_else(|| bad("mask output shape overflow"))
        })?
    };
    let suffix = if count == 0 {
        1
    } else {
        shape[axis..].iter().try_fold(1usize, |n, v| {
            n.checked_mul(*v)
                .ok_or_else(|| bad("mask output suffix overflow"))
        })?
    };
    let indices = (0..count)
        .map(|i| (i / suffix * batch + lane) * suffix + i % suffix)
        .collect::<Vec<_>>();
    macro_rules! pick {
        ($v:ident,$t:ident) => {
            Data::$t(indices.iter().map(|&i| $v[i]).collect())
        };
    }
    Ok(match data {
        Data::F32(v) => pick!(v, F32),
        Data::F64(v) => pick!(v, F64),
        Data::I32(v) => pick!(v, I32),
        Data::I64(v) => pick!(v, I64),
        Data::U8(v) => pick!(v, U8),
        Data::Bool(v) => pick!(v, Bool),
    })
}
impl MaskedVmapPlan {
    pub fn graph(&self) -> &t::Graph {
        &self.transformed.graph
    }
    fn decode(
        &self,
        values: &t::TensorSet,
        executed: usize,
        dispatches: Option<u64>,
        device: &'static str,
    ) -> Result<MaskedVmapReport> {
        let n = self.transformed.batch;
        let mut masks = vec![];
        for m in &self.masks {
            let id = &self.transformed.outputs[&m.generated];
            let literal = values
                .get(id)
                .ok_or_else(|| bad("native mask output missing"))?;
            let Data::Bool(bits) = &literal.data else {
                return Err(bad("native error mask dtype"));
            };
            if literal.shape != [n] || bits.len() != n {
                return Err(bad("native error mask shape"));
            }
            masks.push(bits);
        }
        let mut lanes = vec![];
        for lane in 0..n {
            if let Some((idx, _)) = masks.iter().enumerate().find(|(_, v)| v[lane]) {
                let m = &self.masks[idx];
                lanes.push(LaneValue::Error(LaneError {
                    lane,
                    source: m.source.clone(),
                    branch_path: vec![],
                    kind: m.kind.clone(),
                    detail: "native functional mask set".into(),
                }));
            } else {
                let mut outputs = t::TensorSet::new();
                for (id, axis, shape) in &self.outputs {
                    let value = values
                        .get(&self.transformed.outputs[id])
                        .ok_or_else(|| bad("native masked output missing"))?;
                    outputs.insert(
                        id.clone(),
                        t::Literal {
                            shape: shape.clone(),
                            data: lane_data(&value.data, lane, *axis, shape, n)?,
                        },
                    );
                }
                lanes.push(LaneValue::Output(outputs));
            }
        }
        Ok(MaskedVmapReport {
            lanes,
            native_executed_nodes: executed,
            native_dispatches: dispatches,
            device,
        })
    }
    pub fn execute_cpu(&self, inputs: &t::TensorSet) -> Result<MaskedVmapReport> {
        let result = t::execute(&self.transformed.graph, inputs, &self.limits).map_err(ext)?;
        self.decode(&result.outputs, result.executed_nodes, None, result.device)
    }
    #[cfg(feature = "vulkan")]
    pub fn execute_vulkan(
        &self,
        inputs: &t::TensorSet,
        backend: &aixr_vulkan::VulkanBackend,
        max_resident_bytes: u64,
    ) -> Result<MaskedVmapReport> {
        let result = t::execute_vulkan(
            &self.transformed.graph,
            inputs,
            &self.limits,
            backend,
            max_resident_bytes,
        )
        .map_err(ext)?;
        self.decode(
            &result.outputs,
            result.executed_nodes,
            Some(result.stats.dispatches),
            result.device,
        )
    }
}

pub mod branch;
