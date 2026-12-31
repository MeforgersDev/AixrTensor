//! Native graph lowering of first-order tangent and adjoint computation.
//! No scalar evaluator participates in graph execution. Zero-seed derivative
//! terms mask singular operands *before* native arithmetic, because the
//! underlying Select is eager. Primal eager-domain checks remain in force.
use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DerivativeMode {
    Jvp,
    Vjp,
}
#[derive(Debug)]
pub struct DerivativeGraphPlan {
    base: FormulaGraphPlan,
    graph: tg::Graph,
    validated: tg::ValidatedGraph,
    mode: DerivativeMode,
    seed_specs: Vec<Option<(Type, Vec<usize>)>>,
    derivative_ids: Vec<Option<String>>,
    derivative_specs: Vec<Option<(Type, Vec<usize>)>>,
    logical_admission_bytes: usize,
}
#[derive(Debug)]
pub struct DerivativeGraphExecution {
    pub primals: Vec<tg::Literal>,
    /// JVP: formula output order. VJP: original input order (broadcast
    /// cotangents reduced to each original input shape). Bool ports None.
    pub derivatives: Vec<Option<tg::Literal>>,
    pub mode: DerivativeMode,
    pub device: &'static str,
    pub executed_nodes: usize,
    pub validated_scalar_work: u64,
    pub logical_admission_bytes: usize,
    pub worker_thread: Option<String>,
    pub job_sequence: Option<u64>,
}
fn seed_id(i: usize) -> String {
    format!("derivative_seed_{i}")
}
struct Gen<'a> {
    b: Builder,
    seq: usize,
    constants: BTreeMap<(u8, u64), String>,
    shape: &'a [usize],
}
impl<'a> Gen<'a> {
    fn new(base: &'a FormulaGraphPlan) -> Self {
        Self {
            b: Builder {
                graph: base.graph.clone(),
                limits: base.limits.clone(),
            },
            seq: 0,
            constants: BTreeMap::new(),
            shape: &base.shape,
        }
    }
    fn node(&mut self, inputs: Vec<String>, op: tg::Op) -> Result<String> {
        let id = format!("derivative_{}", self.seq);
        self.seq = self.seq.checked_add(1).ok_or(FormulaError::Overflow)?;
        self.b.node(id, inputs, op)
    }
    fn guard(&mut self, value: String) -> Result<String> {
        self.node(vec![value], tg::Op::FloatAssertFinite)
    }
    fn fbin(&mut self, op: tg::Binary, a: &str, b: &str) -> Result<String> {
        let out = self.node(vec![a.to_owned(), b.to_owned()], tg::Op::FloatBinary { op })?;
        self.guard(out)
    }
    fn unary(&mut self, op: tg::FloatUnary, x: &str) -> Result<String> {
        let out = self.node(vec![x.to_owned()], tg::Op::FloatUnary { op })?;
        self.guard(out)
    }
    fn compare(&mut self, op: tg::Compare, a: &str, b: &str) -> Result<String> {
        self.node(vec![a.to_owned(), b.to_owned()], tg::Op::Compare { op })
    }
    fn sel(&mut self, c: &str, a: &str, b: &str) -> Result<String> {
        self.node(
            vec![c.to_owned(), a.to_owned(), b.to_owned()],
            tg::Op::Select,
        )
    }
    fn c(&mut self, ty: Type, value: f64) -> Result<String> {
        let key = match ty {
            Type::F32 => (0, (value as f32).to_bits() as u64),
            Type::F64 => (1, value.to_bits()),
            Type::Bool => return Err(graph_error("floating derivative constant required")),
        };
        if let Some(id) = self.constants.get(&key) {
            return Ok(id.clone());
        }
        let id = format!("derivative_constant_{}", self.constants.len());
        self.b.input(tg::Input {
            id: id.clone(),
            shape: vec![],
            dtype: dtype(ty),
            constant: Some(literal(Value::number(ty, value)?)),
        })?;
        self.constants.insert(key, id.clone());
        Ok(id)
    }
    fn expanded_zero(&mut self, ty: Type) -> Result<String> {
        let z = self.c(ty, 0.)?;
        if self.shape.is_empty() {
            Ok(z)
        } else {
            self.node(
                vec![z],
                tg::Op::Broadcast {
                    shape: self.shape.to_vec(),
                },
            )
        }
    }
    fn seed(&mut self, i: usize, ty: Type, shape: &[usize]) -> Result<String> {
        let id = seed_id(i);
        self.b.input(tg::Input {
            id: id.clone(),
            dtype: dtype(ty),
            shape: shape.to_vec(),
            constant: None,
        })?;
        let g = self.guard(id)?;
        if shape == self.shape {
            Ok(g)
        } else {
            self.node(
                vec![g],
                tg::Op::Broadcast {
                    shape: self.shape.to_vec(),
                },
            )
        }
    }
    fn safe(&mut self, active: &str, value: &str, ty: Type) -> Result<String> {
        let one = self.c(ty, 1.)?;
        self.sel(active, value, &one)
    }
    fn active(&mut self, seed: &str, ty: Type) -> Result<String> {
        let zero = self.c(ty, 0.)?;
        self.compare(tg::Compare::Ne, seed, &zero)
    }
    fn unary_term(
        &mut self,
        kind: UnaryOp,
        ty: Type,
        x: &str,
        y: &str,
        seed: &str,
    ) -> Result<String> {
        use tg::{Binary as B, Compare as C, FloatUnary as U};
        let active = self.active(seed, ty)?;
        let zero = self.c(ty, 0.)?;
        // The scalar engine skips an inactive seed before computing any
        // local Jacobian. Mask operands that could overflow or divide by
        // zero even in an otherwise inactive vector lane.
        let x = self.safe(&active, x, ty)?;
        let y = self.safe(&active, y, ty)?;
        let out = match kind {
            UnaryOp::Neg => self.unary(U::Neg, seed)?,
            UnaryOp::Exp => self.fbin(B::Mul, seed, &y)?,
            UnaryOp::Log => self.fbin(B::Div, seed, &x)?,
            UnaryOp::Sqrt => {
                let half = self.c(ty, 0.5)?;
                let s = self.fbin(B::Mul, seed, &half)?;
                self.fbin(B::Div, &s, &y)?
            }
            UnaryOp::Abs => {
                let one = self.c(ty, 1.)?;
                let minus = self.c(ty, -1.)?;
                let pos = self.compare(C::Gt, &x, &zero)?;
                let neg = self.compare(C::Lt, &x, &zero)?;
                let nonpos = self.sel(&neg, &minus, &zero)?;
                let partial = self.sel(&pos, &one, &nonpos)?;
                self.fbin(B::Mul, seed, &partial)?
            }
            UnaryOp::Relu => {
                let one = self.c(ty, 1.)?;
                let pos = self.compare(C::Gt, &x, &zero)?;
                let partial = self.sel(&pos, &one, &zero)?;
                self.fbin(B::Mul, seed, &partial)?
            }
            UnaryOp::Sin => {
                let c = self.unary(U::Cos, &x)?;
                self.fbin(B::Mul, seed, &c)?
            }
            UnaryOp::Cos => {
                let s = self.unary(U::Sin, &x)?;
                let v = self.fbin(B::Mul, seed, &s)?;
                self.unary(U::Neg, &v)?
            }
            UnaryOp::Tanh => {
                let one = self.c(ty, 1.)?;
                let square = self.fbin(B::Mul, &y, &y)?;
                let v = self.fbin(B::Sub, &one, &square)?;
                self.fbin(B::Mul, seed, &v)?
            }
            UnaryOp::Sigmoid => {
                let one = self.c(ty, 1.)?;
                let complement = self.fbin(B::Sub, &one, &y)?;
                let v = self.fbin(B::Mul, &y, &complement)?;
                self.fbin(B::Mul, seed, &v)?
            }
            UnaryOp::Softplus => {
                let s = self.unary(U::Sigmoid, &x)?;
                self.fbin(B::Mul, seed, &s)?
            }
            UnaryOp::PowI(0) => return self.expanded_zero(ty),
            UnaryOp::PowI(1) => seed.to_owned(),
            UnaryOp::PowI(power) => {
                // Public formula powers are [-1024,1024]. The native graph
                // admits -1025 for precisely this first derivative.
                let exponent = power.checked_sub(1).ok_or(FormulaError::Overflow)?;
                let p = self.node(vec![x], tg::Op::FloatPowI { exponent })?;
                let p = self.guard(p)?;
                let k = self.c(ty, f64::from(power))?;
                let p = self.fbin(B::Mul, &k, &p)?;
                self.fbin(B::Mul, seed, &p)?
            }
        };
        self.sel(&active, &out, &zero)
    }
    fn binary_term(
        &mut self,
        kind: BinaryOp,
        ty: Type,
        primals: (&str, &str, &str),
        seed: &str,
        left: bool,
    ) -> Result<String> {
        use tg::{Binary as B, Compare as C, FloatUnary as U};
        let active = self.active(seed, ty)?;
        let zero = self.c(ty, 0.)?;
        let (a, b, y) = primals;
        // Eager vector evaluation must not inspect singular local values on
        // inactive rows, nor overflow irrelevant derivative intermediates.
        let a = self.safe(&active, a, ty)?;
        let b = self.safe(&active, b, ty)?;
        let y = self.safe(&active, y, ty)?;
        let out = match (kind, left) {
            (BinaryOp::Add, _) | (BinaryOp::Sub, true) => seed.to_owned(),
            (BinaryOp::Sub, false) => self.unary(U::Neg, seed)?,
            (BinaryOp::Mul, true) => self.fbin(B::Mul, seed, &b)?,
            (BinaryOp::Mul, false) => self.fbin(B::Mul, seed, &a)?,
            (BinaryOp::Div, true) => self.fbin(B::Div, seed, &b)?,
            (BinaryOp::Div, false) => {
                let t = self.fbin(B::Div, &y, &b)?;
                let t = self.fbin(B::Mul, seed, &t)?;
                self.unary(U::Neg, &t)?
            }
            (BinaryOp::Min, _) | (BinaryOp::Max, _) => {
                let equal = self.compare(C::Eq, &a, &b)?;
                let prefer = self.compare(
                    if (kind == BinaryOp::Min) == left {
                        C::Lt
                    } else {
                        C::Gt
                    },
                    &a,
                    &b,
                )?;
                let one = self.c(ty, 1.)?;
                let half = self.c(ty, 0.5)?;
                let strict = self.sel(&prefer, &one, &zero)?;
                let partial = self.sel(&equal, &half, &strict)?;
                self.fbin(B::Mul, seed, &partial)?
            }
        };
        self.sel(&active, &out, &zero)
    }
    fn cast(&mut self, x: &str, to: Type) -> Result<String> {
        let v = self.node(
            vec![x.to_owned()],
            tg::Op::Cast {
                to: dtype(to),
                mode: tg::CastMode::RoundFloat,
            },
        )?;
        self.guard(v)
    }
    fn accumulate(&mut self, slot: &mut Option<String>, term: String, ty: Type) -> Result<()> {
        let zero = self.c(ty, 0.)?;
        let active = self.active(&term, ty)?;
        *slot = Some(match slot.as_ref() {
            None => self.sel(&active, &term, &zero)?,
            Some(previous) => {
                let sum = self.fbin(tg::Binary::Add, previous, &term)?;
                self.sel(&active, &sum, previous)?
            }
        });
        Ok(())
    }
    fn reduce_to(&mut self, source: String, target: &[usize]) -> Result<String> {
        let pad = self.shape.len() - target.len();
        let axes = (0..self.shape.len())
            .filter(|&i| i < pad || (target[i - pad] == 1 && self.shape[i] != 1))
            .collect::<Vec<_>>();
        let reduced = if axes.is_empty() {
            source
        } else {
            let v = self.node(
                vec![source],
                tg::Op::FloatReduceAxes {
                    op: tg::FloatReduce::Sum,
                    axes,
                    keepdim: true,
                },
            )?;
            self.guard(v)?
        };
        if target == self.shape {
            Ok(reduced)
        } else {
            self.node(
                vec![reduced],
                tg::Op::Reshape {
                    shape: target.to_vec(),
                },
            )
        }
    }
}
fn required(v: &[Option<String>], id: NodeId) -> Result<&str> {
    v[id.0]
        .as_deref()
        .ok_or_else(|| graph_error("missing floating derivative value"))
}
impl CompiledFormula {
    /// Lower optimized SSA, primal guards, and its native derivative
    /// together into one checked graph. All expansion is bounded by both
    /// formula work limits and native graph limits.
    pub fn lower_derivative_graph(
        &self,
        mode: DerivativeMode,
        shape: &[usize],
        input_shapes: &[Vec<usize>],
        limits: &tg::Limits,
    ) -> Result<DerivativeGraphPlan> {
        let base = self.lower_broadcast_graph(shape, input_shapes, limits)?;
        self.work(base.rows, if mode == DerivativeMode::Jvp { 3 } else { 4 })?;
        let mut g = Gen::new(&base);
        let primal = &base.primal_ids;
        let seed_specs = match mode {
            DerivativeMode::Jvp => self
                .inputs
                .iter()
                .zip(input_shapes)
                .map(|(s, shape)| s.ty.is_float().then(|| (s.ty, shape.clone())))
                .collect::<Vec<_>>(),
            DerivativeMode::Vjp => self
                .output_types()
                .map(|ty| ty.is_float().then(|| (ty, shape.to_vec())))
                .collect(),
        };
        let expanded_seeds = seed_specs
            .iter()
            .enumerate()
            .map(|(i, s)| {
                s.as_ref()
                    .map(|(ty, shape)| g.seed(i, *ty, shape))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let derivative_ids = match mode {
            DerivativeMode::Jvp => {
                let mut tangent = Vec::with_capacity(self.nodes.len());
                for (i, n) in self.nodes.iter().enumerate() {
                    if n.ty == Type::Bool {
                        tangent.push(None);
                        continue;
                    }
                    let id = match n.op {
                        Operation::Input(i) => expanded_seeds[i]
                            .clone()
                            .ok_or_else(|| graph_error("missing input tangent"))?,
                        Operation::Constant(_) => g.expanded_zero(n.ty)?,
                        Operation::Unary { kind, x } => g.unary_term(
                            kind,
                            n.ty,
                            &primal[x.0],
                            &primal[i],
                            required(&tangent, x)?,
                        )?,
                        Operation::Binary { kind, a, b } => {
                            let p = (&primal[a.0][..], &primal[b.0][..], &primal[i][..]);
                            let left =
                                g.binary_term(kind, n.ty, p, required(&tangent, a)?, true)?;
                            let right =
                                g.binary_term(kind, n.ty, p, required(&tangent, b)?, false)?;
                            g.fbin(tg::Binary::Add, &left, &right)?
                        }
                        Operation::Select {
                            condition,
                            when_true,
                            when_false,
                        } => g.sel(
                            &primal[condition.0],
                            required(&tangent, when_true)?,
                            required(&tangent, when_false)?,
                        )?,
                        Operation::Cast { input, to } => g.cast(required(&tangent, input)?, to)?,
                        _ => return Err(graph_error("unexpected floating derivative opcode")),
                    };
                    tangent.push(Some(id));
                }
                self.outputs
                    .iter()
                    .map(|id| tangent[id.0].clone())
                    .collect()
            }
            DerivativeMode::Vjp => {
                let mut cotangent = vec![None; self.nodes.len()];
                let mut gradients = vec![None; self.inputs.len()];
                for (&id, seed) in self.outputs.iter().zip(expanded_seeds) {
                    if let Some(seed) = seed {
                        g.accumulate(&mut cotangent[id.0], seed, self.nodes[id.0].ty)?;
                    }
                }
                for i in (0..self.nodes.len()).rev() {
                    if !self.float_dependencies[i] {
                        continue;
                    }
                    let Some(seed) = cotangent[i].clone() else {
                        continue;
                    };
                    let n = self.nodes[i];
                    match n.op {
                        Operation::Input(j) => g.accumulate(&mut gradients[j], seed, n.ty)?,
                        Operation::Constant(_) => {}
                        Operation::Unary { kind, x } => {
                            let term = g.unary_term(kind, n.ty, &primal[x.0], &primal[i], &seed)?;
                            g.accumulate(&mut cotangent[x.0], term, n.ty)?;
                        }
                        Operation::Binary { kind, a, b } => {
                            let p = (&primal[a.0][..], &primal[b.0][..], &primal[i][..]);
                            if self.float_dependencies[a.0] {
                                let term = g.binary_term(kind, n.ty, p, &seed, true)?;
                                g.accumulate(&mut cotangent[a.0], term, n.ty)?;
                            }
                            if self.float_dependencies[b.0] {
                                let term = g.binary_term(kind, n.ty, p, &seed, false)?;
                                g.accumulate(&mut cotangent[b.0], term, n.ty)?;
                            }
                        }
                        Operation::Select {
                            condition,
                            when_true,
                            when_false,
                        } => {
                            let z = g.c(n.ty, 0.)?;
                            if self.float_dependencies[when_true.0] {
                                let t = g.sel(&primal[condition.0], &seed, &z)?;
                                g.accumulate(&mut cotangent[when_true.0], t, n.ty)?;
                            }
                            if self.float_dependencies[when_false.0] {
                                let t = g.sel(&primal[condition.0], &z, &seed)?;
                                g.accumulate(&mut cotangent[when_false.0], t, n.ty)?;
                            }
                        }
                        Operation::Cast { input, .. } => {
                            let ty = self.nodes[input.0].ty;
                            let t = g.cast(&seed, ty)?;
                            g.accumulate(&mut cotangent[input.0], t, ty)?;
                        }
                        _ => return Err(graph_error("unexpected reverse floating opcode")),
                    }
                }
                let mut out = Vec::with_capacity(self.inputs.len());
                for (i, s) in self.inputs.iter().enumerate() {
                    if s.ty == Type::Bool {
                        out.push(None)
                    } else {
                        let v = match gradients[i].take() {
                            Some(v) => v,
                            None => g.expanded_zero(s.ty)?,
                        };
                        out.push(Some(g.reduce_to(v, &input_shapes[i])?));
                    }
                }
                out
            }
        };
        let derivative_specs = match mode {
            DerivativeMode::Jvp => self
                .output_types()
                .map(|ty| ty.is_float().then(|| (ty, shape.to_vec())))
                .collect::<Vec<_>>(),
            DerivativeMode::Vjp => self
                .inputs
                .iter()
                .zip(input_shapes)
                .map(|(s, shape)| s.ty.is_float().then(|| (s.ty, shape.clone())))
                .collect(),
        };
        let mut seen: BTreeSet<String> = g.b.graph.outputs.iter().cloned().collect();
        for id in derivative_ids.iter().flatten() {
            if seen.insert(id.clone()) {
                g.b.graph.outputs.push(id.clone());
            }
        }
        let graph = g.b.graph;
        let validated = tg::validate(&graph, limits).map_err(graph_error)?;
        for (id, spec) in derivative_ids.iter().zip(&derivative_specs) {
            if let (Some(id), Some((ty, shape))) = (id, spec) {
                let v = &validated.values()[id];
                if v.dtype != dtype(*ty) || v.shape != *shape {
                    return Err(graph_error("native derivative output metadata mismatch"));
                }
            } else if id.is_some() || spec.is_some() {
                return Err(graph_error("native derivative port mismatch"));
            }
        }
        let add_bytes = |sum: usize, id: &str| {
            sum.checked_add(validated.values()[id].logical_bytes)
                .ok_or(FormulaError::Overflow)
        };
        let feed = graph
            .inputs
            .iter()
            .filter(|i| i.constant.is_none())
            .try_fold(0, |s, i| add_bytes(s, &i.id))?;
        let native_outputs = graph.outputs.iter().try_fold(0, |s, id| add_bytes(s, id))?;
        let copied_outputs = base
            .result_ids
            .iter()
            .chain(derivative_ids.iter().flatten())
            .try_fold(0, |s, id| add_bytes(s, id))?;
        let logical_admission_bytes = validated
            .total_logical_bytes()
            .checked_add(feed)
            .and_then(|x| x.checked_add(native_outputs))
            .and_then(|x| x.checked_add(copied_outputs))
            .ok_or(FormulaError::Overflow)?;
        limit(
            "derivative native graph/owned payload bytes",
            logical_admission_bytes,
            limits.max_logical_bytes,
        )?;
        Ok(DerivativeGraphPlan {
            base,
            graph,
            validated,
            mode,
            seed_specs,
            derivative_ids,
            derivative_specs,
            logical_admission_bytes,
        })
    }
    /// Restore only a reproducible immutable derivative plan. The supplied
    /// formula is re-lowered under caller limits and byte-canonical graph
    /// equality is verified; untrusted checkpoint graphs never execute.
    pub fn restore_derivative_graph(
        &self,
        bytes: &[u8],
        limits: &tg::Limits,
    ) -> Result<DerivativeGraphPlan> {
        limit(
            "derivative checkpoint bytes",
            bytes.len(),
            limits.max_file_bytes,
        )?;
        let h: Checkpoint = serde_json::from_slice(bytes).map_err(graph_error)?;
        if h.version != 1 || h.signature != signature(&self.inputs) {
            return Err(graph_error(
                "derivative checkpoint version or checked input signature mismatch",
            ));
        }
        let plan = self.lower_derivative_graph(h.mode, &h.shape, &h.input_shapes, limits)?;
        if serde_json::to_vec(&h.graph).map_err(graph_error)?
            != serde_json::to_vec(&plan.graph).map_err(graph_error)?
        {
            return Err(graph_error(
                "derivative checkpoint differs from verified formula lowering",
            ));
        }
        Ok(plan)
    }
}
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SignaturePort {
    name: String,
    dtype: tg::DType,
    interval_bits: Option<(u64, u64)>,
}
fn signature(inputs: &[InputSpec]) -> Vec<SignaturePort> {
    inputs
        .iter()
        .map(|s| SignaturePort {
            name: s.name.clone(),
            dtype: dtype(s.ty),
            interval_bits: s.interval.map(|r| (r.lo.to_bits(), r.hi.to_bits())),
        })
        .collect()
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    version: u32,
    signature: Vec<SignaturePort>,
    mode: DerivativeMode,
    shape: Vec<usize>,
    input_shapes: Vec<Vec<usize>>,
    graph: tg::Graph,
}
impl DerivativeGraphPlan {
    pub fn graph(&self) -> &tg::Graph {
        &self.graph
    }
    pub fn checkpoint(&self) -> Result<Vec<u8>> {
        let data = serde_json::to_vec(&Checkpoint {
            version: 1,
            signature: signature(&self.base.signature),
            mode: self.mode,
            shape: self.base.shape.clone(),
            input_shapes: self.base.input_shapes.clone(),
            graph: self.graph.clone(),
        })
        .map_err(graph_error)?;
        limit(
            "derivative checkpoint bytes",
            data.len(),
            self.base.limits.max_file_bytes,
        )?;
        Ok(data)
    }
    fn feeds(
        &self,
        inputs: Vec<tg::Literal>,
        seeds: Vec<Option<tg::Literal>>,
    ) -> Result<tg::TensorSet> {
        let mut feeds = self.base.feeds(inputs)?;
        if seeds.len() != self.seed_specs.len() {
            return Err(graph_error("derivative seed count mismatch"));
        }
        for (i, (seed, spec)) in seeds.into_iter().zip(&self.seed_specs).enumerate() {
            match (seed, spec) {
                (None, None) => {}
                (Some(_), None) => {
                    return Err(graph_error("Boolean derivative seed must be absent"))
                }
                (seed, Some((ty, shape))) => {
                    let n = Layout::checked_numel(shape)?;
                    let value = if let Some(v) = seed {
                        if v.shape != *shape || v.data.dtype() != dtype(*ty) || v.data.len() != n {
                            return Err(graph_error("derivative seed shape/dtype mismatch"));
                        }
                        v
                    } else {
                        let mut zeros = reserve(n, "derivative zero seed")?;
                        zeros.resize(n, tg::FloatScalar::Number(0.));
                        tg::Literal {
                            shape: shape.clone(),
                            data: if *ty == Type::F32 {
                                tg::Data::F32(zeros)
                            } else {
                                tg::Data::F64(zeros)
                            },
                        }
                    };
                    feeds.insert(seed_id(i), value);
                }
            }
        }
        Ok(feeds)
    }
    fn finish(
        &self,
        r: tg::ExecutionReport,
        worker: Option<String>,
        job_sequence: Option<u64>,
    ) -> Result<DerivativeGraphExecution> {
        if r.device != "cpu:typed_native"
            || r.fallback_used
            || r.executed_nodes != self.graph.nodes.len()
            || r.validated_scalar_work != self.validated.estimated_scalar_work()
            || r.validated_logical_bytes != self.validated.total_logical_bytes()
        {
            return Err(graph_error("derivative native execution report mismatch"));
        }
        let primals = self
            .base
            .result_ids
            .iter()
            .map(|id| {
                r.outputs
                    .get(id)
                    .cloned()
                    .ok_or_else(|| graph_error("missing primal output"))
            })
            .collect::<Result<_>>()?;
        let derivatives = self
            .derivative_ids
            .iter()
            .zip(&self.derivative_specs)
            .map(|(id, spec)| match (id, spec) {
                (None, None) => Ok(None),
                (Some(id), Some((ty, shape))) => {
                    let v = r
                        .outputs
                        .get(id)
                        .ok_or_else(|| graph_error("missing derivative output"))?;
                    if v.shape != *shape || v.data.dtype() != dtype(*ty) {
                        return Err(graph_error("derivative output metadata mismatch"));
                    }
                    Ok(Some(v.clone()))
                }
                _ => Err(graph_error("derivative port invariant")),
            })
            .collect::<Result<_>>()?;
        Ok(DerivativeGraphExecution {
            primals,
            derivatives,
            mode: self.mode,
            device: r.device,
            executed_nodes: r.executed_nodes,
            validated_scalar_work: r.validated_scalar_work,
            logical_admission_bytes: self.logical_admission_bytes,
            worker_thread: worker,
            job_sequence,
        })
    }
    pub fn execute(
        &self,
        inputs: Vec<tg::Literal>,
        seeds: Vec<Option<tg::Literal>>,
    ) -> Result<DerivativeGraphExecution> {
        let feeds = self.feeds(inputs, seeds)?;
        let report = tg::execute_validated(&self.validated, &feeds).map_err(graph_error)?;
        self.finish(report, None, None)
    }
    pub fn open<'a>(
        &'a self,
        runtime: &'a Runtime,
        config: tg::SessionConfig,
    ) -> Result<DerivativeGraphSession<'a>> {
        let session = runtime
            .open_typed_session(runtime.cpu_device(), &self.graph, &self.base.limits, config)
            .map_err(graph_error)?;
        Ok(DerivativeGraphSession {
            plan: self,
            runtime,
            session: Some(session),
        })
    }
}
pub struct DerivativeGraphSession<'a> {
    plan: &'a DerivativeGraphPlan,
    runtime: &'a Runtime,
    session: Option<SessionId>,
}
impl DerivativeGraphSession<'_> {
    fn id(&self) -> SessionId {
        self.session.expect("live derivative session")
    }
    pub fn submit(
        &self,
        inputs: Vec<tg::Literal>,
        seeds: Vec<Option<tg::Literal>>,
    ) -> Result<TypedJobId> {
        let feeds = self.plan.feeds(inputs, seeds)?;
        self.runtime
            .submit_typed_job(self.id(), feeds)
            .map_err(graph_error)
    }
    pub fn collect(&self, id: TypedJobId, timeout: Duration) -> Result<DerivativeGraphExecution> {
        self.runtime
            .wait_typed_job(self.id(), id, timeout)
            .map_err(graph_error)?;
        let r = self.runtime.take_typed_result(self.id(), id);
        let release = self.runtime.release_typed_job(self.id(), id);
        let r = r.map_err(graph_error)?;
        release.map_err(graph_error)?;
        self.plan.finish(
            r.report.execution,
            Some(r.report.worker_thread),
            Some(id.sequence()),
        )
    }
    pub fn execute(
        &self,
        inputs: Vec<tg::Literal>,
        seeds: Vec<Option<tg::Literal>>,
    ) -> Result<DerivativeGraphExecution> {
        let feeds = self.plan.feeds(inputs, seeds)?;
        let id = self
            .runtime
            .reserve_typed_job(self.id())
            .map_err(graph_error)?;
        let r = match self.runtime.execute_typed_job(self.id(), id, feeds) {
            Ok(v) => v,
            Err(e) => {
                let _ = self.runtime.release_typed_job(self.id(), id);
                return Err(graph_error(e));
            }
        };
        self.plan.finish(
            r.report.execution,
            Some(r.report.worker_thread),
            Some(id.sequence()),
        )
    }
    pub fn cancel(&self, id: TypedJobId) -> Result<()> {
        self.runtime
            .cancel_typed_job(self.id(), id)
            .map_err(graph_error)
    }
    pub fn close(mut self) -> Result<()> {
        let id = self.id();
        self.runtime.close_session(id).map_err(graph_error)?;
        self.session = None;
        Ok(())
    }
}
impl Drop for DerivativeGraphSession<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.session.take() {
            let _ = self.runtime.close_session(id);
        }
    }
}
