//! Differentiable reverse and forward transformations over immutable native
//! tape nodes. VJPs are recorded as ordinary graph operations, not detached
//! numeric gradient tensors. This permits exact composition (e.g. JVP of VJP).
//! Piecewise rules use the existing first-order convention with frozen masks;
//! derivatives of discontinuous masks are not defined at the breakpoints.
//! Population layer and RMS normalization adjoints use a differentiable
//! row-scaled primitive decomposition with widened F64 accumulation.
use super::*;
use aixr_core::Layout;

#[derive(Debug, Clone, Copy)]
pub struct GraphAdLimits {
    pub max_source_nodes: usize,
    pub max_new_nodes: usize,
    /// Cumulative logical elements of newly retained tape nodes, counting
    /// aliases conservatively; not transient kernel scratch or RSS.
    pub max_new_elements: usize,
}
impl Default for GraphAdLimits {
    fn default() -> Self {
        Self {
            max_source_nodes: 100_000,
            max_new_nodes: 100_000,
            max_new_elements: 16_777_216,
        }
    }
}

#[derive(Debug)]
pub(super) struct RecordingBudget {
    nodes: usize,
    elements: usize,
}
impl RecordingBudget {
    pub(super) fn admit(&mut self, elements: usize) -> Result<()> {
        let n = self
            .nodes
            .checked_sub(1)
            .ok_or_else(|| Error::Allocation("recorded derivative node budget exceeded".into()))?;
        let e = self.elements.checked_sub(elements).ok_or_else(|| {
            Error::Allocation("recorded derivative element budget exceeded".into())
        })?;
        self.nodes = n;
        self.elements = e;
        Ok(())
    }
}

#[derive(Debug)]
pub struct RecordedGradients {
    tape: Arc<TapeKey>,
    slots: Vec<Option<Var>>,
}
impl RecordedGradients {
    pub fn get(&self, v: &Var) -> Result<Option<&Var>> {
        if !Arc::ptr_eq(&self.tape, &v.tape) {
            return Err(Error::InvalidArgument(
                "recorded gradient belongs to another tape".into(),
            ));
        }
        self.slots
            .get(v.index)
            .map(Option::as_ref)
            .ok_or_else(|| Error::Bounds("variable outside recorded differentiation root".into()))
    }
    pub fn populated(&self) -> usize {
        self.slots.iter().filter(|v| v.is_some()).count()
    }
}
fn slots(n: usize) -> Result<Vec<Option<Var>>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Error::Allocation("derivative graph slots".into()))?;
    v.resize_with(n, || None);
    Ok(v)
}

impl Tape {
    fn handle(&self, index: usize) -> Var {
        Var {
            tape: Arc::clone(&self.key),
            index,
        }
    }
    fn graph_transform<T>(
        &mut self,
        root: usize,
        limits: GraphAdLimits,
        f: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if root.checked_add(1).ok_or(Error::Overflow)? > limits.max_source_nodes {
            return Err(Error::Allocation(
                "recorded derivative source node budget exceeded".into(),
            ));
        }
        if self.recording_budget.is_some() {
            return Err(Error::InvalidArgument(
                "nested derivative recording transaction".into(),
            ));
        }
        let start = self.nodes.len();
        self.recording_budget = Some(RecordingBudget {
            nodes: limits.max_new_nodes,
            elements: limits.max_new_elements,
        });
        let result = f(self);
        self.recording_budget = None;
        if result.is_err() {
            // No new handles escape a failed transform. Original nodes and
            // saved immutable values remain valid, including earlier Gradients.
            self.nodes.truncate(start);
        }
        result
    }

    fn graph_scalar(&mut self, n: f64, dtype: DType) -> Result<Var> {
        self.constant(Tensor::full(&[], dtype, n)?)
    }
    fn graph_zero(&mut self, v: &Var) -> Result<Var> {
        let t = self.value(v)?;
        self.constant(Tensor::zeros(t.shape(), t.dtype())?)
    }
    fn graph_reshape(&mut self, v: &Var, shape: &[usize]) -> Result<Var> {
        if self.value(v)?.shape() == shape {
            return Ok(v.clone());
        }
        let c = self.contiguous(v)?;
        self.reshape(&c, shape)
    }

    /// Reduce a differentiable broadcast contribution without detaching it.
    fn graph_sum_to(&mut self, g: &Var, shape: &[usize]) -> Result<Var> {
        let old = self.value(g)?.shape();
        if shape.len() > old.len() {
            return Err(Error::Shape("recorded VJP rank mismatch".into()));
        }
        let leading = old.len() - shape.len();
        let mut axes: Vec<_> = (0..leading).collect();
        for (i, (&t, &s)) in shape.iter().zip(&old[leading..]).enumerate() {
            if t != s {
                if t != 1 {
                    return Err(Error::Shape("recorded VJP broadcast mismatch".into()));
                }
                axes.push(leading + i);
            }
        }
        let r = if axes.is_empty() {
            g.clone()
        } else {
            self.sum(g, &axes, true)?
        };
        self.graph_reshape(&r, shape)
    }

    fn graph_expand_reduction(
        &mut self,
        g: &Var,
        shape: &[usize],
        axes: &[usize],
        keepdim: bool,
    ) -> Result<Var> {
        let r = if keepdim {
            g.clone()
        } else {
            let mut lift = shape.to_vec();
            for &a in axes {
                lift[a] = 1;
            }
            self.graph_reshape(g, &lift)?
        };
        self.broadcast_to(&r, shape)
    }

    fn graph_scatter(&mut self, x: &Var, g: &Var, axis: usize, indices: &[usize]) -> Result<Var> {
        let zero = Tensor::zeros(self.value(x)?.shape(), self.value(g)?.dtype())?;
        let base = self.constant(zero)?;
        self.scatter_add(&base, g, axis, indices)
    }

    fn graph_slice_indices(
        &self,
        g: &Var,
        axis: usize,
        start: usize,
        step: usize,
    ) -> Result<Vec<usize>> {
        let value = self.value(g)?;
        let shape = value.shape();
        let n = value.numel();
        let mut idx = Vec::new();
        idx.try_reserve_exact(n)
            .map_err(|_| Error::Allocation("recorded slice indices".into()))?;
        if n != 0 {
            let inner = Layout::checked_numel(&shape[axis + 1..])?;
            for flat in 0..n {
                let k = (flat / inner) % shape[axis];
                idx.push(
                    start
                        .checked_add(k.checked_mul(step).ok_or(Error::Overflow)?)
                        .ok_or(Error::Overflow)?,
                );
            }
        }
        Ok(idx)
    }

    fn graph_index_select_indices(
        &self,
        g: &Var,
        axis: usize,
        indices: &[usize],
    ) -> Result<Vec<usize>> {
        let value = self.value(g)?;
        let mut idx = Vec::new();
        idx.try_reserve_exact(value.numel())
            .map_err(|_| Error::Allocation("recorded index select indices".into()))?;
        if value.numel() != 0 {
            let inner = Layout::checked_numel(&value.shape()[axis + 1..])?;
            for flat in 0..value.numel() {
                idx.push(indices[(flat / inner) % indices.len()]);
            }
        }
        Ok(idx)
    }

    fn graph_unary_rule(&mut self, op: UnaryOp, x: &Var, y: &Var, g: &Var) -> Result<Var> {
        let dtype = self.value(y)?.dtype();
        match op {
            UnaryOp::Neg => self.neg(g),
            UnaryOp::Exp => self.mul(g, y),
            UnaryOp::Log => self.div(g, x),
            UnaryOp::Sqrt => {
                let two = self.graph_scalar(2., dtype)?;
                let denom = self.mul(&two, y)?;
                self.div(g, &denom)
            }
            UnaryOp::Tanh => {
                let y2 = self.mul(y, y)?;
                let one = self.graph_scalar(1., dtype)?;
                let factor = self.sub(&one, &y2)?;
                self.mul(g, &factor)
            }
            UnaryOp::Sigmoid => {
                let one = self.graph_scalar(1., dtype)?;
                let comp = self.sub(&one, y)?;
                let factor = self.mul(y, &comp)?;
                self.mul(g, &factor)
            }
            UnaryOp::Silu => {
                let one = self.graph_scalar(1., dtype)?;
                let sig = self.sigmoid(x)?;
                let comp = self.sub(&one, &sig)?;
                let product = self.mul(y, &comp)?;
                let factor = self.add(&sig, &product)?;
                self.mul(g, &factor)
            }
            UnaryOp::Abs | UnaryOp::Relu | UnaryOp::Clamp { .. } => {
                // The first-order convention is shared exactly. Mask VJPs
                // are piecewise constant, hence not differentiated.
                let mask = vjp::unary(
                    op,
                    self.value(x)?,
                    self.value(y)?,
                    &Tensor::ones(self.value(y)?.shape(), dtype)?,
                )?;
                let mask = self.constant(mask)?;
                self.mul(g, &mask)
            }
        }
    }

    fn graph_extremum_factor(
        &mut self,
        op: BinaryOp,
        a: &Var,
        b: &Var,
        y: &Var,
        is_left: bool,
    ) -> Result<Var> {
        let (a, b) = if is_left { (a, b) } else { (b, a) };
        let va = self.value(a)?;
        let vb = self.value(b)?;
        let vy = self.value(y)?;
        let win = if op == BinaryOp::Maximum {
            ops::greater(va, vb)?
        } else {
            ops::greater(vb, va)?
        };
        let ties = ops::equal(va, vb)?;
        let derivative = ops::add(
            &win,
            &ops::mul(&Tensor::full(&[], vy.dtype(), 0.5)?, &ties)?,
        )?;
        let domain = Tensor::from_f64(
            vy.to_vec_f64()?
                .into_iter()
                .map(|x| if x.is_nan() { f64::NAN } else { 1. })
                .collect(),
            vy.shape(),
        )?
        .cast(vy.dtype())?;
        self.constant(ops::mul(&derivative, &domain)?)
    }

    fn graph_matmul_vjp(&mut self, a: &Var, b: &Var, g: &Var, left: bool) -> Result<Var> {
        let ashape = self.value(a)?.shape().to_vec();
        let bshape = self.value(b)?.shape().to_vec();
        let target = if left { &ashape } else { &bshape };
        if self.value(g)?.numel() == 0 || ashape[ashape.len() - 1] == 0 {
            return self.constant(Tensor::zeros(target, self.value(g)?.dtype())?);
        }
        let av = ashape.len() == 1;
        let bv = bshape.len() == 1;
        let a = if av {
            self.graph_reshape(a, &[1, ashape[0]])?
        } else {
            a.clone()
        };
        let b = if bv {
            self.graph_reshape(b, &[bshape[0], 1])?
        } else {
            b.clone()
        };
        let g = if av || bv {
            let mut s = self.value(g)?.shape().to_vec();
            if bv {
                s.push(1);
            }
            if av {
                s.insert(s.len() - 1, 1);
            }
            self.graph_reshape(g, &s)?
        } else {
            g.clone()
        };
        let (full, promoted) = if left {
            let rank = self.value(&b)?.rank();
            let bt = self.transpose(&b, rank - 2, rank - 1)?;
            (self.matmul(&g, &bt)?, self.value(&a)?.shape().to_vec())
        } else {
            let rank = self.value(&a)?.rank();
            let at = self.transpose(&a, rank - 2, rank - 1)?;
            (self.matmul(&at, &g)?, self.value(&b)?.shape().to_vec())
        };
        let reduced = self.graph_sum_to(&full, &promoted)?;
        self.graph_reshape(&reduced, target)
    }

    fn graph_binary_vjp(
        &mut self,
        op: BinaryOp,
        a: &Var,
        b: &Var,
        y: &Var,
        g: &Var,
        left: bool,
    ) -> Result<Var> {
        if op == BinaryOp::Matmul {
            return self.graph_matmul_vjp(a, b, g, left);
        }
        let full = match (op, left) {
            (BinaryOp::Add, _) | (BinaryOp::Sub, true) => g.clone(),
            (BinaryOp::Sub, false) => self.neg(g)?,
            (BinaryOp::Mul, true) => self.mul(g, b)?,
            (BinaryOp::Mul, false) => self.mul(g, a)?,
            (BinaryOp::Div, true) => self.div(g, b)?,
            (BinaryOp::Div, false) => {
                let ratio = self.div(y, b)?;
                let product = self.mul(g, &ratio)?;
                self.neg(&product)?
            }
            (BinaryOp::Maximum | BinaryOp::Minimum, _) => {
                let factor = self.graph_extremum_factor(op, a, b, y, left)?;
                self.mul(g, &factor)?
            }
            (BinaryOp::Matmul, _) => unreachable!(),
        };
        let shape = self.value(if left { a } else { b })?.shape().to_vec();
        self.graph_sum_to(&full, &shape)
    }

    fn graph_reduce_factor(
        &mut self,
        kind: ReductionOp,
        x: &Var,
        y: &Var,
        axes: &[usize],
        keepdim: bool,
    ) -> Result<Var> {
        let shape = self.value(x)?.shape().to_vec();
        let lifted = self.graph_expand_reduction(y, &shape, axes, keepdim)?;
        match kind {
            ReductionOp::LogSumExp => {
                let delta = self.sub(x, &lifted)?;
                self.exp(&delta)
            }
            ReductionOp::Max | ReductionOp::Min => {
                let mask = ops::equal(self.value(x)?, self.value(&lifted)?)?;
                let count = ops::sum(&mask, axes, true)?;
                self.constant(ops::div(&mask, &count)?)
            }
            _ => Err(Error::InvalidArgument(
                "no weighted reduction factor".into(),
            )),
        }
    }

    fn graph_softmax_vjp(
        &mut self,
        y: &Var,
        g: &Var,
        axis: usize,
        logarithmic: bool,
    ) -> Result<Var> {
        if logarithmic {
            let reduced = self.sum(g, &[axis], true)?;
            let p = self.exp(y)?;
            let correction = self.mul(&p, &reduced)?;
            self.sub(g, &correction)
        } else {
            let gy = self.mul(g, y)?;
            let reduced = self.sum(&gy, &[axis], true)?;
            let centered = self.sub(g, &reduced)?;
            self.mul(y, &centered)
        }
    }

    /// Build the normalized values and inverse standard deviation from
    /// differentiable primitive nodes. The per-row anchor and scale are
    /// constants selected at the current point: the identity is independent
    /// of these constants in a neighborhood, so their derivatives are zero.
    /// F64 intermediates avoid squaring F32 values in F32 and preserve the
    /// mixed-dtype output's effective epsilon.
    fn graph_norm_parts(
        &mut self,
        x: &Var,
        trailing_axes: usize,
        epsilon: f64,
        centered: bool,
        output_dtype: DType,
    ) -> Result<(Var, Var, Vec<usize>)> {
        let shape = self.value(x)?.shape().to_vec();
        let values = self.value(x)?.to_vec_f64()?;
        let lead = shape
            .len()
            .checked_sub(trailing_axes)
            .ok_or(Error::Overflow)?;
        let width = Layout::checked_numel(&shape[lead..])?;
        if width == 0 {
            return Err(Error::InvalidArgument("empty normalization suffix".into()));
        }
        let effective = if output_dtype == DType::F32 {
            (epsilon as f32) as f64
        } else {
            epsilon
        };
        let root_eps = effective.sqrt();
        let mut row_shape = shape.clone();
        row_shape[lead..].fill(1);
        let mut pre = Vec::new();
        let mut anchors = Vec::new();
        let mut magnitude = Vec::new();
        let mut eps_sq = Vec::new();
        for lane in values.chunks_exact(width) {
            if lane.iter().any(|v| !v.is_finite()) {
                return Err(Error::Unsupported(
                    "recorded normalization requires finite input".into(),
                ));
            }
            let anchor = if centered { lane[0] } else { 0. };
            // Opposite-sign subtraction can overflow. Halving is exact
            // except at subnormal endpoints and bounds that subtraction.
            let s = if centered && lane.iter().any(|v| !(*v - anchor).is_finite()) {
                0.5
            } else {
                1.
            };
            let a = s * anchor;
            let m = lane
                .iter()
                .fold(root_eps * s, |m, v| m.max((s * v - a).abs()));
            let e = (root_eps * s) / m;
            pre.push(s);
            anchors.push(a);
            magnitude.push(m);
            eps_sq.push(e * e);
        }
        let p = self.constant(Tensor::from_f64(pre, &row_shape)?)?;
        let a = self.constant(Tensor::from_f64(anchors, &row_shape)?)?;
        let m = self.constant(Tensor::from_f64(magnitude, &row_shape)?)?;
        let e2 = self.constant(Tensor::from_f64(eps_sq, &row_shape)?)?;
        let promoted = self.cast(x, DType::F64)?;
        let scaled = self.mul(&promoted, &p)?;
        let shifted = self.sub(&scaled, &a)?;
        let q = self.div(&shifted, &m)?;
        let axes = (lead..shape.len()).collect::<Vec<_>>();
        let c = if centered {
            let mean = self.mean(&q, &axes, true)?;
            self.sub(&q, &mean)?
        } else {
            q
        };
        let sq = self.square(&c)?;
        let var = self.mean(&sq, &axes, true)?;
        let variance = self.add(&var, &e2)?;
        // If scaling has erased all representable variance/epsilon, this
        // composition cannot be qualified. Do not publish zero/NaN adjoints.
        if self
            .value(&variance)?
            .to_vec_f64()?
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(Error::Unsupported(
                "recorded normalization scaled denominator cannot be represented".into(),
            ));
        }
        let denom = self.sqrt(&variance)?;
        let z = self.div(&c, &denom)?;
        let ratio = self.div(&p, &m)?;
        let inverse = self.div(&ratio, &denom)?;
        Ok((z, inverse, axes))
    }

    fn graph_norm_project(
        &mut self,
        h: &Var,
        z: &Var,
        inverse: &Var,
        axes: &[usize],
        centered: bool,
    ) -> Result<Var> {
        let h = self.cast(h, DType::F64)?;
        let hz = self.mul(&h, z)?;
        let corr = self.mean(&hz, axes, true)?;
        let correction = self.mul(z, &corr)?;
        let p = self.sub(&h, &correction)?;
        let p = if centered {
            let mean = self.mean(&h, axes, true)?;
            self.sub(&p, &mean)?
        } else {
            p
        };
        self.mul(&p, inverse)
    }

    fn graph_emit(&mut self, slots: &mut [Option<Var>], parent: usize, g: Var) -> Result<()> {
        if !self.nodes[parent].requires_grad {
            return Ok(());
        }
        let dtype = self.nodes[parent].value.dtype();
        if self.value(&g)?.shape() != self.nodes[parent].value.shape() {
            return Err(Error::Shape(
                "recorded VJP contribution shape mismatch".into(),
            ));
        }
        let g = if self.value(&g)?.dtype() != dtype {
            self.cast(&g, dtype)?
        } else {
            g
        };
        slots[parent] = Some(match slots[parent].as_ref() {
            Some(prior) => self.add(prior, &g)?,
            None => g,
        });
        Ok(())
    }

    fn graph_attention_direction(
        &mut self,
        input: usize,
        direction: Option<Var>,
        dtype: DType,
    ) -> Result<usize> {
        let d = if let Some(d) = direction {
            if self.value(&d)?.dtype() != dtype {
                self.cast(&d, dtype)?
            } else {
                d
            }
        } else {
            self.constant(Tensor::zeros(self.nodes[input].value.shape(), dtype)?)?
        };
        self.checked_index(&d)
    }
    fn graph_attention_directions(
        &mut self,
        inputs: [usize; 3],
        directions: [Option<Var>; 3],
    ) -> Result<[usize; 3]> {
        let dtype = self.attention_dtype(inputs);
        let [a, b, c] = directions;
        Ok([
            self.graph_attention_direction(inputs[0], a, dtype)?,
            self.graph_attention_direction(inputs[1], b, dtype)?,
            self.graph_attention_direction(inputs[2], c, dtype)?,
        ])
    }
    fn graph_attention_vjp(
        &mut self,
        inputs: [usize; 3],
        seed: usize,
        saved: &SavedAttention,
    ) -> Result<[Var; 3]> {
        let values = self.attention_vjp_values(inputs, &self.nodes[seed].value, saved)?;
        let required = inputs
            .iter()
            .chain(std::iter::once(&seed))
            .any(|&i| self.nodes[i].requires_grad);
        let [a, b, c] = values;
        let mut node = |value, component| {
            self.push(
                value,
                required,
                Op::StreamingAttentionVjp {
                    inputs,
                    seed,
                    component,
                    saved: saved.clone(),
                },
            )
        };
        Ok([node(a, 0)?, node(b, 1)?, node(c, 2)?])
    }
    fn graph_attention_jvp(
        &mut self,
        inputs: [usize; 3],
        directions: [usize; 3],
        saved: &SavedAttention,
    ) -> Result<Var> {
        let value = self.attention_jvp_values(inputs, self.attention_values(directions), saved)?;
        let required = inputs
            .iter()
            .chain(&directions)
            .any(|&i| self.nodes[i].requires_grad);
        self.push(
            value,
            required,
            Op::StreamingAttentionJvp {
                inputs,
                directions,
                saved: saved.clone(),
            },
        )
    }
    fn graph_attention_vjp_jvp(
        &mut self,
        inputs: [usize; 3],
        seed: usize,
        directions: [usize; 3],
        seed_direction: Option<usize>,
        saved: &SavedAttention,
    ) -> Result<[Var; 3]> {
        let values = self.attention_vjp_jvp_values(
            inputs,
            &self.nodes[seed].value,
            self.attention_values(directions),
            seed_direction.map(|i| &self.nodes[i].value),
            saved,
        )?;
        let required = inputs
            .iter()
            .chain(&directions)
            .chain(std::iter::once(&seed))
            .chain(seed_direction.iter())
            .any(|&i| self.nodes[i].requires_grad);
        let [a, b, c] = values;
        let mut node = |value, component| {
            self.push(
                value,
                required,
                Op::StreamingAttentionVjpJvp {
                    inputs,
                    seed,
                    directions,
                    seed_direction,
                    component,
                    saved: saved.clone(),
                },
            )
        };
        Ok([node(a, 0)?, node(b, 1)?, node(c, 2)?])
    }

    fn record_reverse(&mut self, root: usize, seed: Var) -> Result<RecordedGradients> {
        let mut adjoints = slots(root + 1)?;
        if self.nodes[root].requires_grad {
            adjoints[root] = Some(seed);
        }
        for index in (0..=root).rev() {
            let Some(g) = adjoints[index].clone() else {
                continue;
            };
            let y = self.handle(index);
            // The saved operation is immutable; clone metadata only so
            // recording appends do not borrow the original node.
            match self.nodes[index].op.clone() {
                Op::Leaf => {}
                Op::StreamingAttention {
                    query,
                    key,
                    value,
                    saved,
                } => {
                    let inputs = [query, key, value];
                    let grads =
                        self.graph_attention_vjp(inputs, self.checked_index(&g)?, &saved)?;
                    for (parent, d) in inputs.into_iter().zip(grads) {
                        self.graph_emit(&mut adjoints, parent, d)?;
                    }
                }
                Op::StreamingAttentionVjp {
                    inputs,
                    seed,
                    component,
                    saved,
                } => {
                    let mut dir = [None, None, None];
                    dir[component] = Some(g);
                    let directions = self.graph_attention_directions(inputs, dir)?;
                    let grads =
                        self.graph_attention_vjp_jvp(inputs, seed, directions, None, &saved)?;
                    for (parent, d) in inputs.into_iter().zip(grads) {
                        self.graph_emit(&mut adjoints, parent, d)?;
                    }
                    if self.nodes[seed].requires_grad {
                        let d = self.graph_attention_jvp(inputs, directions, &saved)?;
                        self.graph_emit(&mut adjoints, seed, d)?;
                    }
                }
                Op::StreamingAttentionJvp {
                    inputs,
                    directions,
                    saved,
                } => {
                    let seed = self.checked_index(&g)?;
                    let grads =
                        self.graph_attention_vjp_jvp(inputs, seed, directions, None, &saved)?;
                    for (parent, d) in inputs.into_iter().zip(grads) {
                        self.graph_emit(&mut adjoints, parent, d)?;
                    }
                    let grads = self.graph_attention_vjp(inputs, seed, &saved)?;
                    for (parent, d) in directions.into_iter().zip(grads) {
                        self.graph_emit(&mut adjoints, parent, d)?;
                    }
                }
                Op::StreamingAttentionVjpJvp { .. } => {
                    return Err(Error::InvalidArgument(
                        "third-order streaming attention is unsupported".into(),
                    ));
                }
                Op::CustomPointwise { rules } => {
                    for (input, partial) in rules {
                        if self.nodes[input].requires_grad {
                            let d = self.mul(&g, &self.handle(partial))?;
                            self.graph_emit(&mut adjoints, input, d)?;
                        }
                    }
                }
                Op::Unary { kind, input } => {
                    let x = self.handle(input);
                    let d = self.graph_unary_rule(kind, &x, &y, &g)?;
                    self.graph_emit(&mut adjoints, input, d)?;
                }
                Op::Binary { kind, left, right } => {
                    let a = self.handle(left);
                    let b = self.handle(right);
                    for (parent, is_left) in [(left, true), (right, false)] {
                        if self.nodes[parent].requires_grad {
                            let d = self.graph_binary_vjp(kind, &a, &b, &y, &g, is_left)?;
                            self.graph_emit(&mut adjoints, parent, d)?;
                        }
                    }
                }
                Op::Reduction {
                    kind,
                    input,
                    axes,
                    keepdim,
                    mean_count,
                } => {
                    let x = self.handle(input);
                    let d = if axes.is_empty() {
                        g
                    } else {
                        let shape = self.value(&x)?.shape().to_vec();
                        let lift = self.graph_expand_reduction(&g, &shape, &axes, keepdim)?;
                        match kind {
                            ReductionOp::Sum => lift,
                            ReductionOp::Mean => {
                                let count = mean_count
                                    .filter(|n| *n > 0)
                                    .ok_or_else(|| Error::InvalidArgument("empty mean".into()))?;
                                let c =
                                    self.graph_scalar(count as f64, self.value(&lift)?.dtype())?;
                                self.div(&lift, &c)?
                            }
                            _ => {
                                let factor =
                                    self.graph_reduce_factor(kind, &x, &y, &axes, keepdim)?;
                                self.mul(&lift, &factor)?
                            }
                        }
                    };
                    self.graph_emit(&mut adjoints, input, d)?;
                }
                Op::Norm {
                    input,
                    scale,
                    bias,
                    trailing_axes,
                    epsilon,
                    centered,
                } => {
                    let x = self.handle(input);
                    let dtype = self.value(&y)?.dtype();
                    let (z, inv, axes) =
                        self.graph_norm_parts(&x, trailing_axes, epsilon, centered, dtype)?;
                    let wide_g = self.cast(&g, DType::F64)?;
                    if self.nodes[input].requires_grad {
                        let h = if let Some(i) = scale {
                            let gain = self.cast(&self.handle(i), DType::F64)?;
                            self.mul(&wide_g, &gain)?
                        } else {
                            wide_g.clone()
                        };
                        let dx = self.graph_norm_project(&h, &z, &inv, &axes, centered)?;
                        self.graph_emit(&mut adjoints, input, dx)?;
                    }
                    if let Some(i) = scale.filter(|&i| self.nodes[i].requires_grad) {
                        let gz = self.mul(&wide_g, &z)?;
                        let shape = self.nodes[i].value.shape().to_vec();
                        let dg = self.graph_sum_to(&gz, &shape)?;
                        self.graph_emit(&mut adjoints, i, dg)?;
                    }
                    if let Some(i) = bias.filter(|&i| self.nodes[i].requires_grad) {
                        let shape = self.nodes[i].value.shape().to_vec();
                        let db = self.graph_sum_to(&wide_g, &shape)?;
                        self.graph_emit(&mut adjoints, i, db)?;
                    }
                }
                Op::Softmax {
                    input,
                    axis,
                    logarithmic,
                } => {
                    let d = self.graph_softmax_vjp(&y, &g, axis, logarithmic)?;
                    self.graph_emit(&mut adjoints, input, d)?;
                }
                Op::Reshape { input } => {
                    let shape = self.nodes[input].value.shape().to_vec();
                    let d = self.graph_reshape(&g, &shape)?;
                    self.graph_emit(&mut adjoints, input, d)?;
                }
                Op::Permute { input, inverse } => {
                    let d = self.permute(&g, &inverse)?;
                    self.graph_emit(&mut adjoints, input, d)?;
                }
                Op::Broadcast { input } => {
                    let shape = self.nodes[input].value.shape().to_vec();
                    let d = self.graph_sum_to(&g, &shape)?;
                    self.graph_emit(&mut adjoints, input, d)?;
                }
                Op::Identity { input } => self.graph_emit(&mut adjoints, input, g)?,
                Op::Slice {
                    input,
                    axis,
                    start,
                    step,
                } => {
                    let idx = self.graph_slice_indices(&g, axis, start, step)?;
                    let x = self.handle(input);
                    let d = self.graph_scatter(&x, &g, axis, &idx)?;
                    self.graph_emit(&mut adjoints, input, d)?;
                }
                Op::Concat {
                    inputs,
                    axis,
                    stack,
                } => {
                    let mut start = 0usize;
                    for input in inputs {
                        let width = if stack {
                            1
                        } else {
                            self.nodes[input].value.shape()[axis]
                        };
                        let end = start.checked_add(width).ok_or(Error::Overflow)?;
                        if self.nodes[input].requires_grad {
                            let mut p = self.slice(&g, axis, start, end, 1)?;
                            if stack {
                                let shape = self.nodes[input].value.shape().to_vec();
                                p = self.graph_reshape(&p, &shape)?;
                            }
                            self.graph_emit(&mut adjoints, input, p)?;
                        }
                        start = end;
                    }
                }
                Op::IndexSelect {
                    input,
                    axis,
                    indices,
                } => {
                    let idx = self.graph_index_select_indices(&g, axis, &indices)?;
                    let x = self.handle(input);
                    let d = self.graph_scatter(&x, &g, axis, &idx)?;
                    self.graph_emit(&mut adjoints, input, d)?;
                }
                Op::Gather {
                    input,
                    axis,
                    indices,
                } => {
                    let x = self.handle(input);
                    let d = self.graph_scatter(&x, &g, axis, &indices)?;
                    self.graph_emit(&mut adjoints, input, d)?;
                }
                Op::ScatterAdd {
                    base,
                    updates,
                    axis,
                    indices,
                } => {
                    if self.nodes[base].requires_grad {
                        self.graph_emit(&mut adjoints, base, g.clone())?;
                    }
                    if self.nodes[updates].requires_grad {
                        let shape = self.nodes[updates].value.shape().to_vec();
                        let d = self.gather(&g, axis, &indices, &shape)?;
                        self.graph_emit(&mut adjoints, updates, d)?;
                    }
                }
            }
        }
        Ok(RecordedGradients {
            tape: Arc::clone(&self.key),
            slots: adjoints,
        })
    }

    /// Record a reverse VJP using a differentiable seed from this same tape.
    /// Unlike numeric backward, the result retains dependencies on both the
    /// primal values and seed, allowing arbitrary further supported transforms.
    pub fn vjp_graph(
        &mut self,
        output: &Var,
        seed: &Var,
        limits: GraphAdLimits,
    ) -> Result<RecordedGradients> {
        let root = self.checked_index(output)?;
        let s = self.value(seed)?;
        let y = self.value(output)?;
        if s.shape() != y.shape() || s.dtype() != y.dtype() {
            return Err(Error::Shape("recorded VJP seed metadata mismatch".into()));
        }
        self.graph_transform(root, limits, |t| t.record_reverse(root, seed.clone()))
    }

    /// Scalar-output differentiable gradient graph. Unreachable variables
    /// produce no slot. Use differentiate for explicit zero gradients.
    pub fn backward_graph(
        &mut self,
        output: &Var,
        limits: GraphAdLimits,
    ) -> Result<RecordedGradients> {
        let root = self.checked_index(output)?;
        let y = self.value(output)?;
        if !y.shape().is_empty() {
            return Err(Error::Shape(
                "scalar derivative requires rank-zero output".into(),
            ));
        }
        let dtype = y.dtype();
        self.graph_transform(root, limits, |t| {
            let seed = t.graph_scalar(1., dtype)?;
            t.record_reverse(root, seed)
        })
    }

    /// Scalar derivative with explicit zero for disconnected/constant roots.
    pub fn differentiate(&mut self, output: &Var, wrt: &Var, limits: GraphAdLimits) -> Result<Var> {
        let root = self.checked_index(output)?;
        let w = self.checked_index(wrt)?;
        let y = self.value(output)?;
        if !y.shape().is_empty() {
            return Err(Error::Shape(
                "scalar derivative requires rank-zero output".into(),
            ));
        }
        let dtype = y.dtype();
        self.graph_transform(root, limits, |t| {
            let seed = t.graph_scalar(1., dtype)?;
            let adj = t.record_reverse(root, seed)?;
            if let Some(v) = adj.slots.get(w).and_then(Option::as_ref) {
                Ok(v.clone())
            } else {
                t.graph_zero(wrt)
            }
        })
    }
}

impl Tape {
    fn graph_add_optional(&mut self, a: Option<Var>, b: Option<Var>) -> Result<Option<Var>> {
        match (a, b) {
            (Some(a), Some(b)) => Ok(Some(self.add(&a, &b)?)),
            (Some(a), None) | (None, Some(a)) => Ok(Some(a)),
            (None, None) => Ok(None),
        }
    }

    fn graph_binary_jvp(
        &mut self,
        op: BinaryOp,
        operands: (&Var, &Var),
        y: &Var,
        da: Option<Var>,
        db: Option<Var>,
    ) -> Result<Option<Var>> {
        let (a, b) = operands;
        let lhs = if let Some(da) = da {
            Some(match op {
                BinaryOp::Add | BinaryOp::Sub => da,
                BinaryOp::Mul => self.mul(&da, b)?,
                BinaryOp::Div => self.div(&da, b)?,
                BinaryOp::Matmul => self.matmul(&da, b)?,
                BinaryOp::Maximum | BinaryOp::Minimum => {
                    let factor = self.graph_extremum_factor(op, a, b, y, true)?;
                    self.mul(&da, &factor)?
                }
            })
        } else {
            None
        };
        let rhs = if let Some(db) = db {
            Some(match op {
                BinaryOp::Add => db,
                BinaryOp::Sub => self.neg(&db)?,
                BinaryOp::Mul => self.mul(a, &db)?,
                BinaryOp::Div => {
                    let ratio = self.div(y, b)?;
                    let prod = self.mul(&db, &ratio)?;
                    self.neg(&prod)?
                }
                BinaryOp::Matmul => self.matmul(a, &db)?,
                BinaryOp::Maximum | BinaryOp::Minimum => {
                    let factor = self.graph_extremum_factor(op, a, b, y, false)?;
                    self.mul(&db, &factor)?
                }
            })
        } else {
            None
        };
        let result = self.graph_add_optional(lhs, rhs)?;
        result
            .map(|g| {
                let shape = self.value(y)?.shape().to_vec();
                if self.value(&g)?.shape() != shape {
                    self.broadcast_to(&g, &shape)
                } else {
                    Ok(g)
                }
            })
            .transpose()
    }

    fn graph_forward(&mut self, root: usize, seeds: &[(usize, Var)]) -> Result<Var> {
        let mut tangent = slots(root + 1)?;
        for (i, g) in seeds {
            tangent[*i] = Some(g.clone());
        }
        // Mark only dependencies that influence the requested root. A
        // disconnected unsupported operation must not poison an independent
        // tangent, even if it happens to share a seeded primal leaf.
        let mut needed = Vec::new();
        needed
            .try_reserve_exact(root + 1)
            .map_err(|_| Error::Allocation("JVP dependency bitmap".into()))?;
        needed.resize(root + 1, false);
        needed[root] = true;
        for index in (0..=root).rev() {
            if !needed[index] || tangent[index].is_some() {
                continue;
            }
            let mut mark = |parent| needed[parent] = true;
            match &self.nodes[index].op {
                Op::Leaf => {}
                Op::StreamingAttention {
                    query, key, value, ..
                } => {
                    mark(*query);
                    mark(*key);
                    mark(*value);
                }
                Op::StreamingAttentionVjp { inputs, seed, .. } => {
                    for &i in inputs {
                        mark(i);
                    }
                    mark(*seed);
                }
                Op::StreamingAttentionJvp {
                    inputs, directions, ..
                } => {
                    for &i in inputs.iter().chain(directions) {
                        mark(i);
                    }
                }
                Op::StreamingAttentionVjpJvp {
                    inputs,
                    seed,
                    directions,
                    seed_direction,
                    ..
                } => {
                    for &i in inputs
                        .iter()
                        .chain(directions)
                        .chain(std::iter::once(seed))
                        .chain(seed_direction.iter())
                    {
                        mark(i);
                    }
                }
                Op::CustomPointwise { rules } => {
                    for &(input, _) in rules {
                        mark(input);
                    }
                }
                Op::Unary { input, .. }
                | Op::Reduction { input, .. }
                | Op::Softmax { input, .. }
                | Op::Reshape { input }
                | Op::Permute { input, .. }
                | Op::Broadcast { input }
                | Op::Identity { input }
                | Op::Slice { input, .. }
                | Op::IndexSelect { input, .. }
                | Op::Gather { input, .. } => mark(*input),
                Op::Binary { left, right, .. } => {
                    mark(*left);
                    mark(*right);
                }
                Op::Norm {
                    input, scale, bias, ..
                } => {
                    mark(*input);
                    if let Some(s) = scale {
                        mark(*s);
                    }
                    if let Some(b) = bias {
                        mark(*b);
                    }
                }
                Op::Concat { inputs, .. } => {
                    for &input in inputs {
                        mark(input);
                    }
                }
                Op::ScatterAdd { base, updates, .. } => {
                    mark(*base);
                    mark(*updates);
                }
            }
        }
        for index in 0..=root {
            // A seeded intermediate is a deliberate local perturbation;
            // its upstream path is not followed for this tangent slot.
            if !needed[index] || tangent[index].is_some() {
                continue;
            }
            let y = self.handle(index);
            let d = match self.nodes[index].op.clone() {
                Op::Leaf => None,
                Op::StreamingAttention {
                    query,
                    key,
                    value,
                    saved,
                } => {
                    let inputs = [query, key, value];
                    let dir = inputs.map(|i| tangent[i].clone());
                    if dir.iter().any(Option::is_some) {
                        let directions = self.graph_attention_directions(inputs, dir)?;
                        Some(self.graph_attention_jvp(inputs, directions, &saved)?)
                    } else {
                        None
                    }
                }
                Op::StreamingAttentionVjp {
                    inputs,
                    seed,
                    component,
                    saved,
                } => {
                    let dir = inputs.map(|i| tangent[i].clone());
                    let seed_direction = tangent[seed]
                        .as_ref()
                        .map(|d| self.checked_index(d))
                        .transpose()?;
                    if dir.iter().any(Option::is_some) || seed_direction.is_some() {
                        let directions = self.graph_attention_directions(inputs, dir)?;
                        let grads = self.graph_attention_vjp_jvp(
                            inputs,
                            seed,
                            directions,
                            seed_direction,
                            &saved,
                        )?;
                        Some(grads[component].clone())
                    } else {
                        None
                    }
                }
                Op::StreamingAttentionJvp {
                    inputs,
                    directions,
                    saved,
                } => {
                    if inputs.iter().any(|&i| tangent[i].is_some()) {
                        return Err(Error::InvalidArgument("forward-over-forward streaming attention primal derivative is unsupported; use forward-over-reverse".into()));
                    }
                    let dir = directions.map(|i| tangent[i].clone());
                    if dir.iter().any(Option::is_some) {
                        let directions = self.graph_attention_directions(inputs, dir)?;
                        Some(self.graph_attention_jvp(inputs, directions, &saved)?)
                    } else {
                        None
                    }
                }
                Op::StreamingAttentionVjpJvp {
                    inputs,
                    seed,
                    directions,
                    seed_direction,
                    ..
                } => {
                    if inputs
                        .iter()
                        .chain(&directions)
                        .chain(std::iter::once(&seed))
                        .chain(seed_direction.iter())
                        .any(|&i| tangent[i].is_some())
                    {
                        return Err(Error::InvalidArgument(
                            "third-order streaming attention is unsupported".into(),
                        ));
                    }
                    None
                }
                Op::CustomPointwise { rules } => {
                    let mut result = None;
                    for (input, partial) in rules {
                        if let Some(direction) = tangent[input].clone() {
                            let term = self.mul(&direction, &self.handle(partial))?;
                            result = Some(match result {
                                None => term,
                                Some(prior) => self.add(&prior, &term)?,
                            });
                        }
                    }
                    result
                }
                Op::Unary { kind, input } => tangent[input]
                    .clone()
                    .map(|g| self.graph_unary_rule(kind, &self.handle(input), &y, &g))
                    .transpose()?,
                Op::Binary { kind, left, right } => self.graph_binary_jvp(
                    kind,
                    (&self.handle(left), &self.handle(right)),
                    &y,
                    tangent[left].clone(),
                    tangent[right].clone(),
                )?,
                Op::Reduction {
                    kind,
                    input,
                    axes,
                    keepdim,
                    ..
                } => {
                    if let Some(dx) = tangent[input].clone() {
                        Some(if axes.is_empty() {
                            dx
                        } else {
                            match kind {
                                ReductionOp::Sum => self.sum(&dx, &axes, keepdim)?,
                                ReductionOp::Mean => self.mean(&dx, &axes, keepdim)?,
                                _ => {
                                    let p = self.graph_reduce_factor(
                                        kind,
                                        &self.handle(input),
                                        &y,
                                        &axes,
                                        keepdim,
                                    )?;
                                    let weighted = self.mul(&dx, &p)?;
                                    self.sum(&weighted, &axes, keepdim)?
                                }
                            }
                        })
                    } else {
                        None
                    }
                }
                Op::Norm {
                    input,
                    scale,
                    bias,
                    trailing_axes,
                    epsilon,
                    centered,
                } => {
                    let dx = tangent[input].clone();
                    let ds = scale.and_then(|i| tangent[i].clone());
                    let db = bias.and_then(|i| tangent[i].clone());
                    if dx.is_none() && ds.is_none() && db.is_none() {
                        None
                    } else {
                        let dtype = self.value(&y)?.dtype();
                        let (z, inv, axes) = self.graph_norm_parts(
                            &self.handle(input),
                            trailing_axes,
                            epsilon,
                            centered,
                            dtype,
                        )?;
                        let input_term = if let Some(dx) = dx {
                            let dz = self.graph_norm_project(&dx, &z, &inv, &axes, centered)?;
                            Some(if let Some(i) = scale {
                                let gain = self.cast(&self.handle(i), DType::F64)?;
                                self.mul(&dz, &gain)?
                            } else {
                                dz
                            })
                        } else {
                            None
                        };
                        let scale_term = if let Some(ds) = ds {
                            let ds = self.cast(&ds, DType::F64)?;
                            Some(self.mul(&z, &ds)?)
                        } else {
                            None
                        };
                        let db = db.map(|v| self.cast(&v, DType::F64)).transpose()?;
                        let combined = self.graph_add_optional(input_term, scale_term)?;
                        let combined = self.graph_add_optional(combined, db)?;
                        let shape = self.value(&y)?.shape().to_vec();
                        combined
                            .map(|v| {
                                if self.value(&v)?.shape() != shape {
                                    self.broadcast_to(&v, &shape)
                                } else {
                                    Ok(v)
                                }
                            })
                            .transpose()?
                    }
                }
                Op::Softmax {
                    input,
                    axis,
                    logarithmic,
                } => tangent[input]
                    .clone()
                    .map(|dx| {
                        if logarithmic {
                            // log_softmax JVP: dx - sum(p * dx), not its VJP.
                            let p = self.exp(&y)?;
                            let weighted = self.mul(&p, &dx)?;
                            let mean = self.sum(&weighted, &[axis], true)?;
                            self.sub(&dx, &mean)
                        } else {
                            self.graph_softmax_vjp(&y, &dx, axis, false)
                        }
                    })
                    .transpose()?,
                Op::Reshape { input } => tangent[input]
                    .clone()
                    .map(|dx| {
                        let shape = self.value(&y)?.shape().to_vec();
                        self.graph_reshape(&dx, &shape)
                    })
                    .transpose()?,
                Op::Permute { input, inverse } => tangent[input]
                    .clone()
                    .map(|dx| self.permute(&dx, &vjp::inverse_permutation(&inverse)?))
                    .transpose()?,
                Op::Broadcast { input } => tangent[input]
                    .clone()
                    .map(|dx| {
                        let s = self.value(&y)?.shape().to_vec();
                        self.broadcast_to(&dx, &s)
                    })
                    .transpose()?,
                Op::Identity { input } => tangent[input].clone(),
                Op::Slice {
                    input,
                    axis,
                    start,
                    step,
                } => tangent[input]
                    .clone()
                    .map(|dx| {
                        let count = self.value(&y)?.shape()[axis];
                        let end = if count == 0 {
                            start
                        } else {
                            start
                                .checked_add((count - 1).checked_mul(step).ok_or(Error::Overflow)?)
                                .and_then(|n| n.checked_add(1))
                                .ok_or(Error::Overflow)?
                        };
                        self.slice(&dx, axis, start, end, step)
                    })
                    .transpose()?,
                Op::Concat {
                    inputs,
                    axis,
                    stack,
                } => {
                    if inputs.iter().any(|&i| tangent[i].is_some()) {
                        let mut args = Vec::new();
                        for i in inputs {
                            args.push(match tangent[i].clone() {
                                Some(v) => v,
                                None => self.graph_zero(&self.handle(i))?,
                            });
                        }
                        Some(if stack {
                            self.stack(&args, axis)?
                        } else {
                            self.concat(&args, axis)?
                        })
                    } else {
                        None
                    }
                }
                Op::IndexSelect {
                    input,
                    axis,
                    indices,
                } => tangent[input]
                    .clone()
                    .map(|dx| self.index_select(&dx, axis, &indices))
                    .transpose()?,
                Op::Gather {
                    input,
                    axis,
                    indices,
                } => tangent[input]
                    .clone()
                    .map(|dx| {
                        let shape = self.value(&y)?.shape().to_vec();
                        self.gather(&dx, axis, &indices, &shape)
                    })
                    .transpose()?,
                Op::ScatterAdd {
                    base,
                    updates,
                    axis,
                    indices,
                } => {
                    if tangent[base].is_none() && tangent[updates].is_none() {
                        None
                    } else {
                        let a = match tangent[base].clone() {
                            Some(v) => v,
                            None => self.graph_zero(&self.handle(base))?,
                        };
                        let b = match tangent[updates].clone() {
                            Some(v) => v,
                            None => self.graph_zero(&self.handle(updates))?,
                        };
                        Some(self.scatter_add(&a, &b, axis, &indices)?)
                    }
                }
            };
            if let Some(d) = d {
                let shape = self.value(&y)?.shape();
                let dtype = self.value(&y)?.dtype();
                if self.value(&d)?.shape() != shape {
                    return Err(Error::Shape("recorded JVP output shape mismatch".into()));
                }
                tangent[index] = Some(if self.value(&d)?.dtype() != dtype {
                    self.cast(&d, dtype)?
                } else {
                    d
                });
            }
        }
        match tangent[root].take() {
            Some(g) => Ok(g),
            None => self.graph_zero(&self.handle(root)),
        }
    }

    /// Exact native forward-mode JVP. Its result is itself a recorded graph,
    /// so forward-over-reverse HVPs and further mixed-mode differentiation use
    /// ordinary tape transformations, not finite differences.
    pub fn jvp_graph(
        &mut self,
        output: &Var,
        directions: &[(Var, Var)],
        limits: GraphAdLimits,
    ) -> Result<Var> {
        let root = self.checked_index(output)?;
        let mut seeds = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for (v, d) in directions {
            let i = self.checked_index(v)?;
            let tv = self.value(v)?;
            let td = self.value(d)?;
            if !self.nodes[i].requires_grad || i > root || !seen.insert(i) {
                return Err(Error::InvalidArgument(
                    "JVP seed is duplicate, constant, or outside primal root".into(),
                ));
            }
            if tv.shape() != td.shape() || tv.dtype() != td.dtype() {
                return Err(Error::Shape(
                    "recorded JVP direction metadata mismatch".into(),
                ));
            }
            seeds.push((i, d.clone()));
        }
        self.graph_transform(root, limits, |t| t.graph_forward(root, &seeds))
    }

    /// Dense Jacobian with shape output.shape ++ wrt.shape. Independent
    /// basis seeds use native backward (reverse mode); the dense output is
    /// bounded by max_new_elements. Higher-order derivatives can instead use
    /// backward_graph plus jvp_graph without materializing a dense matrix.
    pub fn jacobian(&self, output: &Var, wrt: &Var, limits: GraphAdLimits) -> Result<Tensor> {
        let root = self.checked_index(output)?;
        self.checked_index(wrt)?;
        let y = self.value(output)?;
        let x = self.value(wrt)?;
        if root.checked_add(1).ok_or(Error::Overflow)? > limits.max_source_nodes
            || self.nodes.len() > limits.max_source_nodes
        {
            return Err(Error::Allocation(
                "Jacobian source node budget exceeded".into(),
            ));
        }
        let n = y.numel().checked_mul(x.numel()).ok_or(Error::Overflow)?;
        if n > limits.max_new_elements || y.numel() > limits.max_new_elements {
            return Err(Error::Allocation(
                "Jacobian dense element budget exceeded".into(),
            ));
        }
        let mut shape = y.shape().to_vec();
        shape.extend_from_slice(x.shape());
        if n == 0 || !self.requires_grad(output)? {
            return Tensor::zeros(&shape, x.dtype());
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(n)
            .map_err(|_| Error::Allocation("Jacobian allocation".into()))?;
        let mut basis = vec![0.; y.numel()];
        for i in 0..y.numel() {
            basis[i] = 1.;
            let seed = Tensor::from_f64(basis.clone(), y.shape())?.cast(y.dtype())?;
            basis[i] = 0.;
            let grads = self.backward_with_seed(output, &seed)?;
            if let Some(v) = grads.get(wrt)? {
                values.extend(v.to_vec_f64()?);
            } else {
                values.resize(values.len() + x.numel(), 0.);
            }
        }
        Tensor::from_f64(values, &shape)?.cast(x.dtype())
    }

    /// Dense scalar Hessian. This differentiates a recorded reverse graph,
    /// rather than numerical differencing. Failure restores the original tape.
    pub fn hessian(&mut self, output: &Var, wrt: &Var, limits: GraphAdLimits) -> Result<Tensor> {
        let start = self.len();
        let result = (|| {
            let x = self.value(wrt)?;
            let n = x.numel().checked_mul(x.numel()).ok_or(Error::Overflow)?;
            if n > limits.max_new_elements {
                return Err(Error::Allocation(
                    "Hessian dense element budget exceeded".into(),
                ));
            }
            let gradient = self.differentiate(output, wrt, limits)?;
            self.jacobian(&gradient, wrt, limits)
        })();
        // Dense Hessian exposes a tensor, not intermediate Var handles.
        self.nodes.truncate(start);
        result
    }
}
