//! Reusable, shape-polymorphic CPU graph templates.
//!
//! Symbol slots and integer expression bytecode are compiled once. Concrete
//! metadata is guarded before native graph lowering, then the existing native
//! validator checks concrete work/shape budgets before allocation/dispatch.
//! This is not a GPU binary cache: concrete layouts and kernel arguments are
//! deliberately regenerated for each admitted input shape.
use super::*;
use std::collections::BTreeMap;

const MAX_EXPRESSION_DEPTH: usize = 64;
const MAX_EXPRESSION_INSTRUCTIONS: usize = 4096;
const MAX_ARTIFACT_INSTRUCTIONS: usize = 1_048_576;

/// Checked integer dimension algebra; exact division is a guard, not rounding.
/// All intermediate values must fit usize. The final dimension must satisfy
/// the execution limits, but intermediate products may exceed max_dim.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum DimExpr {
    Constant(usize),
    Symbol(String),
    Add(Box<DimExpr>, Box<DimExpr>),
    Sub(Box<DimExpr>, Box<DimExpr>),
    Mul(Box<DimExpr>, Box<DimExpr>),
    ExactDiv(Box<DimExpr>, Box<DimExpr>),
    FloorDiv(Box<DimExpr>, Box<DimExpr>),
    Mod(Box<DimExpr>, Box<DimExpr>),
    Min(Box<DimExpr>, Box<DimExpr>),
    Max(Box<DimExpr>, Box<DimExpr>),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Predicate {
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
}

#[derive(Debug, Clone, Copy)]
enum Arithmetic {
    Add,
    Sub,
    Mul,
    ExactDiv,
    FloorDiv,
    Mod,
    Min,
    Max,
}

impl Arithmetic {
    fn evaluate(self, lhs: usize, rhs: usize) -> Result<usize> {
        let result = match self {
            Self::Add => lhs.checked_add(rhs),
            Self::Sub => lhs.checked_sub(rhs),
            Self::Mul => lhs.checked_mul(rhs),
            Self::ExactDiv => {
                if rhs == 0 || !lhs.is_multiple_of(rhs) {
                    return Err(bad("symbolic exact division guard failed"));
                }
                lhs.checked_div(rhs)
            }
            Self::FloorDiv => lhs.checked_div(rhs),
            Self::Mod => lhs.checked_rem(rhs),
            Self::Min => Some(lhs.min(rhs)),
            Self::Max => Some(lhs.max(rhs)),
        };
        result.ok_or_else(|| bad("symbolic arithmetic overflow, underflow or zero divisor"))
    }
}
#[derive(Debug, Clone, Copy)]
enum Instruction {
    Constant(usize),
    Slot(usize),
    Binary(Arithmetic),
}

#[derive(Debug, Clone)]
struct Program(Vec<Instruction>);
impl Program {
    fn plain(d: &Dim, symbols: &BTreeMap<String, usize>, budget: &mut usize) -> Result<Self> {
        match d {
            Dim::Fixed(value) => Self::compile(&DimExpr::Constant(*value), symbols, budget),
            Dim::Symbol(s) => Self::compile(&DimExpr::Symbol(s.clone()), symbols, budget),
            Dim::Expr(e) => Self::compile(e, symbols, budget),
        }
    }

    fn compile(
        root: &DimExpr,
        symbols: &BTreeMap<String, usize>,
        budget: &mut usize,
    ) -> Result<Self> {
        enum Visit<'a> {
            Expr(&'a DimExpr, usize),
            Apply(Arithmetic),
        }
        use Arithmetic as A;
        use DimExpr as D;
        let mut pending = vec![Visit::Expr(root, 1)];
        let mut code = Vec::new();
        while let Some(item) = pending.pop() {
            let instruction = match item {
                Visit::Apply(op) => Instruction::Binary(op),
                Visit::Expr(expr, depth) => {
                    if depth > MAX_EXPRESSION_DEPTH {
                        return Err(limit("symbolic expression depth limit"));
                    }
                    let (a, b, op) = match expr {
                        D::Constant(n) => {
                            code.push(Instruction::Constant(*n));
                            if code.len() > MAX_EXPRESSION_INSTRUCTIONS {
                                return Err(limit("symbolic expression instruction limit"));
                            }
                            continue;
                        }
                        D::Symbol(s) => {
                            code.push(Instruction::Slot(*symbols.get(s).ok_or_else(|| {
                                bad(format!("unbound symbolic expression variable {s}"))
                            })?));
                            if code.len() > MAX_EXPRESSION_INSTRUCTIONS {
                                return Err(limit("symbolic expression instruction limit"));
                            }
                            continue;
                        }
                        D::Add(a, b) => (a, b, A::Add),
                        D::Sub(a, b) => (a, b, A::Sub),
                        D::Mul(a, b) => (a, b, A::Mul),
                        D::ExactDiv(a, b) => (a, b, A::ExactDiv),
                        D::FloorDiv(a, b) => (a, b, A::FloorDiv),
                        D::Mod(a, b) => (a, b, A::Mod),
                        D::Min(a, b) => (a, b, A::Min),
                        D::Max(a, b) => (a, b, A::Max),
                    };
                    pending.push(Visit::Apply(op));
                    pending.push(Visit::Expr(b, depth + 1));
                    pending.push(Visit::Expr(a, depth + 1));
                    continue;
                }
            };
            code.push(instruction);
            if code.len() > MAX_EXPRESSION_INSTRUCTIONS {
                return Err(limit("symbolic expression instruction limit"));
            }
        }
        *budget = budget
            .checked_add(code.len())
            .ok_or_else(|| limit("symbolic artifact instructions overflow"))?;
        if *budget > MAX_ARTIFACT_INSTRUCTIONS {
            return Err(limit("symbolic artifact instruction limit"));
        }
        Ok(Self(code))
    }

    fn eval(&self, slots: &[Option<usize>]) -> Result<usize> {
        let mut stack = Vec::with_capacity(MAX_EXPRESSION_DEPTH);
        for instruction in &self.0 {
            match *instruction {
                Instruction::Constant(n) => stack.push(n),
                Instruction::Slot(slot) => stack.push(
                    slots
                        .get(slot)
                        .copied()
                        .flatten()
                        .ok_or_else(|| bad("unbound symbolic expression slot"))?,
                ),
                Instruction::Binary(op) => {
                    let rhs = stack
                        .pop()
                        .ok_or_else(|| bad("invalid symbolic bytecode"))?;
                    let lhs = stack
                        .pop()
                        .ok_or_else(|| bad("invalid symbolic bytecode"))?;
                    stack.push(op.evaluate(lhs, rhs)?);
                }
            }
        }
        if stack.len() != 1 {
            return Err(bad("invalid symbolic bytecode result"));
        }
        Ok(stack[0])
    }

    fn dimension(&self, slots: &[Option<usize>], l: &Limits) -> Result<usize> {
        let n = self.eval(slots)?;
        if n > l.max_dim {
            return Err(limit("symbolic dimension exceeds specialization limit"));
        }
        Ok(n)
    }
}

#[derive(Debug, Clone)]
enum AxisPattern {
    Fixed(usize),
    Bind(usize),
    Derived(Program),
}
#[derive(Debug, Clone)]
enum Guard {
    Compare(Program, Predicate, Program),
    DimensionEqual(Program, Program),
    Divisible(Program, Program),
    Broadcast(Program, Program, Program),
}
impl Guard {
    fn check(&self, slots: &[Option<usize>], l: &Limits) -> Result<()> {
        let matches = match self {
            Self::Compare(a, op, b) => {
                let (a, b) = (a.eval(slots)?, b.eval(slots)?);
                match op {
                    Predicate::Equal => a == b,
                    Predicate::NotEqual => a != b,
                    Predicate::Less => a < b,
                    Predicate::LessEqual => a <= b,
                    Predicate::Greater => a > b,
                    Predicate::GreaterEqual => a >= b,
                }
            }
            Self::DimensionEqual(a, b) => a.dimension(slots, l)? == b.dimension(slots, l)?,
            Self::Divisible(a, b) => {
                let (a, b) = (a.eval(slots)?, b.eval(slots)?);
                b != 0 && a.is_multiple_of(b)
            }
            Self::Broadcast(a, b, c) => {
                let (a, b, c) = (
                    a.dimension(slots, l)?,
                    b.dimension(slots, l)?,
                    c.dimension(slots, l)?,
                );
                broadcast_shape(&[a], &[b])? == [c]
            }
        };
        if matches {
            Ok(())
        } else {
            Err(bad("symbolic shape guard failed"))
        }
    }
}
#[derive(Debug, Clone)]
enum ReshapePattern {
    Fixed(usize),
    Bound(Program),
    CopyAxis(usize),
    Infer,
}
#[derive(Debug, Clone)]
struct NodePattern {
    reshape: Option<Vec<ReshapePattern>>,
    expected: Option<Vec<Program>>,
}

/// An immutable plan, reusable concurrently without cache changes or
/// shape-keyed recompilation. Each invocation binds fresh local slots.
#[derive(Debug)]
pub struct GuardedArtifact {
    graph: DynamicGraph,
    limits: Limits,
    symbols: BTreeMap<String, usize>,
    patterns: Vec<Vec<AxisPattern>>,
    guards: Vec<Guard>,
    nodes: Vec<NodePattern>,
    instruction_count: usize,
}
impl GuardedArtifact {
    pub fn compile(g: &DynamicGraph, l: &Limits) -> Result<Self> {
        if g.version != 1 || g.inputs.is_empty() || g.outputs.is_empty() {
            return Err(bad("dynamic graph version or empty inputs/outputs"));
        }
        if g.inputs.len() > l.max_inputs
            || g.nodes.len() > l.max_nodes
            || g.outputs.len() > l.max_outputs
            || g.constraints.len() > l.max_nodes
        {
            return Err(limit("dynamic graph count limit"));
        }
        let mut symbols = BTreeMap::new();
        let mut ids = BTreeSet::new();
        for input in &g.inputs {
            check_id(&mut ids, &input.id)?;
            if input.shape.len() > l.max_rank {
                return Err(limit("symbolic input rank limit"));
            }
            for axis in &input.shape {
                if let Dim::Symbol(name) = axis {
                    if !valid_id(name) {
                        return Err(bad("invalid symbolic dimension id"));
                    }
                    let next = symbols.len();
                    symbols.entry(name.clone()).or_insert(next);
                }
            }
        }
        let mut budget = 0;
        let mut patterns = Vec::new();
        for input in &g.inputs {
            let mut pattern = Vec::new();
            for axis in &input.shape {
                pattern.push(match axis {
                    Dim::Fixed(n) => {
                        if *n > l.max_dim {
                            return Err(limit("fixed input dimension exceeds limit"));
                        }
                        AxisPattern::Fixed(*n)
                    }
                    Dim::Symbol(s) => AxisPattern::Bind(symbols[s]),
                    Dim::Expr(e) => {
                        AxisPattern::Derived(Program::compile(e, &symbols, &mut budget)?)
                    }
                });
            }
            patterns.push(pattern);
        }
        let mut guards = Vec::new();
        for c in &g.constraints {
            let mut compile = |d: &Dim| Program::plain(d, &symbols, &mut budget);
            guards.push(match c {
                Constraint::Equal { left, right } => {
                    Guard::DimensionEqual(compile(left)?, compile(right)?)
                }
                Constraint::Compare {
                    left,
                    predicate,
                    right,
                } => Guard::Compare(compile(left)?, *predicate, compile(right)?),
                Constraint::Divisible { dividend, divisor } => {
                    Guard::Divisible(compile(dividend)?, compile(divisor)?)
                }
                Constraint::Broadcast {
                    left,
                    right,
                    result,
                } => Guard::Broadcast(compile(left)?, compile(right)?, compile(result)?),
            });
        }
        let mut nodes = Vec::new();
        for n in &g.nodes {
            if !n.op.accepts_arity(n.inputs.len())
                || n.inputs.len() > l.max_inputs
                || n.inputs.iter().any(|i| !ids.contains(i))
            {
                return Err(bad("invalid symbolic node arity or dependency"));
            }
            check_id(&mut ids, &n.id)?;
            if n.op != Operation::Reshape && n.reshape.is_some() {
                return Err(bad("symbolic reshape only valid on reshape node"));
            }
            let reshape = n
                .reshape
                .as_ref()
                .map(|r| {
                    if r.len() > l.max_rank {
                        return Err(limit("symbolic reshape rank limit"));
                    }
                    if r.iter().filter(|d| matches!(d, ReshapeDim::Infer)).count() > 1 {
                        return Err(bad("reshape has multiple inferred dimensions"));
                    }
                    r.iter()
                        .map(|d| {
                            Ok(match d {
                                ReshapeDim::Fixed(n) => ReshapePattern::Fixed(*n),
                                ReshapeDim::CopyAxis(a) => ReshapePattern::CopyAxis(*a),
                                ReshapeDim::Infer => ReshapePattern::Infer,
                                ReshapeDim::Symbol(s) => ReshapePattern::Bound(Program::plain(
                                    &Dim::Symbol(s.clone()),
                                    &symbols,
                                    &mut budget,
                                )?),
                                ReshapeDim::Expr(e) => ReshapePattern::Bound(Program::compile(
                                    e,
                                    &symbols,
                                    &mut budget,
                                )?),
                            })
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .transpose()?;
            let expected = n
                .expect_shape
                .as_ref()
                .map(|e| {
                    if e.len() > l.max_rank {
                        return Err(limit("expected rank limit"));
                    }
                    e.iter()
                        .map(|d| Program::plain(d, &symbols, &mut budget))
                        .collect::<Result<Vec<_>>>()
                })
                .transpose()?;
            nodes.push(NodePattern { reshape, expected });
        }
        let mut out = BTreeSet::new();
        for id in &g.outputs {
            if !ids.contains(id) || !out.insert(id) {
                return Err(bad("invalid or duplicate symbolic output"));
            }
        }
        // The artifact retains only static graph metadata plus compiled
        // programs. Discard the original expression trees from its template
        // so invocation does not clone, parse or traverse the symbolic AST.
        let mut template = g.clone();
        template.constraints.clear();
        for input in &mut template.inputs {
            for axis in &mut input.shape {
                if matches!(axis, Dim::Expr(_)) {
                    *axis = Dim::Fixed(0); // replaced from its compiled program
                }
            }
        }
        for node in &mut template.nodes {
            node.reshape = None;
            node.expect_shape = None;
        }
        Ok(Self {
            graph: template,
            limits: l.clone(),
            symbols,
            patterns,
            guards,
            nodes,
            instruction_count: budget,
        })
    }

    pub fn symbol_count(&self) -> usize {
        self.symbols.len()
    }

    pub fn instruction_count(&self) -> usize {
        self.instruction_count
    }

    /// Guard input metadata and shape programs before touching input data or
    /// allocating native tensor storage. All direct input binders are resolved
    /// first, so a derived input may precede its binder in declaration order.
    fn bind(&self, inputs: &TensorSet) -> Result<Vec<Option<usize>>> {
        let mut slots = vec![None; self.symbol_count()];
        if inputs.len() != self.graph.inputs.len() {
            return Err(bad("symbolic runtime input count mismatch"));
        }
        for (input, pattern) in self.graph.inputs.iter().zip(&self.patterns) {
            let t = inputs
                .get(&input.id)
                .ok_or_else(|| bad(format!("missing runtime input {}", input.id)))?;
            if t.dtype != input.dtype || t.shape.len() != pattern.len() {
                return Err(bad("input rank or dtype mismatch"));
            }
            let elements = shape_elements(&t.shape, &self.limits)?;
            if elements != t.data.len() {
                return Err(bad("symbolic input data length mismatch"));
            }
            for (axis, n) in pattern.iter().zip(t.shape.iter().copied()) {
                match axis {
                    AxisPattern::Fixed(m) if *m != n => {
                        return Err(bad("fixed input dimension mismatch"));
                    }
                    AxisPattern::Bind(slot) => match slots[*slot] {
                        Some(prev) if prev != n => {
                            return Err(bad("symbolic repeated input dimension mismatch"));
                        }
                        _ => slots[*slot] = Some(n),
                    },
                    _ => {}
                }
            }
        }
        for (input, pattern) in self.graph.inputs.iter().zip(&self.patterns) {
            for (axis, n) in pattern.iter().zip(&inputs[&input.id].shape) {
                if let AxisPattern::Derived(p) = axis {
                    if p.dimension(&slots, &self.limits)? != *n {
                        return Err(bad("derived symbolic input dimension mismatch"));
                    }
                }
            }
        }
        for guard in &self.guards {
            guard.check(&slots, &self.limits)?;
        }
        Ok(slots)
    }

    pub fn specialize(&self, inputs: &TensorSet) -> Result<Specialized> {
        let slots = self.bind(inputs)?;
        let mut g = self.graph.clone();
        // Materialize only concrete shape metadata. The compiled bytecode and
        // structural graph template live in this artifact and never change.
        for (i, pattern) in g.inputs.iter_mut().zip(&self.patterns) {
            for (d, axis) in i.shape.iter_mut().zip(pattern) {
                if let AxisPattern::Derived(p) = axis {
                    *d = Dim::Fixed(p.dimension(&slots, &self.limits)?);
                }
            }
        }
        for (node, pattern) in g.nodes.iter_mut().zip(&self.nodes) {
            if let Some(shape) = &pattern.reshape {
                node.reshape = Some(
                    shape
                        .iter()
                        .map(|d| {
                            Ok(match d {
                                ReshapePattern::Fixed(n) => ReshapeDim::Fixed(*n),
                                ReshapePattern::CopyAxis(a) => ReshapeDim::CopyAxis(*a),
                                ReshapePattern::Infer => ReshapeDim::Infer,
                                ReshapePattern::Bound(p) => {
                                    ReshapeDim::Fixed(p.dimension(&slots, &self.limits)?)
                                }
                            })
                        })
                        .collect::<Result<Vec<_>>>()?,
                );
            }
            if let Some(expected) = &pattern.expected {
                node.expect_shape = Some(
                    expected
                        .iter()
                        .map(|p| p.dimension(&slots, &self.limits).map(Dim::Fixed))
                        .collect::<Result<Vec<_>>>()?,
                );
            }
        }
        specialize_concrete(&g, inputs, &self.limits)
    }

    pub fn run(&self, inputs: &TensorSet) -> Result<aixr_graph::RunReport> {
        let spec = self.specialize(inputs)?;
        aixr_graph::execute(&spec.graph, inputs, &self.limits)
    }
}
