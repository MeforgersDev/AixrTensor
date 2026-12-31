//! Resource-bounded, native pointwise tensor formula evaluator.
//!
//! Formula syntax contains only numeric literals, named tensor inputs,
//! parentheses, arithmetic, and a small allowlist of mathematical functions.
//! No code, I/O, mutation or arbitrary function calls are evaluated.
//! JVPs are exact forward-mode derivatives in the documented IEEE arithmetic
//! policy; they are not full Jacobians or gradient reductions.
use aixr_core::{ops, DType, Error, Result, Tensor};
use std::collections::{BTreeMap, BTreeSet};

const MAX_BYTES: usize = 8192;
const MAX_NODES: usize = 256;
const MAX_DEPTH: usize = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Function {
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Tanh,
    Sigmoid,
    Relu,
}
#[derive(Clone, Debug)]
enum Expr {
    Literal(f64),
    Input(String),
    Binary(Binary, Box<Expr>, Box<Expr>),
    Function(Function, Box<Expr>),
}

#[derive(Clone, Debug)]
pub struct Formula {
    root: Expr,
    inputs: BTreeSet<String>,
}
pub type Bindings = BTreeMap<String, Tensor>;

/// Bounds the logical sizes and estimated element work before running a
/// formula. This is an admission check, not a process-memory guarantee.
#[derive(Clone, Copy, Debug)]
pub struct EvalLimits {
    pub max_tensor_elements: usize,
    pub max_element_work: usize,
}
impl Default for EvalLimits {
    fn default() -> Self {
        Self {
            max_tensor_elements: 16_777_216,
            max_element_work: 67_108_864,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Jvp {
    pub value: Tensor,
    pub tangent: Tensor,
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(msg.into())
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    nodes: usize,
    inputs: BTreeSet<String>,
}
impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
            nodes: 0,
            inputs: BTreeSet::new(),
        }
    }
    fn ws(&mut self) {
        while self
            .bytes
            .get(self.pos)
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.bytes.get(self.pos).copied()
    }
    fn take(&mut self, ch: u8) -> bool {
        if self.peek() == Some(ch) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, ch: u8) -> Result<()> {
        if self.take(ch) {
            Ok(())
        } else {
            Err(invalid(format!(
                "expected '{}' at byte {}",
                ch as char, self.pos
            )))
        }
    }
    fn node(&mut self, expr: Expr) -> Result<Expr> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return Err(invalid("formula exceeds node budget"));
        }
        Ok(expr)
    }
    fn expression(&mut self, precedence: u8, depth: usize) -> Result<Expr> {
        if depth > MAX_DEPTH {
            return Err(invalid("formula nesting exceeds depth limit"));
        }
        let mut left = self.prefix(depth)?;
        loop {
            let (op, prec) = match self.peek() {
                Some(b'+') => (Binary::Add, 1),
                Some(b'-') => (Binary::Sub, 1),
                Some(b'*') => (Binary::Mul, 2),
                Some(b'/') => (Binary::Div, 2),
                _ => break,
            };
            if prec < precedence {
                break;
            }
            self.pos += 1;
            let right = self.expression(prec + 1, depth + 1)?;
            left = self.node(Expr::Binary(op, Box::new(left), Box::new(right)))?;
        }
        Ok(left)
    }
    fn prefix(&mut self, depth: usize) -> Result<Expr> {
        if self.take(b'-') {
            let inner = self.expression(3, depth + 1)?;
            return self.node(Expr::Function(Function::Neg, Box::new(inner)));
        }
        if self.take(b'+') {
            return self.expression(3, depth + 1);
        }
        if self.take(b'(') {
            let expr = self.expression(0, depth + 1)?;
            self.expect(b')')?;
            return Ok(expr);
        }
        let Some(first) = self.peek() else {
            return Err(invalid("unexpected end of formula"));
        };
        if first.is_ascii_digit() || first == b'.' {
            let start = self.pos;
            let mut digits = 0;
            while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                digits += 1;
                self.pos += 1;
            }
            if self.bytes.get(self.pos) == Some(&b'.') {
                self.pos += 1;
                while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                    digits += 1;
                    self.pos += 1;
                }
            }
            if digits == 0 {
                return Err(invalid("invalid numeric literal"));
            }
            if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                let exp_start = self.pos;
                while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                    self.pos += 1;
                }
                if self.pos == exp_start {
                    return Err(invalid("invalid numeric exponent"));
                }
            }
            let raw = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| invalid("invalid UTF-8"))?;
            let val: f64 = raw
                .parse()
                .map_err(|_| invalid("invalid numeric literal"))?;
            if !val.is_finite() {
                return Err(invalid("non-finite literal"));
            }
            return self.node(Expr::Literal(val));
        }
        if first.is_ascii_alphabetic() || first == b'_' {
            let start = self.pos;
            self.pos += 1;
            while self
                .bytes
                .get(self.pos)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
            {
                self.pos += 1;
            }
            let name = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| invalid("invalid identifier"))?
                .to_owned();
            if self.take(b'(') {
                let function = match name.as_str() {
                    "abs" => Function::Abs,
                    "exp" => Function::Exp,
                    "log" => Function::Log,
                    "sqrt" => Function::Sqrt,
                    "tanh" => Function::Tanh,
                    "sigmoid" => Function::Sigmoid,
                    "relu" => Function::Relu,
                    _ => return Err(invalid(format!("unknown formula function: {name}"))),
                };
                let inner = self.expression(0, depth + 1)?;
                self.expect(b')')?;
                return self.node(Expr::Function(function, Box::new(inner)));
            }
            self.inputs.insert(name.clone());
            return self.node(Expr::Input(name));
        }
        Err(invalid(format!(
            "unexpected character at byte {}",
            self.pos
        )))
    }
}

fn scalar(value: f64, dtype: DType) -> Result<Tensor> {
    Tensor::full(&[], dtype, value)
}
fn dtype_for(inputs: &Bindings) -> DType {
    if inputs.values().any(|t| t.dtype() == DType::F64) {
        DType::F64
    } else {
        DType::F32
    }
}
fn check_bindings(expected: &BTreeSet<String>, bindings: &Bindings) -> Result<()> {
    for input in expected {
        if !bindings.contains_key(input) {
            return Err(invalid(format!("missing input: {input}")));
        }
    }
    for key in bindings.keys() {
        if !expected.contains(key) {
            return Err(invalid(format!("unexpected input: {key}")));
        }
    }
    Ok(())
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut output = vec![1; rank];
    for (i, out) in output.iter_mut().rev().enumerate() {
        let x = a.iter().rev().nth(i).copied().unwrap_or(1);
        let y = b.iter().rev().nth(i).copied().unwrap_or(1);
        *out = if x == y {
            x
        } else if x == 1 {
            y
        } else if y == 1 {
            x
        } else {
            return Err(Error::Shape(format!(
                "incompatible formula dimensions {x} and {y}"
            )));
        };
    }
    Ok(output)
}
fn preflight(
    expr: &Expr,
    inputs: &Bindings,
    limits: EvalLimits,
    work: &mut usize,
    factor: usize,
) -> Result<Vec<usize>> {
    let shape = match expr {
        Expr::Literal(_) => Vec::new(),
        Expr::Input(key) => inputs
            .get(key)
            .ok_or_else(|| invalid(format!("missing input {key}")))?
            .shape()
            .to_vec(),
        Expr::Binary(_, a, b) => {
            let left = preflight(a, inputs, limits, work, factor)?;
            let right = preflight(b, inputs, limits, work, factor)?;
            broadcast_shape(&left, &right)?
        }
        Expr::Function(_, x) => preflight(x, inputs, limits, work, factor)?,
    };
    let count = if shape.contains(&0) {
        0
    } else {
        shape
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim).ok_or(Error::Overflow))?
    };
    if count > limits.max_tensor_elements {
        return Err(invalid("formula tensor exceeds logical element limit"));
    }
    let next = count.checked_mul(factor).ok_or(Error::Overflow)?;
    *work = work.checked_add(next).ok_or(Error::Overflow)?;
    if *work > limits.max_element_work {
        return Err(invalid("formula exceeds element work limit"));
    }
    Ok(shape)
}
fn apply_binary(op: Binary, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    match op {
        Binary::Add => ops::add(a, b),
        Binary::Sub => ops::sub(a, b),
        Binary::Mul => ops::mul(a, b),
        Binary::Div => ops::div(a, b),
    }
}
fn apply_function(f: Function, x: &Tensor) -> Result<Tensor> {
    match f {
        Function::Neg => ops::neg(x),
        Function::Abs => ops::abs(x),
        Function::Exp => ops::exp(x),
        Function::Log => ops::log(x),
        Function::Sqrt => ops::sqrt(x),
        Function::Tanh => ops::tanh(x),
        Function::Sigmoid => ops::sigmoid(x),
        Function::Relu => ops::relu(x),
    }
}
fn evaluate(expr: &Expr, bindings: &Bindings, dtype: DType) -> Result<Tensor> {
    match expr {
        Expr::Literal(n) => scalar(*n, dtype),
        Expr::Input(key) => bindings
            .get(key)
            .cloned()
            .ok_or_else(|| invalid(format!("missing input {key}"))),
        Expr::Binary(op, a, b) => apply_binary(
            *op,
            &evaluate(a, bindings, dtype)?,
            &evaluate(b, bindings, dtype)?,
        ),
        Expr::Function(f, x) => apply_function(*f, &evaluate(x, bindings, dtype)?),
    }
}

fn eval_jvp(expr: &Expr, bindings: &Bindings, directions: &Bindings, dtype: DType) -> Result<Jvp> {
    let result = match expr {
        Expr::Literal(n) => Ok(Jvp {
            value: scalar(*n, dtype)?,
            tangent: scalar(0.0, dtype)?,
        }),
        Expr::Input(key) => {
            let value = bindings
                .get(key)
                .ok_or_else(|| invalid(format!("missing input {key}")))?
                .clone();
            let tangent = match directions.get(key) {
                Some(dir) => dir.clone(),
                None => Tensor::zeros(value.shape(), value.dtype())?,
            };
            Ok(Jvp { value, tangent })
        }
        Expr::Binary(op, a, b) => {
            let a = eval_jvp(a, bindings, directions, dtype)?;
            let b = eval_jvp(b, bindings, directions, dtype)?;
            let tangent = match op {
                Binary::Add => ops::add(&a.tangent, &b.tangent)?,
                Binary::Sub => ops::sub(&a.tangent, &b.tangent)?,
                Binary::Mul => ops::add(
                    &ops::mul(&a.tangent, &b.value)?,
                    &ops::mul(&a.value, &b.tangent)?,
                )?,
                Binary::Div => ops::div(
                    &ops::sub(
                        &ops::mul(&a.tangent, &b.value)?,
                        &ops::mul(&a.value, &b.tangent)?,
                    )?,
                    &ops::mul(&b.value, &b.value)?,
                )?,
            };
            Ok(Jvp {
                value: apply_binary(*op, &a.value, &b.value)?,
                tangent,
            })
        }
        Expr::Function(f, x) => {
            let x = eval_jvp(x, bindings, directions, dtype)?;
            let value = apply_function(*f, &x.value)?;
            let one = scalar(1.0, value.dtype())?;
            let zero = scalar(0.0, value.dtype())?;
            let factor = match f {
                Function::Neg => scalar(-1.0, value.dtype())?,
                Function::Abs => ops::sub(
                    &ops::greater(&x.value, &zero)?,
                    &ops::greater(&zero, &x.value)?,
                )?,
                Function::Exp => value.clone(),
                Function::Log => ops::div(&one, &x.value)?,
                Function::Sqrt => ops::div(&one, &ops::mul(&scalar(2.0, value.dtype())?, &value)?)?,
                Function::Tanh => ops::sub(&one, &ops::mul(&value, &value)?)?,
                Function::Sigmoid => ops::mul(&value, &ops::sub(&one, &value)?)?,
                Function::Relu => ops::greater(&x.value, &zero)?,
            };
            Ok(Jvp {
                value,
                tangent: ops::mul(&factor, &x.tangent)?,
            })
        }
    }?;
    // Derivatives are accepted only on the finite domain. Primal evaluation
    // still follows IEEE propagation; a non-finite intermediate must not
    // silently turn into a plausible zero derivative through a later mask.
    for tensor in [&result.value, &result.tangent] {
        for i in 0..tensor.numel() {
            if !tensor.get_linear_f64(i)?.is_finite() {
                return Err(invalid("non-finite intermediate in formula JVP"));
            }
        }
    }
    Ok(result)
}
impl Formula {
    pub fn parse(src: &str) -> Result<Self> {
        if src.len() > MAX_BYTES {
            return Err(invalid("formula exceeds source-size budget"));
        }
        if !src.is_ascii() {
            return Err(invalid("formula syntax is ASCII"));
        }
        let mut parser = Parser::new(src);
        let root = parser.expression(0, 0)?;
        if parser.peek().is_some() {
            return Err(invalid(format!("trailing syntax at byte {}", parser.pos)));
        }
        Ok(Self {
            root,
            inputs: parser.inputs,
        })
    }
    pub fn input_names(&self) -> impl Iterator<Item = &str> {
        self.inputs.iter().map(String::as_str)
    }
    /// Evaluate native tensor operations. Literals promote to F64 when any
    /// bound tensor is F64 and otherwise use F32 (including literal-only formulas).
    pub fn evaluate(&self, inputs: &Bindings) -> Result<Tensor> {
        self.evaluate_with_limits(inputs, EvalLimits::default())
    }
    pub fn evaluate_with_limits(&self, inputs: &Bindings, limits: EvalLimits) -> Result<Tensor> {
        check_bindings(&self.inputs, inputs)?;
        preflight(&self.root, inputs, limits, &mut 0, 1)?;
        evaluate(&self.root, inputs, dtype_for(inputs))
    }
    /// Forward-mode directional derivative. Each supplied direction must
    /// match the input tensor's shape and storage dtype. Missing directions
    /// are zero. Abs and ReLU use the derivative convention zero at zero.
    /// This is a JVP, not a Jacobian; broadcasting is naturally accounted for.
    pub fn jvp(&self, inputs: &Bindings, directions: &Bindings) -> Result<Jvp> {
        self.jvp_with_limits(inputs, directions, EvalLimits::default())
    }
    pub fn jvp_with_limits(
        &self,
        inputs: &Bindings,
        directions: &Bindings,
        limits: EvalLimits,
    ) -> Result<Jvp> {
        check_bindings(&self.inputs, inputs)?;
        for (key, direction) in directions {
            let value = inputs
                .get(key)
                .ok_or_else(|| invalid(format!("direction for unknown input {key}")))?;
            if direction.shape() != value.shape() || direction.dtype() != value.dtype() {
                return Err(invalid(format!("direction shape/dtype mismatch for {key}")));
            }
        }
        // A dual node uses multiple native operations and intermediate values.
        // Charge a conservative work factor; this is not a timing estimate.
        preflight(&self.root, inputs, limits, &mut 0, 8)?;
        eval_jvp(&self.root, inputs, directions, dtype_for(inputs))
    }
}
