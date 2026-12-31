//! Bounded typed formula parser. Grammar is deliberately expression-only:
//! IEEE decimal literals (default f64, f32/f64 suffix), named inputs, bools,
//! Arithmetic `+ - * /`, comparisons, `&& || !`, parentheses and documented functions.
//! Outputs are separated by semicolons. No arbitrary user code or statements.

use crate::error::{limit, reserve};
use crate::{
    BinaryOp, BoolBinaryOp, CompareOp, FormulaBuilder, FormulaError, FormulaSpec, InputSpec,
    Limits, NodeId, Result, Type, UnaryOp, Value,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Ident,
    Number,
    Plus,
    Minus,
    Star,
    Slash,
    Open,
    Close,
    Comma,
    Semi,
    Bang,
    Equal,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    And,
    Or,
    Eof,
}
#[derive(Debug, Clone, Copy)]
struct Token {
    kind: Kind,
    start: usize,
    end: usize,
}
fn parse_error(offset: usize, message: impl Into<String>) -> FormulaError {
    FormulaError::Parse {
        offset,
        message: message.into(),
    }
}
fn lex(source: &str, limits: Limits) -> Result<Vec<Token>> {
    limit("source bytes", source.len(), limits.max_source_bytes)?;
    let bytes = source.as_bytes();
    let mut tokens = reserve(bytes.len().min(limits.max_tokens), "formula tokens")?;
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let kind = if b.is_ascii_alphabetic() || b == b'_' {
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            Kind::Ident
        } else if b.is_ascii_digit() || b == b'.' {
            let mut digits = 0usize;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
                digits += 1;
            }
            if bytes.get(i) == Some(&b'.') {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                    digits += 1;
                }
            }
            if digits == 0 {
                return Err(parse_error(start, "decimal literal has no digits"));
            }
            if bytes.get(i).is_some_and(|b| *b == b'e' || *b == b'E') {
                i += 1;
                if bytes.get(i).is_some_and(|b| *b == b'+' || *b == b'-') {
                    i += 1;
                }
                let exponent = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i == exponent {
                    return Err(parse_error(exponent, "missing decimal exponent digits"));
                }
            }
            if bytes[i..].starts_with(b"f32") || bytes[i..].starts_with(b"f64") {
                i += 3;
            }
            Kind::Number
        } else {
            i += 1;
            match b {
                b'+' => Kind::Plus,
                b'-' => Kind::Minus,
                b'*' => Kind::Star,
                b'/' => Kind::Slash,
                b'(' => Kind::Open,
                b')' => Kind::Close,
                b',' => Kind::Comma,
                b';' => Kind::Semi,
                b'!' => Kind::Bang,
                b'=' if bytes.get(i) == Some(&b'=') => {
                    i += 1;
                    Kind::Equal
                }
                b'<' if bytes.get(i) == Some(&b'=') => {
                    i += 1;
                    Kind::LessEqual
                }
                b'>' if bytes.get(i) == Some(&b'=') => {
                    i += 1;
                    Kind::GreaterEqual
                }
                b'<' => Kind::Less,
                b'>' => Kind::Greater,
                b'&' if bytes.get(i) == Some(&b'&') => {
                    i += 1;
                    Kind::And
                }
                b'|' if bytes.get(i) == Some(&b'|') => {
                    i += 1;
                    Kind::Or
                }
                _ => return Err(parse_error(start, "unknown or incomplete operator")),
            }
        };
        limit(
            "tokens",
            tokens.len().checked_add(1).ok_or(FormulaError::Overflow)?,
            limits.max_tokens,
        )?;
        tokens
            .try_reserve(1)
            .map_err(|_| FormulaError::Allocation("formula token growth"))?;
        tokens.push(Token {
            kind,
            start,
            end: i,
        });
    }
    tokens
        .try_reserve(1)
        .map_err(|_| FormulaError::Allocation("end token"))?;
    tokens.push(Token {
        kind: Kind::Eof,
        start: i,
        end: i,
    });
    Ok(tokens)
}
struct Parser<'a> {
    source: &'a str,
    tokens: Vec<Token>,
    position: usize,
    builder: FormulaBuilder,
    limits: Limits,
}

fn binding(kind: Kind) -> Option<u8> {
    Some(match kind {
        Kind::Or => 1,
        Kind::And => 3,
        Kind::Equal => 5,
        Kind::Less | Kind::LessEqual | Kind::Greater | Kind::GreaterEqual => 7,
        Kind::Plus | Kind::Minus => 9,
        Kind::Star | Kind::Slash => 11,
        _ => return None,
    })
}
impl Parser<'_> {
    fn peek(&self) -> Token {
        self.tokens[self.position]
    }
    fn pop(&mut self) -> Token {
        let t = self.peek();
        if t.kind != Kind::Eof {
            self.position += 1;
        }
        t
    }
    fn expect(&mut self, kind: Kind) -> Result<Token> {
        let t = self.pop();
        if t.kind != kind {
            return Err(parse_error(
                t.start,
                format!("expected {kind:?}, got {:?}", t.kind),
            ));
        }
        Ok(t)
    }
    fn text(&self, t: Token) -> &str {
        &self.source[t.start..t.end]
    }
    fn depth(&self, depth: usize) -> Result<()> {
        // Keep a small non-configurable recursion cap as well; hostile
        // options cannot request an unbounded parser stack.
        limit("parse depth", depth, self.limits.max_parse_depth.min(256))
    }

    fn number(&self, token: Token) -> Result<Value> {
        let raw = self.text(token);
        if let Some(s) = raw.strip_suffix("f32") {
            let x = s
                .parse::<f32>()
                .map_err(|_| parse_error(token.start, "invalid f32 literal"))?;
            if !x.is_finite() {
                return Err(parse_error(token.start, "non-finite decimal literal"));
            }
            Ok(Value::f32(x))
        } else {
            let s = raw.strip_suffix("f64").unwrap_or(raw);
            let x = s
                .parse::<f64>()
                .map_err(|_| parse_error(token.start, "invalid f64 literal"))?;
            if !x.is_finite() {
                return Err(parse_error(token.start, "non-finite decimal literal"));
            }
            Ok(Value::f64(x))
        }
    }
    fn integer(&mut self) -> Result<i32> {
        let negative = if self.peek().kind == Kind::Minus {
            self.pop();
            true
        } else {
            false
        };
        let token = self.expect(Kind::Number)?;
        let raw = self.text(token);
        if !raw.bytes().all(|b| b.is_ascii_digit()) {
            return Err(parse_error(
                token.start,
                "powi exponent must be an integer literal",
            ));
        }
        let n = raw
            .parse::<i32>()
            .map_err(|_| parse_error(token.start, "powi exponent out of range"))?;
        let n = if negative {
            n.checked_neg().ok_or(FormulaError::Overflow)?
        } else {
            n
        };
        if !(-1024..=1024).contains(&n) {
            return Err(parse_error(
                token.start,
                "powi exponent outside [-1024,1024]",
            ));
        }
        Ok(n)
    }
    fn function(&mut self, name: &str, offset: usize, depth: usize) -> Result<NodeId> {
        self.expect(Kind::Open)?;
        let x = self.expression(0, depth + 1)?;
        let unary = match name {
            "exp" => Some(UnaryOp::Exp),
            "log" => Some(UnaryOp::Log),
            "sqrt" => Some(UnaryOp::Sqrt),
            "sin" => Some(UnaryOp::Sin),
            "cos" => Some(UnaryOp::Cos),
            "tanh" => Some(UnaryOp::Tanh),
            "sigmoid" => Some(UnaryOp::Sigmoid),
            "softplus" => Some(UnaryOp::Softplus),
            "abs" => Some(UnaryOp::Abs),
            "relu" => Some(UnaryOp::Relu),
            _ => None,
        };
        let result = if let Some(kind) = unary {
            self.builder.unary(kind, x)?
        } else {
            match name {
                "f32" => self.builder.cast(x, Type::F32)?,
                "f64" => self.builder.cast(x, Type::F64)?,
                "powi" => {
                    self.expect(Kind::Comma)?;
                    let n = self.integer()?;
                    self.builder.unary(UnaryOp::PowI(n), x)?
                }
                "min" | "max" => {
                    self.expect(Kind::Comma)?;
                    let y = self.expression(0, depth + 1)?;
                    self.builder.binary(
                        if name == "min" {
                            BinaryOp::Min
                        } else {
                            BinaryOp::Max
                        },
                        x,
                        y,
                    )?
                }
                "select" => {
                    self.expect(Kind::Comma)?;
                    let a = self.expression(0, depth + 1)?;
                    self.expect(Kind::Comma)?;
                    let b = self.expression(0, depth + 1)?;
                    self.builder.select(x, a, b)?
                }
                _ => return Err(parse_error(offset, format!("unknown function {name}"))),
            }
        };
        self.expect(Kind::Close)?;
        Ok(result)
    }
    fn prefix(&mut self, depth: usize) -> Result<NodeId> {
        self.depth(depth)?;
        let t = self.pop();
        match t.kind {
            Kind::Number => {
                let value = self.number(t)?;
                self.builder.constant(value)
            }
            Kind::Ident => {
                // Own the short token text before mutating the parser;
                // the global byte/token limit already bounds its length.
                let name = self.text(t).to_owned();
                if self.peek().kind == Kind::Open {
                    self.function(&name, t.start, depth)
                } else if name == "true" || name == "false" {
                    self.builder.constant(Value::boolean(name == "true"))
                } else {
                    self.builder
                        .input(&name)
                        .map_err(|_| parse_error(t.start, format!("unknown input {name}")))
                }
            }
            Kind::Minus => {
                let x = self.expression(13, depth + 1)?;
                self.builder.unary(UnaryOp::Neg, x)
            }
            Kind::Plus => {
                let x = self.expression(13, depth + 1)?;
                if !self.builder.node_type(x)?.is_float() {
                    return Err(parse_error(t.start, "unary plus requires floating value"));
                }
                Ok(x)
            }
            Kind::Bang => {
                let x = self.expression(13, depth + 1)?;
                self.builder.not(x)
            }
            Kind::Open => {
                let id = self.expression(0, depth + 1)?;
                self.expect(Kind::Close)?;
                Ok(id)
            }
            _ => Err(parse_error(t.start, "expected expression")),
        }
    }
    fn expression(&mut self, min: u8, depth: usize) -> Result<NodeId> {
        self.depth(depth)?;
        let mut a = self.prefix(depth)?;
        while let Some(power) = binding(self.peek().kind) {
            if power < min {
                break;
            }
            let kind = self.pop().kind;
            let b = self.expression(power + 1, depth + 1)?;
            a = match kind {
                Kind::Plus => self.builder.binary(BinaryOp::Add, a, b)?,
                Kind::Minus => self.builder.binary(BinaryOp::Sub, a, b)?,
                Kind::Star => self.builder.binary(BinaryOp::Mul, a, b)?,
                Kind::Slash => self.builder.binary(BinaryOp::Div, a, b)?,
                Kind::Equal => self.builder.compare(CompareOp::Equal, a, b)?,
                Kind::Less => self.builder.compare(CompareOp::Less, a, b)?,
                Kind::LessEqual => self.builder.compare(CompareOp::LessEqual, a, b)?,
                Kind::Greater => self.builder.compare(CompareOp::Greater, a, b)?,
                Kind::GreaterEqual => self.builder.compare(CompareOp::GreaterEqual, a, b)?,
                Kind::And => self.builder.bool_binary(BoolBinaryOp::And, a, b)?,
                Kind::Or => self.builder.bool_binary(BoolBinaryOp::Or, a, b)?,
                _ => return Err(parse_error(self.peek().start, "invalid infix operator")),
            };
        }
        Ok(a)
    }
}

/// Parse one or more semicolon-separated typed expressions. Numeric literals
/// default to F64; explicit suffixes such as 2f32 or f32(x) casts are used for
/// mixed precision. Supported functions: exp/log/sqrt/sin/cos/tanh/sigmoid/
/// softplus/abs/relu, powi(x,n), min/max, select(bool,a,b), f32/f64.
pub fn parse_formula(source: &str, inputs: Vec<InputSpec>, limits: Limits) -> Result<FormulaSpec> {
    let tokens = lex(source, limits)?;
    let builder = FormulaBuilder::new(inputs, limits)?;
    let mut p = Parser {
        source,
        tokens,
        position: 0,
        builder,
        limits,
    };
    let mut outputs = Vec::new();
    loop {
        let value = p.expression(0, 0)?;
        limit(
            "outputs",
            outputs.len().checked_add(1).ok_or(FormulaError::Overflow)?,
            limits.max_outputs,
        )?;
        outputs
            .try_reserve(1)
            .map_err(|_| FormulaError::Allocation("parse outputs"))?;
        outputs.push(value);
        match p.peek().kind {
            Kind::Eof => break,
            Kind::Semi => {
                p.pop();
                if p.peek().kind == Kind::Eof {
                    break;
                }
            }
            _ => {
                return Err(parse_error(
                    p.peek().start,
                    "expected semicolon or end of formula",
                ))
            }
        }
    }
    p.builder.finish(outputs)
}
