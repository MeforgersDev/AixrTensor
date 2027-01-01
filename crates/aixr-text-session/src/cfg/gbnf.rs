//! Bounded Unicode-scalar GBNF compiler. Terminals lower into exact UTF-8 byte classes.
use super::*;
use std::collections::BTreeMap;
struct Builder {
    names: BTreeMap<String, usize>,
    rules: usize,
    productions: Vec<CfgProduction>,
    limits: CfgLimits,
    symbols: usize,
    negated_classes: BTreeMap<usize, Vec<(u32, u32)>>,
}
impl Builder {
    fn rule(&mut self) -> Result<usize> {
        if self.rules >= self.limits.max_rules {
            return Err(Error::Limit("gbnf rules"));
        }
        let id = self.rules;
        self.rules += 1;
        Ok(id)
    }
    fn emit(&mut self, rule: usize, body: Vec<CfgSymbol>) -> Result<()> {
        if self.productions.len() >= self.limits.max_productions {
            return Err(Error::Limit("gbnf productions"));
        }
        self.symbols = crate::add(self.symbols, body.len())?;
        if self.symbols > self.limits.max_symbols {
            return Err(Error::Limit("gbnf symbols"));
        }
        self.productions.push(CfgProduction { rule, body });
        Ok(())
    }
    /// Compile merged scalar intervals into a bounded union of UTF-8 prefixes.
    /// No expansion by codepoint count; split at UTF-8 width/surrogate boundaries.
    fn scalar_class(&mut self, mut ranges: Vec<(u32, u32)>, neg: bool) -> Result<Vec<CfgSymbol>> {
        ranges.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::new();
        for (lo, hi) in ranges {
            if let Some(last) = merged.last_mut() {
                if lo <= last.1 + 1 {
                    last.1 = last.1.max(hi);
                    continue;
                }
            }
            merged.push((lo, hi));
        }
        let rule = self.rule()?;
        if neg {
            self.negated_classes.insert(rule, merged.clone());
            let mut result = Vec::new();
            let mut start = 0;
            for (lo, hi) in merged {
                if start < lo {
                    result.push((start, lo - 1));
                }
                start = hi + 1;
            }
            if start <= 0x10ffff {
                result.push((start, 0x10ffff));
            }
            merged = result;
        }
        let mut count = 0;
        for (lo, hi) in merged {
            for (a, b) in [
                (0, 0x7f),
                (0x80, 0x7ff),
                (0x800, 0xd7ff),
                (0xe000, 0xffff),
                (0x10000, 0x10ffff),
            ] {
                let l = lo.max(a);
                let h = hi.min(b);
                if l > h {
                    continue;
                }
                let mut lb = [0; 4];
                let mut hb = [0; 4];
                let low = char::from_u32(l).unwrap().encode_utf8(&mut lb).as_bytes();
                let high = char::from_u32(h).unwrap().encode_utf8(&mut hb).as_bytes();
                self.utf8_interval(rule, low, high, Vec::new())?;
                count += 1;
            }
        }
        if count == 0 {
            return Err(Error::Invalid("gbnf empty scalar class"));
        }
        Ok(vec![CfgSymbol::Rule(rule)])
    }
    fn utf8_interval(
        &mut self,
        rule: usize,
        lo: &[u8],
        hi: &[u8],
        mut prefix: Vec<CfgSymbol>,
    ) -> Result<()> {
        if lo.is_empty() {
            return self.emit(rule, prefix);
        }
        if lo[0] == hi[0] {
            prefix.push(CfgSymbol::Bytes(vec![lo[0]]));
            return self.utf8_interval(rule, &lo[1..], &hi[1..], prefix);
        }
        if lo.len() == 1 {
            prefix.push(CfgSymbol::Bytes((lo[0]..=hi[0]).collect()));
            return self.emit(rule, prefix);
        }
        let low_tail = vec![0x80; lo.len() - 1];
        let high_tail = vec![0xbf; lo.len() - 1];
        let mut left = prefix.clone();
        left.push(CfgSymbol::Bytes(vec![lo[0]]));
        self.utf8_interval(rule, &lo[1..], &high_tail, left)?;
        if lo[0] + 1 < hi[0] {
            let mut middle = prefix.clone();
            middle.push(CfgSymbol::Bytes((lo[0] + 1..hi[0]).collect()));
            middle.extend((1..lo.len()).map(|_| CfgSymbol::Bytes((0x80..=0xbf).collect())));
            self.emit(rule, middle)?;
        }
        prefix.push(CfgSymbol::Bytes(vec![hi[0]]));
        self.utf8_interval(rule, &low_tail, &hi[1..], prefix)
    }
}
fn name_valid(s: &str) -> bool {
    !s.is_empty()
        && s.as_bytes()[0].is_ascii_alphabetic()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
struct Parser<'a, 'b> {
    src: &'a [u8],
    at: usize,
    builder: &'b mut Builder,
}
impl Parser<'_, '_> {
    fn skip(&mut self) {
        while self
            .src
            .get(self.at)
            .is_some_and(|x| x.is_ascii_whitespace())
        {
            self.at += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip();
        self.src.get(self.at).copied()
    }
    fn take(&mut self) -> Result<u8> {
        let b = *self
            .src
            .get(self.at)
            .ok_or(Error::Invalid("gbnf unexpected end"))?;
        self.at += 1;
        Ok(b)
    }
    fn scalar(&mut self) -> Result<u32> {
        let first = self.take()?;
        if first != b'\\' {
            let from = self.at - 1;
            let c = std::str::from_utf8(&self.src[from..])
                .map_err(|_| Error::Invalid("gbnf UTF-8"))?
                .chars()
                .next()
                .ok_or(Error::Invalid("gbnf scalar"))?;
            self.at = from + c.len_utf8();
            return Ok(c as u32);
        }
        let n = match self.take()? {
            b'n' => return Ok(10),
            b'r' => return Ok(13),
            b't' => return Ok(9),
            b'\\' => return Ok(92),
            b'"' => return Ok(34),
            b']' => return Ok(93),
            b'[' => return Ok(91),
            b'-' => return Ok(45),
            b'x' => 2,
            b'u' => 4,
            b'U' => 8,
            _ => return Err(Error::Invalid("gbnf unsupported escape")),
        };
        let mut value = 0u32;
        for _ in 0..n {
            let digit = (self.take()? as char)
                .to_digit(16)
                .ok_or(Error::Invalid("gbnf hex escape"))?;
            value = value
                .checked_mul(16)
                .and_then(|v| v.checked_add(digit))
                .ok_or(Error::Overflow)?;
        }
        char::from_u32(value).ok_or(Error::Invalid("gbnf invalid scalar"))?;
        Ok(value)
    }
    fn class(&mut self) -> Result<Vec<CfgSymbol>> {
        let neg = self.src.get(self.at) == Some(&b'^');
        if neg {
            self.at += 1;
        }
        let mut ranges = Vec::new();
        while self.src.get(self.at) != Some(&b']') {
            let a = self.scalar()?;
            let b = if self.src.get(self.at) == Some(&b'-')
                && self.src.get(self.at + 1) != Some(&b']')
            {
                self.at += 1;
                self.scalar()?
            } else {
                a
            };
            if b < a {
                return Err(Error::Invalid("gbnf class range"));
            }
            ranges.push((a, b));
            if ranges.len() > self.builder.limits.max_symbols {
                return Err(Error::Limit("gbnf class ranges"));
            }
        }
        self.at += 1;
        if ranges.is_empty() {
            return Err(Error::Invalid("gbnf empty class"));
        }
        self.builder.scalar_class(ranges, neg)
    }
    fn atom(&mut self, depth: usize) -> Result<Vec<CfgSymbol>> {
        if depth > 64 {
            return Err(Error::Limit("gbnf nesting"));
        }
        self.skip();
        let atom = match self.take()? {
            b'"' => {
                let mut seq = Vec::new();
                while self.src.get(self.at) != Some(&b'"') {
                    let cp = self.scalar()?;
                    let c = char::from_u32(cp).ok_or(Error::Invalid("gbnf scalar"))?;
                    let mut buf = [0; 4];
                    seq.extend(
                        c.encode_utf8(&mut buf)
                            .bytes()
                            .map(|b| CfgSymbol::Bytes(vec![b])),
                    );
                    if seq.len() > self.builder.limits.max_symbols {
                        return Err(Error::Limit("gbnf literal"));
                    }
                }
                self.at += 1;
                seq
            }
            b'[' => self.class()?,
            b'.' => self.builder.scalar_class(vec![(0, 0x10ffff)], false)?,
            b'(' => {
                let id = self.builder.rule()?;
                self.alternatives(id, depth + 1)?;
                if self.peek() != Some(b')') {
                    return Err(Error::Invalid("gbnf missing group end"));
                }
                self.at += 1;
                vec![CfgSymbol::Rule(id)]
            }
            c if c.is_ascii_alphabetic() => {
                let start = self.at - 1;
                while self
                    .src
                    .get(self.at)
                    .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_')
                {
                    self.at += 1;
                }
                let name = std::str::from_utf8(&self.src[start..self.at])
                    .map_err(|_| Error::Invalid("gbnf name"))?;
                vec![CfgSymbol::Rule(
                    *self
                        .builder
                        .names
                        .get(name)
                        .ok_or(Error::Invalid("gbnf unknown rule"))?,
                )]
            }
            _ => return Err(Error::Invalid("gbnf unsupported atom")),
        };
        match self.peek() {
            Some(op @ (b'?' | b'*' | b'+')) => {
                self.at += 1;
                let unit = self.builder.rule()?;
                self.builder.emit(unit, atom)?;
                let quant = self.builder.rule()?;
                if op != b'+' {
                    self.builder.emit(quant, vec![])?;
                }
                if op == b'?' {
                    self.builder.emit(quant, vec![CfgSymbol::Rule(unit)])?;
                } else {
                    if op == b'+' {
                        self.builder.emit(quant, vec![CfgSymbol::Rule(unit)])?;
                    }
                    self.builder
                        .emit(quant, vec![CfgSymbol::Rule(unit), CfgSymbol::Rule(quant)])?;
                }
                Ok(vec![CfgSymbol::Rule(quant)])
            }
            Some(b'{') => self.repeat(atom),
            _ => Ok(atom),
        }
    }
    fn count(&mut self) -> Result<usize> {
        let mut n = 0usize;
        let mut digits = 0;
        while let Some(b'0'..=b'9') = self.src.get(self.at).copied() {
            n = n
                .checked_mul(10)
                .and_then(|x| x.checked_add((self.src[self.at] - b'0') as usize))
                .ok_or(Error::Overflow)?;
            self.at += 1;
            digits += 1;
            if n > 2000 {
                return Err(Error::Limit("gbnf repetition"));
            }
        }
        if digits == 0 {
            return Err(Error::Invalid("gbnf repetition count"));
        }
        Ok(n)
    }
    fn repeat(&mut self, atom: Vec<CfgSymbol>) -> Result<Vec<CfgSymbol>> {
        self.at += 1;
        self.skip();
        let min = self.count()?;
        let max = match self.peek() {
            Some(b',') => {
                self.at += 1;
                if self.peek() == Some(b'}') {
                    None
                } else {
                    Some(self.count()?)
                }
            }
            Some(b'}') => Some(min),
            _ => return Err(Error::Invalid("gbnf repetition delimiter")),
        };
        if self.peek() != Some(b'}') || max.is_some_and(|n| n < min) {
            return Err(Error::Invalid("gbnf repetition bounds"));
        }
        self.at += 1;
        let unit = self.builder.rule()?;
        self.builder.emit(unit, atom)?;
        let id = self.builder.rule()?;
        let mut seq = vec![CfgSymbol::Rule(unit); min];
        match max {
            Some(n) => {
                let mut tail = None;
                for _ in min..n {
                    let next = self.builder.rule()?;
                    self.builder.emit(next, vec![])?;
                    let mut body = vec![CfgSymbol::Rule(unit)];
                    if let Some(t) = tail {
                        body.push(CfgSymbol::Rule(t));
                    }
                    self.builder.emit(next, body)?;
                    tail = Some(next);
                }
                if let Some(t) = tail {
                    seq.push(CfgSymbol::Rule(t));
                }
            }
            None => {
                let tail = self.builder.rule()?;
                self.builder.emit(tail, vec![])?;
                self.builder
                    .emit(tail, vec![CfgSymbol::Rule(unit), CfgSymbol::Rule(tail)])?;
                seq.push(CfgSymbol::Rule(tail));
            }
        }
        self.builder.emit(id, seq)?;
        Ok(vec![CfgSymbol::Rule(id)])
    }
    fn alternatives(&mut self, id: usize, depth: usize) -> Result<()> {
        loop {
            let mut body = Vec::new();
            while !matches!(self.peek(), None | Some(b'|' | b')' | b'#')) {
                body.extend(self.atom(depth)?);
                if body.len() > self.builder.limits.max_symbols {
                    return Err(Error::Limit("gbnf body"));
                }
            }
            self.builder.emit(id, body)?;
            if self.peek() != Some(b'|') {
                break;
            }
            self.at += 1;
        }
        Ok(())
    }
}
/// Return the non-comment line and parenthesis balance while respecting
/// literals, escaped characters, and scalar classes.
fn logical_line(line: &str) -> Result<(&str, i32)> {
    let mut quote = false;
    let mut class = false;
    let mut escape = false;
    let mut depth = 0;
    let mut end = line.len();
    for (i, b) in line.bytes().enumerate() {
        if escape {
            escape = false;
            continue;
        }
        if quote || class {
            if b == b'\\' {
                escape = true;
                continue;
            }
            if quote && b == b'"' {
                quote = false;
            }
            if class && b == b']' {
                class = false;
            }
            continue;
        }
        match b {
            b'"' => quote = true,
            b'[' => class = true,
            b'(' => depth += 1,
            b')' => depth -= 1,
            b'#' => {
                end = i;
                break;
            }
            _ => {}
        }
    }
    if quote || class || escape {
        return Err(Error::Invalid("gbnf unterminated line terminal"));
    }
    Ok((line[..end].trim(), depth))
}
impl CfgGrammar {
    /// Compile named Unicode GBNF into byte productions: recursion, scalar
    /// literals/classes, dot and postfix ?, *, +, {n,m}. One rule per
    /// declarations plus grouped/alternative continuation lines; comments start
    /// with # outside literals and classes.
    pub fn from_gbnf(source: &str, root: &str, limits: CfgLimits) -> Result<Self> {
        if source.len() > limits.max_symbols.checked_mul(8).ok_or(Error::Overflow)? {
            return Err(Error::Limit("gbnf source"));
        }
        let mut b = Builder {
            names: BTreeMap::new(),
            rules: 0,
            productions: Vec::new(),
            limits,
            symbols: 0,
            negated_classes: BTreeMap::new(),
        };
        let mut lines: Vec<(usize, String)> = Vec::new();
        let mut nesting = 0i32;
        for raw in source.lines() {
            let (line, delta) = logical_line(raw)?;
            if line.is_empty() {
                continue;
            }
            let declaration = line
                .split_once("::=")
                .filter(|(name, _)| name_valid(name.trim()));
            if let Some((name, rhs)) = declaration {
                if nesting != 0 {
                    return Err(Error::Invalid("gbnf unclosed group before rule"));
                }
                let name = name.trim();
                if b.names.contains_key(name) {
                    return Err(Error::Invalid("gbnf duplicate rule"));
                }
                let id = b.rule()?;
                b.names.insert(name.to_owned(), id);
                lines.push((id, rhs.to_owned()));
            } else if nesting > 0 || line.starts_with('|') {
                let (_, last) = lines
                    .last_mut()
                    .ok_or(Error::Invalid("gbnf continuation before rule"))?;
                last.push(' ');
                last.push_str(line);
            } else {
                return Err(Error::Invalid("gbnf rule delimiter"));
            }
            nesting += delta;
            if !(0..=64).contains(&nesting) {
                return Err(Error::Invalid("gbnf nesting"));
            }
        }
        if nesting != 0 {
            return Err(Error::Invalid("gbnf unclosed group"));
        }
        let start = *b.names.get(root).ok_or(Error::Invalid("gbnf root"))?;
        for (id, rhs) in lines {
            let mut parser = Parser {
                src: rhs.as_bytes(),
                at: 0,
                builder: &mut b,
            };
            parser.alternatives(id, 0)?;
            if !matches!(parser.peek(), None | Some(b'#')) {
                return Err(Error::Invalid("gbnf trailing input"));
            }
        }
        let mut grammar = Self::new(b.rules, start, b.productions, limits)?;
        grammar.negated_classes = b.negated_classes;
        Ok(grammar)
    }
}
