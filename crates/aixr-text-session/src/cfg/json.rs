//! Typed subset of JSON Schema. Object properties are emitted in declared
//! order, all required, and additional properties are disallowed. OneOf
//! is a union in the grammar, not exclusive validation, hence named AnyOf.
//! Unsupported general schema keywords are not silently ignored.
use super::*;

#[derive(Clone, Debug)]
pub enum JsonGrammarSchema {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String,
    StringEnum(Vec<String>),
    Array {
        items: Box<Self>,
        min: usize,
        max: usize,
    },
    Object(Vec<(String, Self)>),
    AnyOf(Vec<Self>),
}
const JSON_RULES: &str = r#"
ws ::= [ \t\n\r]*
jnull ::= "null"
jbool ::= "true" | "false"
jint ::= "-"? ("0" | [1-9] [0-9]*)
jnum ::= jint ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
hex ::= [0-9a-fA-F]
escape ::= "\\" (["\\/bfnrt] | "u" hex hex hex hex)
utf8 ::= [\u0080-\U0010ffff]
jstr ::= "\"" ([\x20-\x21\x23-\x5b\x5d-\x7f] | escape | utf8)* "\""
jmember ::= jstr ws ":" ws jvalue
jobject ::= "{" ws (jmember (ws "," ws jmember)*)? ws "}"
jarray ::= "[" ws (jvalue (ws "," ws jvalue)*)? ws "]"
jvalue ::= jnull | jbool | jnum | jstr | jobject | jarray
"#;
fn json_string(value: &str) -> String {
    let mut s = String::from("\"");
    for c in value.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            c if c < '\u{20}' => s.push_str(&format!("\\u{:04x}", c as u32)),
            c => s.push(c),
        }
    }
    s.push('"');
    s
}
fn gbnf_literal(value: &str) -> String {
    let mut s = String::from("\"");
    for c in value.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            c => s.push(c),
        }
    }
    s.push('"');
    s
}
struct Compiler {
    body: String,
    next: usize,
    limits: CfgLimits,
}
impl Compiler {
    fn emit(&mut self, schema: &JsonGrammarSchema, depth: usize) -> Result<String> {
        if depth > 32 || self.next >= self.limits.max_rules {
            return Err(Error::Limit("json schema complexity"));
        }
        let simple = match schema {
            JsonGrammarSchema::Any => Some("jvalue"),
            JsonGrammarSchema::Null => Some("jnull"),
            JsonGrammarSchema::Boolean => Some("jbool"),
            JsonGrammarSchema::Integer => Some("jint"),
            JsonGrammarSchema::Number => Some("jnum"),
            JsonGrammarSchema::String => Some("jstr"),
            _ => None,
        };
        if let Some(v) = simple {
            return Ok(v.to_owned());
        }
        let name = format!("schema-{}", self.next);
        self.next += 1;
        let rhs = match schema {
            JsonGrammarSchema::StringEnum(values) => {
                if values.is_empty() || values.len() > self.limits.max_productions {
                    return Err(Error::Limit("json enum"));
                }
                let mut total = 0usize;
                let mut parts = Vec::new();
                for v in values {
                    total = crate::add(total, v.len())?;
                    if total > self.limits.max_symbols {
                        return Err(Error::Limit("json enum bytes"));
                    }
                    parts.push(gbnf_literal(&json_string(v)));
                }
                parts.join(" | ")
            }
            JsonGrammarSchema::Object(fields) => {
                if fields.len() > self.limits.max_symbols {
                    return Err(Error::Limit("json fields"));
                }
                let mut seen = BTreeSet::new();
                let mut rhs = String::from("\"{\" ws");
                for (i, (field, sub)) in fields.iter().enumerate() {
                    if field.len() > self.limits.max_symbols || !seen.insert(field) {
                        return Err(Error::Invalid("json field"));
                    }
                    if i > 0 {
                        rhs.push_str(" ws \",\" ws");
                    }
                    rhs.push(' ');
                    rhs.push_str(&gbnf_literal(&json_string(field)));
                    rhs.push_str(" ws \":\" ws ");
                    rhs.push_str(&self.emit(sub, depth + 1)?);
                    if rhs.len() > self.limits.max_symbols {
                        return Err(Error::Limit("json object bytes"));
                    }
                }
                rhs.push_str(" ws \"}\"");
                rhs
            }
            JsonGrammarSchema::Array { items, min, max } => {
                if min > max || *max > 256 || *max > self.limits.max_symbols {
                    return Err(Error::Limit("json array bounds"));
                }
                let item = self.emit(items, depth + 1)?;
                let mut alternatives = Vec::new();
                for n in *min..=*max {
                    let mut v = String::from("\"[\" ws");
                    for i in 0..n {
                        if i > 0 {
                            v.push_str(" ws \",\" ws");
                        }
                        v.push(' ');
                        v.push_str(&item);
                    }
                    v.push_str(" ws \"]\"");
                    alternatives.push(v);
                    if alternatives.iter().map(String::len).sum::<usize>() > self.limits.max_symbols
                    {
                        return Err(Error::Limit("json array grammar"));
                    }
                }
                alternatives.join(" | ")
            }
            JsonGrammarSchema::AnyOf(values) => {
                if values.is_empty() || values.len() > self.limits.max_rules {
                    return Err(Error::Limit("json alternatives"));
                }
                let mut ids = Vec::new();
                for x in values {
                    ids.push(self.emit(x, depth + 1)?);
                }
                ids.join(" | ")
            }
            _ => unreachable!(),
        };
        self.body.push_str(&format!("{name} ::= {rhs}\n"));
        if self.body.len()
            > self
                .limits
                .max_symbols
                .checked_mul(8)
                .ok_or(Error::Overflow)?
        {
            return Err(Error::Limit("json grammar bytes"));
        }
        Ok(name)
    }
}
impl CfgGrammar {
    /// Compile a canonical-order typed JSON Schema subset. This does not
    /// parse arbitrary JSON Schema documents or claim full keyword support.
    pub fn from_json_schema(schema: &JsonGrammarSchema, limits: CfgLimits) -> Result<Self> {
        let mut c = Compiler {
            body: JSON_RULES.to_owned(),
            next: 0,
            limits,
        };
        let root = c.emit(schema, 0)?;
        c.body.push_str(&format!("root ::= ws {root} ws\n"));
        Self::from_gbnf(&c.body, "root", limits)
    }
}
