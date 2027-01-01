//! Bounded hygienic ONNX FunctionProto specialization. Explicitly opt-in;
//! resolves only model-local definitions, never plugins or external symbols.
//! This profile accepts flat primitive function bodies and nested function
//! calls, not graph-valued function parameters/control regions.
use crate::{
    external::emit,
    invalid,
    wire::{once, required, Reader, Wire},
    Result, TypedOnnxModel,
};
use aixr_typed_graph::Limits;
use std::collections::{BTreeMap, BTreeSet};

type Key = (String, String, String);
type Opsets = BTreeMap<String, i64>;
struct Attr<'a> {
    name: String,
    ty: i64,
    reference: Option<String>,
    body: Vec<(u32, Wire<'a>)>,
}
struct Node<'a> {
    key: Key,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: BTreeMap<String, Attr<'a>>,
}
struct Function<'a> {
    inputs: Vec<String>,
    outputs: Vec<String>,
    nodes: Vec<Node<'a>>,
    required: BTreeSet<String>,
    defaults: BTreeMap<String, Attr<'a>>,
    opsets: Opsets,
}
fn name(w: Wire<'_>, l: &Limits, empty: bool) -> Result<String> {
    let s = w.text()?;
    if (!empty && s.is_empty()) || s.contains('\0') || s.len() > l.max_id_bytes {
        return Err(invalid("function identifier limit"));
    }
    Ok(s.to_owned())
}
fn opset(b: &[u8], l: &Limits) -> Result<(String, i64)> {
    let (mut r, mut domain, mut version) = (Reader::new(b), None, None);
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut domain, name(w, l, true)?)?,
            2 => once(&mut version, w.integer()?)?,
            _ => return Err(invalid("function opset field")),
        }
    }
    let n = required(version, "function opset version")?;
    if n <= 0 {
        return Err(invalid("function opset must be positive"));
    }
    Ok((domain.unwrap_or_default(), n))
}
fn attribute<'a>(b: &'a [u8], l: &Limits) -> Result<Attr<'a>> {
    let mut r = Reader::new(b);
    let (mut n, mut ty, mut reference) = (None, None, None);
    let mut body = Vec::new();
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut n, name(w, l, false)?)?,
            20 => once(&mut ty, w.integer()?)?,
            21 => once(&mut reference, name(w, l, false)?)?,
            13 => {
                w.text()?;
            }
            // Supported primitive kinds only. No lexical graph-valued attributes.
            2 | 3 | 4 | 8 => {
                if body.len() >= l.max_rank.max(1) {
                    return Err(invalid("function attribute field limit"));
                }
                body.push((f, w));
            }
            _ => return Err(invalid("unsupported function attribute payload")),
        }
    }
    if reference.is_some() && !body.is_empty() {
        return Err(invalid("function ref and literal payload cannot coexist"));
    }
    let ty = required(ty, "function attribute type")?;
    if !matches!(ty, 1 | 2 | 3 | 7) {
        return Err(invalid("function attribute type unsupported"));
    }
    Ok(Attr {
        name: required(n, "function attribute name")?,
        ty,
        reference,
        body,
    })
}
fn node<'a>(b: &'a [u8], l: &Limits) -> Result<Node<'a>> {
    let (mut op, mut domain, mut overload) = (None, None, None);
    let mut r = Reader::new(b);
    let (mut inputs, mut outputs, mut attrs) = (Vec::new(), Vec::new(), BTreeMap::new());
    while let Some((f, w)) = r.next()? {
        match f {
            1 => {
                if inputs.len() >= l.max_edges {
                    return Err(invalid("function input cap"));
                }
                inputs.push(name(w, l, true)?);
            }
            2 => {
                if outputs.len() >= l.max_outputs {
                    return Err(invalid("function output cap"));
                }
                outputs.push(name(w, l, true)?);
            }
            3 | 6 => {
                w.text()?;
            }
            4 => once(&mut op, name(w, l, false)?)?,
            5 => {
                let a = attribute(w.bytes()?, l)?;
                if attrs.len() >= 32 || attrs.insert(a.name.clone(), a).is_some() {
                    return Err(invalid("function duplicate attribute or cap"));
                }
            }
            7 => once(&mut domain, name(w, l, true)?)?,
            8 => once(&mut overload, name(w, l, true)?)?,
            _ => return Err(invalid("unsupported function node field")),
        }
    }
    Ok(Node {
        key: (
            domain.unwrap_or_default(),
            required(op, "function node op")?,
            overload.unwrap_or_default(),
        ),
        inputs,
        outputs,
        attrs,
    })
}
fn insert_opset(map: &mut Opsets, b: &[u8], l: &Limits) -> Result<()> {
    let (k, v) = opset(b, l)?;
    if map.len() >= l.max_inputs || map.insert(k, v).is_some() {
        Err(invalid("function opset cap or duplicate"))
    } else {
        Ok(())
    }
}
fn function<'a>(b: &'a [u8], l: &Limits) -> Result<(Key, Function<'a>)> {
    let (mut n, mut domain, mut overload) = (None, None, None);
    let mut f = Function {
        inputs: vec![],
        outputs: vec![],
        nodes: vec![],
        required: BTreeSet::new(),
        defaults: BTreeMap::new(),
        opsets: BTreeMap::new(),
    };
    let mut r = Reader::new(b);
    while let Some((field, w)) = r.next()? {
        match field {
            1 => once(&mut n, name(w, l, false)?)?,
            4 => {
                if f.inputs.len() >= l.max_inputs {
                    return Err(invalid("function formal input cap"));
                }
                f.inputs.push(name(w, l, false)?);
            }
            5 => {
                if f.outputs.len() >= l.max_outputs {
                    return Err(invalid("function formal output cap"));
                }
                f.outputs.push(name(w, l, false)?);
            }
            6 => {
                if f.required.len() >= 32 || !f.required.insert(name(w, l, false)?) {
                    return Err(invalid("function formal attribute cap/duplicate"));
                }
            }
            7 => {
                if f.nodes.len() >= l.max_nodes {
                    return Err(invalid("function definition node cap"));
                }
                f.nodes.push(node(w.bytes()?, l)?);
            }
            8 => {
                w.text()?;
            }
            9 => insert_opset(&mut f.opsets, w.bytes()?, l)?,
            10 => once(&mut domain, name(w, l, false)?)?,
            11 => {
                let a = attribute(w.bytes()?, l)?;
                if a.reference.is_some()
                    || f.defaults.len() >= 32
                    || f.defaults.insert(a.name.clone(), a).is_some()
                {
                    return Err(invalid("function invalid default attribute"));
                }
            }
            13 => once(&mut overload, name(w, l, true)?)?,
            _ => return Err(invalid("unsupported FunctionProto field")),
        }
    }
    let mut names = BTreeSet::new();
    if f.outputs.is_empty()
        || f.inputs.iter().chain(&f.outputs).any(|n| !names.insert(n))
        || f.required.iter().any(|a| f.defaults.contains_key(a))
    {
        return Err(invalid(
            "invalid duplicate formal function input/output/attribute",
        ));
    }
    Ok((
        (
            required(domain, "local function domain")?,
            required(n, "function name")?,
            overload.unwrap_or_default(),
        ),
        f,
    ))
}
fn write_attr(a: &Attr<'_>, n: &str, out: &mut Vec<u8>) {
    let mut b = Vec::new();
    emit(1, Wire::Bytes(n.as_bytes()), &mut b);
    emit(20, Wire::Var(a.ty as u64), &mut b);
    for &(f, w) in &a.body {
        emit(f, w, &mut b);
    }
    emit(5, Wire::Bytes(&b), out);
}
struct Inliner<'a, 'b> {
    l: &'b Limits,
    functions: BTreeMap<Key, Function<'a>>,
    opsets: Opsets,
    reserved: BTreeSet<String>,
    next: usize,
    nodes: usize,
    edges: usize,
}
impl<'a> Inliner<'a, '_> {
    fn fresh(&mut self) -> Result<String> {
        loop {
            self.next = self
                .next
                .checked_add(1)
                .ok_or_else(|| invalid("function generated id overflow"))?;
            let s = format!("__aixr_fn_{}", self.next);
            if s.len() > self.l.max_id_bytes {
                return Err(invalid("function generated identifier cap"));
            }
            if self.reserved.insert(s.clone()) {
                return Ok(s);
            }
        }
    }
    fn primitive(
        &mut self,
        key: &Key,
        inputs: &[String],
        outputs: &[String],
        attrs: &BTreeMap<String, &Attr<'a>>,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        if !key.0.is_empty() || !key.2.is_empty() {
            return Err(invalid("unresolved custom operator"));
        }
        self.nodes += 1;
        self.edges = self
            .edges
            .checked_add(inputs.len())
            .and_then(|x| x.checked_add(outputs.len()))
            .ok_or_else(|| invalid("function edge overflow"))?;
        if self.nodes > self.l.max_nodes || self.edges > self.l.max_edges {
            return Err(invalid("function expansion node/edge cap"));
        }
        let mut b = Vec::new();
        for n in inputs {
            emit(1, Wire::Bytes(n.as_bytes()), &mut b);
        }
        for n in outputs {
            emit(2, Wire::Bytes(n.as_bytes()), &mut b);
        }
        emit(4, Wire::Bytes(key.1.as_bytes()), &mut b);
        for (n, a) in attrs {
            if a.reference.is_some() {
                return Err(invalid("unresolved function attribute reference"));
            }
            write_attr(a, n, &mut b);
        }
        emit(1, Wire::Bytes(&b), out);
        if out.len() > self.l.max_file_bytes {
            return Err(invalid("function expanded graph byte cap"));
        }
        Ok(())
    }
    fn call(
        &mut self,
        key: &Key,
        inputs: &[String],
        outputs: &[String],
        attrs: &BTreeMap<String, &Attr<'a>>,
        stack: &mut Vec<Key>,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        if key.0.is_empty() {
            return self.primitive(key, inputs, outputs, attrs, out);
        }
        if stack.len() >= 16 || stack.contains(key) {
            return Err(invalid("recursive or overdeep model-local function"));
        }
        // Take the immutable function table out temporarily to permit mutable
        // hygiene/usage accounting while recursing. Store definition separately
        // on stack, so an accidental recursive lookup cannot succeed.
        let f = self
            .functions
            .remove(key)
            .ok_or_else(|| invalid("unregistered model-local function"))?;
        let result = self.expand(key, &f, inputs, outputs, attrs, stack, out);
        self.functions.insert(key.clone(), f);
        result
    }
    #[allow(clippy::too_many_arguments)]
    fn expand(
        &mut self,
        key: &Key,
        f: &Function<'a>,
        inputs: &[String],
        outputs: &[String],
        attrs: &BTreeMap<String, &Attr<'a>>,
        stack: &mut Vec<Key>,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        if inputs.len() != f.inputs.len()
            || outputs.len() != f.outputs.len()
            || inputs.iter().chain(outputs).any(|s| s.is_empty())
        {
            return Err(invalid(
                "function invocation arity/optional port unsupported",
            ));
        }
        if f.opsets.get("") != self.opsets.get("")
            || f.opsets.iter().any(|(k, v)| self.opsets.get(k) != Some(v))
        {
            return Err(invalid(
                "function opset mismatch; exact imported version required",
            ));
        }
        if !self.opsets.contains_key(&key.0) {
            return Err(invalid("function domain missing model opset"));
        }
        if attrs
            .keys()
            .any(|k| !f.required.contains(k) && !f.defaults.contains_key(k))
            || f.required.iter().any(|k| !attrs.contains_key(k))
        {
            return Err(invalid("function call unknown or missing attribute"));
        }
        let mut effective: BTreeMap<_, _> =
            f.defaults.iter().map(|(k, v)| (k.clone(), v)).collect();
        effective.extend(attrs.iter().map(|(k, v)| (k.clone(), *v)));
        let targets: BTreeMap<_, _> = f
            .outputs
            .iter()
            .cloned()
            .zip(outputs.iter().cloned())
            .collect();
        let mut defined: BTreeMap<_, _> = f
            .inputs
            .iter()
            .cloned()
            .zip(inputs.iter().cloned())
            .collect();
        stack.push(key.clone());
        for n in &f.nodes {
            if !f.opsets.contains_key(&n.key.0) {
                return Err(invalid("function body undeclared operator domain"));
            }
            let ni = n
                .inputs
                .iter()
                .map(|s| {
                    if s.is_empty() {
                        Ok(String::new())
                    } else {
                        defined
                            .get(s)
                            .cloned()
                            .ok_or_else(|| invalid("undefined function value"))
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let mut no = vec![];
            for s in &n.outputs {
                if s.is_empty() {
                    no.push(String::new());
                    continue;
                }
                if defined.contains_key(s) {
                    return Err(invalid("duplicate function SSA output"));
                }
                let value = if let Some(v) = targets.get(s) {
                    v.clone()
                } else {
                    self.fresh()?
                };
                defined.insert(s.clone(), value.clone());
                no.push(value);
            }
            let mut na = BTreeMap::new();
            for (k, a) in &n.attrs {
                let v = if let Some(reference) = &a.reference {
                    let v = effective
                        .get(reference)
                        .ok_or_else(|| invalid("unbound function attribute reference"))?;
                    if v.ty != a.ty {
                        return Err(invalid("function attribute type mismatch"));
                    }
                    *v
                } else {
                    a
                };
                na.insert(k.clone(), v);
            }
            self.call(&n.key, &ni, &no, &na, stack, out)?;
        }
        if f.outputs.iter().any(|n| !defined.contains_key(n)) {
            return Err(invalid("function output not defined"));
        }
        stack.pop();
        Ok(())
    }
}
/// Inline schema-compatible local function definitions, preserving the normal
/// strict typed importing/validation path. No external file access. Flat graph
/// functions only, exact imported opsets, explicit attributes, bounded nesting.
/// All non-local custom operators rejected; no custom code invocation.
pub fn import_typed_functions(bytes: &[u8], l: &Limits) -> Result<TypedOnnxModel> {
    if bytes.len() > l.max_file_bytes {
        return Err(invalid("function source byte cap"));
    }
    let (mut r, mut graph) = (Reader::new(bytes), None);
    let mut funcs = BTreeMap::new();
    let mut imports = Opsets::new();
    let mut out = Vec::new();
    while let Some((f, w)) = r.next()? {
        match f {
            7 => once(&mut graph, w.bytes()?)?,
            8 => {
                let (d, _) = opset(w.bytes()?, l)?;
                insert_opset(&mut imports, w.bytes()?, l)?;
                if d.is_empty() {
                    emit(f, w, &mut out);
                }
            }
            25 => {
                let (k, v) = function(w.bytes()?, l)?;
                if funcs.len() >= l.max_inputs || funcs.insert(k, v).is_some() {
                    return Err(invalid("duplicate or too many model-local functions"));
                }
            }
            _ => emit(f, w, &mut out),
        }
    }
    if funcs.is_empty() {
        return crate::import_typed(bytes, l);
    }
    let graph = required(graph, "function model graph")?;
    let mut g = Reader::new(graph);
    let mut rest = Vec::new();
    let mut nodes = Vec::new();
    let mut reserved = BTreeSet::new();
    while let Some((f, w)) = g.next()? {
        if f == 1 {
            let n = node(w.bytes()?, l)?;
            if nodes.len() >= l.max_nodes {
                return Err(invalid("function source graph node cap"));
            }
            reserved.extend(n.inputs.iter().chain(&n.outputs).cloned());
            nodes.push(n);
        } else {
            if matches!(f, 5 | 11 | 12 | 13) {
                let mut a = Reader::new(w.bytes()?);
                while let Some((af, aw)) = a.next()? {
                    if af == if f == 5 { 8 } else { 1 } {
                        reserved.insert(name(aw, l, false)?);
                    }
                }
            }
            emit(f, w, &mut rest);
        }
    }
    let mut inliner = Inliner {
        l,
        functions: funcs,
        opsets: imports,
        reserved,
        next: 0,
        nodes: 0,
        edges: 0,
    };
    for n in &nodes {
        let attrs = n.attrs.iter().map(|(k, v)| (k.clone(), v)).collect();
        inliner.call(
            &n.key,
            &n.inputs,
            &n.outputs,
            &attrs,
            &mut vec![],
            &mut rest,
        )?;
    }
    emit(7, Wire::Bytes(&rest), &mut out);
    crate::import_typed(&out, l)
}
