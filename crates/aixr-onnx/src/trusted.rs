//! Explicit caller-registered, static typed-graph custom ONNX bindings.
//! No executable plugin loading, model-local function overrides or implicit
//! registry discovery. The admitted rule is lowered to native primitive nodes.
use crate::{
    external::emit,
    invalid,
    wire::{once, required, Reader, Wire},
    Result, TypedOnnxModel,
};
use aixr_typed_graph::{self as tg, DType, Graph, Limits, Op};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CustomKey {
    pub domain: String,
    pub operator: String,
    pub overload: String,
    pub version: i64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomHandle {
    registry: u64,
    key: CustomKey,
    generation: u64,
}
impl CustomHandle {
    pub fn key(&self) -> &CustomKey {
        &self.key
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
}
type Signature = (DType, Vec<usize>);
struct Rule {
    handle: CustomHandle,
    graph: Graph,
    inputs: Vec<Signature>,
    outputs: Vec<Signature>,
}
static NEXT: AtomicU64 = AtomicU64::new(1);
pub struct CustomRegistry {
    id: u64,
    next: u64,
    rules: BTreeMap<CustomKey, Rule>,
    limits: Limits,
    max_rules: usize,
}
fn string(f: u32, s: &str, out: &mut Vec<u8>) {
    emit(f, Wire::Bytes(s.as_bytes()), out);
}
fn integer(f: u32, n: u64, out: &mut Vec<u8>) {
    emit(f, Wire::Var(n), out);
}
fn nested(f: u32, b: &[u8], out: &mut Vec<u8>) {
    emit(f, Wire::Bytes(b), out);
}
fn opimport(f: u32, domain: &str, version: i64, out: &mut Vec<u8>) {
    let mut b = Vec::new();
    string(1, domain, &mut b);
    integer(2, version as u64, &mut b);
    nested(f, &b, out);
}
fn onnx_native_op(op: &Op) -> Result<&'static str> {
    use tg::{Binary as B, FloatUnary as U};
    Ok(match op {
        Op::FloatBinary { op } => match op {
            B::Add => "Add",
            B::Sub => "Sub",
            B::Mul => "Mul",
            B::Div => "Div",
            B::Min => "Min",
            B::Max => "Max",
        },
        Op::FloatUnary { op } => match op {
            U::Neg => "Neg",
            U::Abs => "Abs",
            U::Relu => "Relu",
            U::Exp => "Exp",
            U::Log => "Log",
            U::Sqrt => "Sqrt",
            U::Sin => "Sin",
            U::Cos => "Cos",
            U::Tanh => "Tanh",
            U::Sigmoid => "Sigmoid",
            U::Softplus => "Softplus",
        },
        Op::FloatMatmul => "MatMul",
        _ => return Err(invalid("unsupported trusted custom typed graph primitive")),
    })
}
fn key_name(s: &str, l: &Limits, empty: bool) -> bool {
    (empty || !s.is_empty()) && s.len() <= l.max_id_bytes && !s.contains('\0')
}
impl CustomRegistry {
    pub fn new(limits: Limits, max_rules: usize) -> Result<Self> {
        if max_rules == 0 || max_rules > limits.max_inputs {
            return Err(invalid("custom registry rule cap"));
        }
        let id = NEXT
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_add(1))
            .map_err(|_| invalid("registry id exhausted"))?;
        Ok(Self {
            id,
            next: 0,
            rules: BTreeMap::new(),
            limits,
            max_rules,
        })
    }
    /// Replace an exact domain/name/overload/version binding only after
    /// the new native graph validates. Older handles become stale.
    pub fn register(&mut self, key: CustomKey, graph: Graph) -> Result<CustomHandle> {
        if !key_name(&key.domain, &self.limits, false)
            || !key_name(&key.operator, &self.limits, false)
            || !key_name(&key.overload, &self.limits, true)
            || key.version <= 0
        {
            return Err(invalid("invalid custom schema key"));
        }
        if !self.rules.contains_key(&key) && self.rules.len() >= self.max_rules {
            return Err(invalid("custom registry capacity"));
        }
        if graph.inputs.is_empty()
            || graph.outputs.is_empty()
            || graph.nodes.is_empty()
            || graph
                .inputs
                .iter()
                .any(|x| x.constant.is_some() || !matches!(x.dtype, DType::F32 | DType::F64))
        {
            return Err(invalid(
                "custom schema requires nonconstant floating inputs and body",
            ));
        }
        for n in &graph.nodes {
            onnx_native_op(&n.op)?;
        }
        let v = tg::validate(&graph, &self.limits).map_err(|e| invalid(e.to_string()))?;
        let inputs = graph
            .inputs
            .iter()
            .map(|x| (x.dtype, x.shape.clone()))
            .collect();
        let outputs = graph
            .outputs
            .iter()
            .map(|x| {
                let meta = &v.values()[x];
                (meta.dtype, meta.shape.clone())
            })
            .collect();
        if graph
            .outputs
            .iter()
            .any(|id| graph.inputs.iter().any(|i| &i.id == id))
        {
            return Err(invalid("custom rule output alias unsupported"));
        }
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| invalid("custom generation overflow"))?;
        let handle = CustomHandle {
            registry: self.id,
            key: key.clone(),
            generation: self.next,
        };
        self.rules.insert(
            key,
            Rule {
                handle: handle.clone(),
                graph,
                inputs,
                outputs,
            },
        );
        Ok(handle)
    }
    pub fn revoke(&mut self, handle: &CustomHandle) -> Result<()> {
        self.resolve(handle)?;
        self.rules.remove(&handle.key);
        Ok(())
    }
    fn resolve(&self, handle: &CustomHandle) -> Result<&Rule> {
        if handle.registry != self.id {
            return Err(invalid("foreign custom registry handle"));
        }
        let rule = self
            .rules
            .get(&handle.key)
            .ok_or_else(|| invalid("unregistered custom schema"))?;
        if &rule.handle != handle {
            return Err(invalid("stale custom schema generation"));
        }
        Ok(rule)
    }
    /// Snapshot a model after checking each custom call against the
    /// exact caller-supplied live handle and declared static signature.
    /// Revocation/replacement prevents a new import; already imported
    /// immutable graphs retain their previous admitted native rule.
    pub fn import(&self, bytes: &[u8], handles: &[CustomHandle]) -> Result<TypedOnnxModel> {
        let l = &self.limits;
        if bytes.len() > l.max_file_bytes || handles.len() > self.max_rules {
            return Err(invalid("trusted custom import cap"));
        }
        let mut permitted = BTreeMap::new();
        for h in handles {
            let rule = self.resolve(h)?;
            if permitted.insert(h.key.clone(), rule).is_some() {
                return Err(invalid("duplicate trusted custom handle"));
            }
        }
        let mut imports = BTreeMap::<String, i64>::new();
        let mut graph = None;
        let mut r = Reader::new(bytes);
        while let Some((f, w)) = r.next()? {
            match f {
                7 => once(&mut graph, w.bytes()?)?,
                8 => {
                    let mut a = Reader::new(w.bytes()?);
                    let (mut d, mut v) = (None, None);
                    while let Some((af, aw)) = a.next()? {
                        match af {
                            1 => once(&mut d, aw.text()?.to_owned())?,
                            2 => once(&mut v, aw.integer()?)?,
                            _ => return Err(invalid("custom opset field")),
                        }
                    }
                    if imports
                        .insert(d.unwrap_or_default(), required(v, "opset version")?)
                        .is_some()
                    {
                        return Err(invalid("duplicate custom domain import"));
                    }
                }
                25 => {
                    return Err(invalid(
                        "model-supplied function definitions forbidden by trusted registry",
                    ))
                }
                _ => {}
            }
        }
        let default = *imports
            .get("")
            .ok_or_else(|| invalid("missing default opset"))?;
        if !(13..=17).contains(&default) {
            return Err(invalid("custom default opset not supported"));
        }
        let g = required(graph, "custom graph")?;
        let mut r = Reader::new(g);
        let mut decls = BTreeMap::<String, Signature>::new();
        let mut calls = Vec::new();
        while let Some((f, w)) = r.next()? {
            match f {
                11..=13 => {
                    let (n, s) = decl(w.bytes()?, l)?;
                    if decls.insert(n, s).is_some() {
                        return Err(invalid("duplicate custom model declaration"));
                    }
                }
                1 => {
                    if calls.len() >= l.max_nodes {
                        return Err(invalid("custom node cap"));
                    }
                    calls.push(w.bytes()?);
                }
                _ => {}
            }
        }
        let mut used = BTreeSet::new();
        for b in calls {
            let mut n = Reader::new(b);
            let (mut domain, mut op, mut overload) = (None, None, None);
            let (mut inputs, mut outputs, mut attrs) = (vec![], vec![], false);
            while let Some((f, w)) = n.next()? {
                match f {
                    1 => {
                        if inputs.len() >= l.max_edges {
                            return Err(invalid("custom input edge cap"));
                        }
                        inputs.push(w.text()?);
                    }
                    2 => {
                        if outputs.len() >= l.max_outputs {
                            return Err(invalid("custom output edge cap"));
                        }
                        outputs.push(w.text()?);
                    }
                    4 => once(&mut op, w.text()?)?,
                    5 => attrs = true,
                    7 => once(&mut domain, w.text()?)?,
                    8 => once(&mut overload, w.text()?)?,
                    _ => {}
                }
            }
            let domain = domain.unwrap_or("");
            if domain.is_empty() {
                continue;
            }
            let key = CustomKey {
                domain: domain.to_owned(),
                operator: required(op, "custom operator name")?.to_owned(),
                overload: overload.unwrap_or("").to_owned(),
                version: *imports
                    .get(domain)
                    .ok_or_else(|| invalid("undeclared custom domain"))?,
            };
            let rule = permitted
                .get(&key)
                .ok_or_else(|| invalid("custom invocation lacks exact live caller binding"))?;
            if attrs || inputs.len() != rule.inputs.len() || outputs.len() != rule.outputs.len() {
                return Err(invalid("custom invocation arity/attribute unsupported"));
            }
            for (n, sig) in inputs
                .iter()
                .zip(&rule.inputs)
                .chain(outputs.iter().zip(&rule.outputs))
            {
                if decls.get(*n) != Some(sig) {
                    return Err(invalid(
                        "custom invocation signature mismatch or missing concrete declaration",
                    ));
                }
            }
            used.insert(key);
        }
        if used.is_empty() {
            return crate::import_typed(bytes, l);
        }
        let mut augmented = bytes.to_vec();
        for key in used {
            let rule = permitted[&key];
            let body = encode_function(rule, default)?;
            nested(25, &body, &mut augmented);
            if augmented.len() > l.max_file_bytes {
                return Err(invalid("custom function source augmentation cap"));
            }
        }
        crate::import_typed_functions(&augmented, l)
    }
}
fn encode_function(rule: &Rule, default: i64) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    let k = &rule.handle.key;
    string(1, &k.operator, &mut b);
    string(10, &k.domain, &mut b);
    if !k.overload.is_empty() {
        string(13, &k.overload, &mut b);
    }
    opimport(9, "", default, &mut b);
    for i in &rule.graph.inputs {
        string(4, &i.id, &mut b);
    }
    for o in &rule.graph.outputs {
        string(5, o, &mut b);
    }
    for n in &rule.graph.nodes {
        let mut v = Vec::new();
        for input in &n.inputs {
            string(1, input, &mut v);
        }
        string(2, &n.id, &mut v);
        string(4, onnx_native_op(&n.op)?, &mut v);
        nested(7, &v, &mut b);
    }
    Ok(b)
}
fn decl(b: &[u8], l: &Limits) -> Result<(String, Signature)> {
    let mut r = Reader::new(b);
    let (mut n, mut t) = (None, None);
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut n, w.text()?.to_owned())?,
            2 => once(&mut t, w.bytes()?)?,
            3 => {
                w.text()?;
            }
            _ => return Err(invalid("unsupported custom declaration field")),
        }
    }
    let name = required(n, "custom declaration name")?;
    if !key_name(&name, l, false) {
        return Err(invalid("custom declaration name cap"));
    }
    let mut r = Reader::new(required(t, "custom value type")?);
    let mut tensor = None;
    while let Some((f, w)) = r.next()? {
        if f != 1 {
            return Err(invalid("custom declaration not tensor"));
        }
        once(&mut tensor, w.bytes()?)?;
    }
    let mut r = Reader::new(required(tensor, "tensor shape")?);
    let (mut dtype, mut dims) = (None, None);
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut dtype, crate::typed_proto::dtype(w.integer()?)?)?,
            2 => once(&mut dims, w.bytes()?)?,
            _ => return Err(invalid("unsupported custom tensor type")),
        }
    }
    let mut r = Reader::new(required(dims, "custom fixed shape")?);
    let mut shape = Vec::new();
    while let Some((f, w)) = r.next()? {
        if f != 1 || shape.len() >= l.max_rank {
            return Err(invalid("custom declaration rank cap"));
        }
        let mut a = Reader::new(w.bytes()?);
        let mut size = None;
        while let Some((af, aw)) = a.next()? {
            if af != 1 {
                return Err(invalid("custom declaration requires concrete dimension"));
            }
            once(
                &mut size,
                usize::try_from(aw.integer()?).map_err(|_| invalid("custom dimension overflow"))?,
            )?;
        }
        shape.push(required(size, "dimension size")?);
    }
    let dt = required(dtype, "custom dtype")?;
    tg::native_value_info(shape.clone(), dt, l).map_err(|e| invalid(e.to_string()))?;
    Ok((name, (dt, shape)))
}
