//! Bounded native ONNX tensor/sequence SSA interpreter. Sequences have an
//! explicit element dtype even when empty. Published tensors are immutable
//! Arc-owned values; edits create new sequence containers, not mutations.
use crate::{
    invalid,
    proto::{add_metadata, opset},
    typed::execute_dynamic_tensor_node,
    typed_proto::{self as p, Attr, Dimension, Node},
    wire::*,
    Result,
};
use aixr_typed_graph::{self as tg, DType, Data, Literal};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

#[derive(Debug, Clone)]
pub struct SequenceTensor {
    dtype: DType,
    items: Vec<Arc<Literal>>,
}
impl SequenceTensor {
    pub fn new(dtype: DType, items: Vec<Arc<Literal>>) -> Result<Self> {
        if items.iter().any(|x| x.data.dtype() != dtype) {
            return Err(invalid("sequence element dtype mismatch"));
        }
        Ok(Self { dtype, items })
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn items(&self) -> &[Arc<Literal>] {
        &self.items
    }
}
#[derive(Debug, Clone)]
pub enum SequenceValue {
    Tensor(Arc<Literal>),
    Sequence(SequenceTensor),
}
impl From<Literal> for SequenceValue {
    fn from(v: Literal) -> Self {
        Self::Tensor(Arc::new(v))
    }
}
pub type SequenceSet = BTreeMap<String, SequenceValue>;

#[derive(Debug, Clone)]
pub struct SequenceDeclaration {
    pub name: String,
    pub dtype: DType,
    pub sequence: bool,
    /// None is explicitly unknown rank, not scalar rank.
    pub shape: Option<Vec<Dimension>>,
}
#[derive(Debug, Clone)]
pub struct SequenceLimits {
    pub tensor: tg::Limits,
    pub max_sequence_items: usize,
    /// Cumulative logical sequence element slots, including aliases.
    pub max_total_items: usize,
}
impl Default for SequenceLimits {
    fn default() -> Self {
        Self {
            tensor: tg::Limits::default(),
            max_sequence_items: 4096,
            max_total_items: 65536,
        }
    }
}
#[derive(Debug)]
pub struct SequenceReport {
    pub outputs: SequenceSet,
    pub executed_nodes: usize,
    pub logical_bytes: usize,
    pub sequence_items: usize,
    pub scalar_work: u64,
}
pub struct SequenceModel {
    limits: SequenceLimits,
    opset: i64,
    inputs: Vec<SequenceDeclaration>,
    outputs: Vec<SequenceDeclaration>,
    intermediate: BTreeMap<String, SequenceDeclaration>,
    constants: tg::TensorSet,
    nodes: Vec<Node>,
}

fn type_spec(
    bytes: &[u8],
    l: &tg::Limits,
    allow_sequence: bool,
) -> Result<(bool, DType, Option<Vec<Dimension>>)> {
    let mut r = Reader::new(bytes);
    let mut kind = None;
    while let Some((f, w)) = r.next()? {
        match f {
            1 => {
                let mut tr = Reader::new(w.bytes()?);
                let (mut dt, mut sh) = (None, None);
                while let Some((f, w)) = tr.next()? {
                    match f {
                        1 => once(&mut dt, p::dtype(w.integer()?)?)?,
                        2 => once(&mut sh, p::shape(w.bytes()?, l)?)?,
                        _ => return Err(invalid("unsupported sequence tensor type field")),
                    }
                }
                once(&mut kind, (false, required(dt, "tensor dtype")?, sh))?;
            }
            4 if allow_sequence => {
                let mut sr = Reader::new(w.bytes()?);
                let mut elem = None;
                while let Some((f, w)) = sr.next()? {
                    if f != 1 {
                        return Err(invalid("unsupported Sequence field"));
                    }
                    once(&mut elem, type_spec(w.bytes()?, l, false)?)?;
                }
                let (_, dt, sh) = required(elem, "sequence element type")?;
                once(&mut kind, (true, dt, sh))?;
            }
            6 => {
                w.text()?;
            }
            _ => return Err(invalid("unsupported dynamic value type")),
        }
    }
    required(kind, "tensor or sequence declaration")
}
fn declaration(bytes: &[u8], l: &tg::Limits) -> Result<SequenceDeclaration> {
    let mut r = Reader::new(bytes);
    let (mut name, mut kind) = (None, None);
    let mut keys = BTreeSet::new();
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut name, p::id(w, l)?)?,
            2 => once(&mut kind, type_spec(w.bytes()?, l, true)?)?,
            3 => {
                w.text()?;
            }
            4 => add_metadata(&mut keys, w)?,
            _ => return Err(invalid("unsupported sequence ValueInfo field")),
        }
    }
    let (sequence, dtype, shape) = required(kind, "declaration type")?;
    Ok(SequenceDeclaration {
        name: required(name, "declaration name")?,
        sequence,
        dtype,
        shape,
    })
}
pub fn import_sequence(bytes: &[u8], limits: &SequenceLimits) -> Result<SequenceModel> {
    let l = &limits.tensor;
    if bytes.len() > l.max_file_bytes
        || limits.max_sequence_items == 0
        || limits.max_total_items < limits.max_sequence_items
    {
        return Err(invalid("sequence import limits"));
    }
    let mut r = Reader::new(bytes);
    let (mut ir, mut vers, mut body) = (None, None, None);
    let mut keys = BTreeSet::new();
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut ir, w.integer()?)?,
            2 | 3 | 4 | 6 => {
                w.text()?;
            }
            5 => {
                w.integer()?;
            }
            7 => once(&mut body, w.bytes()?)?,
            8 => once(&mut vers, opset(w.bytes()?)?)?,
            14 => add_metadata(&mut keys, w)?,
            _ => return Err(invalid("unsupported sequence ModelProto field")),
        }
    }
    let version = required(vers, "opset")?;
    if !(7..=10).contains(&required(ir, "IR version")?) || !(13..=17).contains(&version) {
        return Err(invalid("sequence profile requires IR7..10 opset13..17"));
    }
    let mut g = SequenceModel {
        limits: limits.clone(),
        opset: version,
        inputs: vec![],
        outputs: vec![],
        intermediate: BTreeMap::new(),
        constants: tg::TensorSet::new(),
        nodes: vec![],
    };
    let mut r = Reader::new(required(body, "graph")?);
    let (mut edges, mut charge) = (0usize, 0usize);
    let mut keys = BTreeSet::new();
    while let Some((f, w)) = r.next()? {
        match f {
            1 => {
                let n = p::node(w.bytes()?, l, 0)?;
                edges = checked_add(edges, checked_add(n.inputs.len(), n.outputs.len())?)?;
                if edges > l.max_edges {
                    return Err(invalid("sequence graph edge cap"));
                }
                if n.attrs.values().any(|x| matches!(x, Attr::Graph(_))) {
                    return Err(invalid("sequence nested regions unsupported"));
                }
                push(&mut g.nodes, n, l.max_nodes)?;
            }
            2 | 10 => {
                w.text()?;
            }
            5 => {
                let (id, value) = p::tensor(w.bytes()?, l)?;
                charge = checked_add(charge, extent(&value, l)?)?;
                if charge > l.max_logical_bytes
                    || g.constants.len() >= l.max_inputs
                    || g.constants.insert(id, value).is_some()
                {
                    return Err(invalid("sequence initializer cap/duplicate"));
                }
            }
            11 => push(&mut g.inputs, declaration(w.bytes()?, l)?, l.max_inputs)?,
            12 => push(&mut g.outputs, declaration(w.bytes()?, l)?, l.max_outputs)?,
            13 => {
                let d = declaration(w.bytes()?, l)?;
                if g.intermediate.len() >= l.max_nodes
                    || g.intermediate.insert(d.name.clone(), d).is_some()
                {
                    return Err(invalid("sequence intermediate cap/duplicate"));
                }
            }
            16 => add_metadata(&mut keys, w)?,
            _ => return Err(invalid("unsupported sequence GraphProto field")),
        }
    }
    let mut defined: BTreeSet<_> = g.constants.keys().cloned().collect();
    for d in &g.inputs {
        if !defined.insert(d.name.clone()) {
            return Err(invalid("duplicate sequence input"));
        }
    }
    if checked_add(g.constants.len(), g.inputs.len())? > l.max_inputs {
        return Err(invalid("sequence aggregate input cap"));
    }
    for n in &g.nodes {
        if n.inputs
            .iter()
            .filter(|x| !x.is_empty())
            .any(|x| !defined.contains(x))
        {
            return Err(invalid("non-topological sequence input"));
        }
        for out in n.outputs.iter().filter(|x| !x.is_empty()) {
            if !defined.insert(out.clone()) {
                return Err(invalid("sequence duplicate SSA output"));
            }
        }
    }
    let mut seen = BTreeSet::new();
    if g.outputs.is_empty()
        || g.outputs
            .iter()
            .any(|x| !defined.contains(&x.name) || !seen.insert(x.name.clone()))
        || g.intermediate.keys().any(|x| !defined.contains(x))
    {
        return Err(invalid("sequence graph output declarations"));
    }
    Ok(g)
}
fn checked_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| invalid("sequence size overflow"))
}
fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("sequence size overflow"))
}
fn product(x: &[usize]) -> Result<usize> {
    x.iter().try_fold(1usize, |a, &b| checked_mul(a, b))
}
fn extent(v: &Literal, l: &tg::Limits) -> Result<usize> {
    if v.shape.iter().any(|&dim| dim > l.max_elements) {
        return Err(invalid("sequence per-axis dimension cap"));
    }
    let info = tg::native_value_info(v.shape.clone(), v.data.dtype(), l)
        .map_err(|e| invalid(e.to_string()))?;
    if info.elements != v.data.len() {
        return Err(invalid("sequence invalid tensor payload"));
    }
    Ok(info.logical_bytes)
}
fn tensor(v: &SequenceValue) -> Result<&Arc<Literal>> {
    match v {
        SequenceValue::Tensor(v) => Ok(v),
        _ => Err(invalid("expected tensor, found sequence")),
    }
}
fn seq(v: &SequenceValue) -> Result<&SequenceTensor> {
    match v {
        SequenceValue::Sequence(v) => Ok(v),
        _ => Err(invalid("expected sequence, found tensor")),
    }
}
fn ints(v: &Literal) -> Result<Vec<i64>> {
    match &v.data {
        Data::I32(x) => Ok(x.iter().map(|&x| i64::from(x)).collect()),
        Data::I64(x) => Ok(x.clone()),
        _ => Err(invalid("sequence index must I32/I64")),
    }
}
fn scalar(v: &Literal) -> Result<i64> {
    if !v.shape.is_empty() {
        return Err(invalid("index must be scalar"));
    }
    let x = ints(v)?;
    if x.len() != 1 {
        return Err(invalid("scalar index payload"));
    }
    Ok(x[0])
}
fn normalize(i: i64, n: usize, insert: bool) -> Result<usize> {
    let len = i64::try_from(n).map_err(|_| invalid("sequence length overflow"))?;
    let index = if i < 0 {
        i.checked_add(len)
            .ok_or_else(|| invalid("index overflow"))?
    } else {
        i
    };
    let index = usize::try_from(index).map_err(|_| invalid("index below sequence range"))?;
    if index > n || (!insert && index == n) {
        return Err(invalid("index above sequence range"));
    }
    Ok(index)
}
fn int_attr(n: &Node, k: &str, default: i64) -> Result<i64> {
    match n.attrs.get(k) {
        None => Ok(default),
        Some(Attr::Int(x)) => Ok(*x),
        _ => Err(invalid("sequence integer attribute")),
    }
}
fn attrs(n: &Node, allowed: &[&str]) -> Result<()> {
    if n.attrs.keys().any(|x| !allowed.contains(&x.as_str())) {
        Err(invalid("unknown sequence attribute"))
    } else {
        Ok(())
    }
}
fn arity(n: &Node, min: usize, max: usize) -> Result<()> {
    if n.inputs.len() < min
        || n.inputs.len() > max
        || n.outputs.len() != 1
        || n.outputs[0].is_empty()
        || n.inputs[..min].iter().any(|x| x.is_empty())
    {
        return Err(invalid("sequence arity"));
    }
    Ok(())
}
fn shape_check(
    d: &SequenceDeclaration,
    value: &SequenceValue,
    bindings: &mut BTreeMap<String, usize>,
) -> Result<()> {
    let check = |v: &Literal, b: &mut BTreeMap<String, usize>| -> Result<()> {
        if v.data.dtype() != d.dtype {
            return Err(invalid("sequence declared dtype mismatch"));
        }
        if let Some(shape) = &d.shape {
            if shape.len() != v.shape.len() {
                return Err(invalid("sequence declared rank mismatch"));
            }
            for (dim, &actual) in shape.iter().zip(&v.shape) {
                match dim {
                    Dimension::Fixed(x) if *x != actual => {
                        return Err(invalid("sequence fixed dimension mismatch"))
                    }
                    Dimension::Symbol(s)
                        if b.insert(s.clone(), actual).is_some_and(|old| old != actual) =>
                    {
                        return Err(invalid("sequence symbolic dimension mismatch"))
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    };
    match value {
        SequenceValue::Tensor(v) if !d.sequence => check(v, bindings),
        SequenceValue::Sequence(v) if d.sequence && v.dtype == d.dtype => {
            // Sequence member symbolic sizes are per element; ragged members may differ.
            for item in &v.items {
                check(item, &mut bindings.clone())?
            }
            Ok(())
        }
        _ => Err(invalid("sequence declaration kind/dtype mismatch")),
    }
}
struct Budget<'a> {
    l: &'a SequenceLimits,
    bytes: usize,
    items: usize,
    work: u64,
}
impl Budget<'_> {
    fn value(&mut self, v: &SequenceValue) -> Result<()> {
        match v {
            SequenceValue::Tensor(x) => {
                self.bytes = checked_add(self.bytes, extent(x, &self.l.tensor)?)?;
            }
            SequenceValue::Sequence(x) => {
                if x.items.len() > self.l.max_sequence_items {
                    return Err(invalid("sequence item cap"));
                }
                self.items = checked_add(self.items, x.items.len())?;
                if self.items > self.l.max_total_items {
                    return Err(invalid("aggregate sequence item cap"));
                }
                for member in &x.items {
                    if x.dtype != member.data.dtype() {
                        return Err(invalid("sequence member dtype mismatch"));
                    }
                    self.bytes = checked_add(self.bytes, extent(member, &self.l.tensor)?)?;
                }
            }
        }
        if self.bytes > self.l.tensor.max_logical_bytes {
            return Err(invalid("sequence aggregate logical bytes cap"));
        }
        Ok(())
    }
    fn work(&mut self, w: u64) -> Result<()> {
        self.work = self
            .work
            .checked_add(w)
            .ok_or_else(|| invalid("sequence work overflow"))?;
        if self.work > self.l.tensor.max_scalar_work {
            return Err(invalid("sequence work cap"));
        }
        Ok(())
    }
}
fn split_payload(
    data: &Data,
    outer: usize,
    axis: usize,
    inner: usize,
    start: usize,
    width: usize,
) -> Result<Data> {
    let stride = checked_mul(axis, inner)?;
    let width = checked_mul(width, inner)?;
    let offset = checked_mul(start, inner)?;
    macro_rules! copy {
        ($v:ident,$variant:ident) => {{
            let mut out = Vec::with_capacity(checked_mul(outer, width)?);
            for i in 0..outer {
                let lo = checked_add(checked_mul(i, stride)?, offset)?;
                let hi = checked_add(lo, width)?;
                out.extend_from_slice(
                    $v.get(lo..hi)
                        .ok_or_else(|| invalid("split payload bounds"))?,
                );
            }
            Data::$variant(out)
        }};
    }
    Ok(match data {
        Data::F32(v) => copy!(v, F32),
        Data::F64(v) => copy!(v, F64),
        Data::I32(v) => copy!(v, I32),
        Data::I64(v) => copy!(v, I64),
        Data::U8(v) => copy!(v, U8),
        Data::Bool(v) => copy!(v, Bool),
    })
}
fn concatenate(s: &SequenceTensor, axis: i64, new_axis: bool, l: &tg::Limits) -> Result<Literal> {
    let first = s
        .items
        .first()
        .ok_or_else(|| invalid("concat empty sequence"))?;
    let mut shape = first.shape.clone();
    let rank = checked_add(shape.len(), usize::from(new_axis))?;
    let a = normalize(axis, rank, false)?;
    if new_axis {
        shape.insert(a, 1)
    }
    let mut dims = Vec::with_capacity(s.items.len());
    for member in &s.items {
        let mut sh = member.shape.clone();
        if new_axis {
            if sh.len() + 1 != rank {
                return Err(invalid("stack rank mismatch"));
            }
            sh.insert(a, 1);
        }
        if sh.len() != rank
            || sh
                .iter()
                .zip(&shape)
                .enumerate()
                .any(|(i, (x, y))| i != a && x != y)
        {
            return Err(invalid("concat member shape mismatch"));
        }
        dims.push(sh[a]);
    }
    shape[a] = dims.iter().try_fold(0usize, |a, &b| checked_add(a, b))?;
    let info =
        tg::native_value_info(shape.clone(), s.dtype, l).map_err(|e| invalid(e.to_string()))?;
    let outer = product(&shape[..a])?;
    let inner = product(&shape[a + 1..])?;
    macro_rules! concat {
        ($variant:ident) => {{
            let mut out = Vec::with_capacity(info.elements);
            if info.elements != 0 {
                for i in 0..outer {
                    for (member, &dim) in s.items.iter().zip(&dims) {
                        let Data::$variant(v) = &member.data else {
                            return Err(invalid("concat dtype mismatch"));
                        };
                        let len = checked_mul(dim, inner)?;
                        let lo = checked_mul(i, len)?;
                        out.extend_from_slice(
                            v.get(lo..checked_add(lo, len)?)
                                .ok_or_else(|| invalid("concat payload bounds"))?,
                        );
                    }
                }
            }
            Data::$variant(out)
        }};
    }
    let data = match s.dtype {
        DType::F32 => concat!(F32),
        DType::F64 => concat!(F64),
        DType::I32 => concat!(I32),
        DType::I64 => concat!(I64),
        DType::U8 => concat!(U8),
        DType::Bool => concat!(Bool),
    };
    Ok(Literal { shape, data })
}
impl SequenceModel {
    pub fn inputs(&self) -> &[SequenceDeclaration] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[SequenceDeclaration] {
        &self.outputs
    }
    pub fn run(&self, external: &SequenceSet) -> Result<SequenceReport> {
        if external.len() != self.inputs.len() {
            return Err(invalid("sequence external input count"));
        }
        let mut budget = Budget {
            l: &self.limits,
            bytes: 0,
            items: 0,
            work: 0,
        };
        let mut bindings = BTreeMap::new();
        let mut values = SequenceSet::new();
        for d in &self.inputs {
            let v = external
                .get(&d.name)
                .ok_or_else(|| invalid("missing sequence external input"))?;
            budget.value(v)?;
            shape_check(d, v, &mut bindings)?;
            values.insert(d.name.clone(), v.clone());
        }
        for (id, lit) in &self.constants {
            let v = SequenceValue::from(lit.clone());
            budget.value(&v)?;
            values.insert(id.clone(), v);
        }
        for (id, value) in &values {
            if let Some(decl) = self.intermediate.get(id) {
                shape_check(decl, value, &mut bindings)?;
            }
        }
        for node in &self.nodes {
            let get = |i: usize| -> Result<Option<&SequenceValue>> {
                node.inputs
                    .get(i)
                    .filter(|s| !s.is_empty())
                    .map(|s| {
                        values
                            .get(s)
                            .ok_or_else(|| invalid("undefined sequence operand"))
                    })
                    .transpose()
            };
            let required = |i: usize| -> Result<&SequenceValue> {
                get(i)?.ok_or_else(|| invalid("missing sequence operand"))
            };
            let pos = |i: usize| -> Result<Option<i64>> {
                get(i)?.map(|v| scalar(tensor(v)?)).transpose()
            };
            let seq_cap = |n: usize| -> Result<()> {
                if n > self.limits.max_sequence_items
                    || checked_add(budget.items, n)? > self.limits.max_total_items
                {
                    return Err(invalid("sequence prospective item limit"));
                }
                Ok(())
            };
            let remaining_bytes = self
                .limits
                .tensor
                .max_logical_bytes
                .saturating_sub(budget.bytes);
            let mut local_limits = self.limits.tensor.clone();
            local_limits.max_logical_bytes = remaining_bytes;
            local_limits.max_scalar_work = local_limits.max_scalar_work.saturating_sub(budget.work);
            let v = match node.op.as_str() {
                "SequenceEmpty" => {
                    arity(node, 0, 0)?;
                    attrs(node, &["dtype"])?;
                    SequenceValue::Sequence(SequenceTensor::new(
                        p::dtype(int_attr(node, "dtype", 1)?)?,
                        vec![],
                    )?)
                }
                "SequenceConstruct" => {
                    arity(node, 1, self.limits.max_sequence_items)?;
                    attrs(node, &[])?;
                    seq_cap(node.inputs.len())?;
                    let dtype = tensor(required(0)?)?.data.dtype();
                    let items = (0..node.inputs.len())
                        .map(|i| Ok(tensor(required(i)?)?.clone()))
                        .collect::<Result<_>>()?;
                    SequenceValue::Sequence(SequenceTensor::new(dtype, items)?)
                }
                "SequenceLength" => {
                    arity(node, 1, 1)?;
                    attrs(node, &[])?;
                    let n = seq(required(0)?)?.items.len();
                    Literal {
                        shape: vec![],
                        data: Data::I64(vec![
                            i64::try_from(n).map_err(|_| invalid("length overflow"))?
                        ]),
                    }
                    .into()
                }
                "SequenceAt" => {
                    arity(node, 2, 2)?;
                    attrs(node, &[])?;
                    let s = seq(required(0)?)?;
                    SequenceValue::Tensor(
                        s.items[normalize(scalar(tensor(required(1)?)?)?, s.items.len(), false)?]
                            .clone(),
                    )
                }
                "SequenceInsert" => {
                    arity(node, 2, 3)?;
                    attrs(node, &[])?;
                    let s = seq(required(0)?)?;
                    let v = tensor(required(1)?)?;
                    seq_cap(checked_add(s.items.len(), 1)?)?;
                    if v.data.dtype() != s.dtype {
                        return Err(invalid("insert dtype mismatch"));
                    }
                    let at = pos(2)?
                        .map(|p| normalize(p, s.items.len(), true))
                        .transpose()?
                        .unwrap_or(s.items.len());
                    let mut items = s.items.clone();
                    items.insert(at, v.clone());
                    SequenceValue::Sequence(SequenceTensor::new(s.dtype, items)?)
                }
                "SequenceErase" => {
                    arity(node, 1, 2)?;
                    attrs(node, &[])?;
                    let s = seq(required(0)?)?;
                    let at = normalize(pos(1)?.unwrap_or(-1), s.items.len(), false)?;
                    seq_cap(s.items.len() - 1)?;
                    let mut items = s.items.clone();
                    items.remove(at);
                    SequenceValue::Sequence(SequenceTensor::new(s.dtype, items)?)
                }
                "SplitToSequence" => {
                    arity(node, 1, 2)?;
                    attrs(node, &["axis", "keepdims"])?;
                    let x = tensor(required(0)?)?;
                    let axis = normalize(int_attr(node, "axis", 0)?, x.shape.len(), false)?;
                    let dim = x.shape[axis];
                    let keep = int_attr(node, "keepdims", 1)?;
                    if !(0..=1).contains(&keep) {
                        return Err(invalid("SplitToSequence keepdims"));
                    }
                    let split = get(1)?.map(tensor).transpose()?;
                    let sizes = if let Some(s) = split {
                        if s.shape.is_empty() {
                            let chunk = usize::try_from(scalar(s)?)
                                .map_err(|_| invalid("negative split chunk"))?;
                            if chunk == 0 {
                                return Err(invalid("zero split chunk"));
                            }
                            let n = dim.div_ceil(chunk);
                            seq_cap(n)?;
                            (0..n)
                                .map(|i| {
                                    if i + 1 == n && dim % chunk != 0 {
                                        dim % chunk
                                    } else {
                                        chunk
                                    }
                                })
                                .collect()
                        } else {
                            if s.shape.len() != 1 {
                                return Err(invalid("split sizes rank"));
                            }
                            seq_cap(s.data.len())?;
                            let sizes = ints(s)?
                                .into_iter()
                                .map(|v| {
                                    usize::try_from(v).map_err(|_| invalid("negative split length"))
                                })
                                .collect::<Result<Vec<_>>>()?;
                            if sizes.iter().try_fold(0usize, |a, &b| checked_add(a, b))? != dim {
                                return Err(invalid("split sizes sum mismatch"));
                            }
                            sizes
                        }
                    } else {
                        seq_cap(dim)?;
                        vec![1; dim]
                    };
                    if extent(x, &self.limits.tensor)? > remaining_bytes {
                        return Err(invalid("split output byte cap"));
                    }
                    budget.work(
                        (x.data.len() as u64)
                            .checked_add(sizes.len() as u64)
                            .ok_or_else(|| invalid("split work overflow"))?,
                    )?;
                    let outer = product(&x.shape[..axis])?;
                    let inner = product(&x.shape[axis + 1..])?;
                    let mut start = 0;
                    let mut items = Vec::with_capacity(sizes.len());
                    for width in sizes {
                        let mut shape = x.shape.clone();
                        if split.is_none() && keep == 0 {
                            shape.remove(axis);
                        } else {
                            shape[axis] = width;
                        }
                        let data = split_payload(
                            &x.data,
                            if width == 0 || inner == 0 { 0 } else { outer },
                            dim,
                            inner,
                            start,
                            width,
                        )?;
                        start = checked_add(start, width)?;
                        items.push(Arc::new(Literal { shape, data }));
                    }
                    SequenceValue::Sequence(SequenceTensor::new(x.data.dtype(), items)?)
                }
                "ConcatFromSequence" => {
                    arity(node, 1, 1)?;
                    attrs(node, &["axis", "new_axis"])?;
                    let s = seq(required(0)?)?;
                    if !node.attrs.contains_key("axis") {
                        return Err(invalid("concat axis required"));
                    }
                    let new = int_attr(node, "new_axis", 0)?;
                    if !(0..=1).contains(&new) {
                        return Err(invalid("concat new_axis"));
                    }
                    let count = s
                        .items
                        .iter()
                        .try_fold(0usize, |a, v| checked_add(a, v.data.len()))?;
                    if checked_mul(count, s.dtype.bytes())? > remaining_bytes {
                        return Err(invalid("concat output byte cap"));
                    }
                    budget.work(checked_add(count, s.items.len())? as u64)?;
                    concatenate(s, int_attr(node, "axis", 0)?, new == 1, &local_limits)?.into()
                }
                "Identity" if matches!(required(0)?, SequenceValue::Sequence(_)) => {
                    arity(node, 1, 1)?;
                    attrs(node, &[])?;
                    required(0)?.clone()
                }
                _ => {
                    let mut inputs = tg::TensorSet::new();
                    for name in node.inputs.iter().filter(|x| !x.is_empty()) {
                        inputs.insert(name.clone(), tensor(&values[name])?.as_ref().clone());
                    }
                    // Existing lowering validates all tensor shapes and metadata.
                    // Cumulative logical admission includes the tensor region's
                    // scratch accounting, not just its final output.
                    let r = execute_dynamic_tensor_node(node, self.opset, &inputs, &local_limits)?;
                    budget.work(r.validated_scalar_work)?;
                    budget.bytes = checked_add(budget.bytes, r.validated_logical_bytes)?;
                    for (id, v) in r.outputs {
                        let value = SequenceValue::from(v);
                        if let Some(d) = self.intermediate.get(&id) {
                            shape_check(d, &value, &mut bindings)?
                        }
                        values.insert(id, value);
                    }
                    continue;
                }
            };
            budget.work(match &v {
                SequenceValue::Tensor(_) => 1,
                SequenceValue::Sequence(s) => 1 + s.items.len() as u64,
            })?;
            budget.value(&v)?;
            if let Some(d) = self.intermediate.get(&node.output) {
                shape_check(d, &v, &mut bindings)?
            }
            values.insert(node.output.clone(), v);
        }
        let mut outputs = SequenceSet::new();
        for d in &self.outputs {
            let v = values
                .remove(&d.name)
                .ok_or_else(|| invalid("missing sequence result"))?;
            shape_check(d, &v, &mut bindings)?;
            outputs.insert(d.name.clone(), v);
        }
        Ok(SequenceReport {
            outputs,
            executed_nodes: self.nodes.len(),
            logical_bytes: budget.bytes,
            sequence_items: budget.items,
            scalar_work: budget.work,
        })
    }
}
