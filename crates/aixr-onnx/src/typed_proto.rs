//! Strict separate six-dtype symbolic ONNX profile. Parsing only supported
//! protobuf fields bounds input before allocation. The existing static
//! floating importer is unchanged and remains a different API.
use crate::{
    invalid,
    proto::{add_metadata, opset},
    wire::*,
    Result,
};
use aixr_typed_graph::{DType, Data, FloatScalar, Limits, Literal};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dimension {
    Fixed(usize),
    Symbol(String),
    Unknown,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declaration {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<Dimension>,
}
#[derive(Debug, Clone)]
pub(crate) enum Attr {
    Int(i64),
    Ints(Vec<i64>),
    String(String),
    Strings(Vec<String>),
    Float(f32),
    Floats(Vec<f32>),
    Graph(Box<Model>),
}
#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub op: String,
    pub inputs: Vec<String>,
    pub output: String,
    pub outputs: Vec<String>,
    pub attrs: BTreeMap<String, Attr>,
}
#[derive(Debug, Clone, Default)]
pub(crate) struct Model {
    pub opset: i64,
    pub inputs: Vec<Declaration>,
    pub outputs: Vec<Declaration>,
    pub intermediates: Vec<Declaration>,
    pub constants: BTreeMap<String, Literal>,
    pub nodes: Vec<Node>,
}
fn unexpected(field: u32, name: &str) -> crate::ImportError {
    invalid(format!("unsupported typed {name} field {field}"))
}
pub(crate) fn id(w: Wire<'_>, l: &Limits) -> Result<String> {
    let s = w.text()?;
    if s.is_empty() || s.len() > l.max_id_bytes || s.contains('\0') {
        return Err(invalid("typed ONNX invalid value or symbol name"));
    }
    Ok(s.to_owned())
}
pub(crate) fn dtype(n: i64) -> Result<DType> {
    Ok(match n {
        1 => DType::F32,
        11 => DType::F64,
        6 => DType::I32,
        7 => DType::I64,
        2 => DType::U8,
        9 => DType::Bool,
        _ => return Err(invalid(format!("unsupported typed ONNX dtype {n}"))),
    })
}
fn axis_count(d: i64, l: &Limits) -> Result<usize> {
    let n = usize::try_from(d).map_err(|_| invalid("negative/overflow ONNX dimension"))?;
    if n > l.max_elements {
        return Err(invalid("ONNX per-axis limit"));
    }
    Ok(n)
}
fn dim(bytes: &[u8], l: &Limits) -> Result<Dimension> {
    let mut r = Reader::new(bytes);
    let mut value = None;
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut value, Dimension::Fixed(axis_count(w.integer()?, l)?))?,
            2 => once(&mut value, Dimension::Symbol(id(w, l)?))?,
            3 => {
                w.text()?;
            }
            _ => return Err(unexpected(f, "Dimension")),
        }
    }
    Ok(value.unwrap_or(Dimension::Unknown))
}
pub(crate) fn shape(bytes: &[u8], l: &Limits) -> Result<Vec<Dimension>> {
    let mut r = Reader::new(bytes);
    let mut dims = Vec::new();
    while let Some((f, w)) = r.next()? {
        if f != 1 {
            return Err(unexpected(f, "TensorShapeProto"));
        }
        push(&mut dims, dim(w.bytes()?, l)?, l.max_rank)?;
    }
    Ok(dims)
}
fn spec(bytes: &[u8], l: &Limits) -> Result<(DType, Vec<Dimension>)> {
    let mut r = Reader::new(bytes);
    let mut out = None;
    while let Some((f, w)) = r.next()? {
        match f {
            1 => {
                let mut body = Reader::new(w.bytes()?);
                let (mut dt, mut dims) = (None, None);
                while let Some((f, w)) = body.next()? {
                    match f {
                        1 => once(&mut dt, dtype(w.integer()?)?)?,
                        2 => once(&mut dims, shape(w.bytes()?, l)?)?,
                        _ => return Err(unexpected(f, "TypeProto.Tensor")),
                    }
                }
                once(
                    &mut out,
                    (
                        required(dt, "element dtype")?,
                        required(dims, "known rank shape")?,
                    ),
                )?;
            }
            6 => {
                w.text()?;
            }
            _ => return Err(unexpected(f, "TypeProto")),
        }
    }
    required(out, "typed tensor_type")
}
fn value(bytes: &[u8], l: &Limits) -> Result<Declaration> {
    let mut r = Reader::new(bytes);
    let (mut name, mut data) = (None, None);
    let mut keys = BTreeSet::new();
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut name, id(w, l)?)?,
            2 => once(&mut data, spec(w.bytes()?, l)?)?,
            3 => {
                w.text()?;
            }
            4 => add_metadata(&mut keys, w)?,
            _ => return Err(unexpected(f, "ValueInfo")),
        }
    }
    let (dtype, shape) = required(data, "value declaration")?;
    Ok(Declaration {
        name: required(name, "value name")?,
        dtype,
        shape,
    })
}
pub(crate) fn tensor(bytes: &[u8], l: &Limits) -> Result<(String, Literal)> {
    let mut r = Reader::new(bytes);
    let (mut name, mut dtype_code, mut raw, mut location) = (None, None, None, None);
    let mut dims = Vec::new();
    let (mut fs32, mut fs64, mut ints32, mut ints64) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut storage = BTreeSet::new();
    let mut keys = BTreeSet::new();
    // Every packed payload is bounded by graph bytes and maximum element
    // count. Monitor total claims separately in graph parsing.
    while let Some((f, w)) = r.next()? {
        match f {
            1 => w.ints(&mut dims, l.max_rank)?,
            2 => once(&mut dtype_code, dtype(w.integer()?)?)?,
            4 => {
                storage.insert(f);
                w.floats(&mut fs32, 4, l.max_elements)?;
            }
            5 => {
                storage.insert(f);
                w.ints(&mut ints32, l.max_elements)?;
            }
            7 => {
                storage.insert(f);
                w.ints(&mut ints64, l.max_elements)?;
            }
            8 => once(&mut name, id(w, l)?)?,
            9 => {
                storage.insert(f);
                once(&mut raw, w.bytes()?)?;
            }
            10 => {
                storage.insert(f);
                w.floats(&mut fs64, 8, l.max_elements)?;
            }
            12 => {
                w.text()?;
            }
            14 => once(&mut location, w.integer()?)?,
            16 => add_metadata(&mut keys, w)?,
            _ => return Err(unexpected(f, "TensorProto")),
        }
    }
    if location.unwrap_or(0) != 0 || storage.len() > 1 {
        return Err(invalid("external or multiple initializer storage"));
    }
    let dt = required(dtype_code, "initializer dtype")?;
    let shape = dims
        .into_iter()
        .map(|d| axis_count(d, l))
        .collect::<Result<Vec<_>>>()?;
    let meta = aixr_typed_graph::native_value_info(shape.clone(), dt, l)
        .map_err(|e| invalid(e.to_string()))?;
    if meta.logical_bytes > l.max_logical_bytes {
        return Err(invalid("initializer logical byte limit"));
    }
    let count = meta.elements;
    if let Some(raw) = raw {
        if raw.len() != meta.logical_bytes {
            return Err(invalid("raw initializer bytes/shape mismatch"));
        }
        match dt {
            DType::F32 => {
                fs32 = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| f64::from(f32::from_le_bytes(*x)))
                    .collect();
            }
            DType::F64 => {
                fs64 = raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|x| f64::from_le_bytes(*x))
                    .collect();
            }
            DType::I64 => {
                ints64 = raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|x| i64::from_le_bytes(*x))
                    .collect();
            }
            DType::I32 => {
                ints32 = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| i64::from(i32::from_le_bytes(*x)))
                    .collect();
            }
            DType::U8 | DType::Bool => {
                ints32 = raw.iter().map(|x| i64::from(*x)).collect();
            }
        }
    }
    let legal = match dt {
        DType::F32 => 4,
        DType::F64 => 10,
        DType::I64 => 7,
        _ => 5,
    };
    if storage.first().is_some_and(|f| *f != legal && *f != 9) {
        return Err(invalid("typed initializer storage field/dtype mismatch"));
    }
    let data = match dt {
        DType::F32 => Data::F32(fs32.into_iter().map(FloatScalar::from_value).collect()),
        DType::F64 => Data::F64(fs64.into_iter().map(FloatScalar::from_value).collect()),
        DType::I64 => Data::I64(ints64),
        DType::I32 => Data::I32(
            ints32
                .into_iter()
                .map(|v| i32::try_from(v).map_err(|_| invalid("I32 initializer out of range")))
                .collect::<Result<Vec<_>>>()?,
        ),
        DType::U8 => Data::U8(
            ints32
                .into_iter()
                .map(|v| u8::try_from(v).map_err(|_| invalid("U8 initializer out of range")))
                .collect::<Result<Vec<_>>>()?,
        ),
        DType::Bool => Data::Bool(
            ints32
                .into_iter()
                .map(|v| match v {
                    0 => Ok(false),
                    1 => Ok(true),
                    _ => Err(invalid("noncanonical BOOL initializer")),
                })
                .collect::<Result<Vec<_>>>()?,
        ),
    };
    if data.len() != count {
        return Err(invalid("typed initializer count mismatch"));
    }
    Ok((required(name, "initializer name")?, Literal { shape, data }))
}
fn attr(bytes: &[u8], l: &Limits, depth: usize) -> Result<(String, Attr)> {
    let mut r = Reader::new(bytes);
    let (mut name, mut ty, mut int, mut region) = (None, None, None, None);
    let mut ints = Vec::new();
    let mut string = None;
    let mut strings = Vec::new();
    let mut float = None;
    let mut floats = Vec::new();
    let mut floats_seen = false;
    let mut seen = false;
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut name, id(w, l)?)?,
            2 => match w {
                Wire::F32(bits) => once(&mut float, f32::from_le_bytes(bits))?,
                _ => return Err(invalid("FLOAT attribute requires fixed32")),
            },
            3 => once(&mut int, w.integer()?)?,
            4 => {
                let value = w.text()?;
                if value.len() > l.max_id_bytes || value.contains('\0') {
                    return Err(invalid("invalid string attribute"));
                }
                once(&mut string, value.to_owned())?;
            }
            6 => once(&mut region, Box::new(graph(w.bytes()?, l, depth + 1)?))?,
            7 => {
                floats_seen = true;
                w.floats(&mut floats, 4, l.max_rank)?;
            }
            8 => {
                seen = true;
                w.ints(&mut ints, l.max_rank)?;
            }
            9 => {
                let value = w.text()?;
                if value.len() > l.max_id_bytes || value.contains('\0') {
                    return Err(invalid("invalid string-list attribute"));
                }
                push(&mut strings, value.to_owned(), l.max_rank)?;
            }
            13 => {
                w.text()?;
            }
            20 => once(&mut ty, w.integer()?)?,
            _ => return Err(unexpected(f, "AttributeProto")),
        }
    }
    let kind = required(ty, "attribute type")?;
    if kind != 8 && !strings.is_empty() {
        return Err(invalid("unexpected string-list attribute payload"));
    }
    if kind != 6 && floats_seen {
        return Err(invalid("unexpected float-list attribute payload"));
    }
    let val = match kind {
        6 if int.is_none() && !seen && region.is_none() && string.is_none() && float.is_none() => {
            Attr::Floats(floats.into_iter().map(|x| x as f32).collect())
        }
        8 if int.is_none() && !seen && region.is_none() && string.is_none() && float.is_none() => {
            Attr::Strings(strings)
        }
        2 if !seen && region.is_none() && string.is_none() && float.is_none() => {
            Attr::Int(required(int, "INT attribute")?)
        }
        7 if int.is_none() && region.is_none() && string.is_none() && float.is_none() => {
            Attr::Ints(ints)
        }
        5 if int.is_none() && !seen && string.is_none() && float.is_none() => {
            Attr::Graph(required(region, "GRAPH attribute")?)
        }
        3 if int.is_none() && !seen && region.is_none() && float.is_none() => {
            Attr::String(required(string, "STRING attribute")?)
        }
        1 if int.is_none() && !seen && region.is_none() && string.is_none() => {
            Attr::Float(required(float, "FLOAT attribute")?)
        }
        _ => return Err(invalid("unsupported typed attribute kind")),
    };
    Ok((required(name, "attribute name")?, val))
}
pub(crate) fn node(bytes: &[u8], l: &Limits, depth: usize) -> Result<Node> {
    let mut r = Reader::new(bytes);
    let (mut op, mut domain, mut overload) = (None, None, None);
    let mut outputs = Vec::new();
    let mut inputs = Vec::new();
    let mut attrs = BTreeMap::new();
    let mut keys = BTreeSet::new();
    while let Some((f, w)) = r.next()? {
        match f {
            1 => {
                let s = w.text()?;
                if s.len() > l.max_id_bytes || s.contains('\0') {
                    return Err(invalid("typed node input identifier"));
                }
                push(&mut inputs, s.to_owned(), l.max_edges)?;
            }
            2 => {
                let name = w.text()?;
                if name.len() > l.max_id_bytes || name.contains('\0') {
                    return Err(invalid("typed node output identifier"));
                }
                push(&mut outputs, name.to_owned(), l.max_outputs)?;
            }
            3 | 6 => {
                w.text()?;
            }
            4 => once(&mut op, id(w, l)?)?,
            5 => {
                if attrs.len() >= 32 {
                    return Err(invalid("too many node attributes"));
                }
                let (name, value) = attr(w.bytes()?, l, depth)?;
                if attrs.insert(name, value).is_some() {
                    return Err(invalid("duplicate node attribute"));
                }
            }
            7 => once(&mut domain, w.text()?)?,
            8 => once(&mut overload, w.text()?)?,
            9 => add_metadata(&mut keys, w)?,
            _ => return Err(unexpected(f, "NodeProto")),
        }
    }
    if !domain.unwrap_or("").is_empty() || !overload.unwrap_or("").is_empty() {
        return Err(invalid("custom operator domain or overload"));
    }
    let op = required(op, "node op")?;
    let output = if matches!(op.as_str(), "GRU" | "LSTM") {
        outputs.iter().find(|x| !x.is_empty())
    } else {
        outputs.first().filter(|x| !x.is_empty())
    }
    .ok_or_else(|| invalid("required node output"))?
    .clone();
    Ok(Node {
        op,
        inputs,
        output,
        outputs,
        attrs,
    })
}
fn graph(bytes: &[u8], l: &Limits, depth: usize) -> Result<Model> {
    if depth > 8 {
        return Err(invalid("ONNX nested graph depth cap"));
    }
    let mut r = Reader::new(bytes);
    let mut m = Model::default();
    let (mut cost, mut edges) = (0usize, 0usize);
    let mut keys = BTreeSet::new();
    while let Some((f, w)) = r.next()? {
        match f {
            1 => {
                let n = node(w.bytes()?, l, depth)?;
                edges = edges
                    .checked_add(n.inputs.len())
                    .and_then(|v| v.checked_add(n.outputs.len()))
                    .ok_or_else(|| invalid("ONNX edge count overflow"))?;
                if edges > l.max_edges {
                    return Err(invalid("ONNX edge count limit"));
                }
                push(&mut m.nodes, n, l.max_nodes)?;
            }
            2 | 10 => {
                w.text()?;
            }
            5 => {
                let (name, value) = tensor(w.bytes()?, l)?;
                let bytes = value
                    .data
                    .len()
                    .checked_mul(value.data.dtype().bytes())
                    .ok_or_else(|| invalid("initializer bytes overflow"))?;
                cost = cost
                    .checked_add(bytes)
                    .ok_or_else(|| invalid("initializer budget overflow"))?;
                if cost > l.max_logical_bytes
                    || m.constants.len() >= l.max_inputs
                    || m.constants.insert(name, value).is_some()
                {
                    return Err(invalid("initializer cap or duplicate"));
                }
            }
            11 => push(&mut m.inputs, value(w.bytes()?, l)?, l.max_inputs)?,
            12 => push(&mut m.outputs, value(w.bytes()?, l)?, l.max_outputs)?,
            13 => push(&mut m.intermediates, value(w.bytes()?, l)?, l.max_nodes)?,
            16 => add_metadata(&mut keys, w)?,
            _ => return Err(unexpected(f, "GraphProto")),
        }
    }
    if m.outputs.is_empty() {
        return Err(invalid("typed ONNX output required"));
    }
    Ok(m)
}
pub(crate) fn model(bytes: &[u8], l: &Limits) -> Result<Model> {
    if bytes.len() > l.max_file_bytes {
        return Err(invalid("typed ONNX model file byte cap"));
    }
    let mut r = Reader::new(bytes);
    let (mut ir, mut version, mut body) = (None, None, None);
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
            8 => once(&mut version, opset(w.bytes()?)?)?,
            14 => add_metadata(&mut keys, w)?,
            _ => return Err(unexpected(f, "ModelProto")),
        }
    }
    let version = required(version, "opset")?;
    if !(7..=10).contains(&required(ir, "IR version")?) || !(13..=19).contains(&version) {
        return Err(invalid("only IR 7..10 and default opsets 13..19 supported"));
    }
    fn bind_opset(g: &mut Model, version: i64) {
        g.opset = version;
        for node in &mut g.nodes {
            for attr in node.attrs.values_mut() {
                if let Attr::Graph(region) = attr {
                    bind_opset(region, version);
                }
            }
        }
    }
    let mut m = graph(required(body, "graph")?, l, 0)?;
    bind_opset(&mut m, version);
    Ok(m)
}
