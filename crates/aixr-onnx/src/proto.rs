//! Hand-written subset of ONNX v1.16.2's ModelProto fields, independently
//! checked against onnx/onnx.proto3. Unknown fields are rejected, rather than
//! silently dropping semantic extensions.
use crate::{invalid, wire::*, Result};
use aixr_graph::{schema::FloatType, validate::shape_elements, Limits};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Spec {
    pub shape: Vec<usize>,
    pub dtype: FloatType,
}
pub(crate) struct Value {
    pub name: String,
    pub spec: Spec,
}
pub(crate) enum Data {
    Float(Spec, Vec<f64>),
    Shape(Vec<i64>),
}
pub(crate) struct Initializer {
    pub name: String,
    pub data: Data,
}
#[derive(Debug)]
pub(crate) enum Attr {
    Int(i64),
    Ints(Vec<i64>),
}
pub(crate) struct Operator {
    pub op: String,
    pub inputs: Vec<String>,
    pub output: String,
    pub attrs: BTreeMap<String, Attr>,
}
#[derive(Default)]
pub(crate) struct Model {
    pub inputs: Vec<Value>,
    pub outputs: Vec<Value>,
    pub intermediates: Vec<Value>,
    pub initializers: Vec<Initializer>,
    pub nodes: Vec<Operator>,
}
fn unexpected(field: u32, msg: &str) -> crate::ImportError {
    invalid(format!("unsupported {msg} field {field}"))
}
fn name(w: Wire<'_>) -> Result<String> {
    let s = w.text()?;
    if !aixr_graph::validate::valid_id(s) {
        return Err(invalid(format!(
            "unsupported native value identifier: {s:?}"
        )));
    }
    Ok(s.to_owned())
}
fn positive_dims(dims: &[i64], limits: &Limits) -> Result<Vec<usize>> {
    let shape: Vec<_> = dims
        .iter()
        .map(|&d| usize::try_from(d).map_err(|_| invalid("negative/overflowing dimension")))
        .collect::<Result<_>>()?;
    shape_elements(&shape, limits)?;
    Ok(shape)
}
fn dtype(v: i64) -> Result<FloatType> {
    match v {
        1 => Ok(FloatType::F32),
        11 => Ok(FloatType::F64),
        _ => Err(invalid(format!("unsupported floating tensor dtype {v}"))),
    }
}
fn dim(bytes: &[u8]) -> Result<i64> {
    let mut r = Reader::new(bytes);
    let mut d = None;
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut d, w.integer()?)?,
            2 => return Err(invalid("symbolic/dynamic dimension is unsupported")),
            3 => {
                w.text()?;
            }
            _ => return Err(unexpected(f, "Dimension")),
        };
    }
    required(d, "static dim_value")
}
fn shape(bytes: &[u8], limits: &Limits) -> Result<Vec<usize>> {
    let mut r = Reader::new(bytes);
    let mut dims = Vec::new();
    while let Some((f, w)) = r.next()? {
        if f != 1 {
            return Err(unexpected(f, "TensorShapeProto"));
        }
        push(&mut dims, dim(w.bytes()?)?, limits.max_rank)?;
    }
    positive_dims(&dims, limits)
}
fn tensor_type(bytes: &[u8], limits: &Limits) -> Result<Spec> {
    let mut r = Reader::new(bytes);
    let (mut ty, mut dims) = (None, None);
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut ty, dtype(w.integer()?)?)?,
            2 => once(&mut dims, shape(w.bytes()?, limits)?)?,
            _ => return Err(unexpected(f, "TypeProto.Tensor")),
        }
    }
    Ok(Spec {
        dtype: required(ty, "elem_type")?,
        shape: required(dims, "shape")?,
    })
}
fn value_type(bytes: &[u8], limits: &Limits) -> Result<Spec> {
    let mut r = Reader::new(bytes);
    let mut ty = None;
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut ty, tensor_type(w.bytes()?, limits)?)?,
            6 => {
                w.text()?;
            }
            _ => return Err(unexpected(f, "TypeProto")),
        }
    }
    required(ty, "tensor_type")
}
pub(crate) fn metadata(bytes: &[u8]) -> Result<String> {
    let (mut key, mut value) = (None, None);
    let mut r = Reader::new(bytes);
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut key, w.text()?)?,
            2 => once(&mut value, w.text()?)?,
            _ => return Err(unexpected(f, "metadata")),
        }
    }
    let key = required(key, "metadata key")?;
    if key.is_empty() {
        return Err(invalid("empty metadata key"));
    }
    Ok(key.to_owned())
}
pub(crate) fn add_metadata(keys: &mut BTreeSet<String>, w: Wire<'_>) -> Result<()> {
    if keys.len() >= 1024 || !keys.insert(metadata(w.bytes()?)?) {
        return Err(invalid("metadata count limit or duplicate key"));
    }
    Ok(())
}
fn value(bytes: &[u8], limits: &Limits) -> Result<Value> {
    let mut r = Reader::new(bytes);
    let (mut id, mut spec) = (None, None);
    let mut keys = BTreeSet::new();
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut id, name(w)?)?,
            2 => once(&mut spec, value_type(w.bytes()?, limits)?)?,
            3 => {
                w.text()?;
            }
            4 => add_metadata(&mut keys, w)?,
            _ => return Err(unexpected(f, "ValueInfoProto")),
        }
    }
    Ok(Value {
        name: required(id, "value name")?,
        spec: required(spec, "value type")?,
    })
}
fn initializer(bytes: &[u8], limits: &Limits) -> Result<Initializer> {
    let mut r = Reader::new(bytes);
    let (mut id, mut ty, mut raw, mut location) = (None, None, None, None);
    let mut dims = Vec::new();
    let (mut f32s, mut f64s, mut ints) = (Vec::new(), Vec::new(), Vec::new());
    let (mut seen32, mut seen64, mut seenint) = (false, false, false);
    let mut keys = BTreeSet::new();
    while let Some((f, w)) = r.next()? {
        match f {
            1 => w.ints(&mut dims, limits.max_rank)?,
            2 => once(&mut ty, w.integer()?)?,
            4 => {
                seen32 = true;
                w.floats(&mut f32s, 4, limits.max_elements)?;
            }
            7 => {
                seenint = true;
                w.ints(&mut ints, limits.max_rank)?;
            }
            8 => once(&mut id, name(w)?)?,
            9 => once(&mut raw, w.bytes()?)?,
            10 => {
                seen64 = true;
                w.floats(&mut f64s, 8, limits.max_elements)?;
            }
            12 => {
                w.text()?;
            }
            14 => once(&mut location, w.integer()?)?,
            16 => add_metadata(&mut keys, w)?,
            _ => {
                return Err(unexpected(
                    f,
                    "TensorProto (external, sparse, segment and other dtype data unsupported)",
                ))
            }
        }
    }
    if location.unwrap_or(0) != 0 {
        return Err(invalid("external data location is unsupported"));
    }
    let ty = required(ty, "initializer dtype")?;
    let shape = positive_dims(&dims, limits)?;
    let count = shape_elements(&shape, limits)?;
    if usize::from(raw.is_some()) + usize::from(seen32) + usize::from(seen64) + usize::from(seenint)
        > 1
    {
        return Err(invalid("multiple initializer storage fields"));
    }
    let data = match ty {
        1 | 11 => {
            let dtype = dtype(ty)?;
            if seenint || (ty == 1 && seen64) || (ty == 11 && seen32) {
                return Err(invalid("initializer dtype/storage mismatch"));
            }
            let mut values = if ty == 1 { f32s } else { f64s };
            if let Some(raw) = raw {
                let width = dtype.byte_size();
                if raw.len()
                    != count
                        .checked_mul(width)
                        .ok_or_else(|| invalid("initializer bytes overflow"))?
                {
                    return Err(invalid("raw initializer byte count mismatch"));
                }
                Wire::Bytes(raw).floats(&mut values, width, count)?;
            }
            if values.len() != count {
                return Err(invalid("initializer element count mismatch"));
            }
            Data::Float(Spec { shape, dtype }, values)
        }
        7 => {
            if seen32 || seen64 || shape.len() != 1 || count > limits.max_rank {
                return Err(invalid(
                    "INT64 initializer is restricted to rank-one shape constants",
                ));
            }
            if let Some(raw) = raw {
                if raw.len()
                    != count
                        .checked_mul(8)
                        .ok_or_else(|| invalid("shape bytes overflow"))?
                {
                    return Err(invalid("raw shape initializer length mismatch"));
                }
                ints.extend(
                    raw.as_chunks::<8>()
                        .0
                        .iter()
                        .map(|x| i64::from_le_bytes(*x)),
                );
            }
            if ints.len() != count {
                return Err(invalid("shape initializer element count mismatch"));
            }
            Data::Shape(ints)
        }
        _ => return Err(invalid(format!("unsupported initializer dtype {ty}"))),
    };
    Ok(Initializer {
        name: required(id, "initializer name")?,
        data,
    })
}
fn attribute(bytes: &[u8], limits: &Limits) -> Result<(String, Attr)> {
    let (mut id, mut ty, mut integer) = (None, None, None);
    let mut ints = Vec::new();
    let mut seenints = false;
    let mut r = Reader::new(bytes);
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut id, name(w)?)?,
            3 => once(&mut integer, w.integer()?)?,
            8 => {
                seenints = true;
                w.ints(&mut ints, limits.max_rank)?;
            }
            13 => {
                w.text()?;
            }
            20 => once(&mut ty, w.integer()?)?,
            _ => return Err(unexpected(f, "AttributeProto")),
        }
    }
    let data = match required(ty, "attribute type")? {
        2 if !seenints => Attr::Int(required(integer, "integer attribute value")?),
        7 if integer.is_none() => Attr::Ints(ints),
        _ => return Err(invalid("unsupported or inconsistent attribute type")),
    };
    Ok((required(id, "attribute name")?, data))
}
fn node(bytes: &[u8], limits: &Limits) -> Result<Operator> {
    let mut r = Reader::new(bytes);
    let (mut op, mut output, mut domain, mut overload) = (None, None, None, None);
    let mut inputs = Vec::new();
    let mut attrs = BTreeMap::new();
    let mut keys = BTreeSet::new();
    while let Some((f, w)) = r.next()? {
        match f {
            1 => {
                // ONNX uses an empty string for an omitted optional input
                // in the middle of the input list. Only explicitly admitted
                // operators/positions below may use this placeholder.
                let text = w.text()?;
                if !text.is_empty() && !aixr_graph::validate::valid_id(text) {
                    return Err(invalid("unsupported native input identifier"));
                }
                push(&mut inputs, text.to_owned(), limits.max_inputs)?;
            }
            2 => once(&mut output, name(w)?)?,
            3 | 6 => {
                w.text()?;
            }
            4 => once(&mut op, name(w)?)?,
            5 => {
                if attrs.len() >= 32 {
                    return Err(invalid("attribute count limit"));
                }
                let (id, v) = attribute(w.bytes()?, limits)?;
                if attrs.insert(id, v).is_some() {
                    return Err(invalid("duplicate attribute"));
                }
            }
            7 => once(&mut domain, w.text()?)?,
            8 => once(&mut overload, w.text()?)?,
            9 => add_metadata(&mut keys, w)?,
            _ => return Err(unexpected(f, "NodeProto")),
        }
    }
    if !domain.unwrap_or("").is_empty() || !overload.unwrap_or("").is_empty() {
        return Err(invalid("custom domain or overloaded operator unsupported"));
    }
    let op = required(op, "op_type")?;
    if inputs.iter().enumerate().any(|(i, id)| {
        id.is_empty() && !matches!((op.as_str(), i), ("ReduceSum", 1) | ("Clip", 1 | 2))
    }) {
        return Err(invalid("unsupported omitted optional input"));
    }
    Ok(Operator {
        op,
        inputs,
        output: required(output, "node output")?,
        attrs,
    })
}
fn graph(bytes: &[u8], limits: &Limits) -> Result<Model> {
    let mut r = Reader::new(bytes);
    let mut out = Model::default();
    let mut keys = BTreeSet::new();
    let mut total_elements = 0usize;
    while let Some((f, w)) = r.next()? {
        match f {
            1 => push(&mut out.nodes, node(w.bytes()?, limits)?, limits.max_nodes)?,
            2 | 10 => {
                w.text()?;
            }
            5 => {
                let tensor = initializer(w.bytes()?, limits)?;
                let n = match &tensor.data {
                    Data::Float(_, v) => v.len(),
                    Data::Shape(v) => v.len(),
                };
                total_elements = total_elements
                    .checked_add(n)
                    .ok_or_else(|| invalid("initializer element count overflow"))?;
                if total_elements > limits.max_total_elements {
                    return Err(invalid("initializer element budget exceeded"));
                }
                push(&mut out.initializers, tensor, limits.max_inputs)?;
            }
            11 => push(
                &mut out.inputs,
                value(w.bytes()?, limits)?,
                limits.max_inputs,
            )?,
            12 => push(
                &mut out.outputs,
                value(w.bytes()?, limits)?,
                limits.max_outputs,
            )?,
            13 => push(
                &mut out.intermediates,
                value(w.bytes()?, limits)?,
                limits.max_nodes,
            )?,
            16 => add_metadata(&mut keys, w)?,
            _ => return Err(unexpected(f, "GraphProto")),
        }
    }
    Ok(out)
}
pub(crate) fn opset(bytes: &[u8]) -> Result<i64> {
    let mut r = Reader::new(bytes);
    let (mut version, mut domain) = (None, None);
    while let Some((f, w)) = r.next()? {
        match f {
            1 => once(&mut domain, w.text()?)?,
            2 => once(&mut version, w.integer()?)?,
            _ => return Err(unexpected(f, "OperatorSetIdProto")),
        }
    }
    if !domain.unwrap_or("").is_empty() {
        return Err(invalid("non-default opset domain unsupported"));
    }
    required(version, "opset version")
}
pub(crate) fn model(bytes: &[u8], limits: &Limits) -> Result<Model> {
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
            _ => return Err(unexpected(f, "ModelProto (training/functions unsupported)")),
        }
    }
    if !(7..=10).contains(&required(ir, "IR version")?) {
        return Err(invalid("only ONNX IR 7 through 10 supported"));
    }
    if required(version, "opset_import")? != 13 {
        return Err(invalid("only ONNX opset 13 supported"));
    }
    graph(required(body, "graph")?, limits)
}
