use crate::{
    error::{GraphError as E, Result},
    schema::{FloatType, Graph, Limits, Scalar, TensorData, TensorSet},
    validate::{shape_elements, valid_id, validate_tensor_data},
};
use serde::{
    de::{self, MapAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use std::{
    collections::BTreeMap,
    fmt,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
};

/// Parse maps without silently accepting later values for repeated keys.
struct UniqueMap<V>(BTreeMap<String, V>);
impl<'de, V: Deserialize<'de>> Deserialize<'de> for UniqueMap<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct UniqueVisitor<V>(std::marker::PhantomData<V>);
        impl<'de, V: Deserialize<'de>> Visitor<'de> for UniqueVisitor<V> {
            type Value = UniqueMap<V>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object with unique string keys")
            }
            fn visit_map<M: MapAccess<'de>>(
                self,
                mut map: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                let mut values = BTreeMap::new();
                while let Some((key, value)) = map.next_entry::<String, V>()? {
                    if values.insert(key.clone(), value).is_some() {
                        return Err(de::Error::custom(format!("duplicate key {key}")));
                    }
                }
                Ok(UniqueMap(values))
            }
        }
        deserializer.deserialize_map(UniqueVisitor(std::marker::PhantomData))
    }
}

pub fn read_bounded(path: &Path, max: usize) -> Result<Vec<u8>> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(E::Validation("input must be a regular file".into()));
    }
    let cap = u64::try_from(max).map_err(|_| E::Limit("file limit overflow".into()))?;
    if meta.len() > cap {
        return Err(E::Limit(format!(
            "file {} is larger than {max} bytes",
            path.display()
        )));
    }
    let mut data = Vec::new();
    file.take(cap.saturating_add(1)).read_to_end(&mut data)?;
    if data.len() > max {
        return Err(E::Limit("file grew beyond configured limit".into()));
    }
    Ok(data)
}

pub fn parse_graph(data: &[u8], limits: &Limits) -> Result<Graph> {
    if data.len() > limits.graph_file_bytes {
        return Err(E::Limit("graph file exceeds byte limit".into()));
    }
    Ok(serde_json::from_slice(data)?)
}
pub fn load_graph(path: &Path, limits: &Limits) -> Result<Graph> {
    parse_graph(&read_bounded(path, limits.graph_file_bytes)?, limits)
}

fn check_set(set: &TensorSet, limits: &Limits, count_limit: usize) -> Result<()> {
    if set.len() > count_limit {
        return Err(E::Limit("too many file tensors".into()));
    }
    let mut total = 0usize;
    for (name, tensor) in set {
        if !valid_id(name) {
            return Err(E::Validation(format!("invalid tensor name {name}")));
        }
        validate_tensor_data(tensor, limits)?;
        total = total
            .checked_add(tensor.data.len())
            .ok_or_else(|| E::Limit("input element count overflow".into()))?;
        if total > limits.max_total_elements {
            return Err(E::Limit("tensor set element budget exceeded".into()));
        }
    }
    Ok(())
}

pub fn parse_json_inputs(bytes: &[u8], limits: &Limits) -> Result<TensorSet> {
    if bytes.len() > limits.input_file_bytes {
        return Err(E::Limit("JSON tensor file exceeds byte limit".into()));
    }
    let UniqueMap(set) = serde_json::from_slice::<UniqueMap<TensorData>>(bytes)?;
    check_set(&set, limits, limits.max_inputs)?;
    Ok(set)
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SafeEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}
#[derive(Deserialize)]
#[serde(untagged)]
enum SafeField {
    Tensor(SafeEntry),
    Metadata(UniqueMap<String>),
}

fn parse_safe_dtype(name: &str) -> Result<FloatType> {
    match name {
        "F32" => Ok(FloatType::F32),
        "F64" => Ok(FloatType::F64),
        _ => Err(E::Unsupported(format!(
            "safetensors dtype {name}; only F32/F64 supported"
        ))),
    }
}

/// Read the F32/F64 subset of the SafeTensors format. The complete header and
/// all ranges are validated before decoding floats or allocating TensorData.
/// No executable serialization, overlapping ranges, gaps, or trailing bytes.
pub fn parse_safetensors(bytes: &[u8], limits: &Limits) -> Result<TensorSet> {
    if bytes.len() > limits.input_file_bytes {
        return Err(E::Limit("safetensors file exceeds byte limit".into()));
    }
    let leading: [u8; 8] = bytes
        .get(..8)
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| E::Validation("truncated safetensors length".into()))?;
    let header_len = usize::try_from(u64::from_le_bytes(leading))
        .map_err(|_| E::Limit("header size does not fit usize".into()))?;
    if header_len > limits.header_bytes {
        return Err(E::Limit("safetensors header exceeds limit".into()));
    }
    let data_start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| E::Limit("header end overflow".into()))?;
    let header = bytes
        .get(8..data_start)
        .ok_or_else(|| E::Validation("truncated safetensors header".into()))?;
    if header.first() != Some(&b'{') {
        return Err(E::Validation(
            "safetensors header must be a JSON object".into(),
        ));
    }
    let payload = bytes
        .get(data_start..)
        .ok_or_else(|| E::Validation("truncated safetensors data".into()))?;
    let UniqueMap(fields) = serde_json::from_slice::<UniqueMap<SafeField>>(header)?;
    let mut entries = Vec::new();
    let mut total = 0usize;
    for (name, field) in fields {
        if name == "__metadata__" {
            if let SafeField::Metadata(metadata) = field {
                // Force string-to-string metadata without using values as code.
                drop(metadata);
                continue;
            }
            return Err(E::Validation("invalid safetensors metadata".into()));
        }
        if !valid_id(&name) {
            return Err(E::Validation(format!("invalid tensor name {name}")));
        }
        let SafeField::Tensor(entry) = field else {
            return Err(E::Validation(format!("invalid tensor record {name}")));
        };
        let dtype = parse_safe_dtype(&entry.dtype)?;
        let elements = shape_elements(&entry.shape, limits)?;
        total = total
            .checked_add(elements)
            .ok_or_else(|| E::Limit("total elements overflow".into()))?;
        if total > limits.max_total_elements {
            return Err(E::Limit("safetensors total element budget exceeded".into()));
        }
        let expected = elements
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| E::Limit("tensor byte size overflow".into()))?;
        let [begin, end] = entry.data_offsets;
        if end < begin || end > payload.len() || end - begin != expected {
            return Err(E::Validation(format!(
                "invalid safetensors range for {name}"
            )));
        }
        entries.push((begin, end, name, entry.shape, dtype));
    }
    if entries.len() > limits.max_inputs {
        return Err(E::Limit("too many safetensors inputs".into()));
    }
    // Sort by begin/end; zero-length ranges at a valid boundary are permitted.
    entries.sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
    let mut next = 0usize;
    for (begin, end, name, _, _) in &entries {
        if *begin != next {
            return Err(E::Validation(format!(
                "overlap or gap in safetensors payload at {name}"
            )));
        }
        next = *end;
    }
    if next != payload.len() {
        return Err(E::Validation("unused safetensors payload bytes".into()));
    }

    let mut set = BTreeMap::new();
    for (begin, end, name, shape, dtype) in entries {
        let slice = &payload[begin..end];
        let data = match dtype {
            FloatType::F32 => slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&raw| Scalar::from_value(f64::from(f32::from_le_bytes(raw))))
                .collect(),
            FloatType::F64 => slice
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&raw| Scalar::from_value(f64::from_le_bytes(raw)))
                .collect(),
        };
        set.insert(name, TensorData { shape, dtype, data });
    }
    Ok(set)
}

pub fn encode_safetensors(set: &TensorSet, limits: &Limits) -> Result<Vec<u8>> {
    check_set(set, limits, limits.max_outputs)?;
    let mut header = BTreeMap::new();
    let mut total_bytes = 0usize;
    for (name, tensor) in set {
        if name == "__metadata__" {
            return Err(E::Validation("reserved tensor name __metadata__".into()));
        }
        let begin = total_bytes;
        let bytes = tensor
            .data
            .len()
            .checked_mul(tensor.dtype.byte_size())
            .ok_or_else(|| E::Limit("tensor byte size overflow".into()))?;
        total_bytes = total_bytes
            .checked_add(bytes)
            .ok_or_else(|| E::Limit("tensor file size overflow".into()))?;
        header.insert(
            name,
            SafeEntry {
                dtype: if tensor.dtype == FloatType::F32 {
                    "F32".into()
                } else {
                    "F64".into()
                },
                shape: tensor.shape.clone(),
                data_offsets: [begin, total_bytes],
            },
        );
    }
    let mut header_bytes = serde_json::to_vec(&header)?;
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }
    if header_bytes.len() > limits.header_bytes {
        return Err(E::Limit("output header exceeds limit".into()));
    }
    let capacity = 8usize
        .checked_add(header_bytes.len())
        .and_then(|n| n.checked_add(total_bytes))
        .ok_or_else(|| E::Limit("output size overflow".into()))?;
    if capacity > limits.input_file_bytes {
        return Err(E::Limit("output safetensors file exceeds limit".into()));
    }
    let mut bytes = Vec::with_capacity(capacity);
    bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header_bytes);
    for tensor in set.values() {
        for scalar in &tensor.data {
            match tensor.dtype {
                FloatType::F32 => bytes.extend_from_slice(&(scalar.value() as f32).to_le_bytes()),
                FloatType::F64 => bytes.extend_from_slice(&scalar.value().to_le_bytes()),
            }
        }
    }
    Ok(bytes)
}

pub fn load_inputs(path: &Path, limits: &Limits) -> Result<TensorSet> {
    let bytes = read_bounded(path, limits.input_file_bytes)?;
    if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
        parse_safetensors(&bytes, limits)
    } else {
        parse_json_inputs(&bytes, limits)
    }
}

/// Create a new file rather than replacing an existing user's file. Clean up
/// only a file successfully created by this call if writing or syncing fails.
pub fn write_new(path: &Path, contents: &[u8], cap: usize) -> Result<()> {
    if contents.len() > cap {
        return Err(E::Limit("output exceeds byte limit".into()));
    }
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let result = file.write_all(contents).and_then(|()| file.sync_all());
    if let Err(err) = result {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(err.into());
    }
    Ok(())
}
pub fn write_outputs(path: &Path, data: &TensorSet, limits: &Limits) -> Result<()> {
    let bytes = if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
        encode_safetensors(data, limits)?
    } else {
        serde_json::to_vec_pretty(data)?
    };
    write_new(path, &bytes, limits.input_file_bytes)
}
