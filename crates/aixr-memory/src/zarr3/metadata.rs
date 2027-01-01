use super::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DataType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
}
impl DataType {
    pub const fn bytes(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            _ => 8,
        }
    }
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "bool" => Self::Bool,
            "uint8" => Self::U8,
            "int8" => Self::I8,
            "uint16" => Self::U16,
            "int16" => Self::I16,
            "uint32" => Self::U32,
            "int32" => Self::I32,
            "uint64" => Self::U64,
            "int64" => Self::I64,
            "float32" => Self::F32,
            "float64" => Self::F64,
            _ => return Err(Error::Unsupported("Zarr data type")),
        })
    }
    fn fill(self, value: &Value) -> Result<Vec<u8>> {
        macro_rules! unsigned {
            ($t:ty) => {{
                let n = value.as_u64().ok_or(Error::Invalid("unsigned fill"))?;
                <$t>::try_from(n)
                    .map_err(|_| Error::Invalid("unsigned fill range"))?
                    .to_le_bytes()
                    .to_vec()
            }};
        }
        macro_rules! signed {
            ($t:ty) => {{
                let n = value.as_i64().ok_or(Error::Invalid("signed fill"))?;
                <$t>::try_from(n)
                    .map_err(|_| Error::Invalid("signed fill range"))?
                    .to_le_bytes()
                    .to_vec()
            }};
        }
        fn float(v: &Value) -> Result<f64> {
            if let Some(s) = v.as_str() {
                return Ok(match s {
                    "NaN" => f64::NAN,
                    "Infinity" => f64::INFINITY,
                    "-Infinity" => f64::NEG_INFINITY,
                    _ => return Err(Error::Invalid("float fill")),
                });
            }
            v.as_f64().ok_or(Error::Invalid("float fill"))
        }
        Ok(match self {
            Self::Bool => vec![u8::from(
                value.as_bool().ok_or(Error::Invalid("bool fill"))?,
            )],
            Self::U8 => unsigned!(u8),
            Self::U16 => unsigned!(u16),
            Self::U32 => unsigned!(u32),
            Self::U64 => unsigned!(u64),
            Self::I8 => signed!(i8),
            Self::I16 => signed!(i16),
            Self::I32 => signed!(i32),
            Self::I64 => signed!(i64),
            Self::F32 => {
                let n = float(value)?;
                let f = n as f32;
                if n.is_finite() && !f.is_finite() {
                    return Err(Error::Invalid("float32 fill range"));
                }
                f.to_le_bytes().to_vec()
            }
            Self::F64 => float(value)?.to_le_bytes().to_vec(),
        })
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Endian {
    Little,
    Big,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexLocation {
    Start,
    End,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RawExtension {
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    configuration: Option<Value>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RawMetadata {
    zarr_format: u8,
    node_type: String,
    shape: Vec<usize>,
    data_type: String,
    chunk_grid: RawExtension,
    chunk_key_encoding: RawExtension,
    fill_value: Value,
    codecs: Vec<RawExtension>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    attributes: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dimension_names: Option<Vec<Option<String>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    storage_transformers: Option<Vec<Value>>,
}
#[derive(Clone, Debug)]
enum ChunkCodec {
    Plain(CodecPipeline),
    Sharded(ShardCodec),
}
#[derive(Clone, Debug)]
pub struct ArrayMetadata {
    raw: RawMetadata,
    dtype: DataType,
    chunk_shape: Vec<usize>,
    separator: char,
    fill: Vec<u8>,
    codec: ChunkCodec,
    limits: Limits,
}
fn config(ext: &RawExtension, allowed: &[&str]) -> Result<Map<String, Value>> {
    let values = match &ext.configuration {
        None => Map::new(),
        Some(Value::Object(v)) => v.clone(),
        _ => return Err(Error::Invalid("extension configuration")),
    };
    if values.keys().any(|k| !allowed.contains(&k.as_str())) {
        return Err(Error::Unsupported("unknown codec configuration"));
    }
    Ok(values)
}
fn usize_vec(v: &Value) -> Result<Vec<usize>> {
    let a = v.as_array().ok_or(Error::Invalid("integer array"))?;
    if a.len() > 16 {
        return Err(Error::Limit("rank"));
    }
    a.iter()
        .map(|x| {
            x.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or(Error::Invalid("dimension integer"))
        })
        .collect()
}
fn endian(ext: &RawExtension, bytes: usize) -> Result<Endian> {
    let c = config(ext, &["endian"])?;
    match c.get("endian").and_then(Value::as_str) {
        Some("big") => Ok(Endian::Big),
        Some("little") => Ok(Endian::Little),
        None if c.get("endian").is_none() && bytes == 1 => Ok(Endian::Little),
        _ => Err(Error::Invalid("byte endian")),
    }
}
fn pipeline(codecs: &[RawExtension], shape: &[usize], dtype: DataType) -> Result<CodecPipeline> {
    if codecs.is_empty() || codecs.len() > 4 {
        return Err(Error::Unsupported("codec chain length"));
    }
    let mut p = CodecPipeline {
        transpose: None,
        endian: Endian::Little,
        gzip: None,
        zstd: None,
        lz4: None,
        blosc: None,
        crc: false,
    };
    let mut phase = 0;
    for c in codecs {
        match c.name.as_str() {
            "transpose" if phase == 0 && p.transpose.is_none() => {
                let fields = config(c, &["order"])?;
                p.transpose = Some(usize_vec(
                    fields
                        .get("order")
                        .ok_or(Error::Invalid("transpose order"))?,
                )?);
            }
            "bytes" if phase == 0 => {
                p.endian = endian(c, dtype.bytes())?;
                phase = 1;
            }
            "gzip" if phase == 1 => {
                let fields = config(c, &["level"])?;
                p.gzip = Some(
                    fields
                        .get("level")
                        .and_then(Value::as_u64)
                        .and_then(|n| u8::try_from(n).ok())
                        .ok_or(Error::Invalid("gzip level"))?,
                );
                phase = 2;
            }
            "zstd" if phase == 1 => {
                let fields = config(c, &["level", "checksum"])?;
                p.zstd = Some(super::zstd::ZstdOptions {
                    level: fields
                        .get("level")
                        .and_then(Value::as_i64)
                        .and_then(|v| i32::try_from(v).ok())
                        .ok_or(Error::Invalid("Zstd level"))?,
                    checksum: fields
                        .get("checksum")
                        .and_then(Value::as_bool)
                        .ok_or(Error::Invalid("Zstd checksum"))?,
                });
                phase = 2;
            }
            "numcodecs.lz4" if phase == 1 => {
                let fields = config(c, &["acceleration"])?;
                p.lz4 = Some(
                    fields
                        .get("acceleration")
                        .and_then(Value::as_u64)
                        .and_then(|n| u32::try_from(n).ok())
                        .ok_or(Error::Invalid("LZ4 acceleration"))?,
                );
                phase = 2;
            }
            "blosc" if phase == 1 => {
                use super::blosc::{Format, Options, Shuffle};
                let fields = config(c, &["typesize", "cname", "clevel", "shuffle", "blocksize"])?;
                let integer = |key| {
                    fields
                        .get(key)
                        .and_then(Value::as_u64)
                        .ok_or(Error::Invalid("Blosc numeric parameter"))
                };
                p.blosc = Some(Options {
                    typesize: u8::try_from(integer("typesize")?)
                        .map_err(|_| Error::Invalid("Blosc typesize"))?,
                    level: u8::try_from(integer("clevel")?)
                        .map_err(|_| Error::Invalid("Blosc level"))?,
                    blocksize: usize::try_from(integer("blocksize")?)
                        .map_err(|_| Error::Invalid("Blosc blocksize"))?,
                    format: match fields.get("cname").and_then(Value::as_str) {
                        Some("lz4") => Format::Lz4,
                        Some("lz4hc") => Format::Lz4Hc,
                        Some("zstd") => Format::Zstd,
                        _ => return Err(Error::Unsupported("Blosc compressor")),
                    },
                    shuffle: match fields.get("shuffle").and_then(Value::as_str) {
                        Some("noshuffle") => Shuffle::None,
                        Some("shuffle") => Shuffle::Byte,
                        Some("bitshuffle") => Shuffle::Bit,
                        _ => return Err(Error::Unsupported("Blosc shuffle")),
                    },
                });
                phase = 2;
            }
            "crc32c" if phase == 1 || phase == 2 => {
                config(c, &[])?;
                p.crc = true;
                phase = 3;
            }
            _ => return Err(Error::Unsupported("unsupported or out-of-order codec")),
        }
    }
    if phase == 0 {
        return Err(Error::Invalid("missing bytes codec"));
    }
    p.validate(shape)?;
    Ok(p)
}
impl ArrayMetadata {
    /// Parse Zarr v3 metadata with strict supported subset. The complete JSON
    /// is bounded before parsing. Unknown required extensions fail closed.
    pub fn from_json(json: &[u8], limits: Limits) -> Result<Self> {
        let limits = limits.validate()?;
        if json.len() > limits.max_metadata_bytes {
            return Err(Error::Limit("metadata bytes"));
        }
        let raw: RawMetadata = serde_json::from_slice(json)?;
        if raw.zarr_format != 3 || raw.node_type != "array" {
            return Err(Error::Unsupported("Zarr version or node type"));
        }
        if raw.shape.len() > limits.max_rank
            || raw
                .dimension_names
                .as_ref()
                .is_some_and(|n| n.len() != raw.shape.len())
        {
            return Err(Error::Invalid("array rank"));
        }
        if raw.attributes.as_ref().is_some_and(|v| !v.is_object())
            || raw
                .storage_transformers
                .as_ref()
                .is_some_and(|v| !v.is_empty())
        {
            return Err(Error::Unsupported("array extensions"));
        }
        let dtype = DataType::parse(&raw.data_type)?;
        let fill = dtype.fill(&raw.fill_value)?;
        if raw.chunk_grid.name != "regular" {
            return Err(Error::Unsupported("chunk grid"));
        }
        let grid = config(&raw.chunk_grid, &["chunk_shape"])?;
        let chunk_shape = usize_vec(
            grid.get("chunk_shape")
                .ok_or(Error::Invalid("chunk shape"))?,
        )?;
        if chunk_shape.len() != raw.shape.len() || chunk_shape.contains(&0) {
            return Err(Error::Invalid("chunk shape"));
        }
        bytes_len(&chunk_shape, dtype, limits)?;
        if raw.chunk_key_encoding.name != "default" {
            return Err(Error::Unsupported("chunk key encoding"));
        }
        let key_fields = config(&raw.chunk_key_encoding, &["separator"])?;
        let separator = match key_fields.get("separator") {
            None => '/',
            Some(v) if v.as_str() == Some("/") => '/',
            Some(v) if v.as_str() == Some(".") => '.',
            _ => return Err(Error::Invalid("chunk separator")),
        };
        let codec = if raw.codecs.len() == 1 && raw.codecs[0].name == "sharding_indexed" {
            let c = config(
                &raw.codecs[0],
                &["chunk_shape", "codecs", "index_codecs", "index_location"],
            )?;
            let inner_shape = usize_vec(
                c.get("chunk_shape")
                    .ok_or(Error::Invalid("inner chunk shape"))?,
            )?;
            let inner_codecs: Vec<RawExtension> = serde_json::from_value(
                c.get("codecs")
                    .ok_or(Error::Invalid("inner codecs"))?
                    .clone(),
            )?;
            let index_codecs: Vec<RawExtension> = serde_json::from_value(
                c.get("index_codecs")
                    .ok_or(Error::Invalid("index codecs"))?
                    .clone(),
            )?;
            if !(1..=2).contains(&index_codecs.len()) || index_codecs[0].name != "bytes" {
                return Err(Error::Unsupported("shard index codecs"));
            }
            let index_endian = endian(&index_codecs[0], 8)?;
            let index_crc = if index_codecs.len() == 2 {
                if index_codecs[1].name != "crc32c" {
                    return Err(Error::Unsupported("shard index codec"));
                }
                config(&index_codecs[1], &[])?;
                true
            } else {
                false
            };
            let location = match c.get("index_location") {
                None => IndexLocation::End,
                Some(v) if v.as_str() == Some("end") => IndexLocation::End,
                Some(v) if v.as_str() == Some("start") => IndexLocation::Start,
                _ => return Err(Error::Invalid("index location")),
            };
            let inner = pipeline(&inner_codecs, &inner_shape, dtype)?;
            ChunkCodec::Sharded(ShardCodec::new(
                &chunk_shape,
                &inner_shape,
                dtype,
                fill.clone(),
                inner,
                index_endian,
                index_crc,
                location,
                limits,
            )?)
        } else {
            ChunkCodec::Plain(pipeline(&raw.codecs, &chunk_shape, dtype)?)
        };
        Ok(Self {
            raw,
            dtype,
            chunk_shape,
            separator,
            fill,
            codec,
            limits,
        })
    }
    pub fn to_json(&self) -> Result<Vec<u8>> {
        let out = serde_json::to_vec_pretty(&self.raw)?;
        if out.len() > self.limits.max_metadata_bytes {
            return Err(Error::Limit("metadata bytes"));
        }
        Ok(out)
    }
    pub fn shape(&self) -> &[usize] {
        &self.raw.shape
    }
    pub fn chunk_shape(&self) -> &[usize] {
        &self.chunk_shape
    }
    pub fn dtype(&self) -> DataType {
        self.dtype
    }
    pub fn fill_bits(&self) -> &[u8] {
        &self.fill
    }
    pub fn limits(&self) -> Limits {
        self.limits
    }
    pub fn pipeline(&self) -> Option<&CodecPipeline> {
        if let ChunkCodec::Plain(c) = &self.codec {
            Some(c)
        } else {
            None
        }
    }
    pub fn shard_codec(&self) -> Option<&ShardCodec> {
        if let ChunkCodec::Sharded(c) = &self.codec {
            Some(c)
        } else {
            None
        }
    }
    pub fn chunk_key(&self, coordinates: &[usize]) -> Result<String> {
        if coordinates.len() != self.raw.shape.len()
            || coordinates
                .iter()
                .zip(self.raw.shape.iter().zip(&self.chunk_shape))
                .any(|(&i, (&n, &chunk))| i >= n.div_ceil(chunk))
        {
            return Err(Error::Bounds);
        }
        let mut key = String::from("c");
        use fmt::Write;
        for i in coordinates {
            write!(&mut key, "{}{i}", self.separator).expect("string formatting");
        }
        Ok(key)
    }
    pub fn fill_chunk(&self) -> Result<Vec<u8>> {
        Ok(self
            .fill
            .repeat(bytes_len(&self.chunk_shape, self.dtype, self.limits)? / self.dtype.bytes()))
    }
    pub fn encode_chunk(&self, logical: &[u8]) -> Result<Vec<u8>> {
        self.pipeline()
            .ok_or(Error::Unsupported("use shard codec"))?
            .encode(&self.chunk_shape, self.dtype, logical, self.limits)
    }
    pub fn decode_chunk(&self, encoded: &[u8]) -> Result<Vec<u8>> {
        self.pipeline()
            .ok_or(Error::Unsupported("use shard codec"))?
            .decode(&self.chunk_shape, self.dtype, encoded, self.limits)
    }
}
