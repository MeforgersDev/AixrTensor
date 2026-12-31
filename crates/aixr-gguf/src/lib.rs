//! Bounded little-endian GGUF v2/v3 reader. Tensor dimensions are stored in GGML
//! order (fastest dimension first), not conventional row-major shape order.
use aixr_precision::{Bf16, F16};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Truncated,
    Overflow,
    Limit(&'static str),
    Invalid(&'static str),
    UnsupportedVersion(u32),
    UnsupportedType(u32),
    Utf8,
    MissingTensor,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Debug, Clone)]
pub struct Limits {
    pub max_tensors: usize,
    pub max_metadata: usize,
    pub max_string: usize,
    pub max_values: usize,
    pub max_header_bytes: usize,
    pub max_elements: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_tensors: 100_000,
            max_metadata: 100_000,
            max_string: 16 * 1024 * 1024,
            max_values: 2_000_000,
            max_header_bytes: 256 * 1024 * 1024,
            max_elements: 1_000_000_000,
        }
    }
}
#[derive(Debug, Clone, PartialEq)]
pub enum Value<'a> {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(&'a str),
    Array { kind: u32, items: Vec<Value<'a>> },
    U64(u64),
    I64(i64),
    F64(f64),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Type {
    F32,
    F16,
    Q4_0,
    Q8_0,
    Bf16,
}
impl Type {
    fn parse(n: u32) -> Result<Self> {
        match n {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            30 => Ok(Self::Bf16),
            _ => Err(Error::UnsupportedType(n)),
        }
    }
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q8_0 => (32, 34),
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Descriptor<'a> {
    pub name: &'a str,
    pub dimensions: Vec<usize>,
    pub dtype: Type,
    pub offset: usize,
    pub elements: usize,
    pub bytes: usize,
}
impl Descriptor<'_> {
    pub fn row_major_shape(&self) -> Vec<usize> {
        self.dimensions.iter().rev().copied().collect()
    }
}
#[derive(Debug)]
pub struct Gguf<'a> {
    pub version: u32,
    pub metadata: BTreeMap<&'a str, Value<'a>>,
    pub alignment: usize,
    data_offset: usize,
    descriptors: Vec<Descriptor<'a>>,
    data: &'a [u8],
    max_elements: usize,
}
impl<'a> Gguf<'a> {
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }
    pub fn descriptors(&self) -> &[Descriptor<'a>] {
        &self.descriptors
    }
    pub fn tensor(&self, name: &str) -> Result<TensorData<'a, '_>> {
        let descriptor = self
            .descriptors
            .iter()
            .find(|d| d.name == name)
            .ok_or(Error::MissingTensor)?;
        let start = self
            .data_offset
            .checked_add(descriptor.offset)
            .ok_or(Error::Overflow)?;
        let end = start.checked_add(descriptor.bytes).ok_or(Error::Overflow)?;
        let bytes = self.data.get(start..end).ok_or(Error::Truncated)?;
        Ok(TensorData {
            descriptor,
            bytes,
            max_elements: self.max_elements,
        })
    }
}
pub struct TensorData<'a, 'b> {
    descriptor: &'b Descriptor<'a>,
    bytes: &'a [u8],
    max_elements: usize,
}
impl<'a> TensorData<'a, '_> {
    pub fn descriptor(&self) -> &Descriptor<'a> {
        self.descriptor
    }
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
    /// Decode to F32, preserving numerical infinities/NaNs; no sanitization.
    pub fn decode(&self) -> Result<Vec<f32>> {
        let n = self.descriptor.elements;
        if n > self.max_elements {
            return Err(Error::Limit("decoded elements"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(n)
            .map_err(|_| Error::Limit("allocation"))?;
        match self.descriptor.dtype {
            Type::F32 => {
                for b in self.bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*b));
                }
            }
            Type::F16 | Type::Bf16 => {
                for b in self.bytes.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(*b);
                    out.push(if self.descriptor.dtype == Type::F16 {
                        F16::from_bits(bits).to_f32()
                    } else {
                        Bf16::from_bits(bits).to_f32()
                    });
                }
            }
            Type::Q4_0 => {
                for b in self.bytes.as_chunks::<18>().0 {
                    let d = F16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
                    for shift in [0, 4] {
                        for &q in &b[2..] {
                            out.push(d * (i32::from((q >> shift) & 15) - 8) as f32);
                        }
                    }
                }
            }
            Type::Q8_0 => {
                for b in self.bytes.as_chunks::<34>().0 {
                    let d = F16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
                    for &q in &b[2..] {
                        out.push(d * (q as i8) as f32);
                    }
                }
            }
        }
        Ok(out)
    }
}

struct Reader<'a, 'b> {
    data: &'a [u8],
    pos: usize,
    limits: &'b Limits,
    values: usize,
}
impl<'a> Reader<'a, '_> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(Error::Overflow)?;
        if end > self.limits.max_header_bytes {
            return Err(Error::Limit("header bytes"));
        }
        let slice = self.data.get(self.pos..end).ok_or(Error::Truncated)?;
        self.pos = end;
        Ok(slice)
    }
    fn fixed<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.fixed()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.fixed()?))
    }
    fn size(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| Error::Overflow)
    }
    fn string(&mut self) -> Result<&'a str> {
        let len = self.size()?;
        if len > self.limits.max_string {
            return Err(Error::Limit("string"));
        }
        std::str::from_utf8(self.take(len)?).map_err(|_| Error::Utf8)
    }
    fn value(&mut self, kind: u32, allow_array: bool) -> Result<Value<'a>> {
        self.values = self.values.checked_add(1).ok_or(Error::Overflow)?;
        if self.values > self.limits.max_values {
            return Err(Error::Limit("metadata values"));
        }
        Ok(match kind {
            0 => Value::U8(self.fixed::<1>()?[0]),
            1 => Value::I8(self.fixed::<1>()?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.fixed()?)),
            3 => Value::I16(i16::from_le_bytes(self.fixed()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.fixed()?)),
            6 => Value::F32(f32::from_le_bytes(self.fixed()?)),
            7 => Value::Bool(match self.fixed::<1>()?[0] {
                0 => false,
                1 => true,
                _ => return Err(Error::Invalid("boolean")),
            }),
            8 => Value::String(self.string()?),
            9 if allow_array => {
                let kind = self.u32()?;
                if kind == 9 || kind > 12 {
                    return Err(Error::Invalid("array type"));
                }
                let n = self.size()?;
                if n > self.limits.max_values - self.values {
                    return Err(Error::Limit("metadata values"));
                }
                let mut items = Vec::new();
                items
                    .try_reserve_exact(n)
                    .map_err(|_| Error::Limit("allocation"))?;
                for _ in 0..n {
                    items.push(self.value(kind, false)?);
                }
                Value::Array { kind, items }
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.fixed()?)),
            12 => Value::F64(f64::from_le_bytes(self.fixed()?)),
            _ => return Err(Error::UnsupportedType(kind)),
        })
    }
}
fn pad(n: usize, a: usize) -> Result<usize> {
    n.checked_add(a - 1)
        .map(|v| v & !(a - 1))
        .ok_or(Error::Overflow)
}
/// Parse a complete standalone GGUF file. Tensor data is borrowed, not copied.
/// Requires dense sequential padded tensor offsets (as the upstream reader).
pub fn parse<'a>(data: &'a [u8], limits: &Limits) -> Result<Gguf<'a>> {
    let mut r = Reader {
        data,
        pos: 0,
        limits,
        values: 0,
    };
    if r.take(4)? != b"GGUF" {
        return Err(Error::Invalid("magic"));
    }
    let version = r.u32()?;
    if !matches!(version, 2 | 3) {
        return Err(Error::UnsupportedVersion(version));
    }
    let nt = r.size()?;
    let nk = r.size()?;
    if nt > limits.max_tensors {
        return Err(Error::Limit("tensors"));
    }
    if nk > limits.max_metadata {
        return Err(Error::Limit("metadata"));
    }
    let mut metadata = BTreeMap::new();
    for _ in 0..nk {
        let key = r.string()?;
        if key.is_empty() || key.contains('\0') {
            return Err(Error::Invalid("empty key"));
        }
        let kind = r.u32()?;
        let value = r.value(kind, true)?;
        if metadata.insert(key, value).is_some() {
            return Err(Error::Invalid("duplicate key"));
        }
    }
    let alignment = match metadata.get("general.alignment") {
        None => 32,
        Some(Value::U32(a)) => *a as usize,
        _ => return Err(Error::Invalid("alignment type")),
    };
    if !alignment.is_power_of_two() {
        return Err(Error::Invalid("alignment"));
    }
    let mut descriptors = Vec::new();
    descriptors
        .try_reserve_exact(nt)
        .map_err(|_| Error::Limit("allocation"))?;
    let mut names = std::collections::BTreeSet::new();
    let mut expected = 0usize;
    for _ in 0..nt {
        let name = r.string()?;
        if name.is_empty() || name.contains('\0') || name.len() >= 64 || !names.insert(name) {
            return Err(Error::Invalid("tensor name"));
        }
        let rank = r.u32()?;
        if !(1..=4).contains(&rank) {
            return Err(Error::Invalid("rank"));
        }
        let mut dimensions = Vec::with_capacity(rank as usize);
        let mut elements = 1usize;
        for _ in 0..rank {
            let dim = r.size()?;
            if dim == 0 || dim > i64::MAX as usize {
                return Err(Error::Invalid("dimension"));
            }
            elements = elements.checked_mul(dim).ok_or(Error::Overflow)?;
            if elements > i64::MAX as usize {
                return Err(Error::Overflow);
            }
            dimensions.push(dim);
        }
        let dtype = Type::parse(r.u32()?)?;
        let (block, bytes_per) = dtype.block();
        if dimensions[0] % block != 0 {
            return Err(Error::Invalid("block dimension"));
        }
        let bytes = (elements / block)
            .checked_mul(bytes_per)
            .ok_or(Error::Overflow)?;
        let offset = r.size()?;
        if offset != expected {
            return Err(Error::Invalid("tensor offset"));
        }
        expected = expected
            .checked_add(pad(bytes, alignment)?)
            .ok_or(Error::Overflow)?;
        descriptors.push(Descriptor {
            name,
            dimensions,
            dtype,
            offset,
            elements,
            bytes,
        });
    }
    let data_offset = if nt == 0 {
        r.pos
    } else {
        pad(r.pos, alignment)?
    };
    let end = data_offset.checked_add(expected).ok_or(Error::Overflow)?;
    if end > data.len() {
        return Err(Error::Truncated);
    }
    if data_offset > limits.max_header_bytes {
        return Err(Error::Limit("header bytes"));
    }
    Ok(Gguf {
        version,
        metadata,
        alignment,
        data_offset,
        descriptors,
        data,
        max_elements: limits.max_elements,
    })
}
