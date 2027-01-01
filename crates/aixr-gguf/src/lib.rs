//! Bounded little-endian GGUF v2/v3 reader. Tensor dimensions are stored in GGML
//! order (fastest dimension first), not conventional row-major shape order.
use aixr_precision::{Bf16, F16};
use std::collections::BTreeMap;
pub mod convert;
pub mod encoder;
mod iqgrid;
mod kblocks;
mod lowbit;
pub use iqgrid::IqGridBlock;
pub use lowbit::LowBitBlock;
mod mapped;
pub mod writer;
pub use kblocks::KBlock;
pub use mapped::MappedFiles;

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
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Bf16,
    Tq1_0,
    Tq2_0,
    Ptq1_0,
    Iq4Nl,
    Iq4Xs,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq3S,
    Iq2S,
    Iq1M,
}
impl Type {
    fn parse(n: u32) -> Result<Self> {
        match n {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            30 => Ok(Self::Bf16),
            34 => Ok(Self::Tq1_0),
            35 => Ok(Self::Tq2_0),
            143 => Ok(Self::Ptq1_0),
            20 => Ok(Self::Iq4Nl),
            23 => Ok(Self::Iq4Xs),
            16 => Ok(Self::Iq2Xxs),
            17 => Ok(Self::Iq2Xs),
            18 => Ok(Self::Iq3Xxs),
            19 => Ok(Self::Iq1S),
            21 => Ok(Self::Iq3S),
            22 => Ok(Self::Iq2S),
            29 => Ok(Self::Iq1M),

            _ => Err(Error::UnsupportedType(n)),
        }
    }
    pub fn is_k_quantized(self) -> bool {
        matches!(
            self,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K
        )
    }
    pub fn is_lowbit(self) -> bool {
        matches!(
            self,
            Self::Tq1_0 | Self::Tq2_0 | Self::Ptq1_0 | Self::Iq4Nl | Self::Iq4Xs
        )
    }
    pub fn is_iqgrid(self) -> bool {
        matches!(
            self,
            Self::Iq2Xxs
                | Self::Iq2Xs
                | Self::Iq3Xxs
                | Self::Iq1S
                | Self::Iq3S
                | Self::Iq2S
                | Self::Iq1M
        )
    }
    pub fn is_quantized(self) -> bool {
        self.is_k_quantized()
            || self.is_lowbit()
            || self.is_iqgrid()
            || matches!(self, Self::Q4_0 | Self::Q8_0)
    }
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q8_0 => (32, 34),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::Tq1_0 => (256, 54),
            Self::Tq2_0 => (256, 66),
            Self::Ptq1_0 => (128, 28),
            Self::Iq4Nl => (32, 18),
            Self::Iq4Xs => (256, 136),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq3Xxs => (256, 98),
            Self::Iq1S => (256, 50),
            Self::Iq3S => (256, 110),
            Self::Iq2S => (256, 82),
            Self::Iq1M => (256, 56),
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
    payloads: Vec<&'a [u8]>,
    index: BTreeMap<&'a str, usize>,
    shard_indices: Vec<usize>,
    shard_count: usize,
    max_elements: usize,
    borrowed_index: bool,
}
impl<'a> Gguf<'a> {
    /// Whether this is a virtual borrowed tensor set, not an on-disk GGUF layout.
    pub fn is_borrowed_index(&self) -> bool {
        self.borrowed_index
    }
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }
    pub fn descriptors(&self) -> &[Descriptor<'a>] {
        &self.descriptors
    }
    /// The offset above is only the first file's payload origin. Descriptor
    /// offsets in a sharded container are relative to their individual file.
    pub fn shard_count(&self) -> usize {
        self.shard_count
    }
    pub fn tensor_shard(&self, name: &str) -> Result<usize> {
        let i = *self.index.get(name).ok_or(Error::MissingTensor)?;
        Ok(self.shard_indices[i])
    }
    pub fn tensor(&self, name: &str) -> Result<TensorData<'a, '_>> {
        let index = *self.index.get(name).ok_or(Error::MissingTensor)?;
        Ok(TensorData {
            descriptor: &self.descriptors[index],
            bytes: self.payloads[index],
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
            Type::Q2K | Type::Q3K | Type::Q4K | Type::Q5K | Type::Q6K | Type::Q8K => {
                for b in self.bytes.chunks_exact(self.descriptor.dtype.block().1) {
                    out.extend(KBlock::new(self.descriptor.dtype, b)?.values());
                }
            }
            Type::Iq2Xxs
            | Type::Iq2Xs
            | Type::Iq3Xxs
            | Type::Iq1S
            | Type::Iq3S
            | Type::Iq2S
            | Type::Iq1M => {
                for b in self.bytes.chunks_exact(self.descriptor.dtype.block().1) {
                    out.extend(IqGridBlock::new(self.descriptor.dtype, b)?.values());
                }
            }
            Type::Tq1_0 | Type::Tq2_0 | Type::Ptq1_0 | Type::Iq4Nl | Type::Iq4Xs => {
                for b in self.bytes.chunks_exact(self.descriptor.dtype.block().1) {
                    out.extend(LowBitBlock::new(self.descriptor.dtype, b)?.values());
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
    let mut payloads = Vec::new();
    payloads
        .try_reserve_exact(nt)
        .map_err(|_| Error::Limit("allocation"))?;
    let mut index = BTreeMap::new();
    for (i, d) in descriptors.iter().enumerate() {
        let start = data_offset.checked_add(d.offset).ok_or(Error::Overflow)?;
        let end = start.checked_add(d.bytes).ok_or(Error::Overflow)?;
        payloads.push(data.get(start..end).ok_or(Error::Truncated)?);
        index.insert(d.name, i);
    }
    let mut shard_indices = Vec::new();
    shard_indices
        .try_reserve_exact(nt)
        .map_err(|_| Error::Limit("allocation"))?;
    shard_indices.resize(nt, 0);
    Ok(Gguf {
        version,
        metadata,
        alignment,
        data_offset,
        descriptors,
        payloads,
        index,
        shard_indices,
        shard_count: 1,
        max_elements: limits.max_elements,
        borrowed_index: false,
    })
}

/// A strict numbered GGUF shard set. Zero-copy payloads remain borrowed from
/// the exact input slices. No implicit filename search, override, or
/// acceptance of missing weights. Standard gguf-split stores model metadata
/// in shard zero, and only split bookkeeping in subsidiary shards.
pub fn parse_shards<'a>(
    files: &[&'a [u8]],
    limits: &Limits,
    max_shards: usize,
    max_file_bytes: usize,
) -> Result<Gguf<'a>> {
    if files.len() < 2 || files.len() > max_shards || files.len() > u16::MAX as usize {
        return Err(Error::Limit("shards"));
    }
    let total_file = files
        .iter()
        .try_fold(0usize, |a, b| a.checked_add(b.len()).ok_or(Error::Overflow))?;
    if total_file > max_file_bytes {
        return Err(Error::Limit("shard file bytes"));
    }
    let mut first = parse(files[0], limits)?;
    let split_info = |g: &Gguf<'_>| -> Result<(usize, usize, usize)> {
        match (
            g.metadata.get("split.no"),
            g.metadata.get("split.count"),
            g.metadata.get("split.tensors.count"),
        ) {
            (Some(Value::U16(i)), Some(Value::U16(n)), Some(Value::I32(t))) if *t > 0 => {
                Ok((*i as usize, *n as usize, *t as usize))
            }
            _ => Err(Error::Invalid("split metadata")),
        }
    };
    let (i, n, declared) = split_info(&first)?;
    if i != 0
        || n != files.len()
        || declared > limits.max_tensors
        || first.descriptors.len() > declared
    {
        return Err(Error::Invalid("split count/order"));
    }
    let mut total_header = first.data_offset;
    for (i, file) in files.iter().enumerate().skip(1) {
        let next = parse(file, limits)?;
        if split_info(&next)? != (i, n, declared)
            || next.version != first.version
            || next.metadata.keys().any(|k| {
                !matches!(
                    *k,
                    "split.no" | "split.count" | "split.tensors.count" | "general.alignment"
                )
            })
            || next.descriptors.is_empty()
        {
            return Err(Error::Invalid("split metadata/order"));
        }
        total_header = total_header
            .checked_add(next.data_offset)
            .ok_or(Error::Overflow)?;
        if total_header > limits.max_header_bytes {
            return Err(Error::Limit("aggregate shard header"));
        }
        let n_desc = next.descriptors.len();
        let total = first
            .descriptors
            .len()
            .checked_add(n_desc)
            .ok_or(Error::Overflow)?;
        if total > declared {
            return Err(Error::Invalid("split tensor count"));
        }
        first
            .descriptors
            .try_reserve_exact(n_desc)
            .map_err(|_| Error::Limit("allocation"))?;
        first
            .payloads
            .try_reserve_exact(n_desc)
            .map_err(|_| Error::Limit("allocation"))?;
        first
            .shard_indices
            .try_reserve_exact(n_desc)
            .map_err(|_| Error::Limit("allocation"))?;
        for (d, p) in next.descriptors.into_iter().zip(next.payloads) {
            if first.index.contains_key(d.name) {
                return Err(Error::Invalid("duplicate shard tensor"));
            }
            first.index.insert(d.name, first.descriptors.len());
            first.descriptors.push(d);
            first.payloads.push(p);
            first.shard_indices.push(i);
        }
    }
    if first.descriptors.len() != declared {
        return Err(Error::Invalid("missing shard tensors"));
    }
    for key in ["split.no", "split.count", "split.tensors.count"] {
        first.metadata.remove(key);
    }
    first.shard_count = files.len();
    Ok(first)
}

/// Borrowed descriptor and slice index used by native model importers. This
/// is a logical tensor set, not a parsed GGUF file; metadata consumers must
/// explicitly account for the source architecture/layout convention.
pub struct BorrowedTensor<'a> {
    pub name: &'a str,
    pub dimensions: Vec<usize>,
    pub dtype: Type,
    pub bytes: &'a [u8],
}
/// Validate every descriptor and byte count without copying source storage.
/// The resulting index is intentionally not eligible for GGUF serialization
/// or quantization until the importer applies any layout conversion.
pub fn borrowed_tensor_index<'a>(
    metadata: BTreeMap<&'a str, Value<'a>>,
    tensors: Vec<BorrowedTensor<'a>>,
    limits: &Limits,
) -> Result<Gguf<'a>> {
    if tensors.len() > limits.max_tensors || metadata.len() > limits.max_metadata {
        return Err(Error::Limit("borrowed source metadata"));
    }
    let mut descriptors = Vec::new();
    let mut payloads = Vec::new();
    let mut index = BTreeMap::new();
    descriptors
        .try_reserve_exact(tensors.len())
        .map_err(|_| Error::Limit("allocation"))?;
    payloads
        .try_reserve_exact(tensors.len())
        .map_err(|_| Error::Limit("allocation"))?;
    let mut offset = 0usize;
    for t in tensors {
        if t.name.is_empty()
            || t.name.contains('\0')
            || t.name.len() >= 64
            || !(1..=4).contains(&t.dimensions.len())
            || index.insert(t.name, descriptors.len()).is_some()
        {
            return Err(Error::Invalid("borrowed tensor descriptor"));
        }
        let elements = t.dimensions.iter().try_fold(1usize, |n, &d| {
            if d == 0 {
                return Err(Error::Invalid("borrowed tensor dimension"));
            }
            n.checked_mul(d).ok_or(Error::Overflow)
        })?;
        if elements > limits.max_elements {
            return Err(Error::Limit("borrowed tensor elements"));
        }
        let (n, b) = t.dtype.block();
        if !t.dimensions[0].is_multiple_of(n)
            || (elements / n).checked_mul(b).ok_or(Error::Overflow)? != t.bytes.len()
        {
            return Err(Error::Invalid("borrowed tensor byte length"));
        }
        descriptors.push(Descriptor {
            name: t.name,
            dimensions: t.dimensions,
            dtype: t.dtype,
            offset,
            elements,
            bytes: t.bytes.len(),
        });
        offset = offset.checked_add(t.bytes.len()).ok_or(Error::Overflow)?;
        payloads.push(t.bytes);
    }
    let shard_indices = vec![0; descriptors.len()];
    Ok(Gguf {
        version: 3,
        metadata,
        alignment: 1,
        data_offset: 0,
        descriptors,
        payloads,
        index,
        shard_indices,
        shard_count: 1,
        max_elements: limits.max_elements,
        borrowed_index: true,
    })
}
