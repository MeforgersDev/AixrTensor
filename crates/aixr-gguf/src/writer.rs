//! Bounded streaming GGUF v3 serializer, preserving floating metadata bits.
//! Tensor descriptors and offsets are independently computed; no input
//! container offsets or padding bytes are trusted by the writer.
use crate::{Error, Gguf, Limits, Result, Type, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

impl Type {
    pub fn wire_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Bf16 => 30,
            Self::Tq1_0 => 34,
            Self::Tq2_0 => 35,
            Self::Ptq1_0 => 143,
            Self::Iq4Nl => 20,
            Self::Iq4Xs => 23,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq1M => 29,
        }
    }
}
impl Value<'_> {
    pub fn wire_kind(&self) -> u32 {
        match self {
            Self::U8(_) => 0,
            Self::I8(_) => 1,
            Self::U16(_) => 2,
            Self::I16(_) => 3,
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::F32(_) => 6,
            Self::Bool(_) => 7,
            Self::String(_) => 8,
            Self::Array { .. } => 9,
            Self::U64(_) => 10,
            Self::I64(_) => 11,
            Self::F64(_) => 12,
        }
    }
}
#[derive(Debug)]
pub enum WriteError {
    Format(Error),
    Io(std::io::Error),
    PayloadLength {
        tensor: String,
        expected: usize,
        actual: usize,
    },
}
impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for WriteError {}
impl From<Error> for WriteError {
    fn from(e: Error) -> Self {
        Self::Format(e)
    }
}
impl From<std::io::Error> for WriteError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
pub type WriteResult<T> = std::result::Result<T, WriteError>;

#[derive(Debug, Clone)]
pub struct TensorSpec<'a> {
    pub name: &'a str,
    pub dimensions: Vec<usize>,
    pub dtype: Type,
}
#[derive(Debug)]
pub struct WritePlan<'a> {
    pub(crate) specs: Vec<TensorSpec<'a>>,
    sizes: Vec<usize>,
    pub(crate) header: Vec<u8>,
    alignment: usize,
    total_bytes: usize,
}
impl WritePlan<'_> {
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }
    pub fn header_bytes(&self) -> usize {
        self.header.len()
    }
    pub fn tensor_bytes(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.sizes.iter().copied()
    }
}
struct Header<'a> {
    bytes: Vec<u8>,
    limits: &'a Limits,
    values: usize,
}
impl Header<'_> {
    fn raw(&mut self, x: &[u8]) -> Result<()> {
        let n = self
            .bytes
            .len()
            .checked_add(x.len())
            .ok_or(Error::Overflow)?;
        if n > self.limits.max_header_bytes {
            return Err(Error::Limit("header bytes"));
        }
        self.bytes
            .try_reserve(x.len())
            .map_err(|_| Error::Limit("allocation"))?;
        self.bytes.extend_from_slice(x);
        Ok(())
    }
    fn u32(&mut self, n: u32) -> Result<()> {
        self.raw(&n.to_le_bytes())
    }
    fn size(&mut self, n: usize) -> Result<()> {
        self.raw(&u64::try_from(n).map_err(|_| Error::Overflow)?.to_le_bytes())
    }
    fn string(&mut self, s: &str) -> Result<()> {
        if s.len() > self.limits.max_string {
            return Err(Error::Limit("string"));
        }
        self.size(s.len())?;
        self.raw(s.as_bytes())
    }
    fn value(&mut self, v: &Value<'_>, kind: u32, allow_array: bool) -> Result<()> {
        self.values = self.values.checked_add(1).ok_or(Error::Overflow)?;
        if self.values > self.limits.max_values {
            return Err(Error::Limit("metadata values"));
        }
        if kind != v.wire_kind() {
            return Err(Error::Invalid("array value type"));
        }
        match v {
            Value::U8(x) => self.raw(&[*x]),
            Value::I8(x) => self.raw(&[*x as u8]),
            Value::U16(x) => self.raw(&x.to_le_bytes()),
            Value::I16(x) => self.raw(&x.to_le_bytes()),
            Value::U32(x) => self.raw(&x.to_le_bytes()),
            Value::I32(x) => self.raw(&x.to_le_bytes()),
            Value::U64(x) => self.raw(&x.to_le_bytes()),
            Value::I64(x) => self.raw(&x.to_le_bytes()),
            Value::F32(x) => self.raw(&x.to_bits().to_le_bytes()),
            Value::F64(x) => self.raw(&x.to_bits().to_le_bytes()),
            Value::Bool(x) => self.raw(&[u8::from(*x)]),
            Value::String(x) => self.string(x),
            Value::Array { kind, items } => {
                if !allow_array || *kind == 9 || *kind > 12 {
                    return Err(Error::Invalid("array type"));
                }
                if items.len() > self.limits.max_values - self.values {
                    return Err(Error::Limit("metadata values"));
                }
                self.u32(*kind)?;
                self.size(items.len())?;
                for item in items {
                    self.value(item, *kind, false)?;
                }
                Ok(())
            }
        }
    }
    fn zero_to(&mut self, n: usize) -> Result<()> {
        if n > self.limits.max_header_bytes {
            return Err(Error::Limit("header bytes"));
        }
        self.bytes
            .try_reserve(n - self.bytes.len())
            .map_err(|_| Error::Limit("allocation"))?;
        self.bytes.resize(n, 0);
        Ok(())
    }
}
pub(crate) fn padded(n: usize, a: usize) -> Result<usize> {
    n.checked_add(a - 1)
        .map(|x| x & !(a - 1))
        .ok_or(Error::Overflow)
}
pub fn plan<'a>(
    metadata: &BTreeMap<&str, Value<'_>>,
    specs: Vec<TensorSpec<'a>>,
    limits: &Limits,
    max_output_bytes: usize,
) -> Result<WritePlan<'a>> {
    if metadata.len() > limits.max_metadata {
        return Err(Error::Limit("metadata"));
    }
    if specs.len() > limits.max_tensors {
        return Err(Error::Limit("tensors"));
    }
    let alignment = match metadata.get("general.alignment") {
        None => 32,
        Some(Value::U32(a)) if a.is_power_of_two() => *a as usize,
        _ => return Err(Error::Invalid("alignment")),
    };
    let mut h = Header {
        bytes: Vec::new(),
        limits,
        values: 0,
    };
    h.raw(b"GGUF")?;
    h.u32(3)?;
    h.size(specs.len())?;
    h.size(metadata.len())?;
    for (k, v) in metadata {
        if k.is_empty() || k.contains('\0') {
            return Err(Error::Invalid("metadata key"));
        }
        h.string(k)?;
        h.u32(v.wire_kind())?;
        h.value(v, v.wire_kind(), true)?;
    }
    let mut names = BTreeSet::new();
    let mut sizes = Vec::new();
    sizes
        .try_reserve_exact(specs.len())
        .map_err(|_| Error::Limit("allocation"))?;
    let mut offset = 0usize;
    for t in &specs {
        if t.name.is_empty()
            || t.name.len() >= 64
            || t.name.contains('\0')
            || !names.insert(t.name)
            || !(1..=4).contains(&t.dimensions.len())
        {
            return Err(Error::Invalid("tensor header"));
        }
        let n = t.dimensions.iter().try_fold(1usize, |a, &d| {
            if d == 0 || d > i64::MAX as usize {
                return Err(Error::Invalid("dimension"));
            }
            let x = a.checked_mul(d).ok_or(Error::Overflow)?;
            if x > i64::MAX as usize {
                return Err(Error::Overflow);
            }
            Ok(x)
        })?;
        if n > limits.max_elements {
            return Err(Error::Limit("tensor elements"));
        }
        let (block, size) = t.dtype.block();
        if t.dimensions[0] % block != 0 {
            return Err(Error::Invalid("block dimension"));
        }
        let bytes = (n / block).checked_mul(size).ok_or(Error::Overflow)?;
        h.string(t.name)?;
        h.u32(t.dimensions.len() as u32)?;
        for d in &t.dimensions {
            h.size(*d)?;
        }
        h.u32(t.dtype.wire_id())?;
        h.size(offset)?;
        offset = offset
            .checked_add(padded(bytes, alignment)?)
            .ok_or(Error::Overflow)?;
        if offset > max_output_bytes {
            return Err(Error::Limit("output bytes"));
        }
        sizes.push(bytes);
    }
    if !specs.is_empty() {
        h.zero_to(padded(h.bytes.len(), alignment)?)?;
    }
    let total_bytes = h.bytes.len().checked_add(offset).ok_or(Error::Overflow)?;
    if total_bytes > max_output_bytes {
        return Err(Error::Limit("output bytes"));
    }
    Ok(WritePlan {
        specs,
        sizes,
        header: h.bytes,
        alignment,
        total_bytes,
    })
}
struct ExactWriter<'a, W> {
    inner: &'a mut W,
    expected: usize,
    actual: usize,
}
impl<W: Write> Write for ExactWriter<'_, W> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if b.len() > self.expected - self.actual {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "oversized tensor payload",
            ));
        }
        let n = self.inner.write(b)?;
        self.actual += n;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}
impl WritePlan<'_> {
    /// Stream payloads into a sink. Err means an incomplete stream; use
    /// write_atomic for filesystem publication.
    pub fn write_to<W: Write>(
        &self,
        mut sink: W,
        mut payload: impl FnMut(&TensorSpec<'_>, &mut dyn Write) -> WriteResult<()>,
    ) -> WriteResult<()> {
        sink.write_all(&self.header)?;
        for (t, &size) in self.specs.iter().zip(&self.sizes) {
            let mut exact = ExactWriter {
                inner: &mut sink,
                expected: size,
                actual: 0,
            };
            payload(t, &mut exact)?;
            if exact.actual != size {
                return Err(WriteError::PayloadLength {
                    tensor: t.name.to_string(),
                    expected: size,
                    actual: exact.actual,
                });
            }
            let mut pad = padded(size, self.alignment)? - size;
            let zeros = [0u8; 8192];
            while pad > 0 {
                let n = pad.min(zeros.len());
                sink.write_all(&zeros[..n])?;
                pad -= n;
            }
        }
        sink.flush()?;
        Ok(())
    }
    /// Stage a fully written/synced file in the output's parent directory,
    /// then hard-link it without replacement. Existing files, including
    /// symlinks, are never overwritten. Unsupported filesystem hard links
    /// fail explicitly. Atomic visibility, not crash-durable directory sync
    /// on all filesystems.
    pub fn write_atomic(
        &self,
        path: &Path,
        payload: impl FnMut(&TensorSpec<'_>, &mut dyn Write) -> WriteResult<()>,
    ) -> WriteResult<()> {
        publish_atomic(path, |f| self.write_to(std::io::BufWriter::new(f), payload))
    }
}
static TEMP: AtomicU64 = AtomicU64::new(0);
struct Cleanup(PathBuf);
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
fn create_temp(parent: &Path) -> std::io::Result<(File, Cleanup)> {
    for _ in 0..128 {
        let nonce = TEMP.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(".aixr-gguf-{}-{nonce}.partial", std::process::id()));
        let mut o = OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        match o.open(&path) {
            Ok(f) => return Ok((f, Cleanup(path))),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "temp filename collision",
    ))
}
pub(crate) fn publish_atomic(
    path: &Path,
    produce: impl FnOnce(&mut File) -> WriteResult<()>,
) -> WriteResult<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let (mut file, temp) = create_temp(parent)?;
    produce(&mut file)?;
    file.sync_all()?;
    drop(file);
    fs::hard_link(&temp.0, path)?;
    Ok(())
}
/// Repack a verified standalone or joined shard container, preserving every
/// descriptor's logical shape, dtype, untouched payload bits and metadata.
pub fn repack(
    g: &Gguf<'_>,
    path: &Path,
    limits: &Limits,
    max_output_bytes: usize,
) -> WriteResult<()> {
    if g.is_borrowed_index() {
        return Err(Error::Invalid("borrowed layout needs explicit conversion").into());
    }
    if g.metadata.keys().any(|k| k.starts_with("split.")) {
        return Err(Error::Invalid("unjoined shard metadata").into());
    }
    let p = plan(
        &g.metadata,
        g.descriptors()
            .iter()
            .map(|d| TensorSpec {
                name: d.name,
                dimensions: d.dimensions.clone(),
                dtype: d.dtype,
            })
            .collect(),
        limits,
        max_output_bytes,
    )?;
    p.write_atomic(path, |t, w| {
        w.write_all(g.tensor(t.name)?.bytes())?;
        Ok(())
    })
}
