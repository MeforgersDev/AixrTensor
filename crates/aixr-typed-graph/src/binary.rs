//! Canonical portable binary tensor sets. Unlike typed JSON, native IEEE
//! payloads remain exact, including signaling NaN bits. Arithmetic follows
//! native backend behavior; this format never promises NaN payload propagation
//! through arithmetic. Shape/id/count/byte limits apply before allocation.
use crate::{bad, DType, Limits, Result};
use std::collections::BTreeMap;

/// Raw little-endian scalar bytes in logical row-major order. BOOL uses
/// canonical one-byte 0/1. This is an owned interchange representation,
/// independent from native backend layout and from JSON FloatScalar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryLiteral {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub bytes: Vec<u8>,
}
pub type BinaryTensorSet = BTreeMap<String, BinaryLiteral>;
pub const MAGIC: [u8; 8] = *b"AXTBIN01";

fn code(d: DType) -> u8 {
    match d {
        DType::F32 => 1,
        DType::F64 => 2,
        DType::I32 => 3,
        DType::I64 => 4,
        DType::U8 => 5,
        DType::Bool => 6,
    }
}
fn dtype(v: u8) -> Result<DType> {
    Ok(match v {
        1 => DType::F32,
        2 => DType::F64,
        3 => DType::I32,
        4 => DType::I64,
        5 => DType::U8,
        6 => DType::Bool,
        _ => return Err(bad("unsupported binary dtype code")),
    })
}
fn check_id(id: &str, limits: &Limits) -> Result<()> {
    if id.is_empty() || id.len() > limits.max_id_bytes || id.contains('\0') {
        Err(bad("invalid binary tensor identifier"))
    } else {
        Ok(())
    }
}
fn span(shape: &[usize], dtype: DType, limits: &Limits) -> Result<usize> {
    if shape.len() > limits.max_rank || shape.iter().any(|&d| d > limits.max_elements) {
        return Err(bad("binary shape rank or axis limit"));
    }
    let n = aixr_core::Layout::checked_numel(shape)?;
    if n > limits.max_elements {
        return Err(bad("binary element limit"));
    }
    n.checked_mul(dtype.bytes())
        .ok_or_else(|| bad("binary tensor byte overflow"))
}
pub(crate) fn check_literal(lit: &BinaryLiteral, limits: &Limits) -> Result<()> {
    if lit.bytes.len() != span(&lit.shape, lit.dtype, limits)? {
        return Err(bad("binary tensor payload byte count mismatch"));
    }
    if lit.dtype == DType::Bool && lit.bytes.iter().any(|&v| v > 1) {
        return Err(bad("binary BOOL must be canonical 0 or 1"));
    }
    Ok(())
}
fn checked_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| bad("binary size overflow"))
}
fn check_count(n: usize, limits: &Limits) -> Result<()> {
    if n > limits.max_inputs.max(limits.max_outputs) || n > u32::MAX as usize {
        return Err(bad("binary tensor count limit"));
    }
    Ok(())
}
pub fn encode_binary(set: &BinaryTensorSet, limits: &Limits) -> Result<Vec<u8>> {
    check_count(set.len(), limits)?;
    let mut total = 12usize;
    let mut logical = 0usize;
    for (id, value) in set {
        check_id(id, limits)?;
        check_literal(value, limits)?;
        let id_width = u32::try_from(id.len()).map_err(|_| bad("binary id overflow"))?;
        let rank = u8::try_from(value.shape.len()).map_err(|_| bad("binary rank overflow"))?;
        total = checked_add(total, 16)?;
        total = checked_add(total, id_width as usize)?;
        total = checked_add(total, usize::from(rank) * 8)?;
        total = checked_add(total, value.bytes.len())?;
        logical = checked_add(logical, value.bytes.len())?;
        if total > limits.max_file_bytes || logical > limits.max_logical_bytes {
            return Err(bad("binary set byte budget"));
        }
    }
    if total > limits.max_file_bytes {
        return Err(bad("binary set header byte budget"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| bad("binary output allocation failed"))?;
    out.extend(MAGIC);
    out.extend((set.len() as u32).to_le_bytes());
    for (id, value) in set {
        out.extend((id.len() as u32).to_le_bytes());
        out.push(code(value.dtype));
        out.push(value.shape.len() as u8);
        out.extend([0, 0]);
        out.extend(
            u64::try_from(value.bytes.len())
                .map_err(|_| bad("payload too large"))?
                .to_le_bytes(),
        );
        out.extend(id.as_bytes());
        for &d in &value.shape {
            out.extend(
                u64::try_from(d)
                    .map_err(|_| bad("dimension too large"))?
                    .to_le_bytes(),
            );
        }
        out.extend(&value.bytes);
    }
    Ok(out)
}
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        if len > self.0.len() {
            return Err(bad("truncated binary tensor set"));
        }
        let (item, rest) = self.0.split_at(len);
        self.0 = rest;
        Ok(item)
    }
    fn u64(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            .map_err(|_| bad("binary field exceeds usize"))
    }
    fn u32(&mut self) -> Result<usize> {
        usize::try_from(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
            .map_err(|_| bad("binary field exceeds usize"))
    }
}
pub fn decode_binary(bytes: &[u8], limits: &Limits) -> Result<BinaryTensorSet> {
    if bytes.len() > limits.max_file_bytes {
        return Err(bad("binary file byte limit"));
    }
    let mut r = Reader(bytes);
    if r.take(8)? != MAGIC {
        return Err(bad("unsupported binary tensor set version"));
    }
    let count = r.u32()?;
    check_count(count, limits)?;
    let mut out: BinaryTensorSet = BTreeMap::new();
    let mut logical = 0usize;
    for _ in 0..count {
        let name_len = r.u32()?;
        let header = r.take(4)?;
        let dtype = dtype(header[0])?;
        let rank = usize::from(header[1]);
        if header[2..] != [0, 0] || rank > limits.max_rank || name_len > limits.max_id_bytes {
            return Err(bad("reserved flag, rank or id limit"));
        }
        let payload = r.u64()?;
        let id = std::str::from_utf8(r.take(name_len)?).map_err(|_| bad("binary id UTF-8"))?;
        check_id(id, limits)?;
        // BTreeMap order is the wire order. Rejecting noncanonical order also
        // excludes duplicate identifiers before allocating their data.
        if out
            .last_key_value()
            .is_some_and(|(last, _)| last.as_str() >= id)
        {
            return Err(bad("binary tensor ids must be strictly sorted"));
        }
        let shape = (0..rank).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
        if span(&shape, dtype, limits)? != payload {
            return Err(bad("binary payload size does not match tensor shape"));
        }
        logical = checked_add(logical, payload)?;
        if logical > limits.max_logical_bytes {
            return Err(bad("binary logical byte limit"));
        }
        let raw = r.take(payload)?;
        if dtype == DType::Bool && raw.iter().any(|&v| v > 1) {
            return Err(bad("noncanonical BOOL byte"));
        }
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(payload)
            .map_err(|_| bad("binary payload allocation failed"))?;
        owned.extend_from_slice(raw);
        out.insert(
            id.to_owned(),
            BinaryLiteral {
                shape,
                dtype,
                bytes: owned,
            },
        );
    }
    if !r.0.is_empty() {
        return Err(bad("trailing binary tensor data"));
    }
    Ok(out)
}
