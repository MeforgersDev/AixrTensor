//! Strict resident per-row symmetric Q8/Q4 cache storage.
//! Each row owns one f32 scale and ceil(width/(32/bits)) raw code words.
//! The type prevents treating packed words as F32 activations.
use super::{groups_for, VulkanBackend};
use crate::{pipeline::Kernel, Error, GpuBuffer, Result, TransferBudget};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedKvFormat {
    Q8,
    Q4,
}
impl PackedKvFormat {
    pub fn bits(self) -> u32 {
        match self {
            Self::Q8 => 8,
            Self::Q4 => 4,
        }
    }
    pub fn row_bytes(self, width: usize) -> Result<usize> {
        if width == 0 {
            return Err(Error::InvalidShape("zero packed KV width".into()));
        }
        width
            .div_ceil((32 / self.bits()) as usize)
            .checked_add(1)
            .and_then(|w| w.checked_mul(4))
            .ok_or(Error::Overflow)
    }
}
#[derive(Clone)]
pub struct GpuPackedKv {
    words: GpuBuffer,
    rows: usize,
    width: usize,
    format: PackedKvFormat,
}
impl GpuPackedKv {
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn format(&self) -> PackedKvFormat {
        self.format
    }
    pub fn payload_bytes(&self) -> u64 {
        self.words.logical_bytes()
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.words.allocation_bytes()
    }
}
fn geometry(rows: usize, width: usize, format: PackedKvFormat) -> Result<([u32; 4], usize, usize)> {
    if rows == 0 || width == 0 {
        return Err(Error::InvalidShape("empty packed KV matrix".into()));
    }
    let stride = format.row_bytes(width)? / 4;
    let dense = rows.checked_mul(width).ok_or(Error::Overflow)?;
    let packed = rows.checked_mul(stride).ok_or(Error::Overflow)?;
    u32::try_from(dense).map_err(|_| Error::Overflow)?;
    u32::try_from(packed).map_err(|_| Error::Overflow)?;
    Ok((
        [rows as u32, width as u32, format.bits(), stride as u32],
        dense,
        packed,
    ))
}
impl VulkanBackend {
    /// Quantize finite resident F32 data directly to device-local packed
    /// rows. The only readback is the ordinary native finite guard.
    pub fn pack_kv_rows(
        &self,
        input: &GpuBuffer,
        rows: usize,
        width: usize,
        format: PackedKvFormat,
    ) -> Result<GpuPackedKv> {
        self.check(input)?;
        let (params, dense, packed) = geometry(rows, width, format)?;
        if input.len() != dense {
            return Err(Error::InvalidShape("packed KV input length".into()));
        }
        self.require_finite(input, "packed KV source")?;
        let words = self.empty_or_output(packed)?;
        self.dispatch(
            Kernel::PackedKvPack,
            input,
            input,
            &words,
            params,
            [groups_for(params[0], 64), 1, 1],
        )?;
        Ok(GpuPackedKv {
            words,
            rows,
            width,
            format,
        })
    }
    /// Exact raw-bit native concatenation of immutable packed rows. No
    /// decode/re-quantization, host copying, or F32 NaN canonicalization.
    pub fn concat_packed_kv(&self, a: &GpuPackedKv, b: &GpuPackedKv) -> Result<GpuPackedKv> {
        self.check(&a.words)?;
        self.check(&b.words)?;
        if a.width != b.width || a.format != b.format {
            return Err(Error::InvalidShape("packed KV concat layout".into()));
        }
        let rows = a.rows.checked_add(b.rows).ok_or(Error::Overflow)?;
        let (_, _, packed) = geometry(rows, a.width, a.format)?;
        let words = self.stack_device_buffers(&[&a.words, &b.words], TransferBudget::UNLIMITED)?;
        if words.len() != packed {
            return Err(Error::Internal("packed KV concat length".into()));
        }
        Ok(GpuPackedKv {
            words,
            rows,
            width: a.width,
            format: a.format,
        })
    }
    /// Exact immutable prefix copy for transactional rewind/fork.
    pub fn prefix_packed_kv(&self, input: &GpuPackedKv, rows: usize) -> Result<GpuPackedKv> {
        self.check(&input.words)?;
        if rows > input.rows {
            return Err(Error::InvalidShape("packed KV prefix bounds".into()));
        }
        let (_, _, packed) = geometry(rows, input.width, input.format)?;
        if rows == input.rows {
            return Ok(input.clone());
        }
        let words = self
            .copy_device_buffer(&input.words, 0..packed, TransferBudget::UNLIMITED)?
            .0;
        Ok(GpuPackedKv {
            words,
            rows,
            width: input.width,
            format: input.format,
        })
    }
    /// Explicit qualification conversion, never used by packed attention.
    pub fn decode_packed_kv(&self, input: &GpuPackedKv) -> Result<GpuBuffer> {
        self.check(&input.words)?;
        let (params, dense, packed) = geometry(input.rows, input.width, input.format)?;
        if input.words.len() != packed {
            return Err(Error::InvalidShape("packed KV payload length".into()));
        }
        let output = self.empty_or_output(dense)?;
        self.dispatch(
            Kernel::PackedKvDecode,
            &input.words,
            &input.words,
            &output,
            params,
            [groups_for(dense as u32, 64), 1, 1],
        )?;
        Ok(output)
    }
    /// Native GQA decode attention with all visible K rows. K/V codes
    /// are consumed directly by the shader, without constructing dense KV.
    /// This primitive covers finite equal-width K/V, no explicit mask.
    pub fn packed_kv_attention(
        &self,
        query: &GpuBuffer,
        key: &GpuPackedKv,
        value: &GpuPackedKv,
        query_rows: usize,
        scale: f32,
    ) -> Result<GpuBuffer> {
        self.packed_kv_attention_impl(query, key, value, query_rows, scale, false)
    }
    fn packed_kv_attention_impl(
        &self,
        query: &GpuBuffer,
        key: &GpuPackedKv,
        value: &GpuPackedKv,
        query_rows: usize,
        scale: f32,
        summary: bool,
    ) -> Result<GpuBuffer> {
        self.check(query)?;
        self.check(&key.words)?;
        self.check(&value.words)?;
        if key.rows != value.rows
            || key.width != value.width
            || key.format != value.format
            || query_rows == 0
            || !scale.is_finite()
            || scale <= 0.
        {
            return Err(Error::InvalidShape(
                "packed KV attention geometry or scale".into(),
            ));
        }
        let (params, _, packed) = geometry(key.rows, key.width, key.format)?;
        if key.words.len() != packed || value.words.len() != packed {
            return Err(Error::InvalidShape(
                "packed KV attention payload length".into(),
            ));
        }
        let output_count = query_rows.checked_mul(key.width).ok_or(Error::Overflow)?;
        u32::try_from(output_count).map_err(|_| Error::Overflow)?;
        if query.len() != output_count {
            return Err(Error::InvalidShape("packed KV query length".into()));
        }
        self.require_finite(query, "packed KV query")?;
        let output_stride = key
            .width
            .checked_add(if summary { 2 } else { 0 })
            .ok_or(Error::Overflow)?;
        let output_size = query_rows
            .checked_mul(output_stride)
            .ok_or(Error::Overflow)?;
        u32::try_from(output_size).map_err(|_| Error::Overflow)?;
        let output = self.empty_or_output(output_size)?;
        self.dispatch_allocations(
            Kernel::PackedKvAttention,
            &[
                &query.allocation,
                &key.words.allocation,
                &value.words.allocation,
            ],
            &output,
            &[
                params[0],
                params[1],
                params[2],
                params[3],
                scale.to_bits(),
                u32::from(summary),
            ],
            [
                u32::try_from(query_rows).map_err(|_| Error::Overflow)?,
                groups_for(params[1], 64),
                1,
            ],
        )?;
        self.require_finite(&output, "packed KV attention output")?;
        Ok(output)
    }
}

/// Validate the exact little-endian wire payload without allocating a GPU
/// buffer. Positive normal scales, symmetric signed codes and zero unused
/// tail lanes are part of the format contract.
pub fn validate_packed_kv_bytes(
    bytes: &[u8],
    rows: usize,
    width: usize,
    format: PackedKvFormat,
) -> Result<()> {
    let (_, _, packed) = geometry(rows, width, format)?;
    if packed.checked_mul(4).ok_or(Error::Overflow)? != bytes.len() {
        return Err(Error::InvalidShape("packed KV serialized size".into()));
    }
    let bits = format.bits();
    let per = (32 / bits) as usize;
    let mask = (1u32 << bits) - 1;
    let sign = 1i32 << (bits - 1);
    let stride = format.row_bytes(width)?;
    for row in bytes.chunks_exact(stride) {
        let scale = f32::from_le_bytes(row[..4].try_into().expect("checked stride"));
        if !scale.is_normal() || scale <= 0. {
            return Err(Error::InvalidShape("packed KV serialized scale".into()));
        }
        for (w, raw) in row[4..].as_chunks::<4>().0.iter().enumerate() {
            let word = u32::from_le_bytes(*raw);
            for lane in 0..per {
                let n = w
                    .checked_mul(per)
                    .and_then(|v| v.checked_add(lane))
                    .ok_or(Error::Overflow)?;
                let raw = (word >> (lane as u32 * bits)) & mask;
                if n >= width {
                    if raw != 0 {
                        return Err(Error::InvalidShape("packed KV noncanonical tail".into()));
                    }
                    continue;
                }
                let code = (raw as i32 ^ sign) - sign;
                if code == -sign || !(code as f32 * scale).is_finite() {
                    return Err(Error::InvalidShape(
                        "packed KV invalid code/scale product".into(),
                    ));
                }
            }
        }
    }
    Ok(())
}
impl VulkanBackend {
    /// Explicit checkpoint download of scale/code words. No dequantization.
    pub fn download_packed_kv_bytes(&self, input: &GpuPackedKv) -> Result<Vec<u8>> {
        self.check(&input.words)?;
        let words = self.download(&input.words)?;
        let mut out = Vec::new();
        out.try_reserve_exact(words.len().checked_mul(4).ok_or(Error::Overflow)?)
            .map_err(|e| Error::Internal(format!("packed KV export allocation: {e}")))?;
        for word in words {
            out.extend_from_slice(&word.to_bits().to_le_bytes());
        }
        validate_packed_kv_bytes(&out, input.rows, input.width, input.format)?;
        Ok(out)
    }
    /// Explicit checked checkpoint upload. All serialized words are validated
    /// before any native allocation or transfer; packed integers retain bits.
    pub fn upload_packed_kv_bytes(
        &self,
        bytes: &[u8],
        rows: usize,
        width: usize,
        format: PackedKvFormat,
    ) -> Result<GpuPackedKv> {
        validate_packed_kv_bytes(bytes, rows, width, format)?;
        let mut words = Vec::new();
        words
            .try_reserve_exact(bytes.len() / 4)
            .map_err(|e| Error::Internal(format!("packed KV import allocation: {e}")))?;
        words.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|raw| f32::from_bits(u32::from_le_bytes(*raw))),
        );
        let words = self.upload(&words)?;
        Ok(GpuPackedKv {
            words,
            rows,
            width,
            format,
        })
    }
}

/// Persistent row pages. A fork clones only page handles; a token append
/// copies at most the current partial tail page. Full prior pages retain their
/// exact device allocation and encoded bytes. This is not a global
/// cross-request slab/physical page allocator.
#[derive(Clone)]
pub struct GpuPagedPackedKv {
    pages: Vec<GpuPackedKv>,
    rows: usize,
    width: usize,
    format: PackedKvFormat,
    page_rows: usize,
}
const MAX_PACKED_PAGES: usize = 4096;
fn page_geometry(
    rows: usize,
    width: usize,
    format: PackedKvFormat,
    page_rows: usize,
) -> Result<usize> {
    geometry(rows, width, format)?;
    if page_rows == 0 || page_rows > 65536 {
        return Err(Error::InvalidShape("packed page capacity".into()));
    }
    let pages = rows.div_ceil(page_rows);
    if pages > MAX_PACKED_PAGES {
        return Err(Error::Limit {
            name: "packed page count",
            requested: pages as u64,
            maximum: MAX_PACKED_PAGES as u64,
        });
    }
    Ok(pages)
}
impl GpuPagedPackedKv {
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn format(&self) -> PackedKvFormat {
        self.format
    }
    pub fn page_rows(&self) -> usize {
        self.page_rows
    }
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }
    pub fn payload_bytes(&self) -> Result<u64> {
        self.pages.iter().try_fold(0u64, |sum, p| {
            sum.checked_add(p.payload_bytes()).ok_or(Error::Overflow)
        })
    }
    pub fn allocation_bytes(&self) -> Result<u64> {
        self.pages.iter().try_fold(0u64, |sum, p| {
            sum.checked_add(p.allocation_bytes()).ok_or(Error::Overflow)
        })
    }
    /// Number of native full-page allocations shared with a second state.
    /// Distinct contexts and same-byte independent allocations don't count.
    pub fn shared_page_count(&self, other: &Self) -> usize {
        self.pages
            .iter()
            .zip(&other.pages)
            .filter(|(a, b)| std::sync::Arc::ptr_eq(&a.words.allocation, &b.words.allocation))
            .count()
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackedPageAttentionReport {
    pub pages: usize,
    pub native_direct_dispatches: usize,
    pub native_summary_dispatches: usize,
    pub native_merge_dispatches: usize,
    pub summary_payload_bytes: u64,
    pub packed_kv_payload_bytes: u64,
}
impl VulkanBackend {
    pub fn pack_paged_kv_rows(
        &self,
        input: &GpuBuffer,
        rows: usize,
        width: usize,
        format: PackedKvFormat,
        page_rows: usize,
    ) -> Result<GpuPagedPackedKv> {
        let count = page_geometry(rows, width, format, page_rows)?;
        self.check(input)?;
        if input.len() != rows.checked_mul(width).ok_or(Error::Overflow)? {
            return Err(Error::InvalidShape("paged packed input length".into()));
        }
        self.require_finite(input, "paged packed input")?;
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(count)
            .map_err(|e| Error::Internal(format!("packed page table: {e}")))?;
        for first in (0..rows).step_by(page_rows) {
            let len = (rows - first).min(page_rows);
            let from = first * width;
            let to = from + len * width;
            let source = if first == 0 && len == rows {
                input.clone()
            } else {
                self.copy_device_buffer(input, from..to, TransferBudget::UNLIMITED)?
                    .0
            };
            pages.push(self.pack_kv_rows(&source, len, width, format)?);
        }
        Ok(GpuPagedPackedKv {
            pages,
            rows,
            width,
            format,
            page_rows,
        })
    }
    /// Append exactly one native head row. Prior complete pages are never
    /// materialized into a contiguous buffer or copied.
    pub fn append_paged_kv_row(
        &self,
        old: &GpuPagedPackedKv,
        input: &GpuBuffer,
    ) -> Result<GpuPagedPackedKv> {
        let rows = old.rows.checked_add(1).ok_or(Error::Overflow)?;
        let count = page_geometry(rows, old.width, old.format, old.page_rows)?;
        self.check(input)?;
        for p in &old.pages {
            self.check(&p.words)?;
        }
        if input.len() != old.width {
            return Err(Error::InvalidShape("packed page append width".into()));
        }
        let next = self.pack_kv_rows(input, 1, old.width, old.format)?;
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(count)
            .map_err(|e| Error::Internal(format!("packed page table: {e}")))?;
        pages.extend(old.pages.iter().cloned());
        if old.rows.is_multiple_of(old.page_rows) {
            pages.push(next);
        } else {
            let tail = pages
                .pop()
                .ok_or(Error::Internal("missing packed page tail".into()))?;
            pages.push(self.concat_packed_kv(&tail, &next)?);
        }
        Ok(GpuPagedPackedKv {
            pages,
            rows,
            width: old.width,
            format: old.format,
            page_rows: old.page_rows,
        })
    }
    /// Share full prefix pages and copy only the final truncated page.
    pub fn prefix_paged_kv(&self, old: &GpuPagedPackedKv, rows: usize) -> Result<GpuPagedPackedKv> {
        if rows > old.rows {
            return Err(Error::InvalidShape("paged packed prefix bounds".into()));
        }
        let count = page_geometry(rows, old.width, old.format, old.page_rows)?;
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(count)
            .map_err(|e| Error::Internal(format!("packed page table: {e}")))?;
        let mut remaining = rows;
        for p in old.pages.iter().take(count) {
            self.check(&p.words)?;
            let n = remaining.min(p.rows);
            pages.push(self.prefix_packed_kv(p, n)?);
            remaining -= n;
        }
        if remaining != 0 {
            return Err(Error::Internal("packed page prefix incomplete".into()));
        }
        Ok(GpuPagedPackedKv {
            pages,
            rows,
            width: old.width,
            format: old.format,
            page_rows: old.page_rows,
        })
    }
    /// Explicit snapshot export; pages remain packed. Each wire row is the
    /// same as the contiguous backend shape, irrespective of page size.
    pub fn download_paged_kv_bytes(&self, input: &GpuPagedPackedKv) -> Result<Vec<u8>> {
        let bytes = usize::try_from(input.payload_bytes()?).map_err(|_| Error::Overflow)?;
        let mut out = Vec::new();
        out.try_reserve_exact(bytes)
            .map_err(|e| Error::Internal(format!("paged KV export: {e}")))?;
        for page in &input.pages {
            out.extend(self.download_packed_kv_bytes(page)?);
        }
        if out.len() != bytes {
            return Err(Error::Internal("paged KV export size".into()));
        }
        Ok(out)
    }
    /// Validate entire snapshot before uploading separately bounded pages.
    pub fn upload_paged_kv_bytes(
        &self,
        bytes: &[u8],
        rows: usize,
        width: usize,
        format: PackedKvFormat,
        page_rows: usize,
    ) -> Result<GpuPagedPackedKv> {
        let count = page_geometry(rows, width, format, page_rows)?;
        validate_packed_kv_bytes(bytes, rows, width, format)?;
        let stride = format.row_bytes(width)?;
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(count)
            .map_err(|e| Error::Internal(format!("packed page table: {e}")))?;
        for first in (0..rows).step_by(page_rows) {
            let n = (rows - first).min(page_rows);
            let start = first * stride;
            let end = start + n * stride;
            pages.push(self.upload_packed_kv_bytes(&bytes[start..end], n, width, format)?);
        }
        Ok(GpuPagedPackedKv {
            pages,
            rows,
            width,
            format,
            page_rows,
        })
    }
    /// Per-page native online softmax, followed by a second native merge of
    /// (maximum, exponential mass, normalized value average). Only bounded
    /// summary allocations are transferred between kernels, not K/V rows.
    /// This covers GQA decode, finite equal-width K/V and all visible keys.
    pub fn paged_packed_kv_attention(
        &self,
        query: &GpuBuffer,
        key: &GpuPagedPackedKv,
        value: &GpuPagedPackedKv,
        query_rows: usize,
        scale: f32,
    ) -> Result<(GpuBuffer, PackedPageAttentionReport)> {
        self.check(query)?;
        if key.rows != value.rows
            || key.width != value.width
            || key.format != value.format
            || key.page_rows != value.page_rows
            || key.pages.len() != value.pages.len()
        {
            return Err(Error::InvalidShape("paged packed attention layout".into()));
        }
        let count = page_geometry(key.rows, key.width, key.format, key.page_rows)?;
        if count != key.pages.len() {
            return Err(Error::InvalidShape("packed page table length".into()));
        }
        for (k, v) in key.pages.iter().zip(&value.pages) {
            self.check(&k.words)?;
            self.check(&v.words)?;
            if k.rows != v.rows || k.width != v.width || k.format != v.format {
                return Err(Error::InvalidShape("paired packed page geometry".into()));
            }
        }
        let payload = key
            .payload_bytes()?
            .checked_add(value.payload_bytes()?)
            .ok_or(Error::Overflow)?;
        let mut report = PackedPageAttentionReport {
            pages: count,
            packed_kv_payload_bytes: payload,
            ..Default::default()
        };
        if count == 1 {
            report.native_direct_dispatches = 1;
            return Ok((
                self.packed_kv_attention(query, &key.pages[0], &value.pages[0], query_rows, scale)?,
                report,
            ));
        }
        let output_count = query_rows.checked_mul(key.width).ok_or(Error::Overflow)?;
        let summary_size = query_rows
            .checked_mul(key.width.checked_add(2).ok_or(Error::Overflow)?)
            .and_then(|n| n.checked_mul(count))
            .ok_or(Error::Overflow)?;
        u32::try_from(summary_size).map_err(|_| Error::Overflow)?;
        crate::memory::f32_buffer_bytes(summary_size, self.info().max_storage_buffer_range)?;
        let mut summaries = Vec::new();
        summaries
            .try_reserve_exact(count)
            .map_err(|e| Error::Internal(format!("packed page summaries: {e}")))?;
        for (k, v) in key.pages.iter().zip(&value.pages) {
            summaries.push(self.packed_kv_attention_impl(query, k, v, query_rows, scale, true)?);
        }
        report.native_summary_dispatches = count;
        let packed = self.stack_device_buffers(
            &summaries.iter().collect::<Vec<_>>(),
            TransferBudget::UNLIMITED,
        )?;
        if packed.len() != summary_size {
            return Err(Error::Internal("packed page summary size".into()));
        }
        report.summary_payload_bytes = packed.logical_bytes();
        let output = self.empty_or_output(output_count)?;
        self.dispatch(
            Kernel::PackedKvMerge,
            &packed,
            &packed,
            &output,
            [count as u32, query_rows as u32, key.width as u32, 0],
            [
                groups_for(
                    u32::try_from(output_count).map_err(|_| Error::Overflow)?,
                    64,
                ),
                1,
                1,
            ],
        )?;
        report.native_merge_dispatches = 1;
        self.require_finite(&output, "packed KV page summary merge")?;
        Ok((output, report))
    }
}

mod arena;
pub use arena::{PackedArenaAttentionReport, PackedArenaPage, PackedArenaStats, PackedKvArena};
