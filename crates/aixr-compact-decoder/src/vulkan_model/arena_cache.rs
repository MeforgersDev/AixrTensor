//! Model integration for a shared, bounded device KV arena. Each head owns
//! immutable generation leases and shares complete prefix pages on forks.
use super::*;
use aixr_vulkan::{PackedArenaPage, PackedKvArena};

#[derive(Clone)]
pub(super) struct ArenaHead {
    pub(super) arena: PackedKvArena,
    pub(super) pages: Vec<PackedArenaPage>,
}
impl ArenaHead {
    pub(super) fn rows(&self) -> Result<usize> {
        self.pages
            .iter()
            .try_fold(0usize, |n, p| checked_add(n, p.rows()))
    }
    pub(super) fn payload(&self) -> Result<u64> {
        u64::try_from(checked_mul(
            checked_mul(
                self.rows()?,
                self.arena.format().row_bytes(self.arena.width())?,
            )?,
            2,
        )?)
        .map_err(|_| Error::Overflow)
    }
    pub(super) fn charged_storage(&self) -> Result<u64> {
        let s = self.arena.stats()?;
        // Charge every leased fixed-size slot; the arena's globally reserved
        // backing is reported separately and is not multiplied by sessions.
        (s.reserved_payload_bytes / s.capacity_pages as u64)
            .checked_mul(self.pages.len() as u64)
            .ok_or(Error::Overflow)
    }
    pub(super) fn append(
        gpu: &VulkanBackend,
        arena: &PackedKvArena,
        old: Option<&Self>,
        key: &GpuBuffer,
        value: &GpuBuffer,
        position: usize,
    ) -> Result<Self> {
        let mut pages = if let Some(o) = old {
            if !arena.same_arena(&o.arena) || o.rows()? != position {
                return Err(Error::Invalid("arena cache identity or position"));
            }
            o.pages.clone()
        } else {
            if position != 0 {
                return Err(Error::Invalid("missing arena cache prefix"));
            }
            Vec::new()
        };
        let old_tail = if !position.is_multiple_of(arena.page_rows()) {
            pages.pop()
        } else {
            None
        };
        let next = gpu.append_packed_arena_row(arena, old_tail.as_ref(), key, value)?;
        pages.push(next);
        Ok(Self {
            arena: arena.clone(),
            pages,
        })
    }
    pub(super) fn prefix(&self, gpu: &VulkanBackend, position: usize) -> Result<Self> {
        if position == 0 || position > self.rows()? {
            return Err(Error::Invalid("arena prefix position"));
        }
        let full = position / self.arena.page_rows();
        let tail = position % self.arena.page_rows();
        let mut pages = self.pages[..full].to_vec();
        if tail != 0 {
            pages.push(gpu.prefix_packed_arena_page(&self.arena, &self.pages[full], tail)?);
        }
        Ok(Self {
            arena: self.arena.clone(),
            pages,
        })
    }
    pub(super) fn snapshot(&self, gpu: &VulkanBackend, out: &mut Vec<u8>) -> Result<()> {
        let mut values = reserve(self.payload()? as usize / 2)?;
        for page in &self.pages {
            let (k, v) = gpu.extract_packed_arena_page(&self.arena, page)?;
            out.extend(gpu.download_packed_kv_bytes(&k)?);
            values.extend(gpu.download_packed_kv_bytes(&v)?);
        }
        out.extend(values);
        Ok(())
    }
    pub(super) fn restore(
        gpu: &VulkanBackend,
        arena: &PackedKvArena,
        k: &[u8],
        v: &[u8],
        position: usize,
    ) -> Result<Self> {
        let width = arena.width();
        let fmt = arena.format();
        let row = fmt.row_bytes(width)?;
        if k.len() != checked_mul(row, position)? || v.len() != k.len() {
            return Err(Error::Invalid("arena snapshot geometry"));
        }
        let mut pages = reserve(position.div_ceil(arena.page_rows()))?;
        let chunk = checked_mul(row, arena.page_rows())?;
        for (key, value) in k.chunks(chunk).zip(v.chunks(chunk)) {
            let rows = key.len() / row;
            let a = gpu.upload_packed_kv_bytes(key, rows, width, fmt)?;
            let b = gpu.upload_packed_kv_bytes(value, rows, width, fmt)?;
            pages.push(gpu.insert_packed_arena_page(arena, &a, &b)?);
        }
        Ok(Self {
            arena: arena.clone(),
            pages,
        })
    }
}

impl VulkanModel {
    /// Allocate one explicit device-wide cache pool for multiple model
    /// sessions (including forks and independently admitted requests).
    pub fn create_packed_cache_arena(
        &self,
        format: PackedKvFormat,
        capacity_pages: usize,
        max_bytes: u64,
    ) -> Result<PackedKvArena> {
        Ok(self.gpu.create_packed_kv_arena(
            capacity_pages,
            NATIVE_PACKED_PAGE_ROWS,
            self.hd,
            format,
            max_bytes,
        )?)
    }
    pub fn session_with_packed_cache_arena(&self, arena: &PackedKvArena) -> Result<Session<'_>> {
        let mut s = self.session_with_cache_format(CacheFormat::Packed(arena.format()))?;
        s.set_empty_arena(arena)?;
        Ok(s)
    }
}
impl Session<'_> {
    pub(super) fn set_empty_arena(&mut self, arena: &PackedKvArena) -> Result<()> {
        if self.position != 0
            || self.cache_format != CacheFormat::Packed(arena.format())
            || arena.page_rows() != NATIVE_PACKED_PAGE_ROWS
            || arena.width() != self.model.hd
        {
            return Err(Error::Invalid("arena session geometry"));
        }
        self.model.gpu.validate_packed_arena(arena)?;
        self.arena = Some(arena.clone());
        Ok(())
    }
    pub fn packed_cache_arena(&self) -> Option<&PackedKvArena> {
        self.arena.as_ref()
    }
}
