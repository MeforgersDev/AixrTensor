//! Device-global packed KV arena. Key/value payloads occupy fixed slots in
//! two long-lived device buffers. A dispatch consumes a bounded device page
//! table of slot IDs and never packs dense KV or copies pages into a temporary
//! sequence buffer. Slot references are generation-bound, immutable leases.
use super::*;
use crate::backend::{add_counter, barrier, check_dispatch};
use ash::vk;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug)]
struct Slot {
    generation: u64,
    occupied: bool,
}
#[derive(Debug)]
struct Slots {
    entries: Vec<Slot>,
    live: usize,
    peak: usize,
    reused: u64,
}
struct Inner {
    key: GpuBuffer,
    value: GpuBuffer,
    width: usize,
    page_rows: usize,
    page_words: usize,
    format: PackedKvFormat,
    slots: Mutex<Slots>,
}
#[derive(Clone)]
pub struct PackedKvArena(Arc<Inner>);
struct PagePin {
    arena: Arc<Inner>,
    slot: usize,
    generation: u64,
    rows: usize,
}
impl Drop for PagePin {
    fn drop(&mut self) {
        let mut s = self.arena.slots.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(slot) = s.entries.get_mut(self.slot) {
            if slot.occupied && slot.generation == self.generation {
                slot.occupied = false;
                s.live -= 1;
            }
        }
    }
}
#[derive(Clone)]
pub struct PackedArenaPage(Arc<PagePin>);
impl PackedArenaPage {
    pub fn rows(&self) -> usize {
        self.0.rows
    }
    pub fn shares_slot(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    pub fn slot(&self) -> usize {
        self.0.slot
    }
    pub fn generation(&self) -> u64 {
        self.0.generation
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedArenaStats {
    pub capacity_pages: usize,
    pub live_pages: usize,
    pub peak_live_pages: usize,
    pub reused_slots: u64,
    pub reserved_payload_bytes: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedArenaAttentionReport {
    pub pages: usize,
    pub rows: usize,
    pub table_bytes: u64,
    pub packed_payload_bytes: u64,
    pub attention_dispatches: u32,
}
impl PackedKvArena {
    pub fn stats(&self) -> Result<PackedArenaStats> {
        let s = self
            .0
            .slots
            .lock()
            .map_err(|_| Error::Internal("packed arena poisoned".into()))?;
        Ok(PackedArenaStats {
            capacity_pages: s.entries.len(),
            live_pages: s.live,
            peak_live_pages: s.peak,
            reused_slots: s.reused,
            reserved_payload_bytes: self
                .0
                .key
                .logical_bytes()
                .checked_add(self.0.value.logical_bytes())
                .ok_or(Error::Overflow)?,
        })
    }
    pub fn same_arena(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    pub fn page_rows(&self) -> usize {
        self.0.page_rows
    }
    pub fn width(&self) -> usize {
        self.0.width
    }
    pub fn format(&self) -> PackedKvFormat {
        self.0.format
    }
    fn reserve(&self, rows: usize) -> Result<PackedArenaPage> {
        let mut s = self
            .0
            .slots
            .lock()
            .map_err(|_| Error::Internal("packed arena poisoned".into()))?;
        let idx = s
            .entries
            .iter()
            .position(|p| !p.occupied && p.generation < u64::MAX)
            .ok_or(Error::Limit {
                name: "packed arena live pages",
                requested: (s.live + 1) as u64,
                maximum: s.entries.len() as u64,
            })?;
        let generation = s.entries[idx]
            .generation
            .checked_add(1)
            .ok_or(Error::Overflow)?;
        s.entries[idx] = Slot {
            generation,
            occupied: true,
        };
        s.live += 1;
        s.peak = s.peak.max(s.live);
        if generation > 1 {
            s.reused = s.reused.saturating_add(1);
        }
        Ok(PackedArenaPage(Arc::new(PagePin {
            arena: self.0.clone(),
            slot: idx,
            generation,
            rows,
        })))
    }
    fn check_page(&self, page: &PackedArenaPage) -> Result<()> {
        if !Arc::ptr_eq(&self.0, &page.0.arena) {
            return Err(Error::ForeignBuffer);
        }
        let s = self
            .0
            .slots
            .lock()
            .map_err(|_| Error::Internal("packed arena poisoned".into()))?;
        let slot = s.entries.get(page.0.slot).ok_or(Error::ForeignBuffer)?;
        if !slot.occupied || slot.generation != page.0.generation {
            return Err(Error::ForeignBuffer);
        }
        Ok(())
    }
}

impl VulkanBackend {
    pub fn create_packed_kv_arena(
        &self,
        capacity: usize,
        page_rows: usize,
        width: usize,
        format: PackedKvFormat,
        max_bytes: u64,
    ) -> Result<PackedKvArena> {
        if capacity == 0 || capacity > 4096 || page_rows == 0 || page_rows > 65536 {
            return Err(Error::InvalidShape("packed arena capacity".into()));
        }
        let (_, _, page_words) = geometry(page_rows, width, format)?;
        let words = capacity.checked_mul(page_words).ok_or(Error::Overflow)?;
        u32::try_from(words).map_err(|_| Error::Overflow)?;
        let one = crate::memory::f32_buffer_bytes(words, self.info().max_storage_buffer_range)?;
        let bytes = one.checked_mul(2).ok_or(Error::Overflow)?;
        if bytes > max_bytes {
            return Err(Error::Limit {
                name: "packed arena reserved bytes",
                requested: bytes,
                maximum: max_bytes,
            });
        }
        Kernel::PackedArenaAttention.check_descriptor_limits(&self.ctx)?;
        let key = self.empty_or_output(words)?;
        let value = self.empty_or_output(words)?;
        let slots = Slots {
            entries: vec![
                Slot {
                    generation: 0,
                    occupied: false
                };
                capacity
            ],
            live: 0,
            peak: 0,
            reused: 0,
        };
        Ok(PackedKvArena(Arc::new(Inner {
            key,
            value,
            width,
            page_rows,
            page_words,
            format,
            slots: Mutex::new(slots),
        })))
    }

    /// Immutable paired page copy. Every shape and foreign-session check is
    /// done before reservation; failed native copy drops the unpublished pin.
    /// Successful insertion performs exact device-to-device copies, not
    /// quantization, staging or host readback.
    pub fn insert_packed_arena_page(
        &self,
        arena: &PackedKvArena,
        key: &GpuPackedKv,
        value: &GpuPackedKv,
    ) -> Result<PackedArenaPage> {
        self.check(&arena.0.key)?;
        self.check(&arena.0.value)?;
        self.check(&key.words)?;
        self.check(&value.words)?;
        if key.width != arena.0.width
            || key.format != arena.0.format
            || key.rows == 0
            || key.rows > arena.0.page_rows
            || key.width != value.width
            || key.format != value.format
            || key.rows != value.rows
        {
            return Err(Error::InvalidShape("packed arena page geometry".into()));
        }
        let (_, _, packed) = geometry(key.rows, key.width, key.format)?;
        if key.words.len() != packed || value.words.len() != packed {
            return Err(Error::InvalidShape("packed arena payload".into()));
        }
        let bytes = (packed as u64).checked_mul(4).ok_or(Error::Overflow)?;
        let page = arena.reserve(key.rows)?;
        let offset = (page.slot() as u64)
            .checked_mul(arena.0.page_words as u64)
            .and_then(|v| v.checked_mul(4))
            .ok_or(Error::Overflow)?;
        let duration = self.ctx.submit(|command| unsafe {
            for (source, destination) in
                [(&key.words, &arena.0.key), (&value.words, &arena.0.value)]
            {
                barrier(
                    &self.ctx,
                    command,
                    destination.allocation.buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                self.ctx.device.cmd_copy_buffer(
                    command,
                    source.allocation.buffer,
                    destination.allocation.buffer,
                    &[vk::BufferCopy::default().dst_offset(offset).size(bytes)],
                );
                barrier(
                    &self.ctx,
                    command,
                    destination.allocation.buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
                );
            }
        })?;
        self.stats.completed(duration);
        add_counter(&self.stats.device_copy_bytes, bytes * 2);
        Ok(page)
    }

    /// Check the arena belongs to this device before admitting a session.
    pub fn validate_packed_arena(&self, arena: &PackedKvArena) -> Result<()> {
        self.check(&arena.0.key)?;
        self.check(&arena.0.value)
    }

    /// Copy exact packed payload from a live page. Device-to-device only;
    /// callers may then explicitly export, truncate or concatenate the words.
    pub fn extract_packed_arena_page(
        &self,
        arena: &PackedKvArena,
        page: &PackedArenaPage,
    ) -> Result<(GpuPackedKv, GpuPackedKv)> {
        self.validate_packed_arena(arena)?;
        arena.check_page(page)?;
        let (_, _, words) = geometry(page.rows(), arena.width(), arena.format())?;
        let start = page
            .slot()
            .checked_mul(arena.0.page_words)
            .ok_or(Error::Overflow)?;
        let end = start.checked_add(words).ok_or(Error::Overflow)?;
        let make = |input: &GpuBuffer| -> Result<GpuPackedKv> {
            Ok(GpuPackedKv {
                words: self
                    .copy_device_buffer(input, start..end, TransferBudget::UNLIMITED)?
                    .0,
                rows: page.rows(),
                width: arena.width(),
                format: arena.format(),
            })
        };
        Ok((make(&arena.0.key)?, make(&arena.0.value)?))
    }

    /// Immutable page append. Complete predecessor pages are never copied.
    /// For a tail append, only the previous packed tail is copied and a new
    /// generation is reserved. Exhaustion leaves the original pin unchanged.
    pub fn append_packed_arena_row(
        &self,
        arena: &PackedKvArena,
        tail: Option<&PackedArenaPage>,
        key: &GpuBuffer,
        value: &GpuBuffer,
    ) -> Result<PackedArenaPage> {
        self.validate_packed_arena(arena)?;
        self.check(key)?;
        self.check(value)?;
        if key.len() != arena.width() || value.len() != arena.width() {
            return Err(Error::InvalidShape("arena append row width".into()));
        }
        if let Some(p) = tail {
            arena.check_page(p)?;
            if p.rows() >= arena.page_rows() {
                return Err(Error::InvalidShape("arena append full page".into()));
            }
        }
        let mut k = self.pack_kv_rows(key, 1, arena.width(), arena.format())?;
        let mut v = self.pack_kv_rows(value, 1, arena.width(), arena.format())?;
        if let Some(p) = tail {
            let (a, b) = self.extract_packed_arena_page(arena, p)?;
            k = self.concat_packed_kv(&a, &k)?;
            v = self.concat_packed_kv(&b, &v)?;
        }
        self.insert_packed_arena_page(arena, &k, &v)
    }

    pub fn prefix_packed_arena_page(
        &self,
        arena: &PackedKvArena,
        page: &PackedArenaPage,
        rows: usize,
    ) -> Result<PackedArenaPage> {
        self.validate_packed_arena(arena)?;
        arena.check_page(page)?;
        if rows == 0 || rows > page.rows() {
            return Err(Error::InvalidShape("arena prefix rows".into()));
        }
        if rows == page.rows() {
            return Ok(page.clone());
        }
        let (k, v) = self.extract_packed_arena_page(arena, page)?;
        let k = self.prefix_packed_kv(&k, rows)?;
        let v = self.prefix_packed_kv(&v, rows)?;
        self.insert_packed_arena_page(arena, &k, &v)
    }

    /// Native attention over an ordered page table. The table may refer to
    /// any immutable slots (including shared prefix slots). All positions
    /// except the final page must be full. The leases supplied by the caller
    /// keep each slot live until synchronous command completion, including
    /// on concurrent cloned backend handles.
    pub fn packed_arena_attention(
        &self,
        arena: &PackedKvArena,
        pages: &[PackedArenaPage],
        query: &GpuBuffer,
        query_rows: usize,
        scale: f32,
        max_terms: u64,
    ) -> Result<(GpuBuffer, PackedArenaAttentionReport)> {
        self.check(query)?;
        self.check(&arena.0.key)?;
        self.check(&arena.0.value)?;
        if pages.is_empty()
            || pages.len() > 4096
            || query_rows == 0
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err(Error::InvalidShape(
                "packed arena attention geometry".into(),
            ));
        }
        let mut rows = 0usize;
        for (i, p) in pages.iter().enumerate() {
            arena.check_page(p)?;
            if i + 1 < pages.len() && p.rows() != arena.0.page_rows {
                return Err(Error::InvalidShape(
                    "packed arena short interior page".into(),
                ));
            }
            rows = rows.checked_add(p.rows()).ok_or(Error::Overflow)?;
        }
        let width = arena.0.width;
        let n = query_rows.checked_mul(width).ok_or(Error::Overflow)?;
        if query.len() != n {
            return Err(Error::InvalidShape("packed arena query".into()));
        }
        let terms = (rows as u64)
            .checked_mul(n as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or(Error::Overflow)?;
        if terms > max_terms {
            return Err(Error::Limit {
                name: "packed arena attention terms",
                requested: terms,
                maximum: max_terms,
            });
        }
        let groups = [
            u32::try_from(query_rows).map_err(|_| Error::Overflow)?,
            groups_for(u32::try_from(width).map_err(|_| Error::Overflow)?, 64),
            1,
        ];
        check_dispatch(groups, self.info().max_compute_work_group_count)?;
        u32::try_from(rows).map_err(|_| Error::Overflow)?;
        u32::try_from(n).map_err(|_| Error::Overflow)?;
        let stride = arena.0.format.row_bytes(width)? / 4;
        let mut params = vec![
            rows as u32,
            width as u32,
            arena.0.format.bits(),
            stride as u32,
            scale.to_bits(),
            arena.0.page_rows as u32,
            arena.0.page_words as u32,
        ];
        params.extend(pages.iter().map(|p| p.slot() as u32));
        crate::memory::f32_buffer_bytes(params.len(), self.info().max_storage_buffer_range)?;
        self.require_finite(query, "packed arena query")?;
        let output = self.empty_or_output(n)?;
        self.dispatch_allocations(
            Kernel::PackedArenaAttention,
            &[
                &query.allocation,
                &arena.0.key.allocation,
                &arena.0.value.allocation,
            ],
            &output,
            &params,
            groups,
        )?;
        self.require_finite(&output, "packed arena attention")?;
        Ok((
            output,
            PackedArenaAttentionReport {
                pages: pages.len(),
                rows,
                table_bytes: (pages.len() * 4) as u64,
                packed_payload_bytes: (rows as u64) * (stride as u64) * 8,
                attention_dispatches: 1,
            },
        ))
    }
}
