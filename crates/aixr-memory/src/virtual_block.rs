//! Bounded virtual byte offsets, without allocating or owning any payload.
//!
//! Useful for scratch layouts, wire/resource placement and independent
//! placement experiments. This is not a host buffer, VRAM commitment,
//! memory mapping, or permission to access the returned addresses.
use std::{
    fmt,
    sync::atomic::{AtomicU64, Ordering},
};

const MAX_SLOTS: usize = 1_048_576;
static NEXT_BLOCK: AtomicU64 = AtomicU64::new(1);
fn block_id() -> VirtualResult<u64> {
    let mut value = NEXT_BLOCK.load(Ordering::Relaxed);
    loop {
        let next = value
            .checked_add(1)
            .ok_or(VirtualError::ArithmeticOverflow)?;
        match NEXT_BLOCK.compare_exchange_weak(value, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(value),
            Err(observed) => value = observed,
        }
    }
}

/// Stable generation-aware identity, never a native or virtual pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VirtualHandle {
    block: u64,
    slot: usize,
    generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VirtualFit {
    /// First compatible free range in ascending offset order.
    FirstFit,
    /// Smallest compatible free interval, then lowest aligned offset.
    #[default]
    BestFit,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualConfig {
    pub size_bytes: u64,
    pub max_allocations: usize,
    pub max_alignment: u64,
    pub fit: VirtualFit,
}

/// An abstract range only. No read/write, slice or address conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualPlacement {
    pub offset: u64,
    pub size_bytes: u64,
    pub alignment: u64,
}
impl VirtualPlacement {
    pub fn end(self) -> u64 {
        // All instances created by the allocator are valid; users can
        // construct public report structs, so make a conservative
        // saturating display endpoint instead of panicking.
        self.offset.saturating_add(self.size_bytes)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VirtualStats {
    pub capacity_bytes: u64,
    pub live_bytes: u64,
    pub available_bytes: u64,
    pub largest_free_range: u64,
    pub live_allocations: usize,
    pub free_ranges: usize,
    pub metadata_slot_capacity: usize,
    pub metadata_range_capacity: usize,
    pub peak_live_bytes: u64,
    pub peak_live_allocations: usize,
    pub allocation_attempts: u64,
    pub allocations: u64,
    pub rejected_allocations: u64,
    pub frees: u64,
    /// A retired generation slot reused for a new allocation.
    pub reused_slots: u64,
    /// Same slot reused at its most recently released offset. Not a
    /// claim about physical backing or pointer address reuse.
    pub reused_slot_offsets: u64,
    /// Actual free intervals examined by allocation attempts.
    pub range_probes: u64,
    /// Actual splits where both prefix and suffix remained free.
    pub interior_splits: u64,
    /// Adjacent free intervals absorbed during frees.
    pub coalesced_neighbors: u64,
    /// Always zero: this allocator owns metadata, not payload bytes.
    pub payload_backing_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtualError {
    InvalidConfig,
    InvalidSize,
    InvalidAlignment,
    FixedOffsetAlignment,
    ArithmeticOverflow,
    MetadataAllocation,
    MetadataLimit,
    NoFittingRange,
    ForeignHandle,
    StaleHandle,
    InternalInvariant,
}
impl fmt::Display for VirtualError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidConfig => "invalid virtual block configuration",
            Self::InvalidSize => "invalid virtual allocation size",
            Self::InvalidAlignment => "invalid virtual allocation alignment",
            Self::FixedOffsetAlignment => "fixed virtual offset violates alignment",
            Self::ArithmeticOverflow => "virtual offset arithmetic overflow",
            Self::MetadataAllocation => "virtual metadata allocation failed",
            Self::MetadataLimit => "virtual allocation metadata exhausted",
            Self::NoFittingRange => "no compatible virtual free interval",
            Self::ForeignHandle => "handle belongs to another virtual block",
            Self::StaleHandle => "released or stale virtual handle generation",
            Self::InternalInvariant => "virtual allocator invariant violated",
        })
    }
}
impl std::error::Error for VirtualError {}
pub type VirtualResult<T> = std::result::Result<T, VirtualError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Range {
    start: u64,
    end: u64,
}
impl Range {
    fn len(self) -> u64 {
        self.end - self.start
    }
}
#[derive(Debug, Clone, Copy, Default)]
struct Slot {
    generation: u64,
    live: Option<VirtualPlacement>,
    last_offset: Option<u64>,
}
struct Plan {
    range_index: usize,
    placement: VirtualPlacement,
}
/// Offset-only allocator. Metadata is allocated once at construction:
/// at most max_allocations live slots, at most max_allocations+1 free
/// intervals. Alloc/free never grow either Vec. No capacity-sized allocation
/// exists, so even u64::MAX-byte address spaces may be represented.
pub struct VirtualBlock {
    id: u64,
    config: VirtualConfig,
    slots: Vec<Slot>,
    free: Vec<Range>,
    counters: VirtualStats,
}
impl VirtualBlock {
    pub fn new(config: VirtualConfig) -> VirtualResult<Self> {
        if config.size_bytes == 0
            || config.max_allocations == 0
            || config.max_allocations > MAX_SLOTS
            || !config.max_alignment.is_power_of_two()
        {
            return Err(VirtualError::InvalidConfig);
        }
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(config.max_allocations)
            .map_err(|_| VirtualError::MetadataAllocation)?;
        slots.resize(config.max_allocations, Slot::default());
        let mut free = Vec::new();
        free.try_reserve_exact(config.max_allocations + 1)
            .map_err(|_| VirtualError::MetadataAllocation)?;
        free.push(Range {
            start: 0,
            end: config.size_bytes,
        });
        let id = block_id()?;
        Ok(Self {
            id,
            config,
            slots,
            free,
            counters: VirtualStats {
                capacity_bytes: config.size_bytes,
                available_bytes: config.size_bytes,
                largest_free_range: config.size_bytes,
                free_ranges: 1,
                metadata_slot_capacity: config.max_allocations,
                metadata_range_capacity: config.max_allocations + 1,
                ..VirtualStats::default()
            },
        })
    }
    pub fn config(&self) -> VirtualConfig {
        self.config
    }
    fn refresh(&mut self) {
        self.counters.available_bytes = self.config.size_bytes - self.counters.live_bytes;
        self.counters.free_ranges = self.free.len();
        self.counters.largest_free_range = self.free.iter().map(|r| r.len()).max().unwrap_or(0);
        self.counters.peak_live_bytes = self.counters.peak_live_bytes.max(self.counters.live_bytes);
        self.counters.peak_live_allocations = self
            .counters
            .peak_live_allocations
            .max(self.counters.live_allocations);
    }
    pub fn stats(&self) -> VirtualStats {
        self.counters
    }
    fn validate_request(&self, size_bytes: u64, alignment: u64) -> VirtualResult<()> {
        if size_bytes == 0 || size_bytes > self.config.size_bytes {
            return Err(VirtualError::InvalidSize);
        }
        if !alignment.is_power_of_two() || alignment > self.config.max_alignment {
            return Err(VirtualError::InvalidAlignment);
        }
        Ok(())
    }
    fn slot(&self) -> VirtualResult<usize> {
        self.slots
            .iter()
            .position(|s| s.live.is_none() && s.generation != u64::MAX)
            .ok_or(VirtualError::MetadataLimit)
    }
    fn count_probe(&mut self) {
        self.counters.range_probes = self.counters.range_probes.saturating_add(1);
    }
    fn plan(&mut self, size_bytes: u64, alignment: u64, fixed: Option<u64>) -> VirtualResult<Plan> {
        self.validate_request(size_bytes, alignment)?;
        if let Some(offset) = fixed {
            if offset & (alignment - 1) != 0 {
                return Err(VirtualError::FixedOffsetAlignment);
            }
            let end = offset
                .checked_add(size_bytes)
                .ok_or(VirtualError::ArithmeticOverflow)?;
            if end > self.config.size_bytes {
                return Err(VirtualError::NoFittingRange);
            }
        }
        let mut best: Option<(usize, u64, u64)> = None;
        for index in 0..self.free.len() {
            let range = self.free[index];
            self.count_probe();
            let offset = if let Some(offset) = fixed {
                offset
            } else {
                let mask = alignment - 1;
                let Some(offset) = range.start.checked_add(mask).map(|n| n & !mask) else {
                    continue; // no representable aligned offset in this range
                };
                offset
            };
            let Some(end) = offset.checked_add(size_bytes) else {
                continue;
            };
            if offset < range.start || end > range.end {
                continue;
            }
            let key = (range.len(), offset);
            if best.is_none_or(|(_, size, start)| key < (size, start)) {
                best = Some((index, key.0, key.1));
            }
            if fixed.is_some() || self.config.fit == VirtualFit::FirstFit {
                break;
            }
        }
        let (range_index, _, offset) = best.ok_or(VirtualError::NoFittingRange)?;
        Ok(Plan {
            range_index,
            placement: VirtualPlacement {
                offset,
                size_bytes,
                alignment,
            },
        })
    }
    fn request(
        &mut self,
        size_bytes: u64,
        alignment: u64,
        fixed: Option<u64>,
    ) -> VirtualResult<(VirtualHandle, VirtualPlacement)> {
        self.counters.allocation_attempts = self.counters.allocation_attempts.saturating_add(1);
        let result = self.commit_request(size_bytes, alignment, fixed);
        if result.is_err() {
            self.counters.rejected_allocations =
                self.counters.rejected_allocations.saturating_add(1);
        }
        result
    }
    fn commit_request(
        &mut self,
        size_bytes: u64,
        alignment: u64,
        fixed: Option<u64>,
    ) -> VirtualResult<(VirtualHandle, VirtualPlacement)> {
        self.validate_request(size_bytes, alignment)?;
        let slot_index = self.slot()?;
        let plan = self.plan(size_bytes, alignment, fixed)?;
        let prior = self.free[plan.range_index];
        let start = plan.placement.offset;
        let end = plan.placement.end();
        let prefix = start > prior.start;
        let suffix = end < prior.end;
        // The free list bound is mathematical: with n live contiguous
        // intervals, there can be at most n+1 maximal free intervals.
        // Still explicitly check before mutating to avoid silent growth.
        let new_len = self.free.len() - 1 + usize::from(prefix) + usize::from(suffix);
        if new_len > self.config.max_allocations + 1 || new_len > self.free.capacity() {
            return Err(VirtualError::InternalInvariant);
        }
        let live_bytes = self
            .counters
            .live_bytes
            .checked_add(size_bytes)
            .ok_or(VirtualError::ArithmeticOverflow)?;
        if live_bytes > self.config.size_bytes {
            return Err(VirtualError::InternalInvariant);
        }
        let generation = self.slots[slot_index]
            .generation
            .checked_add(1)
            .ok_or(VirtualError::ArithmeticOverflow)?;

        // All fallible arithmetic/metadata checks precede mutation.
        self.free.remove(plan.range_index);
        if suffix {
            self.free.insert(
                plan.range_index,
                Range {
                    start: end,
                    end: prior.end,
                },
            );
        }
        if prefix {
            self.free.insert(
                plan.range_index,
                Range {
                    start: prior.start,
                    end: start,
                },
            );
        }
        if prefix && suffix {
            self.counters.interior_splits = self.counters.interior_splits.saturating_add(1);
        }
        let slot = &mut self.slots[slot_index];
        if slot.generation != 0 {
            self.counters.reused_slots = self.counters.reused_slots.saturating_add(1);
            if slot.last_offset == Some(start) {
                self.counters.reused_slot_offsets =
                    self.counters.reused_slot_offsets.saturating_add(1);
            }
        }
        slot.generation = generation;
        slot.live = Some(plan.placement);
        self.counters.live_bytes = live_bytes;
        self.counters.live_allocations += 1;
        self.counters.allocations = self.counters.allocations.saturating_add(1);
        self.refresh();
        Ok((
            VirtualHandle {
                block: self.id,
                slot: slot_index,
                generation,
            },
            plan.placement,
        ))
    }
    /// Choose a free aligned offset using the selected deterministic policy.
    pub fn allocate(
        &mut self,
        size_bytes: u64,
        alignment: u64,
    ) -> VirtualResult<(VirtualHandle, VirtualPlacement)> {
        self.request(size_bytes, alignment, None)
    }
    /// Request an explicit offset without moving existing owners.
    pub fn allocate_at(
        &mut self,
        offset: u64,
        size_bytes: u64,
        alignment: u64,
    ) -> VirtualResult<(VirtualHandle, VirtualPlacement)> {
        self.request(size_bytes, alignment, Some(offset))
    }
    pub fn inspect(&self, handle: VirtualHandle) -> VirtualResult<VirtualPlacement> {
        if handle.block != self.id {
            return Err(VirtualError::ForeignHandle);
        }
        let slot = self
            .slots
            .get(handle.slot)
            .ok_or(VirtualError::StaleHandle)?;
        if slot.generation != handle.generation {
            return Err(VirtualError::StaleHandle);
        }
        slot.live.ok_or(VirtualError::StaleHandle)
    }
    /// Return placement to the offset space and coalesce touching intervals.
    /// A duplicate/stale/foreign handle never changes the free list or stats.
    pub fn free(&mut self, handle: VirtualHandle) -> VirtualResult<VirtualPlacement> {
        let placement = self.inspect(handle)?;
        let mut range = Range {
            start: placement.offset,
            end: placement.end(),
        };
        let position = self.free.partition_point(|r| r.start < range.start);
        let merge_prev = position > 0 && self.free[position - 1].end == range.start;
        let merge_next = position < self.free.len() && self.free[position].start == range.end;
        if (position > 0 && self.free[position - 1].end > range.start)
            || (position < self.free.len() && self.free[position].start < range.end)
        {
            return Err(VirtualError::InternalInvariant);
        }
        let new_len = self.free.len() + 1 - usize::from(merge_prev) - usize::from(merge_next);
        if new_len > self.config.max_allocations + 1 || new_len > self.free.capacity() {
            return Err(VirtualError::InternalInvariant);
        }
        if merge_next {
            range.end = self.free.remove(position).end;
        }
        let insertion = if merge_prev {
            range.start = self.free.remove(position - 1).start;
            position - 1
        } else {
            position
        };
        self.free.insert(insertion, range);
        let slot = &mut self.slots[handle.slot];
        slot.live = None;
        slot.last_offset = Some(placement.offset);
        self.counters.live_bytes -= placement.size_bytes;
        self.counters.live_allocations -= 1;
        self.counters.frees = self.counters.frees.saturating_add(1);
        self.counters.coalesced_neighbors = self
            .counters
            .coalesced_neighbors
            .saturating_add(u64::from(merge_prev) + u64::from(merge_next));
        self.refresh();
        Ok(placement)
    }
    /// Bounded metadata traversal, no backing or new metadata allocations.
    pub fn placements(&self) -> impl Iterator<Item = (VirtualHandle, VirtualPlacement)> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter_map(move |(index, slot)| {
                slot.live.map(|placement| {
                    (
                        VirtualHandle {
                            block: self.id,
                            slot: index,
                            generation: slot.generation,
                        },
                        placement,
                    )
                })
            })
    }
    pub fn free_intervals(&self) -> impl Iterator<Item = std::ops::Range<u64>> + '_ {
        self.free.iter().map(|range| range.start..range.end)
    }
}
