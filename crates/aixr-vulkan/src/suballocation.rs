//! Native, buffer-only suballocation of device-local or mapped host-visible memory.
//!
//! Distinct VkBuffer objects bind disjoint aligned ranges of VkDeviceMemory.
//! Only compatible memory types and accounting categories share a block.
//! A range becomes free only after the last lease has been destroyed,
//! including those retained by native async fences. Host staging blocks
//! are separately mapped once and atom-isolated. Mixed image bindings and
//! quiescent owner relocation are separate opt-in resource APIs; raw leases
//! from this allocator never move or change their physical bindings.
use crate::{
    context::Context,
    ledger::{Category, Reservation},
    Error, Result,
};
use ash::vk;
use std::sync::{Arc, Mutex, MutexGuard, Weak};
mod segregated;
use segregated::SegregatedBook;

/// Existing fixed best-fit remains the default. The optional two-level
/// index uses size-class occupancy bitmaps and intrusive free-range lists,
/// while preserving exactly the previous alignment/best-fit selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SuballocationFit {
    #[default]
    SortedBestFit,
    SegregatedBestFit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SuballocationGrowth {
    #[default]
    Fixed,
    /// Start each compatible category/type group at this size (or a
    /// larger minimum fitting power of two). Grow geometrically as more
    /// group blocks are needed, bounded by config.block_bytes. Under
    /// native pressure retry the minimum fitting size before idle eviction.
    Adaptive { min_block_bytes: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SuballocationPolicy {
    pub fit: SuballocationFit,
    pub growth: SuballocationGrowth,
}
impl SuballocationPolicy {
    fn check(self, config: SuballocationConfig) -> Result<Self> {
        if let SuballocationGrowth::Adaptive { min_block_bytes } = self.growth {
            if !min_block_bytes.is_power_of_two()
                || !config.block_bytes.is_power_of_two()
                || min_block_bytes > config.block_bytes
            {
                return Err(Error::InvalidShape(
                    "adaptive suballocation min/max blocks must be ordered powers of two".into(),
                ));
            }
        }
        Ok(self)
    }
}

/// Independent bounded shared-block policy. This mode replaces the
/// whole-buffer device cache, while host staging may still use its cache.
/// A request larger than block_bytes or marked dedicated by the driver
/// follows the native dedicated allocation path and remains ledger-charged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuballocationConfig {
    pub block_bytes: u64,
    pub max_blocks: u64,
    pub max_idle_blocks: u64,
    pub max_live_slices: u64,
}
impl SuballocationConfig {
    pub(crate) fn check(self) -> Result<Self> {
        if self.block_bytes == 0
            || self.max_blocks == 0
            || self.max_blocks > 65_536
            || self.max_idle_blocks > self.max_blocks
            || self.max_live_slices == 0
            || self.max_live_slices > 1_048_576
        {
            return Err(Error::InvalidShape(
                "invalid device suballocation block or metadata limits".into(),
            ));
        }
        Ok(self)
    }
}

/// Actual shared native block bytes and range bookkeeping, separate from
/// whole-buffer cache usage and dedicated/staging ledger charges. A free
/// range is not free VRAM: its block remains physically allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuballocationUsage {
    pub config: SuballocationConfig,
    pub blocks: u64,
    pub backing_bytes: u64,
    pub idle_blocks: u64,
    pub retired_blocks: u64,
    pub live_slices: u64,
    pub live_range_bytes: u64,
    /// Includes alignment gaps and unallocated tails in nonretired blocks.
    pub available_range_bytes: u64,
    pub largest_free_range: u64,
    /// Unoccupied bytes still bound to retired blocks, unavailable to reuse.
    pub retired_free_bytes: u64,
    pub peak_backing_bytes: u64,
    pub peak_live_slices: u64,
    pub native_blocks_allocated: u64,
    pub slices_allocated: u64,
    pub slices_from_existing_blocks: u64,
    pub pressure_evicted_blocks: u64,
    /// Requests routed to dedicated allocations, not necessarily successful.
    pub dedicated_required_requests: u64,
    pub dedicated_preferred_requests: u64,
    /// Requirement exceeds block size, or configured block exceeds the heap.
    pub oversized_requests: u64,
    /// Mapped staging block backing, separate from device-local ranges.
    pub mapped_blocks: u64,
    pub mapped_bytes: u64,
    pub native_maps: u64,
    pub atom_alignment: u64,
    pub coherent_mapped_blocks: u64,
    pub noncoherent_mapped_blocks: u64,
    pub policy: SuballocationPolicy,
    /// Cumulative free-interval candidates visited by actual native
    /// range requests; includes unsuccessful searches, not Vulkan time.
    pub range_candidates_examined: u64,
    pub adaptive_minimum_retries: u64,
    pub smallest_block_bytes: u64,
    pub largest_block_bytes: u64,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SuballocationPurge {
    pub removed_blocks: u64,
    pub removed_bytes: u64,
    /// Active blocks are retired, not freed; existing ranges stay valid.
    pub retired_blocks: u64,
    pub retired_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Range {
    offset: u64,
    size: u64,
}
impl Range {
    fn end(self) -> u64 {
        // Constructed only from checked block-bounded arithmetic.
        self.offset + self.size
    }
}
fn align_up(value: u64, alignment: u64) -> Option<u64> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return None;
    }
    let mask = alignment - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

/// Sorted disjoint maximally coalesced free intervals; reserved vector
/// capacity permits releasing every extant lease without allocating metadata.
struct RangeBook {
    capacity: u64,
    free: Vec<Range>,
    live: u64,
    live_bytes: u64,
    probes: u64,
}
impl RangeBook {
    fn new(capacity: u64) -> Result<Self> {
        let mut free = Vec::new();
        free.try_reserve(3)
            .map_err(|_| Error::Internal("suballocation range metadata".into()))?;
        free.push(Range {
            offset: 0,
            size: capacity,
        });
        Ok(Self {
            capacity,
            free,
            live: 0,
            live_bytes: 0,
            probes: 0,
        })
    }
    fn reserve(&mut self, size: u64, alignment: u64) -> Result<Option<Range>> {
        if size == 0 || alignment == 0 || !alignment.is_power_of_two() {
            return Err(Error::Internal("invalid native range requirement".into()));
        }
        self.probes = self.probes.saturating_add(self.free.len() as u64);
        let Some((idx, offset)) = self
            .free
            .iter()
            .enumerate()
            .filter_map(|(idx, r)| {
                let offset = align_up(r.offset, alignment)?;
                let end = offset.checked_add(size)?;
                (end <= r.end()).then_some((idx, offset))
            })
            .min_by_key(|(idx, offset)| (self.free[*idx].size, *offset))
        else {
            return Ok(None);
        };
        let live = self.live.checked_add(1).ok_or(Error::Overflow)?;
        let live_bytes = self.live_bytes.checked_add(size).ok_or(Error::Overflow)?;
        // At most one extra free interval on split, and every active lease
        // could subsequently return its own interval. Reserve before mutation.
        let required = self
            .free
            .len()
            .checked_add(usize::try_from(live).map_err(|_| Error::Overflow)?)
            .and_then(|n| n.checked_add(1))
            .ok_or(Error::Overflow)?;
        self.free
            .try_reserve(required - self.free.len())
            .map_err(|_| Error::Internal("suballocation range metadata".into()))?;
        let prior = self.free.remove(idx);
        let end = offset.checked_add(size).ok_or(Error::Overflow)?;
        let mut next = idx;
        if prior.offset < offset {
            self.free.insert(
                next,
                Range {
                    offset: prior.offset,
                    size: offset - prior.offset,
                },
            );
            next += 1;
        }
        if end < prior.end() {
            self.free.insert(
                next,
                Range {
                    offset: end,
                    size: prior.end() - end,
                },
            );
        }
        self.live = live;
        self.live_bytes = live_bytes;
        Ok(Some(Range { offset, size }))
    }
    fn release(&mut self, mut range: Range) {
        let mut idx = self.free.partition_point(|r| r.offset < range.offset);
        debug_assert!(range.size > 0 && range.end() <= self.capacity);
        debug_assert!(self.live > 0 && self.live_bytes >= range.size);
        self.live -= 1;
        self.live_bytes -= range.size;
        if idx > 0 {
            let previous = self.free[idx - 1];
            debug_assert!(previous.end() <= range.offset);
            if previous.end() == range.offset {
                self.free.remove(idx - 1);
                idx -= 1;
                range.offset = previous.offset;
                range.size += previous.size;
            }
        }
        if idx < self.free.len() {
            let next = self.free[idx];
            debug_assert!(range.end() <= next.offset);
            if range.end() == next.offset {
                self.free.remove(idx);
                range.size += next.size;
            }
        }
        self.free.insert(idx, range);
        debug_assert!(self.free.capacity() >= self.free.len() + self.live as usize);
    }
    fn free_bytes(&self) -> u64 {
        self.capacity - self.live_bytes
    }
    fn largest(&self) -> u64 {
        self.free.iter().map(|range| range.size).max().unwrap_or(0)
    }
}

// Uniform block owner: one of two independent coalescing implementations.
enum BlockRanges {
    Sorted(RangeBook),
    Segregated(SegregatedBook),
}
impl BlockRanges {
    fn new(bytes: u64, fit: SuballocationFit) -> Result<Self> {
        Ok(match fit {
            SuballocationFit::SortedBestFit => Self::Sorted(RangeBook::new(bytes)?),
            SuballocationFit::SegregatedBestFit => Self::Segregated(SegregatedBook::new(bytes)?),
        })
    }
    fn reserve(&mut self, size: u64, alignment: u64) -> Result<Option<Range>> {
        match self {
            Self::Sorted(x) => x.reserve(size, alignment),
            Self::Segregated(x) => x.reserve(size, alignment),
        }
    }
    fn release(&mut self, range: Range) {
        match self {
            Self::Sorted(x) => x.release(range),
            Self::Segregated(x) => x.release(range),
        }
    }
    fn live(&self) -> u64 {
        match self {
            Self::Sorted(x) => x.live,
            Self::Segregated(x) => x.live,
        }
    }
    fn live_bytes(&self) -> u64 {
        match self {
            Self::Sorted(x) => x.live_bytes,
            Self::Segregated(x) => x.live_bytes,
        }
    }
    fn free_bytes(&self) -> u64 {
        match self {
            Self::Sorted(x) => x.free_bytes(),
            Self::Segregated(x) => x.free_bytes(),
        }
    }
    fn largest(&self) -> u64 {
        match self {
            Self::Sorted(x) => x.largest(),
            Self::Segregated(x) => x.largest(),
        }
    }
    fn probes(&self) -> u64 {
        match self {
            Self::Sorted(x) => x.probes,
            Self::Segregated(x) => x.probes,
        }
    }
}

// Isolate every staging allocation (including tail padding) to whole native
// noncoherent atoms. Host operations on different leases can therefore never
// flush/invalidate another live transfer range.
fn atom_isolated_requirement(
    mut req: vk::MemoryRequirements,
    atom: u64,
) -> Result<vk::MemoryRequirements> {
    if !atom.is_power_of_two() || !req.alignment.is_power_of_two() || req.size == 0 {
        return Err(Error::Internal("invalid atom alignment".into()));
    }
    req.alignment = req.alignment.max(atom);
    req.size = align_up(req.size, atom).ok_or(Error::Overflow)?;
    Ok(req)
}

struct MappedAddress(std::ptr::NonNull<u8>);
// SAFETY: this address is private to its Block. No slice/reference is exposed.
// All host accesses are serialized by native_lock and bounded to the range
// lease; ranges are atom aligned and GPU operations retain those leases until
// actual fences complete. Retiring a block does not unmap it until the last
// lease has been destroyed.
unsafe impl Send for MappedAddress {}
unsafe impl Sync for MappedAddress {}

struct Block {
    ctx: Arc<Context>,
    memory: vk::DeviceMemory,
    memory_type: u32,
    heap: u32,
    category: Category,
    bytes: u64,
    reservation: Reservation,
    // Serializes native bind/destroy operations on the same backing handle.
    native_lock: Mutex<()>,
    mapped: Option<MappedAddress>,
    coherent: bool,
}
impl Drop for Block {
    fn drop(&mut self) {
        // Every VkBuffer lease owns this block until its VkBuffer has been
        // destroyed. Unknown native completion instead retains the backing.
        if self.ctx.may_destroy() {
            unsafe {
                if self.mapped.is_some() {
                    self.ctx.device.unmap_memory(self.memory);
                }
                self.ctx.device.free_memory(self.memory, None);
            }
        } else {
            self.reservation.retain();
        }
    }
}
struct BlockEntry {
    block: Arc<Block>,
    ranges: BlockRanges,
    retired: bool,
}
#[derive(Default)]
struct State {
    entries: Vec<BlockEntry>,
    peak_backing_bytes: u64,
    peak_live_slices: u64,
    native_blocks_allocated: u64,
    slices_allocated: u64,
    slices_from_existing_blocks: u64,
    pressure_evicted_blocks: u64,
    dedicated_required_requests: u64,
    dedicated_preferred_requests: u64,
    oversized_requests: u64,
    native_maps: u64,
    reclaimed_probes: u64,
    adaptive_minimum_retries: u64,
}
impl State {
    fn live_slices(&self) -> u64 {
        self.entries.iter().map(|entry| entry.ranges.live()).sum()
    }
    fn backing_bytes(&self) -> u64 {
        // The shared physical ledger rejects aggregate byte overflow.
        self.entries.iter().map(|entry| entry.block.bytes).sum()
    }
    fn update_peaks(&mut self) {
        self.peak_backing_bytes = self.peak_backing_bytes.max(self.backing_bytes());
        self.peak_live_slices = self.peak_live_slices.max(self.live_slices());
    }
    fn remove_idle(&mut self) -> SuballocationPurge {
        let mut report = SuballocationPurge::default();
        // Drop only blocks with no range owners. Freeing the actual backing
        // releases its physical ledger reservation before a pressure retry.
        self.entries.retain(|entry| {
            if entry.ranges.live() == 0 {
                report.removed_blocks += 1;
                report.removed_bytes += entry.block.bytes;
                self.reclaimed_probes = self.reclaimed_probes.saturating_add(entry.ranges.probes());
                false
            } else {
                true
            }
        });
        report
    }
}
pub(crate) struct Suballocator {
    ctx: Arc<Context>,
    config: SuballocationConfig,
    host_mapped: bool,
    policy: SuballocationPolicy,
    state: Mutex<State>,
}
impl Suballocator {
    pub(crate) fn new(ctx: Arc<Context>, config: SuballocationConfig) -> Result<Arc<Self>> {
        Self::new_with_policy(ctx, config, SuballocationPolicy::default())
    }
    pub(crate) fn new_with_policy(
        ctx: Arc<Context>,
        config: SuballocationConfig,
        policy: SuballocationPolicy,
    ) -> Result<Arc<Self>> {
        config.check()?;
        policy.check(config)?;
        Ok(Arc::new(Self {
            ctx,
            config,
            host_mapped: false,
            policy,
            state: Mutex::new(State::default()),
        }))
    }
    pub(crate) fn new_mapped(ctx: Arc<Context>, config: SuballocationConfig) -> Result<Arc<Self>> {
        config.check()?;
        if config.block_bytes > isize::MAX as u64
            || !config
                .block_bytes
                .is_multiple_of(ctx.non_coherent_atom_size)
        {
            return Err(Error::InvalidShape(
                "mapped staging block must be atom-aligned and addressable".into(),
            ));
        }
        Ok(Arc::new(Self {
            ctx,
            config,
            host_mapped: true,
            policy: SuballocationPolicy::default(),
            state: Mutex::new(State::default()),
        }))
    }
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    pub(crate) fn snapshot(&self) -> SuballocationUsage {
        let state = self.lock();
        let mut usage = SuballocationUsage {
            config: self.config,
            blocks: state.entries.len() as u64,
            backing_bytes: state.backing_bytes(),
            idle_blocks: 0,
            retired_blocks: 0,
            live_slices: state.live_slices(),
            live_range_bytes: 0,
            available_range_bytes: 0,
            largest_free_range: 0,
            retired_free_bytes: 0,
            peak_backing_bytes: state.peak_backing_bytes,
            peak_live_slices: state.peak_live_slices,
            native_blocks_allocated: state.native_blocks_allocated,
            slices_allocated: state.slices_allocated,
            slices_from_existing_blocks: state.slices_from_existing_blocks,
            pressure_evicted_blocks: state.pressure_evicted_blocks,
            dedicated_required_requests: state.dedicated_required_requests,
            dedicated_preferred_requests: state.dedicated_preferred_requests,
            oversized_requests: state.oversized_requests,
            mapped_blocks: 0,
            mapped_bytes: 0,
            native_maps: state.native_maps,
            atom_alignment: if self.host_mapped {
                self.ctx.non_coherent_atom_size
            } else {
                1
            },
            coherent_mapped_blocks: 0,
            noncoherent_mapped_blocks: 0,
            policy: self.policy,
            range_candidates_examined: state.reclaimed_probes,
            adaptive_minimum_retries: state.adaptive_minimum_retries,
            smallest_block_bytes: 0,
            largest_block_bytes: 0,
        };
        for entry in &state.entries {
            usage.range_candidates_examined = usage
                .range_candidates_examined
                .saturating_add(entry.ranges.probes());
            usage.smallest_block_bytes = if usage.smallest_block_bytes == 0 {
                entry.block.bytes
            } else {
                usage.smallest_block_bytes.min(entry.block.bytes)
            };
            usage.largest_block_bytes = usage.largest_block_bytes.max(entry.block.bytes);
            if entry.block.mapped.is_some() {
                usage.mapped_blocks += 1;
                usage.mapped_bytes += entry.block.bytes;
                if entry.block.coherent {
                    usage.coherent_mapped_blocks += 1;
                } else {
                    usage.noncoherent_mapped_blocks += 1;
                }
            }
            usage.live_range_bytes += entry.ranges.live_bytes();
            if entry.retired {
                usage.retired_blocks += 1;
                usage.retired_free_bytes += entry.ranges.free_bytes();
            } else {
                usage.idle_blocks += u64::from(entry.ranges.live() == 0);
                usage.available_range_bytes += entry.ranges.free_bytes();
                usage.largest_free_range = usage.largest_free_range.max(entry.ranges.largest());
            }
        }
        usage
    }
    pub(crate) fn evict_idle_for_pressure(&self) -> bool {
        let mut state = self.lock();
        let report = state.remove_idle();
        state.pressure_evicted_blocks = state
            .pressure_evicted_blocks
            .saturating_add(report.removed_blocks);
        report.removed_blocks != 0
    }
    pub(crate) fn purge(&self) -> SuballocationPurge {
        let mut state = self.lock();
        let mut report = state.remove_idle();
        for entry in &mut state.entries {
            if !entry.retired {
                entry.retired = true;
                entry.block.reservation.retire();
                report.retired_blocks += 1;
                report.retired_bytes += entry.block.bytes;
            }
        }
        report
    }
    // Returns None only for the explicit native dedicated path. Capacity or
    // admission failures are errors, never hidden dedicated/CPU fallback.
    pub(crate) fn acquire(
        self: &Arc<Self>,
        mut requirement: vk::MemoryRequirements,
        memory_type: u32,
        category: Category,
        requires_dedicated: bool,
        prefers_dedicated: bool,
    ) -> Result<Option<RangeLease>> {
        self.ctx.check_health()?;
        if self.host_mapped != matches!(category, Category::Staging) {
            return Err(Error::Internal("shared allocator category mismatch".into()));
        }
        let types = &self.ctx.memory.memory_types[..self.ctx.memory.memory_type_count as usize];
        let memory = types.get(memory_type as usize).ok_or(Error::Overflow)?;
        let required_flags = if self.host_mapped {
            vk::MemoryPropertyFlags::HOST_VISIBLE
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        if requirement.memory_type_bits & (1u32.checked_shl(memory_type).ok_or(Error::Overflow)?)
            == 0
            || !memory.property_flags.contains(required_flags)
        {
            return Err(Error::Internal("incompatible shared memory type".into()));
        }
        let heap_index = memory.heap_index;
        let heaps = &self.ctx.memory.memory_heaps[..self.ctx.memory.memory_heap_count as usize];
        let heap = heaps.get(heap_index as usize).ok_or(Error::Overflow)?;
        if requirement.size == 0 || !requirement.alignment.is_power_of_two() {
            return Err(Error::Internal("invalid Vulkan memory requirements".into()));
        }
        let mut state = self.lock();
        self.ctx.check_health()?;
        if requires_dedicated {
            state.dedicated_required_requests = state.dedicated_required_requests.saturating_add(1);
            return Ok(None);
        }
        if prefers_dedicated {
            state.dedicated_preferred_requests =
                state.dedicated_preferred_requests.saturating_add(1);
            return Ok(None);
        }
        if self.host_mapped {
            let atom = self.ctx.non_coherent_atom_size;
            requirement = atom_isolated_requirement(requirement, atom)?;
        }
        let minimum_block = match self.policy.growth {
            SuballocationGrowth::Fixed => self.config.block_bytes,
            SuballocationGrowth::Adaptive { min_block_bytes } => requirement
                .size
                .max(min_block_bytes)
                .checked_next_power_of_two()
                .unwrap_or(u64::MAX),
        };
        if requirement.size > self.config.block_bytes
            || minimum_block > self.config.block_bytes
            || minimum_block > heap.size
        {
            state.oversized_requests = state.oversized_requests.saturating_add(1);
            return Ok(None);
        }
        if state.live_slices() >= self.config.max_live_slices {
            return Err(Error::Limit {
                name: if self.host_mapped {
                    "shared staging live slice count"
                } else {
                    "shared device live slice count"
                },
                requested: state.live_slices() + 1,
                maximum: self.config.max_live_slices,
            });
        }
        for entry in &mut state.entries {
            if !entry.retired
                && entry.block.memory_type == memory_type
                && entry.block.category == category
            {
                if let Some(range) = entry
                    .ranges
                    .reserve(requirement.size, requirement.alignment)?
                {
                    let block = entry.block.clone();
                    state.slices_allocated = state.slices_allocated.saturating_add(1);
                    state.slices_from_existing_blocks =
                        state.slices_from_existing_blocks.saturating_add(1);
                    state.update_peaks();
                    return Ok(Some(RangeLease {
                        owner: Arc::downgrade(self),
                        block,
                        range,
                    }));
                }
            }
        }
        let preferred_block = match self.policy.growth {
            SuballocationGrowth::Fixed => minimum_block,
            SuballocationGrowth::Adaptive { .. } => {
                let prior = state
                    .entries
                    .iter()
                    .filter(|e| {
                        !e.retired
                            && e.block.memory_type == memory_type
                            && e.block.category == category
                    })
                    .map(|e| e.block.bytes)
                    .max()
                    .unwrap_or(0);
                // Preserve explicit upper and physical heap bounds. The
                // subsequent ledger and vkAllocateMemory enforce actual
                // limits. No alternate memory type or CPU fallback.
                let heap_power = 1u64 << (63 - heap.size.leading_zeros());
                prior
                    .saturating_mul(2)
                    .max(minimum_block)
                    .min(self.config.block_bytes)
                    .min(heap_power)
            }
        };
        let first = self.allocate_preferred(
            &mut state,
            memory_type,
            heap_index,
            heap.size,
            category,
            requirement,
            minimum_block,
            preferred_block,
        );
        let (entry, range) = match first {
            Ok(entry) => entry,
            Err(error) if pressure_error(&error) => {
                let report = state.remove_idle();
                if report.removed_blocks == 0 {
                    return Err(error);
                }
                state.pressure_evicted_blocks = state
                    .pressure_evicted_blocks
                    .saturating_add(report.removed_blocks);
                self.allocate_preferred(
                    &mut state,
                    memory_type,
                    heap_index,
                    heap.size,
                    category,
                    requirement,
                    minimum_block,
                    preferred_block,
                )?
            }
            Err(error) => return Err(error),
        };
        let block = entry.block.clone();
        if block.mapped.is_some() {
            state.native_maps = state.native_maps.saturating_add(1);
        }
        state.entries.push(entry);
        state.native_blocks_allocated = state.native_blocks_allocated.saturating_add(1);
        state.slices_allocated = state.slices_allocated.saturating_add(1);
        state.update_peaks();
        Ok(Some(RangeLease {
            owner: Arc::downgrade(self),
            block,
            range,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate_preferred(
        &self,
        state: &mut State,
        memory_type: u32,
        heap_index: u32,
        heap_size: u64,
        category: Category,
        requirement: vk::MemoryRequirements,
        minimum: u64,
        preferred: u64,
    ) -> Result<(BlockEntry, Range)> {
        let first = self.allocate_block(
            state,
            memory_type,
            heap_index,
            heap_size,
            category,
            requirement,
            preferred,
        );
        match first {
            Err(error) if preferred > minimum && pressure_error(&error) => {
                state.adaptive_minimum_retries = state.adaptive_minimum_retries.saturating_add(1);
                self.allocate_block(
                    state,
                    memory_type,
                    heap_index,
                    heap_size,
                    category,
                    requirement,
                    minimum,
                )
            }
            other => other,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate_block(
        &self,
        state: &mut State,
        memory_type: u32,
        heap_index: u32,
        heap_size: u64,
        category: Category,
        requirement: vk::MemoryRequirements,
        block_bytes: u64,
    ) -> Result<(BlockEntry, Range)> {
        let count = state.entries.len() as u64;
        if count >= self.config.max_blocks {
            return Err(Error::Limit {
                name: if self.host_mapped {
                    "shared staging block count"
                } else {
                    "shared device block count"
                },
                requested: count + 1,
                maximum: self.config.max_blocks,
            });
        }
        // Heap size is a capacity, not a measured current free-memory value.
        // Track this allocator's shared blocks in that heap. Dedicated and
        // staging allocations remain independently bounded by MemoryBudget.
        let heap_backing = state
            .entries
            .iter()
            .filter(|entry| entry.block.heap == heap_index)
            .try_fold(block_bytes, |sum, entry| {
                sum.checked_add(entry.block.bytes).ok_or(Error::Overflow)
            })?;
        if heap_backing > heap_size {
            return Err(Error::Limit {
                name: if self.host_mapped {
                    "shared staging heap capacity"
                } else {
                    "shared device heap capacity"
                },
                requested: heap_backing,
                maximum: heap_size,
            });
        }
        state
            .entries
            .try_reserve(1)
            .map_err(|_| Error::Internal("shared block metadata".into()))?;
        // All metadata is reserved before vkAllocateMemory, so a native
        // block is counted only after the actual driver allocation succeeds.
        let mut ranges = BlockRanges::new(block_bytes, self.policy.fit)?;
        let range = ranges
            .reserve(requirement.size, requirement.alignment)?
            .ok_or_else(|| Error::Internal("new shared block must fit at zero".into()))?;
        let mut reservation = self.ctx.ledger.reserve_at(
            category,
            block_bytes,
            if self.host_mapped {
                "mapped-shared-block"
            } else {
                "device-shared-block"
            },
            memory_type,
            self.ctx.memory.memory_types[memory_type as usize].heap_index,
        )?;
        let memory = unsafe {
            self.ctx.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(block_bytes)
                    .memory_type_index(memory_type),
                category,
            )
        }
        .map_err(|e| Error::vk("vkAllocateMemory(shared block)", e))?;
        let mapped = if self.host_mapped {
            match unsafe {
                self.ctx
                    .device
                    .map_memory(memory, 0, block_bytes, vk::MemoryMapFlags::empty())
            } {
                Ok(ptr) => match std::ptr::NonNull::new(ptr.cast::<u8>()) {
                    Some(ptr) => Some(MappedAddress(ptr)),
                    None => {
                        unsafe {
                            self.ctx.device.unmap_memory(memory);
                            self.ctx.device.free_memory(memory, None);
                        }
                        return Err(Error::Internal("null mapped staging block pointer".into()));
                    }
                },
                Err(err) => {
                    unsafe { self.ctx.device.free_memory(memory, None) };
                    return Err(Error::vk("vkMapMemory(shared staging block)", err));
                }
            }
        } else {
            None
        };
        let coherent = self.ctx.memory.memory_types[memory_type as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        reservation.commit();
        Ok((
            BlockEntry {
                block: Arc::new(Block {
                    ctx: self.ctx.clone(),
                    memory,
                    memory_type,
                    heap: heap_index,
                    category,
                    bytes: block_bytes,
                    reservation,
                    native_lock: Mutex::new(()),
                    mapped,
                    coherent,
                }),
                ranges,
                retired: false,
            },
            range,
        ))
    }

    fn release(&self, block: &Arc<Block>, range: Range) {
        let mut state = self.lock();
        let Some(idx) = state
            .entries
            .iter()
            .position(|e| Arc::ptr_eq(&e.block, block))
        else {
            // Only possible if the state invariant was broken; never recycle.
            return;
        };
        let entry = &mut state.entries[idx];
        entry.ranges.release(range);
        if self.ctx.check_health().is_err() {
            entry.retired = true;
            entry.block.reservation.retire();
        }
        if entry.ranges.live() == 0 {
            let retired = entry.retired;
            let idle_count = state
                .entries
                .iter()
                .filter(|e| e.ranges.live() == 0)
                .count() as u64;
            if retired || idle_count > self.config.max_idle_blocks {
                let removed = state.entries.swap_remove(idx);
                state.reclaimed_probes = state
                    .reclaimed_probes
                    .saturating_add(removed.ranges.probes());
            }
        }
    }
}
pub(crate) fn pressure_error(error: &Error) -> bool {
    matches!(
        error,
        Error::Limit {
            name: "device memory budget"
                | "total memory budget"
                | "memory allocation count"
                | "shared device block count"
                | "shared device heap capacity"
                | "staging memory budget"
                | "shared staging block count"
                | "shared staging heap capacity",
            ..
        } | Error::Vulkan {
            code: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            ..
        }
    )
}

pub(crate) struct RangeLease {
    owner: Weak<Suballocator>,
    block: Arc<Block>,
    range: Range,
}
impl RangeLease {
    pub(crate) fn backing_id(&self) -> u64 {
        self.block.reservation.id()
    }
    pub(crate) fn memory(&self) -> vk::DeviceMemory {
        self.block.memory
    }
    pub(crate) fn offset(&self) -> u64 {
        self.range.offset
    }
    pub(crate) fn reserved_bytes(&self) -> u64 {
        self.range.size
    }
    /// SAFETY: source must reference at least bytes initialized readable bytes
    /// and not overlap the block. Caller owns a unique staging Allocation;
    /// it has not yet been submitted for GPU use.
    pub(crate) unsafe fn write_raw(&self, source: *const u8, bytes: usize) -> Result<()> {
        self.block.ctx.check_health()?;
        let _lock = self
            .block
            .native_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let address = self.mapped_range(bytes)?;
        unsafe { std::ptr::copy_nonoverlapping(source, address, bytes) };
        if !self.block.coherent {
            let range = [vk::MappedMemoryRange::default()
                .memory(self.block.memory)
                .offset(self.range.offset)
                .size(self.range.size)];
            unsafe { self.block.ctx.device.flush_mapped_memory_ranges(&range) }
                .map_err(|e| Error::vk("vkFlushMappedMemoryRanges(shared staging)", e))?;
        }
        Ok(())
    }
    /// SAFETY: destination must be valid writable bytes, not overlap block.
    /// Caller has proved native completion of the readback before reading.
    pub(crate) unsafe fn read_raw(&self, destination: *mut u8, bytes: usize) -> Result<()> {
        self.block.ctx.check_health()?;
        let _lock = self
            .block
            .native_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let address = self.mapped_range(bytes)?;
        if !self.block.coherent {
            let range = [vk::MappedMemoryRange::default()
                .memory(self.block.memory)
                .offset(self.range.offset)
                .size(self.range.size)];
            unsafe {
                self.block
                    .ctx
                    .device
                    .invalidate_mapped_memory_ranges(&range)
            }
            .map_err(|e| Error::vk("vkInvalidateMappedMemoryRanges(shared staging)", e))?;
        }
        unsafe { std::ptr::copy_nonoverlapping(address, destination, bytes) };
        Ok(())
    }
    fn mapped_range(&self, bytes: usize) -> Result<*mut u8> {
        let address =
            self.block.mapped.as_ref().ok_or_else(|| {
                Error::Internal("device-local shared block cannot be mapped".into())
            })?;
        let bytes = u64::try_from(bytes).map_err(|_| Error::Overflow)?;
        if bytes > self.range.size || self.range.end() > self.block.bytes {
            return Err(Error::InvalidShape(
                "mapped staging view exceeds its range".into(),
            ));
        }
        let offset = usize::try_from(self.range.offset).map_err(|_| Error::Overflow)?;
        // Block construction bounded the pointer span to isize::MAX.
        Ok(unsafe { address.0.as_ptr().add(offset) })
    }
    pub(crate) fn bind(&self, buffer: vk::Buffer) -> std::result::Result<(), vk::Result> {
        let _lock = self
            .block
            .native_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe {
            self.block
                .ctx
                .device
                .bind_buffer_memory(buffer, self.block.memory, self.range.offset)
        }
    }
    pub(crate) fn destroy_buffer(&self, buffer: vk::Buffer) {
        let _lock = self
            .block
            .native_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe { self.block.ctx.device.destroy_buffer(buffer, None) }
    }
}
impl Drop for RangeLease {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.upgrade() {
            owner.release(&self.block, self.range);
        }
        // If no backend owner remains, the last live VkBuffer lease drops
        // the shared block directly rather than keeping idle backing alive.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alignment_and_fragmentation_coalesce() {
        let mut book = RangeBook::new(128).unwrap();
        let a = book.reserve(13, 1).unwrap().unwrap();
        let b = book.reserve(17, 32).unwrap().unwrap();
        let c = book.reserve(19, 16).unwrap().unwrap();
        assert_eq!(a.offset, 0);
        assert_eq!(b.offset, 32);
        assert_eq!(c.offset, 64);
        // 16..35 overlaps b; use the next fitting aligned interval.
        assert!(a.end() <= b.offset || b.end() <= a.offset);
        assert!(b.end() <= c.offset || c.end() <= b.offset);
        book.release(b);
        book.release(c);
        book.release(a);
        assert_eq!(
            book.free,
            [Range {
                offset: 0,
                size: 128
            }]
        );
        assert_eq!(book.live, 0);
        assert_eq!(book.free_bytes(), 128);
    }
    #[test]
    fn deterministic_fragmentation_matches_independent_byte_occupancy() {
        let mut book = RangeBook::new(512).unwrap();
        let mut occupied = [false; 512];
        let mut active = Vec::new();
        let mut seed = 0x1234_5678u64;
        for _ in 0..3000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            if !active.is_empty() && (seed >> 60) < 6 {
                let idx = (seed as usize) % active.len();
                let range: Range = active.swap_remove(idx);
                for flag in &mut occupied[range.offset as usize..range.end() as usize] {
                    assert!(*flag);
                    *flag = false;
                }
                book.release(range);
            } else {
                let size = ((seed >> 16) % 47 + 1) as usize;
                let alignment = 1usize << ((seed >> 24) % 7);
                let exists = (0..=512 - size)
                    .step_by(alignment)
                    .any(|at| occupied[at..at + size].iter().all(|value| !*value));
                let range = book.reserve(size as u64, alignment as u64).unwrap();
                assert_eq!(range.is_some(), exists);
                if let Some(range) = range {
                    assert_eq!(range.offset % alignment as u64, 0);
                    for flag in &mut occupied[range.offset as usize..range.end() as usize] {
                        assert!(!*flag);
                        *flag = true;
                    }
                    active.push(range);
                }
            }
            let free = occupied.iter().filter(|&&v| !v).count();
            assert_eq!(book.free_bytes(), free as u64);
            assert_eq!(book.live, active.len() as u64);
            // Free intervals must describe every free byte, with no
            // adjacent unmerged intervals or hidden holes.
            assert!(book.free.windows(2).all(|w| w[0].end() < w[1].offset));
            let mut expected = [false; 512];
            for interval in &book.free {
                for bit in &mut expected[interval.offset as usize..interval.end() as usize] {
                    assert!(!*bit);
                    *bit = true;
                }
            }
            assert!(occupied.iter().zip(expected).all(|(&a, b)| a != b));
        }
        for range in active {
            book.release(range);
        }
        assert_eq!(
            book.free,
            [Range {
                offset: 0,
                size: 512
            }]
        );
    }

    #[test]
    #[ignore = "requires real Vulkan ICD"]
    fn actual_native_binding_alignment_and_lease_pressure() {
        use crate::{
            device_pool::{DeviceKind, DevicePool},
            AdapterKind, AdapterPolicy, AdapterSelector, MemoryBudget,
        };
        let index = std::env::var("AIXR_VULKAN_DEVICE").map_or(0, |v| v.parse().unwrap());
        let ctx = Context::new(
            AdapterSelector::Index(index),
            AdapterPolicy::AnyVulkan,
            MemoryBudget {
                max_device_bytes: 4096,
                max_staging_bytes: 4096,
                max_total_bytes: 8192,
                max_allocations: 2,
            },
        )
        .unwrap();
        if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
            assert_eq!(ctx.info.kind, AdapterKind::SoftwareCpu);
        }
        let pool = DevicePool::new_suballocated(
            ctx.clone(),
            SuballocationConfig {
                block_bytes: 4096,
                max_blocks: 1,
                max_idle_blocks: 1,
                max_live_slices: 8,
            },
        )
        .unwrap();
        let a = Arc::new(pool.acquire(68, DeviceKind::Tensor).unwrap());
        let alias = a.clone();
        let b = pool.acquire(84, DeviceKind::Tensor).unwrap();
        let (am, ao) = a.memory_binding();
        let (bm, bo) = b.memory_binding();
        // Actual VkDeviceMemory identity and vkGetBufferMemoryRequirements;
        // distinct VkBuffer handles with aligned, non-overlapping bindings.
        assert_ne!(a.buffer, b.buffer);
        assert_eq!(am, bm);
        let ar = unsafe { ctx.device.get_buffer_memory_requirements(a.buffer) };
        let br = unsafe { ctx.device.get_buffer_memory_requirements(b.buffer) };
        assert_eq!(ao % ar.alignment, 0);
        assert_eq!(bo % br.alignment, 0);
        assert!(ao + ar.size <= bo || bo + br.size <= ao);
        assert_eq!(ctx.ledger.snapshot().device.live_allocations, 1);
        assert_eq!(ctx.ledger.snapshot().device.live_bytes, 4096);
        assert_eq!(
            pool.suballocation_usage().unwrap().live_range_bytes,
            ar.size + br.size
        );
        drop(a);
        assert_eq!(pool.suballocation_usage().unwrap().live_slices, 2);
        drop(alias);
        // First range is available but b remains live.
        let c = pool.acquire(68, DeviceKind::Tensor).unwrap();
        assert_eq!(c.memory_binding(), (am, ao));
        assert!(matches!(
            pool.acquire(16, DeviceKind::Parameter),
            Err(Error::Limit { .. })
        ));
        let purge = pool.purge_suballocation().unwrap();
        assert_eq!((purge.removed_blocks, purge.retired_blocks), (0, 1));
        assert_eq!(ctx.ledger.snapshot().device.live_bytes, 4096);
        assert!(matches!(
            pool.acquire(16, DeviceKind::Tensor),
            Err(Error::Limit { .. })
        ));
        drop(c);
        drop(b);
        assert_eq!(ctx.ledger.snapshot().device.live_bytes, 0);
        // Reclaim idle tensor block on a parameter request at the cap.
        let d = pool.acquire(16, DeviceKind::Tensor).unwrap();
        drop(d);
        let p = pool.acquire(16, DeviceKind::Parameter).unwrap();
        assert_eq!(ctx.ledger.snapshot().tensor.live_allocations, 0);
        assert_eq!(ctx.ledger.snapshot().parameter.live_allocations, 1);
        assert_eq!(
            pool.suballocation_usage().unwrap().pressure_evicted_blocks,
            1
        );
        // Drop allocator owner while a buffer remains live: backing outlives
        // the pool and no idle cache is retained by the range owner.
        drop(pool);
        assert_eq!(ctx.ledger.snapshot().device.live_bytes, 4096);
        drop(p);
        assert_eq!(ctx.ledger.snapshot().total.live_allocations, 0);
    }

    #[test]
    fn checked_bounds_reject_without_mutation() {
        let mut book = RangeBook::new(u64::MAX).unwrap();
        let a = book.reserve(u64::MAX - 2, 1).unwrap().unwrap();
        assert_eq!(book.free_bytes(), 2);
        assert!(book.reserve(1, 4).unwrap().is_none());
        assert!(book.reserve(0, 1).is_err());
        assert!(book.reserve(1, 3).is_err());
        book.release(a);
        assert_eq!(book.free_bytes(), u64::MAX);
        assert_eq!(align_up(u64::MAX, 2), None);
    }
}

#[cfg(test)]
mod mapped_tests {
    use super::*;
    #[test]
    fn atom_isolation_exact_bounds_no_overlapping_noncoherent_atoms() {
        let req = |size, alignment| vk::MemoryRequirements {
            size,
            alignment,
            memory_type_bits: 1,
        };
        for atom in [1, 4, 16, 64, 256] {
            let mut book = RangeBook::new(4096).unwrap();
            let mut ranges = Vec::new();
            for size in [3, 17, 19, 65, 128, 257, 4, 201] {
                let rounded = atom_isolated_requirement(req(size, 8), atom).unwrap();
                let range = book
                    .reserve(rounded.size, rounded.alignment)
                    .unwrap()
                    .unwrap();
                assert_eq!(range.offset % atom, 0);
                assert_eq!(range.size % atom, 0);
                assert!(range.size >= size);
                assert!(range.size - size < atom);
                for prior in &ranges {
                    let prior: &Range = prior;
                    assert!(prior.end() <= range.offset || range.end() <= prior.offset);
                }
                ranges.push(range);
            }
            for range in ranges {
                book.release(range);
            }
            assert_eq!(book.free_bytes(), 4096);
        }
        assert!(atom_isolated_requirement(req(u64::MAX, 8), 64).is_err());
        assert!(atom_isolated_requirement(req(1, 8), 3).is_err());
        assert!(atom_isolated_requirement(req(1, 0), 64).is_err());
    }
    #[test]
    #[ignore = "requires actual Vulkan ICD"]
    fn native_staging_buffer_bindings_are_disjoint_and_mapped_once() {
        let index = std::env::var("AIXR_VULKAN_DEVICE").map_or(0, |v| v.parse().unwrap());
        let ctx = Context::new(
            crate::AdapterSelector::Index(index),
            crate::AdapterPolicy::AnyVulkan,
            crate::MemoryBudget::UNLIMITED,
        )
        .unwrap();
        if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
            assert_eq!(ctx.info.kind, crate::AdapterKind::SoftwareCpu);
        }
        let atom = ctx.non_coherent_atom_size;
        let bytes = atom.max(4096);
        let pool = Suballocator::new_mapped(
            ctx.clone(),
            SuballocationConfig {
                block_bytes: bytes,
                max_blocks: 2,
                max_idle_blocks: 1,
                max_live_slices: 8,
            },
        )
        .unwrap();
        let mut a = crate::memory::Allocation::mapped_staging(
            ctx.clone(),
            32,
            vk::BufferUsageFlags::TRANSFER_SRC,
            &pool,
        )
        .unwrap();
        let mut b = crate::memory::Allocation::mapped_staging(
            ctx.clone(),
            64,
            vk::BufferUsageFlags::TRANSFER_DST,
            &pool,
        )
        .unwrap();
        let (am, ao) = a.memory_binding();
        let (bm, bo) = b.memory_binding();
        assert_eq!(am, bm);
        assert_ne!(a.buffer, b.buffer);
        assert_eq!(ao % atom, 0);
        assert_eq!(bo % atom, 0);
        assert_eq!(a.allocation_bytes % atom, 0);
        assert_eq!(b.allocation_bytes % atom, 0);
        assert!(ao + a.allocation_bytes <= bo || bo + b.allocation_bytes <= ao);
        a.write_f32(&[1., 2., 3., 4.]).unwrap();
        b.write_u32(&[0x90000001, 0xabcdef00]).unwrap();
        assert_eq!(a.read_f32(4).unwrap(), vec![1., 2., 3., 4.]);
        assert_eq!(b.read_u32(2).unwrap(), vec![0x90000001, 0xabcdef00]);
        assert_eq!(pool.snapshot().native_maps, 1);
        assert_eq!(ctx.ledger.snapshot().staging.live_bytes, bytes);
        eprintln!(
            "actual native mapped staging atom={atom}; offsets=({ao},{bo}); usage={:?}",
            pool.snapshot()
        );
        drop(a);
        drop(b);
        pool.purge();
        assert_eq!(ctx.ledger.snapshot().total.live_bytes, 0);
    }
}
