use crate::{context::Context, memory::Allocation, Error, Result};
use ash::vk;
use std::{
    ops::{Deref, DerefMut},
    sync::{Arc, Mutex, MutexGuard},
};

/// Opt-in cache ceilings for idle real VkDeviceMemory staging allocations.
/// In-flight allocations and cache entries remain governed by MemoryBudget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingPoolConfig {
    pub max_cached_bytes: u64,
    pub max_cached_allocations: u64,
}
impl StagingPoolConfig {
    pub const DISABLED: Self = Self {
        max_cached_bytes: 0,
        max_cached_allocations: 0,
    };
    fn enabled(self) -> bool {
        self.max_cached_bytes != 0 && self.max_cached_allocations != 0
    }
}
impl Default for StagingPoolConfig {
    fn default() -> Self {
        Self::DISABLED
    }
}

/// Cumulative pool activity and consistent instantaneous idle/leased allocation
/// charges. The ledger still includes both idle and leased allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingPoolUsage {
    pub config: StagingPoolConfig,
    pub cached_bytes: u64,
    pub cached_allocations: u64,
    pub checked_out_bytes: u64,
    pub checked_out_allocations: u64,
    pub peak_cached_bytes: u64,
    pub peak_cached_allocations: u64,
    pub peak_checked_out_bytes: u64,
    pub peak_checked_out_allocations: u64,
    pub hits: u64,
    pub misses: u64,
    /// Created native VkBuffers. In mapped shared-block mode, consult the
    /// separate suballocation snapshot for physical VkDeviceMemory counts.
    pub new_allocations: u64,
    pub failed_allocations: u64,
    pub recycled: u64,
    pub discarded: u64,
    /// Subset of discarded: leases not explicitly finished after transfer.
    pub unfinished_discarded: u64,
    pub purged_bytes: u64,
    pub purged_allocations: u64,
    pub pressure_retries: u64,
    pub pressure_evicted_bytes: u64,
    pub pressure_evicted_allocations: u64,
}
impl StagingPoolUsage {
    fn new(config: StagingPoolConfig) -> Self {
        Self {
            config,
            cached_bytes: 0,
            cached_allocations: 0,
            checked_out_bytes: 0,
            checked_out_allocations: 0,
            peak_cached_bytes: 0,
            peak_cached_allocations: 0,
            peak_checked_out_bytes: 0,
            peak_checked_out_allocations: 0,
            hits: 0,
            misses: 0,
            new_allocations: 0,
            failed_allocations: 0,
            recycled: 0,
            discarded: 0,
            unfinished_discarded: 0,
            purged_bytes: 0,
            purged_allocations: 0,
            pressure_retries: 0,
            pressure_evicted_bytes: 0,
            pressure_evicted_allocations: 0,
        }
    }
    fn checkout(&mut self, bytes: u64) {
        self.checked_out_bytes += bytes;
        self.checked_out_allocations += 1;
        self.peak_checked_out_bytes = self.peak_checked_out_bytes.max(self.checked_out_bytes);
        self.peak_checked_out_allocations = self
            .peak_checked_out_allocations
            .max(self.checked_out_allocations);
    }
    fn checkin(&mut self, bytes: u64) {
        self.checked_out_bytes -= bytes;
        self.checked_out_allocations -= 1;
    }
}
/// Idle allocations removed by an explicit purge. Native freeing follows
/// the existing context health policy; unknown completion may retain charge.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct StagingPoolPurge {
    pub removed_bytes: u64,
    pub removed_allocations: u64,
}

struct Entry {
    usage: vk::BufferUsageFlags,
    allocation: Allocation,
}
struct State {
    entries: Vec<Entry>,
    usage: StagingPoolUsage,
    generation: u64,
    recycling_disabled: bool,
}
pub(crate) struct StagingPool {
    // The backend owns the pool. Context does NOT own the pool, avoiding
    // a cycle through cached allocations that themselves retain Context.
    ctx: Arc<Context>,
    state: Mutex<State>,
    mapped: Option<Arc<crate::suballocation::Suballocator>>,
}
impl StagingPool {
    pub(crate) fn new(ctx: Arc<Context>, config: StagingPoolConfig) -> Arc<Self> {
        Arc::new(Self {
            ctx,
            mapped: None,
            state: Mutex::new(State {
                entries: Vec::new(),
                usage: StagingPoolUsage::new(config),
                generation: 0,
                recycling_disabled: false,
            }),
        })
    }
    pub(crate) fn new_mapped(
        ctx: Arc<Context>,
        config: crate::SuballocationConfig,
    ) -> Result<Arc<Self>> {
        // Whole-buffer caching and shared ranges are deliberately exclusive.
        let mapped = crate::suballocation::Suballocator::new_mapped(ctx.clone(), config)?;
        Ok(Arc::new(Self {
            ctx,
            state: Mutex::new(State {
                entries: Vec::new(),
                usage: StagingPoolUsage::new(StagingPoolConfig::DISABLED),
                generation: 0,
                recycling_disabled: false,
            }),
            mapped: Some(mapped),
        }))
    }
    pub(crate) fn mapped_usage(&self) -> Option<crate::SuballocationUsage> {
        self.mapped.as_ref().map(|pool| pool.snapshot())
    }
    pub(crate) fn purge_mapped(&self) -> Option<crate::SuballocationPurge> {
        self.mapped.as_ref().map(|pool| pool.purge())
    }
    /// Reclaim only unused backing, leaving current leases and their
    /// generations unchanged. Called by the opt-in pressure coordinator.
    pub(crate) fn evict_idle_for_pressure(&self) -> bool {
        if let Some(pool) = &self.mapped {
            return pool.evict_idle_for_pressure();
        }
        let entries = {
            let mut s = self.lock();
            if s.entries.is_empty() {
                return false;
            }
            s.usage.pressure_retries = s.usage.pressure_retries.saturating_add(1);
            s.usage.pressure_evicted_bytes = s
                .usage
                .pressure_evicted_bytes
                .saturating_add(s.usage.cached_bytes);
            s.usage.pressure_evicted_allocations = s
                .usage
                .pressure_evicted_allocations
                .saturating_add(s.usage.cached_allocations);
            s.usage.cached_bytes = 0;
            s.usage.cached_allocations = 0;
            std::mem::take(&mut s.entries)
        };
        drop(entries);
        true
    }
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    pub(crate) fn snapshot(&self) -> StagingPoolUsage {
        self.lock().usage
    }
    /// Purge all idle entries and invalidate leases from older generations.
    /// Never destroy an allocation checked out to a concurrent transfer.
    pub(crate) fn purge(&self) -> StagingPoolPurge {
        let (entries, report) = {
            let mut s = self.lock();
            let report = StagingPoolPurge {
                removed_bytes: s.usage.cached_bytes,
                removed_allocations: s.usage.cached_allocations,
            };
            let entries = std::mem::take(&mut s.entries);
            s.usage.cached_bytes = 0;
            s.usage.cached_allocations = 0;
            s.usage.purged_bytes = s.usage.purged_bytes.saturating_add(report.removed_bytes);
            s.usage.purged_allocations = s
                .usage
                .purged_allocations
                .saturating_add(report.removed_allocations);
            if let Some(next) = s.generation.checked_add(1) {
                s.generation = next;
            } else {
                s.recycling_disabled = true;
            }
            (entries, report)
        };
        // Native free and ledger updates occur outside the pool mutex.
        drop(entries);
        report
    }
    pub(crate) fn acquire(
        self: &Arc<Self>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<StagingLease> {
        self.ctx.check_health()?;
        if bytes == 0
            || !matches!(
                usage,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST
            )
        {
            return Err(Error::Internal("invalid staging pool request".into()));
        }
        let generation = {
            let mut s = self.lock();
            let generation = s.generation;
            // Best fit within same transfer direction. No hidden memory
            // property/usage change or return of an undersized buffer.
            let hit = s
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.usage == usage && e.allocation.bytes >= bytes)
                .min_by_key(|(_, e)| e.allocation.bytes)
                .map(|(i, _)| i);
            if let Some(i) = hit {
                let entry = s.entries.swap_remove(i);
                let size = entry.allocation.allocation_bytes;
                s.usage.cached_bytes -= size;
                s.usage.cached_allocations -= 1;
                s.usage.hits = s.usage.hits.saturating_add(1);
                s.usage.checkout(size);
                entry.allocation.mark_checkout("staging-lease");
                return Ok(StagingLease {
                    pool: self.clone(),
                    allocation: Some(entry.allocation),
                    usage,
                    generation,
                    finished: false,
                });
            }
            s.usage.misses = s.usage.misses.saturating_add(1);
            generation
        };
        // Allocation+ledger reservation (including a possible rejection)
        // happens outside the pool lock, preventing nested lock inversion.
        let allocation = match &self.mapped {
            Some(allocator) => {
                Allocation::mapped_staging(self.ctx.clone(), bytes, usage, allocator)
            }
            None => Allocation::staging(self.ctx.clone(), bytes, usage),
        };
        match allocation {
            Ok(allocation) => {
                allocation.mark_checkout("staging-lease");
                let mut s = self.lock();
                s.usage.new_allocations = s.usage.new_allocations.saturating_add(1);
                s.usage.checkout(allocation.allocation_bytes);
                Ok(StagingLease {
                    pool: self.clone(),
                    allocation: Some(allocation),
                    usage,
                    generation,
                    finished: false,
                })
            }
            Err(err) => {
                let mut s = self.lock();
                s.usage.failed_allocations = s.usage.failed_allocations.saturating_add(1);
                Err(err)
            }
        }
    }
    fn checkin(
        &self,
        allocation: Allocation,
        usage: vk::BufferUsageFlags,
        generation: u64,
        finished: bool,
    ) {
        let size = allocation.allocation_bytes;
        let mut s = self.lock();
        s.usage.checkin(size);
        let config = s.usage.config;
        let next_bytes = s.usage.cached_bytes.checked_add(size);
        let next_count = s.usage.cached_allocations.checked_add(1);
        let healthy = self.ctx.check_health().is_ok();
        if finished
            && healthy
            && config.enabled()
            && !s.recycling_disabled
            && generation == s.generation
            && next_bytes.is_some_and(|v| v <= config.max_cached_bytes)
            && next_count.is_some_and(|v| v <= config.max_cached_allocations)
            && s.entries.try_reserve(1).is_ok()
        {
            s.usage.cached_bytes = next_bytes.expect("checked cache bytes");
            s.usage.cached_allocations = next_count.expect("checked cache count");
            s.usage.peak_cached_bytes = s.usage.peak_cached_bytes.max(s.usage.cached_bytes);
            s.usage.peak_cached_allocations = s
                .usage
                .peak_cached_allocations
                .max(s.usage.cached_allocations);
            s.usage.recycled = s.usage.recycled.saturating_add(1);
            allocation.mark_cached();
            s.entries.push(Entry { usage, allocation });
            return;
        }
        s.usage.discarded = s.usage.discarded.saturating_add(1);
        if !finished {
            s.usage.unfinished_discarded = s.usage.unfinished_discarded.saturating_add(1);
        }
        drop(s);
        // No failed or incomplete transfer can re-enter the reusable pool.
        drop(allocation);
    }
}

/// Unique checkout of one staging allocation. Call finish only after a
/// successful native fence observation and any mapping/flush/invalidate/unmap
/// required by that transfer. Any earlier-return path discards the buffer;
/// shared mapped ranges return only after native completion is established.
pub(crate) struct StagingLease {
    pool: Arc<StagingPool>,
    allocation: Option<Allocation>,
    usage: vk::BufferUsageFlags,
    generation: u64,
    finished: bool,
}
impl StagingLease {
    pub(crate) fn finish(mut self) {
        self.finished = true;
    }
}
impl Deref for StagingLease {
    type Target = Allocation;
    fn deref(&self) -> &Allocation {
        self.allocation.as_ref().expect("live staging lease")
    }
}
impl DerefMut for StagingLease {
    fn deref_mut(&mut self) -> &mut Allocation {
        self.allocation.as_mut().expect("live staging lease")
    }
}
impl Drop for StagingLease {
    fn drop(&mut self) {
        if let Some(allocation) = self.allocation.take() {
            self.pool
                .checkin(allocation, self.usage, self.generation, self.finished);
        }
    }
}
