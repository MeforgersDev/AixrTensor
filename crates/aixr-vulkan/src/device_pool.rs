use crate::{context::Context, memory::Allocation, Error, Result};
use ash::vk;
use std::{
    ops::Deref,
    sync::{Arc, Mutex, MutexGuard, Weak},
};

/// Limits for idle real device-local allocations, separate from host staging.
/// All entries, including those leased or cached, remain charged to MemoryBudget.
/// Both ceilings must be nonzero to enable recycling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DevicePoolConfig {
    pub max_cached_bytes: u64,
    pub max_cached_allocations: u64,
}
impl DevicePoolConfig {
    pub const DISABLED: Self = Self {
        max_cached_bytes: 0,
        max_cached_allocations: 0,
    };
    fn enabled(self) -> bool {
        self.max_cached_bytes != 0 && self.max_cached_allocations != 0
    }
}
impl Default for DevicePoolConfig {
    fn default() -> Self {
        Self::DISABLED
    }
}

/// Counts native buffer activity, not logical tensor sizes or estimated
/// bytes. In the default whole-buffer mode, each buffer has its own native
/// allocation. In opt-in shared-block mode, checked-out bytes/count and
/// new_allocations describe buffer ranges; query SuballocationUsage and
/// MemoryUsage for actual shared backing allocations and bytes. The same
/// native buffer cannot appear in both idle and leased.
/// The MemoryUsage ledger also includes pending native reservations and
/// allocations still being freed outside the pool lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DevicePoolUsage {
    pub config: DevicePoolConfig,
    pub cached_bytes: u64,
    pub cached_allocations: u64,
    pub cached_tensor_allocations: u64,
    pub cached_parameter_allocations: u64,
    pub checked_out_bytes: u64,
    pub checked_out_allocations: u64,
    pub peak_cached_bytes: u64,
    pub peak_cached_allocations: u64,
    pub peak_checked_out_bytes: u64,
    pub peak_checked_out_allocations: u64,
    pub hits: u64,
    pub tensor_hits: u64,
    pub parameter_hits: u64,
    pub misses: u64,
    /// Calls to the native allocation path, including retries and rejected
    /// ledger reservations (which can fail before vkAllocateMemory).
    pub allocation_attempts: u64,
    pub new_allocations: u64,
    /// Requests that ultimately failed, not intermediate pressure failures.
    pub failed_allocations: u64,
    pub recycled: u64,
    pub discarded: u64,
    pub purged_bytes: u64,
    pub purged_allocations: u64,
    pub pressure_retries: u64,
    pub pressure_evicted_bytes: u64,
    pub pressure_evicted_allocations: u64,
}
impl DevicePoolUsage {
    fn new(config: DevicePoolConfig) -> Self {
        Self {
            config,
            cached_bytes: 0,
            cached_allocations: 0,
            cached_tensor_allocations: 0,
            cached_parameter_allocations: 0,
            checked_out_bytes: 0,
            checked_out_allocations: 0,
            peak_cached_bytes: 0,
            peak_cached_allocations: 0,
            peak_checked_out_bytes: 0,
            peak_checked_out_allocations: 0,
            hits: 0,
            tensor_hits: 0,
            parameter_hits: 0,
            misses: 0,
            allocation_attempts: 0,
            new_allocations: 0,
            failed_allocations: 0,
            recycled: 0,
            discarded: 0,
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
    fn remove_cached(&mut self, entry: &Entry) {
        self.cached_bytes -= entry.allocation.allocation_bytes;
        self.cached_allocations -= 1;
        match entry.kind {
            DeviceKind::Tensor => self.cached_tensor_allocations -= 1,
            DeviceKind::Parameter => self.cached_parameter_allocations -= 1,
        }
    }
    fn add_cached(&mut self, bytes: u64, kind: DeviceKind) {
        self.cached_bytes += bytes;
        self.cached_allocations += 1;
        match kind {
            DeviceKind::Tensor => self.cached_tensor_allocations += 1,
            DeviceKind::Parameter => self.cached_parameter_allocations += 1,
        }
        self.peak_cached_bytes = self.peak_cached_bytes.max(self.cached_bytes);
        self.peak_cached_allocations = self.peak_cached_allocations.max(self.cached_allocations);
    }
}

/// Removed idle entries. If a device has an unknown completion state, actual
/// destruction is governed by Context's terminal health policy.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DevicePoolPurge {
    pub removed_bytes: u64,
    pub removed_allocations: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeviceKind {
    /// STORAGE_BUFFER | TRANSFER_SRC | TRANSFER_DST, charged as Tensor.
    Tensor,
    /// STORAGE_BUFFER | TRANSFER_DST, charged as Parameter.
    Parameter,
}
impl DeviceKind {
    fn allocate(
        self,
        ctx: Arc<Context>,
        bytes: u64,
        allocator: Option<&Arc<crate::suballocation::Suballocator>>,
    ) -> Result<Allocation> {
        if let Some(allocator) = allocator {
            let (usage, category) = match self {
                Self::Tensor => (
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                    crate::ledger::Category::Tensor,
                ),
                Self::Parameter => (
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                    crate::ledger::Category::Parameter,
                ),
            };
            return Allocation::new_with_suballocator(
                ctx,
                bytes,
                usage,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
                category,
                Some(allocator),
            );
        }
        match self {
            Self::Tensor => Allocation::device_storage(ctx, bytes),
            Self::Parameter => Allocation::parameter_storage(ctx, bytes),
        }
    }
}
struct Entry {
    kind: DeviceKind,
    allocation: Allocation,
}
struct State {
    entries: Vec<Entry>,
    usage: DevicePoolUsage,
    generation: u64,
    recycling_disabled: bool,
}
impl State {
    fn take_idle(&mut self) -> (Vec<Entry>, DevicePoolPurge) {
        let report = DevicePoolPurge {
            removed_bytes: self.usage.cached_bytes,
            removed_allocations: self.usage.cached_allocations,
        };
        self.usage.cached_bytes = 0;
        self.usage.cached_allocations = 0;
        self.usage.cached_tensor_allocations = 0;
        self.usage.cached_parameter_allocations = 0;
        (std::mem::take(&mut self.entries), report)
    }
}

/// One cache per logical device context, shared only by that backend's clones.
/// The pool owns Context, but Context and checked-out allocations do not own
/// the pool. This prevents a Context/cache cycle and lets idle resources be
/// destroyed as soon as the last backend owner is dropped.
pub(crate) struct DevicePool {
    ctx: Arc<Context>,
    state: Mutex<State>,
    suballocator: Option<Arc<crate::suballocation::Suballocator>>,
}
fn pressure_error(error: &Error) -> bool {
    matches!(
        error,
        Error::Limit {
            name: "device memory budget" | "total memory budget" | "memory allocation count",
            ..
        } | Error::Vulkan {
            code: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            ..
        }
    )
}
impl DevicePool {
    pub(crate) fn new(ctx: Arc<Context>, config: DevicePoolConfig) -> Arc<Self> {
        Self::with_allocator(ctx, config, None)
    }
    pub(crate) fn new_suballocated(
        ctx: Arc<Context>,
        config: crate::SuballocationConfig,
    ) -> Result<Arc<Self>> {
        let allocator = crate::suballocation::Suballocator::new(ctx.clone(), config)?;
        // Keep buffer ranges out of the existing whole-device cache (which
        // would otherwise conflate idle buffer bounds with free block ranges).
        Ok(Self::with_allocator(
            ctx,
            DevicePoolConfig::DISABLED,
            Some(allocator),
        ))
    }
    pub(crate) fn new_suballocated_with_policy(
        ctx: Arc<Context>,
        config: crate::SuballocationConfig,
        policy: crate::SuballocationPolicy,
    ) -> Result<Arc<Self>> {
        let allocator =
            crate::suballocation::Suballocator::new_with_policy(ctx.clone(), config, policy)?;
        Ok(Self::with_allocator(
            ctx,
            DevicePoolConfig::DISABLED,
            Some(allocator),
        ))
    }
    fn with_allocator(
        ctx: Arc<Context>,
        config: DevicePoolConfig,
        suballocator: Option<Arc<crate::suballocation::Suballocator>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            suballocator,
            ctx,
            state: Mutex::new(State {
                entries: Vec::new(),
                usage: DevicePoolUsage::new(config),
                generation: 0,
                recycling_disabled: false,
            }),
        })
    }
    pub(crate) fn suballocation_usage(&self) -> Option<crate::SuballocationUsage> {
        self.suballocator
            .as_ref()
            .map(|allocator| allocator.snapshot())
    }
    pub(crate) fn purge_suballocation(&self) -> Option<crate::SuballocationPurge> {
        self.suballocator
            .as_ref()
            .map(|allocator| allocator.purge())
    }
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    pub(crate) fn snapshot(&self) -> DevicePoolUsage {
        self.lock().usage
    }
    /// Remove idle entries and invalidate recycling from existing leases.
    /// A live buffer remains valid; only its future checkin is affected.
    pub(crate) fn purge(&self) -> DevicePoolPurge {
        let (entries, report) = {
            let mut s = self.lock();
            let (entries, report) = s.take_idle();
            s.usage.purged_bytes = s.usage.purged_bytes.saturating_add(report.removed_bytes);
            s.usage.purged_allocations = s
                .usage
                .purged_allocations
                .saturating_add(report.removed_allocations);
            match s.generation.checked_add(1) {
                Some(next) => s.generation = next,
                None => s.recycling_disabled = true,
            }
            (entries, report)
        };
        drop(entries);
        report
    }
    /// Bounded automatic reclaim on a cache miss. Leased allocations and
    /// staging allocations are never evicted. Unlike explicit purge, pressure
    /// reclaim does not invalidate the generation of still-live tensor handles.
    pub(crate) fn evict_idle_for_pressure(&self) -> bool {
        if let Some(allocator) = &self.suballocator {
            return allocator.evict_idle_for_pressure();
        }
        let entries = {
            let mut s = self.lock();
            if s.entries.is_empty() {
                return false;
            }
            let (entries, report) = s.take_idle();
            s.usage.pressure_retries = s.usage.pressure_retries.saturating_add(1);
            s.usage.pressure_evicted_bytes = s
                .usage
                .pressure_evicted_bytes
                .saturating_add(report.removed_bytes);
            s.usage.pressure_evicted_allocations = s
                .usage
                .pressure_evicted_allocations
                .saturating_add(report.removed_allocations);
            entries
        };
        // Allocation Drop updates the physical ledger before the retry.
        // Never hold the pool lock while freeing native resources.
        drop(entries);
        true
    }
    pub(crate) fn acquire(self: &Arc<Self>, bytes: u64, kind: DeviceKind) -> Result<DeviceLease> {
        self.ctx.check_health()?;
        if bytes == 0 {
            return Err(Error::Internal("zero device pool request".into()));
        }
        let generation = {
            let mut s = self.lock();
            let generation = s.generation;
            // Match exact VkBuffer size and usage/category rather than using
            // larger descriptors implicitly. Tensor/mask/compact payloads share
            // the Tensor usage class but never overlap while a lease is live.
            let hit = s
                .entries
                .iter()
                .position(|e| e.kind == kind && e.allocation.bytes == bytes);
            if let Some(i) = hit {
                let entry = s.entries.swap_remove(i);
                s.usage.remove_cached(&entry);
                s.usage.hits = s.usage.hits.saturating_add(1);
                match kind {
                    DeviceKind::Tensor => {
                        s.usage.tensor_hits = s.usage.tensor_hits.saturating_add(1)
                    }
                    DeviceKind::Parameter => {
                        s.usage.parameter_hits = s.usage.parameter_hits.saturating_add(1)
                    }
                }
                s.usage.checkout(entry.allocation.allocation_bytes);
                return Ok(DeviceLease::new(self, entry, generation));
            }
            s.usage.misses = s.usage.misses.saturating_add(1);
            generation
        };
        let mut result = self.allocate(kind, bytes);
        if result.as_ref().is_err_and(pressure_error) && self.evict_idle_for_pressure() {
            // Exactly one retry per miss. Other workers may change admission
            // between eviction and retry; no retry loop, no hidden cap bypass.
            result = self.allocate(kind, bytes);
        }
        let mut s = self.lock();
        match result {
            Ok(allocation) => {
                s.usage.new_allocations = s.usage.new_allocations.saturating_add(1);
                s.usage.checkout(allocation.allocation_bytes);
                Ok(DeviceLease::new(
                    self,
                    Entry { kind, allocation },
                    generation,
                ))
            }
            Err(err) => {
                s.usage.failed_allocations = s.usage.failed_allocations.saturating_add(1);
                Err(err)
            }
        }
    }
    fn allocate(&self, kind: DeviceKind, bytes: u64) -> Result<Allocation> {
        {
            let mut s = self.lock();
            s.usage.allocation_attempts = s.usage.allocation_attempts.saturating_add(1);
        }
        kind.allocate(self.ctx.clone(), bytes, self.suballocator.as_ref())
    }
    fn checkin(&self, entry: Entry, generation: u64) {
        let size = entry.allocation.allocation_bytes;
        let mut s = self.lock();
        s.usage.checkin(size);
        let config = s.usage.config;
        let next_bytes = s.usage.cached_bytes.checked_add(size);
        let next_count = s.usage.cached_allocations.checked_add(1);
        if config.enabled()
            && self.ctx.check_health().is_ok()
            && !s.recycling_disabled
            && generation == s.generation
            && next_bytes.is_some_and(|v| v <= config.max_cached_bytes)
            && next_count.is_some_and(|v| v <= config.max_cached_allocations)
            && s.entries.try_reserve(1).is_ok()
        {
            s.usage.add_cached(size, entry.kind);
            s.usage.recycled = s.usage.recycled.saturating_add(1);
            entry.allocation.mark_cached();
            s.entries.push(entry);
            return;
        }
        s.usage.discarded = s.usage.discarded.saturating_add(1);
        drop(s);
        drop(entry);
    }
}

/// Sole owner of a checked-out native allocation. Immutable public resident
/// handles share an Arc<DeviceLease>; recycling can occur only after the
/// last clone (and therefore all borrowed kernel/transfer references) drops.
///
/// Context::submit waits for each command's completion fence, and on error
/// either establishes idle or marks the device terminal before returning.
/// Async events retain their referenced leases until completion as well.
/// Consequently dropping the last reference never releases known in-flight
/// memory. Unknown completion follows Allocation's retain-on-error path.
/// Recycled contents are private; every nonempty upload/output initializes
/// its entire logical range before publishing a handle, and empty sentinels
/// are inaccessible through logical reads.
///
/// Default mode reuses whole buffers; opt-in shared-block mode destroys the
/// buffer and returns its range to the suballocator. The event executor retains
/// in-flight leases. No raw VkBuffer handle is exposed publicly.
pub(crate) struct DeviceLease {
    pool: Weak<DevicePool>,
    entry: Option<Entry>,
    generation: u64,
}
impl DeviceLease {
    /// Special address/external allocations must never enter the ordinary
    /// buffer cache. Their native lifetime still follows the shared lease.
    pub(crate) fn uncached(allocation: Allocation) -> Self {
        Self {
            pool: Weak::new(),
            entry: Some(Entry {
                allocation,
                kind: DeviceKind::Tensor,
            }),
            generation: 0,
        }
    }
    fn new(pool: &Arc<DevicePool>, entry: Entry, generation: u64) -> Self {
        entry.allocation.mark_checkout(match entry.kind {
            DeviceKind::Tensor => "tensor-lease",
            DeviceKind::Parameter => "parameter-lease",
        });
        Self {
            pool: Arc::downgrade(pool),
            entry: Some(entry),
            generation,
        }
    }
}
impl Deref for DeviceLease {
    type Target = Allocation;
    fn deref(&self) -> &Allocation {
        &self.entry.as_ref().expect("live device lease").allocation
    }
}
impl Drop for DeviceLease {
    fn drop(&mut self) {
        if let Some(entry) = self.entry.take() {
            if let Some(pool) = self.pool.upgrade() {
                pool.checkin(entry, self.generation);
            } else {
                // All backend owners have gone; do not preserve an idle cache
                // just because one resident handle outlived the backend.
                drop(entry);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AdapterKind, AdapterPolicy, AdapterSelector, MemoryBudget};

    #[test]
    fn config_defaults_and_pressure_classification() {
        assert!(!DevicePoolConfig::default().enabled());
        assert!(!DevicePoolConfig {
            max_cached_bytes: 128,
            max_cached_allocations: 0,
        }
        .enabled());
        assert!(DevicePoolConfig {
            max_cached_bytes: 128,
            max_cached_allocations: 1,
        }
        .enabled());
        assert!(pressure_error(&Error::Limit {
            name: "device memory budget",
            requested: 1024,
            maximum: 512,
        }));
        assert!(!pressure_error(&Error::Limit {
            name: "maxStorageBufferRange",
            requested: 1024,
            maximum: 512,
        }));
        assert!(!pressure_error(&Error::UnusableDevice));
    }

    #[test]
    #[ignore = "requires real Vulkan ICD"]
    fn native_handle_reuse_and_live_lease_does_not_keep_idle_pool_alive() {
        let index = std::env::var("AIXR_VULKAN_DEVICE")
            .ok()
            .map(|s| s.parse().unwrap())
            .unwrap_or(0);
        let ctx = Context::new(
            AdapterSelector::Index(index),
            AdapterPolicy::AnyVulkan,
            MemoryBudget::UNLIMITED,
        )
        .unwrap();
        if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
            assert_eq!(ctx.info.kind, AdapterKind::SoftwareCpu);
        }
        let pool = DevicePool::new(
            ctx.clone(),
            DevicePoolConfig {
                max_cached_bytes: 65536,
                max_cached_allocations: 4,
            },
        );
        let lease = pool.acquire(16, DeviceKind::Tensor).unwrap();
        let handle = lease.buffer;
        let size = lease.allocation_bytes;
        drop(lease);
        let reused = pool.acquire(16, DeviceKind::Tensor).unwrap();
        // Evidence that this is the same native VkBuffer and allocation,
        // not an estimated hit or an allocation rebuilt behind the counter.
        assert_eq!(reused.buffer, handle);
        assert_eq!(reused.allocation_bytes, size);
        let parameter = pool.acquire(16, DeviceKind::Parameter).unwrap();
        assert_ne!(parameter.buffer, handle);
        drop(parameter);
        assert_eq!(pool.snapshot().cached_allocations, 1);
        assert_eq!(ctx.ledger.snapshot().device.live_allocations, 2);
        let weak = Arc::downgrade(&pool);
        drop(pool);
        assert!(weak.upgrade().is_none());
        assert_eq!(ctx.ledger.snapshot().device.live_allocations, 1);
        assert_eq!(ctx.ledger.snapshot().device.live_bytes, size);
        drop(reused);
        assert_eq!(ctx.ledger.snapshot().total.live_allocations, 0);
    }
}
