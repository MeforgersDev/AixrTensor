use crate::{Error, Result};
use std::sync::{Arc, Mutex, MutexGuard};

/// Application ceilings for *actual Vulkan buffer VkDeviceMemory allocation
/// sizes*. Device storage and host-visible staging are mutually exclusive
/// accounting categories, not independent physical heaps or free VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    pub max_device_bytes: u64,
    pub max_staging_bytes: u64,
    pub max_total_bytes: u64,
    pub max_allocations: u64,
}
impl MemoryBudget {
    pub const UNLIMITED: Self = Self {
        max_device_bytes: u64::MAX,
        max_staging_bytes: u64::MAX,
        max_total_bytes: u64::MAX,
        max_allocations: u64::MAX,
    };
}
impl Default for MemoryBudget {
    fn default() -> Self {
        Self::UNLIMITED
    }
}

/// Live bound allocations and in-flight reservations. Retained resources
/// are a subset of live resources that cannot safely be freed after a
/// terminal context failure.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MemoryCategoryUsage {
    pub live_bytes: u64,
    pub pending_bytes: u64,
    pub peak_live_bytes: u64,
    pub peak_reserved_bytes: u64,
    pub live_allocations: u64,
    pub pending_allocations: u64,
    pub peak_live_allocations: u64,
    pub peak_reserved_allocations: u64,
    pub retained_bytes: u64,
    pub retained_allocations: u64,
}
impl MemoryCategoryUsage {
    pub fn reserved_bytes(self) -> u64 {
        self.live_bytes + self.pending_bytes
    }
    pub fn reserved_allocations(self) -> u64 {
        self.live_allocations + self.pending_allocations
    }
    fn reserve(&mut self, bytes: u64) {
        self.pending_bytes += bytes;
        self.pending_allocations += 1;
        self.peak_reserved_bytes = self.peak_reserved_bytes.max(self.reserved_bytes());
        self.peak_reserved_allocations = self
            .peak_reserved_allocations
            .max(self.reserved_allocations());
    }
    fn commit(&mut self, bytes: u64) {
        self.pending_bytes -= bytes;
        self.pending_allocations -= 1;
        self.live_bytes += bytes;
        self.live_allocations += 1;
        self.peak_live_bytes = self.peak_live_bytes.max(self.live_bytes);
        self.peak_live_allocations = self.peak_live_allocations.max(self.live_allocations);
    }
    fn rollback(&mut self, bytes: u64) {
        self.pending_bytes -= bytes;
        self.pending_allocations -= 1;
    }
    fn release(&mut self, bytes: u64) {
        self.live_bytes -= bytes;
        self.live_allocations -= 1;
    }
    fn retain(&mut self, bytes: u64) {
        self.retained_bytes += bytes;
        self.retained_allocations += 1;
    }
}

/// Consistent per-logical-context snapshot. Device is tensor+parameter;
/// total is device+staging. Peaks are recorded at the relevant instant,
/// not a sum of unrelated category high-water marks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryUsage {
    pub budget: MemoryBudget,
    pub effective_allocation_limit: u64,
    pub total: MemoryCategoryUsage,
    pub device: MemoryCategoryUsage,
    pub tensor: MemoryCategoryUsage,
    pub parameter: MemoryCategoryUsage,
    pub staging: MemoryCategoryUsage,
    pub denied_reservations: u64,
    pub rolled_back_reservations: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Category {
    Tensor,
    Parameter,
    Staging,
}
impl Category {
    fn bucket_indices(self) -> &'static [usize] {
        // 0 total, 1 device, 2 tensor, 3 parameter, 4 staging.
        match self {
            Self::Tensor => &[0, 1, 2],
            Self::Parameter => &[0, 1, 3],
            Self::Staging => &[0, 4],
        }
    }
}
#[derive(Default)]
struct State {
    buckets: [MemoryCategoryUsage; 5],
    denied: u64,
    rolled_back: u64,
}
pub(crate) struct MemoryLedger {
    budget: MemoryBudget,
    effective_allocation_limit: u64,
    state: Mutex<State>,
}
impl MemoryLedger {
    pub(crate) fn new(budget: MemoryBudget, native_allocation_limit: u32) -> Arc<Self> {
        Arc::new(Self {
            budget,
            effective_allocation_limit: budget
                .max_allocations
                .min(u64::from(native_allocation_limit)),
            state: Mutex::new(State::default()),
        })
    }
    fn lock(&self) -> MutexGuard<'_, State> {
        // No user code executes under this lock. State mutation occurs only
        // after all admission arithmetic and bounds checks succeed.
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    pub(crate) fn snapshot(&self) -> MemoryUsage {
        let state = self.lock();
        MemoryUsage {
            budget: self.budget,
            effective_allocation_limit: self.effective_allocation_limit,
            total: state.buckets[0],
            device: state.buckets[1],
            tensor: state.buckets[2],
            parameter: state.buckets[3],
            staging: state.buckets[4],
            denied_reservations: state.denied,
            rolled_back_reservations: state.rolled_back,
        }
    }
    pub(crate) fn reserve(self: &Arc<Self>, category: Category, bytes: u64) -> Result<Reservation> {
        let mut state = self.lock();
        let checked = (|| {
            if bytes == 0 {
                return Err(Error::Internal("zero native allocation reservation".into()));
            }
            let total = state.buckets[0]
                .reserved_bytes()
                .checked_add(bytes)
                .ok_or(Error::Overflow)?;
            let count = state.buckets[0]
                .reserved_allocations()
                .checked_add(1)
                .ok_or(Error::Overflow)?;
            let (index, limit, name) = match category {
                Category::Staging => (4, self.budget.max_staging_bytes, "staging memory budget"),
                _ => (1, self.budget.max_device_bytes, "device memory budget"),
            };
            let local = state.buckets[index]
                .reserved_bytes()
                .checked_add(bytes)
                .ok_or(Error::Overflow)?;
            for (name, requested, maximum) in [
                (name, local, limit),
                ("total memory budget", total, self.budget.max_total_bytes),
                (
                    "memory allocation count",
                    count,
                    self.effective_allocation_limit,
                ),
            ] {
                if requested > maximum {
                    return Err(Error::Limit {
                        name,
                        requested,
                        maximum,
                    });
                }
            }
            Ok(())
        })();
        if let Err(err) = checked {
            state.denied = state.denied.saturating_add(1);
            return Err(err);
        }
        for &i in category.bucket_indices() {
            state.buckets[i].reserve(bytes);
        }
        Ok(Reservation {
            ledger: self.clone(),
            category,
            bytes,
            stage: Stage::Pending,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Pending,
    Live,
    Retained,
}

/// RAII budget token, acquired before vkAllocateMemory and committed only
/// after binding succeeds. The Allocation owner releases it after free.
pub(crate) struct Reservation {
    ledger: Arc<MemoryLedger>,
    category: Category,
    bytes: u64,
    stage: Stage,
}
impl Reservation {
    pub(crate) fn commit(&mut self) {
        debug_assert_eq!(self.stage, Stage::Pending);
        let mut state = self.ledger.lock();
        for &i in self.category.bucket_indices() {
            state.buckets[i].commit(self.bytes);
        }
        self.stage = Stage::Live;
    }
    /// Native resources deliberately leaked because completion is unknown
    /// remain charged; orphaning the Rust handle does not create free budget.
    pub(crate) fn retain(&mut self) {
        if self.stage == Stage::Pending {
            self.commit();
        }
        debug_assert_eq!(self.stage, Stage::Live);
        let mut state = self.ledger.lock();
        for &i in self.category.bucket_indices() {
            state.buckets[i].retain(self.bytes);
        }
        self.stage = Stage::Retained;
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        let mut state = self.ledger.lock();
        match self.stage {
            Stage::Pending => {
                for &i in self.category.bucket_indices() {
                    state.buckets[i].rollback(self.bytes);
                }
                state.rolled_back = state.rolled_back.saturating_add(1);
            }
            Stage::Live => {
                for &i in self.category.bucket_indices() {
                    state.buckets[i].release(self.bytes);
                }
            }
            Stage::Retained => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pending_rollback_live_release_and_retained_charge() {
        let ledger = MemoryLedger::new(
            MemoryBudget {
                max_device_bytes: 64,
                max_staging_bytes: 32,
                max_total_bytes: 80,
                max_allocations: 3,
            },
            10,
        );
        let mut tensor = ledger.reserve(Category::Tensor, 48).unwrap();
        let pending = ledger.snapshot();
        assert_eq!(pending.total.pending_bytes, 48);
        assert_eq!(pending.total.live_bytes, 0);
        assert_eq!(pending.total.peak_reserved_bytes, 48);
        tensor.commit();
        let staging = ledger.reserve(Category::Staging, 32).unwrap();
        assert!(matches!(
            ledger.reserve(Category::Parameter, 1),
            Err(Error::Limit {
                name: "total memory budget",
                ..
            })
        ));
        drop(staging); // native allocation/bind failure rollback path
        assert_eq!(ledger.snapshot().rolled_back_reservations, 1);
        let mut param = ledger.reserve(Category::Parameter, 16).unwrap();
        param.commit();
        assert_eq!(ledger.snapshot().device.live_bytes, 64);
        assert_eq!(ledger.snapshot().total.peak_reserved_bytes, 80);
        assert_eq!(ledger.snapshot().total.peak_live_bytes, 64);
        drop(tensor);
        param.retain();
        drop(param);
        let q = ledger.snapshot();
        assert_eq!(
            (
                q.parameter.live_bytes,
                q.parameter.retained_bytes,
                q.total.pending_bytes
            ),
            (16, 16, 0)
        );
    }
    #[test]
    fn native_count_and_overflow_limits_are_atomic() {
        let ledger = MemoryLedger::new(MemoryBudget::UNLIMITED, 1);
        let r = ledger.reserve(Category::Tensor, u64::MAX).unwrap();
        assert!(matches!(
            ledger.reserve(Category::Staging, 1),
            Err(Error::Overflow)
        ));
        drop(r);
        let mut r = ledger.reserve(Category::Tensor, 1).unwrap();
        r.commit();
        assert!(matches!(
            ledger.reserve(Category::Staging, 1),
            Err(Error::Limit {
                name: "memory allocation count",
                ..
            })
        ));
        assert_eq!(ledger.snapshot().total.reserved_allocations(), 1);
        drop(r);
        assert_eq!(ledger.snapshot().total.reserved_allocations(), 0);
    }
}
