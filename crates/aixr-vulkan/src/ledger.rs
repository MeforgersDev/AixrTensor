use crate::{Error, Result};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, MutexGuard},
};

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
/// Unique per-session physical VkDeviceMemory reservation; backing IDs are
/// never reused. Shared logical buffer ranges are not counted again here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocationAttribution {
    pub id: u64,
    pub name: &'static str,
    pub category: AllocationCategory,
    pub memory_type_index: u32,
    pub heap_index: u32,
    pub bytes: u64,
    pub status: AllocationStatus,
    pub retired: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocationCategory {
    Tensor,
    Parameter,
    Staging,
}
impl From<Category> for AllocationCategory {
    fn from(v: Category) -> Self {
        match v {
            Category::Tensor => Self::Tensor,
            Category::Parameter => Self::Parameter,
            Category::Staging => Self::Staging,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocationStatus {
    Pending,
    Live,
    Retained,
}
#[derive(Debug, Clone)]
pub struct AllocationInventory {
    pub session_id: u64,
    pub usage: MemoryUsage,
    pub entries: Vec<AllocationAttribution>,
    pub resources: Vec<ResourceAttribution>,
}
/// A logical VkBuffer identity linked to physical backing, counted once
/// independent of Arc aliases. Active means checked-out or otherwise owned;
/// native async submissions keep it active until their final resource lease.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceAttribution {
    pub id: u64,
    pub backing_id: u64,
    pub offset: u64,
    pub bytes: u64,
    pub reserved_bytes: u64,
    pub checkout_generation: u64,
    pub name: String,
    pub status: ResourceStatus,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceStatus {
    Active,
    Cached,
    Retained,
}
pub(crate) struct ResourceToken {
    ledger: Arc<MemoryLedger>,
    id: u64,
    retained: bool,
}
impl ResourceToken {
    pub(crate) fn info(&self) -> ResourceAttribution {
        self.ledger
            .lock()
            .resources
            .get(&self.id)
            .expect("resource entry")
            .clone()
    }
    pub(crate) fn rename(&self, name: &str) -> Result<()> {
        if name.is_empty() || name.len() > 128 || name.chars().any(char::is_control) {
            return Err(Error::InvalidShape(
                "allocation name must be 1..128 bytes, without control characters".into(),
            ));
        }
        let mut state = self.ledger.lock();
        let entry = state.resources.get_mut(&self.id).expect("resource entry");
        if entry.status != ResourceStatus::Active {
            return Err(Error::ForeignBuffer);
        }
        entry.name = name.into();
        Ok(())
    }
    pub(crate) fn checkout(&self, name: &'static str) {
        let mut s = self.ledger.lock();
        let r = s.resources.get_mut(&self.id).expect("resource entry");
        r.status = ResourceStatus::Active;
        r.checkout_generation = r.checkout_generation.saturating_add(1);
        r.name = name.into();
    }
    pub(crate) fn cache(&self) {
        let mut s = self.ledger.lock();
        let r = s.resources.get_mut(&self.id).expect("resource entry");
        r.status = ResourceStatus::Cached;
        r.name = "cached-buffer".into();
    }
    pub(crate) fn retain(&mut self) {
        self.ledger
            .lock()
            .resources
            .get_mut(&self.id)
            .expect("resource entry")
            .status = ResourceStatus::Retained;
        self.retained = true;
    }
}
impl Drop for ResourceToken {
    fn drop(&mut self) {
        if !self.retained {
            self.ledger
                .lock()
                .resources
                .remove(&self.id)
                .expect("resource entry");
        }
    }
}
#[derive(Default)]
struct State {
    buckets: [MemoryCategoryUsage; 5],
    denied: u64,
    rolled_back: u64,
    next_id: u64,
    entries: BTreeMap<u64, AllocationAttribution>,
    resources: BTreeMap<u64, ResourceAttribution>,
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
        self.usage(&state)
    }
    fn usage(&self, state: &State) -> MemoryUsage {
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
    pub(crate) fn inventory(&self, session_id: u64) -> AllocationInventory {
        let state = self.lock();
        AllocationInventory {
            session_id,
            usage: self.usage(&state),
            entries: state.entries.values().cloned().collect(),
            resources: state.resources.values().cloned().collect(),
        }
    }
    pub(crate) fn register_resource(
        self: &Arc<Self>,
        backing_id: u64,
        offset: u64,
        bytes: u64,
        reserved_bytes: u64,
        name: &'static str,
    ) -> Result<ResourceToken> {
        let mut state = self.lock();
        let entry = state
            .entries
            .get(&backing_id)
            .ok_or_else(|| Error::Internal("resource backing absent".into()))?;
        if bytes > reserved_bytes
            || offset.checked_add(reserved_bytes).ok_or(Error::Overflow)? > entry.bytes
            || entry.status != AllocationStatus::Live
        {
            return Err(Error::Internal("resource exceeds native backing".into()));
        }
        let id = state.next_id.checked_add(1).ok_or(Error::Overflow)?;
        state.next_id = id;
        state.resources.insert(
            id,
            ResourceAttribution {
                id,
                backing_id,
                offset,
                bytes,
                reserved_bytes,
                checkout_generation: 1,
                name: name.into(),
                status: ResourceStatus::Active,
            },
        );
        Ok(ResourceToken {
            ledger: self.clone(),
            id,
            retained: false,
        })
    }
    #[cfg(test)]
    pub(crate) fn reserve(self: &Arc<Self>, category: Category, bytes: u64) -> Result<Reservation> {
        self.reserve_at(category, bytes, "test", 0, 0)
    }
    pub(crate) fn reserve_at(
        self: &Arc<Self>,
        category: Category,
        bytes: u64,
        name: &'static str,
        memory_type_index: u32,
        heap_index: u32,
    ) -> Result<Reservation> {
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
        let id = state.next_id.checked_add(1).ok_or(Error::Overflow)?;
        state.next_id = id;
        state.entries.insert(
            id,
            AllocationAttribution {
                id,
                name,
                category: category.into(),
                memory_type_index,
                heap_index,
                bytes,
                status: AllocationStatus::Pending,
                retired: false,
            },
        );
        for &i in category.bucket_indices() {
            state.buckets[i].reserve(bytes);
        }
        Ok(Reservation {
            ledger: self.clone(),
            id,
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
    id: u64,
    category: Category,
    bytes: u64,
    stage: Stage,
}
impl Reservation {
    pub(crate) fn id(&self) -> u64 {
        self.id
    }
    pub(crate) fn retire(&self) {
        self.ledger
            .lock()
            .entries
            .get_mut(&self.id)
            .expect("reservation entry")
            .retired = true;
    }

    pub(crate) fn commit(&mut self) {
        debug_assert_eq!(self.stage, Stage::Pending);
        let mut state = self.ledger.lock();
        for &i in self.category.bucket_indices() {
            state.buckets[i].commit(self.bytes);
        }
        state
            .entries
            .get_mut(&self.id)
            .expect("reservation entry")
            .status = AllocationStatus::Live;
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
        state
            .entries
            .get_mut(&self.id)
            .expect("reservation entry")
            .status = AllocationStatus::Retained;
        self.stage = Stage::Retained;
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        let mut state = self.ledger.lock();
        if self.stage != Stage::Retained {
            state.entries.remove(&self.id).expect("reservation entry");
        }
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
    fn resource_offset_and_ownership_inventory_oracle() {
        let ledger = MemoryLedger::new(MemoryBudget::UNLIMITED, 16);
        let mut block = ledger
            .reserve_at(Category::Tensor, 8192, "shared", 3, 2)
            .unwrap();
        block.commit();
        let mut resources: Vec<Option<ResourceToken>> =
            std::iter::repeat_with(|| None).take(128).collect();
        let mut expected = vec![None::<(u64, u64, ResourceStatus, String)>; 128];
        let mut seed = 0x74939u64;
        for step in 0..12000u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let slot = ((seed >> 32) % 128) as usize;
            if let Some(r) = resources[slot].as_ref() {
                match seed % 5 {
                    0 => {
                        resources[slot] = None;
                        expected[slot] = None;
                    }
                    1 => {
                        r.cache();
                        let e = expected[slot].as_mut().unwrap();
                        e.2 = ResourceStatus::Cached;
                        e.3 = "cached-buffer".into();
                    }
                    2 => {
                        r.checkout("tensor");
                        let e = expected[slot].as_mut().unwrap();
                        e.1 += 1;
                        e.2 = ResourceStatus::Active;
                        e.3 = "tensor".into();
                    }
                    _ => {
                        let name = format!("tensor-{step}");
                        let e = expected[slot].as_mut().unwrap();
                        if e.2 == ResourceStatus::Active {
                            r.rename(&name).unwrap();
                            e.3 = name;
                        } else {
                            assert!(r.rename(&name).is_err());
                        }
                    }
                }
            } else {
                let r = ledger
                    .register_resource(block.id(), slot as u64 * 64, 37, 64, "tensor")
                    .unwrap();
                let id = r.info().id;
                resources[slot] = Some(r);
                expected[slot] = Some((id, 1, ResourceStatus::Active, "tensor".into()));
            }
            let q = ledger.inventory(1);
            assert_eq!(q.entries.len(), 1);
            assert_eq!(q.usage.total.live_bytes, 8192);
            assert_eq!(
                q.resources.len(),
                expected.iter().filter(|x| x.is_some()).count()
            );
            for resource in &q.resources {
                assert_eq!(resource.backing_id, block.id());
                let slot = (resource.offset / 64) as usize;
                let e = expected[slot].as_ref().unwrap();
                assert_eq!(
                    (
                        resource.id,
                        resource.checkout_generation,
                        resource.status,
                        &resource.name
                    ),
                    (e.0, e.1, e.2, &e.3)
                );
                assert_eq!((resource.bytes, resource.reserved_bytes), (37, 64));
            }
        }
        assert!(ledger
            .register_resource(block.id(), 8192, 1, 1, "invalid")
            .is_err());
        assert!(ledger
            .register_resource(block.id(), u64::MAX, 64, 64, "invalid")
            .is_err());
        assert!(ledger
            .register_resource(block.id(), 0, 65, 64, "invalid")
            .is_err());
        block.retire();
        assert!(ledger.inventory(1).entries[0].retired);
        drop(resources);
        assert!(ledger.inventory(1).resources.is_empty());
        drop(block);
        assert!(ledger.inventory(1).entries.is_empty());
    }
    #[test]
    fn allocation_inventory_adversarial_reference() {
        let ledger = MemoryLedger::new(MemoryBudget::UNLIMITED, 1000);
        let mut live = Vec::<(
            Reservation,
            u64,
            u64,
            AllocationCategory,
            u32,
            AllocationStatus,
        )>::new();
        let mut retained = Vec::new();
        let mut seed = 197u64;
        let mut last_id = 0;
        for i in 0..12000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            if live.is_empty() || (live.len() < 64 && seed % 5 < 2) {
                let c = match seed % 3 {
                    0 => Category::Tensor,
                    1 => Category::Parameter,
                    _ => Category::Staging,
                };
                let bytes = 1 + seed % 10000;
                let heap = (seed % 7) as u32;
                let mut r = ledger
                    .reserve_at(c, bytes, "oracle", heap + 2, heap)
                    .unwrap();
                let id = ledger.inventory(3).entries.last().unwrap().id;
                assert!(id > last_id);
                last_id = id;
                let status = if i % 3 == 0 {
                    AllocationStatus::Pending
                } else {
                    r.commit();
                    AllocationStatus::Live
                };
                live.push((r, id, bytes, c.into(), heap, status));
            } else {
                let idx = (seed % live.len() as u64) as usize;
                let (mut r, id, bytes, c, h, status) = live.swap_remove(idx);
                if i % 23 == 0 {
                    r.retain();
                    retained.push((id, bytes, c, h, AllocationStatus::Retained));
                } else if status == AllocationStatus::Pending && i % 2 == 0 {
                    r.commit();
                    live.push((r, id, bytes, c, h, AllocationStatus::Live));
                }
            }
            let mut expect = live
                .iter()
                .map(|(_, id, b, c, h, s)| (*id, *b, *c, *h, *s))
                .chain(retained.iter().copied())
                .collect::<Vec<_>>();
            expect.sort_by_key(|v| v.0);
            let snap = ledger.inventory(3);
            assert_eq!(
                snap.entries
                    .iter()
                    .map(|a| (a.id, a.bytes, a.category, a.heap_index, a.status))
                    .collect::<Vec<_>>(),
                expect
            );
            for (category, usage) in [
                (None, snap.usage.total),
                (Some(AllocationCategory::Tensor), snap.usage.tensor),
                (Some(AllocationCategory::Parameter), snap.usage.parameter),
                (Some(AllocationCategory::Staging), snap.usage.staging),
            ] {
                let mut sums = [0u64; 3];
                let mut counts = [0u64; 3];
                for &(_, b, c, _, s) in &expect {
                    if category.is_none() || category == Some(c) {
                        let n = match s {
                            AllocationStatus::Pending => 0,
                            AllocationStatus::Live => 1,
                            AllocationStatus::Retained => 2,
                        };
                        sums[n] += b;
                        counts[n] += 1;
                    }
                }
                assert_eq!(
                    (usage.pending_bytes, usage.live_bytes, usage.retained_bytes),
                    (sums[0], sums[1] + sums[2], sums[2])
                );
                assert_eq!(
                    (
                        usage.pending_allocations,
                        usage.live_allocations,
                        usage.retained_allocations
                    ),
                    (counts[0], counts[1] + counts[2], counts[2])
                );
            }
        }
        drop(live);
        assert_eq!(ledger.inventory(3).entries.len(), retained.len());
    }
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
