//! Advisory driver memory-budget queries. VK_EXT_memory_budget reports
//! estimated, process-relative usage and an implementation-dependent dynamic
//! budget. These are not the allocator's exact byte counts or physical free VRAM.
use crate::{context::Context, Error, MemoryUsage, Result};
use ash::vk;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriverHeapBudget {
    pub heap_index: usize,
    pub size_bytes: u64,
    pub device_local: bool,
    pub budget_bytes: u64,
    pub usage_bytes: u64,
}
impl DriverHeapBudget {
    /// Advisory estimate only, saturating when the process exceeds its budget.
    pub fn estimated_headroom(self) -> u64 {
        self.budget_bytes.saturating_sub(self.usage_bytes)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverBudgetSnapshot {
    pub session_id: u64,
    pub uuid: [u8; vk::UUID_SIZE],
    pub driver_version: u32,
    /// Observation wall-clock Unix milliseconds; this is not a GPU timestamp.
    pub unix_timestamp_ms: u64,
    pub heaps: Vec<DriverHeapBudget>,
    /// Exact application-owned allocations in this independent logical
    /// context. Driver usage can include other allocations/contexts/process
    /// accounting and must not be inferred from this ledger.
    pub owned_memory: MemoryUsage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriverBudgetPolicy {
    /// Preserve at least this much estimated headroom after a proposed allocation.
    pub min_headroom_bytes: u64,
    /// Maximum fraction of reported heap budget, in basis points (0..=10,000).
    pub max_usage_basis_points: u16,
}
impl Default for DriverBudgetPolicy {
    fn default() -> Self {
        Self {
            min_headroom_bytes: 0,
            max_usage_basis_points: 9500,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriverPressureDecision {
    pub permitted: bool,
    pub requested_bytes: u64,
    pub projected_usage_bytes: u64,
    pub projected_headroom_bytes: u64,
    pub usage_ceiling_bytes: u64,
}

impl DriverBudgetSnapshot {
    /// Caller-selected heap, explicit proposed backing bytes (not tensor
    /// logical size). This advisory policy does not reserve memory, select
    /// another heap, or promise allocation success.
    pub fn pressure_decision(
        &self,
        heap_index: usize,
        backing_bytes: u64,
        policy: DriverBudgetPolicy,
    ) -> Result<DriverPressureDecision> {
        if policy.max_usage_basis_points > 10000 {
            return Err(Error::InvalidShape(
                "driver budget usage basis points exceed 10000".into(),
            ));
        }
        let heap = self
            .heaps
            .get(heap_index)
            .filter(|heap| heap.heap_index == heap_index)
            .ok_or_else(|| Error::InvalidShape("unknown driver memory heap index".into()))?;
        let projected = heap
            .usage_bytes
            .checked_add(backing_bytes)
            .ok_or(Error::Overflow)?;
        let ceiling = u64::try_from(
            u128::from(heap.budget_bytes) * u128::from(policy.max_usage_basis_points) / 10000,
        )
        .map_err(|_| Error::Overflow)?;
        let headroom = heap.budget_bytes.saturating_sub(projected);
        Ok(DriverPressureDecision {
            permitted: projected <= ceiling && headroom >= policy.min_headroom_bytes,
            requested_bytes: backing_bytes,
            projected_usage_bytes: projected,
            projected_headroom_bytes: headroom,
            usage_ceiling_bytes: ceiling,
        })
    }
}

impl Context {
    pub(crate) fn query_driver_budget(&self) -> Result<DriverBudgetSnapshot> {
        self.check_health()?;
        if !self.memory_budget_extension {
            return Err(Error::Unsupported(
                "VK_EXT_memory_budget not advertised by selected Vulkan adapter".into(),
            ));
        }
        let instance = self.instance.as_ref().ok_or(Error::UnusableDevice)?;
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let properties = {
            let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            unsafe {
                instance
                    .instance
                    .get_physical_device_memory_properties2(self.physical, &mut props);
            }
            props.memory_properties
        };
        let heap_count =
            usize::try_from(properties.memory_heap_count).map_err(|_| Error::Overflow)?;
        if heap_count > vk::MAX_MEMORY_HEAPS || heap_count != self.info.memory_heaps.len() {
            return Err(Error::Internal(
                "unexpected driver memory heap count".into(),
            ));
        }
        let heaps = properties.memory_heaps[..heap_count]
            .iter()
            .enumerate()
            .map(|(i, heap)| {
                let budget_bytes = budget.heap_budget[i];
                let usage_bytes = budget.heap_usage[i];
                // Budget must not exceed heap size. A driver may report usage
                // above budget. Preserve that measurement without underflow.
                if budget_bytes > heap.size {
                    return Err(Error::Internal(
                        "driver memory budget exceeds heap size".into(),
                    ));
                }
                Ok(DriverHeapBudget {
                    heap_index: i,
                    size_bytes: heap.size,
                    device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                    budget_bytes,
                    usage_bytes,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| Error::Internal("system clock precedes Unix epoch".into()))?
            .as_millis();
        Ok(DriverBudgetSnapshot {
            session_id: self.session_id,
            uuid: self.info.uuid,
            driver_version: self.info.driver_version,
            unix_timestamp_ms: u64::try_from(ms).map_err(|_| Error::Overflow)?,
            heaps,
            owned_memory: self.ledger.snapshot(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::MemoryLedger;

    fn snapshot(budget_bytes: u64, usage_bytes: u64) -> DriverBudgetSnapshot {
        DriverBudgetSnapshot {
            session_id: 1,
            uuid: [1; 16],
            driver_version: 0,
            unix_timestamp_ms: 1,
            heaps: vec![DriverHeapBudget {
                heap_index: 0,
                size_bytes: u64::MAX,
                device_local: true,
                budget_bytes,
                usage_bytes,
            }],
            owned_memory: MemoryLedger::new(crate::MemoryBudget::UNLIMITED, u32::MAX).snapshot(),
        }
    }
    #[test]
    fn pressure_policy_exact_integer_arithmetic_and_unknown_heap() {
        let view = snapshot(1000, 700);
        let policy = DriverBudgetPolicy {
            min_headroom_bytes: 75,
            max_usage_basis_points: 9500,
        };
        assert_eq!(view.heaps[0].estimated_headroom(), 300);
        let accepted = view.pressure_decision(0, 225, policy).unwrap();
        assert!(accepted.permitted);
        assert_eq!(accepted.projected_usage_bytes, 925);
        assert_eq!(accepted.projected_headroom_bytes, 75);
        assert_eq!(accepted.usage_ceiling_bytes, 950);
        assert!(!view.pressure_decision(0, 226, policy).unwrap().permitted);
        assert!(
            !view
                .pressure_decision(0, 251, DriverBudgetPolicy::default())
                .unwrap()
                .permitted
        );
        assert!(matches!(
            view.pressure_decision(1, 0, policy),
            Err(Error::InvalidShape(_))
        ));
        assert!(matches!(
            view.pressure_decision(
                0,
                0,
                DriverBudgetPolicy {
                    max_usage_basis_points: 10001,
                    ..policy
                }
            ),
            Err(Error::InvalidShape(_))
        ));
    }
    #[test]
    fn pressure_policy_handles_extreme_and_overbudget_samples() {
        let view = snapshot(u64::MAX, u64::MAX - 10);
        let policy = DriverBudgetPolicy {
            min_headroom_bytes: 0,
            max_usage_basis_points: 10000,
        };
        assert!(view.pressure_decision(0, 10, policy).unwrap().permitted);
        assert!(matches!(
            view.pressure_decision(0, 11, policy),
            Err(Error::Overflow)
        ));
        let over = snapshot(100, 101);
        assert_eq!(over.heaps[0].estimated_headroom(), 0);
        let p = over.pressure_decision(0, 0, policy).unwrap();
        assert!(!p.permitted);
        assert_eq!(p.projected_headroom_bytes, 0);
    }
}
