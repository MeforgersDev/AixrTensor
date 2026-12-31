//! Native whole-device allocation cache telemetry. The pool retains real
//! budgeted GPU allocations, independent from the constant cache and host
//! staging pool. In shared-block mode the complete-buffer cache is disabled:
//! checked-out bytes/count describe bound buffer ranges, not physical backing.
//! Use SuballocationSnapshot and SessionMemoryReport for shared backing.
use serde::Serialize;

pub type DevicePoolConfig = crate::staging::StagingPoolConfig;
pub type DevicePoolPurge = crate::staging::StagingPoolPurge;

#[cfg(feature = "vulkan")]
impl From<DevicePoolConfig> for aixr_vulkan::DevicePoolConfig {
    fn from(c: DevicePoolConfig) -> Self {
        Self {
            max_cached_bytes: c.max_cached_bytes,
            max_cached_allocations: c.max_cached_allocations,
        }
    }
}
#[cfg(feature = "vulkan")]
impl From<aixr_vulkan::DevicePoolPurge> for DevicePoolPurge {
    fn from(p: aixr_vulkan::DevicePoolPurge) -> Self {
        Self {
            removed_bytes: p.removed_bytes,
            removed_allocations: p.removed_allocations,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct DevicePoolSnapshot {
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
    pub counters: DevicePoolCounters,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct DevicePoolCounters {
    pub hits: u64,
    pub tensor_hits: u64,
    pub parameter_hits: u64,
    pub misses: u64,
    pub allocation_attempts: u64,
    pub new_allocations: u64,
    pub failed_allocations: u64,
    pub recycled: u64,
    pub discarded: u64,
    pub purged_bytes: u64,
    pub purged_allocations: u64,
    pub pressure_retries: u64,
    pub pressure_evicted_bytes: u64,
    pub pressure_evicted_allocations: u64,
}
impl DevicePoolCounters {
    pub fn checked_delta(self, before: Self) -> crate::Result<Self> {
        fn delta(a: u64, b: u64) -> crate::Result<u64> {
            if a == u64::MAX || b == u64::MAX {
                return Err(crate::GraphError::Limit(
                    "Vulkan device-pool counter saturated".into(),
                ));
            }
            a.checked_sub(b).ok_or_else(|| {
                crate::GraphError::Validation("Vulkan device-pool counter regressed".into())
            })
        }
        Ok(Self {
            hits: delta(self.hits, before.hits)?,
            tensor_hits: delta(self.tensor_hits, before.tensor_hits)?,
            parameter_hits: delta(self.parameter_hits, before.parameter_hits)?,
            misses: delta(self.misses, before.misses)?,
            allocation_attempts: delta(self.allocation_attempts, before.allocation_attempts)?,
            new_allocations: delta(self.new_allocations, before.new_allocations)?,
            failed_allocations: delta(self.failed_allocations, before.failed_allocations)?,
            recycled: delta(self.recycled, before.recycled)?,
            discarded: delta(self.discarded, before.discarded)?,
            purged_bytes: delta(self.purged_bytes, before.purged_bytes)?,
            purged_allocations: delta(self.purged_allocations, before.purged_allocations)?,
            pressure_retries: delta(self.pressure_retries, before.pressure_retries)?,
            pressure_evicted_bytes: delta(
                self.pressure_evicted_bytes,
                before.pressure_evicted_bytes,
            )?,
            pressure_evicted_allocations: delta(
                self.pressure_evicted_allocations,
                before.pressure_evicted_allocations,
            )?,
        })
    }
}
#[cfg(feature = "vulkan")]
impl From<aixr_vulkan::DevicePoolUsage> for DevicePoolSnapshot {
    fn from(u: aixr_vulkan::DevicePoolUsage) -> Self {
        Self {
            config: DevicePoolConfig {
                max_cached_bytes: u.config.max_cached_bytes,
                max_cached_allocations: u.config.max_cached_allocations,
            },
            cached_bytes: u.cached_bytes,
            cached_allocations: u.cached_allocations,
            cached_tensor_allocations: u.cached_tensor_allocations,
            cached_parameter_allocations: u.cached_parameter_allocations,
            checked_out_bytes: u.checked_out_bytes,
            checked_out_allocations: u.checked_out_allocations,
            peak_cached_bytes: u.peak_cached_bytes,
            peak_cached_allocations: u.peak_cached_allocations,
            peak_checked_out_bytes: u.peak_checked_out_bytes,
            peak_checked_out_allocations: u.peak_checked_out_allocations,
            counters: DevicePoolCounters {
                hits: u.hits,
                tensor_hits: u.tensor_hits,
                parameter_hits: u.parameter_hits,
                misses: u.misses,
                allocation_attempts: u.allocation_attempts,
                new_allocations: u.new_allocations,
                failed_allocations: u.failed_allocations,
                recycled: u.recycled,
                discarded: u.discarded,
                purged_bytes: u.purged_bytes,
                purged_allocations: u.purged_allocations,
                pressure_retries: u.pressure_retries,
                pressure_evicted_bytes: u.pressure_evicted_bytes,
                pressure_evicted_allocations: u.pressure_evicted_allocations,
            },
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DevicePoolJobTrace {
    pub before: DevicePoolSnapshot,
    pub after: DevicePoolSnapshot,
    pub delta: Option<DevicePoolCounters>,
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pressure_and_reuse_monotonic_counters() {
        let a = DevicePoolCounters {
            hits: 6,
            tensor_hits: 4,
            pressure_retries: 1,
            pressure_evicted_bytes: 100,
            ..Default::default()
        };
        let b = DevicePoolCounters {
            hits: 9,
            tensor_hits: 6,
            pressure_retries: 3,
            pressure_evicted_bytes: 900,
            ..a
        };
        let d = b.checked_delta(a).unwrap();
        assert_eq!(d.hits, 3);
        assert_eq!(d.tensor_hits, 2);
        assert_eq!(d.pressure_evicted_bytes, 800);
        assert_eq!(d.pressure_retries, 2);
        assert!(a.checked_delta(b).is_err());
        assert!(DevicePoolCounters {
            misses: u64::MAX,
            ..b
        }
        .checked_delta(a)
        .is_err());
    }
}
