//! Feature-independent configuration and telemetry for real Vulkan staging pools.
//! Physical allocation sizes are native ledger charges, not payload bytes.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagingPoolConfig {
    pub max_cached_bytes: u64,
    pub max_cached_allocations: u64,
}
impl StagingPoolConfig {
    pub const DISABLED: Self = Self {
        max_cached_bytes: 0,
        max_cached_allocations: 0,
    };
    pub fn enabled(self) -> bool {
        self.max_cached_bytes != 0 && self.max_cached_allocations != 0
    }
}
#[cfg(feature = "vulkan")]
impl From<StagingPoolConfig> for aixr_vulkan::StagingPoolConfig {
    fn from(c: StagingPoolConfig) -> Self {
        Self {
            max_cached_bytes: c.max_cached_bytes,
            max_cached_allocations: c.max_cached_allocations,
        }
    }
}

/// Instantaneous and lifetime native allocation data, captured under
/// the owning graph-session lock. Histories are cumulative within one
/// native context; different context histories must not be subtracted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct StagingPoolSnapshot {
    pub config: StagingPoolConfig,
    pub cached_bytes: u64,
    pub cached_allocations: u64,
    pub checked_out_bytes: u64,
    pub checked_out_allocations: u64,
    pub peak_cached_bytes: u64,
    pub peak_cached_allocations: u64,
    pub peak_checked_out_bytes: u64,
    pub peak_checked_out_allocations: u64,
    pub counters: StagingCounters,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct StagingCounters {
    pub hits: u64,
    pub misses: u64,
    pub new_allocations: u64,
    pub failed_allocations: u64,
    pub recycled: u64,
    pub discarded: u64,
    pub unfinished_discarded: u64,
    pub purged_bytes: u64,
    pub purged_allocations: u64,
}
impl StagingCounters {
    pub fn checked_delta(self, before: Self) -> crate::Result<Self> {
        fn delta(a: u64, b: u64) -> crate::Result<u64> {
            if a == u64::MAX || b == u64::MAX {
                return Err(crate::GraphError::Limit(
                    "Vulkan staging counter saturated".into(),
                ));
            }
            a.checked_sub(b).ok_or_else(|| {
                crate::GraphError::Validation("Vulkan staging counter regressed".into())
            })
        }
        Ok(Self {
            hits: delta(self.hits, before.hits)?,
            misses: delta(self.misses, before.misses)?,
            new_allocations: delta(self.new_allocations, before.new_allocations)?,
            failed_allocations: delta(self.failed_allocations, before.failed_allocations)?,
            recycled: delta(self.recycled, before.recycled)?,
            discarded: delta(self.discarded, before.discarded)?,
            unfinished_discarded: delta(self.unfinished_discarded, before.unfinished_discarded)?,
            purged_bytes: delta(self.purged_bytes, before.purged_bytes)?,
            purged_allocations: delta(self.purged_allocations, before.purged_allocations)?,
        })
    }
}
#[cfg(feature = "vulkan")]
impl From<aixr_vulkan::StagingPoolUsage> for StagingPoolSnapshot {
    fn from(u: aixr_vulkan::StagingPoolUsage) -> Self {
        Self {
            config: StagingPoolConfig {
                max_cached_bytes: u.config.max_cached_bytes,
                max_cached_allocations: u.config.max_cached_allocations,
            },
            cached_bytes: u.cached_bytes,
            cached_allocations: u.cached_allocations,
            checked_out_bytes: u.checked_out_bytes,
            checked_out_allocations: u.checked_out_allocations,
            peak_cached_bytes: u.peak_cached_bytes,
            peak_cached_allocations: u.peak_cached_allocations,
            peak_checked_out_bytes: u.peak_checked_out_bytes,
            peak_checked_out_allocations: u.peak_checked_out_allocations,
            counters: StagingCounters {
                hits: u.hits,
                misses: u.misses,
                new_allocations: u.new_allocations,
                failed_allocations: u.failed_allocations,
                recycled: u.recycled,
                discarded: u.discarded,
                unfinished_discarded: u.unfinished_discarded,
                purged_bytes: u.purged_bytes,
                purged_allocations: u.purged_allocations,
            },
        }
    }
}
/// The before/after snapshots include gauges and lifetime totals.
/// Only cumulative counters have meaningful per-job deltas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct StagingJobTrace {
    pub before: StagingPoolSnapshot,
    pub after: StagingPoolSnapshot,
    pub delta: Option<StagingCounters>,
}
/// Idle entries removed. This is not an estimate of total freed process memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct StagingPoolPurge {
    pub removed_bytes: u64,
    pub removed_allocations: u64,
}
#[cfg(feature = "vulkan")]
impl From<aixr_vulkan::StagingPoolPurge> for StagingPoolPurge {
    fn from(p: aixr_vulkan::StagingPoolPurge) -> Self {
        Self {
            removed_bytes: p.removed_bytes,
            removed_allocations: p.removed_allocations,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn delta_counts_only_counters_and_rejects_invalid_history() {
        let a = StagingCounters {
            hits: 2,
            misses: 3,
            ..Default::default()
        };
        let b = StagingCounters {
            hits: 7,
            misses: 4,
            ..a
        };
        let d = b.checked_delta(a).unwrap();
        assert_eq!(d.hits, 5);
        assert_eq!(d.misses, 1);
        assert!(a.checked_delta(b).is_err());
        assert!(StagingCounters {
            recycled: u64::MAX,
            ..b
        }
        .checked_delta(a)
        .is_err());
        assert!(!StagingPoolConfig {
            max_cached_bytes: 5,
            max_cached_allocations: 0
        }
        .enabled());
        assert!(serde_json::from_str::<StagingPoolConfig>(
            r#"{"max_cached_bytes":10,"max_cached_allocations":2,"other":1}"#
        )
        .is_err());
    }
}
