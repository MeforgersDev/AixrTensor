//! Serializable native Vulkan shared-block policy and telemetry. Below the
//! graph, each distinct VkBuffer binds a checked disjoint range; backing block
//! bytes are physical Vulkan allocations, free range bytes are not free VRAM.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SuballocationConfig {
    pub block_bytes: u64,
    pub max_blocks: u64,
    pub max_idle_blocks: u64,
    pub max_live_slices: u64,
}
#[cfg(feature = "vulkan")]
impl From<SuballocationConfig> for aixr_vulkan::SuballocationConfig {
    fn from(c: SuballocationConfig) -> Self {
        Self {
            block_bytes: c.block_bytes,
            max_blocks: c.max_blocks,
            max_idle_blocks: c.max_idle_blocks,
            max_live_slices: c.max_live_slices,
        }
    }
}
#[cfg(feature = "vulkan")]
impl From<aixr_vulkan::SuballocationConfig> for SuballocationConfig {
    fn from(c: aixr_vulkan::SuballocationConfig) -> Self {
        Self {
            block_bytes: c.block_bytes,
            max_blocks: c.max_blocks,
            max_idle_blocks: c.max_idle_blocks,
            max_live_slices: c.max_live_slices,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SuballocationSnapshot {
    pub config: SuballocationConfig,
    pub blocks: u64,
    pub backing_bytes: u64,
    pub idle_blocks: u64,
    pub retired_blocks: u64,
    pub live_slices: u64,
    pub live_range_bytes: u64,
    pub available_range_bytes: u64,
    pub largest_free_range: u64,
    pub retired_free_bytes: u64,
    pub peak_backing_bytes: u64,
    pub peak_live_slices: u64,
    pub counters: SuballocationCounters,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct SuballocationCounters {
    pub native_blocks_allocated: u64,
    pub slices_allocated: u64,
    pub slices_from_existing_blocks: u64,
    pub pressure_evicted_blocks: u64,
    pub dedicated_required_requests: u64,
    pub dedicated_preferred_requests: u64,
    pub oversized_requests: u64,
}
impl SuballocationCounters {
    pub fn checked_delta(self, before: Self) -> crate::Result<Self> {
        fn diff(a: u64, b: u64) -> crate::Result<u64> {
            if a == u64::MAX || b == u64::MAX {
                return Err(crate::GraphError::Limit(
                    "Vulkan suballocation counter saturated".into(),
                ));
            }
            a.checked_sub(b).ok_or_else(|| {
                crate::GraphError::Validation("Vulkan suballocation counter regressed".into())
            })
        }
        Ok(Self {
            native_blocks_allocated: diff(
                self.native_blocks_allocated,
                before.native_blocks_allocated,
            )?,
            slices_allocated: diff(self.slices_allocated, before.slices_allocated)?,
            slices_from_existing_blocks: diff(
                self.slices_from_existing_blocks,
                before.slices_from_existing_blocks,
            )?,
            pressure_evicted_blocks: diff(
                self.pressure_evicted_blocks,
                before.pressure_evicted_blocks,
            )?,
            dedicated_required_requests: diff(
                self.dedicated_required_requests,
                before.dedicated_required_requests,
            )?,
            dedicated_preferred_requests: diff(
                self.dedicated_preferred_requests,
                before.dedicated_preferred_requests,
            )?,
            oversized_requests: diff(self.oversized_requests, before.oversized_requests)?,
        })
    }
}

#[cfg(feature = "vulkan")]
impl From<aixr_vulkan::SuballocationUsage> for SuballocationSnapshot {
    fn from(u: aixr_vulkan::SuballocationUsage) -> Self {
        Self {
            config: u.config.into(),
            blocks: u.blocks,
            backing_bytes: u.backing_bytes,
            idle_blocks: u.idle_blocks,
            retired_blocks: u.retired_blocks,
            live_slices: u.live_slices,
            live_range_bytes: u.live_range_bytes,
            available_range_bytes: u.available_range_bytes,
            largest_free_range: u.largest_free_range,
            retired_free_bytes: u.retired_free_bytes,
            peak_backing_bytes: u.peak_backing_bytes,
            peak_live_slices: u.peak_live_slices,
            counters: SuballocationCounters {
                native_blocks_allocated: u.native_blocks_allocated,
                slices_allocated: u.slices_allocated,
                slices_from_existing_blocks: u.slices_from_existing_blocks,
                pressure_evicted_blocks: u.pressure_evicted_blocks,
                dedicated_required_requests: u.dedicated_required_requests,
                dedicated_preferred_requests: u.dedicated_preferred_requests,
                oversized_requests: u.oversized_requests,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct SuballocationPurge {
    pub removed_blocks: u64,
    pub removed_bytes: u64,
    pub retired_blocks: u64,
    pub retired_bytes: u64,
}
#[cfg(feature = "vulkan")]
impl From<aixr_vulkan::SuballocationPurge> for SuballocationPurge {
    fn from(p: aixr_vulkan::SuballocationPurge) -> Self {
        Self {
            removed_blocks: p.removed_blocks,
            removed_bytes: p.removed_bytes,
            retired_blocks: p.retired_blocks,
            retired_bytes: p.retired_bytes,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SuballocationJobTrace {
    pub before: SuballocationSnapshot,
    pub after: SuballocationSnapshot,
    pub delta: Option<SuballocationCounters>,
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn config_json_rejects_unknown_fields() {
        let valid =
            r#"{"block_bytes":4096,"max_blocks":4,"max_idle_blocks":2,"max_live_slices":16}"#;
        assert_eq!(
            serde_json::from_str::<SuballocationConfig>(valid)
                .unwrap()
                .block_bytes,
            4096
        );
        let invalid = r#"{"block_bytes":4096,"max_blocks":4,"max_idle_blocks":2,"max_live_slices":16,"typo":1}"#;
        assert!(serde_json::from_str::<SuballocationConfig>(invalid).is_err());
    }
    #[test]
    fn checked_counter_delta_rejects_regression_and_saturation() {
        let a = SuballocationCounters {
            native_blocks_allocated: 1,
            ..Default::default()
        };
        let b = SuballocationCounters {
            native_blocks_allocated: 2,
            ..Default::default()
        };
        assert_eq!(b.checked_delta(a).unwrap().native_blocks_allocated, 1);
        assert!(a.checked_delta(b).is_err());
        assert!(SuballocationCounters {
            slices_allocated: u64::MAX,
            ..a
        }
        .checked_delta(a)
        .is_err());
    }
}
