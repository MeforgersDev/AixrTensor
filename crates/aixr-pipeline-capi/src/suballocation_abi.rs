//! Direct ABI-v1 additive shared-block telemetry and single-call purge.
//! Preserve existing C ABI version and fixed on-wire fields; JSON snapshot
//! uses the native pipeline's checked context identity.
use super::*;

/// Fixed single-call purge evidence. Retired bytes remain native allocated
/// until the last live slice goes away; they are deliberately distinct from
/// bytes actually removed.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AixrPipelineSuballocationPurge {
    pub enabled: u32,
    pub reserved: u32,
    pub removed_blocks: u64,
    pub removed_bytes: u64,
    pub retired_blocks: u64,
    pub retired_bytes: u64,
}

/// Snapshot actual shared device blocks and live/free/retired ranges per
/// registered device context, with UUID and native session identity.
/// Whole-buffer devices omit the suballocation field.
/// # Safety
/// Same writable buffer/length contract as aixr_pipeline_stats.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_suballocation_stats(
    rid: u64,
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> i32 {
    ffi(|| {
        valid_out(needed)?;
        let r = runtime(rid)?;
        let snapshots = r.inner.suballocation_stats().map_err(queue)?;
        unsafe { copy_json(&snapshots, out, capacity, needed) }
    })
}

/// Purge idle shared blocks and retire still-leased blocks of one selected
/// native context, never invalidate live tensors. This is a one-call
/// mutation, not a sizing operation; whole-buffer mode sets enabled=0 and
/// all counters to zero. Unknown/non-Vulkan devices return an error.
/// # Safety
/// Same nonoverlapping readable UTF-8 device ID and writable aligned output
/// contract as aixr_pipeline_purge_staging.
#[no_mangle]
pub unsafe extern "C" fn aixr_pipeline_purge_suballocation(
    rid: u64,
    device: *const u8,
    device_len: usize,
    out: *mut AixrPipelineSuballocationPurge,
) -> i32 {
    ffi(|| {
        valid_out(out)?;
        let id = std::str::from_utf8(unsafe { input(device, device_len, 256)? })
            .map_err(|_| invalid("device ID is not UTF-8"))?;
        if id.is_empty() {
            return Err(invalid("empty device ID"));
        }
        let r = runtime(rid)?;
        let report = r.inner.purge_suballocation(id).map_err(queue)?;
        let result = match report {
            None => AixrPipelineSuballocationPurge::default(),
            Some(report) => AixrPipelineSuballocationPurge {
                enabled: 1,
                reserved: 0,
                removed_blocks: report.removed_blocks,
                removed_bytes: report.removed_bytes,
                retired_blocks: report.retired_blocks,
                retired_bytes: report.retired_bytes,
            },
        };
        unsafe { put(out, result) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn purge_abi_layout_fixed_and_stale_runtime_rejected() {
        assert_eq!(std::mem::size_of::<AixrPipelineSuballocationPurge>(), 40);
        assert_eq!(
            std::mem::offset_of!(AixrPipelineSuballocationPurge, enabled),
            0
        );
        assert_eq!(
            std::mem::offset_of!(AixrPipelineSuballocationPurge, removed_blocks),
            8
        );
        assert_eq!(
            std::mem::offset_of!(AixrPipelineSuballocationPurge, retired_bytes),
            32
        );
        let original = AixrPipelineSuballocationPurge {
            enabled: 9,
            removed_bytes: 123,
            ..Default::default()
        };
        let mut out = original;
        let id = b"accel";
        assert_eq!(
            unsafe { aixr_pipeline_purge_suballocation(0, id.as_ptr(), id.len(), &mut out) },
            STALE
        );
        assert_eq!(out, original);
        let mut needed = 73;
        assert_eq!(
            unsafe { aixr_pipeline_suballocation_stats(0, std::ptr::null_mut(), 0, &mut needed) },
            STALE
        );
        assert_eq!(needed, 73);
    }
}
