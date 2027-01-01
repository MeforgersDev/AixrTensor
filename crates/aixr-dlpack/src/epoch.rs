//! Opt-in native loader instance epoch. A host must issue a fresh monotonically
//! increasing nonzero epoch to each loaded plugin before allocating handles.
//! Legacy callers retain 48-bit generation space; an explicitly initialized
//! instance uses 24-bit host epoch + 24-bit per-namespace local generation.
//! No token is an address, and no pointer survives loader release.
use crate::{
    c_api::{boundary, DlHandle, Status},
    error::{err, ErrorKind as K, Result},
};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
const MAX_EPOCH: u32 = 0x00FF_FFFF;
const LEGACY: u32 = u32::MAX;
static EPOCH: AtomicU32 = AtomicU32::new(0);

#[no_mangle]
pub extern "C" fn aixr_dlpack_initialize_epoch(epoch: u32) -> Status {
    boundary(|| {
        if epoch == 0 || epoch > MAX_EPOCH {
            return Err(err(K::InvalidData, "invalid host instance epoch"));
        }
        EPOCH
            .compare_exchange(0, epoch, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| err(K::InvalidHandle, "instance epoch already fixed"))?;
        Ok(())
    })
}
pub(crate) fn allocate(namespace: u64, next: &AtomicU64) -> Result<DlHandle> {
    let epoch = match EPOCH.compare_exchange(0, LEGACY, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => LEGACY,
        Err(epoch) => epoch,
    };
    let max = if epoch == LEGACY {
        0x0000_FFFF_FFFF_FFFF
    } else {
        u64::from(MAX_EPOCH)
    };
    let id = next
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            if v <= max {
                Some(v + 1)
            } else {
                None
            }
        })
        .map_err(|_| err(K::Overflow, "instance handle generation exhausted"))?;
    let epoch = if epoch == LEGACY {
        0
    } else {
        u64::from(epoch) << 24
    };
    Ok(DlHandle {
        token: namespace | epoch | id,
    })
}
