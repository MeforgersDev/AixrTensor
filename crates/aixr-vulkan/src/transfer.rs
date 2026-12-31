use crate::{AdapterKind, DeviceInfo, Error, Result};
use std::ops::Range;

/// Maximum logical payload bytes allowed in a single explicit copy.
/// It is not a cap on Vulkan allocation alignment or process RSS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferBudget {
    pub max_payload_bytes: u64,
}
impl TransferBudget {
    pub const UNLIMITED: Self = Self {
        max_payload_bytes: u64::MAX,
    };
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferPath {
    SameContextDeviceCopy,
    DistinctContextHostStaged,
}
/// Driver-reported identity at the time of session creation. The UUID may
/// be the same for independently opened logical contexts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferAdapter {
    pub index: usize,
    pub uuid: [u8; 16],
    pub kind: AdapterKind,
}
impl From<&DeviceInfo> for TransferAdapter {
    fn from(info: &DeviceInfo) -> Self {
        Self {
            index: info.index,
            uuid: info.uuid,
            kind: info.kind,
        }
    }
}
/// Completed operation counters, not differences between global concurrent
/// statistics snapshots. Host-staged paths explicitly account both legs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferReport {
    pub path: TransferPath,
    pub source: TransferAdapter,
    pub destination: TransferAdapter,
    pub source_offset_elements: usize,
    pub elements: usize,
    pub payload_bytes: u64,
    pub native_device_copy_bytes: u64,
    pub host_download_bytes: u64,
    pub host_upload_bytes: u64,
    pub source_submissions: u64,
    pub destination_submissions: u64,
    pub same_session: bool,
    pub source_session_id: u64,
    pub destination_session_id: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TransferRegion {
    pub(crate) start: usize,
    pub(crate) elements: usize,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
}
impl TransferRegion {
    pub(crate) fn new(len: usize, range: Range<usize>, budget: TransferBudget) -> Result<Self> {
        if range.start > range.end || range.end > len {
            return Err(Error::InvalidShape(format!(
                "copy range {range:?} outside buffer length {len}"
            )));
        }
        let elements = range.end - range.start;
        let offset = u64::try_from(range.start)
            .map_err(|_| Error::Overflow)?
            .checked_mul(4)
            .ok_or(Error::Overflow)?;
        let bytes = u64::try_from(elements)
            .map_err(|_| Error::Overflow)?
            .checked_mul(4)
            .ok_or(Error::Overflow)?;
        offset.checked_add(bytes).ok_or(Error::Overflow)?;
        if bytes > budget.max_payload_bytes {
            return Err(Error::Limit {
                name: "transfer payload budget",
                requested: bytes,
                maximum: budget.max_payload_bytes,
            });
        }
        Ok(Self {
            start: range.start,
            elements,
            offset,
            bytes,
        })
    }
    pub(crate) fn report(
        self,
        path: TransferPath,
        source: &DeviceInfo,
        destination: &DeviceInfo,
        source_session_id: u64,
        destination_session_id: u64,
    ) -> TransferReport {
        let same_session = path == TransferPath::SameContextDeviceCopy;
        let nonempty = u64::from(self.bytes != 0);
        TransferReport {
            path,
            source: source.into(),
            destination: destination.into(),
            source_offset_elements: self.start,
            elements: self.elements,
            payload_bytes: self.bytes,
            native_device_copy_bytes: if same_session { self.bytes } else { 0 },
            host_download_bytes: if same_session { 0 } else { self.bytes },
            host_upload_bytes: if same_session { 0 } else { self.bytes },
            source_submissions: if same_session { 0 } else { nonempty },
            destination_submissions: nonempty,
            same_session,
            source_session_id,
            destination_session_id,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_ranges_and_budgets() {
        let budget = TransferBudget {
            max_payload_bytes: 16,
        };
        let r = TransferRegion::new(9, 2..6, budget).unwrap();
        assert_eq!((r.start, r.elements, r.offset, r.bytes), (2, 4, 8, 16));
        assert!(matches!(
            TransferRegion::new(9, 2..7, budget),
            Err(Error::Limit {
                requested: 20,
                maximum: 16,
                ..
            })
        ));
        assert!(matches!(
            TransferRegion::new(9, 0..10, budget),
            Err(Error::InvalidShape(_))
        ));
        let reversed = Range { start: 5, end: 4 };
        assert!(matches!(
            TransferRegion::new(9, reversed, budget),
            Err(Error::InvalidShape(_))
        ));
        assert_eq!(
            TransferRegion::new(
                9,
                9..9,
                TransferBudget {
                    max_payload_bytes: 0
                }
            )
            .unwrap()
            .bytes,
            0
        );
        if usize::BITS >= 64 {
            assert!(matches!(
                TransferRegion::new(
                    usize::MAX,
                    usize::MAX..usize::MAX,
                    TransferBudget::UNLIMITED
                ),
                Err(Error::Overflow)
            ));
        }
    }
}
