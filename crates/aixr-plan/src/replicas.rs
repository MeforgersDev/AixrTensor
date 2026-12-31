//! Logical authoritative tensor versions and two-phase copy completion.
//! No physical allocation or DMA occurs here. Runtime must signal completion faithfully.
use crate::memory::LeaseId;
use crate::{checked_add, DeviceId, Error, Result};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct StorageId(pub u64);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CopyId(pub u64);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Allocation {
    pub device: DeviceId,
    pub lease: LeaseId,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Completion {
    Committed,
    Failed,
    Stale,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyRequest {
    pub id: CopyId,
    pub storage: StorageId,
    pub version: u64,
    pub source: Allocation,
    pub destination: Allocation,
}
#[derive(Debug, Clone, PartialEq, Eq)]
struct Record {
    version: u64,
    authoritative: Allocation,
    replicas: BTreeMap<DeviceId, Allocation>,
}
#[derive(Debug, Clone, Default)]
pub struct ReplicaRegistry {
    next_copy: u64,
    records: BTreeMap<StorageId, Record>,
    pending: BTreeMap<CopyId, CopyRequest>,
}
impl ReplicaRegistry {
    pub fn register(&mut self, id: StorageId, source: Allocation) -> Result<()> {
        if self.records.contains_key(&id) {
            return Err(Error::Invalid("duplicate storage id".into()));
        }
        self.records.insert(
            id,
            Record {
                version: 0,
                authoritative: source,
                replicas: BTreeMap::from([(source.device, source)]),
            },
        );
        Ok(())
    }
    pub fn version(&self, id: StorageId) -> Result<u64> {
        Ok(self.record(id)?.version)
    }
    pub fn authoritative(&self, id: StorageId) -> Result<Allocation> {
        Ok(self.record(id)?.authoritative)
    }
    pub fn replica(&self, id: StorageId, d: DeviceId) -> Result<Option<Allocation>> {
        Ok(self.record(id)?.replicas.get(&d).copied())
    }
    fn record(&self, id: StorageId) -> Result<&Record> {
        self.records
            .get(&id)
            .ok_or_else(|| Error::Invalid("unknown storage".into()))
    }
    pub fn begin_copy(
        &mut self,
        storage: StorageId,
        source: Allocation,
        destination: Allocation,
    ) -> Result<CopyRequest> {
        let r = self.record(storage)?;
        if r.replicas.get(&source.device) != Some(&source) {
            return Err(Error::Invalid(
                "copy source is not a valid current replica".into(),
            ));
        }
        if source.device == destination.device
            || r.replicas.contains_key(&destination.device)
            || self
                .pending
                .values()
                .any(|p| p.storage == storage && p.destination.device == destination.device)
        {
            return Err(Error::Invalid(
                "copy destination already present or pending".into(),
            ));
        }
        let req = CopyRequest {
            id: CopyId(self.next_copy),
            storage,
            version: r.version,
            source,
            destination,
        };
        self.next_copy = checked_add(self.next_copy, 1)?;
        self.pending.insert(req.id, req);
        Ok(req)
    }
    /// Failed or stale copy results never overwrite the authoritative version.
    pub fn complete_copy(&mut self, id: CopyId, success: bool) -> Result<Completion> {
        let req = self
            .pending
            .remove(&id)
            .ok_or_else(|| Error::Invalid("unknown pending copy".into()))?;
        if !success {
            return Ok(Completion::Failed);
        }
        let Some(r) = self.records.get_mut(&req.storage) else {
            return Ok(Completion::Stale);
        };
        if r.version != req.version
            || r.replicas.get(&req.source.device) != Some(&req.source)
            || r.replicas.contains_key(&req.destination.device)
        {
            return Ok(Completion::Stale);
        }
        r.replicas.insert(req.destination.device, req.destination);
        Ok(Completion::Committed)
    }
    /// A completed mutation on a valid current replica establishes the next version.
    /// Returns old replicas that runtime can retire after outstanding events complete.
    pub fn commit_write(
        &mut self,
        id: StorageId,
        allocation: Allocation,
    ) -> Result<Vec<Allocation>> {
        let r = self
            .records
            .get_mut(&id)
            .ok_or_else(|| Error::Invalid("unknown storage".into()))?;
        if r.replicas.get(&allocation.device) != Some(&allocation) {
            return Err(Error::Invalid("write to invalid or stale replica".into()));
        }
        let version = checked_add(r.version, 1)?;
        let stale = r
            .replicas
            .values()
            .filter(|a| **a != allocation)
            .copied()
            .collect();
        r.replicas = BTreeMap::from([(allocation.device, allocation)]);
        r.authoritative = allocation;
        r.version = version;
        Ok(stale)
    }
    /// Never evicts the authoritative location, even when other replicas exist.
    /// Explicit promotion is required before evicting a sole/current authority.
    pub fn evict_replica(&mut self, id: StorageId, allocation: Allocation) -> Result<()> {
        let r = self
            .records
            .get_mut(&id)
            .ok_or_else(|| Error::Invalid("unknown storage".into()))?;
        if r.authoritative == allocation || r.replicas.get(&allocation.device) != Some(&allocation)
        {
            return Err(Error::Invalid(
                "cannot evict authoritative or invalid replica".into(),
            ));
        }
        r.replicas.remove(&allocation.device);
        Ok(())
    }
    pub fn promote(&mut self, id: StorageId, allocation: Allocation) -> Result<()> {
        let r = self
            .records
            .get_mut(&id)
            .ok_or_else(|| Error::Invalid("unknown storage".into()))?;
        if r.replicas.get(&allocation.device) != Some(&allocation) {
            return Err(Error::Invalid("cannot promote stale replica".into()));
        }
        r.authoritative = allocation;
        Ok(())
    }
}
