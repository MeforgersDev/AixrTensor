//! Directed measured-or-explicitly-synthetic hardware profiles and transfer routes.
use crate::memory::aligned_bytes;
use crate::{ceil_ratio, checked_add, DeviceId, Error, Result};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Evidence {
    /// The caller supplies actual measurements with a driver/device fingerprint and sample count.
    Measured {
        captured_unix_s: u64,
        samples: u32,
        fingerprint: String,
    },
    /// Mathematical fixtures only; never interpreted as physical timings or verified P2P.
    Synthetic,
}
impl Evidence {
    pub fn validate(&self) -> Result<()> {
        if let Self::Measured {
            captured_unix_s,
            samples,
            fingerprint,
        } = self
        {
            if *captured_unix_s == 0 || *samples == 0 || fingerprint.trim().is_empty() {
                return Err(Error::Invalid("incomplete measurement provenance".into()));
            }
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfilePolicy {
    MeasurementRequired { now_unix_s: u64, max_age_s: u64 },
    AllowSynthetic,
}
impl ProfilePolicy {
    pub fn accepts(self, e: &Evidence, expected_fingerprint: &str) -> bool {
        if e.validate().is_err() {
            return false;
        }
        match (self, e) {
            (Self::AllowSynthetic, Evidence::Synthetic) => true,
            (Self::AllowSynthetic, Evidence::Measured { fingerprint, .. }) => {
                fingerprint == expected_fingerprint
            }
            (
                Self::MeasurementRequired {
                    now_unix_s,
                    max_age_s,
                },
                Evidence::Measured {
                    captured_unix_s,
                    fingerprint,
                    ..
                },
            ) => {
                fingerprint == expected_fingerprint
                    && now_unix_s
                        .checked_sub(*captured_unix_s)
                        .is_some_and(|age| age <= max_age_s)
            }
            _ => false,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Vulkan,
    Other,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DType {
    F32,
    F64,
    F16,
    Bf16,
    I8,
    I32,
    Other,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Layout {
    Contiguous,
    Strided,
    Blocked,
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct KernelKey {
    pub op: String,
    pub dtype: DType,
    pub layout: Layout,
    /// Exact measured input shapes, not only a scalar operation count.
    pub input_shapes: Vec<Vec<u64>>,
    pub variant: String,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelProfile {
    pub evidence: Evidence,
    pub warm_p50_ns: u64,
    pub warm_p95_ns: u64,
    pub cold_p50_ns: u64,
    pub cold_p95_ns: u64,
    pub scratch_bytes: u64,
    /// Explicit conversion cost associated with this exact kernel variant.
    pub conversion_ns: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Timing {
    WarmP50,
    WarmP95,
    ColdP50,
    ColdP95,
}
impl KernelProfile {
    pub fn duration(&self, t: Timing) -> u64 {
        match t {
            Timing::WarmP50 => self.warm_p50_ns,
            Timing::WarmP95 => self.warm_p95_ns,
            Timing::ColdP50 => self.cold_p50_ns,
            Timing::ColdP95 => self.cold_p95_ns,
        }
    }
    fn validate(&self) -> Result<()> {
        self.evidence.validate()?;
        if self.warm_p95_ns < self.warm_p50_ns || self.cold_p95_ns < self.cold_p50_ns {
            return Err(Error::Invalid("p95 must not be shorter than p50".into()));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProfile {
    pub id: DeviceId,
    pub backend: Backend,
    pub fingerprint: String,
    pub memory_budget: u64,
    pub staging_budget: u64,
    pub allocation_alignment: u64,
    /// Already queued work in the same relative planning timeline.
    pub queue_busy_until_ns: u64,
    /// Host-visible staging endpoint; accelerator memory is not implicitly host memory.
    pub host: bool,
    pub kernels: BTreeMap<KernelKey, KernelProfile>,
}
impl DeviceProfile {
    pub fn validate(&self) -> Result<()> {
        if self.fingerprint.trim().is_empty() || self.staging_budget > self.memory_budget {
            return Err(Error::Invalid(
                "invalid device fingerprint or staging budget".into(),
            ));
        }
        aligned_bytes(0, self.allocation_alignment)?;
        for (key, p) in &self.kernels {
            if key.op.is_empty() || key.variant.is_empty() {
                return Err(Error::Invalid("empty kernel key".into()));
            }
            p.validate()?;
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkKind {
    HostCopy,
    PeerVerified,
    PeerSynthetic,
    PeerUnverified,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferBucket {
    /// Inclusive upper size bound. Last bucket need not extrapolate beyond measured sizes.
    pub max_bytes: u64,
    pub latency_ns: u64,
    pub bandwidth_bytes_per_s: u64,
}
impl TransferBucket {
    pub fn duration(&self, bytes: u64) -> Result<u64> {
        if bytes > self.max_bytes {
            return Err(Error::Unsupported(
                "payload outside measured size bucket".into(),
            ));
        }
        checked_add(
            self.latency_ns,
            ceil_ratio(
                u128::from(bytes) * 1_000_000_000,
                u128::from(self.bandwidth_bytes_per_s),
            )?,
        )
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkProfile {
    pub from: DeviceId,
    pub to: DeviceId,
    pub kind: LinkKind,
    pub evidence: Evidence,
    pub buckets: Vec<TransferBucket>,
}
impl LinkProfile {
    fn validate(&self) -> Result<()> {
        self.evidence.validate()?;
        if self.from == self.to
            || self.buckets.is_empty()
            || self.buckets.iter().any(|b| b.bandwidth_bytes_per_s == 0)
            || self
                .buckets
                .windows(2)
                .any(|w| w[0].max_bytes >= w[1].max_bytes)
        {
            return Err(Error::Invalid(
                "invalid directional transfer profile".into(),
            ));
        }
        if self.kind == LinkKind::PeerVerified
            && !matches!(self.evidence, Evidence::Measured { .. })
        {
            return Err(Error::Invalid(
                "synthetic link cannot certify physical P2P".into(),
            ));
        }
        Ok(())
    }
    pub fn duration(&self, bytes: u64) -> Result<u64> {
        self.buckets
            .iter()
            .find(|b| bytes <= b.max_bytes)
            .ok_or_else(|| Error::Unsupported("payload exceeds profile coverage".into()))?
            .duration(bytes)
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hop {
    pub from: DeviceId,
    pub to: DeviceId,
    pub kind: LinkKind,
    pub predicted_ns: u64,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Route {
    pub from: DeviceId,
    pub to: DeviceId,
    pub payload_bytes: u64,
    pub total_predicted_ns: u64,
    pub hops: Vec<Hop>,
    pub staging: Option<DeviceId>,
}
impl Route {
    pub fn traffic_bytes(&self) -> Result<u64> {
        self.payload_bytes
            .checked_mul(u64::try_from(self.hops.len()).map_err(|_| Error::Overflow)?)
            .ok_or(Error::Overflow)
    }
}
#[derive(Debug, Clone, Default)]
pub struct Topology {
    devices: BTreeMap<DeviceId, DeviceProfile>,
    links: BTreeMap<(DeviceId, DeviceId), LinkProfile>,
}
impl Topology {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn devices(&self) -> impl Iterator<Item = &DeviceProfile> {
        self.devices.values()
    }
    pub fn device(&self, id: DeviceId) -> Result<&DeviceProfile> {
        self.devices.get(&id).ok_or(Error::MissingDevice(id))
    }
    pub fn add_device(&mut self, d: DeviceProfile) -> Result<()> {
        d.validate()?;
        if self.devices.contains_key(&d.id) {
            return Err(Error::Invalid("duplicate device id".into()));
        }
        self.devices.insert(d.id, d);
        Ok(())
    }
    pub fn link_fingerprint(&self, from: DeviceId, to: DeviceId) -> Result<String> {
        let a = &self.device(from)?.fingerprint;
        let b = &self.device(to)?.fingerprint;
        Ok(format!("{}:{a}->{}:{b}", a.len(), b.len()))
    }
    pub fn add_link(&mut self, p: LinkProfile) -> Result<()> {
        p.validate()?;
        let a = self.device(p.from)?;
        let b = self.device(p.to)?;
        match p.kind {
            LinkKind::HostCopy if !(a.host || b.host) => {
                return Err(Error::Invalid("host copy needs host endpoint".into()))
            }
            LinkKind::PeerVerified | LinkKind::PeerSynthetic | LinkKind::PeerUnverified
                if a.host || b.host =>
            {
                return Err(Error::Invalid(
                    "peer route needs two accelerator endpoints".into(),
                ))
            }
            _ => {}
        }
        let key = (p.from, p.to);
        if self.links.contains_key(&key) {
            return Err(Error::Invalid("duplicate directed link".into()));
        }
        self.links.insert(key, p);
        Ok(())
    }
    fn eligible_hop(
        &self,
        from: DeviceId,
        to: DeviceId,
        bytes: u64,
        policy: ProfilePolicy,
    ) -> Result<Option<Hop>> {
        let Some(p) = self.links.get(&(from, to)) else {
            return Ok(None);
        };
        if p.kind == LinkKind::PeerUnverified
            || (p.kind == LinkKind::PeerSynthetic
                && !matches!(policy, ProfilePolicy::AllowSynthetic))
            || !policy.accepts(&p.evidence, &self.link_fingerprint(from, to)?)
        {
            return Ok(None);
        }
        match p.duration(bytes) {
            Ok(predicted_ns) => Ok(Some(Hop {
                from,
                to,
                kind: p.kind,
                predicted_ns,
            })),
            Err(Error::Unsupported(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }
    /// Enumerates direct and single-host staged routes. Staging must fit independently;
    /// the scheduler subsequently checks simultaneous staging/resident intervals.
    pub fn routes(
        &self,
        from: DeviceId,
        to: DeviceId,
        bytes: u64,
        policy: ProfilePolicy,
    ) -> Result<Vec<Route>> {
        self.device(from)?;
        self.device(to)?;
        if from == to || bytes == 0 {
            return Ok(vec![Route {
                from,
                to,
                payload_bytes: bytes,
                total_predicted_ns: 0,
                hops: vec![],
                staging: None,
            }]);
        }
        let mut out = Vec::new();
        let mut overflow = false;
        match self.eligible_hop(from, to, bytes, policy) {
            Ok(Some(h)) => {
                out.push(Route {
                    from,
                    to,
                    payload_bytes: bytes,
                    total_predicted_ns: h.predicted_ns,
                    hops: vec![h],
                    staging: None,
                });
            }
            Ok(None) => {}
            Err(Error::Overflow) => overflow = true,
            Err(e) => return Err(e),
        }
        for d in self
            .devices()
            .filter(|d| d.host && d.id != from && d.id != to)
        {
            match aligned_bytes(bytes, d.allocation_alignment) {
                Ok(size) if size <= d.staging_budget => {}
                Ok(_) => continue,
                Err(Error::Overflow) => {
                    overflow = true;
                    continue;
                }
                Err(e) => return Err(e),
            }
            match (
                self.eligible_hop(from, d.id, bytes, policy),
                self.eligible_hop(d.id, to, bytes, policy),
            ) {
                (Ok(Some(a)), Ok(Some(b))) => {
                    let total = match checked_add(a.predicted_ns, b.predicted_ns) {
                        Ok(total) => total,
                        Err(Error::Overflow) => {
                            overflow = true;
                            continue;
                        }
                        Err(e) => return Err(e),
                    };
                    if bytes.checked_mul(2).is_none() {
                        overflow = true;
                        continue;
                    }
                    out.push(Route {
                        from,
                        to,
                        payload_bytes: bytes,
                        total_predicted_ns: total,
                        hops: vec![a, b],
                        staging: Some(d.id),
                    });
                }
                (Err(Error::Overflow), _) | (_, Err(Error::Overflow)) => overflow = true,
                (Err(e), _) | (_, Err(e)) => return Err(e),
                _ => {}
            }
        }
        out.sort_by_key(|r| (r.total_predicted_ns, r.hops.len(), r.staging));
        if out.is_empty() {
            if overflow {
                Err(Error::Overflow)
            } else {
                Err(Error::NoRoute { from, to })
            }
        } else {
            Ok(out)
        }
    }
    pub fn fastest_route(
        &self,
        from: DeviceId,
        to: DeviceId,
        bytes: u64,
        policy: ProfilePolicy,
    ) -> Result<Route> {
        self.routes(from, to, bytes, policy)?
            .into_iter()
            .next()
            .ok_or(Error::NoRoute { from, to })
    }
}
