//! Deterministic native Vulkan rank-group collectives. This is not NCCL or
//! a physical P2P claim. Every arithmetic step is an actual resident
//! Vulkan dispatch, and each inter-context route is explicitly selected.
use super::{BinaryOp, VulkanBackend};
use crate::{Error, GpuBuffer, Result, TransferBudget};
use std::{collections::BTreeSet, ops::Range};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeCollectiveRoute {
    /// Dedicated resident copy + compatible native OPAQUE_FD handoff.
    /// Unsupported/incompatible external routes fail, never substitute.
    ExternalCompatible,
    /// Explicit host staging for transport only, never arithmetic.
    ExplicitHostStaged,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeCollectiveKind {
    AllReduceSum,
    ReduceScatterSum,
    Broadcast,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeCollectiveLimits {
    pub max_ranks: usize,
    /// Conservative logical resident payload upper bound; native allocation
    /// budgets and physical backing accounting remain independent.
    pub max_logical_live_bytes: u64,
    /// Directed logical inter-context bytes; staged legs separately reported.
    pub max_transfer_bytes: u64,
    pub max_compute_dispatches: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeRankTransfer {
    pub source_rank: usize,
    pub destination_rank: usize,
    pub source_offset_elements: usize,
    pub elements: usize,
    pub logical_payload_bytes: u64,
    pub native_resident_copy_bytes: u64,
    pub host_download_bytes: u64,
    pub host_upload_bytes: u64,
    pub source_submissions: u64,
    pub destination_submissions: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeCollectiveReport {
    pub kind: NativeCollectiveKind,
    pub route: NativeCollectiveRoute,
    pub rank_count: usize,
    pub root: Option<usize>,
    pub output_elements: Vec<usize>,
    pub native_compute_dispatches: u64,
    pub native_local_copy_bytes: u64,
    pub native_intercontext_copy_bytes: u64,
    pub intercontext_payload_bytes: u64,
    pub host_download_bytes: u64,
    pub host_upload_bytes: u64,
    pub transfers: Vec<NativeRankTransfer>,
    pub admitted_logical_live_bytes: u64,
}
pub struct NativeCollectiveOutcome {
    pub rank_outputs: Vec<GpuBuffer>,
    pub report: NativeCollectiveReport,
}
pub struct NativeRankGroup {
    sessions: Vec<VulkanBackend>,
    route: NativeCollectiveRoute,
    limits: NativeCollectiveLimits,
}
fn shape(s: &str) -> Error {
    Error::InvalidShape(s.into())
}
fn bytes(n: usize) -> Result<u64> {
    u64::try_from(n)
        .map_err(|_| Error::Overflow)?
        .checked_mul(4)
        .ok_or(Error::Overflow)
}
fn multiply(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn stop(cancelled: &mut impl FnMut() -> bool) -> Result<()> {
    if cancelled() {
        Err(Error::AsyncCancelled)
    } else {
        Ok(())
    }
}
struct CollectiveAdmission {
    kind: NativeCollectiveKind,
    root: Option<usize>,
    output_elements: Vec<usize>,
    transfer_bytes: u64,
    dispatches: u64,
    logical_live: u64,
    transfer_count: usize,
}
impl NativeRankGroup {
    /// Construct a finite group of distinct logical contexts. An external
    /// group requires exactly compatible device/driver identity and actual
    /// external-memory capability; host-staged groups remain explicit.
    pub fn new(
        sessions: &[VulkanBackend],
        route: NativeCollectiveRoute,
        limits: NativeCollectiveLimits,
    ) -> Result<Self> {
        if sessions.len() < 2 || sessions.len() > limits.max_ranks || sessions.len() > 16 {
            return Err(shape("native rank count must be 2..16 and within cap"));
        }
        let mut ids = BTreeSet::new();
        for s in sessions {
            s.check_health()?;
            if !ids.insert(s.session_id()) {
                return Err(shape("duplicate native rank session"));
            }
        }
        if route == NativeCollectiveRoute::ExternalCompatible {
            #[cfg(not(target_os = "linux"))]
            return Err(Error::Unsupported(
                "native external rank groups require Linux opaque FD".into(),
            ));
            #[cfg(target_os = "linux")]
            {
                let first = &sessions[0];
                let driver = first.native_driver_uuid()?;
                for s in sessions {
                    let caps = s.native_memory_capabilities()?;
                    if !caps.opaque_fd_exportable || !caps.opaque_fd_importable {
                        return Err(Error::Unsupported(
                            "native rank external memory capability".into(),
                        ));
                    }
                    if s.info().uuid != first.info().uuid || s.native_driver_uuid()? != driver {
                        return Err(Error::ForeignBuffer);
                    }
                }
            }
        }
        Ok(Self {
            sessions: sessions.to_vec(),
            route,
            limits,
        })
    }
    pub fn len(&self) -> usize {
        self.sessions.len()
    }
    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }
    fn ordered<'a>(&self, inputs: &'a [(usize, GpuBuffer)]) -> Result<(Vec<&'a GpuBuffer>, usize)> {
        if inputs.len() != self.len() {
            return Err(shape("one native input per rank required"));
        }
        let mut order = vec![None; self.len()];
        let mut len = None;
        for (rank, b) in inputs {
            let slot = order
                .get_mut(*rank)
                .ok_or_else(|| shape("rank index out of range"))?;
            if slot.is_some() {
                return Err(shape("duplicate input rank"));
            }
            self.sessions[*rank].check(b)?;
            if b.is_empty() || len.is_some_and(|n| n != b.len()) {
                return Err(shape("rank input extent mismatch or empty"));
            }
            len = Some(b.len());
            *slot = Some(b);
        }
        let result = order
            .into_iter()
            .map(|s| s.ok_or_else(|| shape("missing input rank")))
            .collect::<Result<Vec<_>>>()?;
        Ok((result, len.ok_or_else(|| shape("missing native inputs"))?))
    }
    fn report(&self, admission: CollectiveAdmission) -> Result<NativeCollectiveReport> {
        let CollectiveAdmission {
            kind,
            root,
            output_elements,
            transfer_bytes,
            dispatches,
            logical_live,
            transfer_count,
        } = admission;
        if transfer_bytes > self.limits.max_transfer_bytes {
            return Err(Error::Limit {
                name: "collective transfer bytes",
                requested: transfer_bytes,
                maximum: self.limits.max_transfer_bytes,
            });
        }
        if dispatches > self.limits.max_compute_dispatches {
            return Err(Error::Limit {
                name: "collective dispatch count",
                requested: dispatches,
                maximum: self.limits.max_compute_dispatches,
            });
        }
        if logical_live > self.limits.max_logical_live_bytes {
            return Err(Error::Limit {
                name: "collective logical live bytes",
                requested: logical_live,
                maximum: self.limits.max_logical_live_bytes,
            });
        }
        let mut transfers = Vec::new();
        transfers
            .try_reserve_exact(transfer_count)
            .map_err(|_| Error::Internal("collective report allocation failed".into()))?;
        Ok(NativeCollectiveReport {
            kind,
            route: self.route,
            rank_count: self.len(),
            root,
            output_elements,
            native_compute_dispatches: 0,
            native_local_copy_bytes: 0,
            native_intercontext_copy_bytes: 0,
            intercontext_payload_bytes: 0,
            host_download_bytes: 0,
            host_upload_bytes: 0,
            transfers,
            admitted_logical_live_bytes: logical_live,
        })
    }
    fn transfer(
        &self,
        source: usize,
        dest: usize,
        input: &GpuBuffer,
        range: Range<usize>,
        report: &mut NativeCollectiveReport,
    ) -> Result<GpuBuffer> {
        let len = range.end.checked_sub(range.start).ok_or(Error::Overflow)?;
        let payload = bytes(len)?;
        let budget = TransferBudget {
            max_payload_bytes: payload,
        };
        let (output, record) = match self.route {
            NativeCollectiveRoute::ExplicitHostStaged => {
                let (o, r) = self.sessions[dest].copy_host_staged_from(
                    &self.sessions[source],
                    input,
                    range.clone(),
                    budget,
                )?;
                (
                    o,
                    NativeRankTransfer {
                        source_rank: source,
                        destination_rank: dest,
                        source_offset_elements: range.start,
                        elements: len,
                        logical_payload_bytes: r.payload_bytes,
                        native_resident_copy_bytes: r.native_device_copy_bytes,
                        host_download_bytes: r.host_download_bytes,
                        host_upload_bytes: r.host_upload_bytes,
                        source_submissions: r.source_submissions,
                        destination_submissions: r.destination_submissions,
                    },
                )
            }
            NativeCollectiveRoute::ExternalCompatible => {
                #[cfg(not(target_os = "linux"))]
                {
                    return Err(Error::Unsupported(
                        "native external transfer unavailable".into(),
                    ));
                }
                #[cfg(target_os = "linux")]
                {
                    let (o, r) = self.sessions[dest].copy_external_resident_from(
                        &self.sessions[source],
                        input,
                        range.clone(),
                        budget,
                    )?;
                    (
                        o,
                        NativeRankTransfer {
                            source_rank: source,
                            destination_rank: dest,
                            source_offset_elements: range.start,
                            elements: len,
                            logical_payload_bytes: r.external.payload_bytes,
                            native_resident_copy_bytes: r.native_resident_copy_bytes,
                            host_download_bytes: 0,
                            host_upload_bytes: 0,
                            source_submissions: r.source_copy_release_submissions,
                            destination_submissions: r.external.destination_acquire_submissions,
                        },
                    )
                }
            }
        };
        if record.logical_payload_bytes != payload {
            return Err(Error::Internal("collective transfer mismatch".into()));
        }
        report.intercontext_payload_bytes = add(report.intercontext_payload_bytes, payload)?;
        report.native_intercontext_copy_bytes = add(
            report.native_intercontext_copy_bytes,
            record.native_resident_copy_bytes,
        )?;
        report.host_download_bytes = add(report.host_download_bytes, record.host_download_bytes)?;
        report.host_upload_bytes = add(report.host_upload_bytes, record.host_upload_bytes)?;
        report.transfers.push(record);
        Ok(output)
    }
    fn sum(
        &self,
        rank: usize,
        a: &GpuBuffer,
        b: &GpuBuffer,
        report: &mut NativeCollectiveReport,
    ) -> Result<GpuBuffer> {
        let result = self.sessions[rank].binary_buffers(BinaryOp::Add, a, b)?;
        report.native_compute_dispatches = add(report.native_compute_dispatches, 1)?;
        Ok(result)
    }
    /// Exact rank order reduction (0,1,...,N-1), independent of input arrival
    /// order. The root only selects the native execution context, not add
    /// order. Completed sum is transferred to every other rank.
    pub fn all_reduce_sum(
        &self,
        inputs: &[(usize, GpuBuffer)],
        root: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<NativeCollectiveOutcome> {
        let (ordered, len) = self.ordered(inputs)?;
        if root >= self.len() {
            return Err(shape("invalid collective root"));
        }
        let n = self.len();
        let b = bytes(len)?;
        let transfer_bytes = multiply(b, (2 * (n - 1)) as u64)?;
        let logical_live = multiply(b, (2 * n + 3) as u64)?;
        let mut report = self.report(CollectiveAdmission {
            kind: NativeCollectiveKind::AllReduceSum,
            root: Some(root),
            output_elements: vec![len; n],
            transfer_bytes,
            dispatches: (n - 1) as u64,
            logical_live,
            transfer_count: 2 * (n - 1),
        })?;
        stop(&mut cancelled)?;
        let mut sum = if root == 0 {
            (*ordered[0]).clone()
        } else {
            self.transfer(0, root, ordered[0], 0..len, &mut report)?
        };
        for (rank, b) in ordered.iter().enumerate().skip(1) {
            stop(&mut cancelled)?;
            let other = if rank == root {
                (*b).clone()
            } else {
                self.transfer(rank, root, b, 0..len, &mut report)?
            };
            stop(&mut cancelled)?;
            sum = self.sum(root, &sum, &other, &mut report)?;
        }
        let outputs = self.broadcast_inner(root, &sum, len, &mut cancelled, &mut report)?;
        stop(&mut cancelled)?;
        if report.intercontext_payload_bytes != transfer_bytes
            || report.native_compute_dispatches != (n - 1) as u64
        {
            return Err(Error::Internal(
                "all-reduce planned/actual work mismatch".into(),
            ));
        }
        Ok(NativeCollectiveOutcome {
            rank_outputs: outputs,
            report,
        })
    }
    fn broadcast_inner(
        &self,
        root: usize,
        input: &GpuBuffer,
        len: usize,
        cancelled: &mut impl FnMut() -> bool,
        report: &mut NativeCollectiveReport,
    ) -> Result<Vec<GpuBuffer>> {
        let mut outputs = Vec::with_capacity(self.len());
        for rank in 0..self.len() {
            stop(cancelled)?;
            if rank == root {
                outputs.push(input.clone());
            } else {
                outputs.push(self.transfer(root, rank, input, 0..len, report)?);
            }
        }
        Ok(outputs)
    }
    /// Broadcast an immutable resident buffer owned by the declared root.
    /// No reduction dispatch, explicit directed copy to each other rank.
    pub fn broadcast(
        &self,
        root: usize,
        input: &GpuBuffer,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<NativeCollectiveOutcome> {
        let session = self
            .sessions
            .get(root)
            .ok_or_else(|| shape("invalid broadcast root"))?;
        session.check(input)?;
        let len = input.len();
        if len == 0 {
            return Err(shape("empty broadcast buffer"));
        }
        let n = self.len();
        for session in &self.sessions {
            crate::memory::f32_buffer_bytes(len, session.info().max_storage_buffer_range)?;
        }
        let b = bytes(len)?;
        let transfer_bytes = multiply(b, (n - 1) as u64)?;
        let mut report = self.report(CollectiveAdmission {
            kind: NativeCollectiveKind::Broadcast,
            root: Some(root),
            output_elements: vec![len; n],
            transfer_bytes,
            dispatches: 0,
            logical_live: multiply(b, (n + 1) as u64)?,
            transfer_count: n - 1,
        })?;
        let rank_outputs = self.broadcast_inner(root, input, len, &mut cancelled, &mut report)?;
        stop(&mut cancelled)?;
        if report.intercontext_payload_bytes != transfer_bytes {
            return Err(Error::Internal(
                "broadcast planned/actual work mismatch".into(),
            ));
        }
        Ok(NativeCollectiveOutcome {
            rank_outputs,
            report,
        })
    }
    /// Each rank receives the native sum of the same contiguous positive
    /// chunk from every input. Unequal chunks supported. Reduce directly at
    /// each destination instead of materializing the full all-reduced sum.
    pub fn reduce_scatter_sum(
        &self,
        inputs: &[(usize, GpuBuffer)],
        splits: &[usize],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<NativeCollectiveOutcome> {
        let (ordered, len) = self.ordered(inputs)?;
        let n = self.len();
        if splits.len() != n
            || splits.contains(&0)
            || splits
                .iter()
                .try_fold(0usize, |a, &b| a.checked_add(b).ok_or(Error::Overflow))?
                != len
        {
            return Err(shape(
                "positive reduce-scatter splits must sum to rank extent",
            ));
        }
        let b = bytes(len)?;
        let transfer_bytes = multiply(b, (n - 1) as u64)?;
        let dispatches = (n * (n - 1)) as u64;
        let max_chunk = bytes(
            *splits
                .iter()
                .max()
                .ok_or_else(|| shape("empty split list"))?,
        )?;
        let logical_live = add(multiply(b, (n + 1) as u64)?, multiply(max_chunk, 3)?)?;
        let mut report = self.report(CollectiveAdmission {
            kind: NativeCollectiveKind::ReduceScatterSum,
            root: None,
            output_elements: splits.to_vec(),
            transfer_bytes,
            dispatches,
            logical_live,
            transfer_count: n * (n - 1),
        })?;
        let mut rank_outputs = Vec::with_capacity(n);
        let mut start = 0;
        for (dest, &chunk) in splits.iter().enumerate() {
            stop(&mut cancelled)?;
            let end = start + chunk;
            let range = start..end;
            let mut sum = None;
            for (source, x) in ordered.iter().enumerate() {
                stop(&mut cancelled)?;
                let value = if source == dest {
                    let (value, local) = self.sessions[dest].copy_device_buffer(
                        x,
                        range.clone(),
                        TransferBudget {
                            max_payload_bytes: bytes(chunk)?,
                        },
                    )?;
                    report.native_local_copy_bytes = add(
                        report.native_local_copy_bytes,
                        local.native_device_copy_bytes,
                    )?;
                    value
                } else {
                    self.transfer(source, dest, x, range.clone(), &mut report)?
                };
                sum = Some(match sum {
                    None => value,
                    Some(acc) => {
                        stop(&mut cancelled)?;
                        self.sum(dest, &acc, &value, &mut report)?
                    }
                });
            }
            rank_outputs
                .push(sum.ok_or_else(|| Error::Internal("empty reduce scatter sum".into()))?);
            start = end;
        }
        stop(&mut cancelled)?;
        if report.intercontext_payload_bytes != transfer_bytes
            || report.native_compute_dispatches != dispatches
            || report.native_local_copy_bytes != b
        {
            return Err(Error::Internal(
                "reduce-scatter planned/actual work mismatch".into(),
            ));
        }
        Ok(NativeCollectiveOutcome {
            rank_outputs,
            report,
        })
    }
}
