//! Completion-safe native timestamp pair reused by the synchronous dispatch
//! paths. Disabled by default. Observations are bounded and have an explicit
//! eviction count, never silently reinterpreted as total operation counts.
use super::timestamp_native::elapsed_ticks;
use super::*;
use std::{
    collections::VecDeque,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Debug, PartialEq)]
pub struct ComputeObservation {
    pub capture_id: u64,
    pub dispatch_id: u64,
    pub kernel: &'static str,
    pub groups: [u32; 3],
    pub device_uuid: [u8; 16],
    pub device_kind: crate::AdapterKind,
    pub driver_version: u32,
    pub session_id: u64,
    pub capability: TimestampCapability,
    pub start_ticks: u64,
    pub end_ticks: u64,
    pub elapsed_ticks: u64,
    pub elapsed_device_ns: f64,
    pub host_submit_wait_ns: u64,
    pub host_start_ns: u64,
    pub host_end_ns: u64,
    pub start_unix_ms: u64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ComputeProfile {
    pub capture_id: u64,
    pub capacity: usize,
    pub issued: u64,
    pub evicted: u64,
    pub failed: u64,
    pub observations: Vec<ComputeObservation>,
}
static NEXT_CAPTURE: AtomicU64 = AtomicU64::new(1);
pub(crate) struct Profiler {
    capture_id: u64,
    pool: vk::QueryPool,
    cap: TimestampCapability,
    records: VecDeque<ComputeObservation>,
    capacity: usize,
    issued: u64,
    evicted: u64,
    failed: u64,
    epoch: Instant,
    start_unix_ms: u64,
}
impl Profiler {
    pub(crate) fn destroy(self, ctx: &Context) {
        if ctx.may_destroy() {
            unsafe { ctx.device.destroy_query_pool(self.pool, None) }
        }
    }
}
pub(super) struct DispatchProbe<'a> {
    guard: std::sync::MutexGuard<'a, Option<Profiler>>,
    ctx: &'a Context,
    start_ns: u64,
    id: u64,
    kernel: &'static str,
    groups: [u32; 3],
    done: bool,
}
fn ns(t: Duration) -> u64 {
    t.as_nanos().min(u64::MAX as u128) as u64
}
impl<'a> DispatchProbe<'a> {
    /// Write timestamps around the dispatch itself and its visibility barriers.
    /// The start is TOP and end BOTTOM; includes actual command dependency
    /// execution, not host readback or CPU execution, not calibrated host time.
    pub(super) fn start(&self, cmd: vk::CommandBuffer) {
        if let Some(p) = self.guard.as_ref() {
            unsafe {
                self.ctx.device.cmd_reset_query_pool(cmd, p.pool, 0, 2);
                self.ctx.device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    p.pool,
                    0,
                );
            }
        }
    }
    pub(super) fn end(&self, cmd: vk::CommandBuffer) {
        if let Some(p) = self.guard.as_ref() {
            unsafe {
                self.ctx.device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    p.pool,
                    1,
                );
            }
        }
    }
    pub(super) fn complete(mut self, duration: Duration) -> Result<()> {
        if let Some(p) = self.guard.as_mut() {
            let mut ticks = [0u64; 2];
            unsafe {
                self.ctx.device.get_query_pool_results(
                    p.pool,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64,
                )
            }
            .map_err(|e| Error::vk("vkGetQueryPoolResults compute timestamp", e))?;
            let (start_ticks, end_ticks, elapsed_ticks) =
                elapsed_ticks(ticks[0], ticks[1], p.cap.valid_bits)?;
            let elapsed_device_ns = elapsed_ticks as f64 * p.cap.period_ns;
            let host_end_ns = ns(p.epoch.elapsed());
            if !elapsed_device_ns.is_finite()
                || (host_end_ns - self.start_ns) as f64
                    >= 2f64.powi(p.cap.valid_bits as i32) * p.cap.period_ns
            {
                return Err(Error::Unsupported(
                    "ambiguous full compute timestamp wrap interval".into(),
                ));
            }
            if p.records.len() == p.capacity {
                p.records.pop_front();
                p.evicted = p.evicted.saturating_add(1);
            }
            p.records.push_back(ComputeObservation {
                capture_id: p.capture_id,
                dispatch_id: self.id,
                kernel: self.kernel,
                groups: self.groups,
                device_uuid: self.ctx.info.uuid,
                device_kind: self.ctx.info.kind,
                driver_version: self.ctx.info.driver_version,
                session_id: self.ctx.session_id,
                capability: p.cap,
                start_ticks,
                end_ticks,
                elapsed_ticks,
                elapsed_device_ns,
                host_submit_wait_ns: ns(duration),
                host_start_ns: self.start_ns,
                host_end_ns,
                start_unix_ms: p.start_unix_ms,
            });
        }
        self.done = true;
        Ok(())
    }
}
impl Drop for DispatchProbe<'_> {
    fn drop(&mut self) {
        if !self.done {
            if let Some(p) = self.guard.as_mut() {
                p.failed = p.failed.saturating_add(1);
            }
        }
    }
}
impl VulkanBackend {
    pub fn enable_compute_profile(&self, capacity: usize) -> Result<()> {
        if !(1..=65536).contains(&capacity) {
            return Err(Error::InvalidShape("compute profile capacity".into()));
        }
        let cap = self.timestamp_capability()?;
        let mut profile = self
            .ctx
            .compute_profile
            .lock()
            .map_err(|_| Error::Internal("compute profiler mutex poisoned".into()))?;
        if profile.is_some() {
            return Err(Error::Unsupported(
                "compute profiler already enabled".into(),
            ));
        }
        let capture_id = NEXT_CAPTURE
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .map_err(|_| Error::Overflow)?;
        let epoch = Instant::now();
        let start_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| Error::Internal("wall clock before epoch".into()))?
            .as_millis()
            .try_into()
            .map_err(|_| Error::Overflow)?;
        let pool = unsafe {
            self.ctx.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
        }
        .map_err(|e| Error::vk("vkCreateQueryPool compute", e))?;
        *profile = Some(Profiler {
            capture_id,
            pool,
            cap,
            records: VecDeque::with_capacity(capacity),
            capacity,
            issued: 0,
            evicted: 0,
            failed: 0,
            epoch,
            start_unix_ms,
        });
        Ok(())
    }
    /// Snapshot current bounded records. Clones share the same profiler.
    pub fn compute_profile(&self) -> Result<ComputeProfile> {
        let profile = self
            .ctx
            .compute_profile
            .lock()
            .map_err(|_| Error::Internal("compute profiler mutex poisoned".into()))?;
        let p = profile
            .as_ref()
            .ok_or_else(|| Error::Unsupported("compute profiler disabled".into()))?;
        Ok(ComputeProfile {
            capture_id: p.capture_id,
            capacity: p.capacity,
            issued: p.issued,
            evicted: p.evicted,
            failed: p.failed,
            observations: p.records.iter().cloned().collect(),
        })
    }
    pub fn disable_compute_profile(&self) -> Result<()> {
        let mut p = self
            .ctx
            .compute_profile
            .lock()
            .map_err(|_| Error::Internal("compute profiler mutex poisoned".into()))?;
        if let Some(p) = p.take() {
            p.destroy(&self.ctx);
        }
        Ok(())
    }
    pub(super) fn dispatch_probe(
        &self,
        kernel: &'static str,
        groups: [u32; 3],
    ) -> Result<DispatchProbe<'_>> {
        let mut guard = self
            .ctx
            .compute_profile
            .lock()
            .map_err(|_| Error::Internal("compute profiler mutex poisoned".into()))?;
        let (id, start_ns) = if let Some(p) = guard.as_mut() {
            p.issued = p.issued.checked_add(1).ok_or(Error::Overflow)?;
            (p.issued, ns(p.epoch.elapsed()))
        } else {
            (0, 0)
        };
        Ok(DispatchProbe {
            guard,
            ctx: &self.ctx,
            id,
            start_ns,
            kernel,
            groups,
            done: false,
        })
    }
}
