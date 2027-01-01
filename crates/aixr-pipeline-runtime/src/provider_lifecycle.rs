//! Managed provider generations and bounded nonblocking telemetry.
//! Polls never wait on GPU work or take the execution lock. Physical
//! sensors are explicitly unavailable unless separately observed.
use crate::{
    bad, ext,
    typed_provider::{CompiledPlan, Feeds, Policy, ProviderLimits, RunOutput, Session},
    Result,
};
use aixr_typed_graph as tg;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
static GENERATION: AtomicU64 = AtomicU64::new(1);
fn generation() -> Result<u64> {
    GENERATION
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .map_err(|_| bad("provider generation exhausted"))
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Observation<T> {
    Actual(T),
    Unsupported,
    Unavailable,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Provenance {
    HostRegistry,
    VulkanNativeCounters {
        uuid: [u8; 16],
        driver: u32,
        session: u64,
        software: bool,
    },
}
#[derive(Debug, Clone)]
pub struct Sample {
    pub generation: u64,
    pub unix_ns: u128,
    pub provenance: Provenance,
    pub dispatches: Observation<u64>,
    pub upload_bytes: Observation<u64>,
    pub download_bytes: Observation<u64>,
    pub submissions: Observation<u64>,
    pub utilization: Observation<u32>,
    pub temperature_milli_c: Observation<i32>,
    pub power_milli_w: Observation<u32>,
}
struct State {
    generation: u64,
    active: AtomicBool,
    session: Mutex<Option<Arc<Session>>>,
    poll: Mutex<Option<Instant>>,
    interval: Duration,
    #[cfg(feature = "vulkan")]
    gpu: Mutex<Option<aixr_vulkan::VulkanBackend>>,
}
#[derive(Clone)]
pub struct ManagedProvider(Arc<State>);
pub struct ManagedPlan {
    generation: u64,
    plan: Arc<CompiledPlan>,
}
impl ManagedProvider {
    pub fn cpu(limits: ProviderLimits, interval: Duration) -> Result<Self> {
        Self::new(
            Session::cpu(limits),
            interval,
            #[cfg(feature = "vulkan")]
            None,
        )
    }
    #[cfg(feature = "vulkan")]
    pub fn vulkan(
        limits: ProviderLimits,
        gpu: aixr_vulkan::VulkanBackend,
        interval: Duration,
    ) -> Result<Self> {
        Self::new(
            Session::with_vulkan(limits, gpu.clone()),
            interval,
            Some(gpu),
        )
    }
    fn new(
        session: Session,
        interval: Duration,
        #[cfg(feature = "vulkan")] gpu: Option<aixr_vulkan::VulkanBackend>,
    ) -> Result<Self> {
        if interval < Duration::from_millis(10) || interval > Duration::from_secs(60) {
            return Err(bad("provider telemetry interval outside bound"));
        }
        Ok(Self(Arc::new(State {
            generation: generation()?,
            active: AtomicBool::new(true),
            session: Mutex::new(Some(Arc::new(session))),
            poll: Mutex::new(None),
            interval,
            #[cfg(feature = "vulkan")]
            gpu: Mutex::new(gpu),
        })))
    }
    pub fn generation(&self) -> u64 {
        self.0.generation
    }
    pub fn release(&self) {
        self.0.active.store(false, Ordering::Release);
        // Execution only owns cloned Arc, never holds the registry lock.
        // Drop the manager's session/backing reference immediately.
        if let Ok(mut slot) = self.0.session.lock() {
            slot.take();
        }
        #[cfg(feature = "vulkan")]
        if let Ok(mut slot) = self.0.gpu.lock() {
            slot.take();
        }
    }
    fn session(&self) -> Result<Arc<Session>> {
        self.active()?;
        self.0
            .session
            .lock()
            .map_err(ext)?
            .clone()
            .ok_or_else(|| bad("provider released"))
    }
    fn active(&self) -> Result<()> {
        if self.0.active.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(bad("provider released"))
        }
    }
    pub fn compile(&self, g: &tg::Graph, policy: Policy, feeds: &Feeds) -> Result<ManagedPlan> {
        self.active()?;
        let plan = self.session()?.compile(g, policy, feeds)?;
        self.active()?;
        Ok(ManagedPlan {
            generation: self.generation(),
            plan,
        })
    }
    pub fn execute(
        &self,
        p: &ManagedPlan,
        feeds: &Feeds,
        cancel: &tg::CancellationToken,
    ) -> Result<RunOutput> {
        self.active()?;
        if p.generation != self.generation() {
            return Err(bad("foreign or stale provider plan"));
        }
        let out = self
            .session()?
            .execute(&p.plan, feeds, cancel)
            .map_err(ext)?;
        self.active()?;
        Ok(out)
    }
    pub fn poll(&self) -> Result<Option<Sample>> {
        self.active()?;
        // Nonblocking lock and monotonic interval cap. A busy/rate-limited
        // caller receives no sample, never a synthetic stale reading.
        let Ok(mut last) = self.0.poll.try_lock() else {
            return Ok(None);
        };
        let now = Instant::now();
        if last.is_some_and(|t| now.duration_since(t) < self.0.interval) {
            return Ok(None);
        }
        *last = Some(now);
        let unix_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(ext)?
            .as_nanos();
        let mut sample = Sample {
            generation: self.generation(),
            unix_ns,
            provenance: Provenance::HostRegistry,
            dispatches: Observation::Unsupported,
            upload_bytes: Observation::Unsupported,
            download_bytes: Observation::Unsupported,
            submissions: Observation::Unsupported,
            utilization: Observation::Unsupported,
            temperature_milli_c: Observation::Unsupported,
            power_milli_w: Observation::Unsupported,
        };
        #[cfg(feature = "vulkan")]
        let Ok(gpu_slot) = self.0.gpu.try_lock() else {
            return Ok(None);
        };
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &*gpu_slot {
            // stats() reads atomics only; no fence wait/queue call.
            let s = gpu.stats();
            let software = !gpu.info().kind.is_physical_gpu();
            sample.provenance = Provenance::VulkanNativeCounters {
                uuid: gpu.info().uuid,
                driver: gpu.info().driver_version,
                session: gpu.session_id(),
                software,
            };
            sample.dispatches = Observation::Actual(s.dispatches);
            sample.upload_bytes = Observation::Actual(s.tensor_upload_bytes);
            sample.download_bytes = Observation::Actual(s.download_bytes);
            sample.submissions = Observation::Actual(s.submissions);
            if !software {
                sample.utilization = Observation::Unavailable;
                sample.temperature_milli_c = Observation::Unavailable;
                sample.power_milli_w = Observation::Unavailable;
            }
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = &mut sample;
        self.active()?;
        Ok(Some(sample))
    }
}
