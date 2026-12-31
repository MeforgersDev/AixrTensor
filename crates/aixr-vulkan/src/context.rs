use crate::{
    instance::{select_index, AdapterPolicy, AdapterSelector, DeviceInfo, InstanceState},
    Error, Result,
};
use ash::{vk, Device};
use std::sync::{
    atomic::{AtomicU64, AtomicU8, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

const HEALTHY: u8 = 0;
const LOST: u8 = 1;
const UNKNOWN: u8 = 2;
// Process-local monotonically allocated identity, not a native handle.
static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);
fn allocate_session_id() -> Result<u64> {
    let mut id = NEXT_SESSION.load(Ordering::Relaxed);
    loop {
        let next = id.checked_add(1).ok_or(Error::Overflow)?;
        match NEXT_SESSION.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(id),
            Err(observed) => id = observed,
        }
    }
}

pub(crate) struct Context {
    pub(crate) session_id: u64,
    pub(crate) ledger: Arc<crate::ledger::MemoryLedger>,
    // Instance retained until device/dispatch-table destruction.
    pub(crate) instance: Option<Arc<InstanceState>>,
    pub(crate) device: Device,
    pub(crate) info: DeviceInfo,
    pub(crate) memory: vk::PhysicalDeviceMemoryProperties,
    pub(crate) queue: vk::Queue,
    command_pool: vk::CommandPool,
    queue_lock: Mutex<()>,
    health: AtomicU8,
}
impl Context {
    pub(crate) fn new(
        selector: AdapterSelector,
        policy: AdapterPolicy,
        budget: crate::MemoryBudget,
    ) -> Result<Arc<Self>> {
        let session_id = allocate_session_id()?;
        let instance = InstanceState::new()?;
        let devices = instance.enumerate()?;
        let infos: Vec<_> = devices
            .iter()
            .enumerate()
            .map(|(index, &physical)| instance.info(index, physical))
            .collect();
        let index = select_index(selector, &infos)?;
        let physical = devices[index];
        let info = infos
            .into_iter()
            .nth(index)
            .ok_or_else(|| Error::Internal("selected device missing".into()))?;
        if policy == AdapterPolicy::PhysicalGpuOnly && !info.kind.is_physical_gpu() {
            return Err(Error::DeviceKindMismatch(format!(
                "{} ({:?})",
                info.name, info.kind
            )));
        }
        if info.api_version < vk::API_VERSION_1_1 {
            return Err(Error::Unsupported(format!(
                "{} does not support Vulkan 1.1",
                info.name
            )));
        }
        if info.max_compute_work_group_invocations < 64
            || info.max_compute_work_group_size[0] < 64
            || info.max_compute_work_group_size[1] < 8
            || info.max_compute_shared_memory_size < 1280
        {
            return Err(Error::Unsupported(
                "minimum compute workgroup size/shared memory not met".into(),
            ));
        }
        let family = info
            .compute_queue_family
            .ok_or_else(|| Error::Unsupported("no compute queue".into()))?;
        let memory = unsafe {
            instance
                .instance
                .get_physical_device_memory_properties(physical)
        };
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let create_info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        let device = unsafe {
            instance
                .instance
                .create_device(physical, &create_info, None)
        }
        .map_err(|e| Error::vk("vkCreateDevice", e))?;
        let queue = unsafe { device.get_device_queue(family, 0) };
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let command_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(err) => {
                unsafe { device.destroy_device(None) };
                return Err(Error::vk("vkCreateCommandPool", err));
            }
        };
        let ledger = crate::ledger::MemoryLedger::new(budget, info.max_memory_allocation_count);
        Ok(Arc::new(Self {
            session_id,
            ledger,
            instance: Some(instance),
            device,
            info,
            memory,
            queue,
            command_pool,
            queue_lock: Mutex::new(()),
            health: AtomicU8::new(HEALTHY),
        }))
    }
    pub(crate) fn check_health(&self) -> Result<()> {
        if self.health.load(Ordering::Acquire) == HEALTHY {
            Ok(())
        } else {
            Err(Error::UnusableDevice)
        }
    }
    // If waiting for submitted work failed and completion couldn't be established,
    // destruction/reuse of referenced native resources would be unsound. Leak
    // them instead (extraordinary driver-error path); reject all new submissions.
    pub(crate) fn may_destroy(&self) -> bool {
        self.health.load(Ordering::Acquire) != UNKNOWN
    }
    fn recover_submit_failure(&self, err: vk::Result) {
        if err == vk::Result::ERROR_DEVICE_LOST {
            self.health.store(LOST, Ordering::Release);
            return;
        }
        match unsafe { self.device.device_wait_idle() } {
            Ok(()) => {}
            Err(e) if e == vk::Result::ERROR_DEVICE_LOST => {
                self.health.store(LOST, Ordering::Release)
            }
            Err(_) => self.health.store(UNKNOWN, Ordering::Release),
        }
    }

    /// Record then synchronously submit one command buffer. Queue/pool access is
    /// externally synchronized by a mutex. Callers retain all referenced buffers
    /// and descriptor objects until the completion fence returns.
    pub(crate) fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<Duration> {
        self.check_health()?;
        let _lock = self
            .queue_lock
            .lock()
            .map_err(|_| Error::Internal("queue mutex poisoned".into()))?;
        self.check_health()?;
        let commands = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| Error::vk("vkAllocateCommandBuffers", e))?;
        let command = *commands
            .first()
            .ok_or_else(|| Error::Internal("empty command allocation".into()))?;
        let mut resources = SubmissionResources {
            ctx: self,
            command,
            fence: vk::Fence::null(),
        };
        unsafe {
            self.device.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }
        .map_err(|e| Error::vk("vkBeginCommandBuffer", e))?;
        record(command);
        unsafe { self.device.end_command_buffer(command) }
            .map_err(|e| Error::vk("vkEndCommandBuffer", e))?;
        resources.fence = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|e| Error::vk("vkCreateFence", e))?;
        let command_buffers = [command];
        let submit = [vk::SubmitInfo::default().command_buffers(&command_buffers)];
        let begin = Instant::now();
        if let Err(err) = unsafe {
            self.device
                .queue_submit(self.queue, &submit, resources.fence)
        } {
            self.recover_submit_failure(err);
            return Err(Error::vk("vkQueueSubmit", err));
        }
        if let Err(err) = unsafe {
            self.device
                .wait_for_fences(&[resources.fence], true, u64::MAX)
        } {
            self.recover_submit_failure(err);
            return Err(Error::vk("vkWaitForFences", err));
        }
        Ok(begin.elapsed())
    }
}
struct SubmissionResources<'a> {
    ctx: &'a Context,
    command: vk::CommandBuffer,
    fence: vk::Fence,
}
impl Drop for SubmissionResources<'_> {
    fn drop(&mut self) {
        if self.ctx.may_destroy() {
            unsafe {
                if self.fence != vk::Fence::null() {
                    self.ctx.device.destroy_fence(self.fence, None);
                }
                self.ctx
                    .device
                    .free_command_buffers(self.ctx.command_pool, &[self.command]);
            }
        }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        if !self.may_destroy() {
            // Keep the loader and instance alive along with the abandoned device
            // resources. This is preferable to freeing possibly in-flight memory.
            if let Some(instance) = self.instance.take() {
                std::mem::forget(instance);
            }
            return;
        }
        unsafe {
            // Every successful submission awaited its fence. Device-lost is
            // already terminal, and in that case destruction is still possible.
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
        }
    }
}
