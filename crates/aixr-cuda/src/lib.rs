// SPDX-License-Identifier: AGPL-3.0-only
//! Explicit, synchronous, contiguous F32 CUDA Driver API backend.
//! No GPU work is emulated on CPU. Driver, device and module failures are
//! returned as errors; native device qualification is separate from builds.
mod driver;
use driver::{check, Context, DevicePtr, Driver, Function, Module};
use std::{cell::Cell, ffi::c_void, fmt, ptr, rc::Rc};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    DriverUnavailable(String),
    MissingSymbol(&'static str),
    Driver {
        operation: &'static str,
        status: i32,
    },
    Unsupported(&'static str),
    Invalid(&'static str),
    Overflow,
    Limit(&'static str),
    ForeignBuffer,
    ContextPoisoned,
    HostAllocation,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DriverUnavailable(s) => write!(f, "CUDA driver unavailable: {s}"),
            Self::MissingSymbol(s) => write!(f, "CUDA driver missing {s}"),
            Self::Driver { operation, status } => {
                write!(f, "CUDA {operation} failed (CUresult {status})")
            }
            Self::Unsupported(s) | Self::Invalid(s) | Self::Limit(s) => f.write_str(s),
            Self::Overflow => f.write_str("CUDA shape or byte count overflow"),
            Self::ForeignBuffer => f.write_str("buffer belongs to another CUDA context"),
            Self::ContextPoisoned => {
                f.write_str("CUDA context unusable after failed context restoration")
            }
            Self::HostAllocation => f.write_str("unable to allocate host result"),
        }
    }
}
impl std::error::Error for Error {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub driver_version: i32,
    pub total_memory_bytes: usize,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub max_threads_per_block: u32,
    pub max_block_x: u32,
    pub max_grid_x: u32,
}

/// Enumerate actual NVIDIA devices using the installed driver, without
/// creating contexts or dispatching work. Missing driver is an error.
pub fn discover() -> Result<Vec<DeviceInfo>> {
    let driver = Driver::load()?;
    let mut count = 0;
    check("cuDeviceGetCount", unsafe { (driver.count)(&mut count) })?;
    if !(0..=65536).contains(&count) {
        return Err(Error::Invalid("invalid CUDA device count"));
    }
    (0..count)
        .map(|i| driver.device_info(i).map(|(_, info)| info))
        .collect()
}

/// User-controlled allocation budget. Driver/JIT/internal overhead is not
/// covered; this limit accounts only for live user F32 device buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_device_bytes: usize,
    pub max_buffer_elements: usize,
    /// Reject obviously excessive matrix products before dispatch.
    pub max_matmul_terms: u128,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_device_bytes: 256 * 1024 * 1024,
            max_buffer_elements: 32 * 1024 * 1024,
            max_matmul_terms: 1_000_000_000,
        }
    }
}

struct ContextState {
    driver: Driver,
    raw: Context,
    ordinal: i32,
    poisoned: Cell<bool>,
    live: Cell<usize>,
    dispatches: Cell<u64>,
    limits: Limits,
}
impl ContextState {
    // Current context is thread-local. Session and Buffer hold Rc and are
    // intentionally !Send/!Sync. Push/pop preserves other callers' contexts.
    fn with_current<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if self.poisoned.get() {
            return Err(Error::ContextPoisoned);
        }
        check("cuCtxPushCurrent_v2", unsafe {
            (self.driver.push)(self.raw)
        })?;
        let guard = Current {
            state: self,
            active: true,
        };
        let result = f();
        guard.finish()?;
        result
    }
}
impl Drop for ContextState {
    fn drop(&mut self) {
        // All owned buffers are dropped before the Rc's final release. The
        // CUDA context destroys any allocations/modules whose cleanup failed.
        // No raw context handle escapes into safe callers.
        unsafe {
            (self.driver.destroy)(self.raw);
        }
    }
}
struct Current<'a> {
    state: &'a ContextState,
    active: bool,
}
impl Current<'_> {
    fn restore(&mut self) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        self.active = false;
        let mut popped = ptr::null_mut();
        let status = unsafe { (self.state.driver.pop)(&mut popped) };
        if status != 0 || popped != self.state.raw {
            self.state.poisoned.set(true);
            if status != 0 {
                return check("cuCtxPopCurrent_v2", status);
            }
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    fn finish(mut self) -> Result<()> {
        self.restore()
    }
}
impl Drop for Current<'_> {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

/// An owning, context-local contiguous F32 device allocation. No host
/// storage, mutable raw pointer or implicit host fallback is exposed.
pub struct Buffer {
    owner: Rc<ContextState>,
    pointer: DevicePtr,
    len: usize,
    bytes: usize,
}
impl Buffer {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    /// CUDA device ordinal reported by the owning context.
    pub fn device_ordinal(&self) -> i32 {
        self.owner.ordinal
    }
    /// Compare ownership without revealing or trusting a caller-supplied ID.
    pub fn same_context(&self, other: &Buffer) -> bool {
        Rc::ptr_eq(&self.owner, &other.owner)
    }
    /// Borrow the actual CUDA device pointer. Zero-length allocations
    /// return zero. Never interpret this address as host memory.
    ///
    /// # Safety
    /// Caller must retain this Buffer until all external work completes,
    /// obey CUDA context/stream ordering and read-only ownership, and must
    /// not free, write to, or retain this address past the buffer lifetime.
    pub unsafe fn device_address(&self) -> u64 {
        self.pointer
    }
}
impl fmt::Debug for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaBuffer")
            .field("elements", &self.len)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let state = &self.owner;
            let result = state.with_current(|| {
                check("cuMemFree_v2", unsafe { (state.driver.free)(self.pointer) })
            });
            if result.is_ok() {
                state.live.set(state.live.get() - self.bytes);
            } else {
                // Keep the allocation charged if cleanup cannot be proven.
                state.poisoned.set(true);
            }
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binary {
    Add = 0,
    Mul = 1,
    Sub = 2,
}

/// Contiguous [B,H,T,D] query and [B,Hkv,T,D] key/value geometry.
/// Adjacent Q head groups share each KV head; V depth may differ from Q/K.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionShape {
    pub batch: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub query_rows: usize,
    pub key_rows: usize,
    pub key_width: usize,
    pub value_width: usize,
}
#[derive(Debug, Clone, Copy)]
pub struct AttentionOptions {
    pub causal: bool,
    pub query_start: u64,
    pub key_start: u64,
    pub scale: Option<f32>,
    /// Bounds actual repeated work of the direct reference kernel.
    pub max_work_terms: u128,
}
impl Default for AttentionOptions {
    fn default() -> Self {
        Self {
            causal: false,
            query_start: 0,
            key_start: 0,
            scale: None,
            max_work_terms: 1_000_000_000,
        }
    }
}
impl AttentionShape {
    fn lengths(self, options: AttentionOptions) -> Result<(usize, usize, usize, usize, f32)> {
        if self.query_heads == 0
            || self.kv_heads == 0
            || self.key_width == 0
            || self.value_width == 0
            || !self.query_heads.is_multiple_of(self.kv_heads)
        {
            return Err(Error::Invalid("invalid CUDA grouped attention geometry"));
        }
        let product = |dims: &[usize]| -> Result<usize> {
            if dims.contains(&0) {
                return Ok(0);
            }
            dims.iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b).ok_or(Error::Overflow))
        };
        let q = product(&[
            self.batch,
            self.query_heads,
            self.query_rows,
            self.key_width,
        ])?;
        let k = product(&[self.batch, self.kv_heads, self.key_rows, self.key_width])?;
        let v = product(&[self.batch, self.kv_heads, self.key_rows, self.value_width])?;
        let out = product(&[
            self.batch,
            self.query_heads,
            self.query_rows,
            self.value_width,
        ])?;
        // Check absolute position arithmetic before dispatch.
        if self.query_rows > 0 {
            options
                .query_start
                .checked_add(self.query_rows as u64 - 1)
                .ok_or(Error::Overflow)?;
        }
        if self.key_rows > 0 {
            options
                .key_start
                .checked_add(self.key_rows as u64 - 1)
                .ok_or(Error::Overflow)?;
        }
        let scale = options.scale.unwrap_or(1. / (self.key_width as f32).sqrt());
        if !scale.is_finite() || scale < 0. || (scale != 0. && !scale.is_normal()) {
            return Err(Error::Invalid(
                "CUDA attention scale must be nonnegative normal finite or zero",
            ));
        }
        let terms = (out as u128)
            .checked_mul(self.key_rows as u128)
            .and_then(|x| x.checked_mul(self.key_width as u128 + 1))
            .ok_or(Error::Overflow)?;
        if terms > options.max_work_terms {
            return Err(Error::Limit("CUDA attention work budget exceeded"));
        }
        Ok((q, k, v, out, scale))
    }
}

/// Explicit backward scratch budget alongside attention geometry/mask policy.
#[derive(Debug, Clone, Copy)]
pub struct AttentionBackwardOptions {
    pub attention: AttentionOptions,
    pub max_scratch_bytes: usize,
}
impl Default for AttentionBackwardOptions {
    fn default() -> Self {
        Self {
            attention: AttentionOptions::default(),
            max_scratch_bytes: 64 * 1024 * 1024,
        }
    }
}

/// CUDA backward requires finite operands and finite representable
/// intermediate results. It validates this on-device with a 4-byte flag.
#[derive(Debug)]
pub struct AttentionGradients {
    pub dq: Buffer,
    pub dk: Buffer,
    pub dv: Buffer,
    /// Peak explicit summary+validation payload, excluding outputs.
    pub scratch_bytes: usize,
    /// Conservative repeated-work upper bound, not measured operations.
    pub work_terms: u128,
}
struct BackwardGeometry {
    q: usize,
    k: usize,
    v: usize,
    out: usize,
    rows: usize,
    summary: usize,
    scratch_bytes: usize,
    work_terms: u128,
    scale: f32,
}
impl AttentionShape {
    fn backward_geometry(
        self,
        options: AttentionOptions,
        max_scratch_bytes: usize,
    ) -> Result<BackwardGeometry> {
        let (q, k, v, out, scale) = self.lengths(AttentionOptions {
            max_work_terms: u128::MAX,
            ..options
        })?;
        let rows = q / self.key_width;
        let summary = rows.checked_mul(3).ok_or(Error::Overflow)?;
        let scratch_bytes = bytes(summary)?.checked_add(4).ok_or(Error::Overflow)?;
        if scratch_bytes > max_scratch_bytes {
            return Err(Error::Limit(
                "CUDA attention backward scratch budget exceeded",
            ));
        }
        let term = |a: u128, b: u128, c: u128| {
            a.checked_mul(b)
                .and_then(|x| x.checked_mul(c))
                .ok_or(Error::Overflow)
        };
        let group = self.query_heads / self.kv_heads;
        // Per KV lane, loop all group query rows, even for masked positions.
        let associated = (group as u128)
            .checked_mul(self.query_rows as u128)
            .ok_or(Error::Overflow)?;
        let d = self.key_width as u128;
        let dv = self.value_width as u128;
        // Include a conservative per-pair scalar overhead and deterministic
        // finite-scan lanes; no score tensor or per-pair scratch.
        let pair_cost = d + dv + 32;
        let terms = [
            term(rows as u128, self.key_rows as u128, pair_cost)?,
            term(q as u128, self.key_rows as u128, pair_cost)?,
            term(k as u128, associated, pair_cost)?,
            term(v as u128, associated, d + 32)?,
            q as u128
                + k as u128
                + v as u128
                + out as u128
                + summary as u128
                + q as u128
                + k as u128
                + v as u128,
        ];
        let work_terms = terms
            .into_iter()
            .try_fold(0u128, |a, b| a.checked_add(b).ok_or(Error::Overflow))?;
        if work_terms > options.max_work_terms {
            return Err(Error::Limit("CUDA attention backward work budget exceeded"));
        }
        Ok(BackwardGeometry {
            q,
            k,
            v,
            out,
            rows,
            summary,
            scratch_bytes,
            work_terms,
            scale,
        })
    }
}

pub struct Session {
    owner: Rc<ContextState>,
    info: DeviceInfo,
    _module: Module,
    binary: Function,
    matmul: Function,
    attention: Function,
    finite: Function,
    summary: Function,
    gradient: Function,
    block: u32,
}

fn bytes(elements: usize) -> Result<usize> {
    elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or(Error::Overflow)
}
fn grid(elements: usize, block: u32, max_grid: u32) -> Result<u32> {
    if block == 0 {
        return Err(Error::Invalid("zero CUDA block size"));
    }
    let blocks = elements.div_ceil(block as usize);
    let blocks = u32::try_from(blocks).map_err(|_| Error::Limit("CUDA grid exceeds u32"))?;
    if blocks > max_grid {
        return Err(Error::Limit("CUDA grid exceeds device limit"));
    }
    Ok(blocks)
}

impl Session {
    /// Create a private CUDA context and JIT load the embedded native PTX.
    /// A successful construction proves actual driver acceptance of the
    /// module for this device, not numerical conformance/performance.
    pub fn new(ordinal: i32, limits: Limits) -> Result<Self> {
        if ordinal < 0 {
            return Err(Error::Invalid("negative CUDA device ordinal"));
        }
        let driver = Driver::load()?;
        let (device, info) = driver.device_info(ordinal)?;
        if info.compute_major < 5 {
            return Err(Error::Unsupported(
                "CUDA backend requires compute capability >= 5.0",
            ));
        }
        let block = 256.min(info.max_threads_per_block).min(info.max_block_x);
        if block == 0 || info.max_grid_x == 0 {
            return Err(Error::Invalid("CUDA device reports unusable launch limits"));
        }
        let mut raw = ptr::null_mut();
        check("cuCtxCreate_v2", unsafe {
            (driver.create)(&mut raw, 0, device)
        })?;
        if raw.is_null() {
            return Err(Error::Invalid("driver returned null context"));
        }
        // cuCtxCreate leaves the new context current. Restore immediately.
        let mut popped = ptr::null_mut();
        let status = unsafe { (driver.pop)(&mut popped) };
        if status != 0 || popped != raw {
            unsafe {
                (driver.destroy)(raw);
            }
            if status != 0 {
                return Err(Error::Driver {
                    operation: "cuCtxPopCurrent_v2",
                    status,
                });
            }
            return Err(Error::ContextPoisoned);
        }
        let owner = Rc::new(ContextState {
            driver,
            raw,
            ordinal,
            poisoned: Cell::new(false),
            live: Cell::new(0),
            dispatches: Cell::new(0),
            limits,
        });
        let kernels = owner.with_current(|| owner.driver.load_kernel_module())?;
        Ok(Self {
            owner,
            info,
            _module: kernels.module,
            binary: kernels.binary,
            matmul: kernels.matmul,
            attention: kernels.attention,
            finite: kernels.finite,
            summary: kernels.summary,
            gradient: kernels.gradient,
            block,
        })
    }
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }
    pub fn live_device_bytes(&self) -> usize {
        self.owner.live.get()
    }
    pub fn dispatches(&self) -> u64 {
        self.owner.dispatches.get()
    }
    pub fn is_poisoned(&self) -> bool {
        self.owner.poisoned.get()
    }

    fn owns(&self, b: &Buffer) -> Result<()> {
        if !Rc::ptr_eq(&self.owner, &b.owner) {
            return Err(Error::ForeignBuffer);
        }
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }

    /// Reject buffers that do not belong to this live context.
    pub fn check_buffer(&self, b: &Buffer) -> Result<()> {
        self.owns(b)
    }

    /// Wait for all work in this context, preserving the previous thread
    /// context. An error poisons the session rather than claiming completion.
    pub fn synchronize(&self) -> Result<()> {
        let result = self.owner.with_current(|| {
            check("cuCtxSynchronize", unsafe {
                (self.owner.driver.synchronize)()
            })
        });
        if result.is_err() {
            self.owner.poisoned.set(true);
        }
        result
    }

    /// Synchronize all context work, then expose the checked buffer's
    /// device address for explicitly unsafe external interoperability.
    ///
    /// # Safety
    /// Caller must obey the read-only ownership/lifetime contract of
    /// Buffer::device_address. Synchronization covers only work issued
    /// before this call, not future external work.
    pub unsafe fn synchronized_device_address(&self, b: &Buffer) -> Result<u64> {
        self.owns(b)?;
        self.synchronize()?;
        Ok(unsafe { b.device_address() })
    }

    fn device_copy(&self, dst: DevicePtr, src: DevicePtr, bytes: usize) -> Result<()> {
        let result = self.owner.with_current(|| {
            check("cuMemcpyDtoD_v2", unsafe {
                (self.owner.driver.copy_device)(dst, src, bytes)
            })?;
            check("cuCtxSynchronize", unsafe {
                (self.owner.driver.synchronize)()
            })
        });
        if result.is_err() {
            self.owner.poisoned.set(true);
        }
        result
    }

    /// Checked native copy into a fresh owning allocation in this context.
    pub fn copy_buffer(&self, src: &Buffer) -> Result<Buffer> {
        self.owns(src)?;
        let dst = self.allocate(src.len)?;
        if dst.bytes > 0 {
            self.device_copy(dst.pointer, src.pointer, src.bytes)?;
        }
        Ok(dst)
    }

    /// Copy a foreign, already-completed CUDA device allocation into an
    /// owning local buffer. The driver itself confirms memory context and
    /// byte range, rejecting foreign contexts and non-linear allocations.
    ///
    /// # Safety
    /// Producer must supply the actual CUDA pointer (not a host or Vulkan
    /// handle), have completed its writes before this call, and retain a
    /// live, immutable, driver-accessible F32 allocation until return. The
    /// caller must not pass forged/freed addresses, or permit concurrent
    /// mutation. Driver checks are necessary but cannot prove producer
    /// lifetime or stream completion. This is a device copy, not zero-copy.
    pub unsafe fn copy_from_foreign_synchronized(
        &self,
        address: u64,
        len: usize,
    ) -> Result<Buffer> {
        if len == 0 {
            return self.allocate(0);
        }
        if address == 0 || !address.is_multiple_of(4) {
            return Err(Error::Invalid("invalid foreign F32 CUDA address"));
        }
        let count_bytes = bytes(len)?;
        // Driver queries use the exact selected context.
        self.owner.with_current(|| {
            let mut actual_context: Context = ptr::null_mut();
            // CU_POINTER_ATTRIBUTE_CONTEXT=1.
            check("cuPointerGetAttribute", unsafe {
                (self.owner.driver.pointer_attr)(
                    ptr::from_mut(&mut actual_context).cast(),
                    1,
                    address,
                )
            })?;
            if actual_context != self.owner.raw {
                return Err(Error::ForeignBuffer);
            }
            let mut memory_type = 0u32;
            check("cuPointerGetAttribute", unsafe {
                (self.owner.driver.pointer_attr)(ptr::from_mut(&mut memory_type).cast(), 2, address)
            })?;
            if memory_type != 2 {
                return Err(Error::Invalid("foreign pointer is not CUDA device memory"));
            }
            let (mut base, mut extent) = (0u64, 0usize);
            check("cuMemGetAddressRange_v2", unsafe {
                (self.owner.driver.address_range)(&mut base, &mut extent, address)
            })?;
            let offset = usize::try_from(address.checked_sub(base).ok_or(Error::Overflow)?)
                .map_err(|_| Error::Overflow)?;
            if offset.checked_add(count_bytes).ok_or(Error::Overflow)? > extent {
                return Err(Error::Invalid("foreign CUDA range exceeds allocation"));
            }
            Ok(())
        })?;
        let dst = self.allocate(len)?;
        self.device_copy(dst.pointer, address, count_bytes)?;
        Ok(dst)
    }
    fn allocate(&self, len: usize) -> Result<Buffer> {
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if len > self.owner.limits.max_buffer_elements {
            return Err(Error::Limit("CUDA element budget exceeded"));
        }
        let bytes = bytes(len)?;
        let new_live = self
            .live_device_bytes()
            .checked_add(bytes)
            .ok_or(Error::Overflow)?;
        if new_live > self.owner.limits.max_device_bytes {
            return Err(Error::Limit("CUDA device byte budget exceeded"));
        }
        let mut pointer = 0;
        if bytes != 0 {
            self.owner.with_current(|| {
                check("cuMemAlloc_v2", unsafe {
                    (self.owner.driver.alloc)(&mut pointer, bytes)
                })?;
                self.owner.live.set(new_live);
                Ok(())
            })?;
            if pointer == 0 {
                self.owner.poisoned.set(true);
                return Err(Error::Invalid("driver returned null allocation"));
            }
        }
        Ok(Buffer {
            owner: self.owner.clone(),
            pointer,
            len,
            bytes,
        })
    }
    /// Explicit, synchronous host-to-device copy.
    pub fn upload(&self, values: &[f32]) -> Result<Buffer> {
        let b = self.allocate(values.len())?;
        if b.bytes > 0 {
            self.owner.with_current(|| {
                check("cuMemcpyHtoD_v2", unsafe {
                    (self.owner.driver.upload)(b.pointer, values.as_ptr().cast(), b.bytes)
                })
            })?;
        }
        Ok(b)
    }
    /// Explicit synchronous device-to-host copy (no automatic staging).
    pub fn download(&self, b: &Buffer) -> Result<Vec<f32>> {
        self.owns(b)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(b.len)
            .map_err(|_| Error::HostAllocation)?;
        values.resize(b.len, 0.0);
        if b.bytes > 0 {
            self.owner.with_current(|| {
                check("cuMemcpyDtoH_v2", unsafe {
                    (self.owner.driver.download)(values.as_mut_ptr().cast(), b.pointer, b.bytes)
                })
            })?;
        }
        Ok(values)
    }

    fn launch(&self, function: Function, groups: u32, args: &mut [*mut c_void]) -> Result<()> {
        if groups == 0 {
            return Ok(());
        }
        let sequence = self.dispatches().checked_add(1).ok_or(Error::Overflow)?;
        let result = self.owner.with_current(|| {
            // SAFETY: each argument pointer refers to a live primitive in
            // the calling method, in the exact PTX signature order. Device
            // allocation bounds and all geometry are checked prior to call.
            check("cuLaunchKernel", unsafe {
                (self.owner.driver.launch)(
                    function,
                    groups,
                    1,
                    1,
                    self.block,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            })?;
            self.owner.dispatches.set(sequence);
            check("cuCtxSynchronize", unsafe {
                (self.owner.driver.synchronize)()
            })
        });
        if result.is_err() {
            // Sticky launch/execution errors may invalidate CUDA context.
            self.owner.poisoned.set(true);
        }
        result
    }
    /// Contiguous equal-length F32 binary operation. Real resident device
    /// dispatch followed by synchronization; output reaches caller only
    /// if the kernel completed successfully.
    pub fn binary(&self, a: &Buffer, b: &Buffer, op: Binary) -> Result<Buffer> {
        self.owns(a)?;
        self.owns(b)?;
        if a.len != b.len {
            return Err(Error::Invalid("CUDA binary lengths differ"));
        }
        let groups = grid(a.len, self.block, self.info.max_grid_x)?;
        let out = self.allocate(a.len)?;
        let (mut ap, mut bp, mut cp, mut n, mut opcode) =
            (a.pointer, b.pointer, out.pointer, a.len as u64, op as u32);
        let mut args = [
            arg(&mut ap),
            arg(&mut bp),
            arg(&mut cp),
            arg(&mut n),
            arg(&mut opcode),
        ];
        self.launch(self.binary, groups, &mut args)?;
        Ok(out)
    }
    /// Direct rank-two F32 row-major GEMM. A=[m,k], B=[k,n], C=[m,n].
    /// Each thread computes one output in strict increasing K order; this
    /// is a correctness baseline, not a tensor-core or cuBLAS speed claim.
    pub fn matmul(&self, a: &Buffer, b: &Buffer, m: usize, k: usize, n: usize) -> Result<Buffer> {
        self.owns(a)?;
        self.owns(b)?;
        if m.checked_mul(k).ok_or(Error::Overflow)? != a.len
            || k.checked_mul(n).ok_or(Error::Overflow)? != b.len
        {
            return Err(Error::Invalid("CUDA matmul input shape mismatch"));
        }
        let count = m.checked_mul(n).ok_or(Error::Overflow)?;
        let terms = (count as u128)
            .checked_mul(k as u128)
            .ok_or(Error::Overflow)?;
        if terms > self.owner.limits.max_matmul_terms {
            return Err(Error::Limit("CUDA matmul work budget exceeded"));
        }
        let groups = grid(count, self.block, self.info.max_grid_x)?;
        let out = self.allocate(count)?;
        let (mut ap, mut bp, mut cp, mut m, mut k, mut n) = (
            a.pointer,
            b.pointer,
            out.pointer,
            m as u64,
            k as u64,
            n as u64,
        );
        let mut args = [
            arg(&mut ap),
            arg(&mut bp),
            arg(&mut cp),
            arg(&mut m),
            arg(&mut k),
            arg(&mut n),
        ];
        self.launch(self.matmul, groups, &mut args)?;
        Ok(out)
    }
    /// Real resident F32 streaming softmax attention; no score matrix,
    /// no replicated KV or CPU fallback. One thread per output value
    /// recomputes scores along K (correctness-first, not FlashAttention).
    /// Supports GQA/MQA and absolute-position causal masking. Approximate
    /// exp2 uses stable max rescaling; all masked returns +0. NaN scores
    /// propagate; positive infinities share weight; all -Inf gives NaN.
    pub fn scaled_dot_product_attention(
        &self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        shape: AttentionShape,
        options: AttentionOptions,
    ) -> Result<Buffer> {
        self.owns(q)?;
        self.owns(k)?;
        self.owns(v)?;
        let (ql, kl, vl, count, scale) = shape.lengths(options)?;
        if (q.len, k.len, v.len) != (ql, kl, vl) {
            return Err(Error::Invalid("CUDA attention buffer length mismatch"));
        }
        let groups = grid(count, self.block, self.info.max_grid_x)?;
        let out = self.allocate(count)?;
        let (mut qp, mut kp, mut vp, mut op) = (q.pointer, k.pointer, v.pointer, out.pointer);
        let (mut count, mut qh, mut kh, mut qs, mut ks, mut d, mut dv) = (
            count as u64,
            shape.query_heads as u64,
            shape.kv_heads as u64,
            shape.query_rows as u64,
            shape.key_rows as u64,
            shape.key_width as u64,
            shape.value_width as u64,
        );
        let (mut causal, mut qstart, mut kstart, mut scale) = (
            u32::from(options.causal),
            options.query_start,
            options.key_start,
            scale,
        );
        let mut args = [
            arg(&mut qp),
            arg(&mut kp),
            arg(&mut vp),
            arg(&mut op),
            arg(&mut count),
            arg(&mut qh),
            arg(&mut kh),
            arg(&mut qs),
            arg(&mut ks),
            arg(&mut d),
            arg(&mut dv),
            arg(&mut causal),
            arg(&mut qstart),
            arg(&mut kstart),
            arg(&mut scale),
        ];
        self.launch(self.attention, groups, &mut args)?;
        Ok(out)
    }
    fn validate_finite(&self, buffers: &[&Buffer], flag: &Buffer) -> Result<()> {
        self.owns(flag)?;
        for b in buffers {
            self.owns(b)?;
            let groups = grid(b.len, self.block, self.info.max_grid_x)?;
            let (mut p, mut count, mut f) = (b.pointer, b.len as u64, flag.pointer);
            let mut args = [arg(&mut p), arg(&mut count), arg(&mut f)];
            self.launch(self.finite, groups, &mut args)?;
        }
        let bits = self.download(flag)?[0].to_bits();
        if bits != 0 {
            return Err(Error::Invalid(
                "CUDA attention backward requires finite operands and intermediate results",
            ));
        }
        Ok(())
    }

    /// Resident analytic SDPA backward for finite F32 full/absolute causal
    /// grouped attention. Uses 3 floats of summary per Q row plus a single
    /// uint32 validation flag. No Q×K buffer, no atomic floating gradients.
    /// Each scalar gradient has a fixed serial summation order.
    /// Only the validation flag is read back to the host. Nonfinite inputs,
    /// score/dO·V overflow or nonfinite gradient results reject the call;
    /// approximate exp2 is the same as forward. All-masked rows contribute
    /// zero. This is the analytic real-softmax derivative, not a derivative
    /// of approximation/rounding error or a FlashAttention performance claim.
    pub fn scaled_dot_product_attention_backward(
        &self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        grad_output: &Buffer,
        shape: AttentionShape,
        options: AttentionBackwardOptions,
    ) -> Result<AttentionGradients> {
        let max_scratch_bytes = options.max_scratch_bytes;
        let options = options.attention;
        self.owns(q)?;
        self.owns(k)?;
        self.owns(v)?;
        self.owns(grad_output)?;
        let geom = shape.backward_geometry(options, max_scratch_bytes)?;
        if (q.len, k.len, v.len, grad_output.len) != (geom.q, geom.k, geom.v, geom.out) {
            return Err(Error::Invalid(
                "CUDA attention backward input lengths differ",
            ));
        }
        for len in [geom.q, geom.k, geom.v, geom.out, geom.rows, geom.summary, 1] {
            grid(len, self.block, self.info.max_grid_x)?;
            if len > self.owner.limits.max_buffer_elements {
                return Err(Error::Limit(
                    "CUDA attention backward buffer elements exceed budget",
                ));
            }
        }
        let new_bytes = [geom.q, geom.k, geom.v, geom.summary, 1]
            .into_iter()
            .try_fold(self.live_device_bytes(), |n, len| {
                n.checked_add(bytes(len)?).ok_or(Error::Overflow)
            })?;
        if new_bytes > self.owner.limits.max_device_bytes {
            return Err(Error::Limit(
                "CUDA attention backward device budget exceeded",
            ));
        }
        let summary = self.allocate(geom.summary)?;
        let dq = self.allocate(geom.q)?;
        let dk = self.allocate(geom.k)?;
        let dv_out = self.allocate(geom.v)?;
        // The device kernel atomically ORs integer flag bits; host sees
        // the exact raw four-byte flag after explicit synchronous copy.
        let flag = self.upload(&[0.0])?;
        self.validate_finite(&[q, k, v, grad_output], &flag)?;
        let (mut qp, mut kp, mut vp, mut go, mut sp) = (
            q.pointer,
            k.pointer,
            v.pointer,
            grad_output.pointer,
            summary.pointer,
        );
        let (mut qh, mut kh, mut ql, mut kl, mut d, mut dv) = (
            shape.query_heads as u64,
            shape.kv_heads as u64,
            shape.query_rows as u64,
            shape.key_rows as u64,
            shape.key_width as u64,
            shape.value_width as u64,
        );
        let (mut causal, mut qstart, mut kstart, mut scale) = (
            u32::from(options.causal),
            options.query_start,
            options.key_start,
            geom.scale,
        );
        let mut rows = geom.rows as u64;
        let mut args = [
            arg(&mut qp),
            arg(&mut kp),
            arg(&mut vp),
            arg(&mut go),
            arg(&mut sp),
            arg(&mut rows),
            arg(&mut qh),
            arg(&mut kh),
            arg(&mut ql),
            arg(&mut kl),
            arg(&mut d),
            arg(&mut dv),
            arg(&mut causal),
            arg(&mut qstart),
            arg(&mut kstart),
            arg(&mut scale),
        ];
        self.launch(
            self.summary,
            grid(geom.rows, self.block, self.info.max_grid_x)?,
            &mut args,
        )?;
        self.validate_finite(&[&summary], &flag)?;
        for (mode, out) in [(0u32, &dq), (1, &dk), (2, &dv_out)] {
            let (mut gp, mut count, mut mode) = (out.pointer, out.len as u64, mode);
            let mut args = [
                arg(&mut qp),
                arg(&mut kp),
                arg(&mut vp),
                arg(&mut go),
                arg(&mut sp),
                arg(&mut gp),
                arg(&mut count),
                arg(&mut qh),
                arg(&mut kh),
                arg(&mut ql),
                arg(&mut kl),
                arg(&mut d),
                arg(&mut dv),
                arg(&mut causal),
                arg(&mut qstart),
                arg(&mut kstart),
                arg(&mut scale),
                arg(&mut mode),
            ];
            self.launch(
                self.gradient,
                grid(out.len, self.block, self.info.max_grid_x)?,
                &mut args,
            )?;
        }
        self.validate_finite(&[&dq, &dk, &dv_out], &flag)?;
        Ok(AttentionGradients {
            dq,
            dk,
            dv: dv_out,
            scratch_bytes: geom.scratch_bytes,
            work_terms: geom.work_terms,
        })
    }
}
fn arg<T>(v: &mut T) -> *mut c_void {
    ptr::from_mut(v).cast()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn host_geometry() {
        assert_eq!(grid(0, 256, 1).unwrap(), 0);
        assert_eq!(grid(257, 256, 2).unwrap(), 2);
        assert!(grid(257, 256, 1).is_err());
        assert!(grid(usize::MAX, 1, u32::MAX).is_err());
        assert!(bytes(usize::MAX).is_err());
        assert!(grid(1, 0, 1).is_err());
    }
    #[test]
    fn attention_geometry() {
        let shape = AttentionShape {
            batch: 2,
            query_heads: 4,
            kv_heads: 2,
            query_rows: 5,
            key_rows: 7,
            key_width: 9,
            value_width: 3,
        };
        assert_eq!(shape.lengths(AttentionOptions::default()).unwrap().0, 360);
        assert_eq!(shape.lengths(AttentionOptions::default()).unwrap().1, 252);
        assert_eq!(shape.lengths(AttentionOptions::default()).unwrap().2, 84);
        assert_eq!(shape.lengths(AttentionOptions::default()).unwrap().3, 120);
        assert!(shape
            .lengths(AttentionOptions {
                query_start: u64::MAX,
                ..Default::default()
            })
            .is_err());
        assert!(shape
            .lengths(AttentionOptions {
                max_work_terms: 8399,
                ..Default::default()
            })
            .is_err());
        assert!(AttentionShape {
            kv_heads: 3,
            ..shape
        }
        .lengths(AttentionOptions::default())
        .is_err());
        assert!(AttentionShape {
            batch: usize::MAX,
            ..shape
        }
        .lengths(AttentionOptions::default())
        .is_err());
    }
    #[test]
    fn attention_backward_geometry() {
        let shape = AttentionShape {
            batch: 2,
            query_heads: 4,
            kv_heads: 2,
            query_rows: 5,
            key_rows: 7,
            key_width: 9,
            value_width: 3,
        };
        let options = AttentionOptions::default();
        let g = shape.backward_geometry(options, 484).unwrap();
        assert_eq!((g.rows, g.summary, g.scratch_bytes), (40, 120, 484));
        assert_eq!((g.q, g.k, g.v, g.out), (360, 252, 84, 120));
        assert!(shape.backward_geometry(options, 483).is_err());
        assert!(shape
            .backward_geometry(
                AttentionOptions {
                    max_work_terms: g.work_terms - 1,
                    ..options
                },
                484
            )
            .is_err());
        let empty = AttentionShape {
            query_rows: 0,
            ..shape
        };
        assert_eq!(
            empty.backward_geometry(options, 4).unwrap().scratch_bytes,
            4
        );
    }
}
