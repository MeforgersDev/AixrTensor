//! Versioned additive C configuration and evidence for the actual native
//! prepared CPU runtime. Existing Config and ABI1 layouts remain unchanged.
use crate::{
    bridge,
    error::{boundary, err, Result},
    pointers::{read, validate, write},
    types::{Config, JobId, ResultId, RuntimeId, SessionId},
    Status, ABI_MISMATCH, INVALID, LIMIT, NOT_TERMINAL, NO_RESULT, OVERFLOW,
};
use aixr_runtime as rt;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PreparedCpuConfigV1 {
    pub struct_size: usize,
    pub contexts: usize,
    pub arena_bytes_per_context: usize,
    pub scratch_bytes_per_context: usize,
    pub tile_elements: usize,
    pub workers_per_context: usize,
    pub worker_queue_capacity: usize,
    pub packed_cache_bytes_per_context: usize,
    /// 0 Auto, 1 Scalar, 2 AVX2; no FMA.
    pub kernel: u32,
    /// 0 multirow, 1 single row, 2 explicit K blocked.
    pub algorithm: u32,
    /// Bit 0 fuse epilogues, bit 1 correctness-gated tuning.
    pub flags: u32,
    pub reserved: u32,
    pub block_k: usize,
    pub tuner_max_entries: usize,
    pub tuner_max_scalar_terms: usize,
    pub tuner_max_scratch_bytes: usize,
    pub tuner_warmups: usize,
    pub tuner_samples: usize,
}
impl Default for PreparedCpuConfigV1 {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            contexts: 1,
            arena_bytes_per_context: 64 << 20,
            scratch_bytes_per_context: 8 << 20,
            tile_elements: 4096,
            workers_per_context: 2,
            worker_queue_capacity: 4,
            packed_cache_bytes_per_context: 32 << 20,
            kernel: 0,
            algorithm: 0,
            flags: 0,
            reserved: 0,
            block_k: 64,
            tuner_max_entries: 16,
            tuner_max_scalar_terms: 100_000_000,
            tuner_max_scratch_bytes: 1 << 20,
            tuner_warmups: 1,
            tuner_samples: 5,
        }
    }
}
impl PreparedCpuConfigV1 {
    fn native(self, base: Config) -> Result<rt::RuntimeConfig> {
        if self.struct_size != std::mem::size_of::<Self>() {
            return Err(err(ABI_MISMATCH, "prepared CPU config size mismatch"));
        }
        if self.reserved != 0 || self.flags & !3 != 0 || self.packed_cache_bytes_per_context == 0 {
            return Err(err(INVALID, "invalid prepared CPU flags/cache"));
        }
        let kernel = match self.kernel {
            0 => rt::PreparedKernelPolicy::Auto,
            1 => rt::PreparedKernelPolicy::Scalar,
            2 => rt::PreparedKernelPolicy::Avx2,
            _ => return Err(err(INVALID, "prepared CPU kernel policy")),
        };
        let algorithm = match self.algorithm {
            0 => rt::ResidentAlgorithm::MultiRow,
            1 => rt::ResidentAlgorithm::SingleRow,
            2 => rt::ResidentAlgorithm::Blocked {
                block_k: self.block_k,
            },
            _ => return Err(err(INVALID, "prepared CPU algorithm")),
        };
        let prepared_bytes = self
            .arena_bytes_per_context
            .checked_add(self.scratch_bytes_per_context)
            .and_then(|x| x.checked_add(self.packed_cache_bytes_per_context))
            .and_then(|x| x.checked_mul(self.contexts))
            .ok_or_else(|| err(OVERFLOW, "prepared CPU context memory"))?;
        // Arenas/cache/scratch are independently allocated from the ordinary
        // staging pool, but the C constructor imposes a second bound equal
        // to the base host pool cap. This is not a whole-process RSS cap.
        if prepared_bytes > base.host_pool_budget_bytes {
            return Err(err(
                LIMIT,
                "prepared CPU contexts exceed separate bounded allowance",
            ));
        }
        let mut native = base.native()?;
        native.prepared_cpu = Some(rt::PreparedCpuConfig {
            contexts: self.contexts,
            arena_budget_per_context: self.arena_bytes_per_context,
            scratch_budget_per_context: self.scratch_bytes_per_context,
            tile_elements: self.tile_elements,
            workers_per_context: self.workers_per_context,
            worker_queue_capacity: self.worker_queue_capacity,
            packed_rhs: Some(rt::PreparedPackedConfig {
                max_cache_bytes: self.packed_cache_bytes_per_context,
                kernel,
            }),
        });
        native.prepared_cpu_optimization = Some(rt::PackedExecutionOptions {
            algorithm,
            fuse_epilogues: self.flags & 1 != 0,
            tuning: (self.flags & 2 != 0).then_some(rt::ResidentTuneConfig {
                max_entries: self.tuner_max_entries,
                max_tuning_scalar_terms: self.tuner_max_scalar_terms,
                max_trial_scratch_bytes: self.tuner_max_scratch_bytes,
                warmups: self.tuner_warmups,
                samples: self.tuner_samples,
            }),
        });
        Ok(native)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PreparedCpuEvidenceV1 {
    pub struct_size: usize,
    pub context_index: usize,
    pub run_index: usize,
    pub prepared_hit: u32,
    pub reserved: u32,
    pub arena_capacity_bytes: usize,
    pub arena_new_allocations_this_run: u64,
    pub scratch_peak_capacity_bytes: usize,
    pub scratch_preflight_bound_bytes: usize,
    pub resident_rhs_count: usize,
    pub resident_rhs_capacity_bytes: usize,
    pub resident_rhs_allocations_this_job: usize,
    pub epilogue_constant_capacity_bytes: usize,
    pub tiles_executed: usize,
    pub packed_k_panels: usize,
    pub fused_post_ops: usize,
    pub fused_post_op_values: usize,
    pub tuner_scratch_reservation_bytes: usize,
    pub tuner_peak_trial_capacity_bytes: usize,
    pub tuner_hits: usize,
    pub tuner_misses: usize,
    pub tuned_single_row_tiles: usize,
    pub tuned_multirow_tiles: usize,
    pub tuned_blocked_tiles: usize,
}
impl PreparedCpuEvidenceV1 {
    fn from_event(status: &rt::EventStatus) -> Result<Self> {
        if !status.phase.is_terminal() {
            return Err(err(NOT_TERMINAL, "prepared CPU job not terminal"));
        }
        let x = status
            .trace
            .cpu_arena
            .as_ref()
            .ok_or_else(|| err(NO_RESULT, "no prepared CPU trace for job"))?;
        Ok(Self {
            struct_size: std::mem::size_of::<Self>(),
            context_index: x.context_index,
            run_index: x.run_index,
            prepared_hit: u32::from(x.prepared_hit),
            reserved: 0,
            arena_capacity_bytes: x.arena_physical_capacity_bytes,
            arena_new_allocations_this_run: x.arena_new_allocations_this_run,
            scratch_peak_capacity_bytes: x.scratch_peak_capacity_bytes,
            scratch_preflight_bound_bytes: x.scratch_preflight_bound_bytes,
            resident_rhs_count: x.resident_rhs_count,
            resident_rhs_capacity_bytes: x.resident_rhs_capacity_bytes,
            resident_rhs_allocations_this_job: x.resident_rhs_allocations_this_job,
            epilogue_constant_capacity_bytes: x.epilogue_constant_capacity_bytes,
            tiles_executed: x.tiles_executed,
            packed_k_panels: x.packed_k_panels,
            fused_post_ops: x.fused_post_ops,
            fused_post_op_values: x.fused_post_op_values,
            tuner_scratch_reservation_bytes: x.tuner_scratch_reservation_bytes,
            tuner_peak_trial_capacity_bytes: x.tuner_peak_trial_capacity_bytes,
            tuner_hits: x.tuner_hits,
            tuner_misses: x.tuner_misses,
            tuned_single_row_tiles: x.tuned_single_row_tiles,
            tuned_multirow_tiles: x.tuned_multirow_tiles,
            tuned_blocked_tiles: x.tuned_blocked_tiles,
        })
    }
}

/// # Safety
/// out points to valid writable current-version config.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_prepared_cpu_config_default_v1(
    out: *mut PreparedCpuConfigV1,
) -> Status {
    boundary(|| unsafe { write(out, PreparedCpuConfigV1::default()) })
}

/// Start actual native bounded prepared worker runtime. Null base chooses
/// existing ABI defaults; prepared must be a current-version config.
/// # Safety
/// Nonnull configs point to readable, initialized current-version structs;
/// out points to writable, disjoint runtime token.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_runtime_create_prepared_cpu_v1(
    base: *const Config,
    prepared: *const PreparedCpuConfigV1,
    out: *mut RuntimeId,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let base = if base.is_null() {
            Config::default()
        } else {
            if unsafe { read(base.cast::<usize>()) }? != std::mem::size_of::<Config>() {
                return Err(err(ABI_MISMATCH, "runtime config size mismatch"));
            }
            unsafe { read(base) }?
        };
        if unsafe { read(prepared.cast::<usize>()) }? != std::mem::size_of::<PreparedCpuConfigV1>()
        {
            return Err(err(ABI_MISMATCH, "prepared CPU config size mismatch"));
        }
        let prepared = unsafe { read(prepared) }?;
        let id = bridge::create_native(base, prepared.native(base)?)?;
        unsafe { write(out, id) }
    })
}

/// Copy evidence from completed live job. Failure leaves out unchanged.
/// # Safety
/// out writable, initialized range of exact PreparedCpuEvidenceV1 type.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_prepared_cpu_job_evidence_v1(
    runtime: RuntimeId,
    session: SessionId,
    job: JobId,
    out: *mut PreparedCpuEvidenceV1,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let event = bridge::get(runtime)?.poll(session, job)?;
        let evidence = PreparedCpuEvidenceV1::from_event(&event)?;
        unsafe { write(out, evidence) }
    })
}

/// Evidence from taken result survives release of owning runtime/job.
/// # Safety
/// out writable, initialized range of exact PreparedCpuEvidenceV1 type.
#[no_mangle]
pub unsafe extern "C" fn aixr_async_prepared_cpu_result_evidence_v1(
    result: ResultId,
    out: *mut PreparedCpuEvidenceV1,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let result = bridge::result(result)?;
        let evidence = PreparedCpuEvidenceV1::from_event(&result.status)?;
        unsafe { write(out, evidence) }
    })
}
