#ifndef AIXR_ASYNC_PREPARED_CPU_V1_H
#define AIXR_ASYNC_PREPARED_CPU_V1_H
#include "aixr_async.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Additive ABI1 extension, no changes to existing config/job/result layout.
 * Arena+scratch+packed budgets per context are independently bounded by base
 * host_pool_budget_bytes when summed across contexts. Staging pool owns
 * separate memory; actual RSS is not implied. Packed cache budget includes
 * RHS capacity and fused constant storage. Tuner trials share scratch.
 */
enum { AIXR_PREPARED_CPU_AUTO=0,AIXR_PREPARED_CPU_SCALAR=1,AIXR_PREPARED_CPU_AVX2=2 };
enum { AIXR_PREPARED_CPU_MULTIROW=0,AIXR_PREPARED_CPU_SINGLE_ROW=1,AIXR_PREPARED_CPU_BLOCKED=2 };
enum { AIXR_PREPARED_CPU_FUSE=1,AIXR_PREPARED_CPU_TUNE=2 };
typedef struct {
 size_t struct_size,contexts,arena_bytes_per_context,scratch_bytes_per_context,tile_elements,
        workers_per_context,worker_queue_capacity,packed_cache_bytes_per_context;
 uint32_t kernel,algorithm,flags,reserved;
 size_t block_k,tuner_max_entries,tuner_max_scalar_terms,tuner_max_scratch_bytes,tuner_warmups,tuner_samples;
} aixr_prepared_cpu_config_v1_t;
typedef struct {
 size_t struct_size,context_index,run_index;
 uint32_t prepared_hit,reserved;
 size_t arena_capacity_bytes;
 uint64_t arena_new_allocations_this_run;
 size_t scratch_peak_capacity_bytes,scratch_preflight_bound_bytes,resident_rhs_count,
        resident_rhs_capacity_bytes,resident_rhs_allocations_this_job,epilogue_constant_capacity_bytes,
        tiles_executed,packed_k_panels,fused_post_ops,fused_post_op_values,
        tuner_scratch_reservation_bytes,tuner_peak_trial_capacity_bytes,tuner_hits,tuner_misses,
        tuned_single_row_tiles,tuned_multirow_tiles,tuned_blocked_tiles;
} aixr_prepared_cpu_evidence_v1_t;
aixr_async_status_t aixr_async_prepared_cpu_config_default_v1(aixr_prepared_cpu_config_v1_t *out);
aixr_async_status_t aixr_async_runtime_create_prepared_cpu_v1(const aixr_async_config_t *base,const aixr_prepared_cpu_config_v1_t *prepared,aixr_async_runtime_t *out);
aixr_async_status_t aixr_async_prepared_cpu_job_evidence_v1(aixr_async_runtime_t runtime,aixr_async_session_t session,aixr_async_job_t job,aixr_prepared_cpu_evidence_v1_t *out);
aixr_async_status_t aixr_async_prepared_cpu_result_evidence_v1(aixr_async_result_t result,aixr_prepared_cpu_evidence_v1_t *out);
#ifdef __cplusplus
}
#endif
#endif
