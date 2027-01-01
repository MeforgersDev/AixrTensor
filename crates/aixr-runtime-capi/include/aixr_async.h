#ifndef AIXR_ASYNC_RUNTIME_C_API_H
#define AIXR_ASYNC_RUNTIME_C_API_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* ABI 1.0 native asynchronous CPU runtime. Tokens are distinct opaque structs,
 * never Rust addresses. A runtime owns sessions and jobs; a taken result
 * independently owns immutable pooled output storage and survives job/session/
 * runtime release. Release owning tokens explicitly; no caller memory retained
 * across submit. Foreign caller guarantees actual type-aligned readable and
 * writable ranges, nonoverlap, initialization and lifetime. The ABI checks
 * null/alignment/count/address math, not arbitrary foreign pointer validity.
 */
typedef struct{uint64_t token;} aixr_async_runtime_t;
typedef struct{uint64_t token;} aixr_async_session_t;
typedef struct{uint64_t token;} aixr_async_job_t;
typedef struct{uint64_t token;} aixr_async_result_t;
typedef int32_t aixr_async_status_t;
enum{
    AIXR_ASYNC_OK=0,AIXR_ASYNC_NULL=1,AIXR_ASYNC_INVALID=2,AIXR_ASYNC_HANDLE=3,
    AIXR_ASYNC_FOREIGN=4,AIXR_ASYNC_PARSE=5,AIXR_ASYNC_VALIDATION=6,AIXR_ASYNC_LIMIT=7,
    AIXR_ASYNC_UNSUPPORTED=8,AIXR_ASYNC_BUSY=9,AIXR_ASYNC_TIMEOUT=10,AIXR_ASYNC_NOT_TERMINAL=11,
    AIXR_ASYNC_NO_RESULT=12,AIXR_ASYNC_ALREADY_TAKEN=13,AIXR_ASYNC_BOUNDS=14,AIXR_ASYNC_DTYPE=15,
    AIXR_ASYNC_TOO_SMALL=16,AIXR_ASYNC_OVERFLOW=17,AIXR_ASYNC_EXECUTION=18,AIXR_ASYNC_MEMORY=19,
    AIXR_ASYNC_SHUTDOWN=20,AIXR_ASYNC_ABI_MISMATCH=21,AIXR_ASYNC_PANIC=22,AIXR_ASYNC_INTERNAL=23
};
enum{AIXR_ASYNC_CPU=1,AIXR_ASYNC_VULKAN_PHYSICAL=2,AIXR_ASYNC_VULKAN_SOFTWARE=3};
enum{AIXR_ASYNC_F32=1,AIXR_ASYNC_F64=2,AIXR_ASYNC_I32=3,AIXR_ASYNC_I64=4,AIXR_ASYNC_U8=5,AIXR_ASYNC_BOOL=6};
enum{AIXR_ASYNC_NONE=0,AIXR_ASYNC_JSON=1,AIXR_ASYNC_SAFETENSORS=2};
enum{AIXR_ASYNC_QUEUED=1,AIXR_ASYNC_RUNNING=2,AIXR_ASYNC_SUCCEEDED=3,AIXR_ASYNC_FAILED=4,AIXR_ASYNC_CANCELLED=5};
enum{AIXR_ASYNC_CANCELLED_QUEUED=1,AIXR_ASYNC_CANCEL_REQUESTED=2,AIXR_ASYNC_ALREADY_TERMINAL=3};
enum{AIXR_ASYNC_NODE_ID=1,AIXR_ASYNC_NODE_OPERATION=2,AIXR_ASYNC_NODE_BACKEND=3,AIXR_ASYNC_NODE_DEVICE=4,AIXR_ASYNC_NODE_TIMING_SCOPE=5};
typedef struct{
    size_t struct_size,host_pool_budget_bytes,workers,max_inflight,max_session_inflight,max_sessions,max_events,max_output_handles;
    size_t max_graph_bytes,max_input_bytes,max_header_bytes,max_inputs,max_nodes,max_outputs,max_rank,max_dim,max_elements,max_total_elements;
    uint64_t max_scalar_work;size_t max_graph_logical_bytes;
} aixr_async_config_t;
typedef struct{
    size_t queued,running,inflight,sessions,closing_sessions,event_records,outputs,reserved_output_handles;
    uint64_t completed_jobs,failed_jobs,cancelled_jobs,rejected_submissions;
    size_t host_charged_bytes,host_physical_capacity_bytes,host_cached_capacity_bytes,host_live_capacity_bytes,host_reserved_charge_bytes;
    uint8_t dispatch_paused;
} aixr_async_runtime_info_t;
typedef struct{
    uint32_t phase,backend;int32_t failure_status;size_t output_count,node_count;
    uint8_t cancel_requested,has_started,has_finished,has_graph_wall;
    uint64_t submitted_ns,admitted_ns,started_ns,finished_ns,graph_wall_ns;
    size_t input_capacity_bytes,output_capacity_bytes,admission_charge_bytes,graph_logical_bytes;
} aixr_async_job_info_t;
typedef struct{uint32_t dtype;size_t rank,elements,logical_bytes,capacity_bytes;} aixr_async_output_info_t;
typedef struct{uint64_t actual_host_wall_ns;} aixr_async_node_info_t;

uint32_t aixr_async_abi_version(void);
aixr_async_status_t aixr_async_last_error_code(void);
aixr_async_status_t aixr_async_last_error_message(char *out,size_t capacity,size_t *needed);
aixr_async_status_t aixr_async_config_default(aixr_async_config_t *out);
aixr_async_status_t aixr_async_runtime_create(const aixr_async_config_t *config,aixr_async_runtime_t *out);
aixr_async_status_t aixr_async_runtime_destroy(aixr_async_runtime_t runtime);
aixr_async_status_t aixr_async_runtime_info(aixr_async_runtime_t runtime,aixr_async_runtime_info_t *out);
aixr_async_status_t aixr_async_runtime_validate_accounting(aixr_async_runtime_t runtime);
aixr_async_status_t aixr_async_runtime_purge(aixr_async_runtime_t runtime,size_t *out);
aixr_async_status_t aixr_async_runtime_pause(aixr_async_runtime_t runtime);
aixr_async_status_t aixr_async_runtime_resume(aixr_async_runtime_t runtime);
aixr_async_status_t aixr_async_session_open(aixr_async_runtime_t runtime,aixr_async_session_t *out);
aixr_async_status_t aixr_async_session_close(aixr_async_runtime_t runtime,aixr_async_session_t session);
aixr_async_status_t aixr_async_submit(aixr_async_runtime_t runtime,aixr_async_session_t session,uint32_t backend,
    const uint8_t *graph,size_t graph_len,uint32_t format,const uint8_t *input,size_t input_len,aixr_async_job_t *out);
/* Native F32 fence-DAG extension: runtime must already have the selected
 * explicit Vulkan adapter registered (aixr_async_typed_vulkan_runtime_create).
 * Unsupported operations or full-DAG limits fail strictly, no fallback.
 * Existing CPU submit and ABI layouts stay unchanged. */
typedef struct {
    size_t struct_size,max_events,max_pending_submissions;uint64_t max_retained_readback_bytes;
} aixr_async_fence_config_t;
typedef struct {
    size_t struct_size,context_index;uint64_t context_job_id,submitted_commands,submitted_dispatches,
    issue_fence_waits,issue_fence_polls,completed_fences,failed_fences,total_fence_waits,total_fence_polls;
    size_t peak_pending_commands,remaining_pending_commands;
    uint64_t retired_value_events;size_t live_events;uint64_t peak_retained_readback_bytes;
    size_t recorded_events;uint64_t actual_tensor_upload_bytes,actual_parameter_upload_bytes,actual_download_bytes;
} aixr_async_fence_info_t;
aixr_async_status_t aixr_async_submit_vulkan_fence(aixr_async_runtime_t,aixr_async_session_t,size_t adapter_index,
    const aixr_async_fence_config_t*,const uint8_t *graph,size_t graph_len,uint32_t format,
    const uint8_t *input,size_t input_len,aixr_async_job_t *out);
/* Exactly one completion callback per floating job. Invoked once, outside
 * registry locks, even for accepted queued cancellation/session closure.
 * May execute before registration returns. Keep callback/user alive through
 * invocation. No exceptional unwind across C ABI. Status is a terminal
 * snapshot, not a promise the result handle remains live after closure.
 * Callbacks may re-enter queries; do not wait for themselves to finish. */
typedef void (*aixr_async_completion_fn)(aixr_async_job_t,uint32_t phase,aixr_async_status_t failure,void *user);
aixr_async_status_t aixr_async_job_set_completion_callback(aixr_async_runtime_t,aixr_async_session_t,aixr_async_job_t,
    aixr_async_completion_fn,void *user);
aixr_async_status_t aixr_async_job_native_fence_info(aixr_async_runtime_t,aixr_async_session_t,aixr_async_job_t,aixr_async_fence_info_t*);
aixr_async_status_t aixr_async_result_native_fence_info(aixr_async_result_t,aixr_async_fence_info_t*);
/* wait timeout is only a wait boundary. Cancel running work is cooperative. */
aixr_async_status_t aixr_async_job_poll(aixr_async_runtime_t runtime,aixr_async_session_t session,aixr_async_job_t job,aixr_async_job_info_t *out);
aixr_async_status_t aixr_async_job_wait(aixr_async_runtime_t runtime,aixr_async_session_t session,aixr_async_job_t job,uint64_t timeout_ms,aixr_async_job_info_t *out);
aixr_async_status_t aixr_async_job_cancel(aixr_async_runtime_t runtime,aixr_async_session_t session,aixr_async_job_t job,uint32_t *out);
aixr_async_status_t aixr_async_job_error(aixr_async_runtime_t runtime,aixr_async_session_t session,aixr_async_job_t job,char *out,size_t capacity,size_t *needed);
aixr_async_status_t aixr_async_job_take_result(aixr_async_runtime_t runtime,aixr_async_session_t session,aixr_async_job_t job,aixr_async_result_t *out);
aixr_async_status_t aixr_async_job_release(aixr_async_runtime_t runtime,aixr_async_session_t session,aixr_async_job_t job);
aixr_async_status_t aixr_async_result_release(aixr_async_result_t result);
aixr_async_status_t aixr_async_result_info(aixr_async_result_t result,aixr_async_job_info_t *out);
aixr_async_status_t aixr_async_result_output_info(aixr_async_result_t result,size_t index,aixr_async_output_info_t *out);
/* Names/node strings/error text include NUL. All array getters accept
 * (NULL,0,&needed) length query; too-small output untouched except needed.
 * Typed copies require exact dtype. Node timing is actual CPU host-wall.
 */
aixr_async_status_t aixr_async_result_output_name(aixr_async_result_t result,size_t index,char *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_result_output_shape(aixr_async_result_t result,size_t index,size_t *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_result_read_f32(aixr_async_result_t result,size_t index,float *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_result_read_f64(aixr_async_result_t result,size_t index,double *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_result_node_info(aixr_async_result_t result,size_t index,aixr_async_node_info_t *out);
aixr_async_status_t aixr_async_result_node_string(aixr_async_result_t result,size_t index,uint32_t field,char *out,size_t cap,size_t *needed);
/* Typed ABI extension 1.0, same runtime/session scope and common worker
 * dispatcher. Graph is the immutable six-dtype native typed dialect. Input
 * JSON maps names to {shape, data:{dtype,values}}. Submission owns all parsed
 * input; integers never pass through floating point. Close typed sessions
 * using aixr_async_session_close. Only typed_* job/result APIs consume typed
 * tokens. Combined runtime_info includes typed reservations and queue work.
 * Typed result quota includes a conservative logical storage allowance, not
 * measured allocator/RSS. Taken results outlive runtime/session and are
 * released with typed_result_release. All counts are elements, not bytes.
 */
typedef struct {
    size_t struct_size,workers,queue_capacity,max_inflight_jobs,max_inflight_logical_bytes;
} aixr_async_typed_session_config_t;
typedef struct {
    size_t sessions,closed_draining_sessions,reserved,queued,running,terminal,results_retained,retained_output_slots;
    size_t native_compute_workers,reserved_logical_bytes;
    uint64_t completed,failed,cancelled;
} aixr_async_typed_runtime_info_t;
typedef struct {
    uint32_t phase,backend;int32_t failure_status;size_t output_count;
    uint8_t cancel_requested,result_available,has_queued,has_started,has_finished,has_dispatcher_worker;
    size_t dispatcher_worker;
    uint64_t reserved_ns,queued_ns,started_ns,finished_ns;
    size_t native_graph_logical_bytes,external_input_logical_bytes,output_logical_bytes,total_logical_bytes,retained_charge_bytes;
} aixr_async_typed_job_info_t;
typedef struct {
    uint64_t native_job_id;size_t output_count,executed_nodes,validated_logical_bytes;
    uint8_t fallback_used;aixr_async_typed_job_info_t dispatch;
} aixr_async_typed_result_info_t;
typedef struct {uint32_t dtype;size_t rank,elements,logical_bytes;} aixr_async_typed_output_info_t;
enum { AIXR_ASYNC_TYPED_RESERVED=6 };
/* Additive strict Vulkan typed APIs, available with Cargo feature vulkan.
 * CPU APIs and layouts are unchanged. Software execution is never reported
 * as physical. All caps are explicit; the adapter UUID must be nonzero.
 * Existing typed_submit/poll/wait/take/read/release APIs apply unchanged.
 */
enum { AIXR_ASYNC_TYPED_VULKAN_PHYSICAL=2, AIXR_ASYNC_TYPED_VULKAN_SOFTWARE=3 };
typedef struct {
    size_t struct_size,adapter_index;uint8_t expected_uuid[16];uint8_t allow_software;
    size_t max_inflight,max_contexts;
    uint64_t max_device_bytes_per_context,max_staging_bytes_per_context,max_total_bytes_per_context,max_allocations_per_context;
} aixr_async_typed_vulkan_config_t;
typedef struct {
    uint32_t backend;size_t adapter_index;uint8_t adapter_uuid[16];size_t context_index;
    uint64_t context_job_id,admitted_resident_word_bytes,dispatches,tensor_upload_bytes,parameter_upload_bytes;
    uint64_t download_bytes,validation_download_bytes,submissions;
} aixr_async_typed_vulkan_result_info_t;
aixr_async_status_t aixr_async_typed_vulkan_runtime_create(const aixr_async_config_t *config,
    const aixr_async_typed_vulkan_config_t *vulkan,aixr_async_runtime_t *out);
aixr_async_status_t aixr_async_typed_vulkan_session_open(aixr_async_runtime_t runtime,size_t adapter_index,
    uint64_t max_resident_word_bytes,const uint8_t *graph,size_t graph_len,
    const aixr_async_typed_session_config_t *config,aixr_async_session_t *out);
/* Native complete signed I32/I64 fence DAG. Immutable typed session is
 * preflighted against the exact selected registered Vulkan adapter.
 * Existing typed submit/wait/take-result routes are reused unchanged. */
aixr_async_status_t aixr_async_typed_vulkan_fence_session_open(aixr_async_runtime_t,size_t adapter_index,uint64_t max_resident_word_bytes,
    const uint8_t *graph,size_t graph_len,const aixr_async_typed_session_config_t*,const aixr_async_fence_config_t*,aixr_async_session_t*);
/* Explicit bounded-window signed native fence session. Same ABI-v1 config
 * and evidence layout. No fallback; issue-time native waits may be nonzero. */
aixr_async_status_t aixr_async_typed_vulkan_fence_windowed_session_open(aixr_async_runtime_t,size_t adapter_index,uint64_t max_resident_word_bytes,
    const uint8_t*,size_t,const aixr_async_typed_session_config_t*,const aixr_async_fence_config_t*,aixr_async_session_t*);
aixr_async_status_t aixr_async_typed_result_native_fence_info(aixr_async_result_t,aixr_async_fence_info_t*);
aixr_async_status_t aixr_async_typed_job_set_completion_callback(aixr_async_runtime_t,aixr_async_session_t,aixr_async_job_t,aixr_async_completion_fn,void *user);

aixr_async_status_t aixr_async_typed_vulkan_result_info(aixr_async_result_t result,aixr_async_typed_vulkan_result_info_t *out);
uint32_t aixr_async_typed_abi_version(void);
aixr_async_status_t aixr_async_typed_session_config_default(aixr_async_runtime_t runtime,aixr_async_typed_session_config_t *out);
aixr_async_status_t aixr_async_typed_session_open(aixr_async_runtime_t runtime,const uint8_t *graph,size_t graph_len,
    const aixr_async_typed_session_config_t *config,aixr_async_session_t *out);
aixr_async_status_t aixr_async_typed_submit(aixr_async_runtime_t runtime,aixr_async_session_t session,
    const uint8_t *input,size_t input_len,aixr_async_job_t *out);
aixr_async_status_t aixr_async_typed_runtime_info(aixr_async_runtime_t runtime,aixr_async_typed_runtime_info_t *out);
aixr_async_status_t aixr_async_typed_job_poll(aixr_async_runtime_t runtime,aixr_async_session_t session,
    aixr_async_job_t job,aixr_async_typed_job_info_t *out);
aixr_async_status_t aixr_async_typed_job_wait(aixr_async_runtime_t runtime,aixr_async_session_t session,
    aixr_async_job_t job,uint64_t timeout_ms,aixr_async_typed_job_info_t *out);
aixr_async_status_t aixr_async_typed_job_cancel(aixr_async_runtime_t runtime,aixr_async_session_t session,
    aixr_async_job_t job,uint32_t *out);
aixr_async_status_t aixr_async_typed_job_error(aixr_async_runtime_t runtime,aixr_async_session_t session,
    aixr_async_job_t job,char *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_typed_job_take_result(aixr_async_runtime_t runtime,aixr_async_session_t session,
    aixr_async_job_t job,aixr_async_result_t *out);
aixr_async_status_t aixr_async_typed_job_release(aixr_async_runtime_t runtime,aixr_async_session_t session,aixr_async_job_t job);
aixr_async_status_t aixr_async_typed_result_release(aixr_async_result_t result);
aixr_async_status_t aixr_async_typed_result_info(aixr_async_result_t result,aixr_async_typed_result_info_t *out);
aixr_async_status_t aixr_async_typed_result_worker(aixr_async_result_t result,char *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_typed_result_output_info(aixr_async_result_t result,size_t index,aixr_async_typed_output_info_t *out);
aixr_async_status_t aixr_async_typed_result_output_name(aixr_async_result_t result,size_t index,char *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_typed_result_output_shape(aixr_async_result_t result,size_t index,size_t *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_typed_result_read_f32(aixr_async_result_t result,size_t index,float *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_typed_result_read_f64(aixr_async_result_t result,size_t index,double *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_typed_result_read_i32(aixr_async_result_t result,size_t index,int32_t *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_typed_result_read_i64(aixr_async_result_t result,size_t index,int64_t *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_typed_result_read_u8(aixr_async_result_t result,size_t index,uint8_t *out,size_t cap,size_t *needed);
aixr_async_status_t aixr_async_typed_result_read_bool(aixr_async_result_t result,size_t index,uint8_t *out,size_t cap,size_t *needed);

#ifdef __cplusplus
}
#endif
#endif
