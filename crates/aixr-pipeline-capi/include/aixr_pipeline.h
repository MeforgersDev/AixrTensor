#ifndef AIXR_PIPELINE_H
#define AIXR_PIPELINE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef uint64_t aixr_pipeline_runtime_t;
typedef uint64_t aixr_pipeline_session_t;
typedef uint64_t aixr_pipeline_job_t;
typedef uint64_t aixr_pipeline_result_t;
enum {
 AIXR_PIPELINE_OK=0,AIXR_PIPELINE_INVALID=1,AIXR_PIPELINE_STALE=2,
 AIXR_PIPELINE_FOREIGN=3,AIXR_PIPELINE_BUSY=4,AIXR_PIPELINE_TIMEOUT=5,
 AIXR_PIPELINE_NOT_TERMINAL=6,AIXR_PIPELINE_SHUTDOWN=7,
 AIXR_PIPELINE_BUFFER_TOO_SMALL=8,AIXR_PIPELINE_INTERNAL=9
};
enum {
 AIXR_PIPELINE_CANCELLED_QUEUED=1,AIXR_PIPELINE_CANCEL_REQUESTED_RUNNING=2,AIXR_PIPELINE_ALREADY_TERMINAL=3
};
uint32_t aixr_pipeline_abi_version(void);
/* All handles are process-local opaque integers; 0 is invalid.
 * Input pointers must be readable for their stated lengths. Out pointers
 * must be aligned/writable and nonoverlapping. JSON copy calls accept
 * NULL,0 for size query. Needed length excludes NUL. Short buffers are
 * untouched. Status snapshots can change between query and copy.
 * Last-error query/copy never clears the thread-local error. */
int32_t aixr_pipeline_runtime_create(const uint8_t *config,size_t config_len,aixr_pipeline_runtime_t *out_runtime);
int32_t aixr_pipeline_runtime_destroy(aixr_pipeline_runtime_t runtime);
int32_t aixr_pipeline_session_open(aixr_pipeline_runtime_t runtime,aixr_pipeline_session_t *out_session);
int32_t aixr_pipeline_session_close(aixr_pipeline_runtime_t runtime,aixr_pipeline_session_t session);
int32_t aixr_pipeline_submit(aixr_pipeline_runtime_t runtime,aixr_pipeline_session_t session,
 const uint8_t *pipeline,size_t pipeline_len,const uint8_t *inputs,size_t inputs_len,aixr_pipeline_job_t *out_job);
int32_t aixr_pipeline_poll(aixr_pipeline_runtime_t runtime,aixr_pipeline_session_t session,aixr_pipeline_job_t job,
 uint8_t *out,size_t capacity,size_t *needed);
int32_t aixr_pipeline_wait(aixr_pipeline_runtime_t runtime,aixr_pipeline_session_t session,aixr_pipeline_job_t job,
 uint64_t timeout_ms,uint8_t *out,size_t capacity,size_t *needed);
int32_t aixr_pipeline_cancel(aixr_pipeline_runtime_t runtime,aixr_pipeline_session_t session,aixr_pipeline_job_t job,
 uint32_t *out_cancel_result);
int32_t aixr_pipeline_job_release(aixr_pipeline_runtime_t runtime,aixr_pipeline_session_t session,aixr_pipeline_job_t job);
/* Consumes a terminal job; capacity exhaustion leaves the job available.
 * The returned immutable result is session-owned, copied to caller memory. */
int32_t aixr_pipeline_take(aixr_pipeline_runtime_t runtime,aixr_pipeline_session_t session,aixr_pipeline_job_t job,
 aixr_pipeline_result_t *out_result);
int32_t aixr_pipeline_result_copy(aixr_pipeline_runtime_t runtime,aixr_pipeline_session_t session,aixr_pipeline_result_t result,
 uint8_t *out,size_t capacity,size_t *needed);
int32_t aixr_pipeline_result_release(aixr_pipeline_runtime_t runtime,aixr_pipeline_session_t session,aixr_pipeline_result_t result);
int32_t aixr_pipeline_stats(aixr_pipeline_runtime_t runtime,uint8_t *out,size_t capacity,size_t *needed);
/* May wait for a current Vulkan stage; ordinary queue stats remain nonblocking. */
int32_t aixr_pipeline_staging_stats(aixr_pipeline_runtime_t runtime,uint8_t *out,size_t capacity,size_t *needed);
typedef struct { uint64_t removed_bytes; uint64_t removed_allocations; } aixr_pipeline_staging_purge_t;
/* One explicit idle-pool purge. No two-pass mutation. Device ID is UTF-8. */
int32_t aixr_pipeline_purge_staging(aixr_pipeline_runtime_t runtime,const uint8_t *device,size_t device_len,aixr_pipeline_staging_purge_t *out);
typedef aixr_pipeline_staging_purge_t aixr_pipeline_device_pool_purge_t;
int32_t aixr_pipeline_device_pool_stats(aixr_pipeline_runtime_t runtime,uint8_t *out,size_t capacity,size_t *needed);
/* Clears idle device allocations; resident tensor buffers remain live. */
int32_t aixr_pipeline_purge_device_pool(aixr_pipeline_runtime_t runtime,const uint8_t *device,size_t device_len,aixr_pipeline_device_pool_purge_t *out);
typedef struct {
 uint32_t enabled; uint32_t reserved;
 uint64_t removed_blocks; uint64_t removed_bytes;
 uint64_t retired_blocks; uint64_t retired_bytes;
} aixr_pipeline_suballocation_purge_t;
/* Native shared-block/range stats JSON, per context. Whole-buffer contexts
 * omit the suballocation field. Same two-pass copy contract as stats. */
int32_t aixr_pipeline_suballocation_stats(aixr_pipeline_runtime_t runtime,uint8_t *out,size_t capacity,size_t *needed);
/* Single explicit mutation. enabled=0 for a whole-buffer device.
 * Retired blocks remain resident while a live slice owns them; only removed
 * bytes were actually released. reserved is zero. */
int32_t aixr_pipeline_purge_suballocation(aixr_pipeline_runtime_t runtime,const uint8_t *device,size_t device_len,aixr_pipeline_suballocation_purge_t *out);
int32_t aixr_pipeline_pause(aixr_pipeline_runtime_t runtime);
int32_t aixr_pipeline_resume(aixr_pipeline_runtime_t runtime);
int32_t aixr_pipeline_last_error(uint8_t *out,size_t capacity,size_t *needed);
#ifdef __cplusplus
}
#endif
#endif
