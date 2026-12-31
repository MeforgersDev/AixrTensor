#ifndef AIXR_TGRAPH_H
#define AIXR_TGRAPH_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef int32_t aixr_tgraph_status;
typedef struct { uint64_t token; } aixr_tgraph_context;
typedef struct { uint64_t token; } aixr_tgraph_session;
typedef struct { uint64_t token; } aixr_tgraph_result;
typedef struct { size_t sessions,results,charged_bytes,budget_bytes; } aixr_tgraph_stats;
typedef struct { size_t outputs,executed_nodes,validated_logical_bytes; uint32_t fallback_used; } aixr_tgraph_result_info_t;
typedef struct { uint32_t dtype; size_t rank,elements,bytes; } aixr_tgraph_output_info_t;
enum { AIXR_TGRAPH_OK=0,AIXR_TGRAPH_NULL=1,AIXR_TGRAPH_ARGUMENT=2,AIXR_TGRAPH_HANDLE=3,
    AIXR_TGRAPH_SHAPE=4,AIXR_TGRAPH_DTYPE=5,AIXR_TGRAPH_BOUNDS=6,AIXR_TGRAPH_OVERFLOW=7,
    AIXR_TGRAPH_LIMIT=8,AIXR_TGRAPH_ALLOCATION=9,AIXR_TGRAPH_UNSUPPORTED=10,AIXR_TGRAPH_SMALL=11,
    AIXR_TGRAPH_ABI_MISMATCH=12,AIXR_TGRAPH_PANIC=13,AIXR_TGRAPH_INTERNAL=14,
    AIXR_TGRAPH_PARSE=15,AIXR_TGRAPH_VALIDATION=16,AIXR_TGRAPH_EXECUTION=17 };
enum { AIXR_TGRAPH_I32=1,AIXR_TGRAPH_I64=2,AIXR_TGRAPH_U8=3,AIXR_TGRAPH_BOOL=4,
    AIXR_TGRAPH_F32=5,AIXR_TGRAPH_F64=6 };
enum { AIXR_TGRAPH_NATIVE_CPU=1 };
/* All handles are opaque scoped tokens, not pointers. Result remains owned
 * after session release but is invalid after result or context release.
 * Synchronous CPU execution, serialized. JSON input buffers are copied and
 * lengths exclude NUL. Caller must guarantee actual allocated initialized
 * readable/writable aligned extents and nonoverlap; integer pointer checks
 * do not establish allocation validity. No borrowed foreign storage retained.
 * Output arrays use native-endian scalar types, BOOL is uint8_t 0/1.
 * Read must specify exact dtype; capacities/lengths are bytes except shape
 * (size_t elements). Null dst and capacity zero queries length. For text,
 * length includes trailing NUL. Too-small buffer is unchanged except required.
 * Result handles and other outputs stay unchanged on failure. */
uint32_t aixr_tgraph_abi_version(void);
aixr_tgraph_status aixr_tgraph_last_error(uint8_t*,size_t,size_t*);
aixr_tgraph_status aixr_tgraph_context_create(size_t,aixr_tgraph_context*);
aixr_tgraph_status aixr_tgraph_context_release(aixr_tgraph_context);
aixr_tgraph_status aixr_tgraph_context_stats(aixr_tgraph_context,aixr_tgraph_stats*);
aixr_tgraph_status aixr_tgraph_session_create(aixr_tgraph_context,uint32_t,const uint8_t*,size_t,aixr_tgraph_session*);
aixr_tgraph_status aixr_tgraph_session_release(aixr_tgraph_context,aixr_tgraph_session);
aixr_tgraph_status aixr_tgraph_run(aixr_tgraph_context,aixr_tgraph_session,const uint8_t*,size_t,aixr_tgraph_result*);
aixr_tgraph_status aixr_tgraph_result_release(aixr_tgraph_context,aixr_tgraph_result);
aixr_tgraph_status aixr_tgraph_result_info(aixr_tgraph_context,aixr_tgraph_result,aixr_tgraph_result_info_t*);
aixr_tgraph_status aixr_tgraph_result_device(aixr_tgraph_context,aixr_tgraph_result,uint8_t*,size_t,size_t*);
aixr_tgraph_status aixr_tgraph_output_name(aixr_tgraph_context,aixr_tgraph_result,size_t,uint8_t*,size_t,size_t*);
aixr_tgraph_status aixr_tgraph_output_info(aixr_tgraph_context,aixr_tgraph_result,size_t,aixr_tgraph_output_info_t*);
aixr_tgraph_status aixr_tgraph_output_shape(aixr_tgraph_context,aixr_tgraph_result,size_t,size_t*,size_t,size_t*);
aixr_tgraph_status aixr_tgraph_output_read(aixr_tgraph_context,aixr_tgraph_result,size_t,uint32_t,void*,size_t,size_t*);
#ifdef __cplusplus
}
#endif
#endif
