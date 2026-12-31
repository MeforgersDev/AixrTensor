#ifndef AIXR_GRAPH_C_API_H
#define AIXR_GRAPH_C_API_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* ABI 1.0. Native CPU only, synchronous graph dispatch. Session/result tokens
 * are distinct opaque structs, never raw Rust pointers. Caller supplies actual
 * readable initialized memory and nonoverlapping writable output regions for
 * every declared byte/count range. Null/alignment/size/address arithmetic are
 * checked, but arbitrary foreign allocation validity cannot be proven.
 *
 * Graph/session weights are copied into owned parsed storage. The caller may
 * release input buffers immediately after session-create/run returns. Results
 * own their outputs independently of the session; release each token once.
 * No unsupported device or malformed graph falls back silently.
 */
typedef struct {uint64_t token;} aixr_graph_session_t;
typedef struct {uint64_t token;} aixr_graph_result_t;
typedef int32_t aixr_graph_status_t;
enum{
    AIXR_GRAPH_OK=0,AIXR_GRAPH_NULL=1,AIXR_GRAPH_INVALID=2,AIXR_GRAPH_HANDLE=3,
    AIXR_GRAPH_PARSE=4,AIXR_GRAPH_VALIDATION=5,AIXR_GRAPH_LIMIT=6,AIXR_GRAPH_UNSUPPORTED=7,
    AIXR_GRAPH_EXECUTION=8,AIXR_GRAPH_BOUNDS=9,AIXR_GRAPH_DTYPE=10,AIXR_GRAPH_TOO_SMALL=11,
    AIXR_GRAPH_OVERFLOW=12,AIXR_GRAPH_PANIC=13,AIXR_GRAPH_INTERNAL=14,AIXR_GRAPH_ALLOCATION=15,
    AIXR_GRAPH_ABI_MISMATCH=16,AIXR_GRAPH_BUSY=17
};
enum{AIXR_GRAPH_FORMAT_NONE=0,AIXR_GRAPH_FORMAT_JSON=1,AIXR_GRAPH_FORMAT_SAFETENSORS=2};
enum{AIXR_GRAPH_NATIVE_CPU=1};
enum{AIXR_GRAPH_F32=1,AIXR_GRAPH_F64=2};
typedef struct{
    size_t struct_size,max_graph_bytes,max_input_bytes,max_header_bytes,max_inputs,max_nodes,max_outputs;
    size_t max_rank,max_dim,max_elements,max_total_elements;
    uint64_t max_scalar_work;
    size_t max_result_bytes,max_trace_bytes;
} aixr_graph_config_t;
typedef struct{
    uint32_t dtype;size_t rank,elements,logical_bytes;
} aixr_graph_port_info_t;
typedef struct{
    size_t input_count,required_input_count,output_count,node_count;
    uint64_t estimated_scalar_work;
    size_t registered_logical_charge;
} aixr_graph_session_info_t;
typedef struct{
    uint32_t backend;uint8_t fallback_used;size_t output_count,node_count;
    uint64_t elapsed_host_ns;size_t logical_output_bytes,trace_bytes;
} aixr_graph_result_info_t;
typedef struct{
    size_t sessions,results,inflight,reserved_sessions,reserved_results,logical_charge_bytes;
} aixr_graph_registry_info_t;

uint32_t aixr_graph_abi_version(void);
aixr_graph_status_t aixr_graph_last_error_code(void);
aixr_graph_status_t aixr_graph_last_error_message(char *dst,size_t capacity,size_t *needed);
aixr_graph_status_t aixr_graph_config_default(aixr_graph_config_t *out);
aixr_graph_status_t aixr_graph_session_create(const uint8_t *graph,size_t graph_len,uint32_t weight_format,
    const uint8_t *weights,size_t weights_len,const aixr_graph_config_t *config,aixr_graph_session_t *out);
aixr_graph_status_t aixr_graph_session_release(aixr_graph_session_t session);
aixr_graph_status_t aixr_graph_session_info(aixr_graph_session_t session,aixr_graph_session_info_t *out);
/* Runtime inputs omit immutable weights and graph-inline values. */
aixr_graph_status_t aixr_graph_session_input_info(aixr_graph_session_t session,size_t index,aixr_graph_port_info_t *out);
aixr_graph_status_t aixr_graph_session_input_name(aixr_graph_session_t session,size_t index,char *out,size_t capacity,size_t *needed);
aixr_graph_status_t aixr_graph_session_input_shape(aixr_graph_session_t session,size_t index,size_t *out,size_t capacity,size_t *needed);
/* Backend must be AIXR_GRAPH_NATIVE_CPU; input format NONE means zero bytes. */
aixr_graph_status_t aixr_graph_session_run(aixr_graph_session_t session,uint32_t backend,uint32_t input_format,
    const uint8_t *input,size_t len,aixr_graph_result_t *out);

aixr_graph_status_t aixr_graph_result_release(aixr_graph_result_t result);
aixr_graph_status_t aixr_graph_result_info(aixr_graph_result_t result,aixr_graph_result_info_t *out);
/* Output indices follow graph declaration order. */
aixr_graph_status_t aixr_graph_result_output_info(aixr_graph_result_t result,size_t index,aixr_graph_port_info_t *out);
aixr_graph_status_t aixr_graph_result_output_name(aixr_graph_result_t result,size_t index,char *out,size_t capacity,size_t *needed);
aixr_graph_status_t aixr_graph_result_output_shape(aixr_graph_result_t result,size_t index,size_t *out,size_t capacity,size_t *needed);
aixr_graph_status_t aixr_graph_result_read_f32(aixr_graph_result_t result,size_t index,float *out,size_t capacity,size_t *needed);
aixr_graph_status_t aixr_graph_result_read_f64(aixr_graph_result_t result,size_t index,double *out,size_t capacity,size_t *needed);
/* Serialized JSON/SafeTensors and trace return exact byte counts (no trailing
 * NUL). Names and last-error text include trailing NUL in needed. All arrays
 * use NULL/zero capacity query. Too-small buffers leave destination untouched
 * and update needed. Handle results stay unchanged on error. */
aixr_graph_status_t aixr_graph_result_data(aixr_graph_result_t result,uint32_t format,uint8_t *out,size_t cap,size_t *needed);
aixr_graph_status_t aixr_graph_result_trace(aixr_graph_result_t result,uint8_t *out,size_t cap,size_t *needed);
aixr_graph_status_t aixr_graph_registry_info(aixr_graph_registry_info_t *out);
#ifdef __cplusplus
}
#endif
#endif
