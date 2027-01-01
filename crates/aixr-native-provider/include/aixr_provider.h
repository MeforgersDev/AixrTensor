#ifndef AIXR_NATIVE_PROVIDER_H
#define AIXR_NATIVE_PROVIDER_H
#include <stdint.h>
#include <stddef.h>
#if defined(_WIN32)
#define AIXR_EXPORT __declspec(dllexport)
#else
#define AIXR_EXPORT __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
#define AIXR_PROVIDER_V1 1u
#define AIXR_HOST_CPU 1u
#define AIXR_DENSE_C 1u
#define AIXR_F32 1u
#define AIXR_I32 2u
#define AIXR_ADD 1u
#define AIXR_MUL 2u
#define AIXR_RELU 3u
#define AIXR_MATMUL 4u
#define AIXR_SUCCESS 0
#define AIXR_UNSUPPORTED 1
#define AIXR_CANCELLED 2
#define AIXR_FAILURE 3
/* All memory is caller borrowed for a synchronous callback. No pointer,
 * descriptor, cancel context or buffer may be retained after return.
 * Plugin factory state must permit cross-thread move/execution and its
 * callbacks are serialized by host. Query must be capability-only and
 * must not retain references. Output is unpublished
 * on any nonzero return; plugin must never write inputs. */
typedef struct {
    uint32_t size, dtype, device, layout;
    uint32_t rank, reserved;
    uint64_t dims[8], elements;
} aixr_provider_tensor_v1;
typedef struct {
    uint32_t size, operation, input_count, reserved;
    aixr_provider_tensor_v1 inputs[2], output;
} aixr_provider_query_v1;
typedef int32_t (*aixr_provider_cancel_v1)(void*);
typedef struct {
    uint32_t size, reserved;
    const aixr_provider_query_v1 *query;
    const void *inputs[2];
    void *output;
    uint64_t input_bytes[2], output_bytes;
    aixr_provider_cancel_v1 cancelled;
    void *cancel_context;
} aixr_provider_call_v1;
typedef struct {
    uint32_t size, abi, device, layout;
    uint64_t dtype_mask, op_mask, max_elements;
    uint32_t max_rank, reserved;
    uint8_t identity[64]; /* NUL-terminated printable ASCII, stable ID */
    void *(*create)(void);
    void (*destroy)(void*);
    int32_t (*query)(void*,const aixr_provider_query_v1*);
    int32_t (*execute)(void*,const aixr_provider_call_v1*);
} aixr_provider_api_v1;
/* Exported symbol receives requested ABI and table size. Table must be
 * immutable and live until library unload. Null rejects negotiation. */
AIXR_EXPORT const aixr_provider_api_v1 *aixr_provider_get_api_v1(uint32_t,uint32_t);
#ifdef __cplusplus
}
#endif
#endif
