#ifndef AIXR_C_API_H
#define AIXR_C_API_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* ABI 1.0: handles are nonzero, opaque numeric ownership tokens.
 * They are NEVER memory addresses. A tensor token is valid only in its context.
 * Release every owning tensor exactly once, or destroy its owning context.
 * A new handle from retain/views shares immutable storage. Destroy invalidates
 * all tokens in the context. Operations on the same context are serialized.
 *
 * POINTER CONTRACT: every nonempty foreign array must refer to initialized,
 * correctly aligned readable memory for the declared count, and writable
 * output arrays/objects must be valid and nonoverlapping with other parameters.
 * Do not free or mutate arrays concurrently with a call. The implementation
 * checks null, alignment, rank/length, and pointer-range arithmetic; no portable
 * C ABI can validate whether an arbitrary nonnull address is allocated.
 * NULL/zero-length arrays are accepted as documented. On error handle/metadata
 * result objects remain unchanged; array queries may update required_count.
 * No raw internal storage pointer is exposed.
 */

typedef uint64_t aixr_context_t;
typedef uint64_t aixr_tensor_t;
typedef int32_t aixr_status_t;
typedef uint32_t aixr_dtype_t;
#define AIXR_ABI_VERSION UINT32_C(0x00010000)
#define AIXR_INVALID_HANDLE UINT64_C(0)
#define AIXR_DTYPE_F32 UINT32_C(1)
#define AIXR_DTYPE_F64 UINT32_C(2)

enum {
    AIXR_OK=0, AIXR_NULL_POINTER=1, AIXR_INVALID_ARGUMENT=2,
    AIXR_HANDLE_ERROR=3, AIXR_SHAPE_ERROR=4, AIXR_DTYPE_ERROR=5,
    AIXR_BOUNDS_ERROR=6, AIXR_OVERFLOW=7, AIXR_LIMIT=8,
    AIXR_ALLOCATION=9, AIXR_UNSUPPORTED=10, AIXR_BUFFER_TOO_SMALL=11,
    AIXR_ABI_MISMATCH=12, AIXR_PANIC=13, AIXR_INTERNAL=14
};

typedef struct {
    size_t struct_size;             /* populate with aixr_context_config_default */
    size_t max_live_handles;
    size_t max_tensor_elements;
    size_t max_total_logical_bytes; /* sum per live handle, alias counts included */
    uint64_t max_matmul_scalar_work;
} aixr_context_config_t;

typedef struct {
    size_t live_handles;
    size_t charged_logical_bytes;
    size_t max_live_handles;
    size_t max_tensor_elements;
    size_t max_total_logical_bytes;
    uint64_t max_matmul_scalar_work;
} aixr_context_stats_t;

typedef struct {
    aixr_dtype_t dtype;
    size_t rank;
    size_t elements;
    size_t logical_bytes;
    size_t storage_bytes;
    uint8_t contiguous; /* 0 or 1 */
} aixr_tensor_info_t;

/* Error message is thread-local and copied to caller memory, no free required.
 * Last-error getters do not clear it; ordinary successful calls clear it.
 * Message query (NULL, 0, &required) reports NUL-inclusive byte size.
 * If capacity is insufficient, required is updated, destination untouched.
 * Status names refer to immutable static NUL-terminated strings.
 */
uint32_t aixr_abi_version(void);
aixr_status_t aixr_last_error_code(void);
const char *aixr_status_name(aixr_status_t status);
aixr_status_t aixr_last_error_message(char *dst, size_t capacity, size_t *required);

aixr_status_t aixr_context_config_default(aixr_context_config_t *out);
aixr_status_t aixr_context_create(const aixr_context_config_t *config, aixr_context_t *out);
aixr_status_t aixr_context_destroy(aixr_context_t ctx);
aixr_status_t aixr_context_stats(aixr_context_t ctx, aixr_context_stats_t *out);

/* Shapes/strides use size_t in row-major element order, not byte strides.
 * Rank zero is a scalar, exact data count one. A shape containing zero has no
 * elements. NULL shape is allowed only for rank zero. NULL data only for count
 * zero. Both creation entry points copy data; caller can release immediately.
 */
aixr_status_t aixr_tensor_create_f32(aixr_context_t ctx, const float *data, size_t count, const size_t *shape, size_t rank, aixr_tensor_t *out);
aixr_status_t aixr_tensor_create_f64(aixr_context_t ctx, const double *data, size_t count, const size_t *shape, size_t rank, aixr_tensor_t *out);
aixr_status_t aixr_tensor_full(aixr_context_t ctx, const size_t *shape, size_t rank, aixr_dtype_t dtype, double value, aixr_tensor_t *out);
aixr_status_t aixr_tensor_retain(aixr_context_t ctx, aixr_tensor_t tensor, aixr_tensor_t *out);
aixr_status_t aixr_tensor_release(aixr_context_t ctx, aixr_tensor_t tensor);
aixr_status_t aixr_tensor_info(aixr_context_t ctx, aixr_tensor_t tensor, aixr_tensor_info_t *out);

/* Array query convention: (NULL, 0, &required) reports length, in elements.
 * Insufficient capacity returns AIXR_BUFFER_TOO_SMALL, updates required,
 * and leaves destination unmodified. Typed read requires exact dtype.
 */
aixr_status_t aixr_tensor_shape(aixr_context_t ctx, aixr_tensor_t tensor, size_t *out, size_t capacity, size_t *required);
aixr_status_t aixr_tensor_strides(aixr_context_t ctx, aixr_tensor_t tensor, size_t *out, size_t capacity, size_t *required);
aixr_status_t aixr_tensor_read_f32(aixr_context_t ctx, aixr_tensor_t tensor, float *out, size_t capacity, size_t *required);
aixr_status_t aixr_tensor_read_f64(aixr_context_t ctx, aixr_tensor_t tensor, double *out, size_t capacity, size_t *required);
aixr_status_t aixr_tensor_get_f64(aixr_context_t ctx, aixr_tensor_t tensor, const size_t *indices, size_t rank, double *out);
aixr_status_t aixr_tensor_shares_storage(aixr_context_t ctx, aixr_tensor_t a, aixr_tensor_t b, uint8_t *out);

/* Immutable views; contiguous/cast may allocate explicitly. */
aixr_status_t aixr_tensor_reshape(aixr_context_t ctx, aixr_tensor_t tensor, const size_t *shape, size_t rank, aixr_tensor_t *out);
aixr_status_t aixr_tensor_broadcast_to(aixr_context_t ctx, aixr_tensor_t tensor, const size_t *shape, size_t rank, aixr_tensor_t *out);
aixr_status_t aixr_tensor_permute(aixr_context_t ctx, aixr_tensor_t tensor, const size_t *axes, size_t count, aixr_tensor_t *out);
aixr_status_t aixr_tensor_transpose(aixr_context_t ctx, aixr_tensor_t tensor, size_t a, size_t b, aixr_tensor_t *out);
aixr_status_t aixr_tensor_slice(aixr_context_t ctx, aixr_tensor_t tensor, size_t axis, size_t start, size_t end, size_t step, aixr_tensor_t *out);
aixr_status_t aixr_tensor_contiguous(aixr_context_t ctx, aixr_tensor_t tensor, aixr_tensor_t *out);
aixr_status_t aixr_tensor_cast(aixr_context_t ctx, aixr_tensor_t tensor, aixr_dtype_t dtype, aixr_tensor_t *out);

/* F64 promotion if either binary operand is F64. Matmul accepts vector,
 * rank-2 and broadcast batched matrix operands. Add/sub/mul/div broadcast.
 * Reduction keepdim must be 0 or 1; duplicate axes are rejected.
 */
aixr_status_t aixr_tensor_add(aixr_context_t ctx, aixr_tensor_t a, aixr_tensor_t b, aixr_tensor_t *out);
aixr_status_t aixr_tensor_sub(aixr_context_t ctx, aixr_tensor_t a, aixr_tensor_t b, aixr_tensor_t *out);
aixr_status_t aixr_tensor_mul(aixr_context_t ctx, aixr_tensor_t a, aixr_tensor_t b, aixr_tensor_t *out);
aixr_status_t aixr_tensor_div(aixr_context_t ctx, aixr_tensor_t a, aixr_tensor_t b, aixr_tensor_t *out);
aixr_status_t aixr_tensor_matmul(aixr_context_t ctx, aixr_tensor_t a, aixr_tensor_t b, aixr_tensor_t *out);
aixr_status_t aixr_tensor_neg(aixr_context_t ctx, aixr_tensor_t tensor, aixr_tensor_t *out);
aixr_status_t aixr_tensor_abs(aixr_context_t ctx, aixr_tensor_t tensor, aixr_tensor_t *out);
aixr_status_t aixr_tensor_relu(aixr_context_t ctx, aixr_tensor_t tensor, aixr_tensor_t *out);
aixr_status_t aixr_tensor_exp(aixr_context_t ctx, aixr_tensor_t tensor, aixr_tensor_t *out);
aixr_status_t aixr_tensor_log(aixr_context_t ctx, aixr_tensor_t tensor, aixr_tensor_t *out);
aixr_status_t aixr_tensor_sqrt(aixr_context_t ctx, aixr_tensor_t tensor, aixr_tensor_t *out);
aixr_status_t aixr_tensor_sum(aixr_context_t ctx, aixr_tensor_t tensor, const size_t *axes, size_t count, uint8_t keepdim, aixr_tensor_t *out);
aixr_status_t aixr_tensor_mean(aixr_context_t ctx, aixr_tensor_t tensor, const size_t *axes, size_t count, uint8_t keepdim, aixr_tensor_t *out);
aixr_status_t aixr_tensor_softmax(aixr_context_t ctx, aixr_tensor_t tensor, size_t axis, aixr_tensor_t *out);
#ifdef __cplusplus
}
#endif
#endif
