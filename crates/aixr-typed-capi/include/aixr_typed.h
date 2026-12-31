#ifndef AIXR_TYPED_H
#define AIXR_TYPED_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef int32_t aixr_typed_status;
typedef struct { uint64_t token; } aixr_typed_context;
typedef struct { uint64_t token; } aixr_typed_tensor;
typedef struct { size_t handles, logical_bytes, limit_bytes; } aixr_typed_stats;
typedef struct { uint32_t dtype; size_t rank, elements, bytes; } aixr_typed_info_t;
enum { AIXR_TYPED_OK=0, AIXR_TYPED_NULL=1, AIXR_TYPED_ARGUMENT=2,
    AIXR_TYPED_HANDLE=3, AIXR_TYPED_SHAPE=4, AIXR_TYPED_DTYPE=5,
    AIXR_TYPED_BOUNDS=6, AIXR_TYPED_OVERFLOW=7, AIXR_TYPED_LIMIT=8,
    AIXR_TYPED_ALLOCATION=9, AIXR_TYPED_UNSUPPORTED=10, AIXR_TYPED_SMALL=11,
    AIXR_TYPED_ABI_MISMATCH=12, AIXR_TYPED_PANIC=13, AIXR_TYPED_INTERNAL=14 };
enum { AIXR_TYPED_I32=1, AIXR_TYPED_I64=2, AIXR_TYPED_U8=3,
    AIXR_TYPED_BOOL=4, AIXR_TYPED_F32=5, AIXR_TYPED_F64=6 };
enum { AIXR_TYPED_CHECKED=0, AIXR_TYPED_SATURATING=1, AIXR_TYPED_WRAPPING=2 };
enum { AIXR_TYPED_ADD=0, AIXR_TYPED_SUB=1, AIXR_TYPED_MUL=2, AIXR_TYPED_DIV=3,
    AIXR_TYPED_REM=4, AIXR_TYPED_MIN=5, AIXR_TYPED_MAX=6 };
enum { AIXR_TYPED_EQ=0, AIXR_TYPED_NE=1, AIXR_TYPED_LT=2, AIXR_TYPED_LE=3,
    AIXR_TYPED_GT=4, AIXR_TYPED_GE=5 };
enum { AIXR_TYPED_AND=0, AIXR_TYPED_OR=1, AIXR_TYPED_XOR=2 };
enum { AIXR_TYPED_SUM=0, AIXR_TYPED_PRODUCT=1, AIXR_TYPED_REDUCE_MIN=2, AIXR_TYPED_REDUCE_MAX=3 };
/* CPU only. All data copies are native-endian, aligned to the corresponding C
 * scalar type; Boolean data MUST be uint8_t bytes 0 or 1 (not arbitrary bool
 * representations). Caller must ensure true allocated, initialized readable
 * or writable extents, alignment, lifetime, and nonoverlap of inputs/outputs.
 * The library cannot validate arbitrary foreign addresses. Zero length may
 * be null. All handles are tokens, never pointers; don't dereference tokens.
 * Outputs are unchanged on errors except documented length queries.
 * Error text UTF-8 NUL terminated; length includes NUL. */
uint32_t aixr_typed_abi_version(void);
aixr_typed_status aixr_typed_last_error(uint8_t*, size_t, size_t*);
aixr_typed_status aixr_typed_context_create(size_t, aixr_typed_context*);
aixr_typed_status aixr_typed_context_release(aixr_typed_context);
aixr_typed_status aixr_typed_context_stats(aixr_typed_context, aixr_typed_stats*);
aixr_typed_status aixr_typed_create(aixr_typed_context, uint32_t, const size_t*, size_t,
    const void*, size_t, aixr_typed_tensor*);
aixr_typed_status aixr_typed_release(aixr_typed_context, aixr_typed_tensor);
aixr_typed_status aixr_typed_retain(aixr_typed_context, aixr_typed_tensor, aixr_typed_tensor*);
aixr_typed_status aixr_typed_info(aixr_typed_context, aixr_typed_tensor, aixr_typed_info_t*);
/* shape length/capacity in size_t elements, read length/capacity in BYTES.
 * Null destination with zero capacity queries length. Insufficient capacity
 * leaves destination untouched and reports required length. Read requires
 * exact dtype; no reinterpret or implicit conversion. */
aixr_typed_status aixr_typed_shape(aixr_typed_context, aixr_typed_tensor, size_t*, size_t, size_t*);
aixr_typed_status aixr_typed_read(aixr_typed_context, aixr_typed_tensor, uint32_t, void*, size_t, size_t*);
/* Integer narrowing obeys policy; integer<->float exact conversions reject
 * fractional, nonfinite, out-of-range or precision loss. F32/F64 conversion
 * follows native core rounding. Bool->0/1; integer->bool nonzero. No float->bool.
 * Policy selects integer-to-integer narrowing only; other casts are explicit
 * fixed semantics. Binary arithmetic requires equal dtype; float accepts
 * CHECKED only (IEEE semantics, not overflow detection); no float remainder.
 * Compare: integer only, logical/not: bool only. Reduce: integer only;
 * axis=-1 all elements, otherwise zero-based axis, eliminated from shape. */
aixr_typed_status aixr_typed_cast(aixr_typed_context, aixr_typed_tensor, uint32_t, uint32_t, aixr_typed_tensor*);
aixr_typed_status aixr_typed_arithmetic(aixr_typed_context, aixr_typed_tensor, aixr_typed_tensor, uint32_t, uint32_t, aixr_typed_tensor*);
aixr_typed_status aixr_typed_compare(aixr_typed_context, aixr_typed_tensor, aixr_typed_tensor, uint32_t, aixr_typed_tensor*);
aixr_typed_status aixr_typed_logical(aixr_typed_context, aixr_typed_tensor, aixr_typed_tensor, uint32_t, aixr_typed_tensor*);
aixr_typed_status aixr_typed_not(aixr_typed_context, aixr_typed_tensor, aixr_typed_tensor*);
aixr_typed_status aixr_typed_reduce(aixr_typed_context, aixr_typed_tensor, uint32_t, int64_t, uint32_t, aixr_typed_tensor*);
#ifdef __cplusplus
}
#endif
#endif
