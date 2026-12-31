#ifndef AIXR_DLPACK_H
#define AIXR_DLPACK_H
#include <stdint.h>
#include <stddef.h>
/* Use the official DLPack v1.4 or ABI-compatible managed header.
 * The crate does not vendor the upstream header or implementation. */
#include <dlpack/dlpack.h>
#ifdef __cplusplus
extern "C" {
#endif

/* CPU F32/F64/I32/I64/U8/BOOL8, explicit independent copies by default.
 * BOOL8 supports canonical byte representations 0 and 1; other bytes fail.
 * The producer descriptor/data/shape/stride pointers and callback must be
 * genuinely valid and live; no portable ABI can validate arbitrary addresses
 * or foreign allocation ownership. Supply a truthful accessible byte extent
 * measured from DLTensor.data. No writes or concurrent mutation during import.
 * Managed input slot is consumed (set NULL) once its stable ownership prefix
 * has been acquired, even if version/shape/device/range validation fails later.
 * On pre-acquisition null/alignment/output-slot failure, source remains owned
 * by caller. Deleter, if provided, runs exactly once and must not unwind.
 * Output slots must not alias input slots, retained producer backing/metadata,
 * or overwrite another owned result.
 * Release helpers on the same cleared slot are idempotent; never call a
 * deleter twice via duplicate dangling token copies.
 */
typedef struct {uint64_t token;} aixr_dlpack_tensor_t;
typedef int32_t aixr_dlpack_status_t;
enum {
    AIXR_DL_OK=0,AIXR_DL_NULL=1,AIXR_DL_ALIGNMENT=2,AIXR_DL_RANK=3,
    AIXR_DL_SHAPE=4,AIXR_DL_DEVICE=5,AIXR_DL_DTYPE=6,AIXR_DL_VERSION=7,
    AIXR_DL_FLAGS=8,AIXR_DL_STRIDE=9,AIXR_DL_BOUNDS=10,AIXR_DL_OVERFLOW=11,
    AIXR_DL_LIMIT=12,AIXR_DL_ALLOCATION=13,AIXR_DL_HANDLE=14,
    AIXR_DL_BUFFER_TOO_SMALL=15,AIXR_DL_NATIVE=16,AIXR_DL_PANIC=17,AIXR_DL_DATA=18,AIXR_DL_COPY_REQUIRED=19
};

typedef struct {
    size_t tensor_size,tensor_align,legacy_size,versioned_size;
    size_t data_offset,device_offset,ndim_offset,dtype_offset,shape_offset,strides_offset,byte_offset_offset;
    size_t legacy_deleter_offset,versioned_deleter_offset,versioned_flags_offset,versioned_tensor_offset;
} aixr_dlpack_layout_t;

uint32_t aixr_dlpack_abi_version(void);
aixr_dlpack_status_t aixr_dlpack_abi_layout(aixr_dlpack_layout_t *out);
aixr_dlpack_status_t aixr_dlpack_last_error_code(void);
aixr_dlpack_status_t aixr_dlpack_last_error_message(char *dst,size_t capacity,size_t *required);
aixr_dlpack_status_t aixr_dlpack_import_legacy_copy(DLManagedTensor **source,size_t backing_bytes,aixr_dlpack_tensor_t *out);
aixr_dlpack_status_t aixr_dlpack_import_versioned_copy(DLManagedTensorVersioned **source,size_t backing_bytes,aixr_dlpack_tensor_t *out);
/* Opt-in negotiation, versioned only. Modes 1/2 require caller-guaranteed
 * immutable readable producer backing and thread-safe deleter callable on
 * ANY thread through final native handle or exported read-only alias.
 * Flags alone cannot verify this. Mode 1 may make a copy; mode 2 rejects
 * non-read-only imports and producer IS_COPIED tokens. Copy remains default.
 * Aliased export preserves data pointer, signed strides and byte_offset,
 * carries READ_ONLY and no new IS_COPIED flag. Consumer MUST NOT mutate.
 * Owned native tensors never expose raw storage; require-no-copy export fails. */
enum { AIXR_DL_COPY=0,AIXR_DL_PREFER_NO_COPY=1,AIXR_DL_REQUIRE_NO_COPY=2 };
aixr_dlpack_status_t aixr_dlpack_import_versioned(DLManagedTensorVersioned **source,size_t backing_bytes,int32_t mode,aixr_dlpack_tensor_t *out);
aixr_dlpack_status_t aixr_dlpack_export_versioned(aixr_dlpack_tensor_t tensor,int32_t mode,DLManagedTensorVersioned **out);
aixr_dlpack_status_t aixr_dlpack_tensor_is_borrowed(aixr_dlpack_tensor_t tensor,uint8_t *out);
/* Export returns an independent producer-owned writable CPU copy, explicit
 * compact strides, 256-byte-aligned nonempty data, NULL data for empty tensors.
 * Versioned export sets IS_COPIED. No immutable native storage pointer escapes.
 */
aixr_dlpack_status_t aixr_dlpack_export_legacy_copy(aixr_dlpack_tensor_t tensor,DLManagedTensor **out);
aixr_dlpack_status_t aixr_dlpack_export_versioned_copy(aixr_dlpack_tensor_t tensor,DLManagedTensorVersioned **out);
aixr_dlpack_status_t aixr_dlpack_release_legacy(DLManagedTensor **slot);
aixr_dlpack_status_t aixr_dlpack_release_versioned(DLManagedTensorVersioned **slot);
aixr_dlpack_status_t aixr_dlpack_tensor_release(aixr_dlpack_tensor_t tensor);
aixr_dlpack_status_t aixr_dlpack_tensor_read_f32(aixr_dlpack_tensor_t tensor,float *out,size_t capacity,size_t *required);
aixr_dlpack_status_t aixr_dlpack_tensor_read_f64(aixr_dlpack_tensor_t tensor,double *out,size_t capacity,size_t *required);
aixr_dlpack_status_t aixr_dlpack_tensor_read_i32(aixr_dlpack_tensor_t tensor,int32_t *out,size_t capacity,size_t *required);
aixr_dlpack_status_t aixr_dlpack_tensor_read_i64(aixr_dlpack_tensor_t tensor,int64_t *out,size_t capacity,size_t *required);
aixr_dlpack_status_t aixr_dlpack_tensor_read_u8(aixr_dlpack_tensor_t tensor,uint8_t *out,size_t capacity,size_t *required);
/* Separate BOOL8 reader; exact canonical 0/1 bytes, not U8 dtype coercion. */
aixr_dlpack_status_t aixr_dlpack_tensor_read_bool(aixr_dlpack_tensor_t tensor,uint8_t *out,size_t capacity,size_t *required);
#ifdef __cplusplus
}
#endif
#endif
