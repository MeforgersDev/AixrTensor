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

/* CPU F16/BF16/F32/F64, I8/I16/I32/I64, U8/U16/U32/U64,
 * complex32 (half/BF16 pairs), complex64/complex128, BOOL8; explicit independent copies by default.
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
/* Transactional managed batch (1..256, aggregate 128 MiB logical limit).
 * Distinct live source tokens and disjoint arrays/backings are required.
 * Pre-acquisition duplicate/array/prefix errors leave slots unchanged.
 * After acquisition all source slots are cleared and all deleters called
 * once; any later failure leaves all output slots unchanged. */
aixr_dlpack_status_t aixr_dlpack_import_versioned_batch(DLManagedTensorVersioned **sources,const size_t *backing_bytes,size_t count,aixr_dlpack_tensor_t *output);
/* Pointer-free, non-consuming validated metadata snapshot, no payload read. */
typedef struct {
    uint32_t major,minor; uint64_t flags; DLDataType dtype; uint32_t rank;
    int64_t shape[64],strides[64];
    uint64_t elements,logical_bytes,backing_bytes,byte_offset,min_byte,max_end;
} aixr_dlpack_descriptor_info_t;
aixr_dlpack_status_t aixr_dlpack_inspect_versioned_batch(DLManagedTensorVersioned *const *sources,const size_t *backing_bytes,size_t count,aixr_dlpack_descriptor_info_t *output);
/* Atomic release: stale/foreign/duplicate token means none released. */
aixr_dlpack_status_t aixr_dlpack_release_batch(const aixr_dlpack_tensor_t *handles,size_t count);
/* Opt-in negotiation, versioned only. Modes 1/2 require caller-guaranteed
 * immutable readable producer backing and thread-safe deleter callable on
 * ANY thread through final native handle or exported read-only alias.
 * Flags alone cannot verify this. Mode 1 may make a copy; mode 2 rejects
 * non-read-only imports and producer IS_COPIED tokens. Copy remains default.
 * Aliased export preserves data pointer, signed strides and byte_offset,
 * carries READ_ONLY and no new IS_COPIED flag. Consumer MUST NOT mutate.
 * Owned native tensors never expose managed raw storage; require-no-copy export fails. Scoped readonly loans are a separate synchronous API. */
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
aixr_dlpack_status_t aixr_dlpack_tensor_read_i8(aixr_dlpack_tensor_t tensor,int8_t *out,size_t capacity,size_t *required);
aixr_dlpack_status_t aixr_dlpack_tensor_read_i16(aixr_dlpack_tensor_t tensor,int16_t *out,size_t capacity,size_t *required);
aixr_dlpack_status_t aixr_dlpack_tensor_read_u16(aixr_dlpack_tensor_t tensor,uint16_t *out,size_t capacity,size_t *required);
aixr_dlpack_status_t aixr_dlpack_tensor_read_u32(aixr_dlpack_tensor_t tensor,uint32_t *out,size_t capacity,size_t *required);
aixr_dlpack_status_t aixr_dlpack_tensor_read_u64(aixr_dlpack_tensor_t tensor,uint64_t *out,size_t capacity,size_t *required);
/* Compact float readers copy exact native-endian 16-bit payloads. */
aixr_dlpack_status_t aixr_dlpack_tensor_read_f16_bits(aixr_dlpack_tensor_t tensor,uint16_t *out,size_t capacity,size_t *required);
aixr_dlpack_status_t aixr_dlpack_tensor_read_bf16_bits(aixr_dlpack_tensor_t tensor,uint16_t *out,size_t capacity,size_t *required);
typedef struct { uint16_t re_bits,im_bits; } aixr_dlpack_complex32_t;
aixr_dlpack_status_t aixr_dlpack_tensor_read_complex32(aixr_dlpack_tensor_t tensor,aixr_dlpack_complex32_t *out,size_t capacity,size_t *required);
aixr_dlpack_status_t aixr_dlpack_tensor_read_bcomplex32(aixr_dlpack_tensor_t tensor,aixr_dlpack_complex32_t *out,size_t capacity,size_t *required);
typedef struct { float re,im; } aixr_dlpack_complex64_t;
typedef struct { double re,im; } aixr_dlpack_complex128_t;
aixr_dlpack_status_t aixr_dlpack_tensor_read_complex64(aixr_dlpack_tensor_t tensor,aixr_dlpack_complex64_t *out,size_t capacity,size_t *required);
aixr_dlpack_status_t aixr_dlpack_tensor_read_complex128(aixr_dlpack_tensor_t tensor,aixr_dlpack_complex128_t *out,size_t capacity,size_t *required);
/* Separate BOOL8 reader; exact canonical 0/1 bytes, not U8 dtype coercion. */
aixr_dlpack_status_t aixr_dlpack_tensor_read_bool(aixr_dlpack_tensor_t tensor,uint8_t *out,size_t capacity,size_t *required);
/* Native exact-width computation. Inputs retain ownership, successful output
 * is a new numeric handle. Error leaves output unchanged. */
enum {AIXR_DL_CHECKED=0,AIXR_DL_SATURATING=1,AIXR_DL_WRAPPING=2};
enum {AIXR_DL_ADD=0,AIXR_DL_SUB=1,AIXR_DL_MUL=2,AIXR_DL_DIV=3,AIXR_DL_REM=4,AIXR_DL_MIN=5,AIXR_DL_MAX=6};
enum {AIXR_DL_SUM_REDUCE=0,AIXR_DL_PRODUCT_REDUCE=1,AIXR_DL_MIN_REDUCE=2,AIXR_DL_MAX_REDUCE=3};
aixr_dlpack_status_t aixr_dlpack_integer_binary(aixr_dlpack_tensor_t a,aixr_dlpack_tensor_t b,int32_t op,int32_t policy,aixr_dlpack_tensor_t *out);
aixr_dlpack_status_t aixr_dlpack_integer_reduce(aixr_dlpack_tensor_t a,int32_t axis,int32_t op,int32_t policy,aixr_dlpack_tensor_t *out);
aixr_dlpack_status_t aixr_dlpack_integer_matmul(aixr_dlpack_tensor_t a,aixr_dlpack_tensor_t b,int32_t policy,aixr_dlpack_tensor_t *out);
aixr_dlpack_status_t aixr_dlpack_compact_matmul(aixr_dlpack_tensor_t a,aixr_dlpack_tensor_t b,aixr_dlpack_tensor_t *out);
aixr_dlpack_status_t aixr_dlpack_complex_binary(aixr_dlpack_tensor_t a,aixr_dlpack_tensor_t b,int32_t op,aixr_dlpack_tensor_t *out);
/* Native-only exchange table. Not upstream Python DLPackExchangeAPI:
 * the PyObject callbacks and Python capsule discovery are unsupported.
 * Allocator callback follows official DLPackManagedTensorAllocator ABI.
 * Consumers call discovery with exact major/minimum minor, minimum table
 * size and required capability bits, then inspect immutable returned table. */
#define AIXR_DL_CAP_CPU_ALLOCATOR (UINT64_C(1)<<0)
#define AIXR_DL_CAP_VERSIONED_COPY (UINT64_C(1)<<1)
#define AIXR_DL_CAP_FOREIGN_READ_ONLY (UINT64_C(1)<<2)
#define AIXR_DL_CAP_NATIVE_INTEGER (UINT64_C(1)<<3)
#define AIXR_DL_CAP_NATIVE_COMPACT_FLOAT (UINT64_C(1)<<4)
#define AIXR_DL_CAP_NATIVE_COMPLEX (UINT64_C(1)<<5)
#define AIXR_DL_CAP_C_LAYOUT (UINT64_C(1)<<6)
#define AIXR_DL_CAP_LEGACY_COPY (UINT64_C(1)<<7)
#define AIXR_DL_CAP_GPU (UINT64_C(1)<<8)
#define AIXR_DL_CAP_PYTHON_EXCHANGE (UINT64_C(1)<<9)
#define AIXR_DL_CAP_KNOWN_EXTENT (UINT64_C(1)<<10)
typedef struct {
    DLPackVersion version;
    size_t struct_size;
    DLPackVersion managed_version;
    uint64_t capabilities;
    DLPackManagedTensorAllocator allocate;
    int (*current_work_stream)(int32_t,int32_t,void **);
    aixr_dlpack_status_t (*import_versioned)(DLManagedTensorVersioned **,size_t,int32_t,aixr_dlpack_tensor_t *);
    aixr_dlpack_status_t (*export_versioned)(aixr_dlpack_tensor_t,int32_t,DLManagedTensorVersioned **);
    aixr_dlpack_status_t (*release_managed)(DLManagedTensorVersioned **);
    aixr_dlpack_status_t (*release_tensor)(aixr_dlpack_tensor_t);
    uint8_t (*dtype_supported)(DLDevice,DLDataType);
    aixr_dlpack_status_t (*import_self_allocated)(DLManagedTensorVersioned **,int32_t,aixr_dlpack_tensor_t *);
    aixr_dlpack_status_t (*abi_layout)(aixr_dlpack_layout_t *);
} aixr_dlpack_native_exchange_t;
const aixr_dlpack_native_exchange_t *aixr_dlpack_native_exchange(uint32_t major,uint32_t min_minor,size_t min_size,uint64_t required_caps);
/* Known producer only; no caller extent. Unknown source remains owned by
 * caller and is not dereferenced. Known-but-malformed source consumed and
 * original producer callback reclaimed. Unique-token rule still required. */
aixr_dlpack_status_t aixr_dlpack_import_self_allocated(DLManagedTensorVersioned **source,int32_t mode,aixr_dlpack_tensor_t *out);
int aixr_dlpack_allocate_managed(DLTensor *prototype,DLManagedTensorVersioned **out,void *error_ctx,void (*set_error)(void *,const char *,const char *));
int aixr_dlpack_cpu_current_work_stream(int32_t device_type,int32_t device_id,void **out);
uint8_t aixr_dlpack_dtype_supported(DLDevice device,DLDataType dtype);
/* Direct native consumer of a genuine foreign DLPackExchangeAPIHeader chain.
 * Unlike aixr_dlpack_native_exchange, this is the official ABI. Traversed
 * headers and selected 1.4 table must be live immutable readable storage,
 * all callback addresses valid, required callbacks present. Max 16 links;
 * unsupported version/cycles reject, no Python-object callback is invoked.
 * On success info describes the selected official table, not a new provider. */
typedef struct {
    DLPackVersion version;
    uint32_t links_examined,has_borrow_object;
    size_t header_size,table_size,prev_api_offset,allocator_offset,
           from_object_offset,to_object_offset,borrow_object_offset,stream_offset;
} aixr_dlpack_official_info_t;
aixr_dlpack_status_t aixr_dlpack_official_exchange_info(const DLPackExchangeAPIHeader *header,
    uint32_t min_minor,aixr_dlpack_official_info_t *out);
/* Requests a genuinely allocated compact CPU0 tensor through the selected
 * official allocator, copies the caller's exact scalar payload to it, then
 * imports an independent native copy and releases the producer token once.
 * Only prototype device/dtype/ndim/shape fields need initialization.
 * Callbacks must execute synchronously, never unwind/retain prototype
 * pointers. A non-NULL result must be a unique live managed token, including
 * contradictory error returns. Foreign allocator guarantees true readable
 * metadata and actual writable distinct extent; C ABI cannot prove arbitrary
 * addresses. Successful result is an opaque Aixr handle; failure leaves out
 * unchanged. Foreign non-compact, readonly, wrong shape/dtype, unsupported
 * GPU or incompatible version is rejected. No Python runtime required. */
aixr_dlpack_status_t aixr_dlpack_official_copy_cpu(const DLPackExchangeAPIHeader *header,
    uint32_t min_minor,const DLTensor *prototype,const uint8_t *source,size_t source_bytes,
    aixr_dlpack_tensor_t *out);
/* Explicit synchronous copy/scatter to an exclusively borrowed writable CPU
 * versioned destination. Exact source dtype/shape, checked signed strides,
 * injective scalar ranges and supplied true extent are mandatory; readonly,
 * unsupported flags, broadcast aliases and borrowed source handles reject.
 * Destination storage/metadata must be live, distinct, writable, and no
 * retained aliases/concurrent accesses may exist. The descriptor and deleter
 * are never consumed and validation failure makes no payload write.
 * Native source is retained, no native writable pointer escapes. */
aixr_dlpack_status_t aixr_dlpack_tensor_copy_into_versioned(aixr_dlpack_tensor_t source,
    DLManagedTensorVersioned *dest,size_t backing_bytes);


/* Exclusive retained writable foreign backing. Adoption consumes the producer
 * token, with the same slot rules as ordinary import. Producer and all aliases
 * must relinquish access until original deleter runs. The version is an
 * optimistic alias ticket: write/rebind advances it; stale requests fail.
 * Snapshot returns an independent owned tensor. Concurrent/busy operations
 * reject; no writable address is exposed. Rebind changes logical view only,
 * and must fit actual original extent without aliasing element ranges. */
aixr_dlpack_status_t aixr_dlpack_retained_adopt(DLManagedTensorVersioned **source,size_t extent,aixr_dlpack_tensor_t *out);
aixr_dlpack_status_t aixr_dlpack_retained_version(aixr_dlpack_tensor_t h,uint64_t *out);
aixr_dlpack_status_t aixr_dlpack_retained_snapshot(aixr_dlpack_tensor_t h,uint64_t version,aixr_dlpack_tensor_t *out);
aixr_dlpack_status_t aixr_dlpack_retained_write(aixr_dlpack_tensor_t h,uint64_t version,aixr_dlpack_tensor_t source,uint64_t *next);
aixr_dlpack_status_t aixr_dlpack_retained_rebind(aixr_dlpack_tensor_t h,uint64_t version,const size_t *shape,const int64_t *strides,size_t rank,uint64_t offset,uint64_t *next);
/* Atomically replace actual producer allocation with same dtype, checked
 * new geometry and true extent. Old deleter runs outside locks. Candidate
 * is consumed after stable prefix acquisition even on later rejection. */
aixr_dlpack_status_t aixr_dlpack_retained_replace(aixr_dlpack_tensor_t h,uint64_t expected,DLManagedTensorVersioned **source,size_t extent,uint64_t *next);
aixr_dlpack_status_t aixr_dlpack_retained_release(aixr_dlpack_tensor_t h);
/* Synchronous read-only descriptor loan; the descriptor, shape, strides and
 * payload pointers cannot be retained or written. No managed ownership
 * transfer and no deleter. Noncontiguous or foreign-backed handles reject.
 * Same-handle recursive calls reject; concurrent release is safe. */
typedef int32_t (*aixr_dlpack_loan_fn)(void *,const DLTensor *);
aixr_dlpack_status_t aixr_dlpack_with_readonly_loan(aixr_dlpack_tensor_t h,void *ctx,aixr_dlpack_loan_fn callback);

/* Versioned immutable registry of compiled native mixed-argument callables.
 * TENSOR/I64/F64 use bits (opaque token or exact scalar representation).
 * BYTES uses pointer and length, zero bits; all reserved fields zero.
 * Signature result_dtype 1=I64, 2=F64.
 * Masked affine: mask[i]==1 computes scale*x+bias, else preserves x.
 * I64 widens the expression then checks range, F64 uses fused multiply-add.
 * Input remains live, output is a new owned tensor. Failure leaves out intact. */
enum {AIXR_DL_CALL_I64_MASKED_AFFINE=1,AIXR_DL_CALL_F64_MASKED_AFFINE=2};
enum {AIXR_DL_ARG_TENSOR=1,AIXR_DL_ARG_I64=2,AIXR_DL_ARG_F64=3,AIXR_DL_ARG_BYTES=4};
typedef struct {uint32_t tag,reserved;uint64_t bits;const uint8_t *bytes;size_t length;} aixr_dlpack_call_arg_t;
typedef struct {uint32_t version,id,arity,result_dtype,tags[4];} aixr_dlpack_call_signature_t;
aixr_dlpack_status_t aixr_dlpack_callable_signature(uint32_t id,aixr_dlpack_call_signature_t *out);
aixr_dlpack_status_t aixr_dlpack_callable_invoke(uint32_t id,const aixr_dlpack_call_arg_t *args,size_t count,aixr_dlpack_tensor_t *out);

/* Native managed-port request. Input port IDs 0=tensor,1=scale,2=bias,
 * 3=byte mask; unique exactly once, any order. Prepare retains input owner
 * and byte payload, validates output geometry and reserves exclusive output.
 * Start executes actual native callable on a worker. Commit updates output
 * bytes, view and version atomically against cancellation. Failed/cancelled
 * requests leave destination unchanged. Release/write/rebind of output
 * reject during reservation. Request release requires terminal phase.
 * Wait reports current phase after timeout; error is native status on failure. */
enum {AIXR_DL_REQ_PREPARED=1,AIXR_DL_REQ_RUNNING=2,AIXR_DL_REQ_SUCCEEDED=3,AIXR_DL_REQ_FAILED=4,AIXR_DL_REQ_CANCELLED=5};
typedef struct {uint32_t port,reserved;aixr_dlpack_call_arg_t arg;} aixr_dlpack_port_arg_t;
typedef struct {aixr_dlpack_tensor_t handle;uint64_t version;const size_t *shape;const int64_t *strides;size_t rank;uint64_t offset;} aixr_dlpack_output_port_t;
typedef struct {uint32_t phase;int32_t error;uint64_t output_version;} aixr_dlpack_request_info_t;
aixr_dlpack_status_t aixr_dlpack_request_prepare(uint32_t id,const aixr_dlpack_port_arg_t *ports,size_t count,const aixr_dlpack_output_port_t *output,aixr_dlpack_tensor_t *out);
aixr_dlpack_status_t aixr_dlpack_request_start(aixr_dlpack_tensor_t h);
aixr_dlpack_status_t aixr_dlpack_request_cancel(aixr_dlpack_tensor_t h);
aixr_dlpack_status_t aixr_dlpack_request_wait(aixr_dlpack_tensor_t h,uint32_t timeout_ms,aixr_dlpack_request_info_t *out);
aixr_dlpack_status_t aixr_dlpack_request_release(aixr_dlpack_tensor_t h);

/* Native loader opt-in. Before the first handle allocation, supply a
 * nonzero host-managed epoch <= 0xffffff, never reused across plugin loads.
 * All DLPack tensor, retained and request tokens then include the epoch.
 * Without initialization, tokens retain process-local legacy scope.
 * Release all managed objects/jobs and callbacks before unloading; no
 * function pointer or managed descriptor may survive module lifetime. */
aixr_dlpack_status_t aixr_dlpack_initialize_epoch(uint32_t epoch);

#ifdef __cplusplus
}
#endif
#endif
