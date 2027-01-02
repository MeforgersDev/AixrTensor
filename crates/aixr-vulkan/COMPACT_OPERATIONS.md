# Native compact F16/BF16 execution

The Vulkan backend accepts `aixr_precision::CompactTensor` values already
encoded by AixrTensor's native IEEE codec. The compact upload path does not
decode into F32 buffers, does not reinterpret F16 as BF16, and does not
require shader 16-bit storage, FP16 arithmetic, native BF16 arithmetic,
cooperative matrices or any external tensor runtime.

## Storage and API

`upload_compact_tensor(&CompactTensor)` accepts contiguous logical rank-one
or rank-two tensors and retains the exact u16 encoding of every finite
supported value. Each pair of values becomes a u32 storage word (first
value in the low half); only a final odd value receives a zero high half.
Rows are not individually padded. `GpuCompactTensor` retains shape, dtype,
logical element count, payload byte count, packed word transfer count and
allocation size. Driver allocation alignment and the Vulkan zero-size
sentinel are separate from logical/transfer payload. Cloning shares the
allocation; opening another session does not.

`GpuCompactOperand::Compact(&GpuCompactTensor)` or
`GpuCompactOperand::F32(&GpuBuffer)` selects each operand's storage mode.
`compact_matmul_buffers(lhs,rhs,M,K,N)` computes [M,K] × [K,N] -> [M,N].
`compact_matvec_buffers(matrix,vector,M,K)` computes [M,K] × [K] -> [M].
Outputs are contiguous native F32 GpuBuffers. Both compact formats may
be mixed, or a single operand may be dense F32; all-dense products should
use normal matmul instead. Compact metadata must exactly match the logical
shape. A dense buffer has only a length, and explicit dimensions give its
shape. No implicit transpose, broadcasting, arbitrary strides or backend
fallback is performed. Empty outputs skip the product dispatch; K=0
produces +0 without accessing empty sentinels.

The compute shader uses shared 8×8 F32 tiles (512 B total), loads the compact
elements by packed word and half index, and decodes them directly into the
tile. F16 normals use IEEE exponent rebiasing, F16 subnormals normalize the
fraction into full F32 exponent/significand, and BF16 extends the u16 word
into the high half of F32. A precise separate F32 multiply and addition
accumulates increasing K in each output. The shader uses four SSBOs and eight
u32 parameter words [M,K,N,left_tag,right_tag,0,0,0]; tags 0/1/2 correspond
to F32/F16/BF16. All shape products, storage range, workgroup bounds and
context ownership are validated. No whole-operand dense expansion, native
low-precision multiplication, or hardware-specific speed claim is made.

## Precision, errors and measured transfer counters

Raw compact nonfinite encodings are rejected at upload. BF16 subnormal
encodings are explicitly unsupported (their F32 representations are
subnormal and cross-driver denormal arithmetic is not qualified). Every
finite F16 subnormal is a normal F32 value and is decoded by exact bit
conversion. BF16 normals including maximum finite values are supported
when the subsequent F32 computation remains finite. F32 underflow after
multiplication/accumulation, subnormal dense F32 input and signed-zero
arithmetic remain driver-dependent. No claim of full cross-device IEEE
behavior is made.

Dense F32 operands undergo native raw-bit finite scans. The eventual F32
output is also scanned; a nonfinite flag returns `Error::NonFinite`.
These correctness-first scans transfer only a 4-byte validation flag each,
not a tensor. An ordinary compact × compact operation uses two dispatches
(product and output scan), 48 parameter bytes, and four bytes of validation
download. A mixed product adds a dense input scan, 16 parameter bytes and
four flag bytes (for nonempty operands). All validation downloads are
included in the total `download_bytes` and separately reported in the
`validation_download_bytes` subset. No operand data transfers occur during
resident products. Explicit user readback transfers the F32 output.

## Source inspection and differences

Reference: llama.cpp/ggml at commit
[7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1),
MIT license, copyright 2023–2026 ggml authors. Inspected
[`ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp)
(extension and scalar storage declarations around lines 1–90 and block
load/accumulation paths), [`dequant_funcs.glsl`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs.glsl)
(`dequantize1`, `dequantize4`, non-native BF16 conversion around lines
24–65), and [`mul_mat_vec.comp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp)
(`iter_aligned_nonquant`, `accumulate`, vectorized dot on compact values).

Both backends compute with compact encodings rather than mandating a global
dense conversion. ggml includes native 16-bit storage types, optional BF16
and FP16/cooperative-matrix paths, vectorized loads and distinct matvec kernels.
AixrTensor's independent baseline uses only Vulkan 1.1 SSBO u32 storage,
raw bit decode, F32 tiled computation, and the same kernel for matvec.
No ggml source was copied or linked; no speed or feature-parity conclusion
is inferred.

## Verification

`cargo test --test vulkan_compact -- --ignored --test-threads=1 --nocapture`
requires a selected real ICD. Tests use an independent F64 mathematical
decoder and dense reference products and compare actual GPU readback to
AixrTensor CPU precision matmul with F32 accumulation. The fixtures cover
all compact format pairings, mixed dense/compact in both directions,
odd lengths and row/word crossings, exact F16 subnormal and BF16 finite
extreme encodings, vector operation, overflow, malformed shapes/foreign
buffers, empty inner dimensions and persistent storage transfer counters.
Software Vulkan correctness is not physical GPU qualification.

## Direct compact grouped-query attention

`VulkanBackend::compact_attention_buffers(query,key,value,shape,kv_batches,options)`
accepts any mix of resident F32 and packed F16/BF16 operands, with at least
one compact operand. The compact metadata is rank 2: Q [batches*Q,D],
K [kv_batches*K,D], V [kv_batches*K,Dv]. Adjacent Q groups share each KV
group; no K/V repetition or whole-buffer widening is performed. The output
is contiguous resident F32. Its operation uses the ordinary top-left causal
rule, optional shared/per-Q-group allow-mask and validated explicit or default
scale. All-masked or empty-key rows return zero. Compact format admission
rejects nonfinite encodings and BF16 subnormals as before.

`compact_attention.comp` decodes only the addressed lane from a packed word,
retains the F32 streaming reduction and online weighted-average semantics,
and dispatches one 64-lane workgroup per query/group/value tile. The six
storage descriptors and eight parameter words match the ordinary attention
ABI except additional operand tags in flags (Q bits 8:9, K 10:11, V 12:13)
and Q/KV group ratio in word seven. Output beyond 64 value columns
recomputes scores. The implementation has no dense Q×K buffer or
intermediate transfer. This is forward only, not an FP16 arithmetic or
hardware tensor-core claim.

Test: `cargo test --locked -p aixr-vulkan --test compact_attention -- --ignored --nocapture`
requires an actual ICD. It compares independent dense F64 results on the
explicitly decoded compact inputs, tests mixed operands, odd word boundaries,
GQA, mask and empty-key behavior, and checks exactly one native dispatch
with no tensor upload/readback in the call.

Observed software-device verification (Mesa llvmpipe 25.0.7): 24 native
dispatch cases, 9,990 scalar comparisons against independent F64, no
tensor staging/transfer during the operation, exactly 32 parameter bytes
per nonempty dispatch. The shader was compiled with glslang 15.2.0 and
validated with SPIRV-Tools 2025.1 targeting Vulkan 1.1; the archived
source and SPIR-V pass the SHA256 manifest. Physical hardware, half-precision
arithmetic acceleration, and backward kernels are not qualified here.

### Explicit resident bridges

`typed_f32_buffer` and `typed_f32_from_buffer` retain the same checked,
same-context immutable F32 backing; the latter adds checked canonical
shape metadata. They dispatch or transfer nothing. `compact_reshape`
checks rank one/two and exact count while retaining the same packed lease.
`GpuCompactTensor::shares_storage` compares native leases.
`copy_compact_tensor` explicitly copies canonical packed words in a
same-device transfer, and `download_compact_tensor` explicitly reads back
exact packed bits (rejecting invalid nonzero odd-tail padding), without
converting the numbers. No raw pointer or implicit transfer is exposed.

## General resident compact precision operations

`compact_binary_buffers` accepts equal-shape compact F16/BF16 tensors
(including mixed formats) and an explicit output format. Native add, subtract,
multiply, divide, maximum and minimum widen only the two lanes addressed
by each invocation, compute in F32, then encode an entire output packed
word using integer round-to-nearest-ties-to-even. Odd tails stay zero.
`compact_unary_buffer` uses the same path for neg, abs, ReLU, exp, log,
sqrt, tanh, sigmoid and SiLU. Comparisons are rejected because a Bool result
has different storage; broadcast is not implicit. Division by zero, invalid
log/sqrt domains, nonfinite or overflow encodings and nonzero BF16
subnormal output encodings reject. A separate native packed validation
dispatch checks every output word, transferring only one four-byte flag
to host; there is no widened intermediate tensor. Signed-zero choices for
extrema and transcendental rounding or F32 subnormal arithmetic are not
claimed bitwise portable across Vulkan drivers.

`compact_reduce_rows_buffer` accepts explicit contiguous row geometry
including flattened whole-tensor reductions. It uses the existing scaled,
compensated row reduction formula on direct packed loads and returns
F32 sum, mean, min, max or logsumexp; empty rows and numerical overflow
use the ordinary F32 row-reduction policy. `compact_sum_rows_buffer` is
the sum convenience entry point. `compact_norm_rows_buffer` implements
unweighted layer/RMS normalization on direct packed loads, with F32
statistics and F32 output. The normalization uses bounded scaled Welford
or scaled RMS accumulation. Each row operation has no expanded input
allocation; its workgroup is one row and checked dispatch limits apply.

The new tests/compact_ops.rs fixture compares packed integer output bits
against independent host codec rounding for arithmetic and midpoint ties,
and compares row outputs to dense F64 references. It checks native counters
and explicit reject conditions. The shaders and fixture compile, and
archived SPIR-V was validated; execution is reserved for device qualification.
