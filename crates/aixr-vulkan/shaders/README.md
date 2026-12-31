# Reproducible native Vulkan kernels

The twenty SPIR-V modules in spv/ are generated directly from the GLSL
compute sources in this directory. The runtime embeds these modules; Cargo
does not require Python, GLSL tooling, an external tensor engine, or a driver
just to compile the crate.

Pinned generator used for the initial modules:

- glslangValidator output: Glslang Version 11:15.2.0, Khronos 15.2.0
- SPIRV-Tools v2025.1 (2025-03-18 build)
- shader target: Vulkan 1.1 (SPIR-V 1.3 or earlier)
- distribution packages at Debian trixie snapshot 2026-12-21:
  glslang-tools 15.1.0+1.4.309.0-1 and spirv-tools 2025.1~rc1-1

Run ./regenerate.sh with those tools on PATH (or set GLSLANG and SPIRV_VAL to
their absolute paths). The script compiles and validates every module and
writes SHA256SUMS. Run sha256sum -c SHA256SUMS in this directory to check source
and binary integrity. Another shader compiler version may produce different
valid instructions; record the compiler version and re-run the integration
tests before accepting changed binaries.

Workgroup sizes: unary, binary and bias transform use 64×1×1; matmul uses an
8×8 workgroup with two shared tiles of 64 F32 elements each. Real device
capabilities and dispatch bounds are checked by the Rust executor. All tensor
storage bindings use set 0, bindings 0/1/2 for inputs/output, binding 3 for
four u32 parameters in a device-local storage buffer. For the bias transform,
parameter 2 enables ReLU; setting it to zero produces only the row bias sum.

The initial W1 kernels are contiguous F32, not a full strided tensor
implementation. Transcendental functions use Vulkan GLSL floating arithmetic.
The tested numeric domain currently consists of finite ordinary values
(including negative values for the ReLU path and positive inputs for log/sqrt).
Strict IEEE special-value/subnormal preservation across devices is not
qualified; do not infer it from successful finite-value tests.

## Row compute kernels (Wave 2)

reduce_rows.comp, softmax_rows.comp and norm_rows.comp use one 64-lane
workgroup per contiguous row, with raw uint storage bits for explicit
NaN/infinity/signed-zero classification. They share row_common.glsl. The
largest workgroup scratch requirement is 1,280 bytes for normalization.
Each shader uses uniform row decisions and full-workgroup barriers for each
reduction stage; no cross-workgroup synchronization is needed. The Rust
backend checks row/column products, Vulkan buffer ranges and one-dimensional
workgroup limits before dispatch.

The generated hash manifest includes the common GLSL include. The storage
descriptor ABI is unchanged. Row shaders interpret parameter words as
[rows, cols, operation/mode, epsilon_bits_or_zero]. All row math runs on the
selected Vulkan device. Exceptional rows are assigned explicit bit patterns
rather than depending on floating-point NaN arithmetic. F32 arithmetic
accuracy for subnormal inputs/results and overflow cancellation remains
driver-dependent; do not claim strict IEEE conformance for all devices.

## Batched matmul and streaming attention (Wave 3)

batched_matmul.comp reuses the 8×8 tile geometry for independent contiguous
equal-batch matrices. Dispatch z selects the batch, and every offset includes
the matrix extent. The original rank-two matmul shader remains unchanged.

attention.comp uses one 64-lane workgroup for a query row, a flattened
batch/head, and a 64-column output tile. Every group computes dot products
from Q and K and accumulates the corresponding V values in an online,
normalized softmax average. This repeats scores across value tiles when
value_width exceeds 64, but never requires a dense score or probability
allocation. Two 64-element shared arrays (float and u32) hold the dot
reduction, for 512 bytes of shader workgroup scratch. Control decisions
about key masks and score classifications are uniform within a workgroup.

Attention uses six storage descriptors, bindings 0/1/2 Q/K/V, binding 3
optional device-resident u32 allow-mask (unused descriptor aliases Q when
unmasked), binding 4 output, binding 5 eight u32 parameter words:
[batches, query_rows, key_rows, head_width, value_width, scale_bits, flags,
reserved]. Flags: bit 0 causal, bit 1 explicit mask, bit 2 per-batch mask.
The backend checks both per-stage and descriptor-set storage-buffer limits
before the attention dispatch. Vulkan 1.1 alone does not guarantee six such
descriptors; unsupported adapters fail explicitly.

The raw-bit classification of exceptional score/value cases does not claim
full IEEE conformance for arbitrary drivers. Dot products use native F32
tree reduction with overflow classification. No physical GPU performance
or hardware-specific precision path has been qualified by software Vulkan.

## Quantized linear products (Wave 4)

quantized_matmul.comp uses the 8×8 shared-tile geometry and canonical
byte-aligned packed Q4/Q8 output rows. Its five storage descriptors are
activations, u32 payload words, F32 scales, output, and eight u32 parameters
[M,K,N,block_size,blocks_per_row,row_bytes,full_block_bytes,bits].
No dense global dequantization is performed; the workgroup scratch is
512 bytes. check_finite.comp scans raw F32 bits in a 64-lane workgroup and
reduces one scalar flag used for strict input/output validation. It uses
four bindings (the second input is an unused alias), four parameter words
[count,0,0,0], and 256 bytes of shared scratch. See QUANTIZED_OPERATIONS.md
for transfer accounting and limitations.

## Compact floating products (Wave 6)

compact_matmul.comp reads contiguous F16/BF16 words using pairs of u16
encodings packed in u32 SSBO elements. A dense F32 operand is also allowed.
IEEE conversion occurs per element in two shared 8×8 F32 tiles, and
precise F32 multiplies/additions follow contraction index order. It uses
four SSBOs [lhs, rhs, output, parameters], eight parameter words
[M,K,N,lhs_tag,rhs_tag,0,0,0], tags 0/1/2 F32/F16/BF16. The finite-scan
kernel from Wave 4 validates dense input and final output with scalar
flags. See COMPACT_OPERATIONS.md for domain and transfer contract.

## Resident indexing and copy operations (Wave 7)

check_indices.comp uses one 64-lane raw-u32 bounds scan, four SSBOs
(indices, unused alias, output flag, parameters), and [count,extent,0,0].
indexing.comp uses 64-lane 1-D groups, four SSBOs (A,B,out,parameters),
raw uint copies, and eight parameter words [count,mode,source_width,
output_width,inner,aux0,aux1,0]. Modes are gather=0, index_select=1,
concat=2 (aux0 right width), slice=3 (aux0 start, aux1 step), and
transpose=4 (source_width rows, output_width columns). scatter_add.comp
uses five SSBOs (base,indices,updates,out,params) and [count,dest_width,
update_width,inner]. One invocation owns each destination and adds
duplicates sequentially; no float atomics. See INDEXING_OPERATIONS.md
for validation, bounds, finite value, order and transfer contracts.

## Expanded elementwise F32 operations (Wave 10)

The binary and unary descriptor ABI remains unchanged (two readonly
inputs, output, four u32 parameter words). Binary tags 4–7 are maximum,
minimum, ordered equality and ordered greater-than. Unary tag 8 is SiLU;
private unary tag 9 is clamp, using parameters[2:4] as F32 lower/upper
bound bits. The new elementwise_common.glsl includes row_common.glsl
and implements bit-level NaN contagion and IEEE numerical ordering,
including signed zeros and subnormals. SiLU handles tiny input by exact
integer significand halving with ties-even and explicitly handles
infinities/NaNs. See ELEMENTWISE_OPERATIONS.md for contract and tests.

## Direct spatial convolution and pooling (Wave 11)

conv2d.comp and pool2d.comp use independent output-cell invocations in
64-lane 1-D workgroups. No im2col, scratch tensor or subgroup dependency.
spatial_common.glsl provides explicit nonfinite F32 product/add and
bitwise contagious max handling. Conv has five SSBOs and 20 parameter
words [count,ci,ih,iw,co,oh,ow,group_inputs,group_outputs,kh,kw,sy,sx,
dy,dx,pad_top,pad_left,has_bias,0,0]. Pool has four SSBOs (second input
unused alias), 16 parameter words [count,channels,ih,iw,oh,ow,kh,kw,sy,sx,
dy,dx,pad_top,pad_left,average_flag,count_include_pad]. Explicit checked
host shape/work limits apply. See SPATIAL_OPERATIONS.md.

## LogSumExp and affine normalization (Wave 12)

reduce_rows.comp adds tag 4 for stable logsumexp: raw maximum and
NaN/Inf classification, compensated max-shift exponential sum and
fixed workgroup tree. Empty lanes yield -Inf. The ABI remains four
u32 words and four SSBOs. norm_rows_body.glsl is the shared scaled
Welford/Chan or RMS normalization implementation, with an unchanged
unweighted wrapper and new norm_rows_affine.comp wrapper. The affine
kernel uses five SSBOs and eight parameters
[rows,cols,rms,epsilon_bits,flags,0,0,0], optional scale and bias flags
1 and 2. It computes the affine transform within the same native
dispatch using explicit exceptional-value product/add rules, no
intermediate readback. See AFFINE_NORMALIZATION.md.

## Integer and Bool words (Wave 15)

`typed_words.comp` is a pure 32-bit integer shader. Its five storage
bindings are X/Y/Z u32 words, atomic u32 status and u32 parameter metadata.
Header [count, op, overflow_policy, logical_dtype, rank] is followed by
reverse-axis [dimension, x_stride, y_stride] triples. Zero strides
broadcast singletons. Signed multiplication uses signed extended integer
multiply; the high word detects overflow without shaderInt64. Signed
division guards zero and INT_MIN/-1; signed truncating remainder is
computed by modular unsigned arithmetic around signed division, avoiding
negative-operand GLSL remainder ambiguity. Status is initialized by native
fill before dispatch, aggregated by atomic OR, and only read when an
arithmetic operation can fail. Vulkan1.1 validation confirms no optional
Int64 or floating instructions in this shader.

### Ordered typed reductions

`typed_reduce.comp` shares `typed_word_arithmetic.glsl` with the
elementwise typed kernel. Same five storage bindings; binding 1 aliases
the input as an unused valid descriptor. Header [output_count,lane_width,
operation,overflow_policy,dtype,rank] precedes reverse-axis triples
[dimension,input_stride,selected]. Each invocation owns one output lane,
iterates selected terms in row-major logical order, and applies the
overflow policy after every term. There is no subgroup/tree reduction
for checked/saturating semantics. Empty-lane identities require no input
reads. The checked host preflight enforces explicit maximum lane width
and total scalar visits; the shared status word detects any checked
intermediate overflow before exposing the result.
