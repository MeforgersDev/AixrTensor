# W22 native device execution
Baseline: W21 `46405a0c9435f4ccef6e89b5b4557d7e922f0b99`.

## Bounded driver cache export
Khronos [vkGetPipelineCacheData](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetPipelineCacheData.html)
requires a valid cache header. The W21 hosted run returned a successful 20-byte
nonempty blob on Mesa 26.2.4, which failed the existing 32-byte Vulkan v1 header
guard. A driver-produced malformed blob is now discarded, never padded or
passed to vkCreatePipelineCache. A checked zero-native-byte envelope permits
cold execution. Explicit export disposition distinguishes validated native data,
empty driver data, and malformed driver data; input packets remain strictly
length/checksum/key/header verified. Exceeding the cap and Vulkan errors still
return errors. The legacy bytes API returns the packet; the report API exposes
provenance. A cold fallback is not a warm/native cache hit.

Local Mesa 25.0.7 software Vulkan profile-cache tests passed 7/7; the actual
driver emitted 32 valid bytes. Host-driver regression is pending new hosted CI.
Unit tests exercise all 31 malformed short sizes and 32 corrupted native header
positions, with no fabricated header or accepted malformed import.

## Device-generated indirect dispatch (KX01)
The input count is U32 in a native resident tensor. A one-invocation compute
shader constructs a bounded VkDispatchIndirectCommand and resident status;
rejected counts produce zero groups without count readback. The output suffix
is zero-initialized. A compute-write to DRAW_INDIRECT/INDIRECT_COMMAND_READ
dependency precedes vkCmdDispatchIndirect, with separate status/output memory
dependencies. Both compute stages reside in one submission after the small
capacity/mask parameter transfer. Strict U32 dtype, same-session and count
shape checks precede allocations. This is a native primitive, not arbitrary
indirect execution of untrusted shader commands.
Actual native software Vulkan: 144 dispatches, 42,044 exact U32 comparisons,
zero host count/validation downloads, foreign and malformed input rejected.

## Opt-in Split-K F32 GEMM (KX05)
Two real native shader stages: balanced disjoint contiguous K panels with a
tiled 8x8 workgroup and resident partial planes, followed by ordered reduction.
The strict ascending-K GEMM entrypoint is unchanged. The caller explicitly
opts into altered floating-point association and a scratch cap. Checked
capacity, shape, descriptor limits and both grids before allocation. No CPU
fallback or partial readback. Zero K, zero output, odd dimensions, foreign
buffers, invalid partition counts and cap rejection tested. No claim of
Stream-K scheduling or physical speedup.
Actual native software Vulkan: 63 cases, 3,844 independent F64 comparisons,
maximum absolute error 3.3464813803618654e-5, two compute stages per nonempty
output. The resident scratch plan is measured logically, not a wall-time claim.

## Native stable F32 argsort (KX07)
Arbitrary contiguous tensor axis, U32 indices, stable original index ties,
NaNs always last, signed zero ordered by IEEE total order direction.
GPU ping-pong merge passes use per-element binary search of the opposite sorted
run; O(N log²(axis)) work, O(N) bounded scratch; no host sorting. The output
indices remain resident until explicit download. Does not claim all dtype
variants. Actual native software Vulkan: 46 cases, 32,760 exact U32 indices,
long 4,097-element axis, rank 1–4, odd strides, zeros, infinities, NaN and
both directions. Capacity, dtype, axis and foreign-session preflight rejects.

## Bounded transient object reuse (KX02)
Opt-in per-context idle caps. Native asynchronous submission owns its command
pool, command buffer and fence. Only successfully observed/completed native
fences can return an object slot; reset occurs before idle return. Cancelled
in-flight events drain before recycling; failed/unknown/device-lost work never
recycles. Descriptors are returned by binding count once their existing
completion-safe owner drops; reset releases previous sets. Shrinking the pool
retires only idle objects, not live recordings. Context destruction drains
cached native objects. The existing synchronous command pool path is
unchanged. No fixed graph replay or synthetic handle accounting.
Actual native software Vulkan: 1,000 independently recorded alternating-shape
DAGs, 78,607 exact scalars, 3,000 native submissions, 3 created command/fence
slots and 2,997 reuses; 1 descriptor pool created, 999 reused. Cancel/drain and
cap shrink checked, all retained idle objects destroyed after disabling.
Physical hardware qualification and unknown/device-loss injection of this
specific pool are separate outstanding gates.
