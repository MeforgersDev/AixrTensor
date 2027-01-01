# W23 native GPU kernels and diagnostics

Native Vulkan scoped verification ran on Mesa llvmpipe 25.0.7 (software CPU
adapter), not physical Arc or RTX hardware. The comprehensive workspace
and external reference sweep is deferred until the development candidate
is frozen. No CPU calculation fallback is used by the new native kernels.

## Mapped allocation redzones (KX03)

A real host-visible mapped VkDeviceMemory arena uses two distinct checked
VkBuffer bindings and three actual guard spans outside the driver's required
binding extents. Memory type, alignment, checked arithmetic, allocation budget
and dedicated-preference rejection are explicit. A deterministic per-allocation
guard pattern and exact first-corruption diagnostic report allocation ID,
guard index, offset and expected/actual byte. No mapped pointer exposed to
callers. Reads, writes and native transfer validate guards, flush and invalidate
when required. Bound buffers drop before backing memory. Diagnostic arena,
not a replacement for every generic allocator path.

Scoped native test: 6 cases, 425,976 exact unchanged adjacent payload bytes,
three injected guard-byte corruptions per case; invalid memory type rejected
where present, corruption prevents copy, restored guards permit access.
Physical noncoherent memory not implied by software coverage.

## Grouped/depthwise implicit GEMM (KX06)

Explicit 8x8 tile-local patch and weight staging, NCHW/OIHW grouped and
depthwise mapping including channel multiplier, stride, dilation and asymmetric
padding. No global im2col allocation. K accumulation order and masked padding
semantics match direct native convolution, including skipped nonfinite padded
weights. Checked shape/work/device geometry and descriptor caps.

Scoped: 48 native cases, 10,968 independent F64 and bit-exact direct native
comparisons; empty spatial shapes, grouped/depthwise, bias, nonfinite masked
padding. Actual external ORT same-file comparator and physical performance
qualification remain deferred.

## Dense partitioned attention (KX04)

Opt-in partitioned native attention computes online per-key-panel summaries
then merges resident maxima, masses, +Inf counts, allowed counts and bad-score
flags. Shared existing attention math preserves masked values, causal alignment,
all-masked +0, all -Inf NaN, +Inf equal weighting and NaN score propagation.
Two native compute stages, checked scratch cap, no Q×K matrix or host tensor
readback. Explicit floating-point reassociation; strict original entrypoint
remains. Scoped 68 dense masked/causal cases, 12,652 independent F64 scalars;
separate NaN/Inf/all-masked/cap rejection cases. Multi-query tiling and broader
dense GQA topology remain open; prior packed GQA partition path separate.

## Persistent Stream-K (KX05)

Native persistent workgroups claim distinct (output tile, K panel) tasks
through an actual device-local atomic U32 ticket. Partial planes have unique
writers and fixed panel-order native reduction, independent of worker schedule.
Checked tile count/counter overflow, workgroup and scratch cap, explicit
4-byte counter initialization and no count/output readback inside execution.
Original strict ascending-K and static Split-K routes remain.

Scoped 25 cases, 1,815 independent F64 and bit-exact static-panel comparisons,
varied worker counts, zero/odd K and budget rejection. No generalized physical
throughput claim.

Dense GQA extension: Q/KV flattened head counts validated separately, adjacent
query heads share a resident KV head without replication. An opt-in 64x2
two-query workgroup has independent shared reductions and uniform barriers
even for divergent causal/explicit masks, odd query tails and exceptional
scores. Devices without 128 invocations / 1024 bytes shared memory reject the
tiled route explicitly. Scoped 18 GQA cases with 20,520 independent F64 scalar
comparisons per route (single-query and two-query tile), no native KV expansion.
