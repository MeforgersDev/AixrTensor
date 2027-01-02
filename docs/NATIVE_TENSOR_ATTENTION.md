# Native tensor and attention execution profiles

The Rust public crate retains the original CPU tensor API and provides a
separate device-aware eager interface. Existing subsystem APIs remain
available; no implicit CPU fallback is introduced.

## Eager tensor and CPU compute

The eager interface represents native F32/F64, integer and Boolean tensors,
compact F16/BF16, resident Vulkan values and a bounded optional CUDA F32
profile. Transfers and casts are explicit; unsupported device/dtype/layout
combinations return errors. Compact arithmetic is distinct from full
ordinary F32 storage and exposes its accumulation/output precision.

The standard CPU `ops::matmul` chooses a conservative worker policy for
large contractions. `matmul_with_execution` offers explicit worker limits
and returns actual row partitions. Strict ascending-K accumulation is
preserved; each worker owns disjoint output rows. Automatic workers share
a process-wide extra-worker budget. `PreparedMatmul` pre-packs immutable
rank-two right-hand weights under a caller-provided byte limit and reuses
them across calls and worker partitions. Input dtype must match; explicit
casts are required. Timing examples do not establish a universal speedup.

Eager operator additions include exact-index ArgMax/ArgMin, stable sort/TopK,
corrected variance/stddev, checked immutable index and slice updates,
conditional selection and seeded uniform values. See individual APIs for
empty, NaN, tie, dtype and bounds contracts.

## Attention

The CPU streaming finite-profile path recomputes row normalization and
implements native dQ/dK/dV, deterministic probability dropout, GQA,
broadcast sharing, explicit masks and causal offset. Analytical JVP and
directional VJP-JVP support second-order directional derivatives without
a dense score/probability matrix. Tape recording retains primal and seed
dependencies rather than detached derivative values. Unsupported higher
orders explicitly reject.

The CPU packed ragged profile uses token-major Q/K/V, segment offsets,
explicit position intervals, causal/window and CSR block masks, ALiBi,
shared per-key bias, softcap and sink logits. Its backward computes Q/K/V
adjoints under the forward score policy, treating policy values as
constants. Input/output and metadata/work budgets are explicit.

The native Vulkan compact path directly reads packed F16/BF16 lanes and
accumulates F32 attention. Resident native backward uses row summaries and
recomputed scores with explicit scratch/work limits, producing F32
gradients. Fully masked rows do not contribute. This is a bounded kernel
profile, not a claim of native tensor-core throughput. Explicit runtime
device qualification is separate from compilation and software ICD testing.

## Interchange and backends

The optional CUDA crate dynamically loads the actual NVIDIA Driver API.
Its contiguous F32 device path has explicit context/buffer ownership,
allocation/work limits, synchronous native kernels and transfers. Missing
driver/functionality returns an error; no CPU emulation is provided.
Physical NVIDIA qualification is required before making performance claims.

See [AixrTensor entry point](../crates/aixr-tensor/README.md) for feature
selection, and [Vulkan compact operations](../crates/aixr-vulkan/COMPACT_OPERATIONS.md)
and [attention](../crates/aixr-vulkan/ATTENTION.md) for device contracts.
