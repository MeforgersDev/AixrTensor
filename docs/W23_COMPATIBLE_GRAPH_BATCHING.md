# W23 compatible typed-graph batching (R22-DEP05)

The native typed provider can now execute an explicit leading request-axis
specialization. The batcher is a bounded queue for one fixed validated graph and
one provider policy. Every request provides the exact original tensor shape,
dtype, logical bytes, hard deadline, and cancellation token. Requests are FIFO,
with count/byte caps and monotonic caller-supplied time. Flush on a full wave or
elapsed maximum queue wait or approaching hard deadline; expired and cancelled requests are removed first.
Caller can schedule wakeups from next_flush. The wave returns attempted and
successfully executed request counts and observed wall-clock execution duration.
Native dispatch and transfer evidence is the actual provider trace, distinct
from logical queued input and scattered output bytes.

Every tensor gets a leading batch dimension; the native graph operates across
that batched shape in one compile/execute call. Constants replicate on the
request axis; axes in supported reductions and shape operations shift by one.
The implementation verifies original and lifted value shapes/dtypes and refuses
ambiguous rank-mismatched broadcast or unproven indexing/scatter, unrestricted
reduction, and other unsupported operations. Same-rank binary math, unary,
selected reductions, cast/compare, shape operations, and matrix multiplication
are admitted only when validation proves the lifted expected shapes. The
existing provider plan cache is byte-bounded; no extra unbounded shape cache.

Scatter uses exact contiguous per-request output geometry and returns a distinct
owned result. Cancellation while a wave is running suppresses that request's
result; native operation execution is cooperative, not forcibly interrupted.
Native errors fail the wave without CPU retry. This is caller-driven synchronous
batch scheduling, not an always-on HTTP worker queue; it does not guarantee a
hard realtime deadline during a native kernel. No global multi-graph admission,
arbitrary ragged input packing, stateful graph batching, physical GPU performance
or speedup claim.

Scoped CPU evidence: 25 real 4-request provider waves (100 requests, 800
independent exact F64 output scalars), each actual graph trace executes its
three native graph nodes once. Two additional partial waves, one near-hard-deadline flush, expiry, cancellation,
queue caps, wrong shapes/byte lengths, unsupported graph and nonmonotonic
clock rejection. Strict targeted Clippy passed. Additional four-request native CPU matmul + broadcast graph with 16 exact F64 output scalars. Actual strict software Vulkan: four requests, 24 exact F32 scalars, exactly one native dispatch; no fallback. The GPU test is ignored by default and explicitly selected for native execution.
