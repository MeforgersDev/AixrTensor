# Native mesh SPMD

The native collective compiler accepts a finite rectangular mesh (1–8 axes,
at most 64 ranks), global tensor metadata and independent rank-local buffers.
Each mesh axis either replicates or evenly partitions one distinct tensor axis.
It verifies shape divisibility and placement uniqueness, and lowers a static
SSA sequence of reshard, pointwise add/multiply and rank-2 matrix contractions.
F32/F64 arithmetic uses the native host tensor operations.

For a changed sharded placement, it emits an actual subgroup all-gather on
the old tensor axis, then a local slice for the new axis. All changing gathers
precede slices, so exchanging the two mesh-axis placements cannot accidentally
double-partition a dimension. For contraction, the requested M/N result
placement determines the operands' aligned row/column ownership. When an
unused output mesh axis already partitions K, the compiler retains that
partition in both operands and inserts an actual subgroup sum reduction of
the local partial output. It does not expose partial results as public
compiler values. Multiple K-sharding axes, uneven/padded shards, general
tensor contractions and device/network execution are not yet implemented.

There is one native CpuGroup for each line of each mesh axis. Independent
threads carry local tensor values and rank handles; no global operand
reconstruction occurs in the executor. The optional explicit host ingress
helper creates independent local shards from declared global input tensors.
The local input interface requires consistent replicated values as a caller
contract. Every input shape and dtype is checked before worker launch.
A failure cancels all groups; subgroup timeouts are bounded. The compiler
tracks retained logical value bytes per rank, including intermediates,
and local work, and rolls back partially lowered instructions if a limit
or validation fails. Collective limits are enforced by the existing group
runtime. These counts do not assert physical RSS or network bandwidth.

The focused native tests cover a 2×2 M/K contraction with exact submitted and
received bytes per rank, automatic placement swapping and final replication,
75 contractions across 2×2, 2×3 and 3×2 meshes and 57,600 independent exact
F64 values, as well as mixed-layout elementwise execution, malformed rank
input and compile resource rejection. The test oracle computes the contraction
in an independent scalar loop.

Reference design: JAX shard_map at pinned revision
[a910e9f](https://github.com/jax-ml/jax/tree/a910e9f3ebccc0e33b30e6c26f329f664b5b221f/jax/_src),
not a source dependency. This is native bounded CPU mesh SPMD evidence;
general compiler/runtime integration, physical multi-device tests and
distributed training placements require separate qualification.
