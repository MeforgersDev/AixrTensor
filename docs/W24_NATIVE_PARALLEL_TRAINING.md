# W24 Native tensor/sequence and pipeline parallel training

## Tensor and sequence parallel MLP

`aixr_collective::tensor_parallel::TensorParallelMlp` implements an actual
column-parallel tanh projection followed by a row-parallel projection.
Each OS rank retains only its hidden range, with uneven and empty
ownership allowed. Input and target rows are sequence-sharded, and
padding is never counted as a sample. A native TCP allgather replicates
the input transiently; hidden activations remain on the owner. The
output and the input adjoint use native reduction/scatter into sequence
shards. The output adjoint uses an allgather. Scalar mean squared error
is normalized by the true global number of output cells. Local
weight updates use checked F64 SGD and a final collective finite vote.
All geometry, step and learning rate metadata are matched across ranks.
Errors cancel the rank group instead of silently modifying weights.

Scoped command:
`cargo test --locked -p aixr-collective --test tensor_parallel -- --nocapture`.
Nine real OS processes across world sizes two, three and four executed
five updates each for three geometries, including empty hidden and row
shards. 3,510 scalar comparisons cover actual predictions, loss, input
adjoint and parameter updates; an independent monolithic objective and
central differences (1e-5 step, 1e-8 derivative/update tolerance) are
used. The reference is reset from exact rank-owned weights after each
checked update, not used in the implementation. 120 collective
generations per world (includes verification gathers and finish);
transport payload receive/send bytes 27,280/29,200, 38,520/44,280 and
55,200/66,720 respectively.

Conceptual reference: PyTorch BSD-style pinned
[parallel style](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/distributed/tensor/parallel/style.py)
column/row/sequence placement, not vendor source or external runtime
performance. This covers bounded MLP forward, backward and SGD, real
rank ownership and collective, not general automatic placement from a
compiler, attention, GPU, data-parallel composition, or PyTorch parity.

## Native pipeline training

`aixr_collective::pipeline_training::PipelineStage` executes stage-local
square tanh layers with actual direct loopback TCP sends and receives
between adjacent rank processes. Each stage owns its weights, and only
the first accepts inputs, only the last accepts targets. The schedule
warms up `min(world-rank-1,microbatches)` forwards, then performs one
forward and one oldest backward, and drains the remaining slots.
Concurrent duplex exchange avoids relying on socket-buffer capacity for
steady state bidirectional transfers. Ragged microbatch row counts are
supported; one step aggregates gradients from the shared immutable
weights and applies a finite-consensus SGD update. Checked frame
metadata matches operation, microbatch and exact size before allocation.
Socket deadlines and group cancellation reject failure. The trusted
local rank rendezvous is not an authenticated distributed transport;
post-consensus process crash atomicity is not guaranteed. No durable
restart or externally tested GPU path is claimed.

Conceptual reference: PyTorch BSD-style pinned
[pipeline schedules](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/distributed/pipelining/schedules.py)
Schedule1F1B warmup, steady state and cooldown. No copied code.
Scoped command:
`cargo test --locked -p aixr-collective --test pipeline_training -- --nocapture`.

Actual scoped process test passed all world sizes 2/3/4 with 1,5,7
microbatches and four updates per geometry. 2,736 scalar comparisons
against a monolithic objective, exact schedule order and activation
slot bound, central differences (1e-5) and 1e-8 derivative/weight
tolerance. Nine independent rank processes moved 3,312 F64 elements
(26,496 bytes) in each aggregate direct payload direction; control
frames and collective metadata excluded. Two more process ranks reject
an invalid batch and confirm neither state mutates. Integrated full
workspace tests are not part of these scoped checks.

Additional process-exit fixture: two actual OS ranks enter the same
step-metadata generation, then one exits abruptly with code 77. The
remaining stage observes a failure before its update and preserves
parameters and step counter. Three scoped pipeline cases pass
(steady-state math, malformed admission cancellation and abrupt rank
exit). This is failure detection before publication, not elastic
restart (TRX08) or durable post-consensus recovery.

## SPMD compiler to process-training bridge

`CompiledParallelMlp::compile` derives a one-axis equal-tile placement
from logical MLP geometry. It uses the existing real SPMD compiler to
lower sequence-sharded input, column-sharded W1, local tanh (new
placement-preserving SSA instruction), row-sharded W2 and sequence
output. The executable program is gather → matmul → tanh → matmul →
sum-reduce → slice. The specialized native process-training backend
accepts only the actual compiler-owned F64 rank-local W1/W2 tensors;
it transposes W1 locally to its channel-major representation and
fuses the output collective/slice to reduce-scatter. The program is
executable through the existing threaded SPMD runtime and independently
checked against monolithic predictions and the same rank-local weights.
Equal geometry compiler binding executes actual forward, backward and
SGD over nine OS rank processes, five updates per world 2/3/4. The
four-geometry scoped TP test now performs 4,815 scalar comparisons;
1,305 are new compiler-bound process checks. Executable threaded SPMD
forward/placement validation adds 198 scalar checks and exact collective
counts. This satisfies the bounded compiler MLP placement bridge for
TRX05; arbitrary model/compiler automatic differentiation, unequal
compiler placement (standalone process executor supports uneven
shards), multi-axis distributed training, attention and GPU remain
outside the verified scope.
