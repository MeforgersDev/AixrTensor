# W25 native multilayer sharded training, asynchronous staged offload, and durable restart

## Reference boundaries

Source pins independently inspected (not copied or executed):
- PyTorch v2.8.0, BSD-style,
  [FSDPParamGroup::unshard/wait_for_unshard/reshard](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py#L263):
  asynchronous gather, lifetime transition and prefetch semantics.
- Same pin,
  [Reducer::mark_variable_ready](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/csrc/distributed/c10d/reducer.cpp#L877)
  and dense/sparse readiness paths: ready-gradient scheduling.
- Same pin,
  [DefaultSavePlanner/DefaultLoadPlanner::create_local_plan](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/distributed/checkpoint/default_planner.py#L106):
  local/global state planning.
- DeepSpeed MIT,
  [PartitionedOptimizerSwapper::swap_in_optimizer_state/swap_out_optimizer_state](https://github.com/microsoft/DeepSpeed/blob/fa4f62f4f7a3661077dfed05e05ab8059f2ba52a/deepspeed/runtime/swap_tensor/partitioned_optimizer_swapper.py#L72):
  optimizer state tier transitions and async submission.
The implementation is native Rust and actual TCP loopback rank processes.
The mathematical oracle is independently implemented scalar F64 central
finite differences and AdamW, not a PyTorch or DeepSpeed runtime benchmark.

## Whole model FSDP and readiness

`aixr-collective::fsdp_model::ShardedMlp` accepts a bounded sequential
dense/tanh model with uniquely owned local layer shards. Forward uses
actual full parameter allgather leases and scoped worker prefetch while the
caller computes the current affine and activation. Backward regathers
parameters rather than retaining full replicas. Retained activations are
explicitly capped; a prior layer's gradient-ready worker runs actual
reduce-scatter/AdamW while the next lower layer's reverse is executed.
Workers join before reuse, preserving collective order. The model's
committed local parameters and optimizer moments are not replaced until
every layer and rank succeeds; overflow abandons all candidate state.
Actual model geometry, rank and scaler bits are matched. Empty global
batches and local empty ranks are supported. Independent tied square
affine/tanh/affine route borrows one gathered parameter owner twice,
sums both occurrence gradients and makes one AdamW step/decay.

Persistent rank memory contains only owned parameters and two moments
(24 bytes per owned scalar). The report counts persistent shard vector
capacity and maximum retained full parameter lease elements (up to three
adjacent layer vectors in backward). This is not process RSS: candidate
local-shard duplicates, native transport and temporary padded gather
buffers are extra, as are activation, output and ready gradients.
In-memory candidate state is initially cloned from all local shards.
No physical device or arbitrary dynamic/autograd framework wrapping
is claimed.

## Staged file offload

`train_offloaded` transfers each ready, updated candidate into the
existing bounded asynchronous file owner while subsequent reverse work
continues; file write/readback and checksum/shape validation happen before
the rank-wide publication vote. Candidate slot is released after queueing.
Each attempt has its own exclusive file owner. A rank-level file cap
failure, stale registration, invalid candidate or readback failure leaves
all prior model parameters/moments intact. Worker host persistent element
cap can be zero. The report includes bytes physically written to ordinary
filesystem files, not an asserted physical NVMe measurement. It does not
claim guaranteed wall-time speedup: the scope is asynchronous scheduling
and real filesystem I/O. A file-backed session additionally restores
only rank shards from the prior durable checkpoint, stages candidates,
and commits a new checkpoint; it returns only metrics (no tensor payload
retained between calls). Local committed shards are materialized in RAM
for the duration of the step, not just-in-time optimizer-state paging.

## Multi-layer durable restart

The model checkpoint outer attempt root privately contains each layer's
existing elastic rank checkpoint (rank-local file, identity, exact
geometry, manifest and sampler cursor). All layer roots must succeed.
A single new synced outer marker hard link is the commit point, after
all inner manifests and scaler metadata were durable. Failed attempts
cannot be selected; rank exit after marker but before acknowledgement is
recovered as committed. Restart streams old rank shards by overlap using
the existing FSDP loader; no replicated full model exists. The caller
provides a trusted root and exclusively selects generation attempts.
Cursor includes stable dataset identity, RNG key/counter and exact
sampler order. Native dynamic scaler checkpoint includes IEEE bits,
growth/backoff/min/max/interval/consecutive-success count. Overflow backs
off globally without consuming a sample. File-backed session uses the
actual rank-specific sampler IDs, only commits cursor on applied update,
and publishes skipped scaler states without advancing model step.
Checksums detect accidental corruption; malicious writers, physical
device transport and non-Unix durable directory semantics remain
outside qualification.

## Focused evidence

Actual nine OS rank children, worlds 2,3,4; four-layer 44-parameter
model, eight full steps per world, 3,168 independent finite-difference
parameter/moment comparisons, ragged local batches, scaled reverse,
24 global updates, four staged-file attempts per world. Actual tied
owner additional 54 independent finite-difference comparisons. Actual
144 successful candidate file writes (27,648 aggregate bytes) and equal
readback, zero persistent host elements in file workers, checked per-rank
payload. File-cap failure on one rank and a separate late nonfinite loss
both preserve all original state; empty batches preserve state. Native
worker-prefetch count 5 and gradient-ready worker count 3 per full step.
481 native collective generations per world: world2 118240 sent/114192
received bytes, world3 176784/168336, world4 234624/221952.

Actual separate 13 OS processes: world 2 initial publication, world 3
abrupt rank0 precommit exit (old generation remains), world 4 abrupt rank0
postcommit exit (new generation recovered), world 1 continuation, and
three uninterrupted world1 reference children. All 132 final parameter
and moment scalars agree within 1e-12, exact sampler/RNG/scaler metadata.
Final continuation takes the explicit file-backed session entrypoint.

Reproduce: `cargo test --locked -p aixr-collective --test fsdp_model -- --nocapture`.
W23's ready buckets tied/unused/no_sync/cancel test remains separate.
Audited scope: TRX02 bounded fully sharded model, tied owner and prefetch;
TRX04 bounded readiness plus previous tested bucket semantics; TRX07
bounded multi-layer native restart with actual process failure and world
size changes. TRX03 additionally covers actual asynchronous staged
candidate file offload, persistent file-backed session and native
rank-wide rollback/recovery. General automatic eviction, physical
NVMe/device DMA, arbitrarily large model paging and accelerator
throughput remain explicit unqualified extensions.
