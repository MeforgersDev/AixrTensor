# W17 native training, activation lifetime and rank execution

Baseline `d3cfb6ef3f5ed9d6a12bea2407b39f3d9de016d6`. W17 adds
`WindowTrainer`, `WindowDatasetTrainer`, `HalfWindowTrainer`,
`GraphGrad::backward_recomputed`, native rank peer mailboxes and an
explicit IPv4-loopback CPU rank coordinator. Existing one-shot training,
managed projection, datasets and V16 checkpoint formats remain intact.
All new execution is native Rust, CPU operations or compact u16 CPU
kernels. Python and upstream tensor runtimes are not dependencies.

## Pinned source comparison (source inspection, not external runtime parity)

- PyTorch `ba56102387ef21a3b04b357e5b183d48f0afefc7` (BSD-style and
  component notices), `torch/csrc/api/src/optim/adamw.cpp:72-144`
  (`AdamW::step`: defined-grad filtering, parameter-group settings,
  lazy moments/step state, decoupled decay and AMSGrad maximum), and
  `torch/csrc/api/src/optim/sgd.cpp:61-109` (`SGD::step`: coupled L2,
  first momentum-buffer initialization, dampening and Nesterov).
  Aixr's explicit F64 scalar recurrence rounds persistent moments to
  their independently selected F32/F64 storage boundary and parameters
  to original dtype. Therefore it is not guaranteed bitwise-equivalent
  to PyTorch's dtype-specific in-place operation order.
- Burn `1bd6e1cd3925b800242df176621f3a9fdd9ff825` (MIT OR Apache-2.0),
  `crates/burn-optim/src/optim/grad_accum.rs:32-70`
  (`GradientsAccumulator::accumulate/grads`, parameter visitor);
  `crates/burn-autodiff/src/checkpoint/strategy.rs:63-108`
  (`BalancedCheckpointing::compute_property/checkpoint_parents`);
  `crates/burn-optim/src/optim/precision/optimizer.rs:29-61`
  (independent restore/cast/store of model and optimizer statistics).
  Aixr has a bounded weighted running mean, caller-explicit saved
  graph checkpoints and actual node-local VJP rematerialization, and a
  separate native half-storage graph forward/reverse with F32 master
  parameters and independently configurable moment storage.
- NCCL `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`
  (Apache-2.0 / component-specific notices),
  `src/collectives.cc:381-422` (`ncclSend/ncclRecv`: peer/count/type,
  communicator and CUDA stream enqueue). Aixr's CPU peer channel
  transfers immutable tensor ownership between rank threads using real
  bounded FIFO queues and per-send completion receipts. Its loopback
  collective transport uses actual local TCP sockets and native CPU
  reduction kernels, not NCCL/CUDA or physical multi-GPU transport.

The pinned source files were read independently; no upstream code was
copied, no upstream runtime was invoked for the training tests.
Conformance below uses independently specified mathematical recurrence,
finite differences, exact storage/checkpoint comparisons and actual
native execution.

## Frozen acceptance matrix

| Row | W17 qualification | Remaining limits |
| --- | --- | --- |
| T01 | **Accepted, bounded static CPU:** real incremental native VJP windows, positive relative weighted loss/gradient mean, extreme-weight scaling, one update, no original feed/Tape retention. Mid-window binary checkpoint and automatic indexed streaming adapter; deterministic shuffle, partial final windows, no rereading earlier microbatches after resume. | Dynamic/unsupported graph operators remain explicit errors. |
| T03 | **Accepted, bounded CPU group algorithms:** lazy identity-keyed SGD momentum/Nesterov, AdamW and AMSGrad state; defined-zero vs undefined vs frozen; per-ID counters, independent moment precision and all-parameter transactional publication. | Other optimizer families are not claimed. |
| T04 | **Accepted, bounded graph session durability:** exact raw-bit window+group state, canonical config, schedule position, pending gradient/weight/loss state, deterministic dataset cursor/source/epoch/seed, optional file retention; semantic corruption validation and current cap enforcement. | Historical format unchanged, new version explicitly identified. No arbitrary format migration or authenticated distribution. |
| T07 | **Accepted, bounded group settings:** exact group identity mapping, per-group LR/decay/dampening/momentum/AMSGrad/schedule/precision; freeze/unfreeze between windows retains existing slots, disconnected IDs remain lazy. | Group membership fixed after construction; no dynamic tensor shape mutation. |
| T08 | **Accepted, CPU compact subset:** actual u16 F16/BF16 activations and scaled adjoints between supported graph nodes. Native scalar F32 accumulation reads compact operands directly; no full decoded graph projection. FP32 masters, F32/F64 moment policy, real gradient overflow skip/backoff/growth and exact checkpoint continuation. | Not hardware FP16/AMX/tensor-core instructions, unsupported ops rejected, physical GPU and general GPU backward NOT_RUN. |
| T09 | **Accepted, bounded general DAG:** explicit saved checkpoints, deterministic native replay of required producer sub-DAG with last-use release; shared/repeated operand identity and local native mini-tape VJP, multi-output seeds; branching/shared parameter and zero/broadcast test. Real unique allocation backing at native op boundaries. | This measures retained activation storage, not transient kernel scratch/RSS; replay trades compute for retained bytes. |
| T11 | **Accepted, CPU process context:** actual independent OS rank processes exchanging bounded serialized F64 buckets through local TCP coordinator. Exact committed-state byte equality, weighted unequal local sample counts, native all-gather/reduce, defined-gradient presence, final collective commit vote; successful ranks converge/restore, mismatch/timeout/cancel closes group. | Trusted IPv4 loopback only, no TLS/remote authentication or inter-machine throughput. Network/process failure during final vote delivery can leave an ambiguous distributed outcome; recover last common checkpoint; no crash consensus claim. |
| T13 | **Accepted, bounded checkpoint policy:** explicit owned directory, newest/best union with deterministic metric ties, validated exact binary files, create-new/sync/atomic manifest publication, stale-writer rejection, integrity/restore checks; only known checksum-matching prior entries retired. | Caller owns/exclusively writes directory. Crash orphans/changed/unrelated files never auto-deleted. FNV is integrity detection, not authentication; Unix directory fsync, other platforms no directory-fsync guarantee. |
| G13 | **Accepted, bounded native CPU ranks:** arbitrary-axis F32/F64 in-process gather/reduce-scatter/broadcast already available, now actual rank-1 F64 process transport all-gather, all-reduce, split reduce-scatter and root-only broadcast. Exact scalar/vector values, world/size/op/type limits, generation publication and ownership, peer disconnect/timeout/abort tests. | No physical GPU queue/transport or inter-machine scaling. |
| G14 | **Accepted, bounded CPU P2P:** per-direction FIFO native immutable backing transfer, exact matching rank/shape/dtype, async send receipt poll/wait and terminal abort; bounded metadata/message/logical/backing caps, no payload duplication, failure before admission keeps caller ownership. | CPU rank threads only for point-to-point; TCP loopback is separate collective/process-rank feature, not a remote P2P implementation. |
| G12 | Partial: native in-process and actual loopback CPU all-reduce, exact rank-ordered math. | Required physical multi-device all-reduce NOT_RUN. |
| T12 | Open. | No native GPU gradient/optimizer kernel or event-resident training claim. |

## Qualification procedure

```sh
cargo test --locked -p aixr-core -p aixr-autograd -p aixr-graph-grad -p aixr-collective
cargo test --locked -p aixr-graph-grad --test window_training actual_independent_process_ranks_train_via_tcp_loopback -- --exact --nocapture
cargo test --locked -p aixr-collective --test loopback -- --nocapture
cargo test --locked -p aixr-collective --test point_to_point -- --nocapture
cargo test --locked -p aixr-graph-grad --test half_window -- --nocapture
cargo test --locked -p aixr-graph-grad --test rematerialized -- --nocapture
cargo clippy --locked -p aixr-core -p aixr-autograd -p aixr-graph-grad -p aixr-collective --all-targets -- -D warnings
```

The process test itself launches two distinct native child test
executables, binds an ephemeral IPv4 loopback port, exchanges native
gradient buckets through real sockets, verifies independent CPU rank
training, restores checkpoint in each rank, exercises rank-1
split/concat/root-only broadcast, 67 actual TCP collective generations, 13,200 received and 25,280 sent
payload bytes; compares the two exact replica
checkpoint byte buffers to each other plus a same-input single-trainer
oracle. Its helper is intentionally ignored by normal discovery, but
actually launched by the parent test with explicit rank identity.

The local thread-rank test executes three independent CPU ranks, 16
logical global updates, 96 actual local microbatch VJPs, 730 real
collective calls per rank, with exact replica checkpoint equality and
same-input independent single-window arithmetic. Native P2P ring:
four rank threads, 320 exact FIFO transfers including noncontiguous views,
signed zero, high values, backing identity, receipt completion,
capacity/sequence and terminal-abort checks.

Independent grouped recurrence: 24 heterogeneous logical updates,
96 actual microbatch VJPs; 48 independent finite-difference directions,
maximum F64 gradient discrepancy 6.661338147750939e-16. Exact pending
window and committed checkpoint continuations are tested. The indexed
dataset adapter restores without rereading consumed samples, validates
changed data fingerprint and forged cursor after checksum recomputation.

Compact tests use independent precision-grid round-to-nearest-even
arithmetic for an actual 2x2 matmul + broadcast + MSE graph. Twenty
logical updates per format, exact rounded native gradients and FP32
master bits: F16 loss 1.25 to 2.205371856689453e-5; BF16 loss 1.25 to
3.0517578125e-5. Actual forward backing 36 B on this tiny graph plus
separately charged compact adjoints and F32 workspace. Independent
second test validates FP32 master/FP64 AMSGrad-moment recurrence.
Actual scaled F16 gradient overflow on a later microbatch aborts the
entire logical window, backoffs, does not publish optimizer/parameter
state, resumes from exact data-only checkpoint.

For the 128-element, 28-layer branching DAG and two seeded outputs,
store-all native Tape represented unique backing 92,200 B, actual
rematerialized peak activation backing 9,240 B (6,184 B retained
checkpoints); 1,809 native forward-node replays and 176 reverse
node mini-tapes. Independent scalar forward and seven finite-difference
directions plus complete store-all gradient parity. This is a measured
activation backing/compute tradeoff for the exact fixture, not full
process memory, allocator capacity, GPU acceleration or latency claim.
