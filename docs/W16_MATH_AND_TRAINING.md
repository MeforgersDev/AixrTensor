# Native rank-revealing math, training policy and CPU rank collectives

This milestone adds independent native Rust operators and real training/runtime entry points. No Python dependency or external numerical library is part of native execution. The LAPACK comparison is an opt-in test-only independent oracle.

## Rank-revealing dense linear algebra

- `aixr-linalg::Svd::factor`: thin F64 rectangular one-sided cyclic Jacobi decomposition, with transpose route for wide matrices, normalized correlation and stable rotation calculation, signed vector canonicalization, deterministic descending spectrum, orthogonal completion for zero singular vectors, explicit finite/shape/convergence limits. It does not form (A^T A), avoiding squaring the condition number. The rank threshold is absolute + relative × largest singular value.
- `PivotedQr::factor`: deterministic column-pivoted Householder QR, exact remaining-tail norm recomputation, scaled reflectors, leading-diagonal numerical rank estimate, thin Q, R and pivot permutation. It is rank revealing in the usual approximate QR sense, not a proof of numerical rank for adversarial inputs.
- `least_squares_min_norm`: native thin-SVD truncated pseudoinverse solve for vector or multiple RHS. F64 exponent/significand quotient calculation avoids representable projection results being lost through intermediate overflow/underflow. Supports overdetermined, wide, rank-deficient and empty systems; does not form normal equations.
- All methods reject nonfinite input, unrepresentable output, overflow, wrong dtype and a global scaling ratio that would erase a nonzero input component. SVD returns an explicit error when its sweep limit is exhausted. No unbounded performance or extreme dynamic-range claim.

Independent reference sources inspected at [Reference-LAPACK 6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca](https://github.com/Reference-LAPACK/lapack/tree/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca): `SRC/dgesvd.f::DGESVD` (thin/full singular factors), `SRC/dgeqp3.f::DGEQP3` (rank-revealing column pivots) and `SRC/dgelsd.f::DGELSD` (rank cutoff and minimum-norm least squares). LAPACK's algorithms are not embedded or called by AixrTensor. The actual independent binary qualification loaded the installed Linux LP64 `liblapack.so.3.12.1` using `dlopen`, not a claim that this installed library was built from the source audit revision.

| Qualification | Actual result |
|---|---|
| Independent native reconstruction, U/V/Q orthogonality, rank, pivot and scaled residual | 192 nonempty random rectangular decompositions (64 shapes × 3 magnitude scales 1, 1e-300, 1e300), plus repeated, zero, rank-deficient, 1e308, empty and failure cases |
| Actual LAPACK dgesvd / dgeqp3 / dgelsd | 432 matched matrix cases with tall/wide, dependent/full-rank, 1 / 1e-200 / 1e200 scales, rank cutoff 1e-12 |
| Max scaled singular spectrum deviation | 4.884981308350689e-15 |
| Max scaled pivoted-R diagonal deviation | 8.881784197001252e-16 |
| Max relative minimum-norm solution deviation | 1.609815395218471e-13 |
| Rank | Exact agreement with LAPACK DGELSD on all 432 cases |

Reproduce: `cargo test --locked -p aixr-linalg`, then Linux with installed LP64 LAPACK `cargo test --locked -p aixr-linalg --test lapack_reference -- --ignored --nocapture`. The optional test is intentionally ignored in ordinary CI without the external library. No performance measurement or physical device claim.

## Transactional precision and learning-rate policy

`aixr-graph-grad::ManagedTrainer` is an additive API over the existing native graph backward/optimizer implementation. A scheduled logical update holds the same graph parameter projection over all its weighted microbatches. Constant, linear warmup + cosine, and step-decay policies use the number of committed logical optimizer updates, not attempts, microbatches or per-parameter moment counters. Cancellation and overflow do not change the schedule position.

Optional exact power-of-two dynamic loss scaling really multiplies the scalar loss and supplies a scaled seed to the native reverse-mode Tape. The returned gradient is widened and unscaled before microbatch weighting, clipping and the optimizer. Any nonfinite scaled loss/native gradient skips the entire candidate, preserving all master parameters and moments, and backs off the scaler; a successful interval can increase it. Nonfinite original forward results, invalid feeds, compact conversion errors, optimizer errors and cancellation remain explicit errors. No assumption is made that every nonfinite scaled gradient would be mathematically finite without scaling.

Optional F16 or BF16 compact parameter storage retains exact u16 words and keeps F32 master values and F32 optimizer moments. Each forward snapshot materializes rounded F32 values from the compact words. Backpropagation treats the rounded snapshot as the trainable value and applies its derivative to the master (straight-through storage projection). The next compact projection is validated before commit; an out-of-range F16 conversion cannot leave a partially updated master. **The graph kernels are F32 CPU operations, not native half-precision compute.** This does not close GPU/half arithmetic training.

Checkpoint `AXPOLICY`: fixed binary schedule/scaler metadata, nested existing graph/parameter/optimizer checkpoint, graph fingerprint and checksum, authoritative caller limits. Compact words are reconstructed from validated F32 masters. Scaler state and learning-rate position resume exactly. Checksums diagnose corruption, not malicious authentication.

Reference source: [PyTorch ba56102387ef21a3b04b357e5b183d48f0afefc7](https://github.com/pytorch/pytorch/tree/ba56102387ef21a3b04b357e5b183d48f0afefc7), `torch/amp/grad_scaler.py::scale,unscale_,step,update`, read for update/skip contract only. No PyTorch runtime or Python is required; no numerical parity against a PyTorch execution is claimed.

Actual native tests: 60 logical MSE updates each for F16 and BF16 compact parameter storage, both scaled and unscaled trajectories, exact master and storage-word agreement, independent weighted derivative, loss 10.546875 → 0. A later-batch seeded gradient overflow leaves earlier contributions and moment slots unchanged; power-of-two backoff restores success, then growth resumes. Exact AdamW restore/replay for 40 logical steps, compact conversion range rejection without mutation, corrupted checkpoint and invalid scaler bounds rejected.

## Dataset pipeline

`DatasetTrainer<S: BatchSource>` supports static native graph microbatches with positive weights, stable source fingerprint, explicit Keep/Drop tails, deterministic SplitMix64/Fisher–Yates permutation with rejection sampling, bounded actual prefetched sample windows and logical payload bytes. Epoch/cursor moves only after committing the optimizer (including rollback of a failed first window of a new epoch). Overflow retries the identical window. Validation performs actual weighted forward losses without altering trainer or cursor.

`JsonLinesSource` indexes native JSON-lines files with row offsets, record lengths, content digests and file/record/count caps, then lazily seeks and reads requested samples. Source identity and per-record digests check accidental content changes. This is a synchronous bounded prefetch adapter, not a background I/O thread or general dynamic batching. The `AXDATA01` checkpoint wraps native training state and stores source identity/seed/tail/epoch/cursor; restore verifies cursor against committed optimizer steps and rebuilds the same permutation. No prefetched feed data is serialized. Tests use an actual file source and on-demand reader, cap faults, cancellation, wrong loss, mutated records, weighted validation, changed-source rejection, deterministic replay across epoch boundaries and overflow retry.

## CPU collectives

`aixr-collective::CpuGroup` creates distinct noncloneable rank handles for actual rank threads. Native CPU F32/F64 rank-ordered sum/product/min/max, all-gather, reduce-scatter and rooted broadcast use strict shape/dtype contracts and existing native tensor math/copy/slice operations. Receive results share immutable backing where appropriate, with explicit aggregate logical byte accounting. Each generation permits one submission per rank and publishes all results only after native execution; already committed results remain valid even when a later cancellation/timeout poisons the group. Earliest rank deadline controls publication. Cancel, timeout, rank drop, inconsistent metadata/op, input/output/retained handle/work caps and nonfinite arithmetic fail the group terminally, preventing stale generation reuse. Native compute occurs outside the coordination lock, and late output after abort is discarded. No per-kernel preemption is claimed.

Test: four rank threads × 96 actual successive generation operations, varying arrival order; independent integer-valued F64 oracle, exact rank-order-sensitive F32 sum, scalar/empty/strided input, six classes of terminal failure, rank drop/cancel and generation reuse. Reference source: [NCCL 351f33fd087e0c4d0cfb99f1c61dc13da7996c28](https://github.com/NVIDIA/nccl/tree/351f33fd087e0c4d0cfb99f1c61dc13da7996c28), `src/collectives.cc::ncclAllReduce,ncclAllGather,ncclReduceScatter,ncclBroadcast`, contract study only; no vendor code copied. No physical accelerator, process transport, network or NCCL runtime used.

## Frozen acceptance scope

| W15 row | W16 implementation | Status |
|---|---|---|
| G23 | Rectangular native SVD and actual LAPACK qualification | Accepted for explicit checked native F64 scope |
| G24 | Deterministic pivoted QR and actual LAPACK comparison | Accepted |
| G25 | Minimum-norm rank-deficient/wide least squares, actual LAPACK rank and solution reference | Accepted |
| G15 | Native scaled reverse pass/single transactional update, master weights, grow/backoff/checkpoint/real parity | Accepted for native CPU graph policy; no half-kernel claim |
| T06 | Actual committed-step warmup/cosine/decay schedule and checkpoint | Accepted |
| T10 | Bounded static graph streaming file/source adapter, actual prefetch, weight/tail, deterministic cursor, validation and restore | Accepted; asynchronous reader/general dynamic batches outside scope |
| G12/G13 | Actual rank-scoped local CPU reductions and collectives | Partial; physical multi-device events and transport remain |
| T08 | Native F16/BF16 stored words, F32 master/moments, seeded loss scaling | Partial; actual half arithmetic/GPU training remain |
| T07/T09/T11/T12/T13 | No optimizer groups/general DAG rematerialization/distributed training/device backprop/checkpoint retention changes | Open |

Run native gates: `cargo test --locked -p aixr-linalg -p aixr-graph-grad -p aixr-collective`; repeat in release; `cargo clippy --locked -p aixr-linalg -p aixr-graph-grad -p aixr-collective --all-targets -- -D warnings`; invoke the actual LAPACK test separately as above. Hardware qualification, external training benchmark, and physical rank transport remain NOT_RUN.
