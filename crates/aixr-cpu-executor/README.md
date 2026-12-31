# Aixr CPU executor

A persistent native Rust worker pool for deterministic tiled CPU work.
Uses standard threads, Mutex/Condvar FIFO job queue, bounded completion channel,
atomic cooperative cancellation and checked allocation/size arithmetic.
No Rayon or Candle runtime dependency, no unsafe Rust.

## Lifecycle, admission and completion

- CpuPool::new(PoolConfig { workers, queue_capacity }) starts exactly the
  requested number of named threads (1..=256). Queue capacity 1..=1,048,576.
  If spawn fails after partial startup, already-started workers are closed
  and joined. No fallback to caller-thread execution.
- map_tiles(items,tile_size,token,callback) is synchronous and can be called
  concurrently from ordinary host threads. Tile size >0. Partition is
  contiguous, deterministic [start,end) with stable tile index. Execution
  order is not guaranteed; returned results are in tile-index order.
- Queue has hard job-count capacity; producers wait on a Condvar, workers
  signal available space after popping. Per call, at most queue_capacity +
  worker_count admitted jobs are outstanding. Results travel through a
  size-bounded completion channel, then are assembled in tile order. Bounds
  are job/result **counts**, not arbitrary callback capture/result byte
  sizes, input/output tensor storage or allocator capacity. The result vector
  retains one slot per tile; there is no streaming result API.
- Nested synchronous submissions from any executor worker (same pool or
  another) return NestedSubmission instead of running inline or deadlocking
  on an executor's own queue. Arbitrary user callback dependencies can still
  deadlock; caller is responsible for their own synchronization.
- A shared CancellationToken is monotonic. Cancellation checked before call,
  during admission (condition-variable wait checks approximately every 10 ms),
  before worker callback, and at final return. Running callbacks must call
  token.check() to cooperate. Cancellation cannot forcibly terminate native
  threads. All admitted jobs are drained before returning, including pending
  cancelled jobs which skip callback execution. No partial result is returned.
- Ordinary unwind panics from callbacks are caught and converted to typed
  TaskPanicked with tile index, worker remains reusable. User errors remain
  typed. On receiving a failure, no further tile admissions; previously
  admitted tiles are drained. Among admitted failures report lowest tile
  index, unless caller token was cancelled (Cancelled takes precedence).
  Panic hooks may still print. Panic=abort, process abort, unrecoverable OOM,
  and adversarial double-panics/destructors are not containable in-process.
- shutdown consumes pool, closes queue, joins workers and returns unexpected
  join errors. Drop also closes and joins (cannot report error). Because
  synchronous calls borrow the pool, normal safe callers must finish
  outstanding calls before explicit shutdown/disposal. No forced shutdown
  of a blocked callback.
- stats exposes queued/peak jobs, admission waiters, and saturating lifetime
  submitted/completed/panicked counters. Snapshot counters can change as
  workers finish; completed can momentarily lag returned tile results,
  since worker completion accounting happens after sending result.

## Native tensor work

matmul implements rank-two strict native F32/F64 multiplication (mixed
promotes F64). Logical views materialized; worker jobs own row-tile outputs,
native accumulation ascends K, no reassociated cross-worker reductions.
sum_rows accumulates columns in native order. Both support empty axes,
checked dimensions, cancellation checks during row/K or column loops,
and combine tile results in original order. These are reference native
kernels, not replacements for optimized GEMM; no SIMD, batched GEMM, affinity,
work stealing, graph integration or performance guarantee. Tensor outputs
are assembled into a final allocation; this incurs temporary tile storage.

## Validation

`cargo test --offline`, `cargo test --offline --release`, and
`cargo clippy --offline --all-targets -- -D warnings`.
11 tests covering deterministic partition/output, actual four-worker barrier
execution with distinct thread IDs, bounded queue, worker reuse, eight
concurrent submitters, error ordering, callback panic recovery, cancellation
before start/during work/during competing caller's full-queue wait, no
callbacks running after synchronous failure return, nested rejection in
same/other pool, checked extreme tile counts, shutdown joins, zero shapes,
invalid shapes, and 72 matrix/reduction configurations across worker counts,
native dtypes, odd row tile sizes and noncontiguous inputs against independent
host scalar loops. No benchmark was performed; no speedup claim.

## Inspected reference implementations

Candle commit
[e3e84bdddd7166561f862054a54a82fa49bde1b8](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8),
MIT OR Apache-2.0. Actual `candle-core/src/utils.rs` was inspected:
`BarrierPool::execute_chunked` (around line 319) distributes chunks by shared
atomic cursor and executes nested calls inline; `Drop for BarrierPool`
(around line 342) signals parked workers and joins them; thread count setup
and Rayon pool binding follow. Aixr instead uses bounded FIFO admitted jobs
and typed rejection of nested synchronous execution.

Also inspected installed registry source rayon-core 1.13.0 (MIT OR Apache-2.0),
VCS commit
[7af20d7692d5decbcb4adcaa079cd607e3e50814](https://github.com/rayon-rs/rayon/tree/7af20d7692d5decbcb4adcaa079cd607e3e50814)
from .cargo_vcs_info.json, package checksum
22e18b0f0062d30d4230b2e85ff77fdfe4326feb054b9783a3460d8435c8ab91.
Paths: `rayon-core/src/registry.rs` (`inject_or_push`, `inject`,
`in_worker`, `terminate`, `wait_until`, `steal`, `catch_unwind`).
Rayon has work-stealing/cross-pool machinery and panic handlers not replicated
by this deliberately simple FIFO implementation. Source-only comparison,
not external scheduling benchmark; no code vendored or copied.

Current native worker implementation extends the original rank-two/row-sum
subset to vector/broadcast-batched matmul and multi-axis sum, mean, max,
min and stable log-sum-exp. The prepared host arena shares immutable indexed
layouts with the direct executor; tile output remains bounded and native
arithmetic order is deterministic. Standalone logical strided views are
materialized before execution. This is not SIMD or BLAS performance parity.
