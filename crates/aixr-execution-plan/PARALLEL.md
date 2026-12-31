# Prepared parallel host-arena execution

The existing serial `run`/`run_distinct` and planner are unchanged. The
new explicit prepared CPU path composes the existing validated lifetime plan,
real host BufferPool, and persistent `aixr-cpu-executor::CpuPool`.

```rust
use aixr_execution_plan::{
    PreparedExecution, ParallelConfig, WorkerConfig, CancellationToken
};
// graph, limits and external are existing graph-schema values.
let mut prepared = PreparedExecution::new(&graph, &limits, ParallelConfig {
    arena_budget: 1 << 20,
    scratch_budget: 1 << 16,
    tile_elements: 256,
    workers: WorkerConfig { workers: 4, queue_capacity: 8 },
})?;
let first = prepared.execute(&external, &CancellationToken::new())?;
let second = prepared.execute(&external, &CancellationToken::new())?;
assert_eq!(second.evidence.arena_new_allocations_this_run, 0);
```

`new_distinct` provides the same execution with lifetime reuse disabled,
for actual capacity comparisons. The prepared object owns the immutable
graph/limits/plan snapshot, physical byte-arena buffers and persistent pool.
`plan()` exposes the read-only planning metadata. `execute` requires &mut
self; a single prepared arena is not concurrently executable. Dropping it
joins owned workers through the pool's existing lifecycle. The new path is
not automatically selected by the current generic graph/runtime dispatcher.

## Execution and accounting contract

- Same operation/layout restrictions as original host arena: contiguous F32
  or F64 rank-2 matmul, broadcast add/sub/mul/div, relu/neg/abs/cast, reshape
  and contiguous aliases. Arithmetic requires same dtype except explicit
  cast. No unsupported-operation fallback, dynamic shape replan, GPU,
  quantized, arbitrary-strided or batched matmul support in this path.
- Uses original graph validation, topological order, root-alias lifetimes,
  retained output protection and strictly disjoint closed interval reuse.
  Runtime ownership claims checked before every node and output. No clone
  of the underlying Buffer handles: Arc shares only RwLock handles, so
  physical Buffer mutation is unique and must retain allocation ID.
- Workers hold read locks on live immutable input buffers, calculate
  contiguous disjoint output-element ranges in native precision, stage
  each tile in a bounded byte buffer, then commit under an exclusive output
  lock. Stage is at most one tile per active worker, not a whole ordinary
  intermediate Tensor allocation. Matmul K loops ascend in native precision,
  preserving old strict rounding; worker order does not change results.
  Alias nodes do not submit any work or write memory. Node barrier drains
  all submitted tiles before publishing slot ownership; later nodes cannot
  overwrite a previous live input. Output lock serializes the short commit,
  not the mathematical tile calculation.
- Preflight scratch bound: max over materialized nodes of
  min(workers,num_tiles)*min(tile_elements,elements)*dtype_bytes. Actual
  Vec capacity is checked and accounted while active; if allocator supplies
  excess capacity that would exceed scratch budget, execution errors.
  Budget bounds admitted tile scratch capacity, not process RSS or transient
  allocator overhead. Arena budget is the existing allocator's actual
  retained physical capacity including alignment padding; graph ownership,
  input/returned Scalar staging, traces, task metadata, lock/thread stacks
  are outside it. Report explicitly separates actual arena capacity,
  allocation count/reassignments, measured live scratch peak, conservative
  preflight scratch bound and input/output Scalar capacities. Worker counts
  are observed tile completions and actual distinct ThreadIds, with pool
  lifetime queue/counter snapshots (completed may momentarily lag result
  delivery). No synthetic speed estimate or overall process-memory claim.
- Input resolution, node boundaries, tile loops, long K loops and output
  materialization check monotonic cancellation. No partial output returned.
  Worker pool drains already admitted work before error returns; next call
  reloads inputs, resets ownership and overwrites all required live values.
  Invalid inputs and cancellation do not increment successful-run counter.
  Unexpected internal panic/poisoned lock returns error; not a guarantee a
  poisoned arena can be reused. No forceful thread interruption.
- Each successful report asserts no new arena allocations relative to start
  of that run. Allocation IDs persist across repeated executions.

## CLI and verification
```sh
cargo run --offline -p aixr-execution-plan -- run-parallel \
  fixtures/reuse.axt.json 4096 512 2 1
cargo run --offline -p aixr-execution-plan -- verify-parallel \
  fixtures/reuse.axt.json 4096 512 2 1
```
Use a path relative to current working directory. Arguments after graph:
arena bytes, scratch bytes, workers, tile elements, optional inputs file.

Tests compare results against old serial arena, existing native graph
execution and independent graph/scalar reference. Repeated real buffer IDs
and zero new allocations, output alias retention/reuse, distinct physical
capacity baseline, duplicate edges and IEEE nonfinite/signed-zero behavior,
odd broadcast/matmul/cast dimensions and empty shapes, budget failures,
invalid external input recovery, cancellation and next-run recovery, CLI.
Independent math covers 32 combinations of two dtypes, four shapes, two
worker counts and two tile sizes. No timing/throughput claim.

## Inspected external source (source-only)
Pinned Candle commit
[e3e84bdddd7166561f862054a54a82fa49bde1b8](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8),
MIT OR Apache-2.0. Actual source checkout inspected:
`candle-onnx/src/eval.rs` `simple_eval`/`simple_eval_` (239–256,
337–359, final output extraction near 2573) stores tensor values in a
HashMap and inserts operation outputs; not the closed-interval byte-arena
algorithm used here. `candle-core/src/utils.rs` `BarrierPool::execute_chunked`
and Drop (319–365) use shared chunk cursor and persistent worker rendezvous.
Aixr uses its own bounded FIFO map_tiles implementation and explicit
lifetime-bound node barriers, not copied Candle source. This is a source
inspection, not a Candle execution or benchmark. Executed comparisons in
this wave are against Aixr serial/native graph and independent mathematical
oracle described above.

Observed CLI fixture (2 workers, 1-element tiles): 72 logical arena bytes,
112 actual retained arena capacity bytes, 4 lifetime allocations, 0 new
allocations during execution, 4 physical slot reassignments, 4 measured
live tile-scratch capacity bytes (8-byte preflight bound), 20 completed
tiles, 2 distinct worker threads, queue peak 4/4. Scratch concurrency is
schedule-dependent and may reach the preflight bound on another run.
Actual verify-parallel CLI returned passed=true, max absolute error 0
against the independent scalar F64 reference for both retained outputs.
The old serial distinct CLI on the same fixture retained 240 physical
capacity bytes, 136 logical bytes and 8 allocations. Parallel distinct
is independently compared with prepared reuse in the tests; reuse's
actual capacity is smaller, outputs equal.
