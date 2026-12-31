# Native host arena execution

A deliberately narrow CPU executor over aixr-memory::BufferPool storage.
It uses the graph validator's actual dependency DAG and deterministic
topological order, computes root-storage lifetimes, and executes native
scalar byte-buffer kernels directly without intermediate Tensor allocation
or delegating ops to a separate executor.

## Plan and execution

- Inputs start at step 0. Each materialized node creates a root interval;
  every direct consumer extends it. Reshape/contiguous views share the
  input root; all alias consumers extend the root lifetime.
- Graph outputs, including aliases and input outputs, hold their root
  through the end of execution. Closed lifetimes may share a slot only
  if the old endpoint is strictly before the new producer step.
- Deterministic best-fit slot assignment prefers existing sufficient
  capacity, otherwise the least capacity growth. Each slot is allocated
  once as a real aligned host-pool Buffer; an output kernel mutates it
  directly. Slot ownership is checked before every consumer, output
  allocation IDs before/after mutation must agree, and retained outputs
  are checked before readback.
- The run_distinct control uses the same kernels, same data and same
  alias policy, but no lifetime-based slot reuse. This measures real
  retained capacity and allocation counts, not an estimated reduction.

Supported: contiguous F32/F64, same-dtype broadcast Add/Sub/Mul/Div,
vector and broadcast-batched MatMul, multi-axis Sum/Mean/Max/Min/LogSumExp, Relu/Neg/Abs, explicit Cast, reshape and contiguous identity
aliases. Unsupported operations, layouts, shape mismatch, implicit
promotion, cycles, overflow and resource limits are rejected. No arbitrary
strides, GPU execution or CPU fallback. It is a correct scalar CPU path,
not a speed claim over optimized native GEMM.

## Evidence interpretation

The host pool measures actual retained Vec capacity including allocation
alignment and size-class rounding; this is not RSS or hardware memory.
The arena byte budget covers retained host-pool storage only. The report
also includes measured input-resolution and returned output Scalar Vec
capacities, and a conservative 256-byte bound for scalar/index payload
scratch. accounted_payload_peak_upper_bytes sums these with measured
peak physical pool capacity, conservatively overcounting stages that
do not overlap. Metadata/maps, caller-owned input data, serializer
allocations, compiler stack frames, OS pages and allocator overhead are
outside this payload accounting. No dense intermediate activation is
allocated outside the pool.

On the provided out-of-order graph, both arena policies and ordinary
native graph execution match the independent scalar F64 reference.
Measured distinct-root baseline vs reusable arena: 240 vs 112 bytes of
actual retained host capacity and 8 vs 4 physical allocations, with four
real slot reassignments. Requested capacities without and with reuse are
136 and 72 bytes. These are fixture-specific measurements, not guaranteed
savings for arbitrary graphs.

## CLI

    cargo run -p aixr-execution-plan -- inspect crates/aixr-execution-plan/fixtures/reuse.axt.json
    cargo run -p aixr-execution-plan -- run crates/aixr-execution-plan/fixtures/reuse.axt.json 4096
    cargo run -p aixr-execution-plan -- run-distinct crates/aixr-execution-plan/fixtures/reuse.axt.json 4096
    cargo run -p aixr-execution-plan -- verify crates/aixr-execution-plan/fixtures/reuse.axt.json 4096

Optional external input file is the native JSON or SafeTensors format.
Errors exit 2; numerical verification mismatch exits 3.

## Independent comparison

Pinned [ONNX Runtime](https://github.com/microsoft/onnxruntime/tree/f217402897f40ebba457e2421bc0a4702771968e)
source commit f217402897f40ebba457e2421bc0a4702771968e (tag v1.22.0,
MIT license) inspected locally:

- onnxruntime/core/framework/mem_pattern_planner.h:
  MemPatternPlanner::TraceAllocation searches gaps among active
  memory blocks, extends the backing range with checked arithmetic when
  necessary; TraceFree removes active allocations; GenerateMemPattern
  exports offsets and sizes.
- onnxruntime/core/framework/ort_value_pattern_planner.cc:
  OrtValuePatternPlanner::TraceAllocation, TraceFree and
  GeneratePatterns organize patterns by execution memory location.
- onnxruntime/core/framework/execution_frame.cc:
  ExecutionFrame::GeneratePatterns obtains the execution frame's
  pattern from its planner.

Our static closed interval method assigns independently allocated slots
instead of sub-offsets of one backing region; it explicitly retains
view-root allocations and validates each write. No ORT code is copied.
There is no ORT allocation-performance comparison; actual same-input
numerical comparison uses an original C harness in
tests/reference/ort_arena.c. ONNX Runtime 1.22.0 C API executed the
equivalent opset-13 graph with graph optimizations disabled, twice on the
same session. Both outputs V and F matched the native arena exactly
([1,4,0,0] each). Reproduce against the upstream binary release:

    cc -std=c11 -O2 -I"$ORT_ROOT/include" crates/aixr-execution-plan/tests/reference/ort_arena.c -L"$ORT_ROOT/lib" -Wl,-rpath,"$ORT_ROOT/lib" -lonnxruntime -o /tmp/aixr-ort-arena
    /tmp/aixr-ort-arena
    cargo test -p aixr-execution-plan true_reuse_alias_retention_and_parity -- --nocapture

The production executor never links or invokes ORT.

The prepared host arena and direct native worker path support vector
promotion, both-sided batch broadcasting and deterministic multi-axis
reductions using checked persistent indexed layouts, without physically
expanding input batches. Actual prepared workers and serial arena match
the independent coordinate oracle. The arena continues to reject
unsupported noncontiguous graph views explicitly.

## Explicit retained-RHS CPU route

Prepared execution can opt into a native bounded cache of immutable inline
rank-two RHS matrices using the resident packed GEMM path. Batch-invariant
contiguous LHS vectors and batches fold into row tiles without physically
expanding the RHS. Cache capacity, route and pack reuse are reported
separately from host arena storage. The default scalar prepared path is
unchanged. Unsupported pack/layout/budget combinations reject rather than
silently using a different execution path; native portable and AVX2
implementations preserve the strict ascending K arithmetic contract.
