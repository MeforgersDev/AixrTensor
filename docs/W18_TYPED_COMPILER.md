# W18 typed compilation, checked execution, QDQ and native unary fusion

Base `8a1a74aa82c69b261fa5247174ffdac3a876eba6`.

## Source-backed comparison

These independently authored Rust implementations do not call a competitor
during ordinary execution. Reviewed actual upstream source at the following
pins (licenses as in `docs/competitive-audit/graph-formula.md`):

- CubeCL `b0f5047569e3841fc28489df5a66d91e36b36e37` (MIT OR
  Apache-2.0), `crates/cubecl-opt/src/passes/simple_cse.rs`
  `ExpressionKey::new` (56) and `SimpleCSEPass::run` (118), uses ordered
  opcode/operand/type keys plus a memory-version dependency when available;
  `sccp.rs::sccp` (107) and pass `run` (118) perform constant propagation.
  Aixr's immutable typed graph now has exact ordered CPU-only keys including
  serialized opcode attributes, shape and dtype; it does not claim general
  CubeCL SSA or mutable memory-version analysis in this change.
- ONNX Runtime `f217402897f40ebba457e2421bc0a4702771968e` (MIT),
  `onnxruntime/core/optimizer/constant_folding.cc::ConstantFolding::ApplyImpl`
  (143), deterministic/provider checks (192) and QDQ unit preservation
  (205–210). Aixr uses its native typed CPU dispatcher and explicit strict
  effect allowlist; arbitrary domain or quantization-unit execution is never
  silently erased by folding. Binary result bits are independently replayed
  through a replacement constant before admitting a fold.
- Burn `1bd6e1cd3925b800242df176621f3a9fdd9ff825` (MIT OR Apache-2.0),
  `crates/burn-fusion/src/stream/execution/processor.rs::process` (36)
  and cached-plan dispatch (78), bounded handling of noncacheable streams
  (132); prior read of `crates/burn-cubecl-fusion/src/engine/fuser.rs`
  `TraceOperationFuser::can_fuse` (49), `OperationFuser::fuse` (88).
  Aixr's explicit typed CPU plan cache owns immutable validated snapshots with
  exact graph/layout/limits/pass-policy keys and leased LRU capacity. Its
  native single-buffer ordered unary kernel requires only one result backing
  and does not fuse through guards, named outputs or fanout. This is not
  Burn's general GPU fusion/cache policy or kernel codegen.

## Qualification evidence

| ID | Actual native scope and gate |
|---|---|
| GF01 | `aixr-opt::typed::optimize_typed` six-dtype structural CSE. 5,244 randomized source/optimized binary output scalars exact against independent F32/F64/I32/I64/U8/BOOL arithmetic and layout oracle, exact operand order/shape/type, 16 reruns through one immutable plan preserve signed-zero and distinct NaN payload bits on view/select paths and previous owned output remains unchanged. Unknown opcodes and malformed dead nodes reject. |
| GF02 | Explicit native immutable-total allowlist plus checked/domain/index/quantization boundaries survive DCE, including unrequested invalid intermediates and original observable rejection order. Actual bounded native constant fold uses binary output and exact replay; nonfinite payload, views, uncertain operations, and failed/capped folds remain executable; unknown nondeterministic opcode is rejected by schema. New real F32/F64 affine `QuantizeLinearU8`/`DequantizeLinearU8` per-tensor or per-axis kernels preserve exact U8 code payload and scale/zero-point/axis, never erase the QDQ boundary. Native source/optimized and independent integer ties-even oracle plus official ORT 1.22.0 CPU C runner: 30 same opset13 F32 ModelProto+feed runs, 10,524 exact code/dequantized outputs across rank2/rank3, per-tensor/axis 0/1/2. Native F64 separately tested; no ORT F64 operator claim. CPU-only, U8-only storage, no unsupported quant format alias. |
| GF04 | Real `aixr_typed_graph::execute_observed` dispatcher emits Started/Completed and actual result backing events; failure returns no outputs and exact attempted/completed node counts. Six hidden checked-domain cases (log, exp overflow, sqrt, divide by zero, F32 narrowing overflow, negative-power zero) attempt only 4–7 of the full 29–33 native nodes, last event is the failing guard's Started, remaining nodes undispatched. Production shared Runtime failed job followed by valid job independently confirms no stale partial output. The event counts are real dispatch counts, not inferred FLOPs. |
| GF05 | F32/F64/Bool formula, checked eager select, native sin/cos/tanh/sigmoid/softplus/powi, stable extreme values, signed zero, cast, comparison, optimized/unoptimized native typed graphs and independent scalar primitive oracle: 240 exact outputs. Hidden branch domain and narrowing overflow tested above. Other typed Select storage widths separately verified; no generic GPU transcendental claim. |
| GF07 | Optional `aixr-opt::typed_fusion::fuse_unary_chains` + actual `aixr_core::ops::unary_chain` + typed runtime. Seven ordered native unary kernels become one real single-buffer CPU dispatch; independently exact 4,096 F32 + 4,096 F64 values including signed zeros and extreme finite inputs, separate/fused/native common Runtime. Observed distinct result-payload backing 7→1 allocations, F32 114,688→16,384 B, F64 229,376→32,768 B (not allocator RSS; temporary metadata excluded). Both paths native CPU, no device transfers/fallback. Guard/named-output/fanout/step/region/byte limits produce explicit planner declines; noncontiguous, empty and sign/NaN bit paths exact. Release 21 alternating runs of 65,536 F32 outputs, source median 5.478155 ms/p95 23.253212 ms, fused median 5.613229 ms/p95 28.069841 ms in this contended cloud sample: **no speedup demonstrated** despite reduced materialized outputs. |
| GF08 | `TypedPlanCache` exact backend/graph/constant bits/shape/dtype/layout/limits/pass-policy specialization; actual materialization of padded reversed and zero-stride external reads, signed affine span validation, no mutable buffer alias. Arc leases prohibit reclaiming live plans. Idle LRU eviction/failed miss atomicity, cap/pressure and invalid view/BOOL/graph/no stale reuse tests; 8 concurrent clients one compilation/7 cache hits and 4,352 exact native scalar outputs over 136 jobs. New shape, dtype, stride/offset/backing, limits, and pass options miss; strict Vulkan unsupported with no fallback. Cache charge is conservative logical and serialized bytes, not physical resident RSS. |

Native SoftwareCpu Vulkan preflight explicitly rejects the new QDQ/unary
chain and CPU-only formula ops before any Vulkan traffic; native counters
unchanged, zero live bytes. Hardware GPU execution of these kernels is not
claimed. W18 effect/alias mutable regions, general cross-backend codegen,
multi-output/multi-operation fusion and hardware/resource lifetime are not
inferred from these bounded gates.

## Reproduction

    cargo test --locked -p aixr-core -p aixr-opt -p aixr-typed-graph -p aixr-formula-compiler
    cargo clippy --locked -p aixr-core -p aixr-opt -p aixr-typed-graph -p aixr-formula-compiler --all-features --all-targets -- -D warnings
    ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0 bash crates/aixr-opt/tests/reference/run_qdq_ort.sh
    cargo test --locked -p aixr-opt --release --test typed_fusion benchmark_actual_fused_native_kernel -- --ignored --nocapture
    AIXR_TEST_REQUIRE_SOFTWARE=1 cargo test --locked -p aixr-typed-graph --features vulkan --test native_select unsupported_native_cpu_variants_fail_vulkan_preflight_before_device_traffic -- --ignored --nocapture

The ORT harness reuses the independent C API runner already in
`aixr-onnx/tests/reference/typed_dynamic_ort.c` with graph optimizations
disabled. It receives generated ModelProto files and AXTBIN01 exact inputs,
allocates ORT-owned buffers, executes the original operators, and writes
exact output bytes. No Aixr runtime is linked into that executable.
