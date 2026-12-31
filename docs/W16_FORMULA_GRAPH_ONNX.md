# W16 native CPU formula, graph transforms and ONNX slices

Scope: W15 75c567c graph/CPU baseline. Native paths execute owned tensor
storage; they do not call the formula scalar evaluator or ONNX Runtime.
Optional ORT tools are separately linked references.

- GF05a–g: actual six-dtype Select with independent Bool condition,
  right-aligned multidirectional branch broadcasting and no arithmetic masking.
  Selection preserves I64/U8/I32/Bool and float signed zero; NaN/Inf classes
  follow the typed graph's existing canonical literal policy. Native F32/F64
  Sin/Cos/Tanh/Sigmoid/Softplus/PowI, bounded signed exponent and no implicit
  promotion. Common Runtime dispatcher executes the same formula graph.
  990 F64 + 891 F32 outputs bit-exact to independent expressions; 99 centered
  differences max abs 7.344014285593e-11. Plus large-phase trig, quadrature,
  signed zero, ±1000 stable activations, exponent ±1024 and overflow.
- GF04: finite checks are native DAG nodes; dependent operations consume
  only guarded values. Direct borrowed logical storage scan (incl. strided
  and broadcast views), no intermediate literal copy. Failed check aborts at
  guard boundary and returns no outputs, including masked domain errors.
  Generated guard IDs preserve formula node and logical row diagnostics.
  Requested outputs alone are returned; no extra observation payload.
  Successful work report is verified shape-derived bound, not measured FLOPs.
- GF16: explicitly specialized input shapes expand to declared target,
  with checked rank/element/byte and dtype limits, two-sided singleton,
  scalar and zero extents. Native explicit expanded cotangent reduction and
  reshape realizes the broadcast adjoint, preserves dtype, checks finite
  values, and verifies five independent loss derivatives via centered
  differences. General formula reverse-mode graph lowering (GF15) is separate.
- GF01/GF02: deterministic AXT CPU CSE expanded to ten additional pure operation
  names. Clamp bounds represented by exact IEEE bits; operand order preserved.
  Native constant folding expanded for materialized results including
  elementwise ops, concatenation/stack and log reductions where exact layout
  permits. Actual transformed outputs checked bit-for-bit against original.
  General typed effect-aware provider/QDQ folding remains open.
- G06: versioned ordered pass pipeline over native verified prune, exact CSE,
  constant fold or combined passes, bounded rounds/runs and distinct
  convergence/limit stops, cumulative folding work and payload caps, original
  input/output metadata verification each stage, native exact verification
  including signed zero. Resource report includes shape-derived work and
  liveness, not measured RSS or speed. Source reference: ONNX Runtime
  f217402897f40ebba457e2421bc0a4702771968e
  onnxruntime/core/optimizer/graph_transformer_mgr.cc (SetSteps, Register,
  ApplyTransformers iteration and convergence); independently implemented.
- ONX06–08: opset-13 F32/F64 variadic Min/Max (single operand identity,
  ordered multi-operand fold), Clip with external scalar bound inputs,
  optional finite dtype defaults and reversed finite bounds. Synthetic IDs
  cannot collide with declared/input/future source IDs; lowered/input/logical
  budgets enforced. Actual pinned ORT 1.22.0 CPU (git
  f217402897f40ebba457e2421bc0a4702771968e), optimization disabled:
  126 F32 + 126 F64 exactly equal to independent scalar oracle, and exact
  same native CLI/native graph results. Existing reductions ORT reference:
  41 F32 (max abs 8.71615037923e-08) + 41 F64 exact. Reproduce via ORT_HOME
  and crates/aixr-onnx/tests/reference/run_expanded_ort.sh or
  run_reduction_ort.sh. Wrong-rank/mixed-dtype/NaN bound initializer rejected.
  Dynamic nonfinite-bound equality is not claimed.

Actual Mesa SoftwareCpu Vulkan test demonstrated unsupported Select/float
formula operations fail before device traffic (stats unchanged, live bytes
zero). Physical GPU not accessed. GPU implementations of these float ops
remain open, no CPU fallback. Formula IEEE raw NaN payload bridge remains
explicitly unsupported. General ONNX typed/dynamic/control-flow importer and
provider optimizer (G19), full formula IR adjoints and GPU kernels remain open.
