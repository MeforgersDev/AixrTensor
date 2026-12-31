# W17 native typed interchange, symbolic ONNX, derivatives and sparse graph

Baseline: `d3cfb6ef3f5ed9d6a12bea2407b39f3d9de016d6`.

## Source-backed scope

Independent implementations; no upstream computation wrapper or vendor code.

- ONNX schema pin `3bf92c03a9f27eba3bda1e5b9e63ea20ec213557`
  (Apache-2.0), actual source `onnx/onnx.proto3` ModelProto at 357,
  GraphProto at 456, TensorProto at 499, TensorShapeProto at 687,
  TypeProto at 706 and AttributeProto at 122; `onnx/defs/controlflow/defs.cc`
  If/Loop at 25/210, `onnx/defs/tensor/defs.cc` Reshape/Shape/Slice/
  GatherElements/Squeeze/Unsqueeze/GatherND at 231/420/833/1663/1711/
  1820/3488 and `onnx/defs/math/defs.cc` Expand at 1720. New profile
  explicitly pins IR 7–10/opset13; newer schema revisions are not
  accepted just because a common operator name exists.
- ONNX Runtime MIT `f217402897f40ebba457e2421bc0a4702771968e`,
  `onnxruntime/core/graph/graph.cc::InferAndVerifyTypeMatch` (2813),
  `Resolve` (3322); `core/framework/graph_partitioner.cc::Partition`
  (1162) and `core/optimizer/graph_transformer_mgr.cc::ApplyTransformers`
  (22). Actual CPU control implementations
  `core/providers/cpu/controlflow/if.cc::If::Compute` (257) chooses
  one branch and `loop.cc::LoopImpl::Execute` (495) observes condition
  and trip count. Aixr requires equal branch dtype/shape and one
  invariant-shape carry; unlike the wider ORT control implementation,
  no optional trip/condition, multiple carries, scans or dynamic output
  geometry are claimed.
- PyTorch BSD-style `ba56102387ef21a3b04b357e5b183d48f0afefc7`,
  `tools/autograd/derivatives.yaml` matmul (383), maximum (1124),
  minimum (1186), sqrt (1617), where (1932), relu (2096). The native
  compiler retains its existing explicit tie/singular/zero-seed policies
  rather than claiming PyTorch-specific rounding or gradient semantics.
  Actual CSR native storage/dispatch source
  `aten/src/ATen/native/sparse/SparseTensorMath.cpp::coalesce_` (195),
  `SparseCsrTensorMath.cpp::addmm_out_sparse_csr_native_cpu` (525)
  and `addmm_out_sparse_compressed_cpu` (580). New independently
  written block-row traversal and native gradient preserve actual
  sparse storage, not PyTorch/MKL calls.

## Qualified bounded rows

| ID | Evidence and remaining boundaries |
|---|---|
| GF06 | Canonical AXTBIN01 binary six-dtype owning representation, exact IEEE NaN payload/signed zero/infinity through native views, C ABI and logical row-major copy. JSON remains canonical special-category tokens, not payload preservation. Native arithmetic is IEEE and does not promise NaN payload retention through arithmetic. |
| G19 | Separate strict typed/symbolic ONNX importer and actual native checked six-dtype graph. Add/sub/mul/div (explicit integer profiles), comparison/Bool/Where, integer/float matmul, reductions, static/specialized Shape/Reshape/Expand, concat/slice/squeeze/unsqueeze/transpose and negative native Gather/GatherElements/GatherND normalization. Actual official pinned ORT 1.22.0 CPU same-model reference for 1,026 exact typed/dynamic values over 12 shape runs, plus 12 exact control-flow values over six nested If/Loop cases. Unsupported opset, attributes, schema, storage and unsupported casts/index geometry reject. Further opsets, broad operator coverage, provider optimization, optional/multi-output/changing-shape control and negative slice steps remain open. |
| GF12 | Immutable typed symbol bindings, exact shared-symbol equality and explicit inclusive ranges, inferred metadata validated against output/declaration, zero axes and malformed/overflow/cap checks. Native LRU shape-keyed plan cache reruns the same validated executable, bounded plan count/logical bytes and failure-preserving evictions. Packed-specific and formula-shape-wide caches remain separate. |
| GF15 | Checked native formula graph JVP/VJP through same reusable typed Runtime worker, native per-node guards and safe zero-seed masks (singular derivative operands masked before eager native arithmetic), explicit tie/zero subgradients and straight-through cast; exact primal+gradient alias/duplicate output reconstruction, original-shape broadcast cotangent reductions. F64 independent 35 finite-difference values, F32 scalar derivative oracle, inactive singular domain/cancel/shape/zero-axis tests, exact generated native graph checkpoint verified by re-lowering same checked signature. No Hessian/GPU training inference. |
| G16 | Real canonical BSR with checked tail padding, bounded direct CSR→BSR conversion, explicit same-shape mixed CSR/BSR batch containers, sparse native graph matmul chain with no dense left operand and exact native reverse gradients preserving stored pattern/padding plus shared batch RHS gradients. Independent native F32/F64 arithmetic, central FD, actual sparse storage retained bytes and conservative forward/training logical bounds. Generic heterogeneous provider dispatch and GPU sparse acceleration are separate. |

GF11 is **partial**: checked regional native graph stages, lazy If, nested
condition/iteration bounded Loop and one carried phi-like value. Both arms
and the loop body shape-verify before arithmetic. No generalized effect IR,
CSE/SCCP through region side effects or arbitrary loop/scan contract.

G17 remains **open**: actual CPU sparse kernels, but no native GPU sparse
kernel or physical accelerator memory qualification. G26/G28 remain open
beyond this bounded native binary/parser/ABI work. Physical hardware and
Windows native C are not tested by this lane.

## Reproduction

    cargo test --locked -p aixr-onnx -p aixr-typed-graph -p aixr-typed-graph-capi -p aixr-formula-compiler -p aixr-sparse --all-features
    cargo clippy --locked -p aixr-onnx -p aixr-typed-graph -p aixr-typed-graph-capi -p aixr-formula-compiler -p aixr-sparse --all-features --all-targets -- -D warnings
    cargo test --locked --release -p aixr-sparse --test block_batch -p aixr-formula-compiler --test native_derivatives -p aixr-typed-graph --test binary_exact -p aixr-onnx --test typed_dynamic
    ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0 bash crates/aixr-onnx/tests/reference/run_typed_dynamic_ort.sh
    ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0 bash crates/aixr-typed-graph-capi/tests/run_c_harness.sh release

The independent ORT C driver does not link any Aixr code; it reads exact
binary fixture feeds into ORT-owned tensors, executes the same original
generated ModelProto with graph optimization disabled, and writes the
exact output bytes. The native tests separately compute an independent
mathematical oracle before comparing the native output to ORT. No Python
execution path or vendor code is required.

CLI exact native profile:

    aixr-onnx import-typed MODEL.onnx INPUTS.json OUTPUT.axt.json
    aixr-onnx run-typed MODEL.onnx INPUTS.json
    aixr-onnx run-typed-binary MODEL.onnx INPUTS.axtb OUTPUT.axtb
    aixr-onnx run-control MODEL.onnx INPUTS.axtb OUTPUT.axtb

Binary format: 8-byte magic AXTBIN01, little-endian u32 tensor count,
strict lexicographic unique UTF-8 names. Per tensor: u32 name byte count,
u8 dtype (1 F32,2 F64,3 I32,4 I64,5 U8,6 BOOL), u8 rank, two reserved
zero bytes, u64 payload byte count, name bytes, rank u64 extents,
then exact row-major little-endian payload. BOOL bytes must be 0/1;
trailing payloads and duplicate IDs are rejected. Stateless additive
C `aixr_tgraph_execute_binary` length query executes the graph and
returns exact required bytes; result buffer is unchanged on failure
or insufficient capacity. Foreign pointer allocation validity remains
an explicit caller obligation, not an inferred provenance claim.
