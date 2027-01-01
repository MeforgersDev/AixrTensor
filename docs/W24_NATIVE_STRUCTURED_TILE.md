# W24: native structured affine tile lowering (A-C11)

Pinned source comparison: MLIR/LLVM
[2078da43e25a4623cab2d0d60decddf709aaea28](https://github.com/llvm/llvm-project/tree/2078da43e25a4623cab2d0d60decddf709aaea28/mlir),
Apache-2.0 WITH LLVM-exception. Inspected actual
[Linalg/Transforms/Tiling.cpp](https://github.com/llvm/llvm-project/blob/2078da43e25a4623cab2d0d60decddf709aaea28/mlir/lib/Dialect/Linalg/Transforms/Tiling.cpp#L432)
`tileLinalgOpImpl` and `makeTiledShapes`/tile operand slicing,
cloning and insertion back. Aixr implements separate first-party native
rank-two affine iteration-map/tile lowering, not MLIR's generic operation
interface or passes.

`StructuredTileProgram`: two arbitrary signed, checked affine maps
(offset, row stride, column stride) over one resident input allocation,
F32 multiply plus finite constant bias producer, bounded ordered weighted
2D stencil consumer (up to 32 terms, coordinate radius <=4, finite weights).
CPU route independently evaluates global logical coordinates directly.
Native plan builds rectangular 2D dispatch grid with arbitrary tile height
and width (1..32), halo extents, cooperative vector gather width 1/2/4,
signed intermediate offset proof, explicit ragged masks, bounded shared
scratch and conservative padded-work cap. Map can represent transpose,
reversal, broadcast, padding strides; checked corners prove addressed
range, and conservative absolute component sum proves signed GLSL
intermediate representability. Output shape independent from input
allocation length. Native shader computes halo tile producer once per
represented halo coordinate, vector F32 producer arithmetic (scalar gathers
support arbitrary stride), publishes real shared data at a uniform workgroup
barrier, then computes ordered stencil accumulation from tile-local scratch.
Zero padding remains mathematically invariant under tile shape/vector width.
No global intermediate buffer, no host fallback, no physical performance
claim. Tile-local stencil stage currently scalar. Not arbitrary reduction,
matmul tiling, generic IR transformation or every MLIR tiling pass.

Published metrics are logical scratch size, conservative padded scalar work
(not hardware counters) and actual dispatches. Trusted glslangValidator and
spirv-val generate/validate closed shader. Real Vulkan descriptors, shared
memory, queue/fence and device readback. Shared native compile/dispatch
helper is generalized to output length and grid while prior pointwise
callers still use equal logical extents.

## Focused observed evidence

- Native CPU: 99 different geometry cases, 2,970 independent bit-exact
  dyadic F64-reference outputs.
- Mesa llvmpipe actual Vulkan software (validation enabled): six shapes
  (1x1, 3x7, 7x3, 9x17, 17x11, 33x35), three tile/vector geometries
  (3x5/w1, 8x7/w2, 16x13/w4), 18 dispatches, 4,614 independent exact
  outputs. Every accepted shader passed spirv-val. Map reverse/transpose
  with two-plane input, ragged rows/cols and halo crossing. Tests reject
  undersized storage, scratch cap and padded-work cap before dispatch.
- Actual independent official ONNX Runtime 1.22.0 CPU
  ([f217402897f40ebba457e2421bc0a4702771968e](https://github.com/microsoft/onnxruntime/tree/f217402897f40ebba457e2421bc0a4702771968e),
  MIT) on serialized opset 13 Gather/Gather/Mul/Add/Reshape/Conv
  graphs, same exact F32 input bytes and mathematical weights as native
  CPU and actual tiled Vulkan: six files, 1,538 bit-exact outputs per
  route plus six native tiled GPU dispatches. Independent native C runner
  from existing ONNX tests (ORT graph optimizations disabled).
  This is a fixture equivalence, not a general ONNX compiler integration.

Reproduce:
```sh
cargo test --locked -p aixr-vulkan --test vulkan_structured_tile -- --nocapture
cargo test --locked -p aixr-vulkan --test vulkan_structured_tile actual_affine_halo_vectorized_tiling -- --ignored --nocapture
# Set ORT_HOME to official pinned CPU distribution, AIXR_GLSLANG and
# AIXR_SPIRV_VAL to trusted tool paths; select the actual Vulkan ICD.
crates/aixr-vulkan/tests/reference/run_structured_tile_ort.sh
```

Bounded rank-2 affine iteration/tile implementation and independent
CPU/GPU/ORT gate passed. No generic arbitrary-loop/tensor-map compiler
or physical GPU parity claim; those larger scopes remain separate.
