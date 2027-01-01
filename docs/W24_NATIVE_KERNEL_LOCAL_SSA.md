# W24 native kernel local allocation promotion

Source reference: CubeCL
[b0f5047569e3841fc28489df5a66d91e36b36e37](https://github.com/tracel-ai/cubecl/tree/b0f5047569e3841fc28489df5a66d91e36b36e37)
(MIT OR Apache-2.0). Inspected actual
[sroa.rs](https://github.com/tracel-ai/cubecl/blob/b0f5047569e3841fc28489df5a66d91e36b36e37/crates/cubecl-opt/src/passes/sroa.rs#L60)
`compute_destructuring_info`, `destructure_value` and
[mem2reg.rs](https://github.com/tracel-ai/cubecl/blob/b0f5047569e3841fc28489df5a66d91e36b36e37/crates/cubecl-opt/src/passes/mem2reg.rs#L60)
`compute_blocking_uses`, `compute_merge_points`, `promote_in_block`,
`link_merge_points`, `promote_alloc`. These identify scalarizable storage,
blocking uses and SSA merge points. We independently implement a narrower,
closed native F32 pointwise kernel language, not CubeCL's generic IR.

## A-C08 bounded route

`aixr_vulkan::LocalProgram::lower` checks typed local allocation size,
constant offsets, definite assignment on all control-flow paths, absence
of escaping addresses and bounded node count/depth/source size. An explicit
memory lowering uses a GLSL local float array. The promoted route splits
the aggregate into indexed SSA definitions with fresh definitions per store
and predecessor-local phi assignments at nested branch merge points.
Expressions are F32 input/finite literal/add/sub/mul/loads, ordered branch
conditions, explicit output. Dynamic offsets, loops, pointers, escaping
addresses and arbitrary user shader strings are intentionally outside this
dialect. F32 is the only admitted physical element dtype.

`VulkanBackend::execute_local_program`: closed source -> trusted explicit
glslangValidator -> spirv-val -> real native Vulkan pipeline with checked
storage descriptors, dispatch grid, completion fence and readback.
Memory route compiles without extra optimizer flags; promoted route uses
glslang `-Os` as well as first-party scalar replacement/SSA lowering.
Actual SPIR-V OpLoad, OpStore, OpVariable Function and OpPhi instruction
counts are measured, not hardware counter readbacks or speed claims. An
optimization delta must not be attributed exclusively to the first-party
pass: the promoted route includes the compiler's size optimization.
No generic SPIR-V pass parity, no arbitrary CFG/dominance, no hardware
qualification. Source/destination independent buffers; tail shader guard.
This does not implement barrier uniformity (A-C09 is separate).

Reproduction:
```sh
# Set AIXR_GLSLANG and AIXR_SPIRV_VAL to the trusted tool binaries;
# select actual software or physical Vulkan ICD explicitly.
cargo test --locked -p aixr-vulkan --test vulkan_local_ssa -- --include-ignored --nocapture
```

Observed on actual Mesa llvmpipe software Vulkan (validation layer enabled):
two focused tests passed. Seven extents (1,17,63,64,65,129,1025) ran both
memory/promoted shaders, 14 dispatches and 2,728 independent bit-exact
scalar outputs. Both shaders passed spirv-val. Actual static instruction
counts, memory -> promoted: OpLoad 21 -> 3, OpStore 13 -> 1,
OpVariable Function 4 -> 0, OpPhi 0 -> 3. Three first-party branch join
phis; static 13 local reads and 9 local stores lifted from array addressing.
Negative tests reject missing predecessor initialization, escaping local
address and out-of-range store before shader construction/dispatch.
