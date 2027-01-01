# W24: structured SIMT barrier legality (A-C09)

Pinned source comparison: CubeCL
[b0f5047569e3841fc28489df5a66d91e36b36e37](https://github.com/tracel-ai/cubecl/tree/b0f5047569e3841fc28489df5a66d91e36b36e37),
MIT OR Apache-2.0. Inspected actual
[control_flow_uniformity.rs](https://github.com/tracel-ai/cubecl/blob/b0f5047569e3841fc28489df5a66d91e36b36e37/crates/cubecl-opt/src/analyses/dataflow_solver/control_flow_uniformity.rs#L26):
`BlockUniformity::join`, `BlockUniformityAnalysis::visit_operation` and
uniform-region interfaces propagate convergence information through regions.
AixrTensor implements a first-party, closed, structured kernel dialect,
not upstream's general dataflow solver; no upstream runtime parity claim.

`aixr_vulkan::SimtProgram::lower` verifies a four-level lattice:
dispatch <= workgroup <= subgroup <= lane. Constants and counts are
dispatch-uniform; group and subgroup IDs have corresponding scopes; input
bits, lane IDs and neighbor reads are lane-varying. Binary expressions
join operand classes. Assignments additionally join the controlling region,
and a join of distinct predecessor definitions conservatively includes the
branch predicate. Unchanged definitions retain their class; a definition
missing in either predecessor is unavailable. Structured branches reconverge
without lane termination, so a barrier after a divergent branch is legal
when its outer region permits that scope. Workgroup barriers require at
least group-uniform control; subgroup barriers require at least subgroup-
uniform control. Neither malformed shader nor potentially divergent barrier
is sent to glslang or a GPU.

Native shared-memory route: each lane writes only its own scratch word,
writes require workgroup-uniform control and are forbidden after the
publication epoch closes. Neighbor reads require a prior full-workgroup
barrier and definite writes by all lanes; subgroup barrier alone cannot
publish workgroup-shared data. Predecessor merge tracks definite publication
and conservatively closes writes if any branch published. Padded tail lanes
participate fully and receive zero input bits. Only loads and final stores
are predicated on the element count; no early returns. This prevents the
common ragged-grid barrier deadlock. No arbitrary shared pointers, general
multi-epoch race proof, loops, early exits, subgroup shuffle or subgroup
size specialization. Local variables U32 and output masked to exact
24-bit F32 range. IR nodes, depth, source, local count and scratch bounded.

`VulkanBackend::execute_uniform_program` checks actual native physical
subgroup properties (COMPUTE + BASIC), shared and local geometry capabilities,
then uses the same closed shader glslang/spirv-val/pipeline/descriptor/fence
route as local SSA. Counts actual emitted SPIR-V OpControlBarrier
instructions. No unsafe fallback or device name heuristics. Any real
subgroup unsupported route is a capability rejection. No physical GPU
qualification or performance claim.

Reproduce with explicitly selected actual software ICD and trusted compiler:
```sh
cargo test --locked -p aixr-vulkan --test vulkan_uniformity -- --include-ignored --nocapture
```

Observed Mesa llvmpipe software Vulkan with validation enabled: two focused
tests passed. 20 static scope combinations across five predicate classes,
two barrier scopes and nesting; further tainted-join and scratch legality
rejections. Actual subgroup size 8, BASIC compute supported. Seven extents
1,31,63,64,65,129,1025 each with workgroup-only and subgroup-barrier
routes: 14 actual native dispatches, 2,756 independent bit-exact shared
neighbor outputs. Workgroup-only shaders had two OpControlBarrier
instructions; subgroup variants four. Invalid lane-divergent calls
confirmed zero dispatch delta with nonexistent compiler path; no invalid
barrier shader executed. glslang and spirv-val validated every accepted
shader. Tail neighbor includes padded lane values as planned.
