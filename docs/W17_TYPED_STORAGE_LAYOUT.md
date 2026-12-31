# W17 typed storage, layout and native scalar execution qualification

Baseline d3cfb6ef3f5ed9d6a12bea2407b39f3d9de016d6 (W16). All claims
below refer to original AixrTensor native Rust/GLSL code and actual
llvmpipe software Vulkan execution with VK_LAYER_KHRONOS_validation and
synchronization validation enabled. Physical B580 and external GPU
performance parity are NOT_RUN. The compiler embeds validated SPIR-V,
not a CPU wrapper or copied competitor implementation.

## Pinned reference-source comparison

The following actual pinned sources were read, with source names and
version retained for traceability (source-level comparison only):

- CubeCL [b0f5047](https://github.com/tracel-ai/cubecl/blob/b0f5047569e3841fc28489df5a66d91e36b36e37/crates/cubecl-wgpu/src/backend/vulkan.rs#L553-L602),
  crates/cubecl-wgpu/src/backend/vulkan.rs:553–602 registers default
  I32/U32, gates I64/U64 on shader_int64 and distinguishes optional
  native shader/storage 8- and 16-bit feature bits. AixrTensor's
  backend now has separate logical dtype and packed-word physical ABI:
  I8/U8/Bool packed four bytes/u32, I16/U16 packed two halfwords/u32,
  I32/U32 one u32, I64/U64 two u32. Small widths deliberately use
  32-bit integer instructions without requesting optional storage8/16
  feature support; cross-width and IEEE cast pipeline uses shaderInt64
  and explicitly requires that device capability. No claim of native
  ISA 8/16-bit ALU throughput or optional Vulkan feature equivalence.
- Burn [1bd6e1c](https://github.com/tracel-ai/burn/blob/1bd6e1cd3925b800242df176621f3a9fdd9ff825/crates/burn-cubecl/src/ops/int_tensor.rs#L119-L166),
  crates/burn-cubecl/src/ops/int_tensor.rs:119–166 integer gather,
  scatter Assign/Add/Mul/Min/Max, ND gather/scatter; lines 642 and 710
  permute/cast. AixrTensor supports deterministic same-rank and batched
  ND integer/Bool Set and integer Add (with per-step overflow policy),
  shape-checked gathers and bit-exact explicit conversions. Mul/Min/Max
  scatter updates and broader runtime/provider semantics are not
  inferred from these source entries.
- GGML [f60c9ab](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml-vulkan/ggml-vulkan.cpp#L12864-L12887),
  src/ggml-vulkan/ggml-vulkan.cpp:12864–12887 selects vec4 GET_ROWS
  only when rows and offsets satisfy alignment, and I32 output remains
  I32; lines 13068–13080 selects I32/I64-indexed SET_ROWS pipelines.
  AixrTensor checks actual logical layout/span and uses a separate
  packed word-owner strategy vs atomic disjoint-lane strategy;
  ownership requires a unique device lease and exact output shape, and
  does not expose mutable pointer aliases. Reference indexing semantics
  differ; no external runtime throughput ratio is claimed.

## Actual qualification

| Gate | Actual code and evidence | Remaining boundary |
|---|---|---|
| TG01 | Native packed U8/Bool backing, exact logical vs rounded resident size. Exhaustive W15 U8 1,767,936 arithmetic/compare candidates rerun on packed buffers; new tail/workgroup fixture 5,587 logical bytes, 5,660 actual aggregate uploads incl scalars. | Physical device speed and other providers unqualified. |
| TG05 | Distinct existing optional Int64 pipeline extended to exact native unsigned U64, 29,316 checked/sat/wrap candidate comparisons plus high-bit compare/reduce/matmul/cast, independently checked against widened host oracle. | U64 is direct backend API, not a typed graph schema dtype. |
| TG06 | Native I8/I16/U16/U32 packed/word backing added, 38,724 independent arithmetic candidates and native compare/matrix/reduction/gather/casts/materialized layout, cross-width boundaries and consuming unique I16. Small dtypes avoid optional storage8/16 and output atomic OR operates exclusively on disjoint lane bits after explicit zero-fill/barrier. | Actual Vulkan ALU uses 32-bit math for small widths; no direct CPU typed graph schema migration. Physical hardware NOT_RUN. |
| TG09 | Native exact integer↔IEEE conversion and explicit nearest-even F32↔F64 rounding through integer significand/exponent bit code. 24,582 F64→F32, 26,630 F32→F64 bit comparisons (NaN class/sign rather than payload across widths), exact signed zero, subnormals, overflow/tie patterns plus fractional/nonfinite/imprecise exact cast rejection. All new integer widths arithmetic/cast roundtrip and I8/I16/U16/U32 edge checks. No hidden float intermediate. | ABI deliberately canonicalizes changing-width NaN payload; raw same-width bit upload/download retains all bits. General typed float arithmetic and shaderInt64-absent native cast pipeline unsupported. |
| TG10 | Native same-rank/batched ND deterministic scatter Set/Add, no numeric atomics, row-major narrowing policy, immutable output. Exact high-bit index bounds, duplicate set/add, checked/sat/wrap, packed Bool/U8, empty suffix validation, work cap. Six-node actual typed graph CPU and independent oracle matches casts/scatter; previous native gathers and layouts regression retained. | Floating scatter and arbitrary reduction operations not supported. Current native scatter bounded O(destination*indices) scan, not universal optimized scatter. |
| TG11 | Native disjoint packed word owner (vectorized logical lanes per invocation), opt-in unique consuming arithmetic path (Arc lease uniqueness, no broadcast destination, no retained view/clone/in-flight owner, no checked-fallible policy). Actual I32/I64/U8/I16 unique reuse; alias/foreign/broadcast/cancel-sensitive value policies select distinct output. | No general mutable/strided external alias exposure. Host and software-device results not physical GPU throughput. |
| G01 | Owned GPU view descriptor includes dtype, adapter UUID and logical context, storage elements/resident/allocation bytes, affine padded/zero-stride or one-axis blocked layout and complete checked logical/word-aligned spans. Metadata-only creation retains actual backing lease; dense alias stays metadata; explicit native materialization exact 30 U8 +30 I64 blocked, 12 padded and 12 broadcast; prior full tile may bound greater than final partial tile. | Common CPU/GPU storage descriptor unification and arbitrary multiaxis blocked layouts remain open. |

Packed word-owner versus lane-atomic software benchmark: same process and
same resident 65,539-element U8 inputs, 15 alternating warm completed
calls per strategy, 2 warm-up rounds, every result independently verified.
Measured lane atomic median 8.784 ms, p95 19.429 ms; word owner median
6.208 ms, p95 37.327 ms, contended host. This demonstrates native measured
behavior, not universal speedup (p95 worse). Raw timings (ns):

- LaneAtomic: 3067082,3397940,5749248,6535980,6793797,6877519,7651220,8784348,9973559,10096655,10736755,10806064,10806124,11477106,19428678.
- WordOwned: 3137297,3342938,3740812,4444448,4684350,5110221,5127937,6207875,8391195,8519038,8723080,11208310,12776905,13412211,37327040.

Reproduce actual execution (explicitly selected software ICD and
validation enabled):

    cargo test --locked -p aixr-vulkan --test vulkan_typed_storage -- --ignored --test-threads=1 --nocapture
    cargo test --locked -p aixr-vulkan --test vulkan_typed_words --test vulkan_typed_reductions --test vulkan_typed_suballocation -- --ignored --test-threads=1 --nocapture
    cargo test --locked -p aixr-typed-graph --features vulkan -- --ignored --test-threads=1 --nocapture
    cargo test --locked -p aixr-runtime --features vulkan --test typed_vulkan_runtime -- --ignored --test-threads=1 --nocapture

Original packed, wide, scatter and cast operations are explicit native
dispatch; full common asynchronous native fence coverage, physical hardware,
compiler fusion and provider-wide dtype integration are separate W17/later
work. No benchmark is inferred from implementation existence.

Separate native allocation comparison with identical 65,539-element packed
U8 inputs and word-owner kernel, actual result checked: distinct output
peak 4 live tensor allocations / 196,624 bytes; unique consuming path
3 allocations / 131,084 bytes. Exactly one 65,540-byte native tensor
allocation avoided, proven by actual Vulkan allocation ledger rather than
a source-level estimate. Separate contexts and no retained aliases.
