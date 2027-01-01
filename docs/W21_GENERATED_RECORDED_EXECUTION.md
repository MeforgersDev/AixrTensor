# W21 native generated executable lifecycle and recorded decoder

Base `cc8bb6fc72c8fa7409595186a924d66cca1e2663`. This is a native
Vulkan execution route, not an external tensor engine, a host loop
pretending to be a device graph, or a precompiled shader with merely
changed uniform parameters.

## Pinned source comparison

The following source and license files were independently retrieved and
hashed at the exact pins. No upstream implementation or generated
external source code is included; the tests compare behavior and
numerical results in explicitly bounded scopes.

| Reference | Source and exact SHA-256 | Relevant contract and independent Aixr counterpart |
|---|---|---|
| IREE `07c56e2c0c88bc93d6a7b182413cd7cb2501d98b` Apache-2.0 WITH LLVM exception | `runtime/src/iree/hal/command_buffer.h` `809f9bad3783b7efefccd2d281098d43454fee58502e4c0a60b70405f5c895d4` | `iree_hal_command_buffer_mode_bits_t`, binding table (674–747), dispatch (1035), binding validation (1045). Distinguish reusable driver command object and late resource references. `GeneratedCompiler::prepare_mode` records actual native dispatches; `RecordedGraph::execute` checks owner/size and binds native addresses at replay. |
| IREE same pin | `runtime/src/iree/hal/executable_cache.h` `b59323b3697a09133be908656638d4c14210135250ae004345bced8d1ef5c259` | `iree_hal_executable_cache_prepare_executable` (200), prepared executable ownership. Aixr scoped generated pipeline cache, artifact verification and retained executable leases. |
| tinygrad `53d86955bf2ba6817a24377a324af66d3ea4225e` MIT | `tinygrad/engine/jit.py` `97ee5449002a66940cc9cc8a491e33328a9e1e977e28922c063d065df2ad1663` | `_TinyJit.__call__` (109), `jit_save` (166), `jit_load` (179), capture/replay with variable bindings. Aixr actual native address-table replay and fresh executable loading. |
| Triton `8a02dd2bb279e456e8e9e451ce34f8ec9ea0cef0` MIT | `python/triton/runtime/jit.py` `8905d42512a4f2e0ba0fd0bc6b871e1f516b14a9eba971e258a6068202a18626` | `compute_cache_key` (622), `JITFunction._do_compile` (910) keys specialized compilation by signature/options/device. Aixr closed F32 graph specialization, exact generated source and explicit compiler/device identity, actual SPIR-V compilation and native VkPipeline creation. |

License hashes: IREE `579fa63489ca4714793e90fa778b320f84527d7ebee37f1798db487e80c13cc0`;
tinygrad `00146150f1082f320d608ba481acc3fbfacf8a9914354c2c96b6f44719d5e977`;
Triton `92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946`.
These are source-behavior comparisons only, not IREE/tinygrad/Triton runtime
parity or performance claims.

## Generated native compiler and persistent executable cache (X07)

`aixr-vulkan::GeneratedCompiler` accepts only a typed ordered SSA graph
of checked F32 operation variants. Graph shapes, driver storage limits,
group counts, scalar-term budget, resource admission, references and
output ownership are checked before recording. The original generator
emits actual GLSL source for fixed shape/operation/constant/local-size
specializations with checked buffer-reference slot addresses. An
explicit trusted native `glslangValidator` executable produces real
Vulkan 1.1 SPIR-V. There is no user-supplied shader source or executable
in model data. The compiled artifact has SHA-256 integrity, bounded size,
SPIR-V structural framing, required Shader/PhysicalStorageBufferAddresses
capabilities, physical storage buffer memory model, compute entry point
and explicit allowed extension checks. Actual conformance also runs
Khronos `spirv-val --target-env vulkan1.1`.

Keys include exact code generator source hash/ABI version, generated
source, compiler executable digest and platform, native device UUID,
driver version and pipeline-cache UUID, hardware/driver IDs, and local
size. Source and compiler replacement produce a different key or a
rejection; malformed/stale artifacts reject rather than silently
recompile. The executable and cache directory are application-owned
trusted inputs, not a sandbox for hostile binaries or directories.
A bounded per-file parse and directory byte/artifact quota, short
cross-process publication lock and atomic no-clobber publication enforce
a persistent cache budget. A stale lock after process exit is explicit;
only the trusted directory owner can remove it once no publisher is active.
Resident pipelines have bounded LRU ownership; eviction or compiler
drop leaves recorded command leases alive. Cache hits execute no compiler
process. Separate counters measure real compiler wall time, disk load,
native pipeline creation, and artifact bytes.

Actual software ICD Mesa llvmpipe 25.0.7 LLVM 19.1.7, glslang 15.2.0
executable SHA-256 `3a4fb1feabbe3f2a61a42f067d67c0d2ee6a982ea863fb02c66b7aa271f830eb`,
SPIRV-Tools 2025.1. Native software is not physical GPU performance.

## Whole decoder capture and late binding (X05)

The capture contains all per-token embedding, attention norm, Q/K/V
projections, rotary, COW K/V update, grouped causal attention, output
projection, residual, FFN norm and gate/up/down SwiGLU, final norm and
logits. It is an actual `VkCommandBuffer` recorded once, then replayed
many times. Nodes are individual native generated compute dispatches
in the same recorded buffer, with native memory/execution barriers.
Only address-table metadata and explicit token and position words are
uploaded per replay. Parameters remain resident. Each session owns a
fixed capacity and immutable KV backing; all new KV capacity rows are
written in native compute, never host staged. This is explicitly
full-capacity COW update, not a claim of zero KV traffic or paged KV.
Fork retains native ownership and rewind safely bounds attention and
overwrites later positions. New capacity explicitly recaptures; it
does not transparently migrate existing sessions. Caller can inspect
logical cache-update bytes.

Actual stage finite guard uses one native scalar sticky flag, reset
inside the recorded driver command with `vkCmdFillBuffer`. Every
generated stage checks finite outputs before their native ranges can
be reused. On completed replay one actual four-byte flag is read and
failure publishes no output handles. No hidden intermediate payload
readback; explicit logit readback separate. The raw trace counts all
completed native replay work, including rejected output publication.
Synchronous fence and exclusive mutable capture ownership prevent
in-flight rebinding; `RecordedSession::try_step` explicitly rejects
a busy model rather than waiting and mutating state. Cancellation
drains submitted work at a fence and publishes no partial session.
Capacity and token bounds checked before transfer.

Original SSA last-read interval coloring allows same-size internal
ranges to be reused only after the full last-use dispatch; immutable
input buffers never alias owned graph output, published output slots
are pinned. Independent interval verification precedes native allocation,
and barriers preserve WAR/RAW/WAW execution. Resource admission uses
actual colored logical backing requirements, while uncolored totals
and real driver-aligned peak are separately reported.

The bounded capture admits actual F32 standard Llama-style geometry,
including MHA/GQA, tied/untied projection values, split-half/interleaved
rotary and optional Q/K/V/output bias. Projection matrices are transposed
once on host from admitted F32 weights, then uploaded and reused.
It explicitly rejects low-bit or half conversion, Gemma and Q/K head
normalization, unsupported architecture/mismatched shapes, and over-budget
capacity. Tied output transposition may retain a second physical matrix;
no tied-memory optimization is implied. Graph operation family is
add/subtract/multiply/negate/scale/bias/SiLU/ReLU/matmul/row reductions,
RMSNorm, embedding, rotary, KV update and GQA step. It does not claim
arbitrary graph, general decoder-family, compact generated kernel or
physical multi-GPU capture support.

## Native conformance

- Six actual generated graph tests passed on Mesa software Vulkan,
  with zero VUID or synchronization validation errors. The independent
  gated FFN matrix/reduction/softmax fixture produced 810 scalar values,
  maximum absolute error 1.192092896e-7 vs independent F64.
  Ten actual compiler invocations, ten resident hits and ten fresh-native
  device disk hits; one 10-dispatch recording replayed 12 times, 1,536
  address metadata bytes, no payload staging. Prior outputs retained
  and compared again after later replays.
- Actual cross-process executable cache: two real compiler invocations
  measured 1,835,201,851 ns on the contended cloud host and native
  pipeline creation 10,677,472 ns; a separate child process loaded two
  artifacts (3,344 verified SPIR-V bytes) with zero compiler invocations,
  204,057 ns measured disk load and 2,515,591 ns native pipeline creation.
  Both computed 37 bit-exact scalar outputs. This is an observed
  compile-versus-load breakdown, not an acceleration claim. Local size
  changed from 64 to 32 caused actual new compilation and stale
  artifact copied under the wrong key rejected. Different float constants
  compiled distinct executable shaders; LRU eviction and corruption
  guards exercised; actual competing compiler writers with a one-file
  persistent cap produced exactly one successful publication and one
  budget rejection, no leftover publication lock.
- Actual native lifetime coloring: 131,072 bit-exact outputs and retained
  previous output comparisons. Same 22-node graph used 22→3 native
  slots, 1,507,512→262,328 planned payload bytes, and measured actual
  device peak live backing 1,704,120→458,936 bytes / 27→8 native
  allocations. Uncolored plan refused the stricter colored byte budget
  before source generation, colored plan admitted and executed exactly.
- Native checked graph detected a hidden overflow in an otherwise dead
  node whose range was overwritten by a finite output. Unchecked graph
  returns finite 17-value output; checked graph rejected native overflow
  and returned no output; next replay's native fill reset the scalar
  and returned exactly 17 values. Two checked replays read only eight
  scalar validation bytes total.
- Whole Llama-style captured F32 decoder: two independent fixtures
  MHA/GQA, tied/untied, 39 dispatch stages and one recording per model.
  Native generated output vs independent F64, native CPU and ordinary
  native Vulkan, 450 scalar comparisons, maximum absolute error
  1.788139343262e-7. Actual ordinary native execution for six input
  tokens: 1,834 submissions/764 dispatches and 1,958 submissions/808
  dispatches. Captured checked graph: six submissions per token
  (two scalar inputs, address table, full graph command, one four-byte
  validation readback, explicit logits readback), 39 dispatches and
  552 address bytes per step, 512/1,024 native KV capacity-update bytes.
  Native parameter upload 4,832/5,344 bytes. Twelve concurrent
  contenders per model yielded one completed call and 11 explicit busy
  rejections, no mutation of rejected sessions. Fork/rewind preserved
  exact values; invalid token/position rejected without a replay;
  cancellation after an actual completed replay discarded partial
  session state. Explicit smaller 8→4 capacity recapture returned
  36 independently expected logits without mutating the first recording.
  Across all three recorded graph plans 117 generated source requests,
  61 actual compiler processes and 56 resident pipeline hits.
- Actual unmodified pretrained TinyStories 260K capture, earlier
  unguarded reference run: same-file actual llama.cpp full/step
  6,144 logit comparisons, 3,072 separate native CPU comparisons,
  exact argmax, maximum abs 1.192092895508e-5. Model has 93 actual
  compute stages, 155 graph values, 1,171,712 resident F32 parameter
  bytes, fixed 10,240-byte KV capacity; 6 tokens on one real recording.
  Final checked pretrained reference rerun is tracked separately below.

- Final checked pretrained reference rerun PASS on the same actual
  artifact and inputs: 3,072 values vs native CPU max 9.536743164062e-6
  and relative L2 1.952740571722e-7; 3,072 vs actual llama.cpp full
  max 8.583068847656e-6 and relative L2 2.331986197790e-7; 3,072 vs
  actual llama.cpp incremental max 1.192092895508e-5 and relative L2
  2.339042213281e-7. Argmax exact in all three paths. One recording,
  six replays (558 real model compute dispatches), 7,488 address
  table bytes across all six, 48 explicit token/position bytes,
  12,288 explicit logit readback bytes and 24 native finite-status
  bytes. 61,440 native full-capacity KV update bytes; no host payload
  staging beyond explicit boundary data. Native graph values: 155,
  93 dispatch stages, 20 colored output/intermediate slots and 73
  reused intermediate values. One observed native compiler run
  generated 93 actual executables/1,085,220 validated SPIR-V bytes.
  No VUID, synchronization hazard or validation errors observed.

Native crate regular regression: 76 tests passed, strict formatting
and Clippy across both crates with Vulkan model feature passed.

Reproduce the focused suites:

```sh
# glslangValidator and spirv-val on PATH; actual Vulkan ICD.
# AIXR_GLSLANG can be an explicit trusted compiler path.
AIXR_SPIRV_VAL="$(command -v spirv-val)" cargo test --locked -p aixr-vulkan \
  --test generated_graph -- --ignored --nocapture --test-threads=1
cargo test --locked -p aixr-compact-decoder --features vulkan-model \
  --test recorded_decoder -- --ignored --nocapture --test-threads=1
# Optional actual pinned pretrained artifact + independent native llama.cpp:
bash crates/aixr-compact-decoder/tests/reference/run_recorded_pretrained.sh
```

The optional script verifies unmodified TinyStories 260K GGUF SHA-256
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`
from pinned ggml-org/models revision
`499bc8821c6b12b4e53c5bffcb21ec206f212d81`, MIT-origin model described
in [W20 Native IQ and pretrained](W20_NATIVE_IQ_PRETRAINED.md). Reference
native llama.cpp pin `7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`.
No model weights or compiler binaries committed.

## W20 hosted pipeline-cache portability regression

W20 hosted llvmpipe LLVM 22.1.2 failed native persisted driver header
validation after a successful size query and subsequent retrieval.
The CI output did not log the exact returned size, so zero-byte export
is a plausible cause, **not a proven measurement**. The Vulkan spec
`KhronosGroup/Vulkan-Docs` `dad857284bf63d027ac9d6a97e9a1689831bab0d`,
`chapters/pipelines.adoc` SHA-256
`f93ab90d03f9209cf757752f33a96730fd5b19ef9f58100a7803903bd1a047af`,
sections vkGetPipelineCacheData (7882–7935) and create cache (7677)
allow returned data as initial data, and `initialDataSize=0` creates
an empty cache. The implementation writes a validated zero-payload
envelope if the driver exports no bytes and reopens with no initial
data, distinctly labeled no compiled cache restoration. It never
fabricates a native cache header. A nonzero short payload remains
invalid, now with the observed byte count; header/device/UUID/key
and payload integrity requirements unchanged. Real local Mesa export
remains 32-byte header only and 11,340 exact outputs on reopen, while
zero-payload unit checks cover all malformed short nonzero lengths and
checksum mutation. An explicit empty-envelope test fixture with actual
native device identity then opened a real fresh VkPipelineCache with
zero initial bytes and executed 11,340 exact scalar comparisons across
original/reopened sessions. All 31 checksum-valid short nonzero
envelopes rejected. The local driver actually exported 32 bytes after
that execution; this test does not claim zero-length driver export. W21 hosted retest remains required; no claim it
has passed before actual hosted result.
