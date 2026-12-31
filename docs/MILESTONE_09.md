# Integrated runtime and bounded native execution

Native prepared CPU arenas and persistent device contexts are now part of
the actual runtime job queue. The default CPU path is unchanged; the strict
prepared backend is opt-in. Registered Vulkan devices use explicitly selected
persistent contexts; immutable inline constants can remain resident under
a bounded cache. External/mutable data is always re-uploaded. No unsupported
graph is silently sent to the CPU. The per-context native allocation ledger
tracks actual VkDeviceMemory requirements for buffer storage/staging,
pending reservations, rollback and final lifetime; logical cache limits and
driver physical heaps are distinct.

## Verified integration scope

- Machine-readable 44-operation float-graph capability catalog and actual
  strict shape/attribute/work preflight, without opening a device.
- Native GPU materialized logical view/index/broadcast lowering; an actual
  15-node graph used 22 dispatches and exact independent scalar output
  parity. Upload 200 B, of which 148 index metadata; download 356 B, of
  which 28 validation flags; no intermediate tensor readback. Twenty-four
  multirank repeated shape/axis fixtures and zero-extent views verified.
- Runtime persistent Vulkan jobs: repeated/changed/externally provided
  inputs actual uploads 56/0/24/24/24 B, 15 total native dispatches and
  independent outputs. Per-job queue ownership, status/partial counters
  and cooperative cancellation checked.
- Native allocation budget: software adapter actual 257-element F32 buffer
  1,028 B device and 1,028 B staging requirements; two-tensor cap admitted
  two concurrent clones and rejected six. Graph cache example live56 B,
  peak reserved120 B; cache clear releases allocation ownership. Zero-cap
  jobs fail closed without publishing outputs. Not a VRAM measurement.
- CPU prepared structural-key cache and actual bounded arena/worker pool.
  Owner/graph switch drops old context before preparing replacement, same
  structure with changed input reloads values, zero new arena allocations
  in repeated execution. No cross-session result or mutable input reuse.
  Cancellation drains admitted tiles. Unsupported or exhausted budgets
  fail, not silently fallback. Fixture 112 B actual arena, four lifetime
  allocations, four observed slot reassignments, independent exact output.
- Native asynchronous C ABI (29 exports), actual submitted native runtime
  jobs, timeouts/cancel, resource admission, result lifecycle; actual
  official ORT RunAsync CPU callback on same 2×2 fixture matched Add
  [6,8,10,12] and MatMul [19,22,43,50]. Windows C harness and GPU C
  providers remain unqualified.
- Integrated native same-file compact model and tokenizer: synthetic
  GGUF prompt ab → token [256] → [120,120,120] (xxx), bounded generation
  and EOS/control policy. Same model dense/compact reference exact;
  matrix payload 17,500 B + norms384 B vs dense95,360 B. This is an
  original supported dialect, not pretrained arbitrary model support.
- Deterministic native sequential training session using checkpoint
  backward and persistent AdamW/SGD state/sampler: native 161-step fixed
  dataset MSE 0.403038955→0.000260194, checkpoint of 640 B at step31
  resumes 130 bitwise-identical steps; independent FD maximum 3.909e-12.

Refer to [reference parity](REFERENCE_PARITY.md) and individual module
reports for upstream pinned source, actual versus source-only comparison
and limitations. Physical accelerator qualification, general operator
coverage, native asynchronous hardware submission, cross-device allocator
lifetime and broad model compatibility remain separate gates.

Integrated verification: 576 default-configuration tests and 600 regular
all-feature tests passed; 70 explicitly executed real software Vulkan tests
passed (46 backend, 16 graph, eight runtime), with hash-checked valid
SPIR-V, no validation errors, and strict Clippy in both configurations.
