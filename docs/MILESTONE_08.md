# Native execution infrastructure

This milestone extends the runtime foundations with persistent strict
Vulkan graph sessions, explicit native device-copy and host-staged
cross-context transfer, a reusable CPU tile executor, native byte/BPE
tokenizer, activation checkpoint/recomputation and native graph C ABI.

## Real working paths and bounded scope

- Persistent Vulkan graph sessions use the same logical device, exclusive
  job execution, bounded exact-bit cached inline input buffers, cumulative
  snapshots and checked per-job deltas. Same-input graph execution first
  uploads 56 B, later 0 B (three constant hits); a changed input uploads
  24 B. Each job has three native dispatches and 16 B output. Attention
  repeats upload only 120 B of masks versus 440 B initially. External
  activations are never implicitly cached. Cancellation is cooperative at
  synchronous operation boundaries, not forced interruption of submitted work.
- Same-context device-to-device range copying actually invokes vkCmdCopyBuffer
  and keeps data resident. A two-copy chain measures 36 B of device copies,
  two submissions and zero host bytes. Distinct logical contexts use explicit
  host staging, 20 B real readback and 20 B actual upload, not fake direct
  peer-to-peer. Identity, range, budget, raw-bit preservation, resource
  lifetime, empty copies and opposite-direction concurrent calls are checked.
- CPU executor uses bounded reusable native worker threads, deterministic
  tile partitions, cancellation, panic containment, bounded admission and
  explicit shutdown. 72 independently calculated native F32/F64 operations
  and real concurrent callers are tested. The executor is separate from the
  general graph/optimized GEMM orchestration; no speed claim.
- Native byte-level BPE tokenizer implements explicit checked GGUF vocabulary,
  merge ordering and special-token policy. An actual pinned tiktoken Rust
  build (without Python feature) matches 11 compatible token sequences;
  16,383 exhaustive strings and 200 seeded byte cases compare with an
  independent slow implementation. Its pair-merge semantics are not
  general tiktoken/SentencePiece or arbitrary model-tokenizer equivalence.
- Actual activation checkpoint/replay in deterministic immutable F64 dense
  layers: 48-layer fixture tracked retained activations 99,328→8,192 B,
  peak 99,328→22,528 B, with 48 additional forward layers. Same gradients,
  outputs and 250 training steps bitwise, independent finite-difference
  error max 7.870e-12. Storage accounting excludes parameters, gradients,
  primitive scratch and process RSS; not a universal model memory claim.
- Native graph C ABI executes bounded CPU JSON/SafeTensors graphs via
  opaque owned handles and typed output reads. Actual native C session
  against official ORT 1.22.0 equivalent CPU model matches Add
  [6,8,10,12], MatMul [19,22,43,50]. Twenty-one exported graph C ABI
  functions; Windows native C compiler, providers and async GPU C
  session are NOT_RUN/unsupported.

See [REFERENCE_PARITY.md](REFERENCE_PARITY.md) and each module's source
study/fixture report. The external frameworks are not native runtime
dependencies. [Infrastructure acceptance](INFRASTRUCTURE_MATRIX.md)
prioritizes integrating these real paths across the general runtime and
model stack instead of treating independent crates as a finished platform.
Physical Intel Arc/NVIDIA device validation remains unperformed.

Integrated verification: 543 default-configuration tests and 562 normal
all-feature tests passed. All 58 explicitly executed real software Vulkan
tests passed (42 backend, 12 graph, four runtime), with shader integrity
checks, clean validation logs, strict Clippy in both configurations,
optimized release build and native graph C harness. Default and Vulkan
CLI tests were rerun sequentially after a shared debug-target binary
collision during concurrent test builds; the isolated/serial final
run passed with the correct feature-enabled executable.
