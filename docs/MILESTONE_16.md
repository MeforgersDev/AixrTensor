# W16: native runtime interoperability and numerical qualification

Baseline `75c567c54bb94edd54a060a54d0cb77566e81a62` (W15). The current
workspace contains 50 crates and 143,769 raw Rust/GLSL lines (+20,589):
91,972 non-test-file and 51,797 test-file lines, approximately 136,673
nonblank/noncomment-prefix lines, plus 3,613 C/header lines. Documentation,
third-party sources and generated SPIR-V are excluded. Rust is the
build/runtime/test language; no Python runtime or wrapper.

## Actual native and reference execution

| Path | Qualification and boundaries |
|---|---|
| [Native Vulkan events/memory](W16_NATIVE_EVENTS.md) | Actual bounded single-native-queue F32 event DAG, independent fence submissions and completion-safe leases, graph preflight and CLI; 25 commands/12 dispatches, 42 independent graph outputs. Shared mapped staging, advisory driver heap estimates and opt-in cross-pool capacity reclaim. No general typed device event DAG, physical multi-queue or noncoherent hardware proof. |
| [Typed Vulkan/common Runtime](W16_TYPED_GPU.md) | Actual strict I32/U8/Bool and feature-selective native I64, exact matmul/reduction/casts/views/gather, same registered context/dispatcher and additive C ABI. 9,396 native I64 exact outputs, 429 grouped invalid candidates; 60 matmuls, 3,434 exact outputs and 8 checked errors. No U64, float conversion, scatter, packed U8/Bool, general wider accumulation or typed asynchronous device commands. |
| [CPU optimization](CPU_W16.md) | Strict K-order blocked retained pack; process-local measured tuning (six native algorithms gated on exact independent oracle); fused bias/scale/ReLU actual dispatch, direct compact F16/BF16 and Q4/Q8; Runtime and C config. 98,752 exact checks, real ORT 12 outputs; compact retained capacity 26,832 B half/BF16, 8,788 B Q4, 15,496 B Q8 vs 53,664 B decoded dense. Compact paths slower in this measured workload, not universal speedup. |
| [Formula and ONNX](W16_FORMULA_GRAPH_ONNX.md) | Native select and seven formula opcode entries, strict finite domain guard, mixed-shape broadcast and cotangent adjoint, verified bounded pass pipeline. 990 F64/891 F32 exact with native CPU/runtime; 99 independent FD max 7.344e-11. Actual ONNX Runtime same generated opset13 variadic min/max / dynamic Clip 252 outputs exact. Native unsupported Vulkan graph rejected before upload. |
| [Native math/training](W16_MATH_AND_TRAINING.md) | Pivoting QR, native rectangular SVD and minimum-norm least squares; 432 actual LAPACK cases, max relative minimum-norm 1.609815395218471e-13. F32 master and compact half/BF16 parameter projection with actual scaled training; 60 updates each, loss 10.546875→0, transactional overflow skip/backoff and exact checkpoint. Bounded dataset streaming and native CPU rank thread collectives; no half graph or physical distributed training claim. |
| [Model interoperability](W16_MODELS.md) | Actual standard SPM/ranked BPE, Qwen2 compact with uniform heads/split-half RoPE, native KV snapshot/no prefill, bounded sampler chain, C v3 family selectors. Pinned llama.cpp exact 5,880 sequences/54,214 token IDs/1,574 pieces; Qwen2 216 actual logits max 2.086162567139e-7; C family 952 logits max 1.1921e-7. Other families/metadata, GPU and large model quality open. |
| [DLPack read-only](W16_DLPACK_BORROWED.md) | Explicit CPU copy/prefer/require no-copy with actual producer pointer identity, retained owner, signed stride/offset and six dtypes; exact I64 and copy isolation against official DLPack header, concurrency/reentrant deleter tests. No foreign GPU pointer or writable alias to native Rust-owned tensor. |

## Integrated acceptance

- 862 default regular tests and 900 all-feature regular tests (overlapping
  suites, not additive).
- 174 actual software Vulkan tests: 110 backend, 27 graph, 14 typed graph,
  13 Runtime, 10 pipeline. Independent native dispatch/readback on the
  software adapter, actual native queue and memory behavior.
- 21 committed SPIR-V modules, shader checksums and Vulkan 1.1 validation.
- Default and all-feature strict Clippy, formatting, optional actual
  LAPACK conformance, workspace release build and native C/reference gates.
- Physical Intel Arc B580, physical noncoherent memory and additional
  physical backend devices: NOT_RUN. Hosted commit CI is measured separately.

[Qualification record](competitive-audit/qualification.json): 33 newly
satisfied frozen bounded rows, 206 of the 1,354 remaining relative index
points (15.2%); 98 open rows / 1,148 points. Interim half-index target is
677 points; 471 more to reach it. These weights overlap; they are not
hours or a percentage of all external frameworks. Larger related rows
remain unqualified until all stated criteria pass.
