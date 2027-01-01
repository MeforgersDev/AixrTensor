# W26: integrated qualification and cache ownership regression

## Native workspace
- Default locked workspace test suite: **1,383 passed, 0 failed, 237 ignored**.
- All-feature locked workspace test suite: **1,400 passed, 0 failed, 349 ignored**.
- Strict all-feature, all-target Clippy with warnings denied: PASS.
- Locked all-feature release workspace build: PASS after cache fix.
- Committed shader SHA256 manifest: 108 entries; SPIR-V validation for Vulkan 1.1: PASS.

The initial all-feature sweep passed, but a separate default sweep caught a
rare ownership race in asynchronous chunk cache admission: after a waiter
released its ticket and lease the worker's temporary flight Arc could
remain alive across state-lock release. The correction releases that Arc
under the same state lock that publishes completion. No retry, delay or
looser quota was introduced. The focused cache suite passed 7/7, including
a new 256 immediate admission/lease/eviction cycle regression. Twenty
separate repetitions of that regression completed 5,120 actual read
admissions and 5,100 evictions exactly, including the expected rejection
while a caller lease was still held. Both full regular suites above were
rerun after the correction.

## Independently executed qualification
Pinned Mesa 25.0.7 llvmpipe (software CPU device; not physical GPU), with
Vulkan validation and shader tools:
- Vulkan backend: 196 passed.
- Typed graph: 20 passed.
- Graph: 27 passed.
- Runtime: 17 passed.
- Heterogeneous pipeline: 30 passed.
- Recorded decoder/native model: 11 passed.
- Native training: 5 passed.
These **306** independently executed software Vulkan tests are separate
from the regular suites' ignored counts. No validation-layer error was
observed in the captured logs.

Official ONNX Runtime CPU v1.22.0 commit
`f217402897f40ebba457e2421bc0a4702771968e`:
typed dynamic 34, sequence 6, functions 5, C custom native provider 1,
guarded symbolic graph 1 and differentiable scan 1 tests passed with actual
reference execution in their designated cases. The documented upstream
empty-axis, same-size resize and output-padding divergences are excluded
from parity counts, not silently accepted.

Linux actual C harnesses passed: core, async runtime, prepared CPU,
graph, typed tensor, typed graph, text, and pipeline. These are eight
separate native C compiler/linker/ownership execution gates.
Official DLPack header (pinned v1.4 source) C harness and cross-ABI
harness also passed, bringing this group to ten gates. Actual system
LAPACK dgesvd/dgeqp3/dgelsd: 432 matrix cases, max scaled sigma error
4.884981308350689e-15. ASan-instrumented Rust 72 tests plus the actual
C ASan/UBSan consumer harness passed. LeakSanitizer did not execute
successfully in the ptrace-restricted runner; the separate documented
ASan/UBSan run explicitly disabled leak detection. No leak-test claim.

## Remaining boundary
MODEL-X07's full same-checkpoint original-image reference did not meet
the predeclared tolerances in either separated projection or decoder
comparison. [Actual results and reproducible adapter](W25_MTMD_EXTERNAL_REFERENCE_PENDING.md).
No numerical threshold was relaxed. The separately implemented
experimental activation quantization diagnostic was discarded.
The 61/73 bounded competitive acceptance rows remain unchanged; one
software/reference row and eleven physical/platform gates remain open.
No physical Arc B580 or NVIDIA qualification, unrestricted upstream
framework parity, or production performance claim is made. The prior
Windows hosted CI evidence belongs to its exact historical commit only.
