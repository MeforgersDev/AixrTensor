# Native runtime milestone 01 — validation record

Baseline: historical Python implementation at 80767aed6b02032cbdb0859691a78c8de78891c0.
This milestone establishes a native Rust implementation with an executable
CPU graph runtime and a separately qualified software Vulkan execution path.
It does not represent completion of the full runtime roadmap.

## Verified numerical and execution behavior

| Suite | Result |
|---|---:|
| Core storage and layout conformance | 16 passed |
| Native CPU operator mathematics | 32 passed |
| Reverse-mode differentiation and optimizers | 35 passed |
| Formula evaluation and JVP/VJP checks | 9 passed |
| CPU graph, safe tensor format and CLI | 19 passed |
| Planner, liveness, routing and budget simulation | 20 passed |
| Native benchmark tests | 13 passed |
| Vulkan unit tests | 5 passed |
| All-features additional graph tests | 2 passed |
| Explicit software Vulkan backend execution | 6 passed |
| Explicit software Vulkan graph CLI execution | 1 passed |

Workspace default tests: 149 passed, 0 failed; six explicit Vulkan execution
tests ignored by default and separately executed. Workspace all-features:
151 passed, 0 failed; seven opt-in hardware/software-dispatch tests separately
executed. Formatting and workspace Clippy all-targets/all-features passed
with warnings treated as errors.

## Independent mathematical results

- CPU core tests cover 341 small contiguous shape cases, 2,128
  shape/permutation combinations, 3,840 positive slice combinations and 48
  broadcast checks. Independent dense and batched matrix, grouped convolution
  and streaming attention reference tests passed.
- Native SGD regression (180 updates): loss 22.90625 → approximately
  1.66295e-16; learned weight 2.000000000000 and bias 1.000000011606.
- A 120-step native classifier reduced cross-entropy approximately
  0.69314718 → 0.01825137, all four fixture labels correct. These are tiny
  deterministic fixtures, not model-scale training benchmarks.
- A pointwise softsign formula returned the known values and derivatives.
  Forward-mode JVP and reverse-mode VJP satisfied the dot-product identity
  with two differently broadcast operands; an independent scalar centered
  finite difference also passed.
- Scheduler fixtures are synthetic math, not measurements of physical PCIe.
  They verify route bytes/latency, checked reservation/lease accounting,
  bounded exhaustive comparisons, versioned replica transitions and replay.
- A 64×48×63 F32 matrix benchmark (seed 42) verified 3,072 outputs against
  an independent F64 oracle, maximum absolute error ~3.003e-6 and relative
  L2 error ~1.437e-7. Timing samples are emitted by the benchmark; no
  cross-framework or physical GPU speed claim is made.

## Actual Vulkan execution

Local testing used the Vulkan loader with Mesa llvmpipe (LLVM 19.1.7,
software CPU adapter); Vulkan validation layers were enabled. It executed
real SPIR-V compute commands with no CPU tensor-engine fallback. Four
compute modules passed SPIR-V validation and source/binary SHA-256 checks.

The graph fixture A=[[1,2,3],[-1,0,2]], B=[[2,-1],[0,3],[-2,1]],
bias=[5,-4] produces matmul+bias+ReLU = [[1,4],[0,0]] exactly.
The CLI run issued three resident compute dispatches, uploaded 56 tensor
bytes and downloaded 16 output bytes. The independent CPU F64 oracle
agreed on all outputs. The backend's fused bias/ReLU fixture issued two
dispatches and produced the same exact tensor.

**Physical Intel Arc B580: NOT RUN. Physical NVIDIA: NOT RUN.**
Software Vulkan is an execution correctness tier, not physical graphics
card acceleration qualification.

## Reproduce

```sh
cargo fmt --all -- --check
cargo test --locked --workspace --all-features
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo run -p aixr-graph -- verify crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --reference cpu-f64 --candidate cpu
```

For software adapter validation, install a Vulkan loader, Mesa Lavapipe
and the Khronos validation layer; set VK_DRIVER_FILES to the actual Lavapipe
ICD manifest and AIXR_TEST_REQUIRE_SOFTWARE=1. The graph integration requires
AIXR_VULKAN_TEST_DEVICE=0 and AIXR_VULKAN_TEST_ALLOW_SOFTWARE=1.

```sh
cargo test --locked -p aixr-vulkan --test vulkan_execution -- --ignored --test-threads=1
cargo test --locked -p aixr-graph --features vulkan --test vulkan_cli -- --ignored
```

The integrated workspace was tested on a Linux x86_64 host with Rust 1.101.0.
Windows and remote CI qualification will be recorded when actual checks finish.

## Remaining work

General GPU dtype/layout and operator coverage, asynchronous multi-device
execution and data-plane allocation integration, unified graph optimization,
full training and higher-order gradients, low-bit weights, additional model
formats and official cross-framework benchmarks remain future work.
