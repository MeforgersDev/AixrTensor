# Native typed runtime, generalized matmul and reusable staging

Native typed CPU jobs now share the existing Runtime session namespace,
admission limits and pooled host-byte reservations. They use persistent
native TypedSession workers and preserve exact integer/Bool values without
a floating conversion. Typed execution explicitly rejects the GPU device
and prepared F32/F64 arena mode until their typed storage contracts are
implemented; typed-specific counters are separate from the legacy float
queue statistics.

The six-type graph admits N-D coordinate gather/scatter, rank-one index
selection and axis gather with exact I64 coordinates. Deterministic
duplicate update order, integer overflow, layout and limit checks are
covered by independent native and graph oracles and actual session CLI.

The opt-in native Vulkan staging pool reuses host-visible allocations
after completed synchronous fences, with explicit cache caps, ledger
charges, checked-out and idle counters, failure discard and purge.
Device-local suballocation and asynchronous device submissions remain
separate work. No direct peer-to-peer copy claim.

Strict Vulkan matmul now admits vector promotion and bounded batch
broadcasting via resident integer maps and native tiled matrix kernels.
Eleven actual software-device shape cases match independent F64 graph
math, including empty batch and zero contraction. A two-sided broadcast
uses five device dispatches and exactly 800 bytes of index metadata, no
intermediate tensor host readback. Physical GPU NOT_RUN.

Native pipeline C callers now can open bounded asynchronous sessions,
submit/poll/wait/cancel, and manage copied terminal results with scoped
ownership and admission limits. The native C pthread test verifies
concurrent wait/cancel, and actual software-device ABI coverage verifies
persistent stage upload24→16 bytes and output readback16 bytes. No
external asynchronous-provider compatibility or timing claims.

## Integrated qualification

Linux default workspace tests passed 695/695. All-feature regular tests
passed 724/724; an additional 101 explicitly selected software Vulkan
tests passed (66 backend including real pool lease lifetime, 19 graph, 8
runtime, 8 pipeline). All 18 committed shaders hash/validate; no Vulkan
validation error was reported in the explicit suites. Full all-feature
release build, strict default/all-feature Clippy and rustfmt passed.
Native release C pipeline CPU and software Vulkan harnesses passed with
exact original-graph values, concurrent wait/cancel and retained-result
bounds. Physical accelerator execution remains NOT_RUN.

Workspace inventory: 101,227 raw Rust/GLSL lines (66,630 source/non-test
file lines, 34,597 test-file lines), approximately 96,357 excluding
blank/comment-prefix lines, plus 2,016 C/header lines. 49 workspace crates.
These counts exclude docs, generated binaries and third-party code and
are not a claim of production-complete infrastructure. The typed graph
still needs a scalar-work admission bound and asynchronous native Runtime
queue integration; the pool must be exposed through persistent graph and
Runtime configuration, and physical hardware qualification is outstanding.
