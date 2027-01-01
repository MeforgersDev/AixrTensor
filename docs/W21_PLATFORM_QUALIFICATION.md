# Actual W20 hosted platform qualification and W21 corrections

Prior checked commit:
`cc8bb6fc72c8fa7409595186a924d66cca1e2663`.
GitHub Actions run
[53077460490](https://github.com/MeforgersDev/AixrTensor/actions/runs/53077460490)
completed 3/4 jobs. CPU Ubuntu, CPU Windows and vulkan-build passed.
The native software Vulkan job reached the W20 new driver cache test
and failed on this specific hosted driver. This is an actual driver
compatibility discrepancy, not failure of the independent native foreign
memory, allocation naming, priority, timestamp or replay tests.

## Windows native ABI: actually verified

The Windows job passed formatting, CPU conformance, strict lint, release
build, pinned official DLPack 1.4 header validation, and the actual native
MSVC-target Clang C harnesses. The W19 fopen portability issue is fixed:

- official DLTensor 48 B, legacy managed 64 B, versioned managed 80 B;
- 8,192 malformed/valid managed C cases and exact producer deleters;
- 525,089 exact scalar comparisons in the W18 official consumer and
  8,483 exact payloads with W19 native C exchange;
- W20 scoped native zero-copy loans 34,816 scalar comparisons across 17
  representations, 1,024 loans and 6,144 exact I64 scalar values;
- 128 actual managed requests: 32 success, 64 cancellation, 32 checked
  numeric failures, actual producer lifetime and 387 callbacks;
- 16 actual Windows LoadLibrary/FreeLibrary epochs, 45 stale-token
  read/release pairs, 48 exact I64 values;
- eight independently linked native DLLs, 42 distinct issued tokens,
  1,128 cross-namespace rejects, 21 stale releases, **276 exact
  declared/header and native PE export symbols**;
- actual Windows C AddressSanitizer instrumented execution passed for
  the official C, retained request/loan and cross-ABI harnesses. Windows
  Rust ASan and LeakSanitizer not run by that step.

Prior exact W20 local integrated Linux proof: 70 Rust ASan tests,
C ASan+UBSan with native official headers, ELF 276 export symbols,
native parser and invalid producer fuzz. LSan NOT_RUN due sandbox ptrace
restriction. This supplies the missing actual Windows compiler/caller,
cross-ABI symbol/lifetime and sanitizer/fuzz gate for original bounded
G28/DL04. It does not establish every possible external ABI, every
platform or physical accelerator qualification.

## Software Vulkan driver difference

The W20 hosted adapter was llvmpipe LLVM 22.1.2 / Mesa 26.2.4,
driver version 109060100. The independent native foreign runtime
exchange passed 17,298 exact scalars with zero host-staged import/export
bytes. Five of six W20 profile/cache tests passed; the fresh driver
pipeline cache test failed with `InvalidShader("pipeline cache: truncated
driver header")`. The W20 local Mesa 25.0.7 provided 32 bytes of valid
driver cache header, not compiled payload. The hosted error did not log
the returned length, so zero data versus malformed short data cannot be
inferred from the earlier log. W21 distinguishes a legitimate empty
driver cache from invalid nonempty truncated headers and retains strict
digest/device/driver compatibility. Fresh W21 hosted validation is
separate from local evidence; no claim that the W20 hosted failure has
already been eliminated.
