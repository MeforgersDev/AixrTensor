# Native retained AVX-512 compact dot products (C07 extension)

## Actual reference source and separate runtime

Pinned oneDNN Apache-2.0
`ff343c9b5ae692e7acae153328f74292cd8ecc4d`, actual source read:
`src/cpu/x64/brgemm/jit_brgemm_kernel.cpp` SHA-256
`490489b9232ad369566213cfb3e6c4686f9535fc9abf23adde199e6a4a739868`,
dot selection around 3509–3518 (VDPBF16PS / VPDPBUSD), compensation
and zero-point paths around 594–614 and 1320–1373;
`src/cpu/x64/gemm/bf16/jit_avx512_core_gemm_bf16bf16f32_kern.cpp`
SHA-256 `efc8bdf1d1c5f173c5dd6555cccb3072b661c5a5d70d04afeb968c8419980bd0`,
`dot_product` 79–86. Apache LICENSE SHA-256
`e9fc874fc09801b9acf3411ba72394098473704d832d713404b6c4861a086318`.
No upstream source is embedded. In addition to source comparison, the
native external test uses actually linked oneDNN **3.7.2** (different
revision, labeled separately), local shared library SHA-256
`565aea08893cf7e62c06109d3b47e2beb05a7ac18163e403ee9a3e41ea656899`,
public headers from Debian libdnnl-dev 3.7.2+ds-2 package SHA-256
`0c91dae973a7ff0bdcd875a5dca0e4c02f77b8d8cfce5e5db4bd57bd869e040d`.

## Native implementation and resource bounds

`aixr_cpu_opt::VnniDotRhs`: retained K groups of four signed bytes per
output and 16 channels per native VPDPBUSD, pad K/channel edges with
zero, independently check work, packed allocation and output caps. U8
and signed I8 map to actual unsigned×signed native dots. Signed inputs
use +128 byte offset with exact I64 per-column correction. Native I32
partial accumulators are flushed into I64 after at most 32,768 terms,
safely below I32 worst-case overflow. No saturating/wrapping result;
exact widened I64 output.

`Bf16DotRhs` retains raw BF16 pairs, native VDPBF16PS accumulating
F32; finite normal BF16 and signed zero admitted, nonfinite/subnormal
operands and nonfinite result explicitly reject. Scalar F64 oracle is a
different requested kernel, never a silent fallback. Numerical contract
is native paired accumulation, not universal F32 rounding parity.

`AffineDotRhs` directly packs canonical U8 per-output-channel weights
from [N,K] into shifted signed native lanes, with per-row activation
scale/zero and per-channel weight parameters. Given raw
`w_s = w_u - 128`, the centered exact I64 dot is:
`dot(a,w_s)+(128-z_b)sum(a)-z_a sum(w_s)-z_a(128-z_b)K`.
Use checked I128 compensation then apply the two explicit F32 scales
in F64 and round once to F32. No dense transposed/float operand scratch.
Combined integer/F32 output and retained metadata are budgeted.

`BlockDotRhs` packs canonical symmetric Q4/Q8 per-block weights directly
into signed integer native lanes, preserves each block scale, admits
matching activation block boundaries independently of Q4/Q8 format,
executes the integer block kernel and accumulates scale products in F64
in block order. Q4 code bytes expand to native I8 lanes, not dense F32;
report real retained pack and metadata bytes including the larger Q4
representation, actual output and bounded scratch. Explicit block,
logical and padded lane work budgets reject before execution. The
original immutable packed weights remain unchanged.

The native library has a bounded JSON entrypoint
`cargo run --locked --release -p aixr-cpu-opt --bin aixr-dot-isa -- REQUEST.json`
and `--capabilities`. Request formats `u8i8`, `i8i8`, `bf16`
use row-major A[M,K]/B[K,N]; `affine_u8` takes left row metadata and
right_nk[N,K] with per-channel scales/zero. Explicit "vnni", "bf16" or
"scalar" request never changes backend silently.

## Actual verification

Actual cloud x86-64 EPYC host exposed AVX512-VNNI and AVX512-BF16:
- 2,810 exact independent widened VNNI outputs, 4,685,232 actual
  logical dot terms, 135,662 native instruction-loop invocations;
  additional extreme 100,003-K result exceeds I32 and matches I64.
- 1,199 bit-exact BF16 dyadic outputs and 1,199 diverse F64 oracle
  tolerance comparisons (absolute max 24.8903 for large-magnitude
  values, scaled bound based on sum of absolute products and F32
  epsilon); 11,592 native instruction-loop invocations.
- 716 exact affine centered/scaled outputs, 26,392 native instructions.
- 3,712 exact canonical Q4/Q8 blockwise outputs, 8,616 native
  instructions, separate elementwise dequantized F64 oracle maximum
  absolute discrepancy 4.974e-14.
- Exact native CLI output and incompatible-kernel/shape/input/output/work
  budgets, finite and extent failure checks. Seven new regular tests
  and one optional matched-input timed profile.

`bash crates/aixr-cpu-opt/tests/reference/run_dot_isa_onednn.sh` uses
actual oneDNN C GEMM and BF16 matmul on identical packed inputs.
28 matched GEMM cases: 3,448 exact integer scalars, 1,724 exact dyadic BF16 scalars, 127 exact centered affine accumulators; 24 additional actual block GEMMs and 294 exact scaled canonical Q4/Q8 outputs.

One observed actual same-input release run at M32/K257/N129 measured
seven alternating timed calls per mode; all 4,128 output values matched
at each call. VNNI median 62.394µs vs independent native scalar
6,871.145µs, retained 38,472B. BF16 median 69.164µs vs independent
F64 scalar oracle 2,588.020µs, retained 74,304B. These comparisons
are to the explicitly requested scalar correctness paths, not a
oneDNN speed claim, and host load matters. Instruction counts refer
to actual admitted native loop invocations, not CPU performance
counter sampling.

C07 remains open for actual AMX/NEON/SVE hardware qualification,
not closed by this additional actual x86 native implementation.
No user's physical server or device was accessed.
