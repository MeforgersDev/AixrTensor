# aixr-cuda

Optional **native CUDA Driver API correctness baseline**, F32 contiguous
device tensors. No CPU execution fallback, CUDA SDK build dependency,
PyTorch, Python runtime or framework wrapper.

- 64-bit Linux/Windows driver discovery, queried device limits and driver
  version. Linux uses the driver SONAME; Windows uses the system directory.
- Private context, thread-affine owning allocations and explicit copies.
  A buffer keeps the driver/context alive after the session is dropped.
- Device-to-device copy in the same context; driver-checked context,
  memory type and byte extent for explicitly unsafe foreign CUDA
  pointer copies. No generic DLPack ownership, stream or foreign-context
  import capability is implied.
- Embedded PTX: native F32 Add, Mul, Sub and direct strict K-order rank-2
  GEMM; F32 streaming softmax GQA/MQA with absolute-position causal masking and analytic backward. No cuBLAS/tensor cores, FP16/BF16, optimized fused training attention, graph provider,
  multi-GPU collective or hardware performance claim.
- Checked sizes, launch grid, live payload allocation budget and matmul
  term budget and per-call attention work cap. Context restoration failure and uncertain kernel/copy
  completion poison the session.

No CUDA toolkit installation is needed to compile Rust source. An actual
installed NVIDIA driver and compatible device are required for module
JIT load and execution. CUDA context operations synchronize and restore
any previous thread context; the baseline is intentionally !Send/!Sync.
The allocation limit accounts user-owned device buffer payload only,
not driver/JIT/internal allocations.

The attention path accepts contiguous [B,H,Q,D], [B,Hkv,K,D], and
[B,Hkv,K,Dv] layouts. Each output lane scans K and computes stable online
normalization, recomputing dot products per V column; O(1) private memory,
no score matrix/replicated KV allocation. It is deliberately a direct
correctness baseline, with approximate CUDA exp2 and no FlashAttention
performance claim. Masked keys are skipped before reads; all-masked rows
return zero, all allowed -Inf scores return NaN, +Inf scores average
equally, NaN scores propagate.

The analytic backward path is resident F32 full/absolute causal GQA.
It stores one three-float summary per Q row (max, relative mass, weighted
upstream dO·V expectation), then independently writes dQ/dK/dV scalars
by recomputing score and probability in deterministic serial order.
There is no Q×K allocation and no floating-point atomic gradient update.
A separate native finite-validation kernel sets a single 4-byte integer
flag for bad operands or intermediate results; only this flag is read back.
The backward domain requires all Q/K/V/dO lanes finite, even masked lanes,
and rejects nonfinite summary/gradient results. All masked rows contribute
zero. This implements analytic real-softmax gradients with approximate
exponentiation, not exact differentiation of rounding error.
The backward call reports logical summary+flag bytes and conservative
repeated-work bound. Explicit caller scratch and work budgets are checked
before dispatch; driver overhead and input/output buffers are distinct.

## Usage

```rust
use aixr_cuda::{Session, Limits, Binary};
fn main() -> aixr_cuda::Result<()> {
    let devices = aixr_cuda::discover()?;
    let device = devices.first().ok_or(aixr_cuda::Error::Invalid("no CUDA device"))?;
    let s = Session::new(device.ordinal, Limits::default())?;
    let a = s.upload(&[1., 2., 3.])?;
    let b = s.upload(&[4., 5., 6.])?;
    let c = s.binary(&a, &b, Binary::Add)?;
    assert_eq!(s.download(&c)?, vec![5., 7., 9.]);
    Ok(())
}
```

```sh
cargo check --locked -p aixr-cuda --all-targets
cargo clippy --locked -p aixr-cuda --all-targets -- -D warnings
cargo test --locked -p aixr-cuda --lib
# Physical GPU only:
cargo test --locked -p aixr-cuda --test physical -- --ignored --nocapture
# Offline kernel assembly, with CUDA Toolkit:
ptxas -arch=sm_86 crates/aixr-cuda/kernels/native.ptx -o /tmp/aixr-native.cubin
```

## Current evidence

Rust all-target check and strict Clippy pass, focused host geometry 3/3.
Embedded PTX SHA256
`e80eb296c25e54ab34bdb50c62f297ea03d98d13f4939512ab3daae9bb043697`
assembled by NVIDIA PTXAS 12.4.131 for SM50/61/75/86/89/90. Generated
cubin files and compiler are not distributed with the project. No
physical NVIDIA execution was available for this change; numerical
physical tests are explicitly ignored until run on actual hardware.
Windows compile/run has not been verified in the local environment.

## ABI references

- [CUDA context management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html)
- [CUDA Driver API programmer guide](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html)
- [CUDA memory management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html)
- [CUDA module management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html)

The Rust binding and PTX kernels are independently written, not copied
from vendor libraries.
