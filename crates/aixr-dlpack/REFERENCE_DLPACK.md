# Pinned DLPack source and contract

Official repository: https://github.com/dmlc/dlpack

Tag v1.4, exact commit `6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459`.
[Apache-2.0 LICENSE](https://github.com/dmlc/dlpack/blob/6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459/LICENSE):
checked-out SHA-256
`3e8f6bc39276a586d60c8c5aaece2ff989262181cf2b3d2a128db58f97a9300c`.
[include/dlpack/dlpack.h](https://github.com/dmlc/dlpack/blob/6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459/include/dlpack/dlpack.h):
checked-out SHA-256
`61d04d0898d4eda1b7fca6a63d8076892c24d04d2dd44aca16452b13acef0ef2`.

Source contract inspected:
- Header 19–22: major 1, minor 4.
- Header 46–60, 353–387: versioned layout and stable deleter prefix on a major
  mismatch. Consumer must call the original deleter and must not access unknown
  tensor data layout.
- Header 77, 133–141, 153, 192–228: CPU device/id 0; scalar signed/unsigned integer, floating and Boolean dtype codes,
  bits and lanes, native endianness. Boolean is code 6, bits 8, lanes 1.
- Header 232–290: allocation pointer and alignment recommendation/compatibility,
  shape, signed element strides, byte offset, zero-sized NULL data.
  DLPack >=1.2 requires explicit strides for rank > 0. Earlier NULL strides
  represent compact row-major input.
- Header 293–320: legacy ownership and nullable producer deleter.
- Header 322–342: readonly flag, producer-copied flag and sub-byte padding flag.
- [docs/source/python_spec.rst](https://github.com/dmlc/dlpack/blob/6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459/docs/source/python_spec.rst)
  28–60 discusses ownership, copies, unsupported devices, streams and copied flag;
  94–104 describes transferred managed ownership/deleter discipline. Its legacy
  NULL-stride paragraph is interpreted using the version-specific rule in the
  actual v1.4 ABI header.

The only adapted upstream declarations are minimal repr(C) layouts/constants
in `src/abi.rs`; the exact upstream license and attribution notice accompany
them. No producer/consumer implementation, upstream binary, Python capsule
code or third-party tensor framework is vendored.

The Rust and C tests exercise the supported CPU F32/F64/I32/I64/U8/BOOL8 **copy-only** subset.
They do not qualify Python exchange protocol support or any GPU/device
interop, zero-copy or physical memory security claim.

## Pinned actual consumer source comparison (W15)

PyTorch v2.8.0, commit
[ba56102387ef21a3b04b357e5b183d48f0afefc7](https://github.com/pytorch/pytorch/tree/ba56102387ef21a3b04b357e5b183d48f0afefc7),
BSD-style repository LICENSE. Actual
[`aten/src/ATen/DLConvertor.cpp`](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/DLConvertor.cpp)
was inspected: `getDLDataType`, `toScalarType` (168–264),
`ATenDLMTensor` and `toDLPack/fromDLPack` (274–339).
ATen handles broader dtype/device capabilities and wraps managed storage with
lifetime callbacks. Aixr deliberately creates independent checked CPU copies
and retains strict caller extent/ownership obligations; this is a source
comparison only. No PyTorch runtime or ABI equivalence claim.
