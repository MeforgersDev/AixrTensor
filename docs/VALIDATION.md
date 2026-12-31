# Validation policy

AixrTensor distinguishes implementation, compilation, local conformance, software
Vulkan execution, and physical device qualification. A skipped hardware test is
not a passed hardware test.

- CPU comparisons use independent scalar or analytic reference calculations.
- Floating-point comparisons specify absolute and relative tolerances, with a
  separate check for non-finite values. Integer results must match exactly.
- Reverse-mode gradients are checked against known analytic derivatives and
  centered finite differences at smooth points.
- Tensor descriptors, dimensions, strides, indices, resource budgets and binary
  inputs are validated before allocation or dispatch.
- A strict Vulkan verification must execute an actual shader and read back its
  result, without using a CPU execution fallback. Software Vulkan adapters
  (e.g. Mesa Lavapipe) are reported separately from physical GPU adapters.
- Benchmarks must identify the exact revision, device/driver, workload, dtype,
  accuracy criteria, time boundaries, warmup and measurement sample count.

The first release remains an early runtime milestone, not a claim of complete
PyTorch coverage or measured superiority over any established framework.
