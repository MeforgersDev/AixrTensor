# Native CPU matmul comparison

This benchmark compares the public strict F32 `ops::matmul` entry
point to the pre-optimization AixrTensor revision
`a8fcdf87949ad32aaf0ec64f72bebe81bcfb4f78` and upstream
[Candle e3e84bdd](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8)
(version 0.11.1, default CPU backend, gemm 0.19.0). Candle's
[CPU dispatch](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/cpu_backend/mod.rs)
uses strided GEMM and Rayon when multiple threads are requested.
No Candle source is incorporated into AixrTensor. No MKL, CUDA, Metal,
physical GPU, or model-level speed is measured here.

## Implementation

* Borrow immutable contiguous native F32/F64 inputs; materialize only
  when logical views or dtype conversion require it.
* Strict AVX2 (four rows, two vectors) or AVX-512 (up to eight rows,
  two vectors) register tiles, bounded N/K cache blocks, scalar tails,
  and a contiguous streaming path for large single-row contractions.
* Fold contiguous batches with a broadcast-invariant RHS into one
  taller matrix; avoid expanding weights. Preserve ascending K order
  with separate multiply and add, including on the vector paths.
* Matrix-vector and narrow portable routes use scalar ordered sums.
* Runtime feature checks and exact dense extent checks guard every
  architecture-specific dispatch. Non-x86 uses the portable path.

## Measured results

AMD EPYC 9V74 shared cloud host (AVX2/AVX-512 available), Rust 1.101.0,
release, single thread on both implementations (RAYON_NUM_THREADS=1).
Identical deterministic F32 data, five warmups and 31 rotated-order
samples per case. Each column below is the median of three independent
process runs' medians; speedup columns are medians of each run's ratios,
not a division of independently rounded medians. Shared-host contention
and timing variance make near-unity values inconclusive. Output allocation
and normal tensor API dispatch are included; input creation and result
comparison are excluded. Every benchmark output matched the prior
strict AixrTensor output bit-for-bit. Candle relative L2 <= 3.4e-7
and max absolute deviation <= 4.77e-6 over these fixtures; arithmetic
policies are not asserted identical.

| M×K×N | New median µs | Prior median µs | Candle median µs | Prior/new | Candle/new |
|---|---:|---:|---:|---:|---:|
| 1x32x32 | 0.321 | 0.611 | 0.381 | 1.90× | 1.19× |
| 1x128x128 | 1.412 | 6.580 | 1.332 | 4.67× | 0.94× |
| 1x512x512 | 21.973 | 138.389 | 21.192 | 6.30× | 0.97× |
| 4x64x64 | 0.922 | 5.909 | 0.811 | 6.63× | 0.91× |
| 8x128x128 | 4.687 | 41.582 | 3.946 | 9.10× | 0.88× |
| 16x256x256 | 38.307 | 471.280 | 39.109 | 10.08× | 0.83× |
| 32x384x384 | 423.469 | 2655.822 | 300.433 | 6.17× | 0.71× |
| 64x256x512 | 465.061 | 5125.924 | 349.246 | 9.15× | 0.73× |
| 128x256x256 | 396.016 | 4809.638 | 297.118 | 12.14× | 0.76× |
| 256x256x256 | 764.592 | 10268.655 | 575.237 | 14.49× | 0.68× |
| 384x384x384 | 4951.191 | 67693.660 | 3761.507 | 12.38× | 0.76× |
| 5x129x65 | 4.076 | 24.156 | 3.305 | 5.91× | 0.81× |
| 3x17x17 | 0.561 | 0.891 | 0.801 | 1.48× | 1.43× |

The measured prior/new median ratios range from 1.48× to 14.49×.
Two small shapes have median ratios above 1.0 against Candle; Candle
remains ahead on most larger matrix shapes. This is not a general
Candle performance win. Future work targets packed multi-level cache
panels, larger register tiles, explicit numerical policy selection,
layout-aware dispatch, and actual hardware qualification.

Run the same comparison from a checkout containing the baseline commit:

```sh
bash benchmarks/run-candle-cpu-matmul.sh
```

The separate harness pins the external revision and dependency lock;
it makes no external framework a runtime or workspace dependency.
