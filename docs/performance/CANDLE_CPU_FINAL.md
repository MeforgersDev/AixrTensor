# Final dense CPU matmul routing comparison

Source profile: packed GEMM from `e24789a4c4806e34fe1de9422e100295ee42a0ba`
with the short dense-panel routing adjustment in this revision.
Same inputs compared against the pre-optimization native baseline
`a8fcdf87949ad32aaf0ec64f72bebe81bcfb4f78`, the register-tiled
native revision `348f1fe6ef4c38e84f4ef21e3c0188907da8cc0f` and
[Candle e3e84bdd](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8).
Candle used the default CPU backend, one thread, no MKL or Accelerate.

AMD EPYC shared cloud machine (AVX2/AVX-512), Rust 1.101.0, release,
one logical CPU affinity. Five warmups and 31 samples per shape and
implementation; four rotating implementation orders; three independent
process runs. Each ratio is the median of within-run median ratios.
All strict native results matched both historical native versions
bit for bit. Against actual Candle, max absolute error <= 4.77e-6,
relative L2 <= 3.4e-7. Shared host activity remains a source of variance.

The first run-set on the packed revision found a consistent short dense
panel regression for 16×256×256 (prior/current median 0.712×);
packing setup dominated that shape. The measured routing adjustment
keeps the direct register tile for fewer than 24 rows on dense input.
Strided input retains its separate checked routing. The focused native
4,553-scalar bit-level conformance test passed with the adjustment.

| M×K×N | Current µs | Old µs | Prior µs | Candle µs | Old/current | Prior/current | Candle/current |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1x32x32 | 0.673 | 1.522 | 0.603 | 0.719 | 2.41× | 0.93× | 1.14× |
| 1x128x128 | 1.688 | 18.109 | 2.523 | 3.608 | 10.73× | 1.50× | 2.14× |
| 1x512x512 | 59.141 | 450.918 | 59.506 | 71.664 | 7.11× | 1.01× | 1.13× |
| 4x64x64 | 1.529 | 14.098 | 1.475 | 1.427 | 9.22× | 0.98× | 0.92× |
| 8x128x128 | 7.350 | 99.311 | 6.909 | 9.840 | 16.19× | 0.97× | 1.16× |
| 16x256x256 | 81.362 | 1165.583 | 120.667 | 78.224 | 14.97× | 1.46× | 0.95× |
| 32x384x384 | 423.004 | 4231.905 | 447.710 | 458.308 | 10.16× | 0.94× | 1.03× |
| 64x256x512 | 571.702 | 7368.466 | 661.407 | 508.766 | 13.38× | 1.03× | 0.91× |
| 128x256x256 | 490.687 | 7556.835 | 577.073 | 483.251 | 15.26× | 0.98× | 0.86× |
| 256x256x256 | 872.302 | 13551.576 | 1030.212 | 799.710 | 17.62× | 1.18× | 0.96× |
| 384x384x384 | 3297.421 | 54687.835 | 4010.924 | 3052.154 | 16.59× | 1.20× | 0.89× |
| 5x129x65 | 5.282 | 43.522 | 5.262 | 5.404 | 8.24× | 1.00× | 0.95× |
| 3x17x17 | 0.852 | 1.444 | 0.856 | 1.142 | 1.70× | 0.99× | 1.34× |

Six of thirteen median ratios favor the current native path over Candle;
near-unity results are inconclusive and several larger shapes still
favor Candle. This is not a general framework or GPU speedup claim.
The baseline/current median ratios range from about 1.70× to 17.62×.
The earlier single-thread comparison is preserved separately in
[CANDLE_CPU_MATMUL.md](CANDLE_CPU_MATMUL.md). All physical accelerator
performance remains unqualified.
