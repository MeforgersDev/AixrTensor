use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, Error, SparseFormat, SparseMatrixSpec,
    SparsePayload, SparseWorkLimits, VulkanBackend,
};
fn gpu() -> VulkanBackend {
    let devices = enumerate_devices().unwrap();
    let i = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let g = VulkanBackend::new_expected_uuid(i, devices[i].uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(g.info().kind, AdapterKind::SoftwareCpu);
    }
    g
}
fn dense_oracle(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut result = vec![0f64; m * n];
    for row in 0..m {
        for col in 0..n {
            result[row * n + col] = (0..k)
                .map(|p| f64::from(a[row * k + p]) * f64::from(b[p * n + col]))
                .sum();
        }
    }
    result
}
struct Fixture {
    shape: [usize; 2],
    block: [usize; 2],
    offsets: Vec<usize>,
    columns: Vec<usize>,
    codes: Vec<i8>,
    scales: Vec<f32>,
    values: Vec<f32>,
    dense: Vec<f32>,
}
impl Fixture {
    fn new(shape: [usize; 2], block: [usize; 2]) -> Self {
        let [m, k] = shape;
        let [br, bc] = block;
        let mut f = Self {
            shape,
            block,
            offsets: vec![0],
            columns: vec![],
            codes: vec![],
            scales: vec![],
            values: vec![],
            dense: vec![0.; m * k],
        };
        let nb = k / bc;
        for row in 0..m / br {
            for col in 0..nb {
                if row % 11 == 0 || (row * 23 + col * 13) % 29 > 1 {
                    continue;
                }
                f.columns.push(col);
                let scale = if col % 13 == 0 {
                    0.
                } else {
                    ((row + col) % 7 + 1) as f32 / 16.
                };
                f.scales.push(scale);
                for rr in 0..br {
                    for cc in 0..bc {
                        let code = if scale == 0. {
                            0
                        } else {
                            ((row * 17 + col * 31 + rr * 3 + cc * 5) % 251) as i16 - 125
                        } as i8;
                        let value = f32::from(code) * scale;
                        f.codes.push(code);
                        f.values.push(value);
                        f.dense[(row * br + rr) * k + col * bc + cc] = value;
                    }
                }
            }
            f.offsets.push(f.columns.len());
        }
        f
    }
    fn spec(&self, quant: bool) -> SparseMatrixSpec<'_> {
        SparseMatrixSpec {
            shape: self.shape,
            block_shape: self.block,
            row_offsets: &self.offsets,
            column_indices: &self.columns,
            payload: if quant {
                SparsePayload::I8PerBlock {
                    codes: &self.codes,
                    scales: &self.scales,
                }
            } else {
                SparsePayload::F32(&self.values)
            },
        }
    }
}
#[test]
#[ignore = "actual Vulkan ICD required"]
fn native_csr_bsr_f32_and_packed_i8_sparse_memory_and_independent_oracle() {
    let mut exact = 0usize;
    for (shape, block, n) in [
        ([128, 192], [1, 1], 7),
        ([128, 192], [4, 8], 9),
        ([90, 126], [3, 7], 5),
    ] {
        let f = Fixture::new(shape, block);
        let [m, k] = shape;
        let rhs = (0..k * n)
            .map(|i| ((i * 17 % 37) as i32 - 18) as f32 / 8.)
            .collect::<Vec<_>>();
        let expected = dense_oracle(&f.dense, &rhs, m, k, n);
        let dense_gpu = gpu();
        let da = dense_gpu.upload(&f.dense).unwrap();
        let db = dense_gpu.upload(&rhs).unwrap();
        let dr = dense_gpu.matmul_buffers(&da, &db, m, k, n).unwrap();
        let dense_result = dense_gpu.download(&dr).unwrap();
        let dense_peak = dense_gpu.memory_usage().total.peak_live_bytes;
        for (&a, &b) in dense_result.iter().zip(&expected) {
            assert_eq!(f64::from(a), b);
        }
        for quant in [false, true] {
            let g = gpu();
            let start = g.stats();
            let lhs = g.upload_sparse_matrix(f.spec(quant)).unwrap();
            let upload = g.stats();
            assert_eq!(
                upload.tensor_upload_bytes - start.tensor_upload_bytes,
                lhs.storage_bytes()
            );
            assert_eq!(lhs.shape(), shape);
            assert_eq!(lhs.block_shape(), block);
            assert_eq!(lhs.stored_scalars(), f.values.len());
            assert_eq!(lhs.blocks(), f.columns.len());
            assert_eq!(
                lhs.format(),
                if quant {
                    SparseFormat::BsrI8
                } else if block == [1, 1] {
                    SparseFormat::CsrF32
                } else {
                    SparseFormat::BsrF32
                }
            );
            let b = g.upload(&rhs).unwrap();
            let before = g.stats();
            let out = g
                .sparse_matmul_buffers(&lhs, &b, n, SparseWorkLimits::default())
                .unwrap();
            let completed = g.stats();
            assert_eq!(completed.dispatches - before.dispatches, 3); // finite input, sparse, finite output
            assert_eq!(completed.download_bytes - before.download_bytes, 8); // only scalar finite guards
            assert_eq!(completed.tensor_upload_bytes, before.tensor_upload_bytes);
            let result = g.download(&out).unwrap();
            assert_eq!(result, dense_result);
            for (&a, &b) in result.iter().zip(&expected) {
                assert_eq!(f64::from(a), b);
            }
            let peak = g.memory_usage().total.peak_live_bytes;
            assert!(
                peak < dense_peak,
                "native sparse {peak}B >= dense {dense_peak}B"
            );
            let calls = g.stats();
            // A second call uses exactly the same resident sparse payload.
            assert_eq!(
                g.download(
                    &g.sparse_matmul_buffers(&lhs, &b, n, SparseWorkLimits::default())
                        .unwrap()
                )
                .unwrap(),
                dense_result
            );
            assert_eq!(g.stats().tensor_upload_bytes, calls.tensor_upload_bytes);
            exact += 2 * result.len();
            println!("shape={shape:?} block={block:?} n={n} format={:?} blocks={} payload/resident={}B native allocated={}B total peak={}B dense peak={}B, exact {}",lhs.format(),lhs.blocks(),lhs.storage_bytes(),lhs.allocation_bytes(),peak,dense_peak,result.len());
            drop((lhs, b, out));
            assert_eq!(g.memory_usage().total.live_bytes, 0);
        }
    }
    println!("native CSR/BSR/I8 independent dense comparison: {exact} exact outputs");
}

#[test]
#[ignore = "actual Vulkan ICD required"]
fn strict_sparse_admission_empty_blocks_shape_budget_foreign_and_nonfinite() {
    let g = gpu();
    let valid = SparseMatrixSpec {
        shape: [4, 6],
        block_shape: [2, 3],
        row_offsets: &[0, 1, 2],
        column_indices: &[0, 1],
        payload: SparsePayload::F32(&[1.; 12]),
    };
    let malformed = [
        SparseMatrixSpec {
            block_shape: [0, 3],
            ..valid
        },
        SparseMatrixSpec {
            block_shape: [3, 3],
            ..valid
        },
        SparseMatrixSpec {
            row_offsets: &[1, 1, 2],
            ..valid
        },
        SparseMatrixSpec {
            row_offsets: &[0, 2, 1],
            ..valid
        },
        SparseMatrixSpec {
            row_offsets: &[0, 3, 2],
            ..valid
        },
        SparseMatrixSpec {
            row_offsets: &[0, 2, 2],
            column_indices: &[0, 0],
            ..valid
        },
        SparseMatrixSpec {
            row_offsets: &[0, 2, 2],
            column_indices: &[1, 0],
            ..valid
        },
        SparseMatrixSpec {
            column_indices: &[0, 2],
            ..valid
        },
        SparseMatrixSpec {
            payload: SparsePayload::F32(&[1.; 11]),
            ..valid
        },
        SparseMatrixSpec {
            payload: SparsePayload::F32(&[f32::INFINITY; 12]),
            ..valid
        },
        SparseMatrixSpec {
            payload: SparsePayload::I8PerBlock {
                codes: &[1; 12],
                scales: &[0., 1.],
            },
            ..valid
        },
        SparseMatrixSpec {
            payload: SparsePayload::I8PerBlock {
                codes: &[1; 12],
                scales: &[f32::from_bits(1), 1.],
            },
            ..valid
        },
        SparseMatrixSpec {
            payload: SparsePayload::I8PerBlock {
                codes: &[127; 12],
                scales: &[f32::MAX, 1.],
            },
            ..valid
        },
    ];
    let start = g.stats();
    for spec in malformed {
        assert!(g.upload_sparse_matrix(spec).is_err());
    }
    assert_eq!(g.stats(), start);
    assert_eq!(g.memory_usage().total.live_bytes, 0);
    let lhs = g.upload_sparse_matrix(valid).unwrap();
    let b = g.upload(&[2.; 18]).unwrap();
    let start = g.stats();
    assert!(matches!(
        g.sparse_matmul_buffers(&lhs, &b, 2, SparseWorkLimits::default()),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        g.sparse_matmul_buffers(
            &lhs,
            &b,
            3,
            SparseWorkLimits {
                max_products: 35,
                max_output_elements: 100
            }
        ),
        Err(Error::Limit { .. })
    ));
    assert!(matches!(
        g.sparse_matmul_buffers(
            &lhs,
            &b,
            3,
            SparseWorkLimits {
                max_products: 100,
                max_output_elements: 11
            }
        ),
        Err(Error::Limit { .. })
    ));
    assert_eq!(g.stats(), start);
    let second = gpu();
    let fb = second.upload(&[1.; 18]).unwrap();
    assert!(matches!(
        g.sparse_matmul_buffers(&lhs, &fb, 3, SparseWorkLimits::default()),
        Err(Error::ForeignBuffer)
    ));
    let nan = g.upload(&[f32::NAN; 18]).unwrap();
    assert!(matches!(
        g.sparse_matmul_buffers(&lhs, &nan, 3, SparseWorkLimits::default()),
        Err(Error::NonFinite { .. })
    ));
    let huge = g
        .upload_sparse_matrix(SparseMatrixSpec {
            payload: SparsePayload::F32(&[f32::MAX; 12]),
            ..valid
        })
        .unwrap();
    assert!(matches!(
        g.sparse_matmul_buffers(&huge, &b, 3, SparseWorkLimits::default()),
        Err(Error::NonFinite { .. })
    ));
    for shape in [[4, 6], [4, 0], [0, 6], [0, 0]] {
        let rows = shape[0] / 2;
        let offsets = vec![0; rows + 1];
        let e = g
            .upload_sparse_matrix(SparseMatrixSpec {
                shape,
                block_shape: [2, 3],
                row_offsets: &offsets,
                column_indices: &[],
                payload: SparsePayload::I8PerBlock {
                    codes: &[],
                    scales: &[],
                },
            })
            .unwrap();
        let b = g.upload(&vec![1.; shape[1] * 3]).unwrap();
        assert_eq!(
            g.download(
                &g.sparse_matmul_buffers(&e, &b, 3, SparseWorkLimits::default())
                    .unwrap()
            )
            .unwrap(),
            vec![0.; shape[0] * 3]
        );
        let empty = g.upload(&[]).unwrap();
        assert!(g
            .sparse_matmul_buffers(&e, &empty, 0, SparseWorkLimits::default())
            .unwrap()
            .is_empty());
    }
}

#[test]
#[ignore = "actual Vulkan ICD required"]
fn persistent_mixed_sparse_sequence_preflight_and_native_lifetime() {
    use aixr_vulkan::SparseSequenceLimits;
    let g = gpu();
    // Rectangular alternating native CSR/BSR/I8 matrices. Every layer uses
    // the preceding row extent as its contraction dimension.
    let a = Fixture::new([32, 48], [1, 1]);
    let b = Fixture::new([24, 32], [3, 4]);
    let c = Fixture::new([16, 24], [2, 3]);
    let matrices = [
        g.upload_sparse_matrix(a.spec(false)).unwrap(),
        g.upload_sparse_matrix(b.spec(true)).unwrap(),
        g.upload_sparse_matrix(c.spec(false)).unwrap(),
    ];
    let n = 9;
    let input = (0..48 * n)
        .map(|i| ((i * 7 % 13) as i32 - 6) as f32 / 16.)
        .collect::<Vec<_>>();
    let first = dense_oracle(&a.dense, &input, 32, 48, n)
        .into_iter()
        .map(|x| x as f32)
        .collect::<Vec<_>>();
    let second = dense_oracle(&b.dense, &first, 24, 32, n)
        .into_iter()
        .map(|x| x as f32)
        .collect::<Vec<_>>();
    let third = dense_oracle(&c.dense, &second, 16, 24, n);
    assert!(third.iter().any(|v| *v != 0.0));
    let logical = matrices.iter().map(|m| m.storage_bytes()).sum::<u64>();
    let products = matrices
        .iter()
        .map(|m| m.stored_scalars() as u64 * n as u64)
        .sum::<u64>();
    let rhs = g.upload(&input).unwrap();
    let limits = SparseSequenceLimits::default();
    let start = g.stats();
    let plan = g.prepare_sparse_sequence(&matrices, limits).unwrap();
    assert_eq!(plan.layers(), 3);
    assert_eq!(plan.input_rows(), 48);
    assert_eq!(plan.output_rows(), 16);
    assert_eq!(plan.logical_payload_bytes(), logical);
    assert!(g.prepare_sparse_sequence(&[], limits).is_err());
    assert!(g
        .prepare_sparse_sequence(&[matrices[1].clone(), matrices[0].clone()], limits)
        .is_err());
    assert!(g
        .prepare_sparse_sequence(
            &matrices,
            SparseSequenceLimits {
                max_layers: 2,
                ..limits
            }
        )
        .is_err());
    assert_eq!(g.stats(), start);
    let meta = g.validate_sparse_sequence(&plan, &rhs, n).unwrap();
    assert_eq!(meta.output_shape, [16, n]);
    assert_eq!(meta.logical_products, products);
    assert_eq!(meta.peak_activation_elements, (48 + 32 + 24) * n);
    let too_few = g
        .prepare_sparse_sequence(
            &matrices,
            SparseSequenceLimits {
                max_total_products: products - 1,
                ..limits
            },
        )
        .unwrap();
    let too_small = g
        .prepare_sparse_sequence(
            &matrices,
            SparseSequenceLimits {
                max_peak_activation_elements: meta.peak_activation_elements - 1,
                ..limits
            },
        )
        .unwrap();
    let wrong = g.upload(&[1.; 7]).unwrap();
    let start = g.stats();
    for bad in [&too_few, &too_small] {
        assert!(matches!(
            g.execute_sparse_sequence(bad, &rhs, n),
            Err(Error::Limit { .. })
        ));
    }
    assert!(matches!(
        g.execute_sparse_sequence(&plan, &wrong, n),
        Err(Error::InvalidShape(_))
    ));
    assert_eq!(g.stats(), start);
    let other = gpu();
    assert!(matches!(
        other.prepare_sparse_sequence(&matrices, limits),
        Err(Error::ForeignBuffer)
    ));
    assert!(matches!(
        other.execute_sparse_sequence(&plan, &rhs, n),
        Err(Error::ForeignBuffer)
    ));
    drop((wrong, too_few, too_small, matrices)); // plan has all resident leases
    let baseline = g.memory_usage().tensor.live_bytes;
    for _ in 0..4 {
        let start = g.stats();
        let (out, report) = g.execute_sparse_sequence(&plan, &rhs, n).unwrap();
        assert_eq!(report, meta);
        let during = g.stats();
        assert_eq!(during.dispatches - start.dispatches, 9);
        assert_eq!(
            during.validation_download_bytes - start.validation_download_bytes,
            24
        );
        assert_eq!(during.download_bytes - start.download_bytes, 24);
        assert_eq!(during.tensor_upload_bytes, start.tensor_upload_bytes);
        let actual = g.download(&out).unwrap();
        // Independent F64 accumulation rounded at stage boundaries. Small
        // dyadic fixture exact at first layers; use absolute error bound for
        // final independently accumulated result with arbitrary signs.
        for (&x, &want) in actual.iter().zip(&third) {
            let tolerance = 1e-3 + want.abs() * 2e-6;
            assert!((f64::from(x) - want).abs() <= tolerance);
        }
        assert_eq!(
            g.memory_usage().tensor.live_bytes,
            baseline + out.allocation_bytes()
        );
        drop(out);
        assert_eq!(g.memory_usage().tensor.live_bytes, baseline);
    }
    println!("persistent native three-layer sparse chain: {} independently validated outputs, {} actual products per run, {}B resident sparse payload, peak admission {} activation elements; no intermediate tensor readback",4*16*n,products,logical,meta.peak_activation_elements);
    drop((plan, rhs));
    assert_eq!(g.memory_usage().total.live_bytes, 0);
}
