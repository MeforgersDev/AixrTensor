use aixr_sparse::*;
fn csr64(rows: usize, cols: usize, entries: &[(usize, usize, f64)]) -> Csr {
    Coo::from_f64(
        rows,
        cols,
        &entries.iter().map(|v| v.0).collect::<Vec<_>>(),
        &entries.iter().map(|v| v.1).collect::<Vec<_>>(),
        &entries.iter().map(|v| v.2).collect::<Vec<_>>(),
    )
    .unwrap()
    .into_csr()
    .unwrap()
}
fn csr32(rows: usize, cols: usize, entries: &[(usize, usize, f32)]) -> Csr {
    Coo::from_f32(
        rows,
        cols,
        &entries.iter().map(|v| v.0).collect::<Vec<_>>(),
        &entries.iter().map(|v| v.1).collect::<Vec<_>>(),
        &entries.iter().map(|v| v.2).collect::<Vec<_>>(),
    )
    .unwrap()
    .into_csr()
    .unwrap()
}
fn dense(m: &SparseMatrix) -> Vec<f64> {
    let [rows, cols] = m.shape();
    let mut out = vec![0.; rows * cols];
    match m {
        SparseMatrix::Csr(v) => {
            let values = if let Some(v) = v.values_f64() {
                v.to_vec()
            } else {
                v.values_f32()
                    .unwrap()
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect()
            };
            for r in 0..rows {
                for i in v.row_ptr()[r]..v.row_ptr()[r + 1] {
                    out[r * cols + v.col_indices()[i]] = values[i];
                }
            }
        }
        SparseMatrix::Block(v) => {
            let values = if let Some(v) = v.values_f64() {
                v.to_vec()
            } else {
                v.values_f32()
                    .unwrap()
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect()
            };
            let [br, bc] = v.block_shape();
            for r in 0..rows {
                for idx in v.ptr()[r / br]..v.ptr()[r / br + 1] {
                    let block_c = v.indices()[idx];
                    for j in 0..bc {
                        let c = block_c * bc + j;
                        if c < cols {
                            out[r * cols + c] = values[idx * br * bc + (r % br) * bc + j];
                        }
                    }
                }
            }
        }
    }
    out
}
fn pattern(m: &SparseMatrix) -> Vec<Option<usize>> {
    let [rows, cols] = m.shape();
    match m {
        SparseMatrix::Csr(v) => {
            let mut out = vec![];
            for r in 0..rows {
                for i in v.row_ptr()[r]..v.row_ptr()[r + 1] {
                    out.push(Some(r * cols + v.col_indices()[i]));
                }
            }
            out
        }
        SparseMatrix::Block(v) => {
            let [br, bc] = v.block_shape();
            let mut out = vec![];
            for block_r in 0..rows.div_ceil(br) {
                for &block_c in &v.indices()[v.ptr()[block_r]..v.ptr()[block_r + 1]] {
                    for i in 0..br {
                        for j in 0..bc {
                            let r = block_r * br + i;
                            let c = block_c * bc + j;
                            out.push((r < rows && c < cols).then_some(r * cols + c));
                        }
                    }
                }
            }
            out
        }
    }
}
fn oracle(
    weights: &[Vec<f64>],
    m: usize,
    k: usize,
    rhs: &[f64],
    rhs_b: usize,
    n: usize,
    batch: usize,
) -> Vec<f64> {
    let mut out = vec![0.; batch * m * n];
    for b in 0..batch {
        let a = &weights[if weights.len() == 1 { 0 } else { b }];
        let base = if rhs_b == 1 { 0 } else { b * k * n };
        for r in 0..m {
            for c in 0..n {
                for d in 0..k {
                    out[(b * m + r) * n + c] += a[r * k + d] * rhs[base + d * n + c];
                }
            }
        }
    }
    out
}
fn reverse(
    weights: &[Vec<f64>],
    [m, k, n]: [usize; 3],
    rhs: &[f64],
    rhs_b: usize,
    batch: usize,
    seed: &[f64],
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut wa = vec![vec![0.; m * k]; weights.len()];
    let mut wb = vec![0.; rhs.len()];
    for b in 0..batch {
        let i = if weights.len() == 1 { 0 } else { b };
        let base = if rhs_b == 1 { 0 } else { b * k * n };
        for r in 0..m {
            for d in 0..k {
                let mut dot = 0.;
                for c in 0..n {
                    let s = seed[(b * m + r) * n + c];
                    dot += s * rhs[base + d * n + c];
                    wb[base + d * n + c] += weights[i][r * k + d] * s;
                }
                wa[i][r * k + d] += dot;
            }
        }
    }
    (wa, wb)
}
#[test]
fn mixed_block_csr_batched_native_graph_and_reverse_exact() {
    let a = csr64(
        5,
        7,
        &[
            (0, 0, 2.),
            (0, 6, -3.),
            (1, 2, 1.),
            (3, 3, 4.),
            (4, 5, -2.),
            (4, 6, 1.),
        ],
    );
    let a: SparseMatrix = BlockCsr::from_csr(&a, [2, 3], 100).unwrap().into();
    let b0 = csr64(3, 5, &[(0, 0, 1.), (0, 4, 2.), (1, 3, -1.), (2, 1, 3.)]);
    let b1 = csr64(3, 5, &[(0, 2, -2.), (1, 0, 1.), (1, 4, 2.), (2, 3, 1.)]);
    let b2 = csr64(3, 5, &[(0, 0, 3.), (0, 1, -1.), (2, 4, 2.)]);
    let b: Vec<SparseMatrix> = vec![
        b0.into(),
        BlockCsr::from_csr(&b1, [2, 2], 100).unwrap().into(),
        b2.into(),
    ];
    let rhs = (0..3 * 7 * 4)
        .map(|i| (i % 11) as f64 - 5.)
        .collect::<Vec<_>>();
    let seed = (0..3 * 3 * 4)
        .map(|i| (i % 7) as f64 - 3.)
        .collect::<Vec<_>>();
    let a_dense = vec![dense(&a)];
    let b_dense = b.iter().map(dense).collect::<Vec<_>>();
    let mid = oracle(&a_dense, 5, 7, &rhs, 3, 4, 3);
    let expected = oracle(&b_dense, 3, 5, &mid, 3, 4, 3);
    let (b_grad, mid_grad) = reverse(&b_dense, [3, 5, 4], &mid, 3, 3, &seed);
    let (a_grad, rhs_grad) = reverse(&a_dense, [5, 7, 4], &rhs, 3, 3, &mid_grad);
    let plan = SparseGraphPlan::new(
        vec![
            SparseBatch::new([5, 7], DType::F64, vec![a.clone()]).unwrap(),
            SparseBatch::new([3, 5], DType::F64, b.clone()).unwrap(),
        ],
        vec![3, 7, 4],
        DType::F64,
        SparseBudget::default(),
    )
    .unwrap();
    let lhs = Tensor::from_f64(rhs.clone(), &[3, 7, 4]).unwrap();
    let dy = Tensor::from_f64(seed, &[3, 3, 4]).unwrap();
    assert_eq!(
        plan.execute(&lhs).unwrap().output.to_vec_f64().unwrap(),
        expected
    );
    let back = plan.execute_with_vjp(&lhs, &dy).unwrap();
    assert_eq!(back.output.to_vec_f64().unwrap(), expected);
    assert_eq!(back.input_gradient.to_vec_f64().unwrap(), rhs_grad);
    assert_eq!(back.executed_backward_layers, 2);
    let expected_a = pattern(&a)
        .into_iter()
        .map(|i| i.map(|i| a_grad[0][i]).unwrap_or(0.))
        .collect::<Vec<_>>();
    assert_eq!(
        back.layer_value_gradients[0][0].to_vec_f64().unwrap(),
        expected_a
    );
    let mut checks = expected.len() + rhs_grad.len() + expected_a.len();
    for (i, m) in b.iter().enumerate() {
        let oracle = pattern(m)
            .into_iter()
            .map(|id| id.map(|j| b_grad[i][j]).unwrap_or(0.))
            .collect::<Vec<_>>();
        assert_eq!(
            back.layer_value_gradients[1][i].to_vec_f64().unwrap(),
            oracle
        );
        checks += oracle.len();
    }
    println!("actual BSR/CSR graph chain shared sparse batch, exact independent dense forward/VJP {checks} scalars");
}
#[test]
fn native_f32_shared_rhs_and_bsr_padding_gradients() {
    // Two 3x5 blocks with non-divisible block shape; zero lanes inside block
    // structure remain differentiable even though padding remains zero.
    let mut values = vec![0f32; 12];
    values[0] = 2.;
    values[1] = 1.;
    values[6] = 3.;
    let b0: SparseMatrix = BlockCsr::from_f32([3, 5], [2, 3], vec![0, 1, 2], vec![0, 1], values)
        .unwrap()
        .into();
    let b1: SparseMatrix = csr32(3, 5, &[(0, 1, -1.), (1, 2, 2.), (2, 4, 3.)]).into();
    let w = vec![b0, b1];
    let wm = w.iter().map(dense).collect::<Vec<_>>();
    let rhs = (0..10).map(|i| i as f32 - 4.).collect::<Vec<_>>();
    let rhs64 = rhs.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
    let seed = vec![1.; 12];
    let expected = oracle(&wm, 3, 5, &rhs64, 1, 2, 2);
    let (dw, dx) = reverse(&wm, [3, 5, 2], &rhs64, 1, 2, &seed);
    let plan = SparseGraphPlan::new(
        vec![SparseBatch::new([3, 5], DType::F32, w.clone()).unwrap()],
        vec![5, 2],
        DType::F32,
        SparseBudget::default(),
    )
    .unwrap();
    let r = plan
        .execute_with_vjp(
            &Tensor::from_f32(rhs, &[5, 2]).unwrap(),
            &Tensor::from_f32(vec![1.; 12], &[2, 3, 2]).unwrap(),
        )
        .unwrap();
    assert_eq!(r.output.to_vec_f64().unwrap(), expected);
    assert_eq!(r.input_gradient.to_vec_f64().unwrap(), dx);
    for (i, m) in w.iter().enumerate() {
        let oracle = pattern(m)
            .into_iter()
            .map(|p| p.map(|x| dw[i][x]).unwrap_or(0.))
            .collect::<Vec<_>>();
        assert_eq!(r.layer_value_gradients[0][i].to_vec_f64().unwrap(), oracle);
    }
    assert!(r.layer_value_gradients[0][0]
        .to_vec_f32()
        .unwrap()
        .iter()
        .any(|&x| x != 0.));
    println!("actual F32 native batched mixed sparse weights and broadcast dense RHS, pattern and padding gradients exact");
}
#[test]
fn block_sparse_finite_difference_interior_zero_and_broadcast_rhs() {
    // Same BSR block is shared over two dense batches. All native stored
    // valid lanes (including a zero interior lane) receive derivatives.
    let values = [0.25, -0.5, 0., 1.25, 0., 0.];
    // shape 2x2 with 2x3 block -> lane2, lane5 padding zero; lane4 valid zero.
    let vals = vec![values[0], values[1], 0., values[3], values[4], 0.];
    let rhs = vec![0.1, -0.3, 0.7, 0.2, -0.25, 0.9, 0.3, 0.125];
    let seed = vec![0.4, -0.2, 0.8, 0.1, -0.2, 0.6, 0.5, 0.3];
    let make = |v: Vec<f64>| {
        let matrix = BlockCsr::from_f64([2, 2], [2, 3], vec![0, 1], vec![0], v).unwrap();
        SparseGraphPlan::new(
            vec![SparseBatch::new([2, 2], DType::F64, vec![matrix.into()]).unwrap()],
            vec![2, 2, 2],
            DType::F64,
            SparseBudget::default(),
        )
        .unwrap()
    };
    let p = make(vals.clone());
    let r = p
        .execute_with_vjp(
            &Tensor::from_f64(rhs.clone(), &[2, 2, 2]).unwrap(),
            &Tensor::from_f64(seed.clone(), &[2, 2, 2]).unwrap(),
        )
        .unwrap();
    let weight_grad = r.layer_value_gradients[0][0].to_vec_f64().unwrap();
    let rhs_grad = r.input_gradient.to_vec_f64().unwrap();
    let loss = |v: Vec<f64>, x: Vec<f64>| {
        make(v)
            .execute(&Tensor::from_f64(x, &[2, 2, 2]).unwrap())
            .unwrap()
            .output
            .to_vec_f64()
            .unwrap()
            .iter()
            .zip(&seed)
            .map(|(x, y)| x * y)
            .sum::<f64>()
    };
    let eps = 1e-6;
    let mut max = 0f64;
    let mut checks = 0;
    for i in [0, 1, 3, 4] {
        let mut p = vals.clone();
        let mut m = vals.clone();
        p[i] += eps;
        m[i] -= eps;
        let fd = (loss(p, rhs.clone()) - loss(m, rhs.clone())) / (2. * eps);
        max = max.max((fd - weight_grad[i]).abs());
        assert!((fd - weight_grad[i]).abs() < 1e-9);
        checks += 1;
    }
    for i in 0..rhs.len() {
        let mut p = rhs.clone();
        let mut m = rhs.clone();
        p[i] += eps;
        m[i] -= eps;
        let fd = (loss(vals.clone(), p) - loss(vals.clone(), m)) / (2. * eps);
        max = max.max((fd - rhs_grad[i]).abs());
        assert!((fd - rhs_grad[i]).abs() < 1e-9);
        checks += 1;
    }
    assert_eq!(weight_grad[2], 0.);
    assert_eq!(weight_grad[5], 0.);
    assert_ne!(weight_grad[4], 0.);
    println!("native block gradients independent central finite differences {checks} values max={max:.6e}");
}
#[test]
fn sparse_structure_zero_axis_budget_and_actual_storage() {
    assert!(BlockCsr::from_f32([1, 2], [2, 2], vec![0, 1], vec![0], vec![1., 1., 0., 2.]).is_err());
    assert!(BlockCsr::from_f32([2, 4], [2, 2], vec![0, 2], vec![1, 1], vec![0.; 8]).is_err());
    assert!(BlockCsr::from_f64([2, 3], [0, 3], vec![0], vec![], vec![]).is_err());
    let a = csr64(2048, 2048, &[(0, 0, 2.), (2047, 2047, 3.)]);
    assert!(BlockCsr::from_csr(&a, [4, 4], 16).is_err());
    let b = BlockCsr::from_csr(&a, [4, 4], 32).unwrap();
    let storage = b.storage_report().unwrap();
    assert_eq!(storage.stored_blocks, 2);
    assert_eq!(storage.stored_lanes, 32);
    assert!(storage.sparse_bytes < storage.equivalent_dense_bytes / 1000);
    let layer = SparseBatch::new([2048, 2048], DType::F64, vec![b.into()]).unwrap();
    let plan = SparseGraphPlan::new(
        vec![layer.clone()],
        vec![2048, 2],
        DType::F64,
        SparseBudget::default(),
    )
    .unwrap();
    let report = plan
        .execute(&Tensor::from_f64(vec![1.; 4096], &[2048, 2]).unwrap())
        .unwrap();
    let data = report.output.to_vec_f64().unwrap();
    assert_eq!(&data[..2], [2., 2.]);
    assert_eq!(&data[data.len() - 2..], [3., 3.]);
    assert!(data[2..data.len() - 2].iter().all(|&x| x == 0.));
    assert!(report.stats.forward_logical_byte_bound < storage.equivalent_dense_bytes);
    println!("actual sparse storage {} native logical bytes, equivalent dense weight {}, conservative forward bound {}",storage.sparse_bytes,storage.equivalent_dense_bytes,report.stats.forward_logical_byte_bound);
    let budget = SparseBudget {
        max_scalar_work: 1,
        ..Default::default()
    };
    assert!(SparseGraphPlan::new(vec![layer.clone()], vec![2048, 2], DType::F64, budget).is_err());
    let small = SparseBudget {
        max_resident_logical_bytes: 1,
        ..Default::default()
    };
    assert!(SparseGraphPlan::new(vec![layer], vec![2048, 2], DType::F64, small).is_err());
    let empty = SparseBatch::new([2, 3], DType::F64, vec![]).unwrap();
    let plan =
        SparseGraphPlan::new(vec![empty], vec![3, 2], DType::F64, SparseBudget::default()).unwrap();
    let r = plan
        .execute_with_vjp(
            &Tensor::from_f64(vec![1.; 6], &[3, 2]).unwrap(),
            &Tensor::from_f64(vec![], &[0, 2, 2]).unwrap(),
        )
        .unwrap();
    assert_eq!(r.output.shape(), [0, 2, 2]);
    assert_eq!(r.input_gradient.to_vec_f64().unwrap(), vec![0.; 6]);
    assert!(r.layer_value_gradients[0].is_empty());
    let a = csr64(1, 2, &[]);
    let plan = SparseGraphPlan::new(
        vec![SparseBatch::new([1, 2], DType::F64, vec![a.into()]).unwrap()],
        vec![2, 1],
        DType::F64,
        SparseBudget::default(),
    )
    .unwrap();
    assert!(plan
        .execute(&Tensor::from_f64(vec![1., f64::INFINITY], &[2, 1]).unwrap())
        .is_err());
}
