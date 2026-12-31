use aixr_core::ops;
use aixr_sparse::{Axis, Coo, Csr, DType, Reduction, Tensor};
fn eq(t: &Tensor, want: &[f64]) {
    let got = t.to_vec_f64().unwrap();
    assert_eq!(got.len(), want.len());
    for (&a, &b) in got.iter().zip(want) {
        assert!((a == b) || (a.is_nan() && b.is_nan()), "{a} != {b}");
    }
}
fn oracle(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    (0..m * n)
        .map(|i| {
            let r = i / n;
            let c = i % n;
            (0..k).map(|j| a[r * k + j] * b[j * n + c]).sum()
        })
        .collect()
}
#[test]
fn coo_sort_coalesce_order_zero() {
    let coo = Coo::from_f32(
        3,
        5,
        &[2, 0, 0, 1, 0, 1, 2, 2],
        &[4, 3, 3, 0, 3, 0, 0, 4],
        &[7., 1e20, 1., 2., -1e20, -2., -3., 1.],
    )
    .unwrap();
    assert_eq!(coo.row_indices(), &[2, 2]);
    assert_eq!(coo.col_indices(), &[0, 4]);
    assert_eq!(coo.values_f32().unwrap(), &[-3., 8.]);
    let csr = coo.clone().into_csr().unwrap();
    assert_eq!(csr.row_ptr(), &[0, 0, 0, 2]);
    assert_eq!(csr.to_coo().unwrap(), coo);
    assert_eq!(csr.get_f64(0, 3).unwrap().to_bits(), 0);
    assert_eq!(csr.get_f64(2, 4).unwrap(), 8.);
}
#[test]
fn coo_double_precision_order() {
    let c = Coo::from_f64(1, 1, &[0; 3], &[0; 3], &[1e16, -1e16, 1.]).unwrap();
    assert_eq!(c.values_f64().unwrap(), &[1.]);
    let c = Coo::from_f64(1, 1, &[0; 3], &[0; 3], &[1e16, 1., -1e16]).unwrap();
    assert_eq!(c.nnz(), 0);
}
#[test]
fn malformed_coo() {
    assert!(Coo::from_f64(1, 2, &[0], &[0, 1], &[1.]).is_err());
    assert!(Coo::from_f64(1, 2, &[1], &[0], &[1.]).is_err());
    assert!(Coo::from_f64(1, 2, &[0], &[2], &[1.]).is_err());
    assert!(Coo::from_f32(1, 2, &[0], &[0], &[f32::NAN]).is_err());
    assert!(Coo::from_f32(1, 2, &[0, 0], &[0, 0], &[f32::MAX, f32::MAX]).is_err());
    assert!(Coo::from_f64(usize::MAX, 2, &[], &[], &[]).is_err());
    assert!(Coo::from_f64(usize::MAX, 0, &[], &[], &[])
        .unwrap()
        .into_csr()
        .is_err());
}
#[test]
fn malformed_csr() {
    let invalid = [
        (vec![], vec![0], vec![1.]),
        (vec![1, 1, 1], vec![0], vec![1.]),
        (vec![0, 2, 1], vec![0], vec![1.]),
        (vec![0, 1, 2], vec![0], vec![1.]),
        (vec![0, 0, 1], vec![2], vec![1.]),
        (vec![0, 2, 2], vec![1, 0], vec![1., 2.]),
        (vec![0, 2, 2], vec![1, 1], vec![1., 2.]),
        (vec![0, 0, 1], vec![0], vec![-0.]),
        (vec![0, 0, 1], vec![0], vec![f64::INFINITY]),
        (vec![0, 0, 1], vec![], vec![1.]),
    ];
    for (p, c, v) in invalid {
        assert!(Csr::from_f64(2, 2, p, c, v).is_err());
    }
    assert!(Csr::from_f32(usize::MAX, 0, vec![0], vec![], vec![]).is_err());
}
#[test]
fn dense_view_and_transpose() {
    let t = Tensor::from_f64(vec![1., 0., -2., 0., 0., 3.], &[2, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let a = Csr::from_dense(&t).unwrap();
    assert_eq!(a.shape(), [3, 2]);
    assert_eq!(a.row_ptr(), &[0, 1, 1, 3]);
    assert_eq!(a.col_indices(), &[0, 0, 1]);
    eq(&a.to_dense().unwrap(), &[1., 0., 0., 0., -2., 3.]);
    eq(
        &a.transpose().unwrap().to_dense().unwrap(),
        &[1., 0., -2., 0., 0., 3.],
    );
    assert_eq!(a.transpose().unwrap().transpose().unwrap(), a);
    assert!(a.get_f64(3, 0).is_err());
    assert!(a.get_f64(0, 2).is_err());
}
#[test]
fn storage_metadata_included() {
    let a = Csr::from_f32(3, 5, vec![0, 2, 2, 3], vec![0, 4, 2], vec![1., 2., 3.]).unwrap();
    let r = a.storage_report().unwrap();
    let word = std::mem::size_of::<usize>();
    assert_eq!(
        (
            r.elements,
            r.nonzeros,
            r.dense_bytes,
            r.values_bytes,
            r.index_bytes,
            r.total_bytes
        ),
        (15, 3, 60, 12, 7 * word, 12 + 7 * word)
    );
    assert_eq!(r.density, 0.2);
    assert_eq!(
        a.to_coo().unwrap().storage_report().unwrap().index_bytes,
        6 * word
    );
    assert_eq!(
        Coo::from_f64(0, 0, &[], &[], &[])
            .unwrap()
            .storage_report()
            .unwrap()
            .density,
        0.
    );
    assert!(Coo::from_f64(1, usize::MAX, &[], &[], &[])
        .unwrap()
        .storage_report()
        .is_err());
}
#[test]
fn matmul_vector_view_mixed() {
    let a = Csr::from_f32(3, 3, vec![0, 1, 3, 3], vec![2, 0, 1], vec![-2., 3., 1.]).unwrap();
    let v = Tensor::from_f64(vec![5., 0., 7., 0., 11., 0.], &[6])
        .unwrap()
        .slice(0, 0, 6, 2)
        .unwrap();
    let result = a.matmul(&v).unwrap();
    assert_eq!(result.dtype(), DType::F64);
    assert_eq!(result.shape(), &[3]);
    eq(&result, &[-22., 22., 0.]);
    let b = Tensor::from_f32(vec![1., 2., 3., 4., 5., 6.], &[2, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let result = a.matmul(&b).unwrap();
    assert_eq!(result.dtype(), DType::F32);
    eq(&result, &[-6., -12., 5., 17., 0., 0.]);
}
#[test]
fn cancellation_sparse_product() {
    let a = Csr::from_f64(2, 3, vec![0, 2, 3], vec![0, 1, 2], vec![1., 1., 3.]).unwrap();
    let b = Csr::from_f32(
        3,
        3,
        vec![0, 1, 2, 4],
        vec![0, 0, 0, 2],
        vec![4., -4., 1., 2.],
    )
    .unwrap();
    let c = a.matmul_sparse(&b).unwrap();
    assert_eq!(c.row_ptr(), &[0, 0, 2]);
    assert_eq!(c.col_indices(), &[0, 2]);
    assert_eq!(c.values_f64().unwrap(), &[3., 6.]);
}
#[test]
fn wide_sparse_product_no_dense_intermediate() {
    let a = Csr::from_f64(2, 3, vec![0, 1, 2], vec![0, 2], vec![2., 3.]).unwrap();
    let b = Csr::from_f64(
        3,
        1_000_000_000,
        vec![0, 1, 1, 2],
        vec![999_999_999, 5],
        vec![4., 5.],
    )
    .unwrap();
    let c = a.matmul_sparse(&b).unwrap();
    assert_eq!(c.shape(), [2, 1_000_000_000]);
    assert_eq!(c.nnz(), 2);
    assert_eq!(c.get_f64(0, 999_999_999).unwrap(), 8.);
    assert_eq!(c.get_f64(1, 5).unwrap(), 15.);
}
#[test]
fn overflow_nonfinite_rejected() {
    let a = Csr::from_f64(1, 2, vec![0, 1], vec![0], vec![f64::MAX]).unwrap();
    assert!(a
        .matmul(&Tensor::from_f64(vec![1., f64::NAN], &[2]).unwrap())
        .is_err());
    assert!(a
        .matmul(&Tensor::from_f64(vec![2., 0.], &[2]).unwrap())
        .is_err());
    assert!(a
        .matmul_sparse(&Csr::from_f64(2, 1, vec![0, 1, 1], vec![0], vec![2.]).unwrap())
        .is_err());
    let a = Csr::from_f32(1, 2, vec![0, 2], vec![0, 1], vec![f32::MAX, f32::MAX]).unwrap();
    assert!(a.matmul(&Tensor::ones(&[2], DType::F32).unwrap()).is_err());
    assert!(a.reduce(Axis::All, Reduction::Sum).is_err());
    assert!(Csr::from_dense(&Tensor::from_f64(vec![f64::NEG_INFINITY], &[1, 1]).unwrap()).is_err());
    assert!(a
        .matmul(&Tensor::ones(&[2, 1, 1], DType::F32).unwrap())
        .is_err());
    assert!(a.matmul(&Tensor::ones(&[3], DType::F32).unwrap()).is_err());
}
#[test]
fn zero_dimensions() {
    for (rows, cols) in [(0, 0), (0, 5), (3, 0)] {
        let a = Csr::from_dense(&Tensor::zeros(&[rows, cols], DType::F32).unwrap()).unwrap();
        assert_eq!(a.nnz(), 0);
        assert_eq!(a.transpose().unwrap().shape(), [cols, rows]);
        let d = a
            .matmul(&Tensor::zeros(&[cols, 7], DType::F64).unwrap())
            .unwrap();
        assert_eq!(d.shape(), &[rows, 7]);
        eq(&d, &vec![0.; rows * 7]);
        let b = Csr::from_dense(&Tensor::zeros(&[cols, 7], DType::F64).unwrap()).unwrap();
        assert_eq!(a.matmul_sparse(&b).unwrap().shape(), [rows, 7]);
        eq(&a.reduce(Axis::All, Reduction::Sum).unwrap(), &[0.]);
        eq(&a.reduce(Axis::All, Reduction::Mean).unwrap(), &[f64::NAN]);
        assert!(a.reduce(Axis::All, Reduction::Max).is_err());
        if cols == 0 && rows > 0 {
            eq(
                &a.reduce(Axis::Columns, Reduction::Mean).unwrap(),
                &vec![f64::NAN; rows],
            );
        }
    }
}
#[test]
fn extrema_implicit_vs_full() {
    let a = Csr::from_f64(
        3,
        3,
        vec![0, 3, 4, 4],
        vec![0, 1, 2, 1],
        vec![1., 2., 3., -4.],
    )
    .unwrap();
    eq(
        &a.reduce(Axis::Columns, Reduction::Min).unwrap(),
        &[1., -4., 0.],
    );
    eq(
        &a.reduce(Axis::Columns, Reduction::Max).unwrap(),
        &[3., 0., 0.],
    );
    eq(
        &a.reduce(Axis::Rows, Reduction::Min).unwrap(),
        &[0., -4., 0.],
    );
    eq(
        &a.reduce(Axis::Rows, Reduction::Max).unwrap(),
        &[1., 2., 3.],
    );
    eq(&a.reduce(Axis::All, Reduction::Mean).unwrap(), &[2. / 9.]);
    eq(
        &a.reduce(Axis::Rows, Reduction::Sum).unwrap(),
        &[1., -2., 3.],
    );
    let b = Csr::from_f64(1, 3, vec![0, 3], vec![0, 1, 2], vec![-2., -3., -4.]).unwrap();
    eq(&b.reduce(Axis::All, Reduction::Max).unwrap(), &[-2.]);
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 32
    }
    fn sparse(&mut self, len: usize) -> Vec<f64> {
        (0..len)
            .map(|_| {
                if self.next() % 5 == 0 {
                    ((self.next() % 129) as f64 - 64.) / 16.
                } else {
                    0.
                }
            })
            .collect()
    }
}
#[test]
fn deterministic_random_differential() {
    let mut rng = Rng(0x23deed);
    for m in 0..11 {
        for k in 0..13 {
            let n = (m * 7 + k * 3) % 17;
            let a = rng.sparse(m * k);
            let b = rng.sparse(k * n);
            let ta = Tensor::from_f64(a.clone(), &[m, k]).unwrap();
            let tb = Tensor::from_f64(b.clone(), &[k, n]).unwrap();
            let ca = Csr::from_dense(&ta).unwrap();
            let cb = Csr::from_dense(&tb).unwrap();
            let expected = oracle(&a, &b, m, k, n);
            eq(&ca.matmul(&tb).unwrap(), &expected);
            eq(
                &ca.matmul_sparse(&cb).unwrap().to_dense().unwrap(),
                &expected,
            );
            eq(&ops::matmul(&ta, &tb).unwrap(), &expected);
            assert_eq!(ca, ca.transpose().unwrap().transpose().unwrap());
            let fa = Tensor::from_f32(a.iter().map(|&x| x as f32).collect(), &[m, k]).unwrap();
            let fb = Tensor::from_f32(b.iter().map(|&x| x as f32).collect(), &[k, n]).unwrap();
            let ca = Csr::from_dense(&fa).unwrap();
            let cb = Csr::from_dense(&fb).unwrap();
            eq(&ca.matmul(&fb).unwrap(), &expected);
            eq(
                &ca.matmul_sparse(&cb).unwrap().to_dense().unwrap(),
                &expected,
            );
        }
    }
}

#[test]
fn fractional_f32_against_independent_f64() {
    let (m, k, n) = (19, 33, 15);
    let mut rng = Rng(0xfaa331);
    let a: Vec<f32> = rng
        .sparse(m * k)
        .iter()
        .map(|&x| (x / 13.) as f32)
        .collect();
    let b: Vec<f32> = rng
        .sparse(k * n)
        .iter()
        .map(|&x| (x / 17.) as f32)
        .collect();
    let ta = Tensor::from_f32(a.clone(), &[m, k]).unwrap();
    let tb = Tensor::from_f32(b.clone(), &[k, n]).unwrap();
    let ca = Csr::from_dense(&ta).unwrap();
    let cb = Csr::from_dense(&tb).unwrap();
    let af: Vec<_> = a.iter().map(|&x| x as f64).collect();
    let bf: Vec<_> = b.iter().map(|&x| x as f64).collect();
    let expected = oracle(&af, &bf, m, k, n);
    for result in [
        ca.matmul(&tb).unwrap(),
        ca.matmul_sparse(&cb).unwrap().to_dense().unwrap(),
    ] {
        let got = result.to_vec_f64().unwrap();
        for (i, (&x, &y)) in got.iter().zip(&expected).enumerate() {
            let scale: f64 = (0..k)
                .map(|j| (af[(i / n) * k + j] * bf[j * n + i % n]).abs())
                .sum();
            assert!((x - y).abs() <= 2.0 * (k as f64) * f32::EPSILON as f64 * scale);
        }
    }
}

#[test]
fn random_coordinate_input_and_reductions() {
    let (m, n) = (17, 23);
    let mut rng = Rng(9213);
    let mut ri = Vec::new();
    let mut ci = Vec::new();
    let mut values = Vec::new();
    let mut dense = vec![0.; m * n];
    for _ in 0..500 {
        let r = rng.next() as usize % m;
        let c = rng.next() as usize % n;
        let v = (rng.next() % 65) as f64 - 32.;
        ri.push(r);
        ci.push(c);
        values.push(v);
        dense[r * n + c] += v;
    }
    let csr = Coo::from_f64(m, n, &ri, &ci, &values)
        .unwrap()
        .into_csr()
        .unwrap();
    eq(&csr.to_dense().unwrap(), &dense);
    for (axis, lanes, inner) in [
        (Axis::Rows, n, m),
        (Axis::Columns, m, n),
        (Axis::All, 1, m * n),
    ] {
        for op in [
            Reduction::Sum,
            Reduction::Mean,
            Reduction::Min,
            Reduction::Max,
        ] {
            let want: Vec<_> = (0..lanes)
                .map(|l| {
                    let lane: Vec<_> = (0..inner)
                        .map(|i| match axis {
                            Axis::Rows => dense[i * n + l],
                            Axis::Columns => dense[l * n + i],
                            Axis::All => dense[i],
                        })
                        .collect();
                    match op {
                        Reduction::Sum => lane.iter().sum(),
                        Reduction::Mean => lane.iter().sum::<f64>() / inner as f64,
                        Reduction::Min => lane.into_iter().fold(f64::INFINITY, f64::min),
                        Reduction::Max => lane.into_iter().fold(f64::NEG_INFINITY, f64::max),
                    }
                })
                .collect();
            eq(&csr.reduce(axis, op).unwrap(), &want);
        }
    }
}
