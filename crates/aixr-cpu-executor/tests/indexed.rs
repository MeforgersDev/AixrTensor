use aixr_core::{DType, Tensor};
use aixr_cpu_executor::*;

fn worker() -> CpuPool {
    CpuPool::new(PoolConfig {
        workers: 3,
        queue_capacity: 2,
    })
    .unwrap()
}
#[test]
fn native_worker_matmul_logical_views_and_vectors() {
    let p = worker();
    let c = CancellationToken::new();
    for dtype in [DType::F32, DType::F64] {
        let a = Tensor::from_f64((0..24).map(|i| i as f64 / 4. - 2.).collect(), &[2, 4, 3])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let b = Tensor::from_f64((0..8).map(|i| i as f64 / 2. - 1.).collect(), &[2, 4])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let av = a.to_vec_f64().unwrap();
        let bv = b.to_vec_f64().unwrap();
        let mut expected = Vec::new();
        for batch in 0..2 {
            for row in 0..3 {
                for col in 0..2 {
                    let mut sum64 = 0.;
                    let mut sum32 = 0_f32;
                    for k in 0..4 {
                        let x = av[(batch * 3 + row) * 4 + k];
                        let y = bv[k * 2 + col];
                        sum64 += x * y;
                        sum32 += x as f32 * y as f32;
                    }
                    expected.push(if dtype == DType::F32 {
                        f64::from(sum32)
                    } else {
                        sum64
                    });
                }
            }
        }
        let actual = matmul(&p, &a, &b, 2, &c).unwrap();
        assert_eq!(actual.shape(), &[2, 3, 2]);
        assert_eq!(actual.to_vec_f64().unwrap(), expected);
        let v = Tensor::from_f32(vec![1., 2., 3., 4.], &[4])
            .unwrap()
            .cast(dtype)
            .unwrap();
        let actual = matmul(&p, &v, &v, 3, &c).unwrap();
        assert_eq!(actual.shape(), &[]);
        assert_eq!(actual.to_vec_f64().unwrap(), [30.]);
        let result = matmul(&p, &a, &v, 2, &c).unwrap();
        assert_eq!(result.shape(), &[2, 3]);
        assert_eq!(
            result.to_vec_f64().unwrap(),
            av.as_chunks::<4>()
                .0
                .iter()
                .map(|r| r
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| x * (i + 1) as f64)
                    .sum::<f64>())
                .collect::<Vec<_>>()
        );
    }
}
#[test]
fn native_multi_axis_noncontiguous_order_and_special_values() {
    let p = worker();
    let c = CancellationToken::new();
    for dtype in [DType::F32, DType::F64] {
        let input = Tensor::from_f64(vec![1e8, 1., -1e8, 2., -1e8, 1., 1e8, 3.], &[2, 2, 2])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .transpose(0, 2)
            .unwrap();
        let v = input.to_vec_f64().unwrap();
        for (kind, core) in [
            (
                Reduction::Sum,
                aixr_core::ops::sum as fn(&Tensor, &[usize], bool) -> _,
            ),
            (Reduction::Mean, aixr_core::ops::mean),
            (Reduction::Max, aixr_core::ops::max),
            (Reduction::Min, aixr_core::ops::min),
            (Reduction::LogSumExp, aixr_core::ops::logsumexp),
        ] {
            for keep in [false, true] {
                let y = reduce(&p, &input, &[2, 0], keep, kind, 1, &c).unwrap();
                let z = core(&input, &[0, 2], keep).unwrap();
                assert_eq!(y.shape(), z.shape());
                for (a, b) in y.to_vec_f64().unwrap().iter().zip(z.to_vec_f64().unwrap()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                if kind == Reduction::Sum {
                    let expected = (0..2)
                        .map(|mid| {
                            let indices = [mid * 2, mid * 2 + 1, 4 + mid * 2, 5 + mid * 2];
                            if dtype == DType::F32 {
                                f64::from(indices.iter().fold(0_f32, |acc, &i| acc + v[i] as f32))
                            } else {
                                indices.iter().fold(0., |acc, &i| acc + v[i])
                            }
                        })
                        .collect::<Vec<_>>();
                    assert_eq!(y.to_vec_f64().unwrap(), expected);
                }
            }
        }
        let special = Tensor::from_f64(
            vec![-0., 0., f64::NEG_INFINITY, f64::INFINITY, f64::NAN, 1.],
            &[3, 2],
        )
        .unwrap()
        .cast(dtype)
        .unwrap();
        let min = reduce(&p, &special, &[1], false, Reduction::Min, 1, &c)
            .unwrap()
            .to_vec_f64()
            .unwrap();
        let max = reduce(&p, &special, &[1], false, Reduction::Max, 1, &c)
            .unwrap()
            .to_vec_f64()
            .unwrap();
        assert!(min[0].is_sign_negative());
        assert!(!max[0].is_sign_negative());
        assert_eq!(min[1], f64::NEG_INFINITY);
        assert_eq!(max[1], f64::INFINITY);
        assert!(min[2].is_nan() && max[2].is_nan());
        let identity = reduce(&p, &special, &[], false, Reduction::Sum, 2, &c)
            .unwrap()
            .to_vec_f64()
            .unwrap();
        assert!(identity[0].is_sign_negative());
        assert!(identity[4].is_nan());
    }
}
#[test]
fn checked_layout_and_empty_admission() {
    let p = worker();
    let c = CancellationToken::new();
    assert!(MatmulLayout::new(&[], &[2]).is_err());
    assert!(MatmulLayout::new(&[2, 3, 4], &[5, 4, 2]).is_err());
    assert!(MatmulLayout::new(&[usize::MAX, 1], &[1, 2]).is_err());
    assert!(MatmulLayout::new(&[1, usize::MAX], &[usize::MAX, 2]).is_err());
    assert!(ReductionLayout::new(&[usize::MAX, 2], &[1], false, Reduction::Sum).is_err());
    assert!(ReductionLayout::new(&[2, 3], &[2], false, Reduction::Sum).is_err());
    assert!(ReductionLayout::new(&[2, 3], &[1, 1], false, Reduction::Sum).is_err());
    let empty = Tensor::zeros(&[2, 0, 3], DType::F64).unwrap();
    assert_eq!(
        reduce(&p, &empty, &[1], false, Reduction::Sum, 1, &c)
            .unwrap()
            .to_vec_f64()
            .unwrap(),
        [0.; 6]
    );
    assert!(reduce(&p, &empty, &[1], false, Reduction::Mean, 1, &c)
        .unwrap()
        .to_vec_f64()
        .unwrap()
        .iter()
        .all(|x| x.is_nan()));
    assert_eq!(
        reduce(&p, &empty, &[1], false, Reduction::LogSumExp, 1, &c)
            .unwrap()
            .to_vec_f64()
            .unwrap(),
        [f64::NEG_INFINITY; 6]
    );
    assert!(reduce(&p, &empty, &[1], false, Reduction::Max, 1, &c).is_err());
    assert_eq!(
        reduce(&p, &empty, &[2], false, Reduction::Max, 1, &c)
            .unwrap()
            .shape(),
        &[2, 0]
    );
    c.cancel();
    assert_eq!(
        reduce(&p, &empty, &[1], false, Reduction::Sum, 1, &c).unwrap_err(),
        ExecutorError::Cancelled
    );
}
