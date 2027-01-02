use aixr_core::{ops::*, DType, Tensor};
fn t(v: &[f64], s: &[usize]) -> Tensor {
    Tensor::from_f64(v.to_vec(), s).unwrap()
}
#[test]
fn indices_sort_ties_nan_and_view() {
    let a = t(&[3., 3., f64::NAN, 1., -0., 0., 1., f64::INFINITY], &[2, 4]);
    assert_eq!(argmax(&a, 1, false).unwrap().indices, vec![2, 3]);
    assert_eq!(argmin(&a, 1, true).unwrap().indices, vec![2, 0]);
    assert_eq!(argmin(&a, 1, true).unwrap().shape, vec![2, 1]);
    let asc = sort(&a, 1, false).unwrap();
    assert_eq!(asc.indices.indices, vec![3, 0, 1, 2, 0, 1, 2, 3]);
    let desc = topk(&a, 1, 2, true).unwrap();
    assert_eq!(desc.indices.indices, vec![0, 1, 3, 2]);
    assert_eq!(desc.values.shape(), &[2, 2]);
    let b = t(&[1., 5., 3., 9., 8., 2.], &[2, 3])
        .transpose(0, 1)
        .unwrap();
    assert_eq!(argmax(&b, 0, false).unwrap().indices, vec![1, 0]);
    assert_eq!(
        sort(&b, 0, true).unwrap().values.to_vec_f64().unwrap(),
        vec![5., 9., 3., 8., 1., 2.]
    );
    let z = Tensor::zeros(&[2, 0], DType::F64).unwrap();
    assert!(argmax(&z, 1, false).is_err());
    assert_eq!(topk(&z, 1, 0, true).unwrap().values.shape(), &[2, 0]);
    assert!(topk(&z, 1, 1, true).is_err());
    assert_eq!(argmax(&z, 0, false).unwrap().indices.len(), 0);
}
#[test]
fn variance_oracle_and_extreme_scale() {
    for dtype in [DType::F32, DType::F64] {
        let x = t(
            &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
            &[2, 3, 2],
        )
        .cast(dtype)
        .unwrap();
        for correction in [0, 1, 2] {
            let got = variance(&x, &[0, 2], true, correction).unwrap();
            assert_eq!(got.shape(), &[1, 3, 1]);
            let v = got.to_vec_f64().unwrap();
            for (j, &actual) in v.iter().enumerate() {
                let row = [
                    (2 * j + 1) as f64,
                    (2 * j + 2) as f64,
                    (2 * j + 7) as f64,
                    (2 * j + 8) as f64,
                ];
                let m = row.iter().sum::<f64>() / 4.;
                let expected =
                    row.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (4 - correction) as f64;
                assert!((actual - expected).abs() < 1e-5);
            }
        }
        assert!(variance(&x, &[1, 1], false, 0).is_err());
    }
    let x = t(&[f64::MAX, -f64::MAX], &[2]);
    assert!(variance(&x, &[0], false, 0).unwrap().to_vec_f64().unwrap()[0].is_infinite());
    assert_eq!(
        stddev(&x, &[0], false, 0).unwrap().to_vec_f64().unwrap()[0],
        f64::MAX
    );
    let x = t(&[3., 3., f64::NAN, 1.], &[2, 2]);
    let out = variance(&x, &[1], false, 0).unwrap().to_vec_f64().unwrap();
    assert_eq!(out[0], 0.);
    assert!(out[1].is_nan());
    let z = Tensor::zeros(&[2, 0], DType::F64).unwrap();
    assert!(stddev(&z, &[1], false, 1)
        .unwrap()
        .to_vec_f64()
        .unwrap()
        .iter()
        .all(|v| v.is_nan()));
}
#[test]
fn select_updates_and_seed() {
    let a = t(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let b = t(&[f64::NAN, 9., 8.], &[3]).cast(DType::F32).unwrap();
    assert_eq!(
        where_select(&[true, false], &[2, 1], &a, &b)
            .unwrap()
            .to_vec_f64()
            .unwrap()[..3],
        [1., 2., 3.]
    );
    let selected = where_select(&[true, false], &[2, 1], &a, &b)
        .unwrap()
        .to_vec_f64()
        .unwrap();
    assert!(selected[3].is_nan());
    assert_eq!(selected[4..], [9., 8.]);
    assert!(where_select(&[true], &[2, 1], &a, &b).is_err());
    let updated = index_update(
        &a,
        1,
        &[2, 0, 2],
        &t(&[10., 11., 12., 13., 14., 15.], &[2, 3]),
    )
    .unwrap();
    assert_eq!(
        updated.to_vec_f64().unwrap(),
        vec![11., 2., 12., 14., 5., 15.]
    );
    assert_eq!(a.to_vec_f64().unwrap(), vec![1., 2., 3., 4., 5., 6.]);
    assert_eq!(
        slice_update(&a, 1, 1, &t(&[17., 18.], &[2, 1]))
            .unwrap()
            .to_vec_f64()
            .unwrap(),
        vec![1., 17., 3., 4., 18., 6.]
    );
    assert!(slice_update(&a, 1, usize::MAX, &t(&[17., 18.], &[2, 1])).is_err());
    assert!(index_update(&a, 1, &[usize::MAX], &t(&[17., 18.], &[2, 1])).is_err());
    for dt in [DType::F32, DType::F64] {
        let first = random_uniform(&[10000], dt, 42)
            .unwrap()
            .to_vec_f64()
            .unwrap();
        assert_eq!(
            first,
            random_uniform(&[10000], dt, 42)
                .unwrap()
                .to_vec_f64()
                .unwrap()
        );
        assert_ne!(
            first,
            random_uniform(&[10000], dt, 43)
                .unwrap()
                .to_vec_f64()
                .unwrap()
        );
        assert!(first.iter().all(|v| (0.0..1.0).contains(v)));
        assert!((first.iter().sum::<f64>() / 10000. - 0.5).abs() < 0.02);
    }
}
