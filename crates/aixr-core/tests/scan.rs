use aixr_core::{ops, Tensor};
#[test]
fn prefix_sums_use_logical_view_and_native_precision() {
    let a = Tensor::from_f32(vec![1., 2., 3., 4., 5., 6.], &[2, 3])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    assert_eq!(
        ops::cumulative_sum(&a, 0, false, false)
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![1., 4., 3., 9., 6., 15.]
    );
    assert_eq!(
        ops::cumulative_sum(&a, 0, true, true)
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![5., 11., 3., 6., 0., 0.]
    );
    assert!(ops::cumulative_sum(&a, 2, false, false).is_err());
    let empty = Tensor::from_f64(vec![], &[3, 0, 2]).unwrap();
    assert_eq!(
        ops::cumulative_sum(&empty, 1, false, false)
            .unwrap()
            .shape(),
        &[3, 0, 2]
    );
    assert!(
        ops::scan_add_in_place(&mut [1_i32, 2], &[3], 0, false, false, 0, |a, b| Ok(a + b))
            .is_err()
    );
}
#[test]
fn triangle_retains_raw_float_lanes() {
    let a = Tensor::from_f32(vec![f32::from_bits(0x7fc12345), -0., 4., 6.], &[2, 2]).unwrap();
    let v = ops::triangular(&a, 0, true).unwrap().to_vec_f32().unwrap();
    assert_eq!(
        v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        vec![0x7fc12345, 0x80000000, 0, 6f32.to_bits()]
    );
    let a = Tensor::from_f64(vec![1., 2., 3., 4., 5., 6.], &[3, 2]).unwrap();
    assert_eq!(
        ops::triangular(&a, i64::MIN, true)
            .unwrap()
            .to_vec_f64()
            .unwrap(),
        vec![1., 2., 3., 4., 5., 6.]
    );
    assert_eq!(
        ops::triangular(&a, i64::MAX, true)
            .unwrap()
            .to_vec_f64()
            .unwrap(),
        vec![0.; 6]
    );
}

#[test]
fn bounded_one_hot_payload_and_geometry() {
    let indices = [-3, -1, 0, 2, 3, i64::MIN];
    let payload = Tensor::from_f32(vec![f32::from_bits(0x7fc12345), -0.0], &[2]).unwrap();
    for axis in 0..=2 {
        let result = ops::one_hot(&indices, &[2, 3], 3, axis, &payload, 18).unwrap();
        let mut shape = vec![2, 3];
        shape.insert(axis, 3);
        assert_eq!(result.shape(), shape);
        let want: Vec<u32> = (0..18)
            .map(|flat| {
                let c = [
                    flat / (shape[1] * shape[2]),
                    (flat / shape[2]) % shape[1],
                    flat % shape[2],
                ];
                let ix: Vec<_> = c
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, v)| (i != axis).then_some(v))
                    .collect();
                let label = indices[ix[0] * 3 + ix[1]];
                if label == c[axis] as i64 || label == c[axis] as i64 - 3 {
                    0x80000000
                } else {
                    0x7fc12345
                }
            })
            .collect();
        assert_eq!(
            result
                .to_vec_f32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            want
        );
    }
    assert!(ops::one_hot(&indices, &[2, 3], 3, 2, &payload, 17).is_err());
    assert!(ops::one_hot(&[], &[0], 100, 0, &payload, 99).is_err());
    let (empty, s) = ops::one_hot_values(&[], &[2, 0], 3, 1, 0, 1, 3).unwrap();
    assert!(empty.is_empty());
    assert_eq!(s, vec![2, 3, 0]);
    let (scalar, s) = ops::one_hot_values(&[-1], &[], 3, 0, false, true, 3).unwrap();
    assert_eq!(scalar, vec![false, false, true]);
    assert_eq!(s, vec![3]);
}
