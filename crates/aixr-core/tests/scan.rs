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
