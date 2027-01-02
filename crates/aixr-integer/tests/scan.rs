use aixr_integer::{BoolTensor, I64Tensor, OverflowPolicy, U64Tensor};
#[test]
fn native_integer_prefix_and_mask_views() {
    let a = I64Tensor::from_vec(vec![9_007_199_254_740_993, 2, 3, 4, 5, 6], &[2, 3])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    assert_eq!(
        a.cumulative_sum(0, false, false, OverflowPolicy::Checked)
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![
            9_007_199_254_740_993,
            4,
            9_007_199_254_740_995,
            9,
            9_007_199_254_740_998,
            15
        ]
    );
    let max = U64Tensor::from_vec(vec![u64::MAX, 1], &[2]).unwrap();
    assert!(max
        .cumulative_sum(0, false, false, OverflowPolicy::Checked)
        .is_err());
    assert_eq!(
        max.cumulative_sum(0, false, false, OverflowPolicy::Wrapping)
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![u64::MAX, 0]
    );
    assert_eq!(
        max.cumulative_sum(0, true, false, OverflowPolicy::Checked)
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![0, u64::MAX]
    );
    let t = BoolTensor::from_vec(vec![false; 6], &[2, 3]).unwrap();
    assert_eq!(
        t.triangular(0, true, true).unwrap().to_vec().unwrap(),
        vec![false, false, false, true, false, false]
    );
}
