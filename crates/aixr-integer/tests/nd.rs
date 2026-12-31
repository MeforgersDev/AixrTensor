use aixr_integer::*;
use OverflowPolicy::*;
#[test]
fn matmul_vector_batch_and_views() {
    let a = I64Tensor::from_vec(vec![1, 2, 3, 4, 5, 6], &[2, 3])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let b = I64Tensor::from_vec(vec![2, 3], &[2]).unwrap();
    let r = a.matmul(&b, Checked).unwrap();
    assert_eq!(r.shape(), &[3]);
    assert_eq!(r.to_vec().unwrap(), [14, 19, 24]);
    let r = b.matmul(&b, Checked).unwrap();
    assert_eq!(r.shape(), &[]);
    assert_eq!(r.to_vec().unwrap(), [13]);
    let a = I32Tensor::from_vec(vec![1, 2, 3, 4, 5, 6, 7, 8], &[2, 1, 2, 2]).unwrap();
    let b = I32Tensor::from_vec(vec![1, 0, 0, 1, 2, 0, 0, 2, 3, 0, 0, 3], &[1, 3, 2, 2]).unwrap();
    let r = a.matmul(&b, Checked).unwrap();
    assert_eq!(r.shape(), &[2, 3, 2, 2]);
    let want: Vec<_> = (0..2)
        .flat_map(|i| (1..=3).flat_map(move |s| (0..4).map(move |j| (i * 4 + j + 1) * s)))
        .collect();
    assert_eq!(r.to_vec().unwrap(), want);
}
#[test]
fn matmul_policy_per_product_and_accumulation() {
    let a = I64Tensor::from_vec(vec![i64::MIN, -1], &[2]).unwrap();
    let b = I64Tensor::from_vec(vec![-1, 1], &[2]).unwrap();
    assert!(a.matmul(&b, Checked).is_err());
    assert_eq!(
        a.matmul(&b, Saturating).unwrap().to_vec().unwrap(),
        [i64::MAX - 1]
    );
    assert_eq!(
        a.matmul(&b, Wrapping).unwrap().to_vec().unwrap(),
        [i64::MAX]
    );
    let a = U8Tensor::from_vec(vec![255, 255], &[2]).unwrap();
    let b = U8Tensor::from_vec(vec![1, 1], &[2]).unwrap();
    assert!(a.matmul(&b, Checked).is_err());
    assert_eq!(a.matmul(&b, Saturating).unwrap().to_vec().unwrap(), [255]);
    assert_eq!(a.matmul(&b, Wrapping).unwrap().to_vec().unwrap(), [254]);
    let a = I32Tensor::from_vec(vec![i32::MAX, 1, -1], &[3]).unwrap();
    let b = I32Tensor::full(&[3], 1).unwrap();
    assert_eq!(
        a.matmul(&b, Saturating).unwrap().to_vec().unwrap(),
        [i32::MAX - 1]
    );
}
#[test]
fn zero_dim_matmul_and_shape_validation() {
    let a = I32Tensor::from_vec(vec![], &[2, 0]).unwrap();
    let b = I32Tensor::from_vec(vec![], &[0, 3]).unwrap();
    assert_eq!(a.matmul(&b, Checked).unwrap().to_vec().unwrap(), [0; 6]);
    let a = U8Tensor::from_vec(vec![], &[0]).unwrap();
    assert_eq!(a.matmul(&a, Checked).unwrap().to_vec().unwrap(), [0]);
    let a = I64Tensor::from_vec(vec![], &[0, 2, 3]).unwrap();
    let b = I64Tensor::full(&[1, 3, 4], 1).unwrap();
    assert_eq!(a.matmul(&b, Checked).unwrap().shape(), &[0, 2, 4]);
    assert!(matmul_shape(&[], &[1]).is_err());
    assert!(matmul_shape(&[2, 3], &[2, 4]).is_err());
}
#[test]
fn concat_stack_views_and_zero_axes() {
    let a = I32Tensor::from_vec(vec![1, 2, 3, 4, 5, 6], &[2, 3])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let b = I32Tensor::full(&[3, 1], 9).unwrap();
    let r = I32Tensor::concat(&[&a, &b], 1).unwrap();
    assert_eq!(r.shape(), &[3, 3]);
    assert_eq!(r.to_vec().unwrap(), [1, 4, 9, 2, 5, 9, 3, 6, 9]);
    let r = I32Tensor::stack(&[&a, &a], 1).unwrap();
    assert_eq!(r.shape(), &[3, 2, 2]);
    assert_eq!(r.to_vec().unwrap(), [1, 4, 1, 4, 2, 5, 2, 5, 3, 6, 3, 6]);
    let empty = I32Tensor::from_vec(vec![], &[3, 0]).unwrap();
    assert_eq!(
        I32Tensor::concat(&[&empty, &b], 1)
            .unwrap()
            .to_vec()
            .unwrap(),
        [9; 3]
    );
    assert_eq!(
        I32Tensor::stack(&[&empty, &empty], 0).unwrap().shape(),
        &[2, 3, 0]
    );
    let x = BoolTensor::from_vec(vec![true], &[]).unwrap();
    let y = BoolTensor::from_vec(vec![false], &[]).unwrap();
    assert_eq!(
        BoolTensor::stack(&[&x, &y], 0).unwrap().to_vec().unwrap(),
        [true, false]
    );
    assert!(BoolTensor::concat(&[&x, &y], 0).is_err());
    assert!(concat_shape(&[&[usize::MAX, 0], &[1, 0]], 0).is_err());
    assert!(concat_shape(&[], 0).is_err());
}
#[test]
fn selected_axis_reduction_and_bool() {
    let a = I64Tensor::from_vec((0..24).collect(), &[2, 3, 4])
        .unwrap()
        .permute(&[2, 0, 1])
        .unwrap();
    let r = a
        .reduce_axes(&[2, 0], true, Reduction::Sum, Checked)
        .unwrap();
    assert_eq!(r.shape(), &[1, 2, 1]);
    assert_eq!(r.to_vec().unwrap(), [66, 210]);
    assert_eq!(
        a.reduce_axes(&[0, 2], false, Reduction::Sum, Checked)
            .unwrap()
            .to_vec()
            .unwrap(),
        [66, 210]
    );
    assert!(a
        .reduce_axes(&[0, 0], false, Reduction::Sum, Checked)
        .is_err());
    let r = a
        .reduce_axes(&[], true, Reduction::Product, Checked)
        .unwrap();
    assert!(r.shares_storage(&a));
    let a = U8Tensor::from_vec(vec![], &[2, 0, 3]).unwrap();
    assert_eq!(
        a.reduce_axes(&[1, 2], true, Reduction::Sum, Checked)
            .unwrap()
            .to_vec()
            .unwrap(),
        [0, 0]
    );
    assert_eq!(
        a.reduce_axes(&[1, 2], false, Reduction::Product, Checked)
            .unwrap()
            .to_vec()
            .unwrap(),
        [1, 1]
    );
    assert!(a.reduce_axes(&[1], false, Reduction::Max, Checked).is_err());
    assert_eq!(
        a.reduce_axes(&[0], false, Reduction::Max, Checked)
            .unwrap()
            .shape(),
        &[0, 3]
    );
    let b = BoolTensor::from_vec(
        vec![true, false, true, true, false, true, true, true],
        &[2, 2, 2],
    )
    .unwrap();
    assert_eq!(
        b.all_axes(&[0, 2], false).unwrap().to_vec().unwrap(),
        [false, true]
    );
    assert_eq!(b.any_axes(&[0, 2], true).unwrap().shape(), &[1, 2, 1]);
    let b = BoolTensor::from_vec(vec![], &[2, 0]).unwrap();
    assert_eq!(
        b.all_axes(&[1], false).unwrap().to_vec().unwrap(),
        [true, true]
    );
}
#[test]
fn random_host_batched_matmul_and_reduction() {
    let mut seed = 71233u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) % 19) as i32 - 9
    };
    for m in 1..8 {
        for k in 1..9 {
            let n = (m + k) % 7 + 1;
            let a: Vec<_> = (0..2 * m * k).map(|_| next()).collect();
            let b: Vec<_> = (0..3 * k * n).map(|_| next()).collect();
            let t = I32Tensor::from_vec(a.clone(), &[2, 1, m, k]).unwrap();
            let u = I32Tensor::from_vec(b.clone(), &[1, 3, k, n]).unwrap();
            let r = t.matmul(&u, Checked).unwrap();
            assert_eq!(r.shape(), &[2, 3, m, n]);
            let mut expected = Vec::new();
            let mut sums = vec![0; 3 * n];
            for x in 0..2 {
                for y in 0..3 {
                    for i in 0..m {
                        for j in 0..n {
                            let v: i32 = (0..k)
                                .map(|p| a[(x * m + i) * k + p] * b[(y * k + p) * n + j])
                                .sum();
                            expected.push(v);
                            sums[y * n + j] += v;
                        }
                    }
                }
            }
            assert_eq!(r.to_vec().unwrap(), expected);
            assert_eq!(
                r.reduce_axes(&[2, 0], false, Reduction::Sum, Checked)
                    .unwrap()
                    .to_vec()
                    .unwrap(),
                sums
            );
        }
    }
}
