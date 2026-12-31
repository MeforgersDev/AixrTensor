use aixr_integer::*;
use OverflowPolicy::*;
#[test]
fn index_select_exact_views_and_scalar_axis_gather() {
    let big = 9_007_199_254_740_993_i64;
    let a = I64Tensor::from_vec((0..12).map(|i| big + i).collect(), &[3, 4])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let ix = I64Tensor::from_vec(vec![2, 99, 0, 99, 2, 99], &[6])
        .unwrap()
        .slice(0, 0, 6, 2)
        .unwrap();
    let r = a.index_select(1, &ix).unwrap();
    assert_eq!(r.shape(), &[4, 3]);
    assert_eq!(
        r.to_vec().unwrap(),
        [
            big + 8,
            big,
            big + 8,
            big + 9,
            big + 1,
            big + 9,
            big + 10,
            big + 2,
            big + 10,
            big + 11,
            big + 3,
            big + 11
        ]
    );
    let ix = I64Tensor::from_vec(vec![1], &[]).unwrap();
    let r = a.gather_axis(1, &ix).unwrap();
    assert_eq!(r.shape(), &[4]);
    assert_eq!(r.to_vec().unwrap(), [big + 4, big + 5, big + 6, big + 7]);
    assert!(a.index_select(1, &ix).is_err());
    let ix = I64Tensor::from_vec(vec![2, 0, 1, 2], &[2, 2]).unwrap();
    let r = a.gather_axis(1, &ix).unwrap();
    assert_eq!(r.shape(), &[4, 2, 2]);
    assert_eq!(r.to_vec().unwrap()[..4], [big + 8, big, big + 4, big + 8]);
}
#[test]
fn gather_nd_batched_noncontiguous_and_plan_offsets() {
    let a = I32Tensor::from_vec((0..24).collect(), &[2, 3, 4])
        .unwrap()
        .permute(&[0, 2, 1])
        .unwrap();
    // Logical shape [2,4,3], one row coordinate per batch.
    let ids = I64Tensor::from_vec(vec![3, 0, 1, 2, 2, 1], &[2, 3, 1]).unwrap();
    let plan = nd_index_plan(a.shape(), &ids, 1).unwrap();
    assert_eq!(plan.source_shape(), &[2, 4, 3]);
    assert_eq!(plan.output_shape(), &[2, 3, 3]);
    assert_eq!(plan.block_len(), 3);
    assert_eq!(plan.elements(), 18);
    assert_eq!(
        plan.flat_indices().unwrap(),
        [9, 10, 11, 0, 1, 2, 3, 4, 5, 18, 19, 20, 18, 19, 20, 15, 16, 17]
    );
    let r = plan.gather(&a).unwrap();
    assert_eq!(
        r.to_vec().unwrap(),
        [3, 7, 11, 0, 4, 8, 1, 5, 9, 14, 18, 22, 14, 18, 22, 13, 17, 21]
    );
    assert_eq!(
        a.gather_nd(&ids, 1).unwrap().to_vec().unwrap(),
        r.to_vec().unwrap()
    );
    let b = I32Tensor::full(&[4, 6], 0).unwrap();
    assert!(plan.gather(&b).is_err());
}
#[test]
fn full_coordinate_scalar_and_bool_set_duplicates() {
    let base = BoolTensor::from_vec(vec![false, true, false, true, false, true], &[2, 3]).unwrap();
    let scalar_ix = I64Tensor::from_vec(vec![1, 2], &[2]).unwrap();
    let r = base.gather_nd(&scalar_ix, 0).unwrap();
    assert!(r.shape().is_empty());
    assert_eq!(r.to_vec().unwrap(), [true]);
    let ids = I64Tensor::from_vec(vec![0, 1, 1, 0, 0, 1], &[3, 2]).unwrap();
    let src = BoolTensor::from_vec(vec![false, false, true], &[3]).unwrap();
    let out = base.scatter_nd_set(&ids, &src, 0).unwrap();
    assert_eq!(
        out.to_vec().unwrap(),
        [false, true, false, false, false, true]
    );
    assert_eq!(
        base.to_vec().unwrap(),
        [false, true, false, true, false, true]
    );
}
#[test]
fn scatter_nd_duplicate_order_per_step_overflow_and_aliases() {
    let big = 9_007_199_254_740_993_i64;
    let base = I64Tensor::from_vec(vec![big, i64::MAX, 7, 8], &[2, 2])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    // Logical [[big,7],[MAX,8]], update the same row twice.
    let ids = I64Tensor::from_vec(vec![1, 1], &[2, 1]).unwrap();
    let src = I64Tensor::from_vec(vec![1, -1, 2, -2], &[2, 2])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    // Logical updates [[1,2],[-1,-2]]. Checked fails immediately, even
    // though eventual sum would be MAX; saturation then subtraction MAX-1.
    assert!(base.scatter_nd_add(&ids, &src, 0, Checked).is_err());
    assert_eq!(
        base.scatter_nd_add(&ids, &src, 0, Saturating)
            .unwrap()
            .to_vec()
            .unwrap(),
        [big, 7, i64::MAX - 1, 8]
    );
    assert_eq!(
        base.scatter_nd_add(&ids, &src, 0, Wrapping)
            .unwrap()
            .to_vec()
            .unwrap(),
        [big, 7, i64::MAX, 8]
    );
    assert_eq!(base.to_vec().unwrap(), [big, 7, i64::MAX, 8]);
    let u = U8Tensor::from_vec(vec![250], &[1]).unwrap();
    let ix = I64Tensor::from_vec(vec![0, 0], &[2, 1]).unwrap();
    let updates = U8Tensor::from_vec(vec![10, 3], &[2]).unwrap();
    assert!(u.scatter_nd_add(&ix, &updates, 0, Checked).is_err());
    assert_eq!(
        u.scatter_nd_add(&ix, &updates, 0, Wrapping)
            .unwrap()
            .to_vec()
            .unwrap(),
        [7]
    );
    assert_eq!(
        u.scatter_nd_add(&ix, &updates, 0, Saturating)
            .unwrap()
            .to_vec()
            .unwrap(),
        [255]
    );
}
#[test]
fn empty_output_still_validates_supplied_indices() {
    let a = I64Tensor::from_vec(vec![], &[2, 0]).unwrap();
    let good = I64Tensor::from_vec(vec![1], &[1, 1]).unwrap();
    let bad = I64Tensor::from_vec(vec![2], &[1, 1]).unwrap();
    assert_eq!(a.gather_nd(&good, 0).unwrap().shape(), &[1, 0]);
    assert!(a.gather_nd(&bad, 0).is_err());
    let empty_updates = I64Tensor::from_vec(vec![], &[1, 0]).unwrap();
    assert!(a.scatter_nd_add(&bad, &empty_updates, 0, Checked).is_err());
    let good = I64Tensor::from_vec(vec![1], &[1]).unwrap();
    let neg = I64Tensor::from_vec(vec![-1], &[1]).unwrap();
    assert_eq!(a.index_select(0, &good).unwrap().shape(), &[1, 0]);
    assert!(a.index_select(0, &neg).is_err());
    let a = U8Tensor::from_vec(vec![], &[0, 3]).unwrap();
    let ids = I64Tensor::from_vec(vec![], &[0, 1]).unwrap();
    let r = a.gather_nd(&ids, 0).unwrap();
    assert_eq!(r.shape(), &[0, 3]);
    let empty = U8Tensor::from_vec(vec![], &[0, 3]).unwrap();
    assert_eq!(a.scatter_nd_set(&ids, &empty, 0).unwrap().shape(), &[0, 3]);
    assert!(nd_gather_shape(&[3, 4], &[0], 0).is_err());
    assert!(nd_gather_shape(&[3, 4], &[2, 1], 1).is_err());
    assert!(nd_gather_shape(&[3, 4], &[2, 3], 0).is_err());
    assert!(nd_gather_shape(&[3, 4], &[2, 1], 2).is_err());
}
#[test]
fn random_independent_batched_gather_scatter_oracle() {
    let mut seed = 1234u64;
    let mut rng = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as usize
    };
    for batches in 1..4 {
        for rows in 1..7 {
            for cols in 1..5 {
                let queries = (rows + cols + batches) % 8;
                let a: Vec<i32> = (0..batches * rows * cols)
                    .map(|_| (rng() % 31) as i32 - 15)
                    .collect();
                let ids: Vec<i64> = (0..batches * queries)
                    .map(|_| (rng() % rows) as i64)
                    .collect();
                let updates: Vec<i32> = (0..batches * queries * cols)
                    .map(|_| (rng() % 19) as i32 - 9)
                    .collect();
                let t = I32Tensor::from_vec(a.clone(), &[batches, rows, cols]).unwrap();
                let ix = I64Tensor::from_vec(ids.clone(), &[batches, queries, 1]).unwrap();
                let u = I32Tensor::from_vec(updates.clone(), &[batches, queries, cols]).unwrap();
                let mut gather = Vec::new();
                let mut add = a.clone();
                let mut set = a.clone();
                for b in 0..batches {
                    for q in 0..queries {
                        for c in 0..cols {
                            let target = (b * rows + ids[b * queries + q] as usize) * cols + c;
                            let v = updates[(b * queries + q) * cols + c];
                            gather.push(a[target]);
                            add[target] += v;
                            set[target] = v;
                        }
                    }
                }
                assert_eq!(t.gather_nd(&ix, 1).unwrap().to_vec().unwrap(), gather);
                assert_eq!(
                    t.scatter_nd_add(&ix, &u, 1, Checked)
                        .unwrap()
                        .to_vec()
                        .unwrap(),
                    add
                );
                assert_eq!(t.scatter_nd_set(&ix, &u, 1).unwrap().to_vec().unwrap(), set);
            }
        }
    }
}
#[test]
fn same_rank_gather_scatter_regression_and_bad_update() {
    let a = I32Tensor::from_vec(vec![i32::MAX, 0], &[1, 2]).unwrap();
    let ix = I64Tensor::from_vec(vec![0, 0], &[1, 2]).unwrap();
    let src = I32Tensor::from_vec(vec![1, -1], &[1, 2]).unwrap();
    assert_eq!(a.gather(1, &ix).unwrap().to_vec().unwrap(), [i32::MAX; 2]);
    assert!(a.scatter_add(1, &ix, &src, Checked).is_err());
    assert_eq!(
        a.scatter_add(1, &ix, &src, Saturating)
            .unwrap()
            .to_vec()
            .unwrap(),
        [i32::MAX - 1, 0]
    );
    let nd = I64Tensor::from_vec(vec![0, 0], &[1, 2]).unwrap();
    assert!(a.scatter_nd_add(&nd, &src, 0, Checked).is_err());
}
