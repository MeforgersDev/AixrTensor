use aixr_core::{DType, Tensor};
use aixr_integer::*;
use OverflowPolicy::*;
fn scalar<T: Element>(x: T) -> TypedTensor<T> {
    TypedTensor::from_vec(vec![x], &[]).unwrap()
}
fn val<T: Element>(a: TypedTensor<T>) -> T {
    a.get_linear(0).unwrap()
}
#[test]
fn policy_edges() {
    for (a, b, op, wrap, sat) in [
        (i64::MAX, 1, Arithmetic::Add, i64::MIN, i64::MAX),
        (i64::MIN, 1, Arithmetic::Sub, i64::MAX, i64::MIN),
        (i64::MIN, -1, Arithmetic::Mul, i64::MIN, i64::MAX),
        (i64::MIN, -1, Arithmetic::Div, i64::MIN, i64::MAX),
    ] {
        let a = scalar(a);
        let b = scalar(b);
        assert!(a.arithmetic(&b, op, Checked).is_err());
        assert_eq!(val(a.arithmetic(&b, op, Wrapping).unwrap()), wrap);
        assert_eq!(val(a.arithmetic(&b, op, Saturating).unwrap()), sat);
    }
    assert_eq!(
        val(scalar(i64::MIN)
            .arithmetic(&scalar(-1), Arithmetic::Rem, Checked)
            .unwrap()),
        0
    );
    for policy in [Checked, Saturating, Wrapping] {
        assert!(scalar(-1i32)
            .arithmetic(&scalar(0), Arithmetic::Div, policy)
            .is_err());
        assert!(scalar(1u8)
            .arithmetic(&scalar(0), Arithmetic::Rem, policy)
            .is_err());
        assert_eq!(
            val(scalar(-7i32)
                .arithmetic(&scalar(3), Arithmetic::Div, policy)
                .unwrap()),
            -2
        );
        assert_eq!(
            val(scalar(-7i32)
                .arithmetic(&scalar(3), Arithmetic::Rem, policy)
                .unwrap()),
            -1
        );
    }
    assert!(scalar(i32::MIN).abs(Checked).is_err());
    assert_eq!(val(scalar(i32::MIN).abs(Saturating).unwrap()), i32::MAX);
    assert_eq!(val(scalar(i32::MIN).negate(Wrapping).unwrap()), i32::MIN);
    assert_eq!(val(scalar(2u8).negate(Saturating).unwrap()), 0);
    assert_eq!(val(scalar(2u8).negate(Wrapping).unwrap()), 254);
}
#[test]
fn view_layout_and_broadcast() {
    let a = I64Tensor::from_vec((0..24).collect(), &[2, 3, 4]).unwrap();
    let b = a.permute(&[2, 0, 1]).unwrap().slice(0, 1, 4, 2).unwrap();
    assert!(a.shares_storage(&b));
    assert_eq!(b.shape(), &[2, 2, 3]);
    assert_eq!(
        b.to_vec().unwrap(),
        [1, 5, 9, 13, 17, 21, 3, 7, 11, 15, 19, 23]
    );
    let c = I64Tensor::from_vec(vec![10, 20, 30], &[1, 1, 3]).unwrap();
    let d = b.arithmetic(&c, Arithmetic::Add, Checked).unwrap();
    assert_eq!(
        d.to_vec().unwrap(),
        [11, 25, 39, 23, 37, 51, 13, 27, 41, 25, 39, 53]
    );
    let q = b.reshape(&[12]).unwrap();
    assert!(!b.shares_storage(&q));
    assert_eq!(q.to_vec().unwrap(), b.to_vec().unwrap());
    let a = I32Tensor::from_vec(vec![7], &[1])
        .unwrap()
        .broadcast_to(&[3, 2, 1])
        .unwrap();
    assert_eq!(a.storage_bytes().unwrap(), 4);
    assert_eq!(a.to_vec().unwrap(), [7; 6]);
}
#[test]
fn shape_errors_empty() {
    assert!(I32Tensor::from_vec(vec![1], &[2]).is_err());
    assert!(I32Tensor::from_vec(vec![], &[usize::MAX, 2]).is_err());
    assert!(U8Tensor::from_vec(vec![], &[1; 65]).is_err());
    let a = U8Tensor::from_vec(vec![], &[0, usize::MAX, usize::MAX]).unwrap();
    assert_eq!(a.numel(), 0);
    assert!(a.permute(&[0, 0, 2]).is_err());
    assert!(a.slice(1, 0, 1, 0).is_err());
    assert!(a.reshape(&[1]).is_err());
    let a = I64Tensor::from_vec(vec![], &[0, 3]).unwrap();
    let b = I64Tensor::full(&[1, 3], 2).unwrap();
    assert_eq!(
        a.arithmetic(&b, Arithmetic::Div, Checked).unwrap().shape(),
        &[0, 3]
    );
    assert!(a
        .arithmetic(
            &I64Tensor::full(&[2, 3], 2).unwrap(),
            Arithmetic::Add,
            Checked
        )
        .is_err());
}
#[test]
fn exact_conversions() {
    let a = I64Tensor::from_vec(vec![-1, 255, 256, i64::MIN, i64::MAX], &[5]).unwrap();
    assert!(a.cast::<u8>(Checked).is_err());
    assert_eq!(
        a.cast::<u8>(Saturating).unwrap().to_vec().unwrap(),
        [0, 255, 255, 0, 255]
    );
    assert_eq!(
        a.cast::<u8>(Wrapping).unwrap().to_vec().unwrap(),
        [255, 255, 0, 0, 255]
    );
    assert!(scalar(i64::MAX).to_float_exact(DType::F64).is_err());
    assert!(scalar((1i64 << 53) + 1).to_float_exact(DType::F64).is_err());
    assert!(scalar((1i32 << 24) + 1).to_float_exact(DType::F32).is_err());
    assert_eq!(
        scalar(1i64 << 60)
            .to_float_exact(DType::F64)
            .unwrap()
            .get_linear_f64(0)
            .unwrap(),
        (1i64 << 60) as f64
    );
    for x in [
        f64::NAN,
        f64::INFINITY,
        0.5,
        2_f64.powi(63),
        -2_f64.powi(64),
    ] {
        assert!(I64Tensor::from_float_exact(&Tensor::from_f64(vec![x], &[]).unwrap()).is_err());
    }
    let t = Tensor::from_f64(vec![-2_f64.powi(63), 0., -0., 2_f64.powi(62)], &[4]).unwrap();
    assert_eq!(
        I64Tensor::from_float_exact(&t).unwrap().to_vec().unwrap(),
        [i64::MIN, 0, 0, 1i64 << 62]
    );
    assert!(U8Tensor::from_float_exact(&Tensor::from_f32(vec![256.], &[]).unwrap()).is_err());
}
#[test]
fn bool_compare_reduce() {
    let a = I32Tensor::from_vec(vec![-3, 0, 1, 2, 3, 4], &[2, 3]).unwrap();
    let b = I32Tensor::from_vec(vec![0, 0, 3], &[3]).unwrap();
    let gt = a.compare(&b, Compare::Gt).unwrap();
    assert_eq!(
        gt.to_vec().unwrap(),
        [false, false, false, true, true, true]
    );
    assert_eq!(gt.all(Some(1)).unwrap().to_vec().unwrap(), [false, true]);
    assert_eq!(gt.any(Some(0)).unwrap().to_vec().unwrap(), [true; 3]);
    assert_eq!(
        gt.logical(&gt.not().unwrap(), BoolOp::Xor)
            .unwrap()
            .to_vec()
            .unwrap(),
        [true; 6]
    );
    assert_eq!(
        a.truthy()
            .unwrap()
            .to_integer::<u8>()
            .unwrap()
            .to_vec()
            .unwrap(),
        [1, 0, 1, 1, 1, 1]
    );
    let empty = BoolTensor::from_vec(vec![], &[3, 0]).unwrap();
    assert_eq!(empty.all(Some(1)).unwrap().to_vec().unwrap(), [true; 3]);
    assert_eq!(empty.any(Some(1)).unwrap().to_vec().unwrap(), [false; 3]);
}
#[test]
fn reduction_axes_and_order() {
    let a = I32Tensor::from_vec(vec![1, 2, 3, -4, -5, 6], &[2, 3])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    assert_eq!(
        a.reduce(Some(0), Reduction::Sum, Checked)
            .unwrap()
            .to_vec()
            .unwrap(),
        [6, -3]
    );
    assert_eq!(
        a.reduce(Some(1), Reduction::Min, Checked)
            .unwrap()
            .to_vec()
            .unwrap(),
        [-4, -5, 3]
    );
    assert_eq!(
        val(a.reduce(None, Reduction::Product, Checked).unwrap()),
        720
    );
    let a = U8Tensor::from_vec(vec![250, 20, 2], &[3]).unwrap();
    assert!(a.reduce(None, Reduction::Sum, Checked).is_err());
    assert_eq!(
        val(a.reduce(None, Reduction::Sum, Saturating).unwrap()),
        255
    );
    assert_eq!(val(a.reduce(None, Reduction::Sum, Wrapping).unwrap()), 16);
    let a = I32Tensor::from_vec(vec![i32::MAX, 1, -1], &[3]).unwrap();
    assert_eq!(
        val(a.reduce(None, Reduction::Sum, Saturating).unwrap()),
        i32::MAX - 1
    );
    let a = I64Tensor::from_vec(vec![], &[2, 0]).unwrap();
    assert_eq!(
        a.reduce(Some(1), Reduction::Sum, Checked)
            .unwrap()
            .to_vec()
            .unwrap(),
        [0, 0]
    );
    assert_eq!(
        a.reduce(Some(1), Reduction::Product, Checked)
            .unwrap()
            .to_vec()
            .unwrap(),
        [1, 1]
    );
    assert!(a.reduce(Some(1), Reduction::Min, Checked).is_err());
    assert_eq!(
        a.reduce(Some(0), Reduction::Max, Checked).unwrap().shape(),
        &[0]
    );
}
#[test]
fn gather_scatter_duplicates_and_views() {
    let a = I32Tensor::from_vec(vec![1, 2, 3, 4, 5, 6], &[2, 3])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let ids = I64Tensor::from_vec(vec![2, 0, 2, 1, 0, 1], &[3, 2]).unwrap();
    assert_eq!(
        a.gather(0, &ids).unwrap().to_vec().unwrap(),
        [3, 4, 3, 5, 1, 5]
    );
    let src = I32Tensor::from_vec(vec![10, 20, 30, 40, 50, 60], &[3, 2]).unwrap();
    assert_eq!(
        a.scatter(0, &ids, &src).unwrap().to_vec().unwrap(),
        [50, 20, 2, 60, 30, 6]
    );
    assert_eq!(
        a.scatter_add(0, &ids, &src, Checked)
            .unwrap()
            .to_vec()
            .unwrap(),
        [51, 24, 2, 105, 43, 6]
    );
    assert_eq!(a.to_vec().unwrap(), [1, 4, 2, 5, 3, 6]);
    let bad = I64Tensor::full(&[3, 2], -1).unwrap();
    assert!(a.gather(0, &bad).is_err());
    let a = U8Tensor::from_vec(vec![250], &[1]).unwrap();
    let ids = I64Tensor::full(&[2], 0).unwrap();
    let src = U8Tensor::from_vec(vec![10, 3], &[2]).unwrap();
    assert!(a.scatter_add(0, &ids, &src, Checked).is_err());
    assert_eq!(
        a.scatter_add(0, &ids, &src, Wrapping)
            .unwrap()
            .to_vec()
            .unwrap(),
        [7]
    );
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 23)
    }
}
/// Independent host primitives, not the production i128 widening implementation.
macro_rules! check_random {
    ($name:ident,$t:ty) => {
        #[test]
        fn $name() {
            let mut rng = Rng(12398);
            for _ in 0..3000 {
                let (x, y) = (rng.next() as $t, rng.next() as $t);
                let a = scalar(x);
                let b = scalar(y);
                for (op, c, s, w) in [
                    (
                        Arithmetic::Add,
                        x.checked_add(y),
                        x.saturating_add(y),
                        x.wrapping_add(y),
                    ),
                    (
                        Arithmetic::Sub,
                        x.checked_sub(y),
                        x.saturating_sub(y),
                        x.wrapping_sub(y),
                    ),
                    (
                        Arithmetic::Mul,
                        x.checked_mul(y),
                        x.saturating_mul(y),
                        x.wrapping_mul(y),
                    ),
                ] {
                    assert_eq!(a.arithmetic(&b, op, Checked).ok().map(val), c);
                    assert_eq!(val(a.arithmetic(&b, op, Saturating).unwrap()), s);
                    assert_eq!(val(a.arithmetic(&b, op, Wrapping).unwrap()), w);
                }
                if y != 0 {
                    assert_eq!(
                        a.arithmetic(&b, Arithmetic::Div, Checked).ok().map(val),
                        x.checked_div(y)
                    );
                    assert_eq!(
                        val(a.arithmetic(&b, Arithmetic::Div, Saturating).unwrap()),
                        x.saturating_div(y)
                    );
                    assert_eq!(
                        val(a.arithmetic(&b, Arithmetic::Div, Wrapping).unwrap()),
                        x.wrapping_div(y)
                    );
                    assert_eq!(
                        val(a.arithmetic(&b, Arithmetic::Rem, Checked).unwrap()),
                        x.wrapping_rem(y)
                    );
                }
            }
        }
    };
}
check_random!(differential_i32, i32);
check_random!(differential_i64, i64);
check_random!(differential_u8, u8);

#[test]
fn randomized_strided_index_and_reduce_oracle() {
    let mut rng = Rng(57288);
    for rows in 1..10 {
        for cols in 1..11 {
            let raw: Vec<i32> = (0..rows * cols)
                .map(|_| (rng.next() % 65) as i32 - 32)
                .collect();
            // Build a noncontiguous logical [cols,rows] view and a host oracle.
            let t = I32Tensor::from_vec(raw.clone(), &[rows, cols])
                .unwrap()
                .permute(&[1, 0])
                .unwrap();
            let dense: Vec<_> = (0..cols * rows)
                .map(|i| raw[(i % rows) * cols + i / rows])
                .collect();
            assert_eq!(t.to_vec().unwrap(), dense);
            let k = (rows + cols) % 7;
            let ids: Vec<i64> = (0..cols * k)
                .map(|_| (rng.next() % rows as u64) as i64)
                .collect();
            let src: Vec<i32> = (0..cols * k)
                .map(|_| (rng.next() % 31) as i32 - 15)
                .collect();
            let it = I64Tensor::from_vec(ids.clone(), &[cols, k]).unwrap();
            let st = I32Tensor::from_vec(src.clone(), &[cols, k]).unwrap();
            let mut expected = dense.clone();
            let mut expected_set = dense.clone();
            let mut expected_gather = Vec::new();
            for i in 0..cols {
                for j in 0..k {
                    let target = i * rows + ids[i * k + j] as usize;
                    expected[target] += src[i * k + j];
                    expected_set[target] = src[i * k + j];
                    expected_gather.push(dense[target]);
                }
            }
            assert_eq!(t.gather(1, &it).unwrap().to_vec().unwrap(), expected_gather);
            assert_eq!(
                t.scatter_add(1, &it, &st, Checked)
                    .unwrap()
                    .to_vec()
                    .unwrap(),
                expected
            );
            assert_eq!(
                t.scatter(1, &it, &st).unwrap().to_vec().unwrap(),
                expected_set
            );
            let expected_sum: Vec<i32> = dense.chunks(rows).map(|x| x.iter().sum()).collect();
            assert_eq!(
                t.reduce(Some(1), Reduction::Sum, Checked)
                    .unwrap()
                    .to_vec()
                    .unwrap(),
                expected_sum
            );
        }
    }
}
