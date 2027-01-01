//! Independent widened arithmetic oracles for additional native widths.
use aixr_integer::*;

fn next(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

macro_rules! signed_suite {
    ($name:ident,$t:ty) => {
        #[test]
        fn $name() {
            let edge = [
                <$t>::MIN,
                <$t>::MIN + 1,
                -2,
                -1,
                0,
                1,
                2,
                <$t>::MAX - 1,
                <$t>::MAX,
            ];
            let mut pairs: Vec<($t, $t)> = edge
                .iter()
                .flat_map(|&a| edge.iter().map(move |&b| (a, b)))
                .collect();
            let mut rng = 0x9e3779b97f4a7c15u64;
            pairs.extend((0..4096).map(|_| (next(&mut rng) as $t, next(&mut rng) as $t)));
            for &(x, y) in &pairs {
                let a = TypedTensor::from_vec(vec![x], &[]).unwrap();
                let b = TypedTensor::from_vec(vec![y], &[]).unwrap();
                for op in [
                    Arithmetic::Add,
                    Arithmetic::Sub,
                    Arithmetic::Mul,
                    Arithmetic::Div,
                    Arithmetic::Rem,
                    Arithmetic::Min,
                    Arithmetic::Max,
                ] {
                    let (xw, yw) = (i128::from(x), i128::from(y));
                    let expected = match op {
                        Arithmetic::Add => Some(xw + yw),
                        Arithmetic::Sub => Some(xw - yw),
                        Arithmetic::Mul => Some(xw * yw),
                        Arithmetic::Div => xw.checked_div(yw),
                        Arithmetic::Rem => xw.checked_rem(yw),
                        Arithmetic::Min => Some(xw.min(yw)),
                        Arithmetic::Max => Some(xw.max(yw)),
                    };
                    for policy in [
                        OverflowPolicy::Checked,
                        OverflowPolicy::Saturating,
                        OverflowPolicy::Wrapping,
                    ] {
                        let result = a.arithmetic(&b, op, policy);
                        let golden = expected.and_then(|v| match policy {
                            OverflowPolicy::Checked => <$t>::try_from(v).ok(),
                            OverflowPolicy::Saturating => {
                                Some(v.clamp(i128::from(<$t>::MIN), i128::from(<$t>::MAX)) as $t)
                            }
                            OverflowPolicy::Wrapping => Some(v as $t),
                        });
                        assert_eq!(
                            result.ok().map(|v| v.get_linear(0).unwrap()),
                            golden,
                            "{x:?} {y:?} {op:?} {policy:?}"
                        );
                    }
                }
            }
            eprintln!(
                "{}: {} independent scalar/policy results",
                stringify!($t),
                pairs.len() * 21
            );
        }
    };
}
macro_rules! unsigned_suite {
    ($name:ident,$t:ty) => {
        #[test]
        fn $name() {
            let edge = [
                0,
                1,
                2,
                3,
                <$t>::MAX / 2,
                <$t>::MAX / 2 + 1,
                <$t>::MAX - 1,
                <$t>::MAX,
            ];
            let mut pairs: Vec<($t, $t)> = edge
                .iter()
                .flat_map(|&a| edge.iter().map(move |&b| (a, b)))
                .collect();
            let mut rng = 0x1020304050607080u64;
            pairs.extend((0..4096).map(|_| (next(&mut rng) as $t, next(&mut rng) as $t)));
            for &(x, y) in &pairs {
                let a = TypedTensor::from_vec(vec![x], &[]).unwrap();
                let b = TypedTensor::from_vec(vec![y], &[]).unwrap();
                for op in [
                    Arithmetic::Add,
                    Arithmetic::Sub,
                    Arithmetic::Mul,
                    Arithmetic::Div,
                    Arithmetic::Rem,
                    Arithmetic::Min,
                    Arithmetic::Max,
                ] {
                    let (xw, yw) = (u128::from(x), u128::from(y));
                    for policy in [
                        OverflowPolicy::Checked,
                        OverflowPolicy::Saturating,
                        OverflowPolicy::Wrapping,
                    ] {
                        let golden = match op {
                            Arithmetic::Sub if x < y => match policy {
                                OverflowPolicy::Checked => None,
                                OverflowPolicy::Saturating => Some(0),
                                OverflowPolicy::Wrapping => {
                                    Some(((1u128 << <$t>::BITS) - (yw - xw)) as $t)
                                }
                            },
                            _ => {
                                let value = match op {
                                    Arithmetic::Add => Some(xw + yw),
                                    Arithmetic::Sub => Some(xw - yw),
                                    Arithmetic::Mul => Some(xw * yw),
                                    Arithmetic::Div => xw.checked_div(yw),
                                    Arithmetic::Rem => xw.checked_rem(yw),
                                    Arithmetic::Min => Some(xw.min(yw)),
                                    Arithmetic::Max => Some(xw.max(yw)),
                                };
                                value.and_then(|v| match policy {
                                    OverflowPolicy::Checked => <$t>::try_from(v).ok(),
                                    OverflowPolicy::Saturating => {
                                        Some(v.min(u128::from(<$t>::MAX)) as $t)
                                    }
                                    OverflowPolicy::Wrapping => Some(v as $t),
                                })
                            }
                        };
                        let result = a
                            .arithmetic(&b, op, policy)
                            .ok()
                            .map(|v| v.get_linear(0).unwrap());
                        assert_eq!(result, golden, "{x:?} {y:?} {op:?} {policy:?}");
                    }
                }
            }
            eprintln!(
                "{}: {} independent scalar/policy results",
                stringify!($t),
                pairs.len() * 21
            );
        }
    };
}
signed_suite!(i8_native_differential, i8);
signed_suite!(i16_native_differential, i16);
unsigned_suite!(u16_native_differential, u16);
unsigned_suite!(u32_native_differential, u32);
unsigned_suite!(u64_native_differential, u64);

#[test]
fn u64_reduction_matmul_broadcast_and_cast_edges() {
    let a = U64Tensor::from_vec(vec![u64::MAX, u64::MAX - 1, 2, 3], &[2, 2]).unwrap();
    let b = U64Tensor::from_vec(vec![u64::MAX, 2], &[2, 1]).unwrap();
    assert_eq!(
        a.matmul(&b, OverflowPolicy::Wrapping)
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![1u64.wrapping_sub(4), 4]
    );
    assert_eq!(
        a.matmul(&b, OverflowPolicy::Saturating)
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![u64::MAX, u64::MAX]
    );
    assert!(a.matmul(&b, OverflowPolicy::Checked).is_err());
    let p = a
        .reduce(Some(1), Reduction::Product, OverflowPolicy::Wrapping)
        .unwrap();
    assert_eq!(p.to_vec().unwrap(), vec![2, 6]);
    let s = a
        .permute(&[1, 0])
        .unwrap()
        .arithmetic(
            &U64Tensor::from_vec(vec![2, 1], &[2]).unwrap(),
            Arithmetic::Add,
            OverflowPolicy::Wrapping,
        )
        .unwrap();
    assert_eq!(s.to_vec().unwrap(), vec![1, 3, 0, 4]);
    assert!(a.cast::<i64>(OverflowPolicy::Checked).is_err());
    assert_eq!(
        a.cast::<i64>(OverflowPolicy::Wrapping)
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![-1, -2, 2, 3]
    );
    assert_eq!(
        a.cast::<i64>(OverflowPolicy::Saturating)
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![i64::MAX, i64::MAX, 2, 3]
    );
    assert!(a.to_float_exact(aixr_core::DType::F64).is_err());
    assert!(U64Tensor::from_float_exact(
        &aixr_core::Tensor::from_f64(vec![18446744073709551616.0], &[]).unwrap()
    )
    .is_err());
}
