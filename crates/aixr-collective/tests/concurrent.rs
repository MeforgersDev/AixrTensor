use aixr_collective::{CpuGroup, Error, Limits, Reduction};
use aixr_core::{DType, Tensor};
use std::{thread, time::Duration};
const TIMEOUT: Duration = Duration::from_secs(5);
fn tensor(v: Vec<f64>, shape: &[usize]) -> Tensor {
    Tensor::from_f64(v, shape).unwrap()
}
fn vals(t: Tensor) -> Vec<f64> {
    t.to_vec_f64().unwrap()
}
#[test]
fn real_concurrent_four_rank_all_operations_and_generation_reuse() {
    let (group, ranks) = CpuGroup::new(4, Limits::default()).unwrap();
    let threads: Vec<_> = ranks
        .into_iter()
        .map(|mut rank| {
            thread::spawn(move || {
                let r = rank.id();
                for generation in 0..24 {
                    // Vary arrival order to detect accidental scheduling-dependent
                    // summation or cross-generation mixing.
                    if (r + generation) % 4 == 0 {
                        thread::yield_now();
                    }
                    let input = || {
                        tensor(
                            (0..12)
                                .map(|i| (100 * generation + 10 * r + i) as f64)
                                .collect(),
                            &[3, 4],
                        )
                    };
                    let a = rank.all_reduce(Reduction::Sum, input(), TIMEOUT).unwrap();
                    assert_eq!(a.statistics.generation, (generation * 4) as u64);
                    assert_eq!(a.statistics.input_bytes, 4 * 12 * 8);
                    assert_eq!(a.statistics.aggregate_output_logical_bytes, 4 * 12 * 8);
                    assert_eq!(
                        vals(a.tensor),
                        (0..12)
                            .map(|i| (400 * generation + 60 + 4 * i) as f64)
                            .collect::<Vec<_>>()
                    );
                    let a = rank.all_gather(1, input(), TIMEOUT).unwrap();
                    assert_eq!(a.statistics.generation, (generation * 4 + 1) as u64);
                    assert_eq!(a.tensor.shape(), &[3, 16]);
                    let oracle: Vec<_> = (0..3)
                        .flat_map(|row| {
                            (0..4).flat_map(move |rank| {
                                (0..4).map(move |col| {
                                    (100 * generation + 10 * rank + row * 4 + col) as f64
                                })
                            })
                        })
                        .collect();
                    assert_eq!(vals(a.tensor), oracle);
                    let a = rank
                        .reduce_scatter(1, Reduction::Sum, input(), TIMEOUT)
                        .unwrap();
                    assert_eq!(a.tensor.shape(), &[3, 1]);
                    assert_eq!(
                        vals(a.tensor),
                        (0..3)
                            .map(|i| (400 * generation + 60 + 4 * (i * 4 + r)) as f64)
                            .collect::<Vec<_>>()
                    );
                    let root = generation % 4;
                    let a = rank
                        .broadcast(root, (r == root).then(input), TIMEOUT)
                        .unwrap();
                    assert_eq!(
                        vals(a.tensor),
                        (0..12)
                            .map(|i| (100 * generation + 10 * root + i) as f64)
                            .collect::<Vec<_>>()
                    );
                }
                assert_eq!(rank.sequence(), 96);
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(group.terminal_error().unwrap(), None);
}
#[test]
fn native_f32_rank_order_and_typed_views() {
    let (_group, ranks) = CpuGroup::new(3, Limits::default()).unwrap();
    let threads: Vec<_> = ranks
        .into_iter()
        .map(|mut rank| {
            thread::spawn(move || {
                let r = rank.id();
                let v = [1e20_f32, -1e20_f32, 1.];
                let a = Tensor::from_f32(vec![v[r]; 6], &[2, 3]).unwrap();
                let a = a.transpose(0, 1).unwrap();
                let x = rank.all_reduce(Reduction::Sum, a, TIMEOUT).unwrap().tensor;
                assert_eq!(x.dtype(), DType::F32);
                assert_eq!(x.shape(), &[3, 2]);
                assert_eq!(vals(x), vec![1.; 6]); // exact ascending rank order
                for (red, expected) in [
                    (Reduction::Product, 6.),
                    (Reduction::Minimum, 1.),
                    (Reduction::Maximum, 3.),
                ] {
                    let x = rank
                        .all_reduce(red, tensor(vec![(r + 1) as f64], &[]), TIMEOUT)
                        .unwrap()
                        .tensor;
                    assert_eq!(x.shape(), &[] as &[usize]);
                    assert_eq!(vals(x), vec![expected]);
                }
                let x = rank
                    .all_gather(0, tensor(vec![], &[0, 3]), TIMEOUT)
                    .unwrap()
                    .tensor;
                assert_eq!(x.shape(), &[0, 3]);
                let x = rank
                    .reduce_scatter(0, Reduction::Sum, tensor(vec![], &[0, 3]), TIMEOUT)
                    .unwrap()
                    .tensor;
                assert_eq!(x.shape(), &[0, 3]);
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
}
#[test]
fn timeout_abort_and_rank_drop_propagate_identically() {
    let (group, mut ranks) = CpuGroup::new(2, Limits::default()).unwrap();
    let mut a = ranks.remove(0);
    assert_eq!(
        a.all_reduce(
            Reduction::Sum,
            tensor(vec![1.], &[1]),
            Duration::from_millis(30)
        )
        .unwrap_err(),
        Error::Timeout
    );
    assert_eq!(group.terminal_error().unwrap(), Some(Error::Timeout));
    assert_eq!(
        ranks[0]
            .all_reduce(Reduction::Sum, tensor(vec![2.], &[1]), TIMEOUT)
            .unwrap_err(),
        Error::Timeout
    );
    let (group, mut ranks) = CpuGroup::new(2, Limits::default()).unwrap();
    let mut a = ranks.remove(0);
    let t = thread::spawn(move || {
        a.broadcast(0, Some(tensor(vec![2.], &[1])), TIMEOUT)
            .unwrap_err()
    });
    group.cancel().unwrap();
    assert_eq!(t.join().unwrap(), Error::Cancelled);
    assert_eq!(
        ranks[0].broadcast(0, None, TIMEOUT).unwrap_err(),
        Error::Cancelled
    );
    let (group, mut ranks) = CpuGroup::new(2, Limits::default()).unwrap();
    let mut a = ranks.remove(0);
    let t = thread::spawn(move || {
        a.all_reduce(Reduction::Sum, tensor(vec![1.], &[1]), TIMEOUT)
            .unwrap_err()
    });
    drop(ranks);
    assert_eq!(t.join().unwrap(), Error::RankDropped(1));
    assert_eq!(group.terminal_error().unwrap(), Some(Error::RankDropped(1)));
}
#[test]
fn mismatches_nonfinite_resource_limits_terminally_reject_all_ranks() {
    for case in 0..8 {
        let limits = match case {
            4 => Limits {
                max_input_bytes: 8,
                ..Default::default()
            },
            5 => Limits {
                max_output_bytes: 20,
                ..Default::default()
            },
            6 => Limits {
                max_retained_input_bytes: 8,
                ..Default::default()
            },
            7 => Limits {
                max_work: 1,
                ..Default::default()
            },
            _ => Limits::default(),
        };
        let (group, ranks) = CpuGroup::new(2, limits).unwrap();
        let expected = match case {
            0 | 1 => Error::Mismatch,
            2 => Error::NonFinite,
            3 => Error::Invalid("reduce-scatter axis not divisible by world size"),
            4 => Error::Limit("collective input bytes"),
            5 => Error::Limit("aggregate output bytes"),
            6 => Error::Limit("retained input handles"),
            _ => Error::Limit("collective work"),
        };
        let threads: Vec<_> = ranks
            .into_iter()
            .map(|mut rank| {
                thread::spawn(move || {
                    let r = rank.id();
                    let input = tensor(vec![1.; 2], &[2]);
                    let result = match case {
                        0 if r == 1 => rank.all_gather(0, input, TIMEOUT),
                        0 => rank.all_reduce(Reduction::Sum, input, TIMEOUT),
                        1 if r == 1 => rank.all_reduce(
                            Reduction::Sum,
                            Tensor::from_f32(vec![1.; 2], &[2]).unwrap(),
                            TIMEOUT,
                        ),
                        1 => rank.all_reduce(Reduction::Sum, input, TIMEOUT),
                        2 => rank.all_reduce(Reduction::Sum, tensor(vec![f64::MAX], &[1]), TIMEOUT),
                        3 => rank.reduce_scatter(
                            0,
                            Reduction::Sum,
                            tensor(vec![1.; 3], &[3]),
                            TIMEOUT,
                        ),
                        4 => rank.all_reduce(Reduction::Sum, input, TIMEOUT),
                        5 => rank.all_gather(0, input, TIMEOUT),
                        6 => rank.all_reduce(
                            Reduction::Sum,
                            input.slice(0, 0, 1, 1).unwrap(),
                            TIMEOUT,
                        ),
                        _ => rank.all_reduce(Reduction::Sum, input, TIMEOUT),
                    };
                    result.unwrap_err()
                })
            })
            .collect();
        for t in threads {
            assert_eq!(t.join().unwrap(), expected);
        }
        assert_eq!(group.terminal_error().unwrap(), Some(expected));
    }
}
#[test]
fn single_rank_broadcast_and_eager_drop() {
    let (_group, mut ranks) = CpuGroup::new(1, Limits::default()).unwrap();
    let a = ranks[0]
        .broadcast(0, Some(tensor(vec![3.], &[])), TIMEOUT)
        .unwrap();
    assert_eq!(vals(a.tensor), vec![3.]);
    let a = ranks[0]
        .reduce_scatter(0, Reduction::Maximum, tensor(vec![7., 8.], &[2]), TIMEOUT)
        .unwrap();
    assert_eq!(vals(a.tensor), vec![7., 8.]);
    assert!(CpuGroup::new(0, Limits::default()).is_err());
}
