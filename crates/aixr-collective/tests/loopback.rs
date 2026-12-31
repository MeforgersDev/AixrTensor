use aixr_collective::{
    Error, Limits, LoopbackConfig, LoopbackCoordinator, LoopbackRank, Reduction,
};
use std::time::Duration;
const WAIT: Duration = Duration::from_secs(3);
#[test]
fn actual_loopback_allgather_reduce_and_finish() {
    let coordinator = LoopbackCoordinator::bind(3, [1; 16], LoopbackConfig::default()).unwrap();
    let addr = coordinator.address().unwrap();
    let server = std::thread::spawn(move || coordinator.run());
    std::thread::scope(|s| {
        let tasks = (0..3)
            .map(|i| {
                s.spawn(move || {
                    let mut rank =
                        LoopbackRank::connect(addr, i, 3, [1; 16], Limits::default(), WAIT)
                            .unwrap();
                    for j in 0..12 {
                        let values = [i as f64, j as f64];
                        assert_eq!(
                            rank.all_reduce(Reduction::Sum, &values, WAIT).unwrap(),
                            vec![3., 3. * j as f64]
                        );
                        assert_eq!(
                            rank.all_gather(&values, WAIT).unwrap(),
                            vec![0., j as f64, 1., j as f64, 2., j as f64]
                        );
                        let scatter = [i as f64, 1., i as f64 + 1., 2., i as f64 + 2., 3.];
                        assert_eq!(
                            rank.reduce_scatter(Reduction::Sum, &scatter, WAIT).unwrap(),
                            vec![3. + 3. * i as f64, 3. * (i + 1) as f64]
                        );
                        let root = j % 3;
                        let payload = [j as f64, root as f64, -0.];
                        let got = rank
                            .broadcast(root, 3, (i == root).then_some(payload.as_slice()), WAIT)
                            .unwrap();
                        assert_eq!(
                            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            payload.map(f64::to_bits)
                        );
                    }
                    rank.finish(WAIT).unwrap();
                })
            })
            .collect::<Vec<_>>();
        for t in tasks {
            t.join().unwrap();
        }
    });
    let stats = server.join().unwrap().unwrap();
    assert_eq!(stats.generations, 48);
    assert_eq!(
        stats.received_payload_bytes,
        24 * 3 * 2 * 8 + 12 * 3 * 6 * 8 + 12 * 3 * 8
    );
}
#[test]
fn mismatched_sizes_and_peer_disconnect_terminate_group() {
    for failure in 0..2 {
        let coordinator = LoopbackCoordinator::bind(
            2,
            [2; 16],
            LoopbackConfig {
                generation_timeout: WAIT,
                ..Default::default()
            },
        )
        .unwrap();
        let addr = coordinator.address().unwrap();
        let server = std::thread::spawn(move || coordinator.run());
        std::thread::scope(|s| {
            let a = s.spawn(move || {
                let mut rank =
                    LoopbackRank::connect(addr, 0, 2, [2; 16], Limits::default(), WAIT).unwrap();
                assert!(rank.all_reduce(Reduction::Sum, &[1.], WAIT).is_err());
            });
            let b = s.spawn(move || {
                let mut rank =
                    LoopbackRank::connect(addr, 1, 2, [2; 16], Limits::default(), WAIT).unwrap();
                if failure == 0 {
                    assert!(rank.all_reduce(Reduction::Sum, &[1., 2.], WAIT).is_err());
                } else {
                    rank.cancel_group().unwrap();
                }
            });
            a.join().unwrap();
            b.join().unwrap();
        });
        let e = server.join().unwrap().unwrap_err();
        assert!(matches!(
            e,
            Error::Mismatch | Error::Transport(_) | Error::Timeout
        ));
    }
}
#[test]
fn frame_limits_and_duplicate_rank_identity_are_strict() {
    let config = LoopbackConfig {
        limits: Limits {
            max_input_bytes: 8,
            ..Default::default()
        },
        startup_timeout: WAIT,
        generation_timeout: WAIT,
        ..Default::default()
    };
    let coordinator = LoopbackCoordinator::bind(2, [3; 16], config).unwrap();
    let addr = coordinator.address().unwrap();
    let server = std::thread::spawn(move || coordinator.run());
    std::thread::scope(|s| {
        let tasks = (0..2)
            .map(|i| {
                s.spawn(move || {
                    let mut rank =
                        LoopbackRank::connect(addr, i, 2, [3; 16], Limits::default(), WAIT)
                            .unwrap();
                    assert!(rank.all_gather(&[1., 2.], WAIT).is_err());
                })
            })
            .collect::<Vec<_>>();
        for t in tasks {
            t.join().unwrap();
        }
    });
    assert!(matches!(
        server.join().unwrap(),
        Err(Error::Limit(_)) | Err(Error::Transport(_))
    ));
}

#[test]
fn duplicate_rank_handshake_and_malformed_scatter_abort() {
    let coordinator = LoopbackCoordinator::bind(
        2,
        [8; 16],
        LoopbackConfig {
            startup_timeout: WAIT,
            ..Default::default()
        },
    )
    .unwrap();
    let addr = coordinator.address().unwrap();
    let server = std::thread::spawn(move || coordinator.run());
    std::thread::scope(|s| {
        let a = s.spawn(move || {
            assert!(LoopbackRank::connect(addr, 0, 2, [8; 16], Limits::default(), WAIT).is_err())
        });
        let b = s.spawn(move || {
            assert!(LoopbackRank::connect(addr, 0, 2, [8; 16], Limits::default(), WAIT).is_err())
        });
        a.join().unwrap();
        b.join().unwrap();
    });
    assert!(matches!(server.join().unwrap(), Err(Error::Mismatch)));
    let coordinator = LoopbackCoordinator::bind(
        2,
        [9; 16],
        LoopbackConfig {
            generation_timeout: WAIT,
            ..Default::default()
        },
    )
    .unwrap();
    let addr = coordinator.address().unwrap();
    let server = std::thread::spawn(move || coordinator.run());
    std::thread::scope(|s| {
        let workers = (0..2)
            .map(|i| {
                s.spawn(move || {
                    let mut rank =
                        LoopbackRank::connect(addr, i, 2, [9; 16], Limits::default(), WAIT)
                            .unwrap();
                    assert!(rank
                        .reduce_scatter(Reduction::Sum, &[1., 2., 3.], WAIT)
                        .is_err());
                    assert!(rank.all_gather(&[0.], WAIT).is_err());
                })
            })
            .collect::<Vec<_>>();
        for w in workers {
            w.join().unwrap();
        }
    });
    assert!(server.join().unwrap().is_err());
}

#[test]
fn generation_deadline_closes_waiting_actual_tcp_ranks() {
    let coordinator = LoopbackCoordinator::bind(
        2,
        [10; 16],
        LoopbackConfig {
            generation_timeout: Duration::from_millis(35),
            startup_timeout: WAIT,
            ..Default::default()
        },
    )
    .unwrap();
    let addr = coordinator.address().unwrap();
    let server = std::thread::spawn(move || coordinator.run());
    std::thread::scope(|s| {
        let a = s.spawn(move || {
            let mut rank =
                LoopbackRank::connect(addr, 0, 2, [10; 16], Limits::default(), WAIT).unwrap();
            assert!(rank.all_reduce(Reduction::Sum, &[1.], WAIT).is_err());
        });
        let b = s.spawn(move || {
            let mut rank =
                LoopbackRank::connect(addr, 1, 2, [10; 16], Limits::default(), WAIT).unwrap();
            std::thread::sleep(Duration::from_millis(120));
            assert!(rank.all_reduce(Reduction::Sum, &[2.], WAIT).is_err());
        });
        a.join().unwrap();
        b.join().unwrap();
    });
    assert_eq!(server.join().unwrap().unwrap_err(), Error::Timeout);
}
