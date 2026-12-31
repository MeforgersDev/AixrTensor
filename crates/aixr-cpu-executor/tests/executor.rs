use aixr_core::{DType, Tensor};
use aixr_cpu_executor::*;
use std::{
    collections::HashSet,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc, Barrier, Mutex,
    },
    thread,
    time::{Duration, Instant},
};
fn pool(workers: usize, queue_capacity: usize) -> CpuPool {
    CpuPool::new(PoolConfig {
        workers,
        queue_capacity,
    })
    .unwrap()
}
fn wait_done(p: &CpuPool) {
    let start = Instant::now();
    while p.stats().completed != p.stats().submitted {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "workers failed to drain"
        );
        thread::yield_now();
    }
}
#[test]
fn deterministic_partition_and_reuse() {
    let p = pool(3, 2);
    let seen = Arc::new(Mutex::new(HashSet::new()));
    for round in 0..4 {
        let seen = seen.clone();
        let v = p
            .map_tiles(23, 4, &CancellationToken::new(), move |t, _| {
                seen.lock().unwrap().insert(thread::current().id());
                if t.index % 2 == 0 {
                    thread::sleep(Duration::from_millis(1));
                }
                Ok((t.index, t.range().sum::<usize>() + round))
            })
            .unwrap();
        assert_eq!(
            v,
            vec![
                (0, 6 + round),
                (1, 22 + round),
                (2, 38 + round),
                (3, 54 + round),
                (4, 70 + round),
                (5, 63 + round)
            ]
        );
    }
    wait_done(&p);
    assert!(seen.lock().unwrap().len() <= 3);
    let stats = p.stats();
    assert_eq!(stats.submitted, 24);
    assert_eq!(stats.completed, 24);
    assert!(stats.peak_queued <= 2);
    assert_eq!(stats.queued, 0);
    p.shutdown().unwrap();
}
#[test]
fn actual_parallel_workers_and_queue_bound() {
    let p = pool(4, 1);
    let barrier = Arc::new(Barrier::new(4));
    let gate = barrier.clone();
    let out = p
        .map_tiles(4, 1, &CancellationToken::new(), move |t, _| {
            gate.wait();
            Ok((t.index, thread::current().id()))
        })
        .unwrap();
    assert_eq!(
        out.iter().map(|(_, id)| *id).collect::<HashSet<_>>().len(),
        4
    );
    assert_eq!(p.stats().peak_queued, 1);
}
#[test]
fn concurrent_callers_isolated_order() {
    let p = Arc::new(pool(3, 2));
    let mut handles = Vec::new();
    for run in 0..8 {
        let p = p.clone();
        handles.push(thread::spawn(move || {
            let out = p
                .map_tiles(103, 3, &CancellationToken::new(), move |tile, _| {
                    Ok(tile.range().map(|i| i + run * 1000).collect::<Vec<_>>())
                })
                .unwrap();
            assert_eq!(
                out.into_iter().flatten().collect::<Vec<_>>(),
                (0..103).map(|i| i + run * 1000).collect::<Vec<_>>()
            );
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    wait_done(&p);
    assert_eq!(p.stats().submitted, 8 * 35);
    assert!(p.stats().peak_queued <= 2);
    Arc::try_unwrap(p).ok().unwrap().shutdown().unwrap();
}
#[test]
fn panic_and_error_recovery() {
    let p = pool(3, 2);
    let alive = Arc::new(AtomicUsize::new(0));
    let active = alive.clone();
    let r = p.map_tiles(40, 1, &CancellationToken::new(), move |t, _| {
        if t.index == 2 {
            panic!("test tile panic");
        }
        active.fetch_add(1, Ordering::Relaxed);
        Ok(t.index)
    });
    assert_eq!(r.unwrap_err(), ExecutorError::TaskPanicked { tile: 2 });
    let n = alive.load(Ordering::Relaxed);
    thread::sleep(Duration::from_millis(4));
    assert_eq!(alive.load(Ordering::Relaxed), n); // no admitted callback after return
    assert_eq!(
        p.map_tiles(5, 1, &CancellationToken::new(), |t, _| Ok(t.index))
            .unwrap(),
        [0, 1, 2, 3, 4]
    );
    let error = p.map_tiles::<usize, _>(10, 1, &CancellationToken::new(), |t, _| {
        if t.index == 0 {
            thread::sleep(Duration::from_millis(3));
            Err(ExecutorError::Task("first".into()))
        } else if t.index == 1 {
            Err(ExecutorError::Task("second".into()))
        } else {
            Ok(t.index)
        }
    });
    assert_eq!(error.unwrap_err(), ExecutorError::Task("first".into()));
    wait_done(&p);
    assert_eq!(p.stats().panicked, 1);
}
#[test]
fn cancellation_before_and_during_queue_wait() {
    let p = Arc::new(pool(1, 1));
    let token = CancellationToken::new();
    token.cancel();
    assert_eq!(
        p.map_tiles(1, 1, &token, |_, _| Ok(1)).unwrap_err(),
        ExecutorError::Cancelled
    );
    assert_eq!(p.stats().submitted, 0);
    let token = CancellationToken::new();
    let copy = token.clone();
    let p2 = p.clone();
    let (tx, rx) = mpsc::channel();
    let h = thread::spawn(move || {
        p2.map_tiles(100, 1, &copy, move |t, cancel| {
            if t.index == 0 {
                tx.send(()).unwrap();
            }
            while !cancel.is_cancelled() {
                thread::sleep(Duration::from_millis(1));
            }
            cancel.check()?;
            Ok(t.index)
        })
    });
    rx.recv_timeout(Duration::from_secs(3)).unwrap();
    // Worker 0 running and exactly one queue slot. Cancelling wakes admission
    // at its timeout and pending jobs skip callbacks.
    token.cancel();
    assert_eq!(h.join().unwrap().unwrap_err(), ExecutorError::Cancelled);
    wait_done(&p);
    assert!(p.stats().submitted <= 2);
    assert_eq!(
        p.map_tiles(2, 1, &CancellationToken::new(), |t, _| Ok(t.index))
            .unwrap(),
        [0, 1]
    );
}
#[test]
fn rejection_nested_same_or_other_pool() {
    let p = Arc::new(pool(1, 1));
    let other = Arc::new(pool(1, 1));
    let same = p.clone();
    let other_copy = other.clone();
    p.map_tiles(1, 1, &CancellationToken::new(), move |_, _| {
        assert_eq!(
            same.map_tiles(1, 1, &CancellationToken::new(), |_, _| Ok(0))
                .unwrap_err(),
            ExecutorError::NestedSubmission
        );
        assert_eq!(
            other_copy
                .map_tiles(1, 1, &CancellationToken::new(), |_, _| Ok(0))
                .unwrap_err(),
            ExecutorError::NestedSubmission
        );
        Ok(())
    })
    .unwrap();
    assert_eq!(other.stats().submitted, 0);
}
#[test]
fn config_empty_extreme_tiles() {
    for cfg in [
        PoolConfig {
            workers: 0,
            queue_capacity: 1,
        },
        PoolConfig {
            workers: 257,
            queue_capacity: 1,
        },
        PoolConfig {
            workers: 1,
            queue_capacity: 0,
        },
        PoolConfig {
            workers: 1,
            queue_capacity: 1_048_577,
        },
    ] {
        assert!(CpuPool::new(cfg).is_err());
    }
    let p = pool(1, 1);
    assert!(p
        .map_tiles(1, 0, &CancellationToken::new(), |_, _| Ok(0))
        .is_err());
    assert!(p
        .map_tiles(0, 1, &CancellationToken::new(), |_, _| Ok(0))
        .unwrap()
        .is_empty());
    let v = p
        .map_tiles(
            usize::MAX,
            usize::MAX - 1,
            &CancellationToken::new(),
            |t, _| Ok((t.start, t.end)),
        )
        .unwrap();
    assert_eq!(v, [(0, usize::MAX - 1), (usize::MAX - 1, usize::MAX)]);
    let invalid = p.map_tiles(usize::MAX, 1, &CancellationToken::new(), |_, _| Ok(0usize));
    assert!(matches!(invalid, Err(ExecutorError::Allocation { .. })));
}
#[test]
fn shutdown_joins_and_releases_callbacks() {
    let p = pool(2, 1);
    let token = Arc::new(());
    let retained = token.clone();
    p.map_tiles(4, 1, &CancellationToken::new(), move |_, _| {
        let _ = &retained;
        Ok(())
    })
    .unwrap();
    p.shutdown().unwrap();
    assert_eq!(Arc::strong_count(&token), 1);
}
fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 32) % 1025) as f64 / 512. - 1.
        })
        .collect()
}
#[test]
fn native_matrix_and_reduction_oracles() {
    let token = CancellationToken::new();
    for workers in [1, 2, 5] {
        let p = pool(workers, 2);
        for (m, k, n) in [(1, 3, 7), (7, 13, 9), (17, 33, 19), (31, 9, 5)] {
            for dt in [DType::F32, DType::F64] {
                // A noncontiguous transpose is read in logical order.
                let a = Tensor::from_f64(values(m * k, 3), &[k, m])
                    .unwrap()
                    .cast(dt)
                    .unwrap()
                    .transpose(0, 1)
                    .unwrap();
                let b = Tensor::from_f64(values(k * n, 7), &[k, n])
                    .unwrap()
                    .cast(dt)
                    .unwrap();
                let av = a.to_vec_f64().unwrap();
                let bv = b.to_vec_f64().unwrap();
                let mut expected = Vec::new();
                let mut expected_sum = Vec::new();
                for i in 0..m {
                    let mut r = 0.;
                    let mut r32 = 0_f32;
                    for j in 0..k {
                        r += av[i * k + j];
                        r32 += av[i * k + j] as f32;
                    }
                    expected_sum.push(if dt == DType::F32 { r32 as f64 } else { r });
                    for j in 0..n {
                        let (mut x, mut x32) = (0., 0_f32);
                        for l in 0..k {
                            x += av[i * k + l] * bv[l * n + j];
                            x32 += av[i * k + l] as f32 * bv[l * n + j] as f32;
                        }
                        expected.push(if dt == DType::F32 { x32 as f64 } else { x });
                    }
                }
                for rows in [1, 3, 8] {
                    let out = matmul(&p, &a, &b, rows, &token).unwrap();
                    assert_eq!(out.shape(), &[m, n]);
                    assert_eq!(out.dtype(), dt);
                    assert_eq!(out.to_vec_f64().unwrap(), expected);
                    assert_eq!(
                        sum_rows(&p, &a, rows, &token)
                            .unwrap()
                            .to_vec_f64()
                            .unwrap(),
                        expected_sum
                    );
                }
            }
        }
        p.shutdown().unwrap();
    }
}
#[test]
fn tensor_empty_mixed_invalid_and_cancel() {
    let p = pool(2, 1);
    let t = CancellationToken::new();
    let a = Tensor::zeros(&[3, 0], DType::F32).unwrap();
    let b = Tensor::zeros(&[0, 5], DType::F64).unwrap();
    let c = matmul(&p, &a, &b, 2, &t).unwrap();
    assert_eq!(c.shape(), &[3, 5]);
    assert_eq!(c.dtype(), DType::F64);
    assert_eq!(c.to_vec_f64().unwrap(), [0.; 15]);
    assert_eq!(
        sum_rows(&p, &a, 1, &t).unwrap().to_vec_f32().unwrap(),
        [0.; 3]
    );
    let a = Tensor::zeros(&[0, 5], DType::F32).unwrap();
    assert_eq!(sum_rows(&p, &a, 2, &t).unwrap().shape(), &[0]);
    assert!(matmul(&p, &a, &b, 1, &t).is_err());
    assert!(sum_rows(&p, &a, 0, &t).is_err());
    t.cancel();
    assert_eq!(
        sum_rows(&p, &a, 1, &t).unwrap_err(),
        ExecutorError::Cancelled
    );
}

#[test]
fn cancellation_while_another_caller_owns_queue() {
    let p = Arc::new(pool(1, 1));
    let hold = Arc::new(Barrier::new(2));
    let hold_worker = hold.clone();
    let p1 = p.clone();
    let (entered, started) = mpsc::channel();
    let first = thread::spawn(move || {
        p1.map_tiles(2, 1, &CancellationToken::new(), move |tile, _| {
            if tile.index == 0 {
                entered.send(()).unwrap();
                hold_worker.wait();
            }
            Ok(tile.index)
        })
    });
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    let now = Instant::now();
    while p.stats().queued != 1 {
        assert!(now.elapsed() < Duration::from_secs(5));
        thread::yield_now();
    }
    let p2 = p.clone();
    let token = CancellationToken::new();
    let copy = token.clone();
    let (send, recv) = mpsc::channel();
    let second = thread::spawn(move || {
        let r = p2.map_tiles(1, 1, &copy, |_, _| Ok(7usize));
        send.send(r).unwrap();
    });
    let now = Instant::now();
    while p.stats().waiting_submitters == 0 && now.elapsed() < Duration::from_secs(5) {
        thread::yield_now();
    }
    let was_waiting = p.stats().waiting_submitters > 0;
    token.cancel();
    let result = recv.recv_timeout(Duration::from_secs(5));
    // Release the first caller even if second cancellation timed out, avoiding
    // a hanging test on a broken queue implementation.
    hold.wait();
    assert!(was_waiting, "second caller never waited on full queue");
    assert_eq!(first.join().unwrap().unwrap(), [0, 1]);
    second.join().unwrap();
    assert_eq!(result.unwrap().unwrap_err(), ExecutorError::Cancelled);
    assert_eq!(p.stats().submitted, 2);
}
