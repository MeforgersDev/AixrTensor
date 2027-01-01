use aixr_collective::{
    BucketLimits, BucketOutcome, BucketPlan, GradientSlot, Limits, LoopbackConfig,
    LoopbackCoordinator, LoopbackRank, ReadyBuckets,
};
use std::{
    process::{Command, Stdio},
    time::Duration,
};
const WAIT: Duration = Duration::from_secs(20);
const TOKEN: [u8; 16] = [64; 16];
fn limits() -> BucketLimits {
    BucketLimits {
        max_slots: 3,
        max_elements: 8,
        max_contributors: 4,
        max_bucket_elements: 3,
        queue_depth: 1,
    }
}
fn plan() -> BucketPlan {
    BucketPlan::new(
        vec![
            GradientSlot {
                elements: 3,
                contributors: 2,
            },
            GradientSlot {
                elements: 2,
                contributors: 1,
            },
            GradientSlot {
                elements: 3,
                contributors: 1,
            },
        ],
        limits(),
    )
    .unwrap()
}
#[test]
#[ignore = "native process rank helper"]
fn child() {
    let addr = std::env::var("BUCKET_ADDR").unwrap().parse().unwrap();
    let id: usize = std::env::var("BUCKET_RANK").unwrap().parse().unwrap();
    let world: usize = std::env::var("BUCKET_WORLD").unwrap().parse().unwrap();
    let mut rank = LoopbackRank::connect(addr, id, world, TOKEN, Limits::default(), WAIT).unwrap();
    let cancelled = std::env::var_os("BUCKET_CANCEL").is_some();
    for iteration in 0..3 {
        let mut session = ReadyBuckets::new(rank, plan(), limits(), WAIT).unwrap();
        let empty = iteration == 2;
        let a = if empty { 0. } else { id as f64 + 1. };
        session
            .accumulate_no_sync(
                &[vec![a; 3], vec![a * 2.; 2], vec![a * 3.; 3]],
                u64::from(!empty),
            )
            .unwrap();
        assert_eq!(session.stats().unwrap().completed, 0);
        session.start_sync(u64::from(!empty)).unwrap();
        // Reversed local order among tied producers is legal.
        if id % 2 == 0 {
            session.contribute(0, 1, Some(&[a * 5.; 3])).unwrap();
            session.contribute(0, 0, Some(&[a * 4.; 3])).unwrap();
        } else {
            session.contribute(0, 0, Some(&[a * 4.; 3])).unwrap();
            session.contribute(0, 1, Some(&[a * 5.; 3])).unwrap();
        }
        assert!(session.contribute(0, 0, None).is_err());
        // Actual early reduction must finish while the two late gradients
        // are not even submitted. No partial result can be consumed yet.
        assert!(session.wait_completed(1, WAIT).unwrap());
        assert_eq!(session.stats().unwrap().completed, 1);
        if cancelled {
            session.cancel();
            return;
        }
        let late = if iteration == 1 && id == 0 {
            f64::NAN
        } else {
            a * 7.
        };
        // Late tensor ready before earlier bucket; launch cursor holds it.
        session.contribute(2, 0, Some(&[late; 3])).unwrap();
        assert_eq!(session.stats().unwrap().completed, 1);
        // Parameter unused on odd ranks during synchronized microbatch.
        let g = [a * 6.; 2];
        session
            .contribute(1, 0, if id % 2 == 0 { Some(&g) } else { None })
            .unwrap();
        let (next, out, stats) = session.finish().unwrap();
        rank = next;
        assert_eq!(stats.completed, 3);
        assert_eq!(stats.sent_elements, 8);
        assert_eq!(stats.received_elements, 8);
        if iteration == 1 {
            assert_eq!(out, BucketOutcome::SkippedOverflow);
        } else if empty {
            assert_eq!(out, BucketOutcome::EmptyBatch);
        } else {
            let BucketOutcome::Ready {
                global_samples,
                mean_gradients,
            } = out
            else {
                panic!()
            };
            assert_eq!(global_samples, 2 * world as u64);
            let total = (1..=world).sum::<usize>() as f64;
            let used = (0..world)
                .filter(|r| r % 2 == 0)
                .map(|r| r + 1)
                .sum::<usize>() as f64;
            let expected = [10. * total, 2. * total + 6. * used, 10. * total];
            for (g, e) in mean_gradients.iter().zip(expected) {
                for &x in g {
                    assert!((x - e / (2 * world) as f64).abs() < 1e-13);
                }
            }
        }
    }
    rank.finish(WAIT).unwrap();
}
fn run(world: usize, cancel: bool) {
    let coordinator = LoopbackCoordinator::bind(
        world,
        TOKEN,
        LoopbackConfig {
            startup_timeout: WAIT,
            generation_timeout: WAIT,
            ..Default::default()
        },
    )
    .unwrap();
    let addr = coordinator.address().unwrap();
    let server = std::thread::spawn(move || coordinator.run());
    let exe = std::env::current_exe().unwrap();
    let children: Vec<_> = (0..world)
        .map(|id| {
            let mut cmd = Command::new(&exe);
            cmd.args(["--ignored", "--exact", "child", "--nocapture"])
                .env("BUCKET_ADDR", addr.to_string())
                .env("BUCKET_RANK", id.to_string())
                .env("BUCKET_WORLD", world.to_string())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            if cancel {
                cmd.env("BUCKET_CANCEL", "1");
            }
            cmd.spawn().unwrap()
        })
        .collect();
    for c in children {
        let result = c.wait_with_output().unwrap();
        assert!(
            result.status.success(),
            "{} {}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let result = server.join().unwrap();
    if cancel {
        assert!(result.is_err());
    } else {
        let stats = result.unwrap();
        println!("{world} OS ranks, {} generations, {} sent / {} received bytes; first bucket completed before late gradients, late overflow discarded all results",stats.generations,stats.sent_payload_bytes,stats.received_payload_bytes);
    }
}
#[test]
fn actual_rank_background_bucket_order_no_sync_and_late_overflow() {
    for world in [2, 3, 4] {
        run(world, false);
    }
}
#[test]
fn actual_cancel_after_early_bucket() {
    run(2, true);
}
#[test]
fn plan_limits() {
    assert!(BucketPlan::new(
        vec![GradientSlot {
            elements: 4,
            contributors: 1
        }],
        limits()
    )
    .is_err());
    assert!(BucketPlan::new(
        vec![GradientSlot {
            elements: 1,
            contributors: 5
        }],
        limits()
    )
    .is_err());
}
