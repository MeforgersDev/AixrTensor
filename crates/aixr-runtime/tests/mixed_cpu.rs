use aixr_cpu_opt::{KernelPolicy, WeightSource};
use aixr_runtime::mixed_cpu::*;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Barrier,
};

fn graph() -> MixedGraph {
    MixedGraph {
        inputs: vec![GraphValue {
            width: 2,
            storage: GraphStorage::F32,
        }],
        weights: vec![GraphWeight {
            k: 2,
            n: 2,
            format: WeightFormat::F32,
        }],
        nodes: vec![MixedOp::Linear {
            input: 0,
            weight: 0,
            post_ops: vec![LinearPostOp::Bias(vec![1.0])],
        }],
        outputs: vec![1],
    }
}
fn limits() -> MixedLimits {
    MixedLimits {
        arena_capacity_bytes: 64,
        output_capacity_bytes: 64,
        max_rows: 4,
        ..Default::default()
    }
}
fn config() -> MixedHostConfig {
    MixedHostConfig {
        owned_payload_bytes: 384,
        weight_cache: WeightCacheLimits {
            payload_bytes: 64,
            ..Default::default()
        },
        max_sessions: 2,
        max_inflight_jobs: 2,
        max_retained_results: 2,
    }
}
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
#[test]
fn shared_native_weight_arena_result_budget_and_outliving_session() {
    let runtime = MixedHostRuntime::new(config()).unwrap();
    let a = runtime.open_session(graph(), limits()).unwrap();
    let b = runtime.open_session(graph(), limits()).unwrap();
    assert!(runtime.open_session(graph(), limits()).is_err());
    let h = runtime
        .publish_weight(
            1,
            1,
            WeightSource::F32 {
                k: 2,
                n: 2,
                values: &[1., 2., 3., 4.],
            },
            KernelPolicy::Scalar,
        )
        .unwrap();
    let input = bytes(&[2., 3., -1., 2.]);
    let cancel = AtomicBool::new(false);
    let first = runtime.run(a, 2, &[&input], &[h], &cancel).unwrap();
    let second = runtime.run(b, 2, &[&input], &[h], &cancel).unwrap();
    assert_eq!(first.outputs()[0].f32_values().unwrap(), [12., 17., 6., 7.]);
    assert_eq!(first.outputs()[0].bytes, second.outputs()[0].bytes);
    let s = runtime.stats().unwrap();
    assert_eq!(s.reserved_arena_capacity_bytes, 128);
    assert_eq!(s.actual_weight_cache.unwrap().repacks, 1);
    assert_eq!(s.reserved_result_capacity_bytes, 32);
    assert_eq!(s.result_count, 2);
    assert_eq!(s.inflight_jobs, 0);
    assert_eq!(s.current_reserved_bytes, 224);
    assert!(runtime.run(b, 2, &[&input], &[h], &cancel).is_err());
    runtime.close_session(a).unwrap();
    assert!(runtime.run(a, 2, &[&input], &[h], &cancel).is_err());
    assert_eq!(runtime.stats().unwrap().reserved_arena_capacity_bytes, 64);
    drop(first);
    let third = runtime.run(b, 2, &[&input], &[h], &cancel).unwrap();
    assert!(third.evidence().arena_reused);
    runtime.close_session(b).unwrap();
    assert_eq!(runtime.stats().unwrap().reserved_arena_capacity_bytes, 0);
    assert_eq!(
        second
            .retained_budget()
            .unwrap()
            .reserved_result_capacity_bytes,
        32
    );
    drop(runtime);
    assert_eq!(
        second
            .retained_budget()
            .unwrap()
            .reserved_cache_capacity_bytes,
        0
    );
    assert_eq!(
        second.outputs()[0].f32_values().unwrap(),
        [12., 17., 6., 7.]
    );
    drop(second);
    assert_eq!(third.retained_budget().unwrap().current_reserved_bytes, 16);
}
#[test]
fn shared_runtime_concurrent_sessions_cancel_foreign_and_failed_preflight() {
    let runtime = Arc::new(MixedHostRuntime::new(config()).unwrap());
    let a = runtime.open_session(graph(), limits()).unwrap();
    let b = runtime.open_session(graph(), limits()).unwrap();
    let h = runtime
        .publish_weight(
            1,
            1,
            WeightSource::F32 {
                k: 2,
                n: 2,
                values: &[1., 2., 3., 4.],
            },
            KernelPolicy::Scalar,
        )
        .unwrap();
    let other = MixedHostRuntime::new(config()).unwrap();
    let input = bytes(&[1., -2.]);
    let stop = AtomicBool::new(false);
    assert!(other.run(a, 1, &[&input], &[h], &stop).is_err());
    assert!(runtime.run(a, 1, &[&[]], &[h], &stop).is_err());
    assert_eq!(runtime.stats().unwrap().result_count, 0);
    stop.store(true, Ordering::Release);
    assert!(runtime.run(a, 1, &[&input], &[h], &stop).is_err());
    let barrier = Arc::new(Barrier::new(2));
    let mut jobs = vec![];
    for id in [a, b] {
        let r = runtime.clone();
        let b = barrier.clone();
        let x = input.clone();
        jobs.push(std::thread::spawn(move || {
            b.wait();
            r.run(id, 1, &[&x], &[h], &AtomicBool::new(false)).unwrap()
        }))
    }
    let results: Vec<_> = jobs.into_iter().map(|j| j.join().unwrap()).collect();
    for x in &results {
        assert_eq!(x.outputs()[0].f32_values().unwrap(), [-4., -5.]);
    }
    assert_eq!(
        runtime
            .stats()
            .unwrap()
            .actual_weight_cache
            .unwrap()
            .repacks,
        1
    );
    assert_eq!(runtime.stats().unwrap().reserved_result_capacity_bytes, 16);
}
#[test]
fn global_owned_capacity_rejects_before_session_or_result_allocation() {
    let r = MixedHostRuntime::new(MixedHostConfig {
        owned_payload_bytes: 150,
        ..config()
    })
    .unwrap();
    let a = r.open_session(graph(), limits()).unwrap();
    assert!(r.open_session(graph(), limits()).is_err());
    let h = r
        .publish_weight(
            1,
            1,
            WeightSource::F32 {
                k: 2,
                n: 2,
                values: &[1., 2., 3., 4.],
            },
            KernelPolicy::Scalar,
        )
        .unwrap();
    assert!(r
        .run(a, 1, &[&bytes(&[1., 2.])], &[h], &AtomicBool::new(false))
        .is_err());
    assert_eq!(r.stats().unwrap().current_reserved_bytes, 128);
    r.close_session(a).unwrap();
    assert_eq!(r.stats().unwrap().current_reserved_bytes, 64);
}
