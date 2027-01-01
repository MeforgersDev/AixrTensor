use aixr_pipeline_runtime::{
    typed_provider::ProviderLimits,
    worker_generation::{Schedule, WorkerProperties, WorkerProvider},
};
use aixr_typed_graph as tg;
use std::{
    sync::{Arc, Barrier},
    thread,
};
fn props(workers: usize) -> WorkerProperties {
    WorkerProperties {
        workers,
        max_jobs: 64,
        max_logical_bytes: 16 * 1024 * 1024,
        cache_bytes_per_worker: 1024 * 1024,
        schedule: Schedule::Fifo,
    }
}
fn graph(n: usize) -> tg::Graph {
    serde_json::from_value(serde_json::json!({"version":1,"inputs":[{"id":"x","shape":[n],"dtype":"f64"}],"nodes":[{"id":"y","inputs":["x","x"],"op":{"kind":"float_binary","op":"add"}}],"outputs":["y"]})).unwrap()
}
fn feeds(n: usize, k: usize) -> tg::BinaryTensorSet {
    [(
        "x".into(),
        tg::BinaryLiteral {
            shape: vec![n],
            dtype: tg::DType::F64,
            bytes: (0..n)
                .flat_map(|i| ((k + i) as f64).to_le_bytes())
                .collect(),
        },
    )]
    .into_iter()
    .collect()
}
#[test]
fn actual_worker_replacement_and_old_job_drain() {
    let p = Arc::new(WorkerProvider::new(ProviderLimits::default(), props(1)).unwrap());
    let old = p.compile(graph(8192)).unwrap();
    let tickets = (0..12)
        .map(|k| {
            p.submit(&old, feeds(8192, k), tg::CancellationToken::new())
                .unwrap()
        })
        .collect::<Vec<_>>();
    let mut invalid = props(3);
    invalid.max_logical_bytes = 1;
    assert!(p.reconfigure(1, invalid).is_err());
    assert_eq!(p.properties().unwrap().generation, 1);
    let mut next = props(4);
    next.schedule = Schedule::SmallestFirst;
    assert_eq!(p.reconfigure(1, next).unwrap(), 2);
    assert!(p
        .submit(&old, feeds(8192, 0), tg::CancellationToken::new())
        .is_err());
    for (k, t) in tickets.into_iter().enumerate() {
        let result = t.wait().unwrap();
        assert_eq!((result.generation, result.worker), (1, 0));
        for (i, b) in result.output.outputs["y"]
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
        {
            assert_eq!(f64::from_le_bytes(*b), 2. * (k + i) as f64);
        }
    }
    let new = p.compile(graph(8192)).unwrap();
    let tickets = (0..36)
        .map(|k| {
            p.submit(&new, feeds(8192, k), tg::CancellationToken::new())
                .unwrap()
        })
        .collect::<Vec<_>>();
    let mut workers = std::collections::BTreeSet::new();
    for (k, t) in tickets.into_iter().enumerate() {
        let r = t.wait().unwrap();
        assert_eq!(r.generation, 2);
        workers.insert(r.worker);
        for (i, b) in r.output.outputs["y"]
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
        {
            assert_eq!(f64::from_le_bytes(*b), 2. * (k + i) as f64);
        }
    }
    assert!(workers.len() >= 2);
    let state = p.properties().unwrap();
    assert_eq!(state.completed, 36);
    assert_eq!(state.logical_bytes, 0);
    assert!(state.peak_running >= 2 && state.peak_running <= 4);
    let barrier = Arc::new(Barrier::new(9));
    let th = (0..8)
        .map(|_| {
            let (p, b) = (p.clone(), barrier.clone());
            thread::spawn(move || {
                b.wait();
                p.reconfigure(2, props(2)).is_ok()
            })
        })
        .collect::<Vec<_>>();
    barrier.wait();
    assert_eq!(
        th.into_iter()
            .map(|t| t.join().unwrap() as usize)
            .sum::<usize>(),
        1
    );
    assert_eq!(p.properties().unwrap().properties.workers, 2);
    assert!(p
        .submit(&new, feeds(8192, 0), tg::CancellationToken::new())
        .is_err());
    println!("actual worker pool 1→4→2; 48 native jobs, 393216 exact values, {} distinct OS worker indices, {} peak simultaneous, 1/8 CAS winners",workers.len(),state.peak_running);
}

#[test]
fn worker_scoped_caps_foreign_and_cancelled() {
    use aixr_pipeline_runtime::worker_generation::WORKER_PROPERTIES;
    let config = WorkerProperties {
        workers: 1,
        max_jobs: 2,
        max_logical_bytes: 4096,
        cache_bytes_per_worker: 4096,
        schedule: Schedule::Fifo,
    };
    let p = WorkerProvider::new(ProviderLimits::default(), config).unwrap();
    let other = WorkerProvider::new(ProviderLimits::default(), config).unwrap();
    assert_eq!(WORKER_PROPERTIES.len(), 5);
    assert!(WORKER_PROPERTIES
        .iter()
        .all(|d| d.factory_scoped && d.generation_mutable));
    assert!(p.compile(graph(1024)).is_err());
    let plan = p.compile(graph(8)).unwrap();
    assert!(other
        .submit(&plan, feeds(8, 1), tg::CancellationToken::new())
        .is_err());
    let mut malformed = feeds(8, 1);
    malformed.get_mut("x").unwrap().bytes.pop();
    assert!(p
        .submit(&plan, malformed, tg::CancellationToken::new())
        .is_err());
    let c = tg::CancellationToken::new();
    c.cancel();
    assert!(p.submit(&plan, feeds(8, 1), c).is_err());
    assert_eq!(p.properties().unwrap().admitted, 0);
    let out = p
        .submit(&plan, feeds(8, 1), tg::CancellationToken::new())
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(out.output.outputs["y"].bytes.len(), 64);
    let s = p.properties().unwrap();
    assert_eq!(s.admitted, 1);
    assert_eq!(s.completed, 1);
    assert_eq!(s.logical_bytes, 0);
}
