use aixr_collective::{
    reopen_offload_generation, FsdpConfig, FsdpLayer, FsdpLimits, OffloadLimits, OptimizerOffload,
    OptimizerTier,
};
fn config() -> FsdpConfig {
    FsdpConfig {
        learning_rate: 0.012,
        beta1: 0.83,
        beta2: 0.96,
        epsilon: 1e-8,
        weight_decay: 0.025,
    }
}
fn root(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("aixr-offload-{}-{tag}", std::process::id()))
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-13 * (1. + a.abs()), "{a} != {b}");
}
fn initial(id: u64) -> aixr_collective::FsdpShard {
    FsdpLayer::new_shard(
        id,
        17,
        3,
        1,
        (0..6).map(|i| i as f64 * 0.25 - 0.4).collect(),
        config(),
        FsdpLimits::default(),
    )
    .unwrap()
    .shard()
    .clone()
}
#[test]
fn actual_async_host_file_optimizer_migration() {
    let dir = root("migration");
    let _ = std::fs::remove_dir_all(&dir);
    let limits = OffloadLimits {
        max_layer_elements: 30,
        max_host_elements: 36,
        max_file_bytes: 10000,
        ..Default::default()
    };
    let worker = OptimizerOffload::open(&dir, limits).unwrap();
    let mut independent = initial(1);
    worker
        .register(independent.clone(), OptimizerTier::File)
        .unwrap()
        .wait()
        .unwrap();
    worker
        .register(initial(2), OptimizerTier::Host)
        .unwrap()
        .wait()
        .unwrap();
    let bytes = 104 + 24 * 6;
    let stats = worker.stats().unwrap().wait().unwrap();
    assert_eq!(stats.file_bytes, bytes);
    assert_eq!(stats.host_elements, 18);
    let mut comparisons = 0;
    for step in 0..12 {
        let grad: Vec<_> = (0..6)
            .map(|i| ((i + step * 3) as f64 * 0.17).sin())
            .collect();
        // Independent layer updates can queue without waiting for previous I/O.
        let ticket = worker.update(1, step as u64, grad.clone()).unwrap();
        let other = worker.update(2, step as u64, grad.clone()).unwrap();
        let actual = ticket.wait().unwrap();
        assert!(actual.applied);
        assert_eq!(actual.step, step as u64 + 1);
        assert_eq!(other.wait().unwrap().parameters, actual.parameters);
        let c = independent.config;
        for i in 0..6 {
            let g = grad[i];
            independent.first[i] = c.beta1 * independent.first[i] + (1. - c.beta1) * g;
            independent.second[i] = c.beta2 * independent.second[i] + (1. - c.beta2) * g * g;
            let t = step as f64 + 1.;
            independent.parameters[i] = independent.parameters[i]
                * (1. - c.learning_rate * c.weight_decay)
                - c.learning_rate * (independent.first[i] / (1. - c.beta1.powf(t)))
                    / ((independent.second[i] / (1. - c.beta2.powf(t))).sqrt() + c.epsilon);
            close(actual.parameters[i], independent.parameters[i]);
            comparisons += 1;
        }
        independent.step += 1;
        let observed = worker.read(1).unwrap().wait().unwrap();
        for i in 0..6 {
            close(observed.first[i], independent.first[i]);
            close(observed.second[i], independent.second[i]);
            comparisons += 2;
        }
        if step == 3 {
            worker
                .migrate(1, 4, OptimizerTier::Host)
                .unwrap()
                .wait()
                .unwrap();
            assert_eq!(worker.stats().unwrap().wait().unwrap().host_elements, 36);
        }
        if step == 7 {
            worker
                .migrate(1, 8, OptimizerTier::File)
                .unwrap()
                .wait()
                .unwrap();
            assert_eq!(worker.stats().unwrap().wait().unwrap().host_elements, 18);
        }
    }
    let old = worker.read(1).unwrap().wait().unwrap();
    assert!(
        !worker
            .update(1, 12, vec![f64::NAN; 6])
            .unwrap()
            .wait()
            .unwrap()
            .applied
    );
    assert_eq!(worker.read(1).unwrap().wait().unwrap(), old);
    assert!(worker.update(1, 11, vec![0.; 6]).unwrap().wait().is_err());
    let stats = worker.stats().unwrap().wait().unwrap();
    assert_eq!(stats.committed_updates, 24);
    assert_eq!(stats.skipped_updates, 1);
    assert_eq!(stats.file_bytes, 10 * bytes);
    assert_eq!(stats.written_bytes, 10 * bytes);
    drop(worker);
    // All generations are real immutable files and the latest reopens after worker shutdown.
    let mut files = std::fs::read_dir(&dir)
        .unwrap()
        .map(|x| x.unwrap().path())
        .collect::<Vec<_>>();
    files.sort_by_key(|x| {
        x.file_stem()
            .unwrap()
            .to_str()
            .unwrap()
            .split('-')
            .next_back()
            .unwrap()
            .parse::<u64>()
            .unwrap()
    });
    assert_eq!(files.len(), 10);
    assert!(files.iter().all(|x| x.metadata().unwrap().len() == bytes));
    let newest = files.last().unwrap();
    assert_eq!(reopen_offload_generation(newest, limits).unwrap(), old);
    let mut data = std::fs::read(newest).unwrap();
    data[100] ^= 1;
    std::fs::write(newest, data).unwrap();
    assert!(reopen_offload_generation(newest, limits).is_err());
    println!("{comparisons} exact/tolerance scalar comparisons, {} updates, {} real file bytes, {} read bytes",stats.committed_updates,stats.written_bytes,stats.read_bytes);
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn cap_failure_preserves_current_generation() {
    let dir = root("cap");
    let _ = std::fs::remove_dir_all(&dir);
    let limits = OffloadLimits {
        queue_depth: 1,
        max_layers: 1,
        max_layer_elements: 10,
        max_host_elements: 0,
        max_file_bytes: 248,
    };
    let worker = OptimizerOffload::open(&dir, limits).unwrap();
    let s = initial(3);
    worker
        .register(s.clone(), OptimizerTier::File)
        .unwrap()
        .wait()
        .unwrap();
    assert!(worker.update(3, 0, vec![0.1; 6]).unwrap().wait().is_err());
    assert!(worker
        .migrate(3, 0, OptimizerTier::Host)
        .unwrap()
        .wait()
        .is_err());
    assert_eq!(worker.read(3).unwrap().wait().unwrap(), s);
    assert!(worker
        .register(initial(4), OptimizerTier::File)
        .unwrap()
        .wait()
        .is_err());
    assert!(worker.update(3, 0, vec![0.1; 11]).is_err());
    assert_eq!(worker.stats().unwrap().wait().unwrap().file_bytes, 248);
    drop(worker);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    std::fs::remove_dir_all(dir).unwrap();
}
