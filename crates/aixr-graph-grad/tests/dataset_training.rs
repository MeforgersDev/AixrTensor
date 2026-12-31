use aixr_graph::{
    Graph,
    schema::{FloatType, Scalar, TensorData, TensorSet},
};
use aixr_graph_grad::{
    AccumulationConfig, AccumulationLimits, BatchSample, BatchSource, DatasetConfig, DatasetLimits,
    DatasetTrainer, Error, GraphGrad, GraphOptimizer, InMemorySource, Limits, LossScaleConfig,
    ManagedStep, ManagedTrainer, Result, SgdConfig, TailPolicy, TrainingCancellation,
    TrainingPolicy,
};
use serde_json::json;
use std::sync::{Arc, Mutex};
fn value(x: f64) -> TensorData {
    TensorData {
        dtype: FloatType::F32,
        shape: vec![],
        data: vec![Scalar::Number(x)],
    }
}
fn plan() -> GraphGrad {
    let graph:Graph=serde_json::from_value(json!({
        "version":1,"inputs":[{"id":"w","shape":[],"dtype":"f32"},{"id":"x","shape":[],"dtype":"f32"}],
        "nodes":[{"id":"loss","op":"mul","inputs":["w","x"]}],"outputs":["loss"]
    })).unwrap();
    GraphGrad::compile(graph, &["w".into()], Limits::default()).unwrap()
}
fn trainer(policy: TrainingPolicy) -> ManagedTrainer {
    let parameters: TensorSet = [("w".into(), value(10.))].into();
    ManagedTrainer::new(
        plan(),
        parameters,
        AccumulationConfig {
            optimizer: GraphOptimizer::Sgd(SgdConfig {
                learning_rate: 0.125,
                weight_decay: 0.,
            }),
            clip_global_norm: None,
        },
        AccumulationLimits::default(),
        policy,
        0,
    )
    .unwrap()
}
fn sample(index: usize) -> BatchSample {
    BatchSample {
        feed: [("x".into(), value((index + 1) as f64))].into(),
        weight: (index + 1) as f64,
    }
}
#[derive(Clone, Debug)]
struct Lazy {
    reads: Arc<Mutex<Vec<usize>>>,
    fail: Option<usize>,
    identity: u64,
}
impl Lazy {
    fn new() -> Self {
        Self {
            reads: Default::default(),
            fail: None,
            identity: 7,
        }
    }
}
impl BatchSource for Lazy {
    fn sample_count(&self) -> usize {
        5
    }
    fn fingerprint(&self) -> u64 {
        self.identity
    }
    fn read(&mut self, index: usize) -> Result<BatchSample> {
        self.reads.lock().unwrap().push(index);
        if self.fail == Some(index) {
            return Err(Error::Invalid("reader failure".into()));
        }
        Ok(sample(index))
    }
}
fn config(tail: TailPolicy, seed: Option<u64>) -> DatasetConfig {
    DatasetConfig {
        microbatches_per_update: 2,
        shuffle_seed: seed,
        tail,
    }
}
fn limits() -> DatasetLimits {
    DatasetLimits {
        max_samples: 5,
        max_prefetch_windows: 2,
        max_prefetch_payload_bytes: 16,
    }
}
fn weight_mean(indices: &[usize]) -> f32 {
    let n: usize = indices.iter().map(|i| (i + 1) * (i + 1)).sum();
    let d: usize = indices.iter().map(|i| i + 1).sum();
    n as f32 / d as f32
}
#[test]
fn lazy_actual_prefetch_weighted_updates_and_tail() {
    let source = Lazy::new();
    let reads = source.reads.clone();
    let mut d = DatasetTrainer::new(
        trainer(Default::default()),
        source,
        config(TailPolicy::Keep, None),
        limits(),
    )
    .unwrap();
    let one = d.step("loss", &Default::default()).unwrap();
    assert_eq!(one.sample_indices, [0, 1]);
    assert_eq!(*reads.lock().unwrap(), vec![0, 1, 2, 3]); // actual future window prefetched
    assert_eq!(d.prefetched_windows(), 1);
    assert_eq!(d.prefetched_payload_bytes(), 8);
    let mut w = 10.0_f32;
    w -= 0.125 * weight_mean(&one.sample_indices);
    assert_eq!(d.trainer().parameters()["w"].data[0].value() as f32, w);
    for indices in [&[2, 3][..], &[4][..], &[0, 1][..]] {
        let result = d.step("loss", &Default::default()).unwrap();
        assert_eq!(result.sample_indices, indices);
        w -= 0.125 * weight_mean(indices);
        assert_eq!(d.trainer().parameters()["w"].data[0].value() as f32, w);
    }
    assert_eq!(d.position(), (1, 2));
    let mut validation = Lazy::new();
    let before = d.to_bytes().unwrap();
    let metrics = d
        .validate(&mut validation, "loss", 5, &Default::default())
        .unwrap();
    // Model evaluates in F32; each individual term is independently rounded.
    let expected = (1..=5)
        .map(|i| f64::from(w * i as f32) * i as f64)
        .sum::<f64>()
        / 15.;
    assert!((metrics.weighted_mean_loss - expected).abs() < 1e-12);
    assert_eq!(metrics.samples, 5);
    assert_eq!(d.to_bytes().unwrap(), before);
}
#[test]
fn shuffled_restore_exact_cursor_order_and_nested_optimizer() {
    let mut d = DatasetTrainer::new(
        trainer(Default::default()),
        Lazy::new(),
        config(TailPolicy::Drop, Some(0x12345678)),
        limits(),
    )
    .unwrap();
    let first = d.step("loss", &Default::default()).unwrap();
    let first_two = d.step("loss", &Default::default()).unwrap();
    let mut unique = first.sample_indices;
    unique.extend(first_two.sample_indices);
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), 4);
    assert_eq!(d.position(), (0, 4));
    let bytes = d.to_bytes().unwrap();
    let mut replay = DatasetTrainer::from_bytes(
        plan(),
        Lazy::new(),
        &bytes,
        AccumulationLimits::default(),
        DatasetLimits {
            max_prefetch_windows: 1,
            ..limits()
        },
        0,
    )
    .unwrap();
    for _ in 0..15 {
        let a = d.step("loss", &Default::default()).unwrap();
        let b = replay.step("loss", &Default::default()).unwrap();
        assert_eq!(a.sample_indices, b.sample_indices);
        assert_eq!(a.epoch, b.epoch);
        assert_eq!(d.to_bytes().unwrap(), replay.to_bytes().unwrap());
    }
    let mut source = Lazy::new();
    source.identity = 8;
    assert!(
        DatasetTrainer::from_bytes(
            plan(),
            source,
            &bytes,
            AccumulationLimits::default(),
            limits(),
            0
        )
        .is_err()
    );
    let mut corrupt = bytes.clone();
    corrupt[8 + 3 * 8..16 + 3 * 8].copy_from_slice(&0u64.to_le_bytes());
    let n = corrupt.len() - 8;
    let hash = corrupt[..n].iter().fold(0xcbf29ce484222325_u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    corrupt[n..].copy_from_slice(&hash.to_le_bytes());
    assert!(
        DatasetTrainer::from_bytes(
            plan(),
            Lazy::new(),
            &corrupt,
            AccumulationLimits::default(),
            limits(),
            0
        )
        .is_err()
    );
}
#[test]
fn cap_reader_failure_cancellation_no_cursor_progress() {
    let mut d = DatasetTrainer::new(
        trainer(Default::default()),
        Lazy::new(),
        config(TailPolicy::Keep, None),
        DatasetLimits {
            max_prefetch_payload_bytes: 7,
            ..limits()
        },
    )
    .unwrap();
    let before = d.to_bytes().unwrap();
    assert!(matches!(
        d.step("loss", &Default::default()),
        Err(Error::Limit(_))
    ));
    assert_eq!(d.to_bytes().unwrap(), before);
    let mut source = Lazy::new();
    source.fail = Some(1);
    let mut d = DatasetTrainer::new(
        trainer(Default::default()),
        source,
        config(TailPolicy::Keep, None),
        limits(),
    )
    .unwrap();
    let before = d.to_bytes().unwrap();
    assert!(d.step("loss", &Default::default()).is_err());
    assert_eq!(d.to_bytes().unwrap(), before);
    let mut d = DatasetTrainer::new(
        trainer(Default::default()),
        Lazy::new(),
        config(TailPolicy::Drop, None),
        limits(),
    )
    .unwrap();
    d.step("loss", &Default::default()).unwrap();
    d.step("loss", &Default::default()).unwrap();
    let before = d.to_bytes().unwrap();
    assert!(d.step("unknown_loss", &Default::default()).is_err());
    assert_eq!(d.to_bytes().unwrap(), before);
    let cancelled = TrainingCancellation::default();
    cancelled.cancel();
    assert!(matches!(d.step("loss", &cancelled), Err(Error::Cancelled)));
    assert_eq!(d.to_bytes().unwrap(), before);
}
#[test]
fn overflow_retry_retains_exact_window() {
    let mut s = sample(0);
    s.feed.insert("x".into(), value(2e36));
    let policy = TrainingPolicy {
        loss_scale: Some(LossScaleConfig {
            initial_exponent: 5,
            min_exponent: 0,
            max_exponent: 5,
            growth_interval: 100,
            growth_exponents: 1,
            backoff_exponents: 3,
        }),
        ..Default::default()
    };
    let make = || InMemorySource::new(vec![s.clone(), sample(1)]).unwrap();
    let mut d = DatasetTrainer::new(
        trainer(policy),
        make(),
        config(TailPolicy::Keep, None),
        limits(),
    )
    .unwrap();
    let first = d.step("loss", &Default::default()).unwrap();
    assert!(!first.cursor_advanced);
    assert!(matches!(
        first.outcome,
        ManagedStep::SkippedNonfinite { .. }
    ));
    assert_eq!(d.position(), (0, 0));
    let bytes = d.to_bytes().unwrap();
    let mut r = DatasetTrainer::from_bytes(
        plan(),
        make(),
        &bytes,
        AccumulationLimits::default(),
        limits(),
        0,
    )
    .unwrap();
    let second = r.step("loss", &Default::default()).unwrap();
    assert!(second.cursor_advanced);
    assert_eq!(second.sample_indices, first.sample_indices);
    assert_eq!(r.position(), (0, 2));
}

#[test]
fn native_json_lines_lazy_random_access_and_mutation_detection() {
    use aixr_graph_grad::{JsonLinesLimits, JsonLinesSource};
    use std::{
        fs::{self, OpenOptions},
        io::{Seek, SeekFrom, Write},
        path::PathBuf,
        time::{SystemTime, UNIX_EPOCH},
    };
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let name = format!("aixr-data-{}-{time}.jsonl", std::process::id());
    let path = Cleanup(std::env::temp_dir().join(name));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path.0)
        .unwrap();
    for i in 0..5 {
        serde_json::to_writer(&mut file, &sample(i)).unwrap();
        if i < 4 {
            file.write_all(b"\n").unwrap();
        }
    }
    file.sync_all().unwrap();
    let source = JsonLinesSource::open(
        &path.0,
        JsonLinesLimits {
            max_records: 5,
            max_record_bytes: 1024,
            max_file_bytes: 4096,
        },
    )
    .unwrap();
    assert_eq!(source.sample_count(), 5);
    let mut d = DatasetTrainer::new(
        trainer(Default::default()),
        source,
        config(TailPolicy::Keep, Some(123)),
        limits(),
    )
    .unwrap();
    d.step("loss", &Default::default()).unwrap();
    let checkpoint = d.to_bytes().unwrap();
    let source = JsonLinesSource::open(&path.0, JsonLinesLimits::default()).unwrap();
    let mut r = DatasetTrainer::from_bytes(
        plan(),
        source,
        &checkpoint,
        AccumulationLimits::default(),
        limits(),
        0,
    )
    .unwrap();
    for _ in 0..6 {
        let a = d.step("loss", &Default::default()).unwrap();
        let b = r.step("loss", &Default::default()).unwrap();
        assert_eq!(a.sample_indices, b.sample_indices);
        assert_eq!(d.to_bytes().unwrap(), r.to_bytes().unwrap());
    }
    assert!(
        JsonLinesSource::open(
            &path.0,
            JsonLinesLimits {
                max_record_bytes: 5,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        JsonLinesSource::open(
            &path.0,
            JsonLinesLimits {
                max_records: 4,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        JsonLinesSource::open(
            &path.0,
            JsonLinesLimits {
                max_file_bytes: 5,
                ..Default::default()
            }
        )
        .is_err()
    );
    let mut source = JsonLinesSource::open(&path.0, JsonLinesLimits::default()).unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    file.write_all(b" ").unwrap();
    file.sync_all().unwrap();
    assert!(source.read(0).is_err()); // same file length, changed record digest
    assert!(source.read(4).is_ok()); // untouched record still matches
}
