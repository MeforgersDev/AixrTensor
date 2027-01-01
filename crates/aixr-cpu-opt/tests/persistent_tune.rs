use aixr_core::DType;
use aixr_cpu_opt::{
    KernelPolicy, PersistentResidentTuner, PersistentTuneContext, PersistentTuneOrigin,
    ResidentRhs, ResidentTuneConfig,
};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

static SEQ: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "aixr-tune-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn inputs(m: usize, k: usize, n: usize) -> (Vec<u8>, ResidentRhs, Vec<f32>) {
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i * 13 % 37) as f32 - 18.) / 16.)
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|i| ((i * 7 % 31) as f32 - 15.) / 8.)
        .collect();
    let mut exact = vec![0.; m * n];
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                exact[i * n + j] += a[i * k + p] * b[p * n + j];
            }
        }
    }
    (
        a.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ResidentRhs::new(
            DType::F32,
            k,
            n,
            b.into_iter().map(f64::from),
            1 << 20,
            KernelPolicy::Auto,
        )
        .unwrap(),
        exact,
    )
}
fn config() -> ResidentTuneConfig {
    ResidentTuneConfig {
        samples: 3,
        warmups: 1,
        ..Default::default()
    }
}
fn execute(
    dir: &std::path::Path,
    ctx: &str,
    config: ResidentTuneConfig,
    m: usize,
    k: usize,
    n: usize,
) -> (PersistentTuneOrigin, String) {
    let (a, b, expected) = inputs(m, k, n);
    let mut tuner =
        PersistentResidentTuner::new(dir, PersistentTuneContext::new(ctx).unwrap(), config)
            .unwrap();
    let selection = tuner.select(&b, m, &a, 0..m * n, || false).unwrap();
    let mut out = vec![0x5a; m * n * 4];
    b.multiply_tile_algorithm(
        m,
        &a,
        0..m * n,
        &mut out,
        || false,
        selection.report.selected,
    )
    .unwrap();
    assert_eq!(
        out,
        expected
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    );
    assert_eq!(selection.report.candidates.len(), 6);
    assert!(selection
        .report
        .candidates
        .iter()
        .all(|r| r.samples_ns.len() == config.samples));
    (selection.origin, selection.sha_key)
}
#[test]
fn subprocess_cache_consumer() {
    let Some(dir) = std::env::var_os("AIXR_TUNE_TEST_CHILD_DIR") else {
        return;
    };
    let expected = std::env::var("AIXR_TUNE_TEST_CHILD_KEY").unwrap();
    let (origin, key) = execute(
        &PathBuf::from(dir),
        "power-profile-stable",
        config(),
        7,
        37,
        19,
    );
    assert_eq!(origin, PersistentTuneOrigin::Disk);
    assert_eq!(key, expected);
    println!("Cross-process native selection reused measured SHA record; 133 exact outputs");
}
#[test]
fn actual_cross_process_cache_and_invalidation() {
    let dir = Temp::new();
    let (origin, key) = execute(&dir.0, "power-profile-stable", config(), 7, 37, 19);
    assert_eq!(origin, PersistentTuneOrigin::Measured);
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "subprocess_cache_consumer", "--nocapture"])
        .env("AIXR_TUNE_TEST_CHILD_DIR", &dir.0)
        .env("AIXR_TUNE_TEST_CHILD_KEY", &key)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("133 exact outputs"));
    assert_eq!(
        execute(&dir.0, "power-profile-stable", config(), 7, 37, 19),
        (PersistentTuneOrigin::Disk, key.clone())
    );
    for (ctx, c, m, k, n) in [
        ("power-profile-changed", config(), 7, 37, 19),
        (
            "power-profile-stable",
            ResidentTuneConfig {
                samples: 5,
                ..config()
            },
            7,
            37,
            19,
        ),
        ("power-profile-stable", config(), 8, 37, 19),
        ("power-profile-stable", config(), 7, 38, 19),
        ("power-profile-stable", config(), 7, 37, 20),
    ] {
        let (origin, different) = execute(&dir.0, ctx, c, m, k, n);
        assert_eq!(origin, PersistentTuneOrigin::Measured);
        assert_ne!(different, key);
    }
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 6);
}
#[test]
fn corrupted_records_and_context_changes_never_silently_hit() {
    let dir = Temp::new();
    let (_, key) = execute(&dir.0, "ctx", config(), 3, 17, 11);
    let path = dir.0.join(format!("{key}.json"));
    let original = fs::read(&path).unwrap();
    let (a, b, _) = inputs(3, 17, 11);
    let mut tuner =
        PersistentResidentTuner::new(&dir.0, PersistentTuneContext::new("ctx").unwrap(), config())
            .unwrap();
    for payload in [
        vec![b'x'; 65537],
        b"{}".to_vec(),
        original[..original.len() / 2].to_vec(),
    ] {
        fs::write(&path, payload).unwrap();
        assert!(tuner.select(&b, 3, &a, 0..33, || false).is_err());
    }
    let mut json: serde_json::Value = serde_json::from_slice(&original).unwrap();
    json["record"]["qualified_values"] = 42.into();
    fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
    assert!(tuner.select(&b, 3, &a, 0..33, || false).is_err());
    fs::write(&path, original).unwrap();
    assert_eq!(
        tuner.select(&b, 3, &a, 0..33, || false).unwrap().origin,
        PersistentTuneOrigin::Disk
    );
    tuner.update_context(PersistentTuneContext::new("changed").unwrap());
    assert_eq!(
        tuner.select(&b, 3, &a, 0..33, || false).unwrap().origin,
        PersistentTuneOrigin::Measured
    );
    assert!(tuner.select(&b, 3, &a, 0..33, || true).is_err());
    assert!(tuner.select(&b, 3, &a, 0..34, || false).is_err());
}
#[test]
fn concurrent_publication_has_one_complete_winner_and_no_tmp_files() {
    let dir = Temp::new();
    let results = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..6)
            .map(|_| s.spawn(|| execute(&dir.0, "same", config(), 7, 31, 13)))
            .collect();
        jobs.into_iter()
            .map(|j| j.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert!(results.iter().all(|(_, k)| k == &results[0].1));
    let entries: Vec<_> = fs::read_dir(&dir.0)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].extension().unwrap(), "json");
    assert_eq!(
        execute(&dir.0, "same", config(), 7, 31, 13).0,
        PersistentTuneOrigin::Disk
    );
}
