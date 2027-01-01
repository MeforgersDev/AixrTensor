use aixr_memory::kv::*;
use std::{
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "aixr-virtual-write-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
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
fn ctx() -> RequestContext {
    RequestContext::new(Duration::from_secs(10)).unwrap()
}
fn limits() -> VirtualWriteLimits {
    VirtualWriteLimits {
        virtual_limits: VirtualLimits {
            max_layers: 16,
            max_len: 1000,
            max_read_bytes: 1000,
        },
        max_staged_chunks: 64,
        max_staged_bytes: 4096,
        max_manifest_bytes: 64 * 1024,
    }
}
fn layer(
    source: &Arc<KvArray>,
    snapshot: &ArraySnapshot,
    source_start: usize,
    destination_start: usize,
    len: usize,
) -> Layer {
    Layer {
        source: source.clone(),
        snapshot: snapshot.clone(),
        source_start,
        destination_start,
        len,
    }
}
fn local(t: &Temp, name: &str) -> Arc<KvArray> {
    Arc::new(
        KvArray::new(
            Arc::new(LocalStore::open(&t.0, Default::default()).unwrap()),
            name,
            32,
        )
        .unwrap(),
    )
}
#[test]
fn real_cross_source_region_writes_and_shared_manifest_exact() {
    let a_dir = Temp::new();
    let b_dir = Temp::new();
    let a = local(&a_dir, "a");
    let b = local(&b_dir, "b");
    let left = (0..40).collect::<Vec<u8>>();
    let right = (100..140).collect::<Vec<u8>>();
    let aa = a.create(&left, 8, &ctx()).unwrap();
    let bb = b.create(&right, 8, &ctx()).unwrap();
    // Same source has two layers in one chunk, separated virtually by B.
    let mut v = WritableVirtualArray::new(
        24,
        255,
        vec![
            layer(&a, &aa, 0, 0, 4),
            layer(&b, &bb, 10, 4, 10),
            layer(&a, &aa, 4, 14, 4),
        ],
        limits(),
    )
    .unwrap();
    let mut expected = vec![255; 24];
    expected[..4].copy_from_slice(&left[..4]);
    expected[4..14].copy_from_slice(&right[10..20]);
    expected[14..18].copy_from_slice(&left[4..8]);
    assert_eq!(v.read_strided(0, 24, 1, &ctx()).unwrap(), expected);
    let payload = (200..216).collect::<Vec<u8>>();
    let report = v.write_region(2, &payload, &ctx()).unwrap();
    assert!(report.all_committed());
    assert_eq!(report.staged_chunks, 3);
    assert_eq!(report.staged_bytes, 24);
    assert_eq!(report.sources.len(), 2);
    let mut want_a = left.clone();
    want_a[2..4].copy_from_slice(&payload[..2]);
    want_a[4..8].copy_from_slice(&payload[12..]);
    let mut want_b = right.clone();
    want_b[10..20].copy_from_slice(&payload[2..12]);
    let anew = a.open(&ctx()).unwrap();
    let bnew = b.open(&ctx()).unwrap();
    assert_eq!(anew.manifest_generation.0, aa.manifest_generation.0 + 1);
    assert_eq!(bnew.manifest_generation.0, bb.manifest_generation.0 + 1);
    assert_eq!(a.read(&anew, ByteRange::All, &ctx()).unwrap(), want_a);
    assert_eq!(b.read(&bnew, ByteRange::All, &ctx()).unwrap(), want_b);
    assert_eq!(a.read(&aa, ByteRange::All, &ctx()).unwrap(), left);
    assert_eq!(b.read(&bb, ByteRange::All, &ctx()).unwrap(), right);
    expected[2..18].copy_from_slice(&payload);
    assert_eq!(v.read_strided(0, 24, 1, &ctx()).unwrap(), expected);
    for start in 0..18 {
        let n = (18 - start).min(3);
        let d = vec![(start * 13) as u8; n];
        assert!(v.write_region(start, &d, &ctx()).unwrap().all_committed());
        expected[start..start + n].copy_from_slice(&d);
        assert_eq!(
            v.read_strided(23, 24, -1, &ctx()).unwrap(),
            expected.iter().rev().copied().collect::<Vec<_>>()
        );
    }
    assert!(v.write_region(17, &[1, 2], &ctx()).is_err()); // gap
    assert!(v.write_region(usize::MAX, &[1, 2], &ctx()).is_err());
    println!(
        "19 staged real cross-source writes, immutable snapshots + exact independent byte oracle"
    );
}
#[test]
fn preflight_rejects_ambiguity_stale_and_capacity_without_publish() {
    let dir = Temp::new();
    let a = local(&dir, "a");
    let b = local(&dir, "b");
    let aa = a.create(&[1; 24], 8, &ctx()).unwrap();
    let bb = b.create(&[2; 24], 8, &ctx()).unwrap();
    assert!(WritableVirtualArray::new(
        16,
        0,
        vec![layer(&a, &aa, 0, 0, 10), layer(&b, &bb, 0, 6, 10)],
        limits()
    )
    .is_err());
    assert!(WritableVirtualArray::new(
        16,
        0,
        vec![layer(&a, &aa, 0, 0, 8), layer(&a, &aa, 4, 8, 8)],
        limits()
    )
    .is_err());
    let alias = local(&dir, "a");
    let alias_snapshot = alias.open(&ctx()).unwrap();
    assert!(WritableVirtualArray::new(
        16,
        0,
        vec![
            layer(&a, &aa, 0, 0, 8),
            layer(&alias, &alias_snapshot, 8, 8, 8)
        ],
        limits()
    )
    .is_err());
    let layers = vec![layer(&a, &aa, 0, 0, 8), layer(&b, &bb, 0, 8, 8)];
    assert!(WritableVirtualArray::new(
        16,
        0,
        layers.clone(),
        VirtualWriteLimits {
            max_manifest_bytes: 1,
            ..limits()
        }
    )
    .is_err());
    let mut v = WritableVirtualArray::new(
        16,
        0,
        layers.clone(),
        VirtualWriteLimits {
            max_staged_bytes: 15,
            ..limits()
        },
    )
    .unwrap();
    assert!(v.write_region(0, &[8; 16], &ctx()).is_err());
    assert_eq!(
        a.open(&ctx()).unwrap().manifest_generation,
        aa.manifest_generation
    );
    let mut v = WritableVirtualArray::new(16, 0, layers, limits()).unwrap();
    let b_next = b.write(&bb, 0, &[9], &ctx()).unwrap();
    assert!(v.write_region(0, &[7; 16], &ctx()).is_err()); // all-source preflight before stage
    assert_eq!(
        a.open(&ctx()).unwrap().manifest_generation,
        aa.manifest_generation
    );
    assert_eq!(
        b.open(&ctx()).unwrap().manifest_generation,
        b_next.manifest_generation
    );
    let cancel = ctx();
    cancel.cancellation.cancel();
    assert!(v.write_region(0, &[7], &cancel).is_err());
}
struct FaultStore {
    inner: LocalStore,
    mode: AtomicUsize, // 1 fail manifest CAS, 2 committed then unknown, 3 fail staged chunk
}
impl KvStore for FaultStore {
    fn limits(&self) -> KvLimits {
        self.inner.limits()
    }
    fn stat(&self, k: &str, c: &RequestContext) -> Result<ObjectMeta> {
        self.inner.stat(k, c)
    }
    fn read(&self, k: &str, r: ByteRange, q: Condition, c: &RequestContext) -> Result<ObjectRead> {
        self.inner.read(k, r, q, c)
    }
    fn put(&self, k: &str, d: &[u8], q: Condition, c: &RequestContext) -> Result<ObjectMeta> {
        let mode = self.mode.load(Ordering::Acquire);
        if k.ends_with("_manifest") && matches!(q, Condition::Match(_)) {
            if mode == 1 {
                return Err(KvError::Conflict {
                    actual: Some(Generation(999)),
                });
            }
            if mode == 2 {
                self.inner.put(k, d, q, c)?;
                return Err(KvError::OutcomeUnknown);
            }
        }
        if mode == 3 && k.contains("_chunk_") {
            return Err(KvError::Busy);
        }
        self.inner.put(k, d, q, c)
    }
    fn delete(&self, k: &str, q: Condition, c: &RequestContext) -> Result<Generation> {
        self.inner.delete(k, q, c)
    }
    fn list(&self, p: &str, c: &RequestContext) -> Result<Vec<ListedObject>> {
        self.inner.list(p, c)
    }
}
#[test]
fn partial_publish_and_unknown_outcomes_on_real_local_stores() {
    for mode in 1..=3 {
        let da = Temp::new();
        let db = Temp::new();
        let dc = Temp::new();
        let a = local(&da, "a");
        let c = local(&dc, "c");
        let fault = Arc::new(FaultStore {
            inner: LocalStore::open(&db.0, Default::default()).unwrap(),
            mode: AtomicUsize::new(0),
        });
        let b = Arc::new(KvArray::new(fault.clone(), "b", 32).unwrap());
        let aa = a.create(&[1; 16], 4, &ctx()).unwrap();
        let bb = b.create(&[2; 16], 4, &ctx()).unwrap();
        let cc = c.create(&[3; 16], 4, &ctx()).unwrap();
        let mut v = WritableVirtualArray::new(
            12,
            0,
            vec![
                layer(&a, &aa, 4, 0, 4),
                layer(&b, &bb, 4, 4, 4),
                layer(&c, &cc, 4, 8, 4),
            ],
            limits(),
        )
        .unwrap();
        fault.mode.store(mode, Ordering::Release);
        let result = v.write_region(0, &[9; 12], &ctx());
        let anew = a.open(&ctx()).unwrap();
        let bnew = b.open(&ctx()).unwrap();
        let cnew = c.open(&ctx()).unwrap();
        assert_eq!(cnew.manifest_generation, cc.manifest_generation); // never reached on failure
        if mode == 3 {
            assert!(matches!(result, Err(KvError::Busy)));
            assert_eq!(anew.manifest_generation, aa.manifest_generation);
            assert_eq!(bnew.manifest_generation, bb.manifest_generation);
            continue;
        }
        let report = result.unwrap();
        assert!(!report.all_committed());
        assert!(matches!(
            report.sources[0].outcome,
            SourceOutcome::Committed { .. }
        ));
        assert!(matches!(
            report.sources[2].outcome,
            SourceOutcome::NotAttempted
        ));
        assert_eq!(
            a.read(&anew, ByteRange::Exact { offset: 4, len: 4 }, &ctx())
                .unwrap(),
            [9; 4]
        );
        if mode == 1 {
            assert!(matches!(
                report.sources[1].outcome,
                SourceOutcome::Failed { .. }
            ));
            assert_eq!(bnew.manifest_generation, bb.manifest_generation);
            assert_eq!(
                v.read_strided(0, 12, 1, &ctx()).unwrap(),
                [9, 9, 9, 9, 2, 2, 2, 2, 3, 3, 3, 3]
            );
        } else {
            assert!(matches!(
                report.sources[1].outcome,
                SourceOutcome::OutcomeUnknown
            ));
            assert!(report.reconciliation_required() && v.reconciliation_required());
            assert_eq!(
                b.read(&bnew, ByteRange::Exact { offset: 4, len: 4 }, &ctx())
                    .unwrap(),
                [9; 4]
            ); // actual committed then response lost
            assert!(v.read_strided(0, 12, 1, &ctx()).is_err());
            assert!(v.write_region(0, &[0], &ctx()).is_err());
        }
    }
}
