use aixr_memory::tier::*;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Barrier,
    },
};

static TEST_ID: AtomicU64 = AtomicU64::new(1);
struct Parent(PathBuf);
impl Parent {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "aixr-tier-test-{}-{}",
            std::process::id(),
            TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn child(&self) -> PathBuf {
        fs::read_dir(&self.0)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path()
    }
    fn file(&self) -> PathBuf {
        fs::read_dir(self.child())
            .unwrap()
            .map(|x| x.unwrap().path())
            .find(|p| p.extension().is_some_and(|e| e == "tier"))
            .unwrap()
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for Parent {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn f32s(n: usize) -> TierSpec {
    TierSpec {
        dtype: TierDType::F32,
        shape: vec![n],
    }
}
fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn check(lease: &TensorLease, expected: &[f32]) {
    assert_eq!(lease.data(), bytes(expected));
    for (i, &value) in expected.iter().enumerate() {
        assert_eq!(lease.read_f32(i).unwrap().to_bits(), value.to_bits());
    }
}
fn limits(resident: usize, disk: usize) -> TierLimits {
    TierLimits {
        resident_bytes: resident,
        disk_encoded_bytes: disk,
        ..Default::default()
    }
}

#[test]
fn actual_spill_backing_pending_lease_and_pressure() {
    let parent = Parent::new();
    let tier = TensorTier::new(limits(32, 1024), Some(parent.path())).unwrap();
    let a = tier
        .insert(f32s(4), &bytes(&[1., -2., 3., 4.]), TensorPolicy::Spill)
        .unwrap();
    let spec = TierSpec {
        dtype: TierDType::I64,
        shape: vec![2],
    };
    let raw: Vec<_> = [i64::MIN, 9_007_199_254_740_993i64]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let b = tier
        .insert(spec.clone(), &raw, TensorPolicy::Spill)
        .unwrap();
    let event = tier.begin_pending(&[a, a]).unwrap();
    let event2 = tier.begin_pending(&[a]).unwrap();
    let lease_b = tier.acquire(b).unwrap();
    assert_eq!(lease_b.spec(), &spec);
    let s = tier.stats().unwrap();
    assert_eq!(s.resident_capacity_bytes, 32);
    assert_eq!(s.leased_capacity_bytes, 32);
    assert_eq!(s.pending_capacity_bytes, 16);
    assert_eq!(s.pending_events, 2);
    assert!(matches!(tier.evict(a), Err(TierError::Busy)));
    assert!(matches!(tier.remove(b), Err(TierError::Busy)));
    assert!(matches!(
        tier.insert(f32s(4), &bytes(&[7.; 4]), TensorPolicy::Pinned),
        Err(TierError::ResidentPressure { .. })
    ));
    tier.complete_pending(event).unwrap();
    assert_eq!(tier.stats().unwrap().pending_capacity_bytes, 16);
    assert!(tier.complete_pending(event).is_err());
    tier.complete_pending(event2).unwrap();
    assert_eq!(tier.stats().unwrap().pending_capacity_bytes, 0);
    let c = tier
        .insert(f32s(4), &bytes(&[7.; 4]), TensorPolicy::Pinned)
        .unwrap();
    let file = parent.file();
    assert_eq!(fs::metadata(&file).unwrap().len(), 88);
    let st = tier.stats().unwrap();
    assert_eq!(st.disk_files, 1);
    assert_eq!(st.disk_payload_bytes, 16);
    assert_eq!(st.disk_encoded_bytes, 88);
    assert_eq!(st.resident_capacity_bytes, 32);
    assert_eq!(lease_b.data(), raw);
    drop(lease_b);
    let restored = tier.acquire(a).unwrap();
    check(&restored, &[1., -2., 3., 4.]);
    assert_eq!(tier.stats().unwrap().disk_files, 2);
    assert_eq!(tier.stats().unwrap().disk_reads, 1);
    assert!(matches!(tier.evict(a), Err(TierError::Busy)));
    drop(restored);
    tier.evict(a).unwrap();
    assert_eq!(
        tier.stats().unwrap().disk_writes,
        2,
        "unchanged backup reused"
    );
    let b_loaded = tier.acquire(b).unwrap();
    assert_eq!(b_loaded.data(), raw);
    drop(b_loaded);
    assert_eq!(tier.stats().unwrap().disk_reads, 2);
    tier.remove(a).unwrap();
    tier.remove(b).unwrap();
    tier.remove(c).unwrap();
    let s = tier.stats().unwrap();
    assert_eq!(s.tensors, 0);
    assert_eq!(s.disk_encoded_bytes, 0);
    assert_eq!(s.resident_capacity_bytes, 0);
    assert!(fs::read_dir(parent.child()).unwrap().next().is_none());
    println!("actual disk tier 2×16-byte payloads, 2×88-byte encoded files, exact I64, pending leases and reloaded immutable tensors");
    drop(tier);
    assert!(fs::read_dir(parent.path()).unwrap().next().is_none());
}
#[test]
fn disk_budget_rejection_does_not_lose_resident() {
    let parent = Parent::new();
    let tier = TensorTier::new(limits(16, 88), Some(parent.path())).unwrap();
    let a = tier
        .insert(f32s(4), &bytes(&[1.; 4]), TensorPolicy::Spill)
        .unwrap();
    let b = tier
        .insert(f32s(4), &bytes(&[2.; 4]), TensorPolicy::Spill)
        .unwrap();
    assert!(matches!(
        tier.insert(f32s(4), &bytes(&[3.; 4]), TensorPolicy::Spill),
        Err(TierError::DiskPressure { .. })
    ));
    let st = tier.stats().unwrap();
    assert_eq!(st.tensors, 2);
    assert_eq!(st.resident_capacity_bytes, 16);
    assert_eq!(st.disk_encoded_bytes, 88);
    check(&tier.acquire(b).unwrap(), &[2.; 4]);
    tier.remove(a).unwrap();
    let c = tier
        .insert(f32s(4), &bytes(&[3.; 4]), TensorPolicy::Spill)
        .unwrap();
    check(&tier.acquire(c).unwrap(), &[3.; 4]);
    assert_eq!(tier.stats().unwrap().disk_writes, 2);
}
#[test]
fn serialization_corruption_checksum_identity_and_backup_retention() {
    let parent = Parent::new();
    let tier = TensorTier::new(limits(32, 512), Some(parent.path())).unwrap();
    let raw = bytes(&[1., -0., 5., f32::INFINITY]);
    let key = tier.insert(f32s(4), &raw, TensorPolicy::Spill).unwrap();
    tier.evict(key).unwrap();
    let path = parent.file();
    let original = fs::read(&path).unwrap();
    // Header shape, payload and length corruptions never allocate according
    // to attacker-controlled counts nor publish a resident tensor.
    let mut malformed = original.clone();
    malformed[32] = 255;
    fs::write(&path, &malformed).unwrap();
    assert!(matches!(tier.acquire(key), Err(TierError::Corrupt(_))));
    assert_eq!(tier.stats().unwrap().resident_capacity_bytes, 0);
    let mut malformed = original.clone();
    malformed[40] ^= 1;
    let index = malformed.len() - 32;
    let digest = Sha256::digest(&malformed[..index]);
    malformed[index..].copy_from_slice(&digest);
    fs::write(&path, &malformed).unwrap();
    assert!(
        matches!(tier.acquire(key), Err(TierError::Corrupt(_))),
        "external checksum recomputation cannot change original identity"
    );
    fs::write(&path, &original[..original.len() - 1]).unwrap();
    assert!(matches!(tier.acquire(key), Err(TierError::Corrupt(_))));
    fs::write(&path, &original).unwrap();
    let lease = tier.acquire(key).unwrap();
    assert_eq!(lease.data(), raw);
    drop(lease);
    // A corrupted retained disk backup may not silently replace valid
    // resident data on next eviction.
    fs::write(&path, &malformed).unwrap();
    assert!(matches!(tier.evict(key), Err(TierError::Corrupt(_))));
    assert_eq!(tier.stats().unwrap().resident_capacity_bytes, 16);
    assert_eq!(tier.acquire(key).unwrap().data(), raw);
    fs::write(&path, original).unwrap();
    tier.evict(key).unwrap();
    assert_eq!(tier.acquire(key).unwrap().data(), raw);
    assert_eq!(tier.stats().unwrap().disk_writes, 1);
}
#[test]
fn atomic_no_clobber_and_temp_failure() {
    let parent = Parent::new();
    let tier = TensorTier::new(limits(16, 512), Some(parent.path())).unwrap();
    let a = tier
        .insert(f32s(4), &bytes(&[4.; 4]), TensorPolicy::Spill)
        .unwrap();
    let dir = parent.child();
    let final_path = dir.join("0000000000000001.tier");
    let tmp_path = dir.join("0000000000000001.tmp");
    fs::write(&final_path, b"external sentinel").unwrap();
    assert!(matches!(tier.evict(a), Err(TierError::Io(_))));
    assert_eq!(fs::read(&final_path).unwrap(), b"external sentinel");
    assert_eq!(tier.stats().unwrap().resident_capacity_bytes, 16);
    assert_eq!(tier.stats().unwrap().disk_encoded_bytes, 0);
    fs::remove_file(&final_path).unwrap();
    fs::create_dir(&tmp_path).unwrap();
    assert!(matches!(tier.evict(a), Err(TierError::Io(_))));
    assert_eq!(tier.stats().unwrap().resident_capacity_bytes, 16);
    check(&tier.acquire(a).unwrap(), &[4.; 4]);
    fs::remove_dir(&tmp_path).unwrap();
    tier.evict(a).unwrap();
    assert_eq!(tier.stats().unwrap().disk_encoded_bytes, 88);
    assert!(!tmp_path.exists());
    // A user file injected into the directory is not removed by drop.
    let unowned = dir.join("user-owned");
    fs::write(&unowned, b"leave intact").unwrap();
    drop(tier);
    assert_eq!(fs::read(&unowned).unwrap(), b"leave intact");
    assert!(!final_path.exists());
}
#[test]
fn actual_lazy_recompute_uses_native_recipe_and_releases_immutable_dependencies() {
    let tier = TensorTier::new(limits(48, 0), None).unwrap();
    let a = tier
        .register_recipe(
            f32s(4),
            Recompute::RangeF32 {
                start: -5.,
                step: 2.,
            },
        )
        .unwrap();
    let b = tier
        .register_recipe(f32s(4), Recompute::FillF32 { value: 2. })
        .unwrap();
    let c = tier
        .register_recipe(f32s(4), Recompute::AddF32 { left: a, right: b })
        .unwrap();
    let d = tier
        .register_recipe(f32s(4), Recompute::MulF32 { left: c, right: b })
        .unwrap();
    let e = tier
        .register_recipe(f32s(4), Recompute::ReluF32 { input: d })
        .unwrap();
    assert_eq!(tier.stats().unwrap().resident_capacity_bytes, 0);
    let expected: Vec<_> = (0..4)
        .map(|i| ((-5.0f64 + f64::from(i) * 2.0 + 2.0) * 2.0).max(0.) as f32)
        .collect();
    for _ in 0..6 {
        let output = tier.acquire(e).unwrap();
        check(&output, &expected);
        assert!(tier.stats().unwrap().resident_capacity_bytes <= 48);
        assert!(matches!(tier.evict(e), Err(TierError::Busy)));
        drop(output);
        tier.evict(e).unwrap();
        // Deliberately evict intermediate recipes too, causing actual
        // repeated forward computation on next acquisition.
        for key in [d, c, b, a] {
            tier.evict(key).unwrap();
        }
    }
    let st = tier.stats().unwrap();
    assert_eq!(st.recipe_executions, 30);
    assert_eq!(st.disk_files, 0);
    assert_eq!(st.resident_capacity_bytes, 0);
    assert!(st.evictions >= 30);
    assert!(!st.disk_enabled);
    assert_eq!(st.disk_free_bytes, 0);
    assert!(matches!(tier.remove(a), Err(TierError::Busy)));
    for key in [e, d, c, b, a] {
        tier.remove(key).unwrap();
    }
    assert_eq!(tier.stats().unwrap().tensors, 0);
    println!(
        "30 actual bounded recipe executions and 24 exact independently recomputed F32 outputs"
    );
}
#[test]
fn recompute_validates_depth_work_shape_foreign_and_live_pressure() {
    let tier = TensorTier::new(
        TierLimits {
            max_recompute_depth: 2,
            max_recompute_terms: 16,
            ..limits(32, 0)
        },
        None,
    )
    .unwrap();
    let other = TensorTier::new(limits(32, 0), None).unwrap();
    let a = tier
        .register_recipe(f32s(4), Recompute::FillF32 { value: 2. })
        .unwrap();
    let foreign = other
        .register_recipe(f32s(4), Recompute::FillF32 { value: 1. })
        .unwrap();
    assert!(matches!(
        tier.register_recipe(
            f32s(4),
            Recompute::AddF32 {
                left: a,
                right: foreign
            }
        ),
        Err(TierError::Foreign)
    ));
    assert!(tier
        .register_recipe(f32s(3), Recompute::ReluF32 { input: a })
        .is_err());
    let b = tier
        .register_recipe(f32s(4), Recompute::MulF32 { left: a, right: a })
        .unwrap();
    assert!(tier
        .register_recipe(f32s(4), Recompute::ReluF32 { input: b })
        .is_err());
    assert!(tier
        .register_recipe(
            f32s(9),
            Recompute::RangeF32 {
                start: 0.,
                step: 1.
            }
        )
        .is_err());
    let pinned = tier
        .insert(f32s(4), &bytes(&[9.; 4]), TensorPolicy::Pinned)
        .unwrap();
    // pinned+dependency fills the budget, so a third result cannot be
    // silently routed to disk, host swap or another execution provider.
    assert!(matches!(
        tier.acquire(b),
        Err(TierError::ResidentPressure { .. })
    ));
    assert_eq!(tier.stats().unwrap().resident_capacity_bytes, 32);
    assert_eq!(tier.stats().unwrap().recipe_executions, 1);
    assert!(matches!(tier.evict(pinned), Err(TierError::Invalid(_))));
    tier.remove(pinned).unwrap();
    check(&tier.acquire(b).unwrap(), &[4.; 4]);
}
#[test]
fn scalar_empty_bool_and_metadata_limits() {
    let tier = TensorTier::new(
        TierLimits {
            max_tensors: 3,
            max_rank: 3,
            max_axis: 10,
            max_elements: 20,
            ..limits(64, 0)
        },
        None,
    )
    .unwrap();
    assert!(tier
        .insert(
            TierSpec {
                dtype: TierDType::Bool8,
                shape: vec![2]
            },
            &[0, 2],
            TensorPolicy::Pinned
        )
        .is_err());
    assert!(tier
        .insert(
            TierSpec {
                dtype: TierDType::U8,
                shape: vec![0, usize::MAX]
            },
            &[],
            TensorPolicy::Pinned
        )
        .is_err());
    assert!(tier
        .insert(
            TierSpec {
                dtype: TierDType::U8,
                shape: vec![10, 10]
            },
            &[],
            TensorPolicy::Pinned
        )
        .is_err());
    assert!(tier
        .insert(f32s(1), &bytes(&[1.]), TensorPolicy::Spill)
        .is_err());
    let scalar = tier
        .insert(
            TierSpec {
                dtype: TierDType::I64,
                shape: vec![],
            },
            &9_007_199_254_740_993i64.to_le_bytes(),
            TensorPolicy::Pinned,
        )
        .unwrap();
    let empty = tier
        .register_recipe(
            TierSpec {
                dtype: TierDType::F32,
                shape: vec![2, 0, 3],
            },
            Recompute::FillF32 { value: 1. },
        )
        .unwrap();
    let flag = tier
        .insert(
            TierSpec {
                dtype: TierDType::Bool8,
                shape: vec![2],
            },
            &[0, 1],
            TensorPolicy::Pinned,
        )
        .unwrap();
    assert_eq!(
        tier.acquire(scalar).unwrap().data(),
        9_007_199_254_740_993i64.to_le_bytes()
    );
    assert!(tier.acquire(empty).unwrap().data().is_empty());
    assert_eq!(tier.acquire(flag).unwrap().data(), [0, 1]);
    assert!(tier
        .register_recipe(f32s(1), Recompute::FillF32 { value: 0. })
        .is_err());
    assert_eq!(tier.stats().unwrap().resident_logical_bytes, 10);
}
#[test]
fn concurrent_leases_and_atomic_pending_admission() {
    let parent = Parent::new();
    let tier = Arc::new(TensorTier::new(limits(16, 512), Some(parent.path())).unwrap());
    let a = tier
        .insert(f32s(4), &bytes(&[1.; 4]), TensorPolicy::Spill)
        .unwrap();
    let b = tier
        .insert(f32s(4), &bytes(&[2.; 4]), TensorPolicy::Spill)
        .unwrap();
    // First input loads, second input cannot be loaded while first lease
    // is held: failure publishes no pending event and releases temporary
    // leases, though actual disk/resident residency may have changed.
    assert!(tier.begin_pending(&[a, b]).is_err());
    assert_eq!(tier.stats().unwrap().pending_events, 0);
    let barrier = Arc::new(Barrier::new(4));
    let mut workers = vec![];
    for _ in 0..4 {
        let t = tier.clone();
        let barrier = barrier.clone();
        workers.push(std::thread::spawn(move || {
            let lease = t.acquire(a).unwrap();
            barrier.wait();
            assert_eq!(t.stats().unwrap().leased_capacity_bytes, 16);
            assert!(matches!(t.evict(a), Err(TierError::Busy)));
            check(&lease, &[1.; 4]);
            barrier.wait();
        }));
    }
    for w in workers {
        w.join().unwrap();
    }
    tier.evict(a).unwrap();
    check(&tier.acquire(b).unwrap(), &[2.; 4]);
    let other = TensorTier::new(limits(16, 0), None).unwrap();
    let e = tier.begin_pending(&[b]).unwrap();
    assert!(matches!(other.complete_pending(e), Err(TierError::Foreign)));
    tier.complete_pending(e).unwrap();
}
#[test]
fn explicit_lru_trim_and_bounded_recipe_depth() {
    let tier = TensorTier::new(limits(64, 0), None).unwrap();
    let a = tier
        .register_recipe(f32s(4), Recompute::FillF32 { value: 1. })
        .unwrap();
    let b = tier
        .register_recipe(f32s(4), Recompute::FillF32 { value: 2. })
        .unwrap();
    let c = tier
        .insert(f32s(4), &bytes(&[3.; 4]), TensorPolicy::Pinned)
        .unwrap();
    drop(tier.acquire(a).unwrap());
    drop(tier.acquire(b).unwrap());
    let held = tier.acquire(a).unwrap();
    assert_eq!(tier.trim_resident(32).unwrap(), 16);
    assert_eq!(tier.stats().unwrap().resident_capacity_bytes, 32);
    assert!(matches!(
        tier.trim_resident(0),
        Err(TierError::ResidentPressure { .. })
    ));
    drop(held);
    assert_eq!(tier.trim_resident(16).unwrap(), 16);
    assert_eq!(tier.stats().unwrap().resident_capacity_bytes, 16);
    assert!(tier.trim_resident(0).is_err());
    tier.remove(c).unwrap();
    assert_eq!(tier.stats().unwrap().resident_capacity_bytes, 0);
    assert!(TensorTier::new(
        TierLimits {
            max_recompute_depth: 257,
            ..limits(64, 0)
        },
        None
    )
    .is_err());
}
