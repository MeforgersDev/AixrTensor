#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod fixture;
use aixr_compact_decoder::{load_llama, Error, Limits};
use fixture::{fixture, K, TOKENS};
use sha2::{Digest, Sha256};
#[test]
fn native_kv_restores_without_prefill_exactly() {
    for tied in [false, true] {
        let bytes = fixture(tied, K).encode();
        let model = load_llama(&bytes, &Limits::default()).unwrap();
        for split in 0..=TOKENS.len() {
            let mut a = model.session().unwrap();
            let _ = a.append(&TOKENS[..split]).unwrap();
            let snapshot = a.snapshot(4096).unwrap();
            assert_eq!(snapshot.len(), 96 + a.cache_bytes().unwrap());
            let mut b = model.restore_snapshot(&snapshot, 4096).unwrap();
            assert_eq!(a.position(), b.position());
            assert_eq!(a.snapshot(4096).unwrap(), b.snapshot(4096).unwrap());
            assert_eq!(
                a.append(&TOKENS[split..]).unwrap(),
                b.append(&TOKENS[split..]).unwrap()
            );
            b.rewind(split).unwrap();
            assert_eq!(b.snapshot(4096).unwrap(), snapshot);
            assert_eq!(
                a.cache_bytes().unwrap(),
                model
                    .restore_snapshot(&a.snapshot(4096).unwrap(), 4096)
                    .unwrap()
                    .cache_bytes()
                    .unwrap()
            );
        }
    }
}
#[test]
fn strict_snapshot_identity_geometry_checksum_finite_and_caps() {
    let bytes = fixture(false, K).encode();
    let other_bytes = fixture(true, K).encode();
    let model = load_llama(&bytes, &Limits::default()).unwrap();
    let other = load_llama(&other_bytes, &Limits::default()).unwrap();
    let mut s = model.session().unwrap();
    s.append(&TOKENS[..3]).unwrap();
    let good = s.snapshot(4096).unwrap();
    assert!(matches!(
        other.restore_snapshot(&good, 4096),
        Err(Error::Snapshot("model identity"))
    ));
    assert!(s.snapshot(good.len() - 1).is_err());
    assert!(model.restore_snapshot(&good, good.len() - 1).is_err());
    for i in 0..good.len() {
        assert!(model.restore_snapshot(&good[..i], 4096).is_err());
    }
    for j in [0, 8, 40, 48, 56, 64, good.len() - 1] {
        let mut bad = good.clone();
        bad[j] ^= 0x80;
        assert!(model.restore_snapshot(&bad, 4096).is_err());
    }
    // Recompute valid checksum after malformed metadata or NaN injection.
    for (j, word) in [
        (40, 99u64.to_le_bytes().to_vec()),
        (48, 0u64.to_le_bytes().to_vec()),
        (56, 1u64.to_le_bytes().to_vec()),
        (64, f32::NAN.to_le_bytes().to_vec()),
    ] {
        let mut bad = good.clone();
        bad[j..j + word.len()].copy_from_slice(&word);
        let n = bad.len() - 32;
        let h = Sha256::digest(&bad[..n]);
        bad[n..].copy_from_slice(&h);
        assert!(model.restore_snapshot(&bad, 4096).is_err());
    }
}
