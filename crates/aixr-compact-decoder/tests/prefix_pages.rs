#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod fixture;
use aixr_compact_decoder::{
    load_gemma, load_qwen3, Limits, PrefixLimits, PrefixSource, PrefixStore,
};
use fixture::*;
use std::path::PathBuf;

fn data() -> Vec<u8> {
    let mut f = new_family_fixture("qwen3", true, 1, 6, false);
    f.set("qwen3.context_length", Meta::U(96));
    f.encode()
}
fn tokens(n: usize, seed: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 7 + i / 3 + seed) % V).collect()
}
#[test]
fn true_reference_counted_pages_tail_forks_threaded_and_rewind() {
    let bytes = data();
    let model = load_qwen3(&bytes, &Limits::default()).unwrap();
    let prompt = tokens(35, 3);
    let mut original = model.session().unwrap();
    original.append(&prompt).unwrap();
    let base = original.page_report().unwrap();
    assert_eq!(base.page_count, 3 * L);
    assert_eq!(base.shared_pages, 0);
    assert_eq!(base.logical_payload_bytes, 35 * L * 6 * 2 * 4);
    let mut a = original.fork().unwrap();
    let mut b = original.fork().unwrap();
    assert_eq!(a.page_report().unwrap().shared_pages, base.page_count);
    let suffix_a = tokens(8, 1);
    let suffix_b = tokens(20, 5);
    let expected_a = model
        .session()
        .unwrap()
        .append(&[prompt.clone(), suffix_a.clone()].concat())
        .unwrap();
    let expected_b = model
        .session()
        .unwrap()
        .append(&[prompt.clone(), suffix_b.clone()].concat())
        .unwrap();
    let (a, b) = std::thread::scope(|scope| {
        let first = scope.spawn(move || {
            let out = a.append(&suffix_a).unwrap();
            (a, out)
        });
        let second = scope.spawn(move || {
            let out = b.append(&suffix_b).unwrap();
            (b, out)
        });
        let (a, aa) = first.join().unwrap();
        let (b, bb) = second.join().unwrap();
        assert_eq!(aa, expected_a[35..]);
        assert_eq!(bb, expected_b[35..]);
        (a, b)
    });
    // Tail copy-on-write: only original full pages stay shared.
    assert_eq!(a.page_report().unwrap().shared_pages, 2 * L);
    assert_eq!(b.page_report().unwrap().shared_pages, 2 * L);
    assert_eq!(original.position(), 35);
    let mut rew = b.fork().unwrap();
    rew.rewind(17).unwrap();
    let suffix = tokens(9, 8);
    let expected = model
        .session()
        .unwrap()
        .append(&[prompt[..17].to_vec(), suffix.clone()].concat())
        .unwrap();
    assert_eq!(rew.append(&suffix).unwrap(), expected[17..]);
    assert_eq!(b.position(), 55);
    let checkpoint = rew.snapshot(100000).unwrap();
    let mut restored = model.restore_snapshot(&checkpoint, 100000).unwrap();
    assert_eq!(rew.decode(1).unwrap(), restored.decode(1).unwrap());
    drop(a);
    drop(b);
    drop(rew);
    assert_eq!(original.page_report().unwrap().shared_pages, 0);
    original.reset();
    assert_eq!(original.page_report().unwrap().page_count, 0);
    println!("paged KV: {} shared pages, {} backing bytes, {} visible bytes; two native threaded forks + rewind + snapshot exact",base.page_count,base.backing_bytes,base.logical_payload_bytes);
}
#[test]
fn bounded_prefix_ram_disk_lru_and_exact_suffix_reuse() {
    let bytes = data();
    let model = load_qwen3(&bytes, &Limits::default()).unwrap();
    let base = std::env::temp_dir().join(format!("aixr-prefix-test-{}", std::process::id()));
    std::fs::create_dir(&base).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _clean = Cleanup(base.clone());
    let limits = PrefixLimits {
        max_ram_entries: 1,
        max_ram_bytes: 10000,
        max_disk_entries: 2,
        max_disk_bytes: 12000,
        max_prefix_tokens: 96,
    };
    let mut store = PrefixStore::with_disk(&model, limits, &base).unwrap();
    let prefix = tokens(33, 1);
    let full = [prefix.clone(), tokens(5, 2)].concat();
    let initial = store.prefill(&prefix).unwrap();
    assert_eq!(initial.source, PrefixSource::Miss);
    assert_eq!(initial.reused_tokens, 0);
    let first = store.prefill(&full).unwrap();
    assert_eq!(first.source, PrefixSource::Ram);
    assert_eq!(first.reused_tokens, 33);
    let solo = model.session().unwrap().append(&full).unwrap();
    assert_eq!(first.next_logits, *solo.last().unwrap());
    assert_eq!(first.session.position(), 38);
    let hit = store.prefill(&full).unwrap();
    assert_eq!(hit.reused_tokens, 38);
    assert_eq!(hit.next_logits, first.next_logits);
    store.release_ram().unwrap();
    assert_eq!(store.stats().ram_bytes, 0);
    let disk = store.prefill(&prefix).unwrap();
    assert_eq!(disk.source, PrefixSource::Disk);
    assert_eq!(disk.reused_tokens, 33);
    assert_eq!(disk.next_logits, initial.next_logits);
    let foreign = tokens(31, 5);
    let other = store.prefill(&foreign).unwrap();
    assert_eq!(other.source, PrefixSource::Miss);
    assert_eq!(
        other.next_logits,
        *model
            .session()
            .unwrap()
            .append(&foreign)
            .unwrap()
            .last()
            .unwrap()
    );
    for seed in [6, 7, 8, 0] {
        store.prefill(&tokens(36, seed)).unwrap();
    }
    store.release_ram().unwrap();
    let metrics = store.stats();
    assert!(metrics.disk_evictions > 0);
    assert!(metrics.ram_evictions > 0);
    assert!(
        metrics.ram_bytes <= limits.max_ram_bytes && metrics.disk_bytes <= limits.max_disk_bytes
    );
    assert!(metrics.disk_entries <= limits.max_disk_entries);
    assert_eq!(metrics.reused_tokens, 104);
    assert!(store.prefill(&[V]).is_err());
    println!("real prefix reuse/capacity: {metrics:?}");
    // Corrupt one actual spill; exact matching prompt must fail explicitly,
    // never interpret corrupted state as a cache hit.
    let dir = std::fs::read_dir(&base)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let p = entry.unwrap().path();
        let mut raw = std::fs::read(&p).unwrap();
        raw[0] ^= 1;
        std::fs::write(&p, raw).unwrap();
    }
    assert!(store.prefill(&tokens(36, 0)).is_err());
    drop(store);
    assert_eq!(std::fs::read_dir(&base).unwrap().count(), 0);
}
#[test]
fn empty_caps_and_model_numerical_policy_isolation() {
    let bytes = new_family_fixture("gemma", true, 1, 6, false).encode();
    let a = load_gemma(&bytes, &Limits::default()).unwrap();
    let b = load_gemma(&bytes, &Limits::default())
        .unwrap()
        .with_gemma_fp16_gelu()
        .unwrap();
    assert_ne!(a.identity(), b.identity());
    let mut s = a.session().unwrap();
    s.append(&TOKENS[..3]).unwrap();
    assert!(b
        .restore_snapshot(&s.snapshot(4096).unwrap(), 4096)
        .is_err());
    let mut none = PrefixStore::new(
        &a,
        PrefixLimits {
            max_ram_entries: 0,
            max_ram_bytes: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let initial = none.prefill(&TOKENS).unwrap();
    let second = none.prefill(&TOKENS).unwrap();
    assert_eq!(second.next_logits, initial.next_logits);
    assert_eq!(second.source, PrefixSource::Miss);
    assert_eq!(none.stats().refused_entries, 2);
}
