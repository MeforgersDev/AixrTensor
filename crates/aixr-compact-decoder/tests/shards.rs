#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod fixture;
use aixr_compact_decoder::{load_qwen3, load_shards, Limits, StandardFamily};
use aixr_gguf::{parse_shards, MappedFiles};
use fixture::*;
use std::path::PathBuf;

#[test]
fn sharded_execution_same_logits_borrowing_and_mapped_file_lifetime() {
    let f = new_family_fixture("qwen3", true, 1, 6, false);
    let solo = f.encode();
    let split = split_fixture(&f, 4);
    let files: Vec<_> = split.iter().map(Fixture::encode).collect();
    let slices: Vec<_> = files.iter().map(Vec::as_slice).collect();
    let limits = Limits::default();
    let full = load_qwen3(&solo, &limits).unwrap();
    let baseline = full.session().unwrap().append(&TOKENS).unwrap();
    let model = load_shards(&slices, StandardFamily::Qwen3, &limits, 4).unwrap();
    assert_eq!(model.session().unwrap().append(&TOKENS).unwrap(), baseline);
    assert_eq!(model.weight_report(), full.weight_report());
    let g = parse_shards(
        &slices,
        &limits.loader.container,
        4,
        limits.loader.max_file_bytes,
    )
    .unwrap();
    assert_eq!(g.shard_count(), 4);
    for (i, part) in split.iter().enumerate() {
        for name in part.tensors.keys() {
            assert_eq!(g.tensor_shard(name).unwrap(), i);
            let bytes = g.tensor(name).unwrap().bytes();
            let start = slices[i].as_ptr() as usize;
            let actual = bytes.as_ptr() as usize;
            assert!(actual >= start && actual + bytes.len() <= start + slices[i].len());
        }
    }
    // Immutable owner-only temporary files, retained mappings borrow data
    // while the model exists. No mutation or truncation throughout lifetime.
    let base = std::env::temp_dir().join(format!("aixr-shards-{}", std::process::id()));
    std::fs::create_dir(&base).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _clean = Cleanup(base.clone());
    let paths: Vec<_> = files
        .iter()
        .enumerate()
        .map(|(i, file)| {
            let path = base.join(format!("{i}.gguf"));
            std::fs::write(&path, file).unwrap();
            path
        })
        .collect();
    let total: usize = files.iter().map(Vec::len).sum();
    let mapped = unsafe { MappedFiles::open_immutable(&paths, 4, total) }.unwrap();
    assert_eq!(mapped.byte_len(), total);
    let mapped_views = mapped.as_slices();
    let model2 = load_shards(&mapped_views, StandardFamily::Qwen3, &limits, 4).unwrap();
    assert_eq!(model2.session().unwrap().append(&TOKENS).unwrap(), baseline);
    let s = model.session().unwrap().snapshot(4096).unwrap();
    assert!(model2.restore_snapshot(&s, 4096).is_ok());
    assert!(full.restore_snapshot(&s, 4096).is_err());
    assert!(unsafe { MappedFiles::open_immutable(&paths, 4, total - 1) }.is_err());
    assert!(unsafe { MappedFiles::open_immutable(&paths, 3, total) }.is_err());
    println!("{} sharded tensors borrowed, {} file bytes actual read-only mappings, {} exact logits both routes",g.descriptors().len(),mapped.byte_len(),TOKENS.len()*V);
}
#[test]
fn reject_misordered_missing_duplicate_extra_tensor_and_corruption() {
    let f = new_family_fixture("qwen3", true, 1, 6, false);
    let split = split_fixture(&f, 3);
    let l = Limits::default();
    let check = |parts: &[Fixture]| {
        let bytes: Vec<_> = parts.iter().map(Fixture::encode).collect();
        let slices: Vec<_> = bytes.iter().map(Vec::as_slice).collect();
        load_shards(&slices, StandardFamily::Qwen3, &l, 3).is_err()
    };
    assert!(check(&split[..2]));
    let mut bad = split.clone();
    bad.swap(1, 2);
    assert!(check(&bad));
    let mut bad = split.clone();
    bad[1].set("split.count", Meta::U16(4));
    assert!(check(&bad));
    let mut bad = split.clone();
    bad[2].set("split.tensors.count", Meta::I32(12345));
    assert!(check(&bad));
    let mut bad = split.clone();
    bad[1].set("qwen3.block_count", Meta::U(2));
    assert!(check(&bad));
    let mut bad = split.clone();
    let (name, t) = bad[0].tensors.first_key_value().unwrap();
    let (name, t) = (name.clone(), t.clone());
    bad[1].tensors.insert(name, t);
    assert!(check(&bad));
    let mut bad = split.clone();
    bad[2].tensors.pop_last();
    assert!(check(&bad));
    let mut bytes: Vec<_> = split.iter().map(Fixture::encode).collect();
    let trunc = bytes[1].len() - 1;
    bytes[1].truncate(trunc);
    let slices: Vec<_> = bytes.iter().map(Vec::as_slice).collect();
    assert!(load_shards(&slices, StandardFamily::Qwen3, &l, 3).is_err());
}
