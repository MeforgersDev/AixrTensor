use aixr_memory::chunked::{
    cache::{AsyncChunkCache, CacheConfig, ReadDisposition},
    Axis, ChunkError, ChunkStore, Limits, Schema, Selection, Snapshot,
};
use std::{
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Barrier,
    },
};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "aixr-cached-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn no() -> AtomicBool {
    AtomicBool::new(false)
}

fn make(temp: &Temp, shape: Vec<u64>, chunks: Vec<u64>) -> ChunkStore {
    ChunkStore::create(
        &temp.0,
        Schema::typed(shape, chunks, 0u8),
        Limits {
            max_operation_elements: 4 << 20,
            max_operation_bytes: 64 << 20,
            ..Limits::default()
        },
    )
    .unwrap()
}

fn write_full(store: &ChunkStore, bytes: &[u8]) -> Snapshot {
    let snapshot = store.latest().unwrap();
    let mut tx = snapshot.begin();
    tx.write(&Selection::full(&snapshot.schema().shape), bytes, &no())
        .unwrap();
    tx.commit(&no()).unwrap()
}
fn config(entries: usize, bytes: usize) -> CacheConfig {
    CacheConfig {
        workers: 2,
        max_entries: entries,
        max_inflight_reads: entries.min(8),
        max_resident_bytes: bytes,
        ..CacheConfig::default()
    }
}

#[test]
fn coalesced_verified_disk_read_64_waiters_one_cancel_does_not_poison() {
    let temp = Temp::new();
    let n = 2 * 1024 * 1024;
    let store = make(&temp, vec![n as u64], vec![n as u64]);
    let data = (0..n)
        .map(|i| ((i * 31 + 17) % 251) as u8)
        .collect::<Vec<_>>();
    let snapshot = write_full(&store, &data);
    let cache = AsyncChunkCache::new(config(2, n * 2)).unwrap();
    // Every ticket is nonblocking; force one large actual hash-verifying
    // read and retain the tickets to exercise shared load ownership.
    let tickets = (0..64)
        .map(|_| cache.request_chunk(&snapshot, &[0]).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(tickets[0].disposition(), ReadDisposition::Admitted);
    assert!(tickets[1..]
        .iter()
        .any(|t| t.disposition() == ReadDisposition::Coalesced));
    let cancel = AtomicBool::new(true);
    assert!(matches!(
        tickets[17].wait(&cancel),
        Err(ChunkError::Cancelled)
    ));
    let barrier = Barrier::new(8);
    std::thread::scope(|scope| {
        let mut group = vec![];
        for worker in 0..8 {
            let (tickets, data, barrier) = (&tickets, &data, &barrier);
            group.push(scope.spawn(move || {
                barrier.wait();
                for (index, ticket) in tickets.iter().enumerate().skip(worker * 8).take(8) {
                    if index == 17 {
                        continue;
                    }
                    assert_eq!(ticket.wait(&no()).unwrap().bytes(), data);
                }
            }));
        }
        for handle in group {
            handle.join().unwrap();
        }
    });
    let stats = cache.stats().unwrap();
    assert_eq!(stats.physical_reads, 1);
    assert_eq!(stats.physical_read_bytes, n as u64);
    assert_eq!(stats.admitted_reads, 1);
    assert_eq!(stats.hits + stats.coalesced, 63);
    assert_eq!(stats.inflight_reads, 0);
    assert_eq!(stats.resident_bytes, n);
    assert_eq!(
        cache.invalidate_store(&snapshot).unwrap(),
        0,
        "tickets pin the verified buffer"
    );
    drop(tickets);
    assert_eq!(cache.invalidate_store(&snapshot).unwrap(), 1);
    assert_eq!(cache.stats().unwrap().resident_bytes, 0);
    eprintln!("coalesced actual read: 64 tickets, 63 full exact comparisons, {} physically verified bytes once, {} coalesced waiters", stats.physical_read_bytes, stats.coalesced);
}

#[test]
fn lru_pins_partial_prefetch_and_generation_content_freshness() {
    let temp = Temp::new();
    let store = make(&temp, vec![24], vec![8]);
    let before = write_full(&store, &(1..=24).collect::<Vec<u8>>());
    let cache = AsyncChunkCache::new(config(1, 8)).unwrap();
    let first = cache.request_chunk(&before, &[0]).unwrap();
    let held = first.wait(&no()).unwrap();
    drop(first);
    assert_eq!(held.bytes(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(matches!(
        cache.request_chunk(&before, &[1]),
        Err(ChunkError::Limit(_))
    ));
    let report = cache
        .prefetch(&before, &Selection::full(&[24]), &no())
        .unwrap();
    assert_eq!(report.hits, 1);
    assert_eq!(report.pressure_skipped, 2);
    drop(held);
    let second = cache.request_chunk(&before, &[1]).unwrap();
    assert_eq!(
        second.wait(&no()).unwrap().bytes(),
        &[9, 10, 11, 12, 13, 14, 15, 16]
    );
    drop(second);
    assert_eq!(cache.stats().unwrap().evictions, 1);
    let mut dirty = before.begin();
    dirty
        .write(
            &Selection(vec![Axis {
                array_axis: 0,
                start: 0,
                step: 1,
                len: 8,
            }]),
            &[90; 8],
            &no(),
        )
        .unwrap();
    let after = dirty.commit(&no()).unwrap();
    assert_eq!(after.generation(), before.generation() + 1);
    let unmodified = cache.request_chunk(&after, &[1]).unwrap();
    assert_eq!(
        unmodified.disposition(),
        ReadDisposition::Hit,
        "unchanged content digest can reuse a verified load"
    );
    assert_eq!(
        unmodified.wait(&no()).unwrap().bytes(),
        &[9, 10, 11, 12, 13, 14, 15, 16]
    );
    drop(unmodified);
    let updated = cache.request_chunk(&after, &[0]).unwrap();
    assert_eq!(updated.disposition(), ReadDisposition::Admitted);
    assert_eq!(updated.wait(&no()).unwrap().bytes(), &[90; 8]);
    drop(updated);
    let old = cache.request_chunk(&before, &[0]).unwrap();
    assert_eq!(old.wait(&no()).unwrap().bytes(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    drop(old);
    let zero = store.snapshot(0).unwrap();
    let fill = cache.request_chunk(&zero, &[1]).unwrap();
    assert_eq!(fill.disposition(), ReadDisposition::Fill);
    assert_eq!(fill.wait(&no()).unwrap().bytes(), &[0; 8]);
    assert_eq!(cache.stats().unwrap().physical_reads, 4);
    // Distinct store with same generation and identical chunk geometry.
    let other = Temp::new();
    let second_store = make(&other, vec![24], vec![8]);
    let detached = write_full(&second_store, &[55; 24]);
    let new = cache.request_chunk(&detached, &[0]).unwrap();
    assert_eq!(new.wait(&no()).unwrap().bytes(), &[55; 8]);
}

fn random(seed: &mut u64, n: u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) % n
}

#[test]
fn randomized_180_strided_permuted_reads_eviction_and_real_generation_reads() {
    let temp = Temp::new();
    let shape = [13, 17];
    let store = make(&temp, shape.to_vec(), vec![4, 5]);
    let old_data = (0..shape.iter().product::<u64>())
        .map(|i| ((i * 19 + 1) % 251) as u8)
        .collect::<Vec<_>>();
    let before = write_full(&store, &old_data);
    let cache = AsyncChunkCache::new(config(3, 60)).unwrap();
    let mut new_data = old_data.clone();
    let mut dirty = before.begin();
    let sel = Selection(vec![
        Axis {
            array_axis: 0,
            start: 3,
            step: 2,
            len: 4,
        },
        Axis {
            array_axis: 1,
            start: 16,
            step: -3,
            len: 6,
        },
    ]);
    dirty.write(&sel, &[222; 24], &no()).unwrap();
    for i in 0..4 {
        for j in 0..6 {
            new_data[(3 + i * 2) * 17 + 16 - j * 3] = 222;
        }
    }
    let after = dirty.commit(&no()).unwrap();
    let mut seed = 0x8123a1u64;
    let mut exact = 0;
    for case in 0..180 {
        let mut axes = vec![];
        for (axis, extent) in shape.iter().copied().enumerate() {
            let start = random(&mut seed, extent);
            let step = random(&mut seed, 7) as i64 - 3;
            let max_len = if step > 0 {
                (extent - 1 - start) / step as u64 + 1
            } else if step < 0 {
                start / step.unsigned_abs() + 1
            } else {
                7
            };
            axes.push(Axis {
                array_axis: axis,
                start,
                step,
                len: random(&mut seed, max_len + 1),
            });
        }
        if case % 2 == 1 {
            axes.swap(0, 1);
        }
        let (snap, dense) = if case % 3 == 0 {
            (&before, &old_data)
        } else {
            (&after, &new_data)
        };
        let selection = Selection(axes.clone());
        let (actual, stats) = snap.read_cached(&cache, &selection, &no()).unwrap();
        let mut oracle = vec![];
        for i in 0..axes[0].len {
            for j in 0..axes[1].len {
                let mut coordinate = [0usize; 2];
                for (axis, offset) in axes.iter().zip([i, j]) {
                    coordinate[axis.array_axis] =
                        (axis.start as i128 + axis.step as i128 * offset as i128) as usize;
                }
                oracle.push(dense[coordinate[0] * 17 + coordinate[1]]);
            }
        }
        assert_eq!(actual, oracle, "case {case}");
        assert_eq!(stats.logical_output_bytes, oracle.len());
        exact += oracle.len();
        let state = cache.stats().unwrap();
        assert!(state.entries <= 3);
        assert!(state.resident_bytes + state.inflight_read_bytes <= 60);
    }
    let stats = cache.stats().unwrap();
    assert!(stats.evictions > 0 && stats.hits > 0);
    assert_eq!(stats.physical_reads * 20, stats.physical_read_bytes);
    eprintln!("generation cache: 180 independent selections, {exact} exact cells, {} real reads {} bytes, {} evictions", stats.physical_reads, stats.physical_read_bytes, stats.evictions);
}

#[test]
fn staged_overlay_and_actual_async_writeback_conflicts() {
    let temp = Temp::new();
    let store = make(&temp, vec![20], vec![5]);
    let mut base = write_full(&store, &(0..20u8).collect::<Vec<_>>());
    let cache = AsyncChunkCache::new(CacheConfig {
        max_write_jobs: 2,
        max_write_bytes: 40,
        ..config(8, 40)
    })
    .unwrap();
    let mut dense = (0..20u8).collect::<Vec<_>>();
    let mut success = 0;
    for round in 0..24 {
        let mut a = cache.begin_write(&base);
        let mut b = cache.begin_write(&base);
        let s1 = Selection(vec![Axis {
            array_axis: 0,
            start: 18,
            step: -2,
            len: 8,
        }]);
        let s2 = Selection(vec![Axis {
            array_axis: 0,
            start: 4,
            step: 1,
            len: 6,
        }]);
        let pa = vec![round as u8 + 80; 8];
        let pb = vec![round as u8 + 110; 6];
        let pc = vec![round as u8 + 150; 8];
        a.stage(s1.clone(), pa.clone(), &no()).unwrap();
        a.stage(s2.clone(), pb.clone(), &no()).unwrap();
        b.stage(s1.clone(), pc.clone(), &no()).unwrap();
        let mut expected_a = dense.clone();
        let mut expected_b = dense.clone();
        for (i, &x) in pa.iter().enumerate() {
            expected_a[18 - i * 2] = x;
        }
        for (i, &x) in pb.iter().enumerate() {
            expected_a[4 + i] = x;
        }
        for (i, &x) in pc.iter().enumerate() {
            expected_b[18 - i * 2] = x;
        }
        assert_eq!(
            a.read(&cache, &Selection::full(&[20]), &no()).unwrap().0,
            expected_a
        );
        assert_eq!(
            b.read(&cache, &Selection::full(&[20]), &no()).unwrap().0,
            expected_b
        );
        let reverse = Selection(vec![Axis {
            array_axis: 0,
            start: 18,
            step: -3,
            len: 7,
        }]);
        assert_eq!(
            a.read(&cache, &reverse, &no()).unwrap().0,
            (0..7).map(|i| expected_a[18 - i * 3]).collect::<Vec<_>>()
        );
        assert_eq!(
            base.read_cached(&cache, &Selection::full(&[20]), &no())
                .unwrap()
                .0,
            dense,
            "dirty writes not visible in base"
        );
        let ta = cache.commit_async(a).unwrap();
        let tb = cache.commit_async(b).unwrap();
        let ra = ta.wait();
        let rb = tb.wait();
        let committed = match (ra, rb) {
            (Ok(x), Err(ChunkError::Conflict { .. })) => {
                dense = expected_a;
                x
            }
            (Err(ChunkError::Conflict { .. }), Ok(x)) => {
                dense = expected_b;
                x
            }
            _ => panic!("exactly one base-generation commit must win"),
        };
        assert_eq!(committed.snapshot.generation(), base.generation() + 1);
        assert!(committed.io.bytes_written > 0);
        base = committed.snapshot;
        assert_eq!(
            base.read_cached(&cache, &Selection::full(&[20]), &no())
                .unwrap()
                .0,
            dense
        );
        assert_eq!(
            store
                .latest()
                .unwrap()
                .read(&Selection::full(&[20]), &no())
                .unwrap()
                .0,
            dense
        );
        success += 1;
    }
    let stats = cache.stats().unwrap();
    assert_eq!(stats.admitted_writes, 48);
    assert_eq!(stats.committed_writes, success);
    assert_eq!(stats.failed_writes, 24);
    assert_eq!(stats.inflight_writes, 0);
    assert_eq!(stats.staged_write_bytes, 0);
    assert!(stats.peak_write_charge <= 40);
    assert!(stats.write_io.bytes_written > 0);
    eprintln!("actual async writeback: {success} commits and 24 CAS conflicts, {} physically new blob bytes in completed write calls", stats.write_io.bytes_written);
}

#[test]
fn corrupt_blob_after_invalidation_retry_and_bounded_dirty_validation() {
    let temp = Temp::new();
    let store = make(&temp, vec![8], vec![8]);
    let original = [1, 2, 3, 4, 5, 6, 7, 8];
    let snapshot = write_full(&store, &original);
    let cache = AsyncChunkCache::new(CacheConfig {
        max_write_bytes: 4,
        ..config(1, 8)
    })
    .unwrap();
    assert_eq!(
        snapshot
            .read_cached(&cache, &Selection::full(&[8]), &no())
            .unwrap()
            .0,
        original
    );
    let mut staged = cache.begin_write(&snapshot);
    assert!(staged
        .stage(Selection::full(&[8]), vec![1; 8], &no())
        .is_err());
    assert_eq!(staged.staged_bytes(), 0);
    let selection = Selection(vec![Axis {
        array_axis: 0,
        start: 1,
        step: 0,
        len: 2,
    }]);
    assert!(staged.stage(selection, vec![1; 2], &no()).is_err());
    let token = AtomicBool::new(true);
    assert!(matches!(
        staged.stage(
            Selection(vec![Axis {
                array_axis: 0,
                start: 1,
                step: 1,
                len: 1
            }]),
            vec![1],
            &token
        ),
        Err(ChunkError::Cancelled)
    ));
    let permissive = AsyncChunkCache::new(config(2, 16)).unwrap();
    let mut oversized = permissive.begin_write(&snapshot);
    oversized
        .stage(Selection::full(&[8]), vec![99; 8], &no())
        .unwrap();
    assert!(matches!(
        cache.commit_async(oversized),
        Err(ChunkError::Limit(_))
    ));
    let path = fs::read_dir(temp.0.join("chunks"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    fs::write(&path, [9; 8]).unwrap();
    // Cached snapshot retains its verified bytes until explicitly invalidated.
    assert_eq!(
        snapshot
            .read_cached(&cache, &Selection::full(&[8]), &no())
            .unwrap()
            .0,
        original
    );
    assert_eq!(cache.invalidate_store(&snapshot).unwrap(), 1);
    assert!(matches!(
        snapshot.read_cached(&cache, &Selection::full(&[8]), &no()),
        Err(ChunkError::Corrupt(_))
    ));
    assert_eq!(cache.stats().unwrap().entries, 0);
    assert_eq!(cache.stats().unwrap().failed_reads, 1);
    fs::write(&path, original).unwrap();
    assert_eq!(
        snapshot
            .read_cached(&cache, &Selection::full(&[8]), &no())
            .unwrap()
            .0,
        original
    );
    assert_eq!(cache.stats().unwrap().physical_reads, 2);
}

#[test]
fn worker_shutdown_drains_admitted_jobs_and_cancelled_write_cannot_half_publish() {
    let temp = Temp::new();
    let store = make(&temp, vec![12], vec![6]);
    let before = write_full(&store, &[1; 12]);
    let cache = AsyncChunkCache::new(config(2, 12)).unwrap();
    let read = cache.request_chunk(&before, &[0]).unwrap();
    let mut staged = cache.begin_write(&before);
    staged
        .stage(Selection::full(&[12]), vec![7; 12], &no())
        .unwrap();
    let write = cache.commit_async(staged).unwrap();
    write.cancel();
    drop(cache); // drains accepted reads/writes; tickets retain outcomes
    assert_eq!(read.wait(&no()).unwrap().bytes(), &[1; 6]);
    match write.wait() {
        Err(ChunkError::Cancelled) => {
            let latest = store.latest().unwrap();
            assert_eq!(latest.generation(), before.generation());
            assert_eq!(
                latest.read(&Selection::full(&[12]), &no()).unwrap().0,
                vec![1; 12]
            );
        }
        Ok(result) => {
            // Cancellation can arrive after actual atomic publication.
            assert_eq!(result.snapshot.generation(), before.generation() + 1);
            assert_eq!(
                result
                    .snapshot
                    .read(&Selection::full(&[12]), &no())
                    .unwrap()
                    .0,
                vec![7; 12]
            );
        }
        Err(e) => panic!("{e}"),
    }
    assert_eq!(
        before.read(&Selection::full(&[12]), &no()).unwrap().0,
        vec![1; 12]
    );
}

#[test]
fn completion_releases_worker_pin_before_next_admission() {
    let temp = Temp::new();
    let store = make(&temp, vec![16], vec![8]);
    let snapshot = write_full(&store, &(1..=16).collect::<Vec<u8>>());
    let cache = AsyncChunkCache::new(config(1, 8)).unwrap();
    for i in 0..256 {
        let coordinate = (i % 2) as u64;
        let ticket = cache.request_chunk(&snapshot, &[coordinate]).unwrap();
        assert_eq!(ticket.disposition(), ReadDisposition::Admitted);
        let lease = ticket.wait(&no()).unwrap();
        assert_eq!(lease.bytes()[0], (coordinate * 8 + 1) as u8);
        drop(ticket);
        assert!(matches!(
            cache.request_chunk(&snapshot, &[1 - coordinate]),
            Err(ChunkError::Limit(_))
        ));
        drop(lease);
        // No retry/sleep: once caller-owned state is released, the next
        // immediate request must have capacity regardless of worker scheduling.
    }
    let stats = cache.stats().unwrap();
    assert_eq!(stats.physical_reads, 256);
    assert_eq!(stats.evictions, 255);
    assert_eq!(stats.inflight_reads, 0);
}
