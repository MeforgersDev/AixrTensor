use aixr_memory::chunked::*;
use std::{
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Barrier,
    },
    thread,
};
static ID: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "aixr-chunked-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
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
fn no() -> AtomicBool {
    AtomicBool::new(false)
}
fn schema(shape: Vec<u64>, chunk_shape: Vec<u64>, element: Element, fill: Vec<u8>) -> Schema {
    Schema {
        shape,
        chunk_shape,
        element,
        fill,
    }
}
fn words(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn read_words(data: &[u8]) -> Vec<i32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|s| i32::from_le_bytes(*s))
        .collect()
}
fn next(seed: &mut u64, n: u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 32) % n
}
fn coords(shape: &[u64]) -> Vec<Vec<u64>> {
    let mut out = vec![vec![]];
    for &extent in shape {
        let mut more = Vec::new();
        for prefix in out {
            for x in 0..extent {
                let mut p = prefix.clone();
                p.push(x);
                more.push(p);
            }
        }
        out = more;
    }
    out
}
fn dense_at(shape: &[u64], p: &[u64]) -> usize {
    shape
        .iter()
        .zip(p)
        .fold(0, |v, (&s, &x)| v * s as usize + x as usize)
}
fn oracle_positions(selection: &Selection) -> Vec<Vec<u64>> {
    coords(&selection.0.iter().map(|a| a.len).collect::<Vec<_>>())
        .iter()
        .map(|p| {
            let mut result = vec![0; p.len()];
            for (a, &q) in selection.0.iter().zip(p) {
                result[a.array_axis] = (a.start as i128 + a.step as i128 * q as i128) as u64;
            }
            result
        })
        .collect()
}
fn random_selection(shape: &[u64], seed: &mut u64, write: bool) -> Selection {
    let mut axes = Vec::new();
    for (axis, &s) in shape.iter().enumerate() {
        if s == 0 || next(seed, 7) == 0 {
            axes.push(Axis {
                array_axis: axis,
                start: s,
                step: 1,
                len: 0,
            });
            continue;
        }
        let start = next(seed, s);
        let step = match next(seed, if write { 4 } else { 5 }) {
            0 => 1,
            1 => -1,
            2 => 2,
            3 => -2,
            _ => 0,
        };
        let max = if step == 0 {
            5
        } else if step > 0 {
            (s - start - 1) / (step as u64) + 1
        } else {
            start / ((-step) as u64) + 1
        };
        axes.push(Axis {
            array_axis: axis,
            start,
            step,
            len: next(seed, max) + 1,
        });
    }
    for i in 0..axes.len() {
        let j = next(seed, axes.len() as u64) as usize;
        axes.swap(i, j);
    }
    Selection(axes)
}
#[test]
fn independent_dense_randomized_transactions_transforms_resize() {
    let tmp = Temp::new();
    let cancel = no();
    let mut seed = 1717;
    let mut checked = 0;
    let mut written = 0;
    let mut operations = 0;
    for (case, rank) in [0usize, 1, 2, 3, 4, 5].into_iter().enumerate() {
        let mut shape = (0..rank)
            .map(|_| next(&mut seed, 4) + 2)
            .collect::<Vec<_>>();
        let chunks = (0..rank)
            .map(|_| next(&mut seed, 3) + 1)
            .collect::<Vec<_>>();
        let store = ChunkStore::create(
            tmp.0.join(case.to_string()),
            schema(shape.clone(), chunks, Element::I32, words(&[-7])),
            Limits::default(),
        )
        .unwrap();
        let mut dense = vec![-7; coords(&shape).len()];
        let mut current = store.latest().unwrap();
        for generation in 1..=24 {
            let old = current.clone();
            let old_dense = dense.clone();
            let old_shape = shape.clone();
            let mut tx = current.begin();
            for _ in 0..3 {
                let sel = random_selection(&shape, &mut seed, true);
                let positions = oracle_positions(&sel);
                let payload = positions
                    .iter()
                    .map(|_| next(&mut seed, 10_000) as i32 - 5000)
                    .collect::<Vec<_>>();
                tx.write(&sel, &words(&payload), &cancel).unwrap();
                for (p, v) in positions.iter().zip(payload) {
                    dense[dense_at(&shape, p)] = v;
                    written += 1;
                }
                let sel = random_selection(&shape, &mut seed, false);
                let expect = oracle_positions(&sel)
                    .iter()
                    .map(|p| dense[dense_at(&shape, p)])
                    .collect::<Vec<_>>();
                let got = tx.read(&sel, &cancel).unwrap();
                assert_eq!(read_words(&got.0), expect);
                checked += expect.len();
                operations += 2;
            }
            if rank > 0 && generation % 3 == 0 {
                let axis = next(&mut seed, rank as u64) as usize;
                let mut new_shape = shape.clone();
                new_shape[axis] = next(&mut seed, 6);
                let next_dense = coords(&new_shape)
                    .iter()
                    .map(|p| {
                        if p.iter().zip(&shape).all(|(&x, &s)| x < s) {
                            dense[dense_at(&shape, p)]
                        } else {
                            -7
                        }
                    })
                    .collect::<Vec<_>>();
                tx.resize(new_shape.clone(), &cancel).unwrap();
                shape = new_shape;
                dense = next_dense;
                operations += 1;
            }
            current = tx.commit(&cancel).unwrap();
            assert_eq!(current.generation(), generation);
            let (data, stats) = current.read(&Selection::full(&shape), &cancel).unwrap();
            assert_eq!(read_words(&data), dense);
            assert_eq!(
                stats.bytes_read,
                stats.chunks_loaded * current.schema().chunk_shape.iter().product::<u64>() * 4
            );
            assert_eq!(
                read_words(&old.read(&Selection::full(&old_shape), &cancel).unwrap().0),
                old_dense
            );
            let reopened =
                ChunkStore::open(tmp.0.join(case.to_string()), Limits::default()).unwrap();
            assert_eq!(
                read_words(
                    &reopened
                        .latest()
                        .unwrap()
                        .read(&Selection::full(&shape), &cancel)
                        .unwrap()
                        .0
                ),
                dense
            );
            checked += 2 * dense.len() + old_dense.len();
        }
    }
    println!("dense independent oracle: {operations} operations {written} written scalars {checked} exact read scalars, 144 committed generations");
}
#[test]
fn concurrent_conflicting_publication_and_visibility() {
    let tmp = Temp::new();
    let s = ChunkStore::create(
        &tmp.0,
        schema(vec![8, 8], vec![2, 2], Element::I32, words(&[0])),
        Limits::default(),
    )
    .unwrap();
    let baseline = s.latest().unwrap();
    let barrier = Arc::new(Barrier::new(9));
    let mut workers = vec![];
    for v in 1..=8 {
        let old = baseline.clone();
        let b = barrier.clone();
        workers.push(thread::spawn(move || {
            let mut tx = old.begin();
            tx.write(&Selection::full(&[8, 8]), &words(&[v; 64]), &no())
                .unwrap();
            b.wait();
            (v, tx.commit(&no()))
        }));
    }
    barrier.wait();
    let mut success = 0;
    let mut conflicts = 0;
    let mut chosen = 0;
    for t in workers {
        let (v, r) = t.join().unwrap();
        match r {
            Ok(snap) => {
                success += 1;
                chosen = v;
                assert_eq!(snap.generation(), 1);
            }
            Err(ChunkError::Conflict {
                expected: 0,
                actual: 1,
            }) => conflicts += 1,
            Err(e) => panic!("{e}"),
        }
    }
    assert_eq!((success, conflicts), (1, 7));
    assert_eq!(
        read_words(
            &s.latest()
                .unwrap()
                .read(&Selection::full(&[8, 8]), &no())
                .unwrap()
                .0
        ),
        vec![chosen; 64]
    );
    assert_eq!(
        read_words(&baseline.read(&Selection::full(&[8, 8]), &no()).unwrap().0),
        vec![0; 64]
    );
    let mut removed = 0;
    loop {
        let n = s.recover_exclusive(2).unwrap();
        removed += n;
        if n == 0 {
            break;
        }
    }
    assert_eq!(removed, 7);
    assert_eq!(s.latest().unwrap().stats().unwrap().all_blob_bytes, 16);
    println!("8 concurrent independent transactions: 1 complete, 7 generation conflicts, 7 abandoned blobs recovered");
}
#[test]
fn fault_boundaries_and_process_exit() {
    let tmp = Temp::new();
    let s = ChunkStore::create(
        &tmp.0,
        schema(vec![4, 4], vec![2, 2], Element::I32, words(&[0])),
        Limits::default(),
    )
    .unwrap();
    let full = Selection::full(&[4, 4]);
    let base = s.latest().unwrap();
    let mut t = base.begin();
    t.write(&full, &words(&[1; 16]), &no()).unwrap();
    assert!(matches!(
        t.commit_with_fault(&no(), CommitFault::BeforePublication),
        Err(ChunkError::Injected)
    ));
    assert_eq!(s.latest().unwrap().generation(), 0);
    let mut t = base.begin();
    t.write(&full, &words(&[2; 16]), &no()).unwrap();
    assert!(matches!(
        t.commit_with_fault(&no(), CommitFault::AfterPublication),
        Err(ChunkError::Injected)
    ));
    assert_eq!(s.latest().unwrap().generation(), 1);
    for (phase, expected) in [("before", 2), ("after", 4)] {
        let r = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_process_exit", "--nocapture"])
            .env("AIXR_CHUNK_CHILD_ROOT", &tmp.0)
            .env("AIXR_CHUNK_CHILD_PHASE", phase)
            .status()
            .unwrap();
        assert_eq!(r.code(), Some(71));
        let reopen = ChunkStore::open(&tmp.0, Limits::default()).unwrap();
        assert_eq!(
            read_words(&reopen.latest().unwrap().read(&full, &no()).unwrap().0),
            vec![expected; 16]
        );
    }
    assert_eq!(s.latest().unwrap().generation(), 2);
    assert_eq!(
        read_words(&s.snapshot(1).unwrap().read(&full, &no()).unwrap().0),
        vec![2; 16]
    );
    assert_eq!(s.recover_exclusive(100).unwrap(), 2);
    assert_eq!(s.latest().unwrap().stats().unwrap().all_blob_bytes, 32);
}
#[test]
fn child_process_exit() {
    let Some(p) = std::env::var_os("AIXR_CHUNK_CHILD_ROOT") else {
        return;
    };
    let s = ChunkStore::open(p, Limits::default()).unwrap();
    let mut t = s.latest().unwrap().begin();
    let before = std::env::var("AIXR_CHUNK_CHILD_PHASE").unwrap() == "before";
    t.write(
        &Selection::full(&[4, 4]),
        &words(&[if before { 3 } else { 4 }; 16]),
        &no(),
    )
    .unwrap();
    if !before {
        t.commit(&no()).unwrap();
    }
    std::process::exit(71);
}
#[test]
fn bounded_sparse_io_large_logical_tensor_and_dedup() {
    let tmp = Temp::new();
    let shape = vec![1_000_000_000, 1_000_000_000];
    let s = ChunkStore::create(
        &tmp.0,
        schema(shape, vec![16, 16], Element::I32, words(&[-9])),
        Limits::default(),
    )
    .unwrap();
    let sel = Selection(vec![
        Axis {
            array_axis: 1,
            start: 999_999_999,
            step: -1,
            len: 3,
        },
        Axis {
            array_axis: 0,
            start: 999_999_999,
            step: -1,
            len: 3,
        },
    ]);
    let mut tx = s.latest().unwrap().begin();
    let payload = words(&(0..9).collect::<Vec<_>>());
    let w = tx.write(&sel, &payload, &no()).unwrap();
    assert_eq!((w.chunks_written, w.bytes_written), (1, 1024));
    let a = tx.commit(&no()).unwrap();
    let (data, stats) = a.read(&sel, &no()).unwrap();
    assert_eq!(data, payload);
    assert_eq!((stats.chunks_loaded, stats.bytes_read), (1, 1024));
    let st = a.stats().unwrap();
    assert_eq!(st.logical_bytes, 4_000_000_000_000_000_000);
    assert_eq!(st.referenced_bytes, 1024);
    let mut t = a.begin();
    t.resize(vec![1, 1], &no()).unwrap();
    let shrunk = t.commit(&no()).unwrap();
    assert_eq!(shrunk.stats().unwrap().chunk_records, 0);
    let mut t = shrunk.begin();
    t.resize(a.schema().shape.clone(), &no()).unwrap();
    let grow = t.commit(&no()).unwrap();
    assert_eq!(read_words(&grow.read(&sel, &no()).unwrap().0), vec![-9; 9]);
    assert_eq!(a.read(&sel, &no()).unwrap().0, payload);
}
#[test]
fn exact_typed_representations_fill_and_repeated_reads() {
    let tmp = Temp::new();
    for (i, dtype) in [
        Element::U8,
        Element::I8,
        Element::U16,
        Element::I16,
        Element::U32,
        Element::I32,
        Element::U64,
        Element::I64,
        Element::F16Bits,
        Element::BF16Bits,
        Element::F32,
        Element::F64,
        Element::Bool8,
    ]
    .into_iter()
    .enumerate()
    {
        let w = dtype.bytes();
        let fill = vec![0; w];
        let s = ChunkStore::create(
            tmp.0.join(i.to_string()),
            schema(vec![7], vec![3], dtype, fill.clone()),
            Limits::default(),
        )
        .unwrap();
        let mut tx = s.latest().unwrap().begin();
        let data = (0..7 * w)
            .map(|x| {
                if dtype == Element::Bool8 {
                    (x % 2) as u8
                } else {
                    (x * 131 + 219) as u8
                }
            })
            .collect::<Vec<_>>();
        tx.write(&Selection::full(&[7]), &data, &no()).unwrap();
        let a = tx.commit(&no()).unwrap();
        assert_eq!(a.read(&Selection::full(&[7]), &no()).unwrap().0, data);
        let repeated = Selection(vec![Axis {
            array_axis: 0,
            start: 4,
            step: 0,
            len: 11,
        }]);
        assert_eq!(
            a.read(&repeated, &no()).unwrap().0,
            data[4 * w..5 * w].repeat(11)
        );
        let mut tx = a.begin();
        assert!(tx.write(&repeated, &fill.repeat(11), &no()).is_err());
        tx.write(&Selection::full(&[7]), &fill.repeat(7), &no())
            .unwrap();
        assert_eq!(tx.commit(&no()).unwrap().stats().unwrap().chunk_records, 0);
    }
}
#[test]
fn composed_permutation_and_signed_stride() {
    let tmp = Temp::new();
    let s = ChunkStore::create(
        &tmp.0,
        schema(vec![6, 5], vec![3, 2], Element::I32, words(&[0])),
        Limits::default(),
    )
    .unwrap();
    let mut t = s.latest().unwrap().begin();
    t.write(
        &Selection::full(&[6, 5]),
        &words(&(0..30).collect::<Vec<_>>()),
        &no(),
    )
    .unwrap();
    let a = t.commit(&no()).unwrap();
    let inner = Selection(vec![
        Axis {
            array_axis: 1,
            start: 4,
            step: -2,
            len: 3,
        },
        Axis {
            array_axis: 0,
            start: 1,
            step: 2,
            len: 3,
        },
    ]);
    let outer = Selection(vec![
        Axis {
            array_axis: 1,
            start: 2,
            step: -1,
            len: 3,
        },
        Axis {
            array_axis: 0,
            start: 1,
            step: 1,
            len: 2,
        },
    ]);
    let selection = inner.compose(&outer, Limits::default()).unwrap();
    let dense = read_words(&a.read(&inner, &no()).unwrap().0);
    let expect = oracle_positions(&outer)
        .iter()
        .map(|p| dense[dense_at(&[3, 3], p)])
        .collect::<Vec<_>>();
    assert_eq!(read_words(&a.read(&selection, &no()).unwrap().0), expect);
}
#[test]
fn malformed_limits_cancellation_and_corruption() {
    let tmp = Temp::new();
    let l = Limits {
        max_operation_chunks: 2,
        max_operation_elements: 10,
        ..Limits::default()
    };
    let s = ChunkStore::create(&tmp.0, schema(vec![9], vec![2], Element::U8, vec![0]), l).unwrap();
    let a = s.latest().unwrap();
    let mut t = a.begin();
    assert!(matches!(
        t.write(&Selection::full(&[9]), &[1; 9], &no()),
        Err(ChunkError::Limit(_))
    ));
    assert!(matches!(
        t.write(&Selection::full(&[9]), &[1; 9], &AtomicBool::new(true)),
        Err(ChunkError::Cancelled)
    ));
    let sel = Selection(vec![Axis {
        array_axis: 0,
        start: 0,
        step: 1,
        len: 4,
    }]);
    assert_eq!(t.read(&sel, &no()).unwrap().0, vec![0; 4]);
    t.write(&sel, &[1, 2, 3, 4], &no()).unwrap();
    let x = t.commit(&no()).unwrap();
    let first = fs::read_dir(tmp.0.join("chunks"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    fs::write(first, [99, 99]).unwrap();
    assert!(matches!(x.read(&sel, &no()), Err(ChunkError::Corrupt(_))));
    let p = tmp.0.join("generations/00000000000000000001.manifest");
    let mut bytes = fs::read(&p).unwrap();
    bytes[15] ^= 1;
    fs::write(p, bytes).unwrap();
    assert!(matches!(s.latest(), Err(ChunkError::Corrupt(_))));
    assert!(matches!(
        x.begin().commit(&AtomicBool::new(true)),
        Err(ChunkError::Cancelled)
    ));
}
#[test]
fn typed_codecs_preserve_float_nan_payloads_and_half_bits() {
    let tmp = Temp::new();
    let s = ChunkStore::create(
        tmp.0.join("f32"),
        Schema::typed(vec![4], vec![2], f32::from_bits(0x7fc00001)),
        Limits::default(),
    )
    .unwrap();
    let v = [0x80000000, 0x7fc01234, 0xff800000, 1].map(f32::from_bits);
    let sel = Selection::full(&[4]);
    let mut t = s.latest().unwrap().begin();
    t.write_values(&sel, &v, &no()).unwrap();
    assert!(matches!(
        t.read_values::<u32>(&sel, &no()),
        Err(ChunkError::Invalid(_))
    ));
    let a = t.commit(&no()).unwrap();
    assert_eq!(
        a.read_values::<f32>(&sel, &no())
            .unwrap()
            .0
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        v.map(f32::to_bits)
    );
    let s = ChunkStore::create(
        tmp.0.join("half"),
        Schema::typed(vec![65_536], vec![1024], F16Bits(0)),
        Limits::default(),
    )
    .unwrap();
    let mut t = s.latest().unwrap().begin();
    let v = (0..=u16::MAX).map(F16Bits).collect::<Vec<_>>();
    let sel = Selection::full(&[65_536]);
    t.write_values(&sel, &v, &no()).unwrap();
    assert_eq!(
        t.commit(&no())
            .unwrap()
            .read_values::<F16Bits>(&sel, &no())
            .unwrap()
            .0,
        v
    );
}
#[test]
fn child_publication_boundary() {
    let Some(p) = std::env::var_os("AIXR_CHUNK_STAGE_ROOT") else {
        return;
    };
    let target = std::env::var("AIXR_CHUNK_STAGE").unwrap();
    let s = ChunkStore::open(p, Limits::default()).unwrap();
    let mut tx = s.latest().unwrap().begin();
    tx.write_values(&Selection::full(&[7, 5]), &[31i32; 35], &no())
        .unwrap();
    tx.commit_observed(&no(), |stage| {
        if format!("{stage:?}") == target {
            std::process::exit(72);
        }
    })
    .unwrap();
    panic!("missed publication stage");
}
#[test]
fn all_manifest_publication_boundaries_actual_process_exit() {
    let root = Temp::new();
    let full = Selection::full(&[7, 5]);
    for (i, stage) in [
        PublicationStage::TemporaryCreated,
        PublicationStage::PayloadWritten,
        PublicationStage::FileSynced,
        PublicationStage::LinkVisible,
        PublicationStage::DirectorySynced,
        PublicationStage::TemporaryRemoved,
    ]
    .into_iter()
    .enumerate()
    {
        let p = root.0.join(i.to_string());
        let s = ChunkStore::create(
            &p,
            Schema::typed(vec![7, 5], vec![3, 2], 0i32),
            Limits::default(),
        )
        .unwrap();
        let mut tx = s.latest().unwrap().begin();
        tx.write_values(&full, &[17i32; 35], &no()).unwrap();
        tx.commit(&no()).unwrap();
        let r = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_publication_boundary"])
            .env("AIXR_CHUNK_STAGE_ROOT", &p)
            .env("AIXR_CHUNK_STAGE", format!("{stage:?}"))
            .status()
            .unwrap();
        assert_eq!(r.code(), Some(72));
        let reopen = ChunkStore::open(&p, Limits::default()).unwrap();
        let visible = i >= 3;
        let latest = reopen.latest().unwrap();
        assert_eq!(latest.generation(), if visible { 2 } else { 1 });
        assert_eq!(
            latest.read_values::<i32>(&full, &no()).unwrap().0,
            vec![if visible { 31 } else { 17 }; 35]
        );
        assert_eq!(
            reopen
                .snapshot(1)
                .unwrap()
                .read_values::<i32>(&full, &no())
                .unwrap()
                .0,
            vec![17; 35]
        );
        let before = reopen.audit(AuditLimits::default(), &no()).unwrap();
        while reopen.recover_exclusive(2).unwrap() != 0 {}
        assert_eq!(reopen.audit(AuditLimits::default(), &no()).unwrap(), before);
        assert_eq!(reopen.latest().unwrap().stats().unwrap().temporary_bytes, 0);
    }
    println!("6 real process exits at distinct actual manifest stages: 3 old snapshots, 3 new snapshots, historical audit exact after bounded cleanup");
}
#[test]
fn child_competing_process() {
    let Some(p) = std::env::var_os("AIXR_CHUNK_RACE_ROOT") else {
        return;
    };
    let control = PathBuf::from(std::env::var_os("AIXR_CHUNK_RACE_CONTROL").unwrap());
    let id = std::env::var("AIXR_CHUNK_RACE_ID")
        .unwrap()
        .parse::<i32>()
        .unwrap();
    let s = ChunkStore::open(p, Limits::default()).unwrap();
    let mut tx = s.latest().unwrap().begin();
    tx.write_values(&Selection::full(&[9, 7]), &[id; 63], &no())
        .unwrap();
    fs::write(control.join(format!("ready{id}")), []).unwrap();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !control.join("go").exists() {
        assert!(std::time::Instant::now() < until);
        thread::sleep(std::time::Duration::from_millis(5));
    }
    let code = match tx.commit(&no()) {
        Ok(_) => 80 + id,
        Err(ChunkError::Conflict {
            expected: 0,
            actual: 1,
        }) => 70,
        _ => 69,
    };
    std::process::exit(code)
}
#[test]
fn six_independent_processes_compete_for_one_generation() {
    let tmp = Temp::new();
    let control = tmp.0.join("control");
    fs::create_dir(&control).unwrap();
    let p = tmp.0.join("store");
    let store = ChunkStore::create(
        &p,
        Schema::typed(vec![9, 7], vec![3, 2], 0i32),
        Limits::default(),
    )
    .unwrap();
    let mut children = Vec::new();
    for id in 1..=6 {
        children.push(
            std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "child_competing_process"])
                .env("AIXR_CHUNK_RACE_ROOT", &p)
                .env("AIXR_CHUNK_RACE_CONTROL", &control)
                .env("AIXR_CHUNK_RACE_ID", id.to_string())
                .spawn()
                .unwrap(),
        );
    }
    let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while (1..=6).any(|id| !control.join(format!("ready{id}")).exists()) {
        assert!(std::time::Instant::now() < until);
        thread::sleep(std::time::Duration::from_millis(5));
    }
    fs::write(control.join("go"), []).unwrap();
    let mut success = Vec::new();
    let mut conflicts = 0;
    for mut c in children {
        match c.wait().unwrap().code() {
            Some(70) => conflicts += 1,
            Some(code @ 81..=86) => success.push(code - 80),
            other => panic!("unexpected process exit {other:?}"),
        }
    }
    assert_eq!((success.len(), conflicts), (1, 5));
    let latest = store.latest().unwrap();
    assert_eq!(latest.generation(), 1);
    assert_eq!(
        latest
            .read_values::<i32>(&Selection::full(&[9, 7]), &no())
            .unwrap()
            .0,
        vec![success[0]; 63]
    );
    let audit = store.audit(AuditLimits::default(), &no()).unwrap();
    assert_eq!(
        (audit.generations, audit.chunk_records, audit.distinct_blobs),
        (2, 12, 2)
    );
    assert_eq!(audit.bytes_read, 288);
    assert_eq!(audit.scalar_checks, 72);
    assert_eq!(store.recover_exclusive(100).unwrap(), 10);
    println!("six native OS processes: one complete generation, five conflicts, 10 abandoned chunk objects recovered");
}
#[test]
fn historical_integrity_audit_detects_edge_and_checksum_corruption() {
    use sha2::{Digest, Sha256};
    let tmp = Temp::new();
    let s = ChunkStore::create(
        &tmp.0,
        Schema::typed(vec![3], vec![4], 0u8),
        Limits::default(),
    )
    .unwrap();
    let mut tx = s.latest().unwrap().begin();
    tx.write_values(&Selection::full(&[3]), &[1u8, 2, 3], &no())
        .unwrap();
    let old = tx.commit(&no()).unwrap();
    let mut tx = old.begin();
    tx.resize(vec![0], &no()).unwrap();
    let latest = tx.commit(&no()).unwrap();
    assert_eq!(latest.stats().unwrap().chunk_records, 0);
    let audit = s.audit(AuditLimits::default(), &no()).unwrap();
    assert_eq!(
        (
            audit.generations,
            audit.chunk_records,
            audit.distinct_blobs,
            audit.bytes_read,
            audit.scalar_checks
        ),
        (3, 1, 1, 4, 4)
    );
    assert!(matches!(
        s.audit(
            AuditLimits {
                max_bytes_read: 3,
                ..Default::default()
            },
            &no()
        ),
        Err(ChunkError::Limit(_))
    ));
    assert!(matches!(
        s.audit(AuditLimits::default(), &AtomicBool::new(true)),
        Err(ChunkError::Cancelled)
    ));
    let blob = fs::read_dir(tmp.0.join("chunks"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    fs::write(blob, [1u8, 2, 3, 99]).unwrap();
    assert!(matches!(
        s.audit(AuditLimits::default(), &no()),
        Err(ChunkError::Corrupt(_))
    ));
    // Reconstruct self-consistent hashes (checksums alone cannot enforce
    // semantic edge validity). Genesis remains untouched; rewrite generation
    // 1 reference and generation 2 parent digest only in this adversarial test.
    let data = [1u8, 2, 3, 99];
    let hash: [u8; 32] = Sha256::digest(data).into();
    let name = hash.iter().map(|b| format!("{b:02x}")).collect::<String>();
    fs::write(tmp.0.join("chunks").join(name), data).unwrap();
    let p = tmp.0.join("generations/00000000000000000001.manifest");
    let mut m = fs::read(&p).unwrap();
    let n = m.len();
    m[n - 64..n - 32].copy_from_slice(&hash);
    let digest = Sha256::digest(&m[..n - 32]);
    m[n - 32..].copy_from_slice(&digest);
    fs::write(p, &m).unwrap();
    let p = tmp.0.join("generations/00000000000000000002.manifest");
    let mut a = fs::read(&p).unwrap();
    let n = a.len();
    a[16..48].copy_from_slice(&Sha256::digest(&m));
    let digest = Sha256::digest(&a[..n - 32]);
    a[n - 32..].copy_from_slice(&digest);
    fs::write(p, &a).unwrap();
    assert!(matches!(
        s.audit(AuditLimits::default(), &no()),
        Err(ChunkError::Corrupt("non-fill outside edge chunk"))
    ));
}
#[test]
fn native_selective_io_profile_same_values() {
    let tmp = Temp::new();
    let s = ChunkStore::create(
        &tmp.0,
        Schema::typed(vec![256, 256, 4], vec![32, 32, 1], 0u32),
        Limits::default(),
    )
    .unwrap();
    let selection = Selection(vec![
        Axis {
            array_axis: 2,
            start: 2,
            step: 1,
            len: 1,
        },
        Axis {
            array_axis: 0,
            start: 64,
            step: 1,
            len: 64,
        },
        Axis {
            array_axis: 1,
            start: 95,
            step: -1,
            len: 64,
        },
    ]);
    let payload = (0..4096u32)
        .map(|x| x.wrapping_mul(131) + 1)
        .collect::<Vec<_>>();
    let mut tx = s.latest().unwrap().begin();
    let w = tx.write_values(&selection, &payload, &no()).unwrap();
    let snap = tx.commit(&no()).unwrap();
    let mut times = Vec::new();
    let mut bytes = 0;
    for _ in 0..7 {
        let start = std::time::Instant::now();
        let (actual, stats) = snap.read_values::<u32>(&selection, &no()).unwrap();
        times.push(start.elapsed().as_micros());
        assert_eq!(actual, payload);
        bytes = stats.bytes_read;
    }
    times.sort_unstable();
    assert_eq!(bytes, 16_384);
    assert_eq!(w.bytes_written, 16_384);
    let stats = snap.stats().unwrap();
    assert_eq!(stats.logical_bytes, 1_048_576);
    assert_eq!(stats.referenced_bytes, 16_384);
    assert_eq!(
        fs::read_dir(tmp.0.join("chunks"))
            .unwrap()
            .map(|x| x.unwrap().metadata().unwrap().len())
            .sum::<u64>(),
        16_384
    );
    println!("actual native selective read: 7 samples median={}us, 4096 exact values, 16384 storage bytes versus 1048576 logical bytes (64x fewer); no general speed claim",times[3]);
}
