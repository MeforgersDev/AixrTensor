use aixr_native_provider::{DType, Error, Op, PropertyValue as V, Registry, Tensor, Values};
use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::AtomicBool,
};
fn compile(dir: &Path, name: &str, flags: &[&str]) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lib = dir.join(format!("{name}{}", std::env::consts::DLL_SUFFIX));
    let cc = std::env::var("CC").unwrap_or_else(|_| {
        if cfg!(windows) {
            "clang".into()
        } else {
            "cc".into()
        }
    });
    let mut cmd = Command::new(cc);
    cmd.args(["-shared", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2"]);
    if !cfg!(windows) {
        cmd.arg("-fPIC");
    }
    cmd.args(flags);
    assert!(cmd
        .arg("-I")
        .arg(root.join("include"))
        .arg(root.join("tests/provider.c"))
        .arg("-o")
        .arg(&lib)
        .status()
        .unwrap()
        .success());
    lib
}
#[test]
#[ignore = "actual external C compiler/shared library"]
fn actual_external_properties_atomic_native_admission_and_quarantine() {
    let dir = std::env::temp_dir().join(format!("aixr-property-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let old = compile(&dir, "old", &[]);
    let good = compile(&dir, "good", &["-DPROPERTY_EXTENSION"]);
    let malformed = compile(
        &dir,
        "malformed",
        &["-DPROPERTY_EXTENSION", "-DBAD_PROPERTY_DESCRIPTOR"],
    );
    let dishonest = compile(
        &dir,
        "dishonest",
        &["-DPROPERTY_EXTENSION", "-DBAD_PROPERTY_ATOMICITY"],
    );
    let mut r = Registry::new();
    let legacy = unsafe { r.register_trusted(&old) }.unwrap();
    assert!(legacy.properties().unwrap().descriptors.is_empty());
    assert_eq!(
        legacy.update_properties(0, &[(1, V::Count(4))]),
        Err(Error::Unsupported)
    );
    r.release(&legacy).unwrap();
    drop(legacy);
    assert!(unsafe { r.register_trusted(&malformed) }.is_err());
    let lease = unsafe { r.register_trusted(&good) }.unwrap();
    let first = lease.properties().unwrap();
    assert_eq!(first.generation, 0);
    assert_eq!(
        first
            .descriptors
            .iter()
            .map(|d| d.value)
            .collect::<Vec<_>>(),
        [V::Count(4096), V::Flag(true), V::Count(4)]
    );
    for bad in [
        vec![(3, V::Count(4))],
        vec![(1, V::Flag(true))],
        vec![(1, V::Count(0))],
        vec![(1, V::Count(4097))],
        vec![(2, V::Flag(false)), (2, V::Flag(true))],
        vec![(42, V::Flag(false))],
        vec![(1, V::Count(2))],
    ] {
        assert!(lease.update_properties(0, &bad).is_err());
        assert_eq!(lease.properties().unwrap(), first);
    }
    let mut exact = 0;
    let cancel = AtomicBool::new(false);
    for cap in 1..=32u64 {
        let previous = lease.property_generation();
        let snapshot = lease
            .update_properties(previous, &[(1, V::Count(cap)), (2, V::Flag(false))])
            .unwrap();
        assert_eq!(snapshot.generation, previous + 1);
        assert_eq!(snapshot.descriptors[0].value, V::Count(cap));
        assert_eq!(snapshot.descriptors[1].value, V::Flag(false));
        assert_eq!(
            lease.update_properties(previous, &[(1, V::Count(17))]),
            Err(Error::Stale)
        );
        for n in [cap as usize, cap as usize + 1] {
            let a = Tensor::new(
                vec![n],
                Values::F32((0..n).map(|i| i as f32 - 4.).collect()),
            )
            .unwrap();
            let result = lease.execute(Op::Relu, &a, None, &cancel);
            if n as u64 <= cap {
                assert_eq!(
                    result.unwrap().into_values(),
                    Values::F32((0..n).map(|i| (i as f32 - 4.).max(0.)).collect())
                );
                exact += n;
            } else {
                assert_eq!(result, Err(Error::Unsupported));
            }
        }
        assert_eq!(
            lease.query_shape(Op::Matmul, DType::F32, &[1, 1], Some((DType::F32, &[1, 1]))),
            Err(Error::Unsupported)
        );
    }
    let now = lease.property_generation();
    lease
        .update_properties(now, &[(1, V::Count(16)), (2, V::Flag(true))])
        .unwrap();
    assert_eq!(
        lease
            .query_shape(Op::Matmul, DType::F32, &[2, 2], Some((DType::F32, &[2, 2])))
            .unwrap(),
        [2, 2]
    );
    // Same-generation writers race; exactly one can publish.
    let shared_generation = lease.property_generation();
    let barrier = std::sync::Barrier::new(8);
    let winners = std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        for i in 0..8u64 {
            let lease = &lease;
            let barrier = &barrier;
            jobs.push(scope.spawn(move || {
                barrier.wait();
                lease.update_properties(shared_generation, &[(1, V::Count(16 + i))])
            }));
        }
        jobs.into_iter()
            .map(|job| job.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_eq!(winners.iter().filter(|r| r.is_ok()).count(), 1);
    assert!(winners
        .iter()
        .filter(|r| r.is_err())
        .all(|r| matches!(r, Err(Error::Stale | Error::Busy))));
    assert_eq!(lease.property_generation(), shared_generation + 1);
    r.release(&lease).unwrap();
    drop(lease);
    let liar = unsafe { r.register_trusted(&dishonest) }.unwrap();
    assert!(liar.update_properties(0, &[(1, V::Count(2))]).is_err());
    assert!(!liar.is_active());
    assert_eq!(liar.properties(), Err(Error::Stale));
    r.release(&liar).unwrap();
    drop(liar);
    std::fs::remove_dir_all(dir).unwrap();
    eprintln!("4 actual shared libraries, 34 committed property CAS generations, eight contending writers, {exact} exact native execution values");
}
