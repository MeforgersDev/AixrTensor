use aixr_native_provider::{Error, Op, Registry, Tensor, Values};
use std::{
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicBool, Ordering},
};
fn compile(bad: bool, dir: &std::path::Path) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lib = dir.join(format!(
        "{}{}",
        if bad { "bad" } else { "good" },
        std::env::consts::DLL_SUFFIX
    ));
    let compiler = std::env::var("CC").unwrap_or_else(|_| {
        if cfg!(windows) {
            "clang".into()
        } else {
            "cc".into()
        }
    });
    let mut cmd = Command::new(compiler);
    cmd.args(["-shared", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2"]);
    if !cfg!(windows) {
        cmd.arg("-fPIC");
    }
    if bad {
        cmd.arg("-DBAD_ABI");
    }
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
fn external_cpu_factory_lifetime_math_and_rejections() {
    let dir = std::env::temp_dir().join(format!("aixr-provider-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lib = compile(false, &dir);
    let bad = compile(true, &dir);
    let mut r = Registry::new();
    let mut foreign = Registry::new();
    assert!(unsafe { r.register_trusted(&bad) }.is_err());
    assert!(unsafe { r.register_trusted(std::path::Path::new("relative")) }.is_err());
    let lease = unsafe { r.register_trusted(&lib) }.unwrap();
    assert!(matches!(
        unsafe { r.register_trusted(&lib) },
        Err(Error::Duplicate)
    ));
    assert_eq!(foreign.release(&lease), Err(Error::Stale));
    let cancel = AtomicBool::new(false);
    let mut checked = 0;
    for n in 0..64 {
        let a: Vec<_> = (0..n).map(|i| i as f32 - 17.).collect();
        let b: Vec<_> = (0..n).map(|i| (i % 9) as f32 - 3.).collect();
        let ta = Tensor::new(vec![n], Values::F32(a.clone())).unwrap();
        let tb = Tensor::new(vec![n], Values::F32(b.clone())).unwrap();
        for op in [Op::Add, Op::Mul, Op::Relu] {
            let expected = a
                .iter()
                .zip(&b)
                .map(|(x, y)| match op {
                    Op::Add => x + y,
                    Op::Mul => x * y,
                    _ => x.max(0.),
                })
                .collect();
            assert_eq!(
                lease
                    .execute(
                        op,
                        &ta,
                        if op == Op::Relu { None } else { Some(&tb) },
                        &cancel
                    )
                    .unwrap()
                    .into_values(),
                Values::F32(expected)
            );
            checked += n;
        }
    }
    for m in 1..7 {
        for k in 0..8 {
            for n in 1..6 {
                let a: Vec<_> = (0..m * k).map(|i| (i % 5) as f32 - 2.).collect();
                let b: Vec<_> = (0..k * n).map(|i| (i % 7) as f32 - 3.).collect();
                let expected: Vec<f32> = (0..m * n)
                    .map(|i| (0..k).map(|p| a[(i / n) * k + p] * b[p * n + i % n]).sum())
                    .collect();
                let ta = Tensor::new(vec![m, k], Values::F32(a)).unwrap();
                let tb = Tensor::new(vec![k, n], Values::F32(b)).unwrap();
                assert_eq!(
                    lease
                        .execute(Op::Matmul, &ta, Some(&tb), &cancel)
                        .unwrap()
                        .into_values(),
                    Values::F32(expected)
                );
                checked += m * n;
            }
        }
    }
    let ta = Tensor::new(vec![1], Values::I32(vec![i32::MAX])).unwrap();
    let tb = Tensor::new(vec![1], Values::I32(vec![1])).unwrap();
    assert_eq!(
        lease.execute(Op::Add, &ta, Some(&tb), &cancel),
        Err(Error::Plugin(3))
    );
    assert_eq!(
        lease
            .execute(Op::Mul, &ta, Some(&tb), &cancel)
            .unwrap()
            .into_values(),
        Values::I32(vec![i32::MAX])
    );
    let q = Tensor::new(vec![1; 5], Values::F32(vec![1.])).unwrap();
    assert_eq!(
        lease.execute(Op::Relu, &q, None, &cancel),
        Err(Error::Unsupported)
    );
    cancel.store(true, Ordering::Release);
    assert_eq!(
        lease.execute(Op::Relu, &ta, None, &cancel),
        Err(Error::Cancelled)
    );
    cancel.store(false, Ordering::Release);
    let previous = lease.generation();
    let large = Tensor::new(vec![512, 512], Values::F32(vec![1.; 512 * 512])).unwrap();
    std::thread::scope(|s| {
        let worker = s.spawn(|| lease.execute(Op::Matmul, &large, Some(&large), &cancel));
        std::thread::sleep(std::time::Duration::from_millis(5));
        let tiny = Tensor::new(vec![1], Values::F32(vec![1.])).unwrap();
        let mut busy = false;
        for _ in 0..10000 {
            if lease.execute(Op::Relu, &tiny, None, &cancel) == Err(Error::Busy) {
                busy = true;
                break;
            }
            std::thread::yield_now();
        }
        cancel.store(true, Ordering::Release);
        assert!(busy, "concurrent lease should reject without waiting");
        assert!(matches!(worker.join().unwrap(), Err(Error::Cancelled)));
    });
    cancel.store(false, Ordering::Release);
    r.release(&lease).unwrap();
    assert_eq!(
        lease.execute(Op::Relu, &ta, None, &cancel),
        Err(Error::Stale)
    );
    let replacement = unsafe { r.register_trusted(&lib) }.unwrap();
    assert_ne!(replacement.generation(), previous);
    assert_eq!(
        replacement
            .execute(Op::Relu, &ta, None, &cancel)
            .unwrap()
            .into_values(),
        Values::I32(vec![i32::MAX])
    );
    drop(r);
    assert_eq!(
        replacement.execute(Op::Relu, &ta, None, &cancel),
        Err(Error::Stale)
    );
    drop(replacement);
    drop(lease);
    std::fs::remove_dir_all(dir).unwrap();
    println!("native external provider: {checked} independent exact scalar results; stale/foreign/duplicate/cancel/busy and factory reload checked");
}
