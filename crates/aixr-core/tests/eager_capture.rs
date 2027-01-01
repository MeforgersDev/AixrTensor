use aixr_core::{eager_capture::*, ops, DType, Error, Tensor};
use std::cell::Cell;
fn key(segment: u64) -> SegmentKey {
    SegmentKey {
        program: 41,
        revision: 1,
        segment,
    }
}
fn f64s(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_f64(values.to_vec(), shape).unwrap()
}
fn exact(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    assert_eq!(a.strides(), b.strides());
    assert_eq!(a.layout().offset(), b.layout().offset());
    assert_eq!(
        a.to_vec_f64()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        b.to_vec_f64()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}
fn first(c: &mut Capture) -> aixr_core::Result<Vec<CapturedValue>> {
    let a = c.input(0)?;
    let b = c.input(1)?;
    let mat = c.apply(CapturedOp::Matmul, &[a, b])?;
    let relu = c.apply(CapturedOp::Relu, &[mat])?;
    let out = c.apply(CapturedOp::Add, &[mat, relu])?;
    let tr = c.apply(CapturedOp::Permute(vec![1, 0]), &[out])?;
    Ok(vec![tr, mat])
}
fn second(c: &mut Capture) -> aixr_core::Result<Vec<CapturedValue>> {
    let x = c.input(0)?;
    let y = c.apply(CapturedOp::Mul, &[x, x])?;
    let s = c.apply(
        CapturedOp::Sum {
            axes: vec![1],
            keepdim: true,
        },
        &[y],
    )?;
    Ok(vec![s])
}
#[test]
fn shape_dtype_layout_guard_and_explicit_effect_resume() {
    let mut cache = EagerCache::new(CaptureLimits::default()).unwrap();
    let captures = Cell::new(0);
    let effects = Cell::new(0);
    let resumes = Cell::new(0);
    let mut checked = 0;
    for i in 0..36 {
        let (m, k, n) = (2, 3, 4);
        // Alternate contiguous and transposed inputs and F32/F64. Different
        // data contents under same descriptor must reuse the cached plan.
        let vals = (0..m * k)
            .map(|j| (i * 17 + j * 3) as f64 * 0.125 - 15.)
            .collect::<Vec<_>>();
        let a = if i % 2 == 0 {
            f64s(&vals, &[m, k])
        } else {
            f64s(&vals, &[k, m]).permute(&[1, 0]).unwrap()
        };
        let b = f64s(
            &(0..k * n).map(|j| (j as f64 - 4.) / 3.).collect::<Vec<_>>(),
            &[k, n],
        );
        let a = if i % 3 == 0 {
            a.cast(DType::F32).unwrap()
        } else {
            a
        };
        let got = cache
            .run_segment(key(0), &[a.clone(), b.clone()], &[], |c| {
                captures.set(captures.get() + 1);
                first(c)
            })
            .unwrap();
        let mat = ops::matmul(&a, &b).unwrap();
        let y = ops::add(&mat, &ops::relu(&mat).unwrap())
            .unwrap()
            .permute(&[1, 0])
            .unwrap();
        exact(&got[0], &y);
        exact(&got[1], &mat);
        // Explicit effect may return a different geometry, which creates a
        // new cache variant after the break. It always runs exactly once.
        let changed = cache
            .effect(|| {
                effects.set(effects.get() + 1);
                if i % 4 == 0 {
                    got[0].slice(0, 0, 2, 1)
                } else {
                    Ok(got[0].clone())
                }
            })
            .unwrap();
        let out = cache
            .run_segment(key(1), std::slice::from_ref(&changed), &[], |c| {
                resumes.set(resumes.get() + 1);
                second(c)
            })
            .unwrap();
        let y2 = ops::mul(&changed, &changed).unwrap();
        let expected = ops::sum(&y2, &[1], true).unwrap();
        exact(&out[0], &expected);
        checked += got[0].numel() + got[1].numel() + out[0].numel();
    }
    let stats = cache.stats();
    assert_eq!(effects.get(), 36);
    assert_eq!(stats.effect_attempts, 36);
    assert_eq!(stats.successful_effects, 36);
    assert_eq!(
        stats.successful_captures,
        (captures.get() + resumes.get()) as u64
    );
    assert_eq!(stats.successful_replays + stats.successful_captures, 72);
    assert!(captures.get() <= 6);
    assert!(resumes.get() <= 2);
    println!("native eager capture/break/resume {checked} exact outputs; {stats:?}");
}
#[test]
fn exact_value_guard_signed_zero_and_revision_lru() {
    let mut cache = EagerCache::new(CaptureLimits {
        max_entries: 2,
        ..Default::default()
    })
    .unwrap();
    let captures = Cell::new(0);
    let neg = |c: &mut Capture| {
        captures.set(captures.get() + 1);
        Ok(vec![c.apply(CapturedOp::Neg, &[c.input(0)?])?])
    };
    let p = f64s(&[0.], &[1]);
    let n = f64s(&[-0.], &[1]);
    let z = cache
        .run_segment(key(0), std::slice::from_ref(&p), &[0], neg)
        .unwrap();
    assert_eq!(z[0].to_vec_f64().unwrap()[0].to_bits(), (-0.0f64).to_bits());
    cache
        .run_segment(key(0), std::slice::from_ref(&n), &[0], neg)
        .unwrap();
    cache
        .run_segment(key(0), std::slice::from_ref(&p), &[0], neg)
        .unwrap();
    assert_eq!(captures.get(), 2);
    let revised = SegmentKey {
        revision: 2,
        ..key(0)
    };
    cache
        .run_segment(revised, std::slice::from_ref(&p), &[0], neg)
        .unwrap();
    assert_eq!(cache.stats().evictions, 1);
    cache
        .run_segment(key(0), std::slice::from_ref(&n), &[0], neg)
        .unwrap();
    assert_eq!(captures.get(), 4);
    assert_eq!(cache.entry_count(), 2);
    cache.clear();
    assert_eq!(cache.entry_count(), 0);
}
#[test]
fn gate_rejects_expansion_and_effect_failure_never_replayed() {
    let limits = CaptureLimits {
        max_tensor_elements: 32,
        max_retained_bytes: 128,
        max_guard_bytes: 128,
        max_values: 8,
        ..Default::default()
    };
    let mut cache = EagerCache::new(limits).unwrap();
    let x = f64s(&[1.], &[1]);
    let calls = Cell::new(0);
    let fail = cache.run_segment(key(0), std::slice::from_ref(&x), &[], |c| {
        calls.set(calls.get() + 1);
        let input = c.input(0)?;
        Ok(vec![c.apply(
            CapturedOp::BroadcastTo(vec![1_000_000]),
            &[input],
        )?])
    });
    assert!(matches!(fail, Err(Error::Allocation(_))));
    assert_eq!(cache.entry_count(), 0);
    let effects = Cell::new(0);
    let f: Result<Tensor, Error> = cache.effect(|| {
        effects.set(effects.get() + 1);
        Err(Error::InvalidArgument("effect failed".into()))
    });
    assert!(f.is_err());
    assert_eq!(effects.get(), 1);
    assert_eq!(cache.stats().effect_attempts, 1);
    assert_eq!(cache.stats().successful_effects, 0);
    let y = cache
        .run_segment(key(0), std::slice::from_ref(&x), &[], |c| {
            Ok(vec![c.input(0)?])
        })
        .unwrap();
    exact(&y[0], &x);
    // Capture a handle through a normally inaccessible foreign closure,
    // then prove it cannot be used by a separate capture.
    let mut saved = None;
    cache
        .run_segment(key(3), std::slice::from_ref(&x), &[], |c| {
            saved = Some(c.input(0)?);
            Ok(vec![c.input(0)?])
        })
        .unwrap();
    let wrong = cache.run_segment(key(4), std::slice::from_ref(&x), &[], |c| {
        Ok(vec![c.apply(CapturedOp::Neg, &[saved.unwrap()])?])
    });
    assert!(wrong.is_err());
    assert_eq!(calls.get(), 1);
    assert_eq!(cache.entry_count(), 2);
}
