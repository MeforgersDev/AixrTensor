//! Actual GGML SSM scan and independent F64 reference for the native
//! selective scan primitive used in the hybrid model.
use aixr_compact_decoder::hybrid::selective_step;
fn values(seed: usize, n: usize, amplitude: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 73 + seed * 113 + i / 3 * 17) % 257) as f32 / 128. - 1.)
        .map(|x| x * amplitude)
        .collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let exe = args.next().ok_or("reference executable")?;
    let folder = std::path::PathBuf::from(args.next().ok_or("scratch directory")?);
    std::fs::create_dir_all(&folder)?;
    let input = folder.join("scan-input.f32");
    let output = folder.join("scan-output.f32");
    let mut count = 0;
    let mut cases = 0;
    let mut max_ref = 0f64;
    let mut max_f64 = 0f64;
    for w in [1, 3, 7, 16] {
        for n in [1, 3, 17, 33] {
            for t in [1, 2, 9, 32] {
                let s0 = values(cases + 1, w * n, 0.5);
                let x = values(cases + 3, w * t, 0.9);
                let mut dt = values(cases + 5, w * t, 6.);
                dt[0] = -25.;
                if dt.len() > 1 {
                    dt[1] = 25.;
                }
                let a = values(cases + 7, w * n, 0.6)
                    .iter()
                    .map(|x| -x.abs() - 0.01)
                    .collect::<Vec<_>>();
                let b = values(cases + 9, n * t, 0.6);
                let c = values(cases + 11, n * t, 0.7);
                let bytes = [&s0, &x, &dt, &a, &b, &c]
                    .into_iter()
                    .flatten()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>();
                std::fs::write(&input, bytes)?;
                let status = std::process::Command::new(&exe)
                    .args([w.to_string(), n.to_string(), t.to_string()])
                    .arg(&input)
                    .arg(&output)
                    .status()?;
                if !status.success() {
                    return Err(format!("actual GGML scan failed {w} {n} {t}: {status}").into());
                }
                let got = std::fs::read(&output)?;
                assert_eq!(got.len(), 4 * w * (t + n));
                let reference = got
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| f32::from_le_bytes(*x))
                    .collect::<Vec<_>>();
                let mut native_state = s0.clone();
                let mut native = vec![];
                let mut s64 = s0.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
                let mut y64 = vec![];
                for pos in 0..t {
                    native.extend(selective_step(
                        &mut native_state,
                        &x[pos * w..(pos + 1) * w],
                        &dt[pos * w..(pos + 1) * w],
                        &a,
                        &b[pos * n..(pos + 1) * n],
                        &c[pos * n..(pos + 1) * n],
                    )?);
                    for head in 0..w {
                        let tau = (1. + f64::from(dt[pos * w + head]).exp()).ln();
                        let mut out = 0.;
                        for j in 0..n {
                            let index = head * n + j;
                            s64[index] = (tau * f64::from(a[index])).exp() * s64[index]
                                + f64::from(b[pos * n + j]) * tau * f64::from(x[pos * w + head]);
                            out += s64[index] * f64::from(c[pos * n + j]);
                        }
                        y64.push(out);
                    }
                }
                native.extend(native_state);
                y64.extend(s64);
                for ((&native, &refv), &exact) in native.iter().zip(&reference).zip(&y64) {
                    let e = (f64::from(native) - f64::from(refv)).abs();
                    let f = (f64::from(native) - exact).abs();
                    assert!(
                        e < 2e-5 + 2e-5 * f64::from(refv).abs(),
                        "{w} {n} {t}: {native} vs {refv}"
                    );
                    assert!(
                        f < 5e-5 + 2e-5 * exact.abs(),
                        "{w} {n} {t}: {native} vs {exact}"
                    );
                    max_ref = max_ref.max(e);
                    max_f64 = max_f64.max(f);
                    count += 1;
                }
                cases += 1;
            }
        }
    }
    println!("actual GGML selective scan {cases} cases {count} outputs/final states; max_abs={max_ref:.12e}; independent F64 max_abs={max_f64:.12e}");
    Ok(())
}
