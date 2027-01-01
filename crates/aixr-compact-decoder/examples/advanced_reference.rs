//! Independently generated fixtures executed by the native model and by the
//! separately compiled pinned llama.cpp caller on the same serialized file.
#[path = "../tests/support/advanced.rs"]
mod support;
use aixr_compact_decoder::advanced::{self, CacheType};
use support::*;
fn parse(
    text: &str,
    kind: &str,
    vocab: usize,
    count: usize,
) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    let mut result = Vec::new();
    for row in text.lines().filter(|r| r.starts_with(kind)) {
        let mut f = row.split(',');
        if f.next() != Some(kind) || f.next().ok_or("position")?.parse::<usize>()? != result.len() {
            return Err("bad position".into());
        }
        let y = f.map(str::parse::<f32>).collect::<Result<Vec<_>, _>>()?;
        if y.len() != vocab || y.iter().any(|v| !v.is_finite()) {
            return Err("bad logits".into());
        }
        result.push(y);
    }
    if result.len() != count {
        return Err("bad row count".into());
    }
    Ok(result)
}
fn compare(a: &[Vec<f32>], b: &[Vec<f32>], tol: f64) -> Result<f64, Box<dyn std::error::Error>> {
    if a.len() != b.len() {
        return Err("row mismatch".into());
    }
    let mut error = 0f64;
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        if a.len() != b.len() {
            return Err("vocab mismatch".into());
        }
        for (j, (&a, &b)) in a.iter().zip(b).enumerate() {
            let delta = (f64::from(a) - f64::from(b)).abs();
            if delta > tol + tol * f64::from(b).abs() {
                return Err(format!("row {i} col {j}: {a} != {b}, delta={delta}").into());
            }
            error = error.max(delta);
        }
    }
    Ok(error)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let reference = args.next().ok_or("reference exe")?;
    let out = args.next().ok_or("output directory")?;
    let selected = args.next();
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let mut total = 0;
    let mut max = 0f64;
    for &case in CASES {
        if selected.as_ref().is_some_and(|s| s != case) {
            continue;
        }
        let fixture = fixture(case);
        let bytes = fixture.wire.encode();
        let model = advanced::load(&bytes, &Default::default())?;
        let path = std::path::Path::new(&out).join(format!("{case}.gguf"));
        // New temporary fixture path owned by the test runner only.
        std::fs::write(&path, &bytes)?;
        let mut session = model.session()?;
        let tokens: Vec<_> = TOKENS
            .iter()
            .copied()
            .cycle()
            .take(fixture.context)
            .collect();
        let actual = session.append(&tokens)?;
        let oracle: Vec<Vec<f32>> = fixture
            .oracle(
                &tokens,
                &vec![CacheType::F32; fixture.q.len()],
                fixture.context,
            )
            .into_iter()
            .map(|r| r.into_iter().map(|x| x as f32).collect())
            .collect();
        let independent = compare(&actual, &oracle, 4e-6)?;
        let actual = if fixture.family == "gemma2" {
            let compatible = advanced::load(&bytes, &Default::default())?.with_gemma_fp16_gelu()?;
            let compatible_logits = compatible.session()?.append(&tokens)?;
            // F64 independent half-rounded GELU oracle is intentionally
            // separate from the default accurate native F32 oracle.
            let half_oracle: Vec<Vec<f32>> = fixture
                .oracle_policy(
                    &tokens,
                    &vec![CacheType::F32; fixture.q.len()],
                    fixture.context,
                    true,
                )
                .into_iter()
                .map(|v| v.into_iter().map(|x| x as f32).collect())
                .collect();
            let compat_error = compare(&compatible_logits, &half_oracle, 4e-6)?;
            println!(
                "{case}: explicit half GELU compatible independent oracle max={compat_error:.12e}"
            );
            compatible_logits
        } else {
            actual
        };

        let caller = std::process::Command::new(&reference)
            .arg(&path)
            .args(tokens.iter().map(usize::to_string))
            .output()?;
        if !caller.status.success() {
            return Err(format!(
                "{case}: pinned reference failed: {}",
                String::from_utf8_lossy(&caller.stderr)
            )
            .into());
        }
        let text = String::from_utf8(caller.stdout)?;
        let step = parse(&text, "step", fixture.vocab, tokens.len())?;
        let full = parse(&text, "full", fixture.vocab, tokens.len())?;
        // Fixed declared tolerance before executing references, no retuning
        // to hide incompatibilities. Independent native fixture also checked.
        let a = compare(&actual, &step, 4e-6).map_err(|e| format!("{case} incremental: {e}"))?;
        let b = compare(&actual, &full, 4e-6).map_err(|e| format!("{case} full: {e}"))?;
        let c = compare(&step, &full, 4e-6)?;
        total += tokens.len() * fixture.vocab;
        max = max.max(a.max(b));
        println!("{case}: {} logits; native oracle max={independent:.12e}; actual incremental={a:.12e}, full={b:.12e}, reference full/step={c:.12e}",tokens.len()*fixture.vocab);
    }
    if total == 0 {
        return Err("unknown fixture".into());
    }
    println!("actual pinned reference advanced logits={total}, max_abs={max:.12e}");
    Ok(())
}
