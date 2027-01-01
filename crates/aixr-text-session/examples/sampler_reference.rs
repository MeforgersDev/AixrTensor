use aixr_text_session::{AdvancedSampling, Sampler, Sampling};
use std::collections::BTreeMap;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let exe = std::env::args_os()
        .nth(1)
        .ok_or("sampler reference binary")?;
    let run = std::process::Command::new(exe).output()?;
    if !run.status.success() {
        return Err(format!(
            "reference sampler: {}",
            String::from_utf8_lossy(&run.stderr)
        )
        .into());
    }
    let mut reference = BTreeMap::<usize, BTreeMap<u32, f64>>::new();
    for line in String::from_utf8(run.stdout)?.lines() {
        let f = line.split(',').collect::<Vec<_>>();
        assert_eq!(f.len(), 3);
        let t = f[0].parse()?;
        let id = f[1].parse()?;
        let p = f[2].parse()?;
        assert!(reference.entry(t).or_default().insert(id, p).is_none());
    }
    assert_eq!(reference.len(), 96);
    let mut max = 0f64;
    let mut n = 0;
    for t in 0..96 {
        let config = AdvancedSampling {
            temperature: f64::from(0.5f32 + (t % 5) as f32 * 0.125),
            top_k: Some(5 + t % 19),
            min_p: f64::from(0.125f32 + (t % 3) as f32 * 0.125),
            top_p: f64::from(0.625f32 + (t % 3) as f32 * 0.125),
            min_keep: 1 + t % 3,
            last_n: 11,
            repeat_penalty: 1.5,
            frequency_penalty: 0.125,
            presence_penalty: 0.25,
            seed: 17,
        };
        let logits: Vec<_> = (0..97)
            .map(|i| (((i * 17 + t * 37) % 197) as f32 - 98.) / 23. + i as f32 / 4096.)
            .collect();
        let allowed: Vec<_> = (0..97).map(|i| (i + t) % 11 != 0).collect();
        let history: Vec<_> = (0..14).map(|j| ((j * j + t * 3) % 97) as u32).collect();
        let s = Sampler::new(Sampling::Advanced(config))?;
        let dist = s.distribution(&logits, &allowed, &history[..7], &history[7..])?;
        let actual: BTreeMap<_, _> = dist.into_iter().collect();
        let refs = &reference[&t];
        assert_eq!(
            actual.keys().copied().collect::<Vec<_>>(),
            refs.keys().copied().collect::<Vec<_>>(),
            "case {t} filter"
        );
        for (&id, &p) in &actual {
            let diff = (p - refs[&id]).abs();
            assert!(diff < 1e-6, "case {t} token {id}: diff {diff}");
            max = max.max(diff);
            n += 1;
        }
    }
    println!("actual llama.cpp penalties → temperature → top-k → min-p → nucleus: 96 distinct varying cases, {n} exact retained token IDs, max normalized-probability abs {max:.12e}, tolerance 1e-6 (native f64 vs reference f32 logits)");
    Ok(())
}
