//! Native CPU tier demonstration. Optional parent directory enables disk
//! spill; output is printed from actual lease and tier counters.
use aixr_memory::tier::*;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let parent = std::env::args().nth(1);
    let tier = TensorTier::new(
        TierLimits {
            resident_bytes: 48,
            disk_encoded_bytes: 512,
            ..Default::default()
        },
        parent.as_deref().map(Path::new),
    )?;
    let spec = TierSpec {
        dtype: TierDType::F32,
        shape: vec![4],
    };
    let x = if parent.is_some() {
        tier.insert(
            spec.clone(),
            &[1f32, 2., 3., 4.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
            TensorPolicy::Spill,
        )?
    } else {
        tier.register_recipe(
            spec.clone(),
            Recompute::RangeF32 {
                start: 1.,
                step: 1.,
            },
        )?
    };
    let y = tier.register_recipe(spec.clone(), Recompute::FillF32 { value: 2. })?;
    let z = tier.register_recipe(spec, Recompute::MulF32 { left: x, right: y })?;
    let lease = tier.acquire(z)?;
    println!(
        "first output {:?}, stats {:?}",
        (0..4)
            .map(|i| lease.read_f32(i))
            .collect::<Result<Vec<_>, _>>()?,
        tier.stats()?
    );
    assert_eq!(lease.read_f32(3)?, 8.);
    drop(lease);
    for key in [z, x, y] {
        tier.evict(key)?;
    }
    println!("after explicit eviction {:?}", tier.stats()?);
    let again = tier.acquire(z)?;
    assert_eq!(again.read_f32(3)?, 8.);
    println!(
        "recomputed output {:?}, stats {:?}",
        (0..4)
            .map(|i| again.read_f32(i))
            .collect::<Result<Vec<_>, _>>()?,
        tier.stats()?
    );
    Ok(())
}
