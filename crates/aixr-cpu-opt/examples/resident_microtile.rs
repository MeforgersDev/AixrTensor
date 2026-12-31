//! Kernel-only retained RHS benchmark, with identical preallocated buffers
//! and finite deterministic inputs. This driver alternates the original
//! single-row and four-row paths for a directly scoped comparison.
use aixr_core::DType;
use aixr_cpu_opt::{KernelPolicy, ResidentRhs};
use std::time::Instant;
fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((x >> 33) % 2049) as f64 / 1024. - 1.
        })
        .collect()
}
fn bytes(v: &[f64], dt: DType) -> Vec<u8> {
    match dt {
        DType::F32 => v.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect(),
        DType::F64 => v.iter().flat_map(|&x| x.to_le_bytes()).collect(),
    }
}
fn oracle(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, dt: DType) -> Vec<u8> {
    let mut expected = Vec::new();
    for i in 0..m {
        for j in 0..n {
            match dt {
                DType::F32 => {
                    let mut c = 0f32;
                    for p in 0..k {
                        c += (a[i * k + p] as f32) * (b[p * n + j] as f32);
                    }
                    expected.extend_from_slice(&c.to_le_bytes());
                }
                DType::F64 => {
                    let mut c = 0f64;
                    for p in 0..k {
                        c += a[i * k + p] * b[p * n + j];
                    }
                    expected.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
    }
    expected
}
fn bench(m: usize, k: usize, n: usize, dt: DType) -> Result<(), Box<dyn std::error::Error>> {
    let a = values(m * k, 1);
    let b = values(k * n, 2);
    let expected = oracle(&a, &b, m, k, n, dt);
    let left = bytes(&a, dt);
    let rhs = ResidentRhs::new(dt, k, n, b.iter().copied(), 2 << 20, KernelPolicy::Auto)?;
    let mut out = vec![0; expected.len()];
    let mut old = vec![0; expected.len()];
    let before = rhs.multiply_tile_single_row(m, &left, 0..m * n, &mut old, || false)?;
    let after = rhs.multiply_tile(m, &left, 0..m * n, &mut out, || false)?;
    assert_eq!(old, expected);
    assert_eq!(out, expected);
    assert_eq!(before.multirow_blocks, 0);
    println!(
        "PARITY PASS dtype={dt:?} {m}x{k}x{n} exact={} blocks={}",
        m * n,
        after.multirow_blocks
    );
    for _ in 0..5 {
        std::hint::black_box(rhs.multiply_tile_single_row(m, &left, 0..m * n, &mut old, || false)?);
        std::hint::black_box(rhs.multiply_tile(m, &left, 0..m * n, &mut out, || false)?);
    }
    let mut single = Vec::<u64>::new();
    let mut multi = Vec::<u64>::new();
    let mut one = || -> Result<u64, Box<dyn std::error::Error>> {
        let start = Instant::now();
        std::hint::black_box(rhs.multiply_tile_single_row(m, &left, 0..m * n, &mut old, || false)?);
        Ok(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX))
    };
    let mut many = || -> Result<u64, Box<dyn std::error::Error>> {
        let start = Instant::now();
        std::hint::black_box(rhs.multiply_tile(m, &left, 0..m * n, &mut out, || false)?);
        Ok(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX))
    };
    for i in 0..31 {
        if i % 2 == 0 {
            single.push(one()?);
            multi.push(many()?);
        } else {
            multi.push(many()?);
            single.push(one()?);
        }
    }
    assert_eq!(old, expected);
    assert_eq!(out, expected);
    let mut sa = single.clone();
    sa.sort_unstable();
    let mut sb = multi.clone();
    sb.sort_unstable();
    println!("TIMING dtype={dt:?} {m}x{k}x{n} scope=resident_preallocated_kernel samples=31 warmups=5 single_row_ms={:.6} single_row_p95_ms={:.6} multirow_ms={:.6} multirow_p95_ms={:.6} rhs_capacity={} simd_groups={} scalar_elements={} multirow_blocks={}",sa[15] as f64/1e6,sa[29] as f64/1e6,sb[15] as f64/1e6,sb[29] as f64/1e6,rhs.capacity_bytes(),after.simd_groups,after.scalar_elements,after.multirow_blocks);
    println!("SAMPLE_NS single={single:?}");
    println!("SAMPLE_NS multirow={multi:?}");
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    for dt in [DType::F32, DType::F64] {
        for (m, k, n) in [(192, 192, 192), (257, 251, 259)] {
            bench(m, k, n, dt)?;
        }
    }
    Ok(())
}
