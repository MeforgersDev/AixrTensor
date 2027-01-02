use std::{hint::black_box, time::Instant};
fn med(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
fn time<T>(f: impl FnOnce() -> T) -> f64 {
    let t = Instant::now();
    let r = black_box(f());
    let el = t.elapsed().as_secs_f64() * 1e6;
    black_box(r);
    el
}
fn main() {
    println!("Candle threads: {}", candle_core::utils::get_num_threads());
    #[cfg(target_arch = "x86_64")]
    println!(
        "AVX2={} AVX512={}",
        std::is_x86_feature_detected!("avx2"),
        std::is_x86_feature_detected!("avx512f")
    );
    for (m, k, n) in [
        (1, 32, 32),
        (1, 128, 128),
        (1, 512, 512),
        (4, 64, 64),
        (8, 128, 128),
        (16, 256, 256),
        (32, 384, 384),
        (64, 256, 512),
        (128, 256, 256),
        (256, 256, 256),
        (384, 384, 384),
        (5, 129, 65),
        (3, 17, 17),
    ] {
        let av: Vec<_> = (0..m * k)
            .map(|i| ((i * 17 % 257) as f32 - 128.) / 127.)
            .collect();
        let bv: Vec<_> = (0..k * n)
            .map(|i| ((i * 31 % 251) as f32 - 125.) / 125.)
            .collect();
        let a = aixr_core::Tensor::from_f32(av.clone(), &[m, k]).unwrap();
        let b = aixr_core::Tensor::from_f32(bv.clone(), &[k, n]).unwrap();
        let ba = aixr_core_baseline::Tensor::from_f32(av.clone(), &[m, k]).unwrap();
        let bb = aixr_core_baseline::Tensor::from_f32(bv.clone(), &[k, n]).unwrap();
        let ca = candle_core::Tensor::from_vec(av, (m, k), &candle_core::Device::Cpu).unwrap();
        let cb = candle_core::Tensor::from_vec(bv, (k, n), &candle_core::Device::Cpu).unwrap();
        let f = || aixr_core::ops::matmul(&a, &b).unwrap();
        let g = || aixr_core_baseline::ops::matmul(&ba, &bb).unwrap();
        let h = || ca.matmul(&cb).unwrap();
        let got = f().to_vec_f32().unwrap();
        assert!(got
            .iter()
            .zip(g().to_vec_f32().unwrap())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let reference = h().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let max = got
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        let relative = (got
            .iter()
            .zip(&reference)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / reference
                .iter()
                .map(|&a| f64::from(a).powi(2))
                .sum::<f64>()
                .max(1e-30))
        .sqrt();
        assert!(relative < 1e-4, "{relative}");
        for _ in 0..5 {
            black_box(f());
            black_box(g());
            black_box(h());
        }
        let mut ts = vec![];
        let mut bs = vec![];
        let mut cs = vec![];
        for i in 0..31 {
            match i % 3 {
                0 => {
                    ts.push(time(f));
                    bs.push(time(g));
                    cs.push(time(h));
                }
                1 => {
                    bs.push(time(g));
                    cs.push(time(h));
                    ts.push(time(f));
                }
                _ => {
                    cs.push(time(h));
                    ts.push(time(f));
                    bs.push(time(g));
                }
            }
        }
        let (x, y, z) = (med(&mut ts), med(&mut bs), med(&mut cs));
        println!("{m}x{k}x{n} native={x:.3}us baseline={y:.3}us candle={z:.3}us old_ratio={:.3} candle_ratio={:.3} max={max:.8} rel={relative:.8}",y/x,z/x);
    }
}
