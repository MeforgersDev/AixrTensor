//! Optional matched native worker throughput experiment; includes scoped
//! thread creation and output allocation on both sides. Actual pinning is
//! attempted only on the observed Linux affinity mask. No speed claim from
//! synthetic topology descriptions.
use aixr_cpu_opt::*;
use std::sync::atomic::AtomicBool;
fn main() {
    let (m, k, n) = (129usize, 257usize, 193usize);
    let a: Vec<_> = (0..m * k)
        .map(|i| ((i * 31 % 67) as f32 - 33.) / 16.)
        .collect();
    let w: Vec<_> = (0..k * n)
        .map(|i| ((i * 17 % 61) as f32 - 30.) / 16.)
        .collect();
    let bytes: Vec<_> = a.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut expected = vec![];
    for r in 0..m {
        for c in 0..n {
            expected.push(
                (0..k)
                    .map(|p| f64::from(a[r * k + p]) * f64::from(w[p * n + c]))
                    .sum::<f64>() as f32,
            );
        }
    }
    let cache = WeightCache::new(WeightCacheLimits::default()).unwrap();
    let h = cache
        .publish(
            1,
            1,
            WeightSource::F32 { k, n, values: &w },
            KernelPolicy::Auto,
        )
        .unwrap();
    let lease = cache.acquire(h).unwrap();
    let cpus = CpuTopology::discover()
        .ok()
        .map(|t| {
            t.allowed
                .into_iter()
                .take(4)
                .map(|c| c.logical_cpu)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let streams = if cpus.len() >= 2 {
        cpus.len()
    } else {
        std::thread::available_parallelism()
            .map(|v| v.get().min(4))
            .unwrap_or(1)
    };
    let mk = |workers| ResidentParallelConfig {
        workers,
        placement: if cpus.len() >= streams {
            WorkerPlacement::Pinned(cpus[..workers].to_vec())
        } else {
            WorkerPlacement::Unpinned
        },
        ..Default::default()
    };
    let mut one = mk(1);
    let mut many = mk(streams);
    let cancel = AtomicBool::new(false);
    let run = |config: ResidentParallelConfig| {
        lease.multiply_parallel(m, WeightLeft::F32(&bytes), config, &cancel)
    };
    match run(one.clone()) {
        Ok(_) => {}
        Err(CpuError::InvalidConfig(s)) if s.contains("sched_setaffinity") => {
            println!("pinning NOT_RUN: {s}");
            one.placement = WorkerPlacement::Unpinned;
            many.placement = WorkerPlacement::Unpinned;
        }
        Err(e) => panic!("{e}"),
    }
    let check = |r: &ResidentParallelRun| {
        assert_eq!(r.bytes.len(), expected.len() * 4);
        for (x, y) in r.bytes.as_chunks::<4>().0.iter().zip(&expected) {
            assert_eq!(f32::from_le_bytes(*x).to_bits(), y.to_bits())
        }
    };
    let sample = |cfg: ResidentParallelConfig| {
        let r = run(cfg).unwrap();
        check(&r);
        r
    };
    let x = sample(one.clone());
    let y = sample(many.clone());
    println!("shape={m}x{k}x{n}, independent F64 dyadic exact values={} each; retained RHS={}B output={}B, 1 vs {} scoped workers actual placement {:?}",expected.len(),lease.capacity_bytes(),x.output_capacity_bytes,streams,y.workers.iter().map(|w|(w.first_row,w.end_row,w.pinned_cpu,w.observed_cpu)).collect::<Vec<_>>());
    for _ in 0..3 {
        sample(one.clone());
        sample(many.clone());
    }
    let mut t1 = vec![];
    let mut t2 = vec![];
    for i in 0..15 {
        if i % 2 == 0 {
            t1.push(sample(one.clone()).elapsed_ns);
            t2.push(sample(many.clone()).elapsed_ns);
        } else {
            t2.push(sample(many.clone()).elapsed_ns);
            t1.push(sample(one.clone()).elapsed_ns);
        }
    }
    let stats = |name: &str, t: Vec<u128>| {
        let mut sorted = t.clone();
        sorted.sort_unstable();
        println!(
            "{name}: median_ns={} p95_ns={} raw_ns={t:?}",
            sorted[sorted.len() / 2],
            sorted[(sorted.len() * 95).div_ceil(100) - 1]
        );
    };
    stats("one worker", t1);
    stats("many workers", t2);
}
