//! Optional same-process native/ORT comparison with independent pre-timing
//! mathematical oracle. No linked external execution dependency for library.
#[cfg(target_os = "linux")]
mod linux {
    use aixr_cpu_opt::{
        AffineWeights, KernelPolicy, WeightCache, WeightCacheLimits, WeightLeft, WeightSource,
    };
    use std::{
        ffi::{c_char, c_int, c_void, CStr, CString},
        time::Instant,
    };
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }
    type Open =
        unsafe extern "C" fn(usize, usize, usize, *mut f32, *mut f32, *mut f32) -> *mut c_void;
    type Step = unsafe extern "C" fn(*mut c_void) -> c_int;
    type Close = unsafe extern "C" fn(*mut c_void);
    struct RefLib(*mut c_void);
    impl RefLib {
        fn open(path: &str) -> Self {
            let path = CString::new(path).unwrap();
            // Safety: the supplied local shared library is compiled by the
            // reference script; NUL-terminated path valid during dlopen.
            let h = unsafe { dlopen(path.as_ptr(), 2) };
            assert!(!h.is_null());
            Self(h)
        }
        fn symbol(&self, name: &CStr) -> *mut c_void {
            let p = unsafe { dlsym(self.0, name.as_ptr()) };
            assert!(!p.is_null());
            p
        }
    }
    impl Drop for RefLib {
        fn drop(&mut self) {
            unsafe {
                dlclose(self.0);
            }
        }
    }
    struct Session {
        ctx: *mut c_void,
        step: Step,
        close: Close,
    }
    impl Drop for Session {
        fn drop(&mut self) {
            unsafe { (self.close)(self.ctx) }
        }
    }
    impl Session {
        fn run(&self) {
            assert_eq!(unsafe { (self.step)(self.ctx) }, 0)
        }
    }
    fn stats(label: &str, mut samples: Vec<u128>) {
        let raw = samples.clone();
        samples.sort_unstable();
        let i = (samples.len() * 95).div_ceil(100) - 1;
        println!(
            "{label}: median_ns={} p95_ns={} raw_ns={raw:?}",
            samples[samples.len() / 2],
            samples[i]
        );
    }
    pub fn run() {
        let path = std::env::args()
            .nth(1)
            .expect("reference shared library path");
        let lib = RefLib::open(&path);
        // Safety: these exact C ABI signatures correspond to the companion
        // mixed_ort.c helper. Library outlives native Session wrapper.
        let open: Open = unsafe { std::mem::transmute(lib.symbol(c"mixed_ref_open")) };
        let step: Step = unsafe { std::mem::transmute(lib.symbol(c"mixed_ref_step")) };
        let close: Close = unsafe { std::mem::transmute(lib.symbol(c"mixed_ref_close")) };
        let (m, k, n) = (33usize, 129usize, 65usize);
        let mut a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 13 % 31) as f32 - 15.) / 16.)
            .collect();
        let scales: Vec<_> = (0..n).map(|i| 1. / (1 << (i % 5 + 2)) as f32).collect();
        let zeros: Vec<_> = (0..n).map(|i| (i % 37 + 91) as u8).collect();
        let codes: Vec<_> = (0..n * k).map(|i| (i * 29 % 119 + 50) as u8).collect();
        let affine = AffineWeights::from_parts(
            n,
            k,
            scales.clone(),
            zeros.clone(),
            codes.clone(),
            1_000_000,
        )
        .unwrap();
        let mut b: Vec<f32> = (0..k * n)
            .map(|i| {
                let col = i % n;
                let row = i / n;
                scales[col] * (i16::from(codes[col * k + row]) - i16::from(zeros[col])) as f32
            })
            .collect();
        let mut expected = vec![0.; m * n];
        for r in 0..m {
            for c in 0..n {
                // All operands dyadic and bounded, exact mathematical sum then
                // one F32 cast is independent of native F32 accumulation.
                let sum = (0..k)
                    .map(|p| f64::from(a[r * k + p]) * f64::from(b[p * n + c]))
                    .sum::<f64>();
                expected[r * n + c] = sum as f32;
            }
        }
        let a_bytes: Vec<_> = a.iter().flat_map(|x| x.to_le_bytes()).collect();
        let cache = WeightCache::new(WeightCacheLimits::default()).unwrap();
        let start = Instant::now();
        let h = cache
            .publish(1, 1, WeightSource::Affine(&affine), KernelPolicy::Auto)
            .unwrap();
        let pack_ns = start.elapsed().as_nanos();
        let l = cache.acquire(h).unwrap();
        let mut native = vec![0; m * n * 4];
        let mut reference = vec![0f32; m * n];
        // Safety: C retains these pointers into Vec allocations until close.
        // We never resize or move their backing; writes by C occur only inside
        // run calls with no concurrent Rust reads.
        let start = Instant::now();
        let ctx = unsafe {
            open(
                m,
                k,
                n,
                a.as_mut_ptr(),
                b.as_mut_ptr(),
                reference.as_mut_ptr(),
            )
        };
        assert!(!ctx.is_null());
        let ort = Session { ctx, step, close };
        let ort_open_ns = start.elapsed().as_nanos();
        let run_native = |out: &mut [u8]| {
            l.multiply_tile(m, WeightLeft::F32(&a_bytes), 0..m * n, out, || false)
                .unwrap()
        };
        let check = |native: &[u8], reference: &[f32]| {
            assert_eq!(native.len(), reference.len() * 4);
            for (i, ((got, other), expect)) in native
                .as_chunks::<4>()
                .0
                .iter()
                .zip(reference)
                .zip(&expected)
                .enumerate()
            {
                let x = f32::from_le_bytes(*got);
                assert_eq!(x.to_bits(), expect.to_bits(), "native {i}");
                assert_eq!(other.to_bits(), expect.to_bits(), "ORT {i}");
            }
        };
        let evidence = run_native(&mut native);
        ort.run();
        check(&native, &reference);
        println!(
            "same input independent F64 oracle native+ORT exact values={} kernel={:?}",
            expected.len(),
            l.kernel()
        );
        for _ in 0..3 {
            run_native(&mut native);
            ort.run();
            check(&native, &reference)
        }
        let mut native_samples = Vec::new();
        let mut ort_samples = Vec::new();
        for index in 0..31 {
            if index % 2 == 0 {
                let begin = Instant::now();
                run_native(&mut native);
                native_samples.push(begin.elapsed().as_nanos());
                let begin = Instant::now();
                ort.run();
                ort_samples.push(begin.elapsed().as_nanos());
            } else {
                let begin = Instant::now();
                ort.run();
                ort_samples.push(begin.elapsed().as_nanos());
                let begin = Instant::now();
                run_native(&mut native);
                native_samples.push(begin.elapsed().as_nanos());
            }
            check(&native, &reference);
        }
        println!("shape={m}x{k}x{n} native_retained_pack={}B compact_original={}B ORT_expanded_B={}B input={}B output={}B native_dense_conversion={}B native_pack_ns={pack_ns} ort_session_open_ns={ort_open_ns}",
            l.capacity_bytes(),affine.capacity_bytes(),b.capacity()*4,a_bytes.capacity(),native.capacity(),evidence.dense_conversion_bytes);
        println!("distinct retained B formats; ORT provider internal scratch/RSS not observable in this driver, no external speed-equivalence claim");
        stats("Native retained affine", native_samples);
        stats("ORT decoded F32 reference", ort_samples);
    }
}
#[cfg(target_os = "linux")]
fn main() {
    linux::run()
}
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("Optional actual ORT reference helper is Linux-only")
}
