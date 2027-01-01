//! Optional release benchmark with actual pinned ONNX Runtime reference.
//! All three native kernel routes share exactly one immutable dense pack,
//! one input and caller-owned output. ORT receives same dense logical inputs.
#[cfg(target_os = "linux")]
mod linux {
    use aixr_core::DType;
    use aixr_cpu_opt::{
        HierarchicalConfig, HierarchicalScratch, KernelPolicy, ResidentAlgorithm, ResidentRhs,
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
    struct Library(*mut c_void);
    impl Library {
        fn open(path: &str) -> Self {
            let path = CString::new(path).unwrap();
            let handle = unsafe { dlopen(path.as_ptr(), 2) };
            assert!(!handle.is_null());
            Self(handle)
        }
        fn symbol(&self, name: &CStr) -> *mut c_void {
            let s = unsafe { dlsym(self.0, name.as_ptr()) };
            assert!(!s.is_null());
            s
        }
    }
    impl Drop for Library {
        fn drop(&mut self) {
            unsafe { dlclose(self.0) };
        }
    }
    struct Ref {
        ctx: *mut c_void,
        step: Step,
        close: Close,
    }
    impl Ref {
        fn run(&self) {
            assert_eq!(unsafe { (self.step)(self.ctx) }, 0);
        }
    }
    impl Drop for Ref {
        fn drop(&mut self) {
            unsafe { (self.close)(self.ctx) };
        }
    }
    fn report(name: &str, raw: &[u128]) {
        let mut s = raw.to_vec();
        s.sort_unstable();
        println!(
            "{name}: median_ns={} p95_ns={} raw_ns={raw:?}",
            s[s.len() / 2],
            s[(s.len() * 95).div_ceil(100) - 1]
        );
    }
    pub fn main() {
        let path = std::env::args().nth(1).expect("reference shared library");
        let lib = Library::open(&path);
        // Safety: exact corresponding C helper signatures from mixed_ort.c.
        let open: Open = unsafe { std::mem::transmute(lib.symbol(c"mixed_ref_open")) };
        let step: Step = unsafe { std::mem::transmute(lib.symbol(c"mixed_ref_step")) };
        let close: Close = unsafe { std::mem::transmute(lib.symbol(c"mixed_ref_close")) };
        for (m, k, n) in [(17usize, 129usize, 67usize), (33, 513, 129)] {
            // Dyadic values remain exactly representable even in F32 sums
            // on these shapes; independent F64 oracle avoids native kernel.
            let mut a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 19 % 31) as f32 - 15.) / 16.)
                .collect();
            let mut b: Vec<f32> = (0..k * n)
                .map(|i| ((i * 31 % 41) as f32 - 20.) / 32.)
                .collect();
            let expected: Vec<f32> = (0..m * n)
                .map(|q| {
                    let row = q / n;
                    let col = q % n;
                    (0..k)
                        .map(|p| f64::from(a[row * k + p]) * f64::from(b[p * n + col]))
                        .sum::<f64>() as f32
                })
                .collect();
            let input: Vec<u8> = a.iter().flat_map(|x| x.to_le_bytes()).collect();
            let rhs = ResidentRhs::new(
                DType::F32,
                k,
                n,
                b.iter().copied().map(f64::from),
                64 << 20,
                KernelPolicy::Auto,
            )
            .unwrap();
            let h = HierarchicalConfig::default();
            let mut scratch = HierarchicalScratch::new(h, h.scratch_bytes().unwrap()).unwrap();
            let mut out = vec![0u8; m * n * 4];
            let mut ort = vec![0f32; m * n];
            // Safety: never resize the arrays while reference retains pointers.
            let ctx = unsafe { open(m, k, n, a.as_mut_ptr(), b.as_mut_ptr(), ort.as_mut_ptr()) };
            assert!(!ctx.is_null());
            let reference = Ref { ctx, step, close };
            let check = |out: &[u8]| {
                for (i, (got, want)) in out.as_chunks::<4>().0.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        f32::from_le_bytes(*got).to_bits(),
                        want.to_bits(),
                        "native {i}"
                    );
                }
            };
            rhs.multiply_tile_algorithm(
                m,
                &input,
                0..m * n,
                &mut out,
                || false,
                ResidentAlgorithm::MultiRow,
            )
            .unwrap();
            check(&out);
            rhs.multiply_tile_algorithm(
                m,
                &input,
                0..m * n,
                &mut out,
                || false,
                ResidentAlgorithm::Blocked { block_k: 128 },
            )
            .unwrap();
            check(&out);
            let evidence = rhs
                .multiply_hierarchical(m, &input, 0..m * n, &mut out, h, &mut scratch, || false)
                .unwrap();
            check(&out);
            reference.run();
            assert_eq!(ort, expected);
            let names = [
                "native multi-row",
                "native one-level K",
                "native two-level K/N",
                "ORT 1.22.0",
            ];
            let mut samples: [Vec<u128>; 4] = std::array::from_fn(|_| Vec::new());
            for round in 0..19 {
                // Rotate first route, check output after each measurement.
                for j in 0..4 {
                    let variant = (round + j) % 4;
                    let begin = Instant::now();
                    match variant {
                        0 => {
                            rhs.multiply_tile_algorithm(
                                m,
                                &input,
                                0..m * n,
                                &mut out,
                                || false,
                                ResidentAlgorithm::MultiRow,
                            )
                            .unwrap();
                        }
                        1 => {
                            rhs.multiply_tile_algorithm(
                                m,
                                &input,
                                0..m * n,
                                &mut out,
                                || false,
                                ResidentAlgorithm::Blocked { block_k: 128 },
                            )
                            .unwrap();
                        }
                        2 => {
                            rhs.multiply_hierarchical(
                                m,
                                &input,
                                0..m * n,
                                &mut out,
                                h,
                                &mut scratch,
                                || false,
                            )
                            .unwrap();
                        }
                        _ => reference.run(),
                    }
                    let ns = begin.elapsed().as_nanos();
                    if variant == 3 {
                        assert_eq!(ort, expected);
                    } else {
                        check(&out);
                    }
                    if round >= 2 {
                        samples[variant].push(ns);
                    }
                }
            }
            println!("shape={m}x{k}x{n} exact_values={} kernel={:?} actual_pack={}B native_input={}B native_output={}B worker_scratch={}B evidence={evidence:?}",
                expected.len(),rhs.kernel(),rhs.capacity_bytes(),input.capacity(),out.capacity(),scratch.capacity_bytes());
            for (name, sample) in names.into_iter().zip(&samples) {
                report(name, sample);
            }
            println!("actual ORT one-thread dense F32 output; internal provider allocations not independently instrumented");
        }
    }
}
#[cfg(target_os = "linux")]
fn main() {
    linux::main()
}
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("Optional ORT comparison requires Linux host");
}
