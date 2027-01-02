//! Strict native dense contraction. Register tiles preserve ascending K and
//! a separate multiply/add at native precision; no FMA or reassociation.
//! All memory and feature checks precede the small architecture boundary.
use super::Float;

fn portable<T: Float>(a: &[T], b: &[T], c: &mut [T], m: usize, k: usize, n: usize) {
    if n == 1 {
        // Matrix-vector: avoid revisiting a one-element output slice
        // between products. The scalar recurrence remains in K order.
        for (row, dst) in a.chunks_exact(k).zip(c.iter_mut()) {
            *dst = row.iter().zip(b).fold(T::ZERO, |acc, (&x, &y)| acc + x * y);
        }
        return;
    }
    if k < 8 || n < 4 {
        for (row, dst) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
            for (&x, br) in row.iter().zip(b.chunks_exact(n)) {
                for (z, &y) in dst.iter_mut().zip(br) {
                    *z = *z + x * y;
                }
            }
        }
        return;
    }
    const MC: usize = 32;
    const NC: usize = 128;
    const KC: usize = 128;
    for ii in (0..m).step_by(MC) {
        for jj in (0..n).step_by(NC) {
            let end_j = jj.saturating_add(NC).min(n);
            for kk in (0..k).step_by(KC) {
                let end_k = kk.saturating_add(KC).min(k);
                for i in ii..ii.saturating_add(MC).min(m) {
                    let row = &mut c[i * n + jj..i * n + end_j];
                    for (p, &x) in a[i * k + kk..i * k + end_k].iter().enumerate() {
                        let br = &b[(kk + p) * n + jj..(kk + p) * n + end_j];
                        for (dst, &y) in row.iter_mut().zip(br) {
                            *dst = *dst + x * y;
                        }
                    }
                }
            }
        }
    }
}
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
mod x86 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    /// Each call computes an up-to-eight-row by two-vector tile (or one
    /// vector for the last column group); no scratch panel allocation.
    /// Consecutive K blocks may reuse the output tile without changing
    /// accumulation order.
    macro_rules! kernel {
        ($name:ident,$t:ty,$feat:literal,$lanes:expr,$load:ident,$store:ident,$broadcast:ident,$mul:ident,$add:ident,$zero:ident) => {
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable=$feat)]
            unsafe fn $name<const R: usize, const W: usize>(
                a: &[$t],
                b: &[$t],
                c: &mut [$t],
                k: usize,
                n: usize,
                row: usize,
                col: usize,
                begin: usize,
                end: usize,
            ) {
                // SAFETY: caller checked exact dense matrix extents;
                // each row and full SIMD column range is in bounds,
                // K is ascending and disjoint mutable C cannot alias inputs.
                unsafe {
                    let mut acc = [[$zero(); W]; R];
                    for (r, ar) in acc.iter_mut().enumerate() {
                        for (w, v) in ar.iter_mut().enumerate() {
                            *v = $load(c.as_ptr().add((row + r) * n + col + w * $lanes));
                        }
                    }
                    for p in begin..end {
                        let mut bv = [$zero(); W];
                        for (w, v) in bv.iter_mut().enumerate() {
                            *v = $load(b.as_ptr().add(p * n + col + w * $lanes));
                        }
                        for (r, ar) in acc.iter_mut().enumerate() {
                            let av = $broadcast(*a.get_unchecked((row + r) * k + p));
                            for (dest, &rhs) in ar.iter_mut().zip(&bv) {
                                *dest = $add(*dest, $mul(av, rhs));
                            }
                        }
                    }
                    for (r, ar) in acc.iter().enumerate() {
                        for (w, &v) in ar.iter().enumerate() {
                            $store(c.as_mut_ptr().add((row + r) * n + col + w * $lanes), v);
                        }
                    }
                }
            }
        };
    }
    kernel!(
        avx_f32,
        f32,
        "avx2",
        8,
        _mm256_loadu_ps,
        _mm256_storeu_ps,
        _mm256_set1_ps,
        _mm256_mul_ps,
        _mm256_add_ps,
        _mm256_setzero_ps
    );
    kernel!(
        avx_f64,
        f64,
        "avx2",
        4,
        _mm256_loadu_pd,
        _mm256_storeu_pd,
        _mm256_set1_pd,
        _mm256_mul_pd,
        _mm256_add_pd,
        _mm256_setzero_pd
    );
    #[cfg(target_arch = "x86_64")]
    kernel!(
        wide_f32,
        f32,
        "avx512f",
        16,
        _mm512_loadu_ps,
        _mm512_storeu_ps,
        _mm512_set1_ps,
        _mm512_mul_ps,
        _mm512_add_ps,
        _mm512_setzero_ps
    );
    #[cfg(target_arch = "x86_64")]
    kernel!(
        wide_f64,
        f64,
        "avx512f",
        8,
        _mm512_loadu_pd,
        _mm512_storeu_pd,
        _mm512_set1_pd,
        _mm512_mul_pd,
        _mm512_add_pd,
        _mm512_setzero_pd
    );
    macro_rules! vector_row {
        ($name:ident,$t:ty,$feat:literal,$lanes:expr,$load:ident,$store:ident,$broadcast:ident,$mul:ident,$add:ident) => {
            #[target_feature(enable=$feat)]
            unsafe fn $name(a: &[$t], b: &[$t], out: &mut [$t], k: usize, n: usize) {
                // SAFETY: caller validates dense 1xK and KxN extents, and
                // runtime ISA; vector loads only cover complete columns.
                unsafe {
                    for (p, &value) in a.iter().take(k).enumerate() {
                        let x = $broadcast(value);
                        let mut j = 0;
                        while n - j >= 4 * $lanes {
                            for w in 0..4 {
                                let at = j + w * $lanes;
                                let c = $load(out.as_ptr().add(at));
                                let y = $load(b.as_ptr().add(p * n + at));
                                $store(out.as_mut_ptr().add(at), $add(c, $mul(x, y)));
                            }
                            j += 4 * $lanes;
                        }
                        while n - j >= $lanes {
                            let c = $load(out.as_ptr().add(j));
                            let y = $load(b.as_ptr().add(p * n + j));
                            $store(out.as_mut_ptr().add(j), $add(c, $mul(x, y)));
                            j += $lanes;
                        }
                        for col in j..n {
                            out[col] += value * b[p * n + col];
                        }
                    }
                }
            }
        };
    }
    vector_row!(
        row_avx_f32,
        f32,
        "avx2",
        8,
        _mm256_loadu_ps,
        _mm256_storeu_ps,
        _mm256_set1_ps,
        _mm256_mul_ps,
        _mm256_add_ps
    );
    vector_row!(
        row_avx_f64,
        f64,
        "avx2",
        4,
        _mm256_loadu_pd,
        _mm256_storeu_pd,
        _mm256_set1_pd,
        _mm256_mul_pd,
        _mm256_add_pd
    );
    #[cfg(target_arch = "x86_64")]
    vector_row!(
        row_wide_f32,
        f32,
        "avx512f",
        16,
        _mm512_loadu_ps,
        _mm512_storeu_ps,
        _mm512_set1_ps,
        _mm512_mul_ps,
        _mm512_add_ps
    );
    #[cfg(target_arch = "x86_64")]
    vector_row!(
        row_wide_f64,
        f64,
        "avx512f",
        8,
        _mm512_loadu_pd,
        _mm512_storeu_pd,
        _mm512_set1_pd,
        _mm512_mul_pd,
        _mm512_add_pd
    );
    macro_rules! dispatch_rows {
        ($ker:ident,$r:expr,$w:literal,$($arg:expr),*) => {
            match $r {
                1=>$ker::<1,$w>($($arg),*), 2=>$ker::<2,$w>($($arg),*),
                3=>$ker::<3,$w>($($arg),*), 4=>$ker::<4,$w>($($arg),*),
                5=>$ker::<5,$w>($($arg),*), 6=>$ker::<6,$w>($($arg),*),
                7=>$ker::<7,$w>($($arg),*), 8=>$ker::<8,$w>($($arg),*),
                _=>unreachable!("row tile is 1..=8")
            }
        }
    }
    macro_rules! driver {
        ($name:ident,$t:ty,$supported:expr,$lanes:expr,$mr:expr,$ker:ident,$rowker:ident) => {
            pub(super) fn $name(a: &[$t], b: &[$t], c: &mut [$t], m: usize, k: usize, n: usize) {
                assert_eq!(m.checked_mul(k), Some(a.len()));
                assert_eq!(k.checked_mul(n), Some(b.len()));
                assert_eq!(m.checked_mul(n), Some(c.len()));
                assert!($supported);
                if m == 1 && n >= 256 {
                    // Streaming matrix-vector (row times matrix) keeps
                    // the output in a small cache footprint and scans
                    // the RHS in one contiguous pass.
                    unsafe {
                        $rowker(a, b, c, k, n);
                    }
                    return;
                }
                // Bound K and N blocks so a block of B plus A/output
                // can stay in cache. Row microtiles reuse every B load.
                const KC: usize = 128;
                const NC: usize = 128;
                for jj in (0..n).step_by(NC) {
                    let end_j = jj.saturating_add(NC).min(n);
                    for kk in (0..k).step_by(KC) {
                        let end_k = kk.saturating_add(KC).min(k);
                        for row in (0..m).step_by($mr) {
                            let rows = (m - row).min($mr);
                            let mut col = jj;
                            // SAFETY: dense extent, feature availability,
                            // row count and full vector columns checked.
                            unsafe {
                                while end_j - col >= 2 * $lanes {
                                    dispatch_rows!(
                                        $ker, rows, 2, a, b, c, k, n, row, col, kk, end_k
                                    );
                                    col += 2 * $lanes;
                                }
                                if end_j - col >= $lanes {
                                    dispatch_rows!(
                                        $ker, rows, 1, a, b, c, k, n, row, col, kk, end_k
                                    );
                                    col += $lanes;
                                }
                            }
                            for i in row..row + rows {
                                let dst = &mut c[i * n + col..i * n + end_j];
                                for p in kk..end_k {
                                    let x = a[i * k + p];
                                    for (z, &y) in
                                        dst.iter_mut().zip(&b[p * n + col..p * n + end_j])
                                    {
                                        *z += x * y;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
    }
    driver!(
        run_avx_f32,
        f32,
        std::is_x86_feature_detected!("avx2"),
        8,
        4,
        avx_f32,
        row_avx_f32
    );
    driver!(
        run_avx_f64,
        f64,
        std::is_x86_feature_detected!("avx2"),
        4,
        4,
        avx_f64,
        row_avx_f64
    );
    #[cfg(target_arch = "x86_64")]
    driver!(
        run_wide_f32,
        f32,
        std::is_x86_feature_detected!("avx512f"),
        16,
        8,
        wide_f32,
        row_wide_f32
    );
    #[cfg(target_arch = "x86_64")]
    driver!(
        run_wide_f64,
        f64,
        std::is_x86_feature_detected!("avx512f"),
        8,
        8,
        wide_f64,
        row_wide_f64
    );
}
macro_rules! route {
    ($name:ident,$t:ty,$avx:ident,$wide:ident,$lanes:expr) => {
        pub(super) fn $name(a: &[$t], b: &[$t], c: &mut [$t], m: usize, k: usize, n: usize) {
            #[cfg(target_arch = "x86_64")]
            if n >= 2 * $lanes && k >= 16 && std::is_x86_feature_detected!("avx512f") {
                return x86::$wide(a, b, c, m, k, n);
            }
            #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
            if n >= $lanes && k >= 8 && std::is_x86_feature_detected!("avx2") {
                return x86::$avx(a, b, c, m, k, n);
            }
            portable(a, b, c, m, k, n)
        }
    };
}
route!(matrix_f32, f32, run_avx_f32, run_wide_f32, 8);
route!(matrix_f64, f64, run_avx_f64, run_wide_f64, 4);
