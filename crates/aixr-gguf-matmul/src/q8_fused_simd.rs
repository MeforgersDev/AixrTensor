//! Portable/AVX2 identical eight-lane integer-dot and fused accumulation.
pub(super) fn scalar(acc: &mut [f32; 8], weights: &[u8; 32], input: &[i8; 32], scale: f32) {
    for ((lane, w), a) in acc
        .iter_mut()
        .zip(weights.as_chunks::<4>().0)
        .zip(input.as_chunks::<4>().0)
    {
        let dot = w
            .iter()
            .zip(a)
            .map(|(&w, &a)| i32::from(w as i8) * i32::from(a))
            .sum::<i32>();
        *lane = scale.mul_add(dot as f32, *lane);
    }
}
pub(super) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
pub(super) fn update(
    acc: &mut [f32; 8],
    weights: &[u8; 32],
    input: &[i8; 32],
    scale: f32,
    use_simd: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_simd {
        // SAFETY: caller resolves CPU feature support once; arrays provide
        // at least 32 bytes each and unaligned vector loads/stores are used.
        unsafe {
            avx2(acc, weights, input, scale);
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_simd;
    scalar(acc, weights, input, scale);
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2(acc: &mut [f32; 8], weights: &[u8; 32], input: &[i8; 32], scale: f32) {
    use std::arch::x86_64::*;
    // Expand signed bytes to i16, then sum two pairwise i32 dot vectors.
    // Horizontal add combines adjacent pairs into four-product groups.
    // Reorder 64-bit lanes from half-local ordering into element order.
    unsafe {
        let wl = _mm256_cvtepi8_epi16(_mm_loadu_si128(weights.as_ptr().cast()));
        let wh = _mm256_cvtepi8_epi16(_mm_loadu_si128(weights.as_ptr().add(16).cast()));
        let il = _mm256_cvtepi8_epi16(_mm_loadu_si128(input.as_ptr().cast()));
        let ih = _mm256_cvtepi8_epi16(_mm_loadu_si128(input.as_ptr().add(16).cast()));
        let low = _mm256_madd_epi16(wl, il);
        let high = _mm256_madd_epi16(wh, ih);
        let groups = _mm256_permute4x64_epi64::<0xD8>(_mm256_hadd_epi32(low, high));
        let a = _mm256_loadu_ps(acc.as_ptr());
        _mm256_storeu_ps(
            acc.as_mut_ptr(),
            _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(groups), a),
        );
    }
}
/// Exact total signed 32-byte dot. Unlike maddubs, signed widening avoids
/// pairwise i16 saturation for arbitrary Q8 coefficients and activations.
pub(super) fn exact_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
pub(super) fn exact_dot(weights: &[u8; 32], input: &[i8; 32], simd: bool) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: capability resolved at the invocation, 32-byte arrays.
        return unsafe { exact_avx2(weights, input) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = simd;
    weights
        .iter()
        .zip(input)
        .map(|(&w, &x)| i32::from(w as i8) * i32::from(x))
        .sum()
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn exact_avx2(weights: &[u8; 32], input: &[i8; 32]) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let wl = _mm256_cvtepi8_epi16(_mm_loadu_si128(weights.as_ptr().cast()));
        let wh = _mm256_cvtepi8_epi16(_mm_loadu_si128(weights.as_ptr().add(16).cast()));
        let il = _mm256_cvtepi8_epi16(_mm_loadu_si128(input.as_ptr().cast()));
        let ih = _mm256_cvtepi8_epi16(_mm_loadu_si128(input.as_ptr().add(16).cast()));
        let both = _mm256_add_epi32(_mm256_madd_epi16(wl, il), _mm256_madd_epi16(wh, ih));
        let combined = _mm_add_epi32(
            _mm256_castsi256_si128(both),
            _mm256_extracti128_si256::<1>(both),
        );
        let pair = _mm_add_epi32(combined, _mm_shuffle_epi32::<0x4e>(combined));
        _mm_cvtsi128_si32(_mm_add_epi32(pair, _mm_shuffle_epi32::<0xb1>(pair)))
    }
}
/// Decode low nibbles then high nibbles to the signed 32-code Q4_0
/// representation used by exact integer dot kernels.
pub(super) fn unpack_q4(bytes: &[u8; 16], simd: bool) -> [u8; 32] {
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: same feature check and full 16-byte input array.
        return unsafe { unpack_q4_avx2(bytes) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = simd;
    std::array::from_fn(|i| (((bytes[i % 16] >> if i < 16 { 0 } else { 4 }) & 15) as i8 - 8) as u8)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_q4_avx2(bytes: &[u8; 16]) -> [u8; 32] {
    use std::arch::x86_64::*;
    unsafe {
        let x = _mm_loadu_si128(bytes.as_ptr().cast());
        let mask = _mm_set1_epi8(15);
        let bias = _mm_set1_epi8(8);
        let lo = _mm_sub_epi8(_mm_and_si128(x, mask), bias);
        let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(x), mask), bias);
        let mut out = [0u8; 32];
        _mm_storeu_si128(out.as_mut_ptr().cast(), lo);
        _mm_storeu_si128(out.as_mut_ptr().add(16).cast(), hi);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_signed_dot_fma_lanes() {
        if !available() {
            return;
        }
        let mut state = 0x54a512cdu32;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        };
        let mut a = [0.; 8];
        let mut b = [0.; 8];
        for i in 0..4096 {
            let w = std::array::from_fn(|_| random());
            let x = std::array::from_fn(|_| random() as i8);
            let d = (i % 251) as f32 / 8192. - 0.015625;
            scalar(&mut a, &w, &x, d);
            update(&mut b, &w, &x, d, true);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
        println!("32768 exact signed four-product fused lane updates");
    }
}
