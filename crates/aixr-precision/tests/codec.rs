use aixr_precision::{Bf16, FloatClass, FloatFormat, F16};

fn spec(format: FloatFormat) -> (u32, u32, i32) {
    match format {
        FloatFormat::F16 => (10, 5, 15),
        FloatFormat::Bf16 => (7, 8, 127),
    }
}

/// Independent arithmetic interpretation of target encodings. This does not
/// reuse the production bit normalization algorithm.
fn mathematical_decode(format: FloatFormat, bits: u16) -> f64 {
    let (fraction_bits, exponent_bits, bias) = spec(format);
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = ((bits >> fraction_bits) & ((1 << exponent_bits) - 1)) as i32;
    let fraction = f64::from(bits & ((1 << fraction_bits) - 1));
    let unit = 2.0_f64.powi(-(fraction_bits as i32));
    if exponent == 0 {
        sign * fraction * unit * 2.0_f64.powi(1 - bias)
    } else if exponent == (1 << exponent_bits) - 1 {
        if fraction == 0.0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + fraction * unit) * 2.0_f64.powi(exponent - bias)
    }
}

fn max_finite(format: FloatFormat) -> u16 {
    match format {
        FloatFormat::F16 => 0x7bff,
        FloatFormat::Bf16 => 0x7f7f,
    }
}

/// Independent nearest representable finite value search plus IEEE overflow
/// midpoint. The production codec uses bit rounding, not this search.
fn mathematical_encode(format: FloatFormat, value: f64) -> u16 {
    if value.is_nan() {
        return format.canonical_nan_bits(value.is_sign_negative());
    }
    let sign = if value.is_sign_negative() { 0x8000 } else { 0 };
    let x = value.abs();
    let max_code = max_finite(format);
    let max = mathematical_decode(format, max_code);
    let previous = mathematical_decode(format, max_code - 1);
    let overflow_boundary = max + (max - previous) * 0.5;
    if x >= overflow_boundary {
        return format.infinity_bits(value.is_sign_negative());
    }
    if x >= max {
        return sign | max_code;
    }
    let mut lo = 0_u16;
    let mut hi = max_code;
    while hi - lo > 1 {
        let middle = lo + (hi - lo) / 2;
        if mathematical_decode(format, middle) <= x {
            lo = middle;
        } else {
            hi = middle;
        }
    }
    let lower = mathematical_decode(format, lo);
    let upper = mathematical_decode(format, hi);
    let midpoint = (lower + upper) * 0.5;
    let nearest = if x < midpoint {
        lo
    } else if x > midpoint {
        hi
    } else if lo & 1 == 0 {
        lo
    } else {
        hi
    };
    sign | nearest
}

#[test]
fn exhaustive_all_65536_bit_patterns_each_format_both_numeric_paths() {
    for format in [FloatFormat::F16, FloatFormat::Bf16] {
        let (_, fraction_bits, nan_fraction_count) = match format {
            FloatFormat::F16 => (5, 10, 1023),
            FloatFormat::Bf16 => (8, 7, 127),
        };
        let mut nan_count = 0;
        let mut subnormal_count = 0;
        for raw in 0..=u16::MAX {
            let mathematical = mathematical_decode(format, raw);
            let decoded64 = format.decode_f64(raw);
            let decoded32 = format.decode_f32(raw);
            let class = format.classify(raw);
            if mathematical.is_nan() {
                nan_count += 1;
                assert!(matches!(
                    class,
                    FloatClass::QuietNan | FloatClass::SignalingNan
                ));
                assert!(decoded64.is_nan());
                assert!(decoded32.is_nan());
                let negative = raw & 0x8000 != 0;
                assert_eq!(decoded64.is_sign_negative(), negative);
                assert_eq!(decoded32.is_sign_negative(), negative);
                assert_eq!(
                    format.encode_f64(decoded64),
                    format.canonical_nan_bits(negative)
                );
                assert_eq!(
                    format.encode_f32(decoded32),
                    format.canonical_nan_bits(negative)
                );
                assert_eq!(
                    matches!(class, FloatClass::QuietNan),
                    raw & (1 << (fraction_bits - 1)) != 0
                );
            } else {
                if matches!(class, FloatClass::Subnormal) {
                    subnormal_count += 1;
                }
                assert_eq!(
                    decoded64.to_bits(),
                    mathematical.to_bits(),
                    "{format:?} {raw:04x}"
                );
                assert_eq!(
                    decoded32.to_bits(),
                    (mathematical as f32).to_bits(),
                    "{format:?} {raw:04x}"
                );
                assert_eq!(format.encode_f64(decoded64), raw, "{format:?} {raw:04x}");
                assert_eq!(format.encode_f32(decoded32), raw, "{format:?} {raw:04x}");
            }
        }
        assert_eq!(nan_count, 2 * nan_fraction_count);
        assert_eq!(subnormal_count, 2 * nan_fraction_count);
    }
}

#[test]
fn exhaustive_adjacent_positive_and_negative_halfway_rounding() {
    for format in [FloatFormat::F16, FloatFormat::Bf16] {
        for lo in 0..max_finite(format) {
            let hi = lo + 1;
            let midpoint =
                (mathematical_decode(format, lo) + mathematical_decode(format, hi)) / 2.0;
            let below = f64::from_bits(midpoint.to_bits() - 1);
            let above = f64::from_bits(midpoint.to_bits() + 1);
            let even = if lo & 1 == 0 { lo } else { hi };
            assert_eq!(
                format.encode_f64(midpoint),
                even,
                "{format:?} midpoint after {lo:04x}"
            );
            assert_eq!(format.encode_f64(below), lo);
            assert_eq!(format.encode_f64(above), hi);
            assert_eq!(format.encode_f64(-midpoint), even | 0x8000);
            assert_eq!(format.encode_f64(-below), lo | 0x8000);
            assert_eq!(format.encode_f64(-above), hi | 0x8000);
            // Target halfways are also exactly representable in F32.
            assert_eq!(format.encode_f32(midpoint as f32), even);
            assert_eq!(format.encode_f32(-midpoint as f32), even | 0x8000);
        }
        let max = max_finite(format);
        let upper = mathematical_decode(format, max);
        let lower = mathematical_decode(format, max - 1);
        let overflow_mid = upper + (upper - lower) / 2.0;
        assert_eq!(format.encode_f64(overflow_mid), format.infinity_bits(false));
        assert_eq!(format.encode_f64(-overflow_mid), format.infinity_bits(true));
        assert_eq!(
            format.encode_f64(f64::from_bits(overflow_mid.to_bits() - 1)),
            max
        );
    }
}

#[test]
fn direct_binary64_encoding_does_not_double_round_through_f32() {
    for (format, hi) in [(FloatFormat::F16, 0x3c01), (FloatFormat::Bf16, 0x3f81)] {
        let lo = hi - 1;
        let middle = (mathematical_decode(format, lo) + mathematical_decode(format, hi)) * 0.5;
        let just_above = f64::from_bits(middle.to_bits() + 1);
        assert_eq!(format.encode_f64(just_above), hi);
        assert_eq!(format.encode_f32(just_above as f32), lo);
    }
}

#[test]
fn explicit_ieee_boundary_examples() {
    assert_eq!(F16::from_f32(1.0).to_bits(), 0x3c00);
    assert_eq!(F16::from_f32(-2.0).to_bits(), 0xc000);
    assert_eq!(F16::from_f32(65504.0).to_bits(), 0x7bff);
    assert_eq!(F16::from_f32(65520.0).to_bits(), 0x7c00);
    assert_eq!(F16::from_f64(2_f64.powi(-14)).to_bits(), 0x0400);
    assert_eq!(F16::from_f64(2_f64.powi(-24)).to_bits(), 1);
    assert_eq!(F16::from_f64(2_f64.powi(-25)).to_bits(), 0);
    assert_eq!(F16::from_f64(-2_f64.powi(-25)).to_bits(), 0x8000);
    assert_eq!(F16::from_bits(0x03ff).classify(), FloatClass::Subnormal);
    assert_eq!(F16::from_bits(0x7c01).classify(), FloatClass::SignalingNan);
    assert_eq!(F16::from_bits(0x7e01).classify(), FloatClass::QuietNan);
    assert_eq!(F16::from_bits(0xfe12).canonicalized_nan().to_bits(), 0xfe00);
    assert_eq!(Bf16::from_f32(1.0).to_bits(), 0x3f80);
    assert_eq!(Bf16::from_f64(2_f64.powi(-126)).to_bits(), 0x0080);
    assert_eq!(Bf16::from_f64(2_f64.powi(-133)).to_bits(), 1);
    assert_eq!(Bf16::from_f64(2_f64.powi(-134)).to_bits(), 0);
    assert_eq!(
        Bf16::from_bits(0xff81).canonicalized_nan().to_bits(),
        0xffc0
    );
    assert_eq!(
        Bf16::from_bits(0x8000).to_f32().to_bits(),
        (-0.0_f32).to_bits()
    );
    assert!(Bf16::from_bits(0xff80).to_f64().is_sign_negative());
    assert!(F16::from_bits(0x7c00).is_infinite());
    assert!(F16::from_bits(0x7e12).is_nan());
    assert!(F16::from_bits(0x7bff).is_finite());
}

#[test]
fn randomized_source_bit_patterns_match_independent_nearest_search() {
    let mut seed = 0x5e17_229a_a851_01de_u64;
    for format in [FloatFormat::F16, FloatFormat::Bf16] {
        for _ in 0..12_000 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = f32::from_bits((seed >> 32) as u32);
            assert_eq!(
                format.encode_f32(x),
                mathematical_encode(format, f64::from(x))
            );
            let y = f64::from_bits(seed);
            assert_eq!(format.encode_f64(y), mathematical_encode(format, y));
        }
    }
}
