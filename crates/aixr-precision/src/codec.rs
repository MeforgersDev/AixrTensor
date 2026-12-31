//! Bit-exact conversion between IEEE binary32/binary64 and two compact
//! IEEE-style binary formats. Rounding is round-to-nearest, ties-to-even.
//!
//! Every finite target encoding, signed zero and infinity round-trips
//! exactly. The explicit NaN policy canonicalizes all NaNs to the signed
//! quiet NaN with the highest fraction bit set; raw from_bits preserves
//! payload bits until a numeric conversion is requested.

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FloatFormat {
    F16,
    Bf16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FloatClass {
    Zero,
    Subnormal,
    Normal,
    Infinite,
    QuietNan,
    SignalingNan,
}

#[derive(Clone, Copy)]
struct BinarySpec {
    fraction_bits: u32,
    exponent_bits: u32,
    bias: i32,
}

impl BinarySpec {
    const fn exponent_mask(self) -> u64 {
        (1_u64 << self.exponent_bits) - 1
    }
    const fn fraction_mask(self) -> u64 {
        (1_u64 << self.fraction_bits) - 1
    }
    const fn min_exponent(self) -> i32 {
        1 - self.bias
    }
    const fn max_exponent(self) -> i32 {
        self.exponent_mask() as i32 - 1 - self.bias
    }
    const fn quiet_bit(self) -> u64 {
        1_u64 << (self.fraction_bits - 1)
    }
}

const BINARY32: BinarySpec = BinarySpec {
    fraction_bits: 23,
    exponent_bits: 8,
    bias: 127,
};
const BINARY64: BinarySpec = BinarySpec {
    fraction_bits: 52,
    exponent_bits: 11,
    bias: 1023,
};

impl FloatFormat {
    const fn spec(self) -> BinarySpec {
        match self {
            Self::F16 => BinarySpec {
                fraction_bits: 10,
                exponent_bits: 5,
                bias: 15,
            },
            Self::Bf16 => BinarySpec {
                fraction_bits: 7,
                exponent_bits: 8,
                bias: 127,
            },
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
        }
    }

    pub const fn bytes_per_element(self) -> usize {
        2
    }

    pub const fn canonical_nan_bits(self, negative: bool) -> u16 {
        let spec = self.spec();
        ((negative as u16) << 15)
            | ((spec.exponent_mask() as u16) << spec.fraction_bits)
            | spec.quiet_bit() as u16
    }

    pub const fn infinity_bits(self, negative: bool) -> u16 {
        let spec = self.spec();
        ((negative as u16) << 15) | ((spec.exponent_mask() as u16) << spec.fraction_bits)
    }

    pub const fn classify(self, bits: u16) -> FloatClass {
        let spec = self.spec();
        let exponent = (bits as u64 >> spec.fraction_bits) & spec.exponent_mask();
        let fraction = bits as u64 & spec.fraction_mask();
        if exponent == 0 {
            if fraction == 0 {
                FloatClass::Zero
            } else {
                FloatClass::Subnormal
            }
        } else if exponent == spec.exponent_mask() {
            if fraction == 0 {
                FloatClass::Infinite
            } else if fraction & spec.quiet_bit() != 0 {
                FloatClass::QuietNan
            } else {
                FloatClass::SignalingNan
            }
        } else {
            FloatClass::Normal
        }
    }

    /// Direct binary32 -> compact conversion, preserving sign including NaN.
    pub fn encode_f32(self, value: f32) -> u16 {
        encode(u64::from(value.to_bits()), BINARY32, self)
    }

    /// Direct binary64 -> compact conversion. No intervening binary32
    /// cast, so midpoint cases are not subject to double rounding.
    pub fn encode_f64(self, value: f64) -> u16 {
        encode(value.to_bits(), BINARY64, self)
    }

    pub fn decode_f64(self, bits: u16) -> f64 {
        let sign = u64::from(bits & 0x8000) << 48;
        let spec = self.spec();
        let fraction = u64::from(bits) & spec.fraction_mask();
        let exponent = (u64::from(bits) >> spec.fraction_bits) & spec.exponent_mask();
        match self.classify(bits) {
            FloatClass::QuietNan | FloatClass::SignalingNan => {
                f64::from_bits(sign | 0x7ff8_0000_0000_0000)
            }
            FloatClass::Infinite => f64::from_bits(sign | 0x7ff0_0000_0000_0000),
            FloatClass::Zero => f64::from_bits(sign),
            FloatClass::Normal => {
                let unbiased = exponent as i32 - spec.bias;
                let encoded_exp = (unbiased + BINARY64.bias) as u64;
                let encoded_frac = fraction << (BINARY64.fraction_bits - spec.fraction_bits);
                f64::from_bits(sign | (encoded_exp << 52) | encoded_frac)
            }
            FloatClass::Subnormal => {
                // Normalize the compact subnormal. Both target formats'
                // smallest finite values are normal in binary64.
                let lead = 63 - fraction.leading_zeros();
                let shift = spec.fraction_bits - lead;
                let significand = fraction << shift;
                let unbiased = spec.min_exponent() - shift as i32;
                let encoded_exp = (unbiased + BINARY64.bias) as u64;
                let encoded_frac =
                    (significand & spec.fraction_mask()) << (52 - spec.fraction_bits);
                f64::from_bits(sign | (encoded_exp << 52) | encoded_frac)
            }
        }
    }

    pub fn decode_f32(self, bits: u16) -> f32 {
        let sign = u32::from(bits & 0x8000) << 16;
        match self.classify(bits) {
            FloatClass::QuietNan | FloatClass::SignalingNan => f32::from_bits(sign | 0x7fc0_0000),
            FloatClass::Infinite => f32::from_bits(sign | 0x7f80_0000),
            FloatClass::Zero => f32::from_bits(sign),
            // BF16 is the high word of binary32, including subnormals.
            _ if self == Self::Bf16 => f32::from_bits(u32::from(bits) << 16),
            FloatClass::Normal => {
                let exponent = ((u32::from(bits) >> 10) & 31) as i32 - 15 + 127;
                let fraction = (u32::from(bits) & 0x03ff) << 13;
                f32::from_bits(sign | ((exponent as u32) << 23) | fraction)
            }
            FloatClass::Subnormal => {
                // Every finite F16 value, even the smallest subnormal,
                // is exactly representable as a normal binary32 value.
                let fraction = u32::from(bits & 0x03ff);
                let lead = 31 - fraction.leading_zeros();
                let shift = 10 - lead;
                let exponent = (127 - 14 - shift) << 23;
                let normalized_fraction = ((fraction << shift) & 0x03ff) << 13;
                f32::from_bits(sign | exponent | normalized_fraction)
            }
        }
    }
}

/// Right-shift an integer with round-to-nearest, ties-to-even. Explicitly
/// handles shifts >= the word size, avoiding target-dependent overflow.
fn round_shift_even(value: u64, shift: u32) -> u64 {
    if shift == 0 {
        return value;
    }
    if shift > 64 {
        return 0;
    }
    if shift == 64 {
        // Quotient is zero (even), so a tie rounds down.
        return u64::from(value > (1_u64 << 63));
    }
    let quotient = value >> shift;
    let discarded = value & ((1_u64 << shift) - 1);
    let halfway = 1_u64 << (shift - 1);
    quotient + u64::from(discarded > halfway || (discarded == halfway && quotient & 1 == 1))
}

fn encode(raw: u64, src: BinarySpec, target: FloatFormat) -> u16 {
    let dst = target.spec();
    let negative = (raw >> (src.fraction_bits + src.exponent_bits)) & 1 != 0;
    let sign = (negative as u16) << 15;
    let exponent = (raw >> src.fraction_bits) & src.exponent_mask();
    let fraction = raw & src.fraction_mask();
    if exponent == src.exponent_mask() {
        return if fraction == 0 {
            target.infinity_bits(negative)
        } else {
            target.canonical_nan_bits(negative)
        };
    }
    if exponent == 0 && fraction == 0 {
        return sign;
    }

    // Normalize the source significand to have its leading bit at src.frac.
    let (significand, unbiased) = if exponent == 0 {
        let lead = 63 - fraction.leading_zeros();
        let shift = src.fraction_bits - lead;
        (fraction << shift, src.min_exponent() - shift as i32)
    } else {
        (
            (1_u64 << src.fraction_bits) | fraction,
            exponent as i32 - src.bias,
        )
    };
    let initial_shift = src.fraction_bits - dst.fraction_bits;
    if unbiased > dst.max_exponent() {
        return target.infinity_bits(negative);
    }
    if unbiased >= dst.min_exponent() {
        let mut rounded = round_shift_even(significand, initial_shift);
        let mut exp = unbiased;
        if rounded == 1_u64 << (dst.fraction_bits + 1) {
            rounded >>= 1;
            exp += 1;
        }
        if exp > dst.max_exponent() {
            return target.infinity_bits(negative);
        }
        let e = ((exp + dst.bias) as u16) << dst.fraction_bits;
        sign | e | (rounded & dst.fraction_mask()) as u16
    } else {
        // Encode subnormal against the target's fixed smallest normal
        // exponent, allowing a rounded carry to the smallest normal.
        let shift = initial_shift + (dst.min_exponent() - unbiased) as u32;
        let rounded = round_shift_even(significand, shift);
        sign | rounded as u16
    }
}

macro_rules! compact_float {
    ($ty:ident, $format:expr) => {
        #[repr(transparent)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $ty(u16);
        impl $ty {
            pub const FORMAT: FloatFormat = $format;
            pub const fn from_bits(bits: u16) -> Self {
                Self(bits)
            }
            pub const fn to_bits(self) -> u16 {
                self.0
            }
            pub fn from_f32(value: f32) -> Self {
                Self(Self::FORMAT.encode_f32(value))
            }
            pub fn from_f64(value: f64) -> Self {
                Self(Self::FORMAT.encode_f64(value))
            }
            pub fn to_f32(self) -> f32 {
                Self::FORMAT.decode_f32(self.0)
            }
            pub fn to_f64(self) -> f64 {
                Self::FORMAT.decode_f64(self.0)
            }
            pub const fn classify(self) -> FloatClass {
                Self::FORMAT.classify(self.0)
            }
            pub const fn is_sign_negative(self) -> bool {
                self.0 & 0x8000 != 0
            }
            pub const fn is_nan(self) -> bool {
                matches!(
                    self.classify(),
                    FloatClass::QuietNan | FloatClass::SignalingNan
                )
            }
            pub const fn is_infinite(self) -> bool {
                matches!(self.classify(), FloatClass::Infinite)
            }
            pub const fn is_finite(self) -> bool {
                !self.is_nan() && !self.is_infinite()
            }
            pub const fn is_zero(self) -> bool {
                matches!(self.classify(), FloatClass::Zero)
            }
            pub const fn canonicalized_nan(self) -> Self {
                if self.is_nan() {
                    Self(Self::FORMAT.canonical_nan_bits(self.is_sign_negative()))
                } else {
                    self
                }
            }
        }
        impl From<f32> for $ty {
            fn from(value: f32) -> Self {
                Self::from_f32(value)
            }
        }
        impl From<$ty> for f32 {
            fn from(value: $ty) -> Self {
                value.to_f32()
            }
        }
    };
}

compact_float!(F16, FloatFormat::F16);
compact_float!(Bf16, FloatFormat::Bf16);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_rounding_all_shift_boundaries() {
        assert_eq!(round_shift_even(3, 0), 3);
        assert_eq!(round_shift_even(1, 1), 0);
        assert_eq!(round_shift_even(3, 1), 2);
        assert_eq!(round_shift_even(5, 1), 2);
        assert_eq!(round_shift_even(7, 1), 4);
        assert_eq!(round_shift_even(u64::MAX, 64), 1);
        assert_eq!(round_shift_even(1_u64 << 63, 64), 0);
        assert_eq!(round_shift_even(u64::MAX, 65), 0);
    }
}
