// Common bit-level classification keeps NaN/Inf branches out of arithmetic
// whose preservation behavior may depend on Vulkan floating controls.
const uint POS_INF_BITS = 0x7f800000u;
const uint NEG_INF_BITS = 0xff800000u;
const uint QUIET_NAN_BITS = 0x7fc00000u;
const uint MAX_FINITE_BITS = 0x7f7fffffu;
const uint FLAG_NAN = 1u;
const uint FLAG_POS_INF = 2u;
const uint FLAG_NEG_INF = 4u;
bool nan_bits(uint bits) {
    return (bits & 0x7fffffffu) > POS_INF_BITS;
}
bool finite_bits(uint bits) {
    return (bits & 0x7fffffffu) < POS_INF_BITS;
}
uint class_flag(uint bits) {
    if (nan_bits(bits)) return FLAG_NAN;
    if (bits == POS_INF_BITS) return FLAG_POS_INF;
    if (bits == NEG_INF_BITS) return FLAG_NEG_INF;
    return 0u;
}
// Monotonic IEEE representation for finite values and infinities; -0 < +0.
// NaNs must be filtered before using this key.
uint ordered_key(uint bits) {
    return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
}
uint select_extreme(uint a, uint b, bool minimum) {
    uint x = ordered_key(a), y = ordered_key(b);
    return minimum ? (x <= y ? a : b) : (x >= y ? a : b);
}
float max_finite() {
    return uintBitsToFloat(MAX_FINITE_BITS);
}
// Prevent overflow from subtracting opposite-sign, very large finite numbers.
bool difference_overflows(float a, float b) {
    bool opposite = (a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0);
    return opposite && abs(a) > max_finite() - abs(b);
}
float safe_center(float x, float anchor, float magnitude) {
    if (difference_overflows(x, anchor)) {
        precise float normalized = x / magnitude - anchor / magnitude;
        return normalized;
    }
    precise float normalized = (x - anchor) / magnitude;
    return normalized;
}
float exp_shifted(uint bits, float max_value) {
    if (bits == NEG_INF_BITS) return 0.0;
    float value = uintBitsToFloat(bits);
    if (difference_overflows(value, max_value)) return 0.0;
    float shifted = value - max_value;
    // exp(-104) rounds to zero in F32. Cross-device subnormal preservation
    // for less negative values is not required in this execution wave.
    if (shifted <= -104.0) return 0.0;
    return exp(shifted);
}
