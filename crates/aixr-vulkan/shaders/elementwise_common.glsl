// Raw-bit numerical order avoids denormal flushing in pure comparisons.
#include "row_common.glsl"
bool zero_bits(uint a) { return (a & 0x7fffffffu)==0u; }
bool equal_ordered(uint a,uint b) {
    return !nan_bits(a) && !nan_bits(b) && (a==b || (zero_bits(a)&&zero_bits(b)));
}
bool greater_ordered(uint a,uint b) {
    return !nan_bits(a) && !nan_bits(b) && !(zero_bits(a)&&zero_bits(b))
        && ordered_key(a)>ordered_key(b);
}
uint contagious_extreme(uint a,uint b,bool minimum) {
    if(nan_bits(a)||nan_bits(b)) return QUIET_NAN_BITS;
    return select_extreme(a,b,minimum);
}
float stable_sigmoid(float a) {
    if(a>=0.0) return 1.0/(1.0+exp(-a));
    float e=exp(a);
    return e/(1.0+e);
}
// For tiny finite |x| below 2*min_normal, stable_sigmoid(x) rounds
// to exactly 0.5 in F32. Divide the significand by two with ties-even
// in integer bits, avoiding optional denormal flushing by GLSL arithmetic.
uint tiny_silu(uint bits) {
    uint magnitude=bits & 0x7fffffffu;
    uint significand=magnitude; // subnormal fraction, or normal exp=1 + fraction
    uint rounded_half=(significand>>1u)+uint((significand&3u)==3u);
    return (bits&0x80000000u)|rounded_half;
}
