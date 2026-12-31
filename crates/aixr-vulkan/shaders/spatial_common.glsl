#include "row_common.glsl"
// NaN/Inf, inf×zero and opposite-sign infinity addition are resolved
// explicitly rather than relying on driver-specific NaN preservation.
bool is_zero(uint a) { return (a&0x7fffffffu)==0u; }
bool is_inf(uint a) { return (a&0x7fffffffu)==POS_INF_BITS; }
uint product_bits(uint a,uint b) {
    if(nan_bits(a)||nan_bits(b)) return QUIET_NAN_BITS;
    uint sign=(a^b)&0x80000000u;
    if(is_inf(a)||is_inf(b)) {
        if(is_zero(a)||is_zero(b)) return QUIET_NAN_BITS;
        return sign|POS_INF_BITS;
    }
    if(is_zero(a)||is_zero(b)) return sign;
    precise float product=uintBitsToFloat(a)*uintBitsToFloat(b);
    return floatBitsToUint(product);
}
uint sum_bits(uint a,uint b) {
    if(nan_bits(a)||nan_bits(b)) return QUIET_NAN_BITS;
    if(is_inf(a)) {
        if(is_inf(b)&&a!=b)return QUIET_NAN_BITS;
        return a;
    }
    if(is_inf(b)) return b;
    if(is_zero(a)&&is_zero(b)) return a&b; // -0 + -0 = -0
    precise float sum=uintBitsToFloat(a)+uintBitsToFloat(b);
    return floatBitsToUint(sum);
}
uint max_bits(uint a,uint b) {
    return nan_bits(a)||nan_bits(b) ? QUIET_NAN_BITS : select_extreme(a,b,false);
}
