// Products involving NaN and infinity are classified before arithmetic.
// Very large finite products may overflow F32, matching the declared native
// F32 arithmetic contract. This is not a high-precision dot accumulator.
uint multiply_bits(uint a, uint b) {
    uint sign=(a^b)&0x80000000u;
    uint abs_a=a&0x7fffffffu, abs_b=b&0x7fffffffu;
    if (nan_bits(a)||nan_bits(b)) return QUIET_NAN_BITS;
    if (abs_a==POS_INF_BITS||abs_b==POS_INF_BITS) {
        if (abs_a==0u||abs_b==0u) return QUIET_NAN_BITS;
        return sign|POS_INF_BITS;
    }
    float x=uintBitsToFloat(a), y=uintBitsToFloat(b);
    float large=max(abs(x),abs(y)), small=min(abs(x),abs(y));
    if (small>1.0 && large>max_finite()/small) return sign|POS_INF_BITS;
    return floatBitsToUint(x*y);
}
uint add_finite_bits(float a,float b) {
    bool same_sign=(a>0.0&&b>0.0)||(a<0.0&&b<0.0);
    if (same_sign && abs(a)>max_finite()-abs(b)) return a<0.0?NEG_INF_BITS:POS_INF_BITS;
    return floatBitsToUint(a+b);
}
// A normalized weighted average of finite values is bounded by their maximum
// magnitude; compute in that scaled domain to avoid intermediate overflow.
uint blend_bits(uint previous,uint incoming,float old_weight,float new_weight) {
    if (old_weight==0.0) return incoming;
    if (new_weight==0.0) return previous;
    if (nan_bits(previous)||nan_bits(incoming)) return QUIET_NAN_BITS;
    bool old_inf=!finite_bits(previous), new_inf=!finite_bits(incoming);
    if (old_inf||new_inf) {
        if(old_inf&&new_inf&&previous!=incoming) return QUIET_NAN_BITS;
        return old_inf?previous:incoming;
    }
    float a=uintBitsToFloat(previous),b=uintBitsToFloat(incoming);
    float magnitude=max(abs(a),abs(b));
    if(magnitude==0.0) return 0u;
    precise float normalized=old_weight*(a/magnitude)+new_weight*(b/magnitude);
    // Both normalized input values are in [-1,1], and weights sum to 1
    // mathematically. Clamp only round-off overshoot of that convex bound.
    normalized=clamp(normalized,-1.0,1.0);
    return floatBitsToUint(normalized*magnitude);
}
