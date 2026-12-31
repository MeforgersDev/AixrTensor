// Bit-exact IEEE conversion for finite integers/float inputs. No floating
// arithmetic instructions are used, so hardware FP denormal/rounding mode
// cannot alter these explicit conversion contracts. Requires shaderInt64.
struct Ieee { bool negative; bool special; bool nan; uint64_t significand; int exponent; };
// finite value = (-1)^sign * significand * 2^exponent.
Ieee decode_ieee(uint64_t bits,uint dtype) {
    uint mantissa=dtype==5u?23u:52u;
    uint bias=dtype==5u?127u:1023u;
    uint max_exp=dtype==5u?255u:2047u;
    uint64_t frac=bits&((ONE64<<mantissa)-ONE64);
    uint e=uint((bits>>mantissa)&uint64_t(max_exp));
    bool neg=((bits>>(mantissa+(dtype==5u?8u:11u)))&ONE64)!=ZERO64;
    Ieee out_value;
    out_value.negative=neg;
    out_value.special=e==max_exp;
    out_value.nan=out_value.special && frac!=ZERO64;
    out_value.significand=e==0u || out_value.special?frac:(ONE64<<mantissa)|frac;
    out_value.exponent=int(e==0u?1u:e)-int(bias)-int(mantissa);
    return out_value;
}
uint high_bit64(uint64_t x) {
    uint hi=uint(x>>32);
    return hi!=0u?32u+uint(findMSB(hi)):uint(findMSB(uint(x)));
}
// Round unsigned significand divided by 2^shift. Shift >=65 cannot round
// nonzero in a 64-bit significand; shift==64 still needs tie handling.
uint64_t rounded_shift(uint64_t value,int shift) {
    if(shift<=0) return value<<uint(-shift);
    if(shift>64) return ZERO64;
    if(shift==64) return uint64_t(value>SIGN64);
    uint64_t base=value>>uint(shift);
    uint64_t half_bit=ONE64<<uint(shift-1);
    uint64_t rest=value&((ONE64<<uint(shift))-ONE64);
    return base+uint64_t(rest>half_bit || (rest==half_bit && (base&ONE64)!=ZERO64));
}
uint64_t sign_mask_ieee(bool neg,uint dtype) {
    return neg?ONE64<<(dtype==5u?31u:63u):ZERO64;
}
uint64_t encode_ieee(Ieee value,uint target) {
    uint mantissa=target==5u?23u:52u;
    int bias=target==5u?127:1023;
    uint max_exp=target==5u?255u:2047u;
    uint64_t sign=sign_mask_ieee(value.negative,target);
    if(value.special) {
        // Documented quiet NaN canonicalization when changing float width.
        return sign|(uint64_t(max_exp)<<mantissa)|(value.nan?(ONE64<<(mantissa-1u)):ZERO64);
    }
    uint64_t s=value.significand;
    if(s==ZERO64) return sign;
    int top=int(high_bit64(s));
    int unbiased=value.exponent+top;
    if(unbiased>bias) return sign|(uint64_t(max_exp)<<mantissa);
    if(unbiased>=1-bias) {
        uint64_t rounded=rounded_shift(s,top-int(mantissa));
        if(rounded==(ONE64<<(mantissa+1u))) {rounded>>=1;unbiased++;}
        if(unbiased>bias) return sign|(uint64_t(max_exp)<<mantissa);
        return sign|(uint64_t(unbiased+bias)<<mantissa)|(rounded&((ONE64<<mantissa)-ONE64));
    }
    // Gradual underflow: subnormal units = 2^(1-bias-mantissa).
    int shift=(1-bias-int(mantissa))-value.exponent;
    uint64_t rounded=rounded_shift(s,shift);
    // rounded == 2^mantissa naturally encodes the smallest normal.
    return sign|rounded;
}
bool signed_type(uint dtype){return dtype==3u||scalar_signed(dtype);}
bool wide_type(uint dtype){return dtype==3u||dtype==4u;}
uint64_t target_limit(uint dtype,bool negative){
    if(dtype==3u)return negative?SIGN64:MAX64;
    if(dtype==4u)return NEG_ONE64;
    return uint64_t(negative?small_min_bits(dtype):small_max_bits(dtype));
}
bool integer_negative(uint64_t bits,uint source){
    return source==3u?(bits&SIGN64)!=ZERO64:scalar_signed(source)&&signed_small(uint(bits),source)<0;
}
uint64_t integer_magnitude(uint64_t bits,uint source,bool neg){
    if(wide_type(source))return neg?ZERO64-bits:bits;
    return neg?uint64_t(0u-uint(signed_small(uint(bits),source))):uint64_t(uint(bits));
}
uint64_t generic_int_cast(uint64_t bits,uint source,uint target,uint policy,inout uint failure){
    bool neg=integer_negative(bits,source);
    uint64_t mag=integer_magnitude(bits,source,neg);
    bool over=mag>target_limit(target,neg&&signed_type(target))||(neg&&!signed_type(target));
    if(over&&policy==0u)failure|=OVERFLOW64;
    if(over&&policy==1u){
        if(neg)return signed_type(target)?target_limit(target,true):ZERO64;
        return target_limit(target,false);
    }
    return neg?ZERO64-mag:mag;
}
// Exact integer -> IEEE. Test discarded significand bits before encoding;
// trailing zeros permit large powers of two and signed minimum exactly.
uint64_t int_to_ieee(uint64_t bits,uint source,uint target,inout uint failure) {
    bool neg=integer_negative(bits,source);
    uint64_t mag=integer_magnitude(bits,source,neg);
    if(mag!=ZERO64) {
        int shift=int(high_bit64(mag))-(target==5u?23:52);
        if(shift>0 && (mag&((ONE64<<uint(shift))-ONE64))!=ZERO64) failure|=OVERFLOW64;
    }
    Ieee v;v.negative=neg;v.special=false;v.nan=false;v.significand=mag;v.exponent=0;
    return encode_ieee(v,target);
}
uint64_t ieee_to_int(uint64_t bits,uint source,uint target,inout uint failure) {
    Ieee v=decode_ieee(bits,source);
    if(v.special) {failure|=OVERFLOW64;return ZERO64;}
    if(v.significand==ZERO64) return ZERO64;
    uint64_t magnitude=v.significand;
    if(v.exponent>=0) {
        if(v.exponent>=64 || int(high_bit64(magnitude))+v.exponent>=64) {failure|=OVERFLOW64;return ZERO64;}
        magnitude<<=uint(v.exponent);
    } else {
        int shift=-v.exponent;
        if(shift>=64 || (magnitude&((ONE64<<uint(shift))-ONE64))!=ZERO64) {failure|=OVERFLOW64;return ZERO64;}
        magnitude>>=uint(shift);
    }
    uint64_t limit=target_limit(target,v.negative&&signed_type(target));
    if(magnitude>limit || (v.negative&&!signed_type(target))) {failure|=OVERFLOW64;return ZERO64;}
    return v.negative?ZERO64-magnitude:magnitude;
}
