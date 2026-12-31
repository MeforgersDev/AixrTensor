// Shared native typed arithmetic; policies and status bits match both shaders.
const uint SIGN=0x80000000u;
const uint INT_MAX_BITS=0x7fffffffu;
const uint INT_MIN_BITS=0x80000000u;
const uint OVERFLOW=1u;
const uint ZERO_DIVISOR=2u;

// Checked policy 0 signals overflow; saturation 1 clamps; wrapping 2
// returns the low word. An errored result is never exposed by the host.
uint signed_result(uint bits, bool overflow, bool negative, uint policy, inout uint failure) {
    if (!overflow) return bits;
    if (policy==0u) failure|=OVERFLOW;
    if (policy==1u) return negative?INT_MIN_BITS:INT_MAX_BITS;
    return bits;
}
uint byte_result(uint bits, bool underflow, uint policy, inout uint failure) {
    bool overflow=underflow || bits>255u;
    if (overflow) {
        if (policy==0u) failure|=OVERFLOW;
        if (policy==1u) return underflow?0u:255u;
    }
    return bits&255u;
}
uint signed_math(uint op,uint a,uint b,uint policy,inout uint failure) {
    bool negative=(a&SIGN)!=0u;
    uint r=0u;
    bool overflow=false;
    switch(op) {
        case 0u: // add via modular unsigned arithmetic
            r=a+b;
            overflow=((a^r)&(b^r)&SIGN)!=0u;
            break;
        case 1u:
            r=a-b;
            overflow=((a^b)&(a^r)&SIGN)!=0u;
            break;
        case 2u: {
            int hi,lo;
            imulExtended(int(a), int(b), hi, lo);
            r=uint(lo);
            overflow=hi!=(lo<0?-1:0);
            negative=((a^b)&SIGN)!=0u;
            break;
        }
        case 3u:
        case 4u:
            if (b==0u) { failure|=ZERO_DIVISOR; return 0u; }
            // Signed division INT_MIN/-1 is not representable in i32.
            // Remainder is nevertheless mathematically zero and valid.
            if (a==INT_MIN_BITS && b==0xffffffffu) {
                if (op==4u) return 0u;
                return signed_result(INT_MIN_BITS,true,false,policy,failure);
            }
            // OpSDiv truncates toward zero. Compute remainder with unsigned
            // modulo arithmetic, avoiding GLSL signed modulo ambiguity.
            r=uint(int(a)/int(b));
            return op==3u?r:a-b*r;
        case 5u: return int(a)<int(b)?a:b;
        case 6u: return int(a)>int(b)?a:b;
        case 7u: // negation
            r=0u-a; overflow=a==INT_MIN_BITS; negative=false; break;
        case 8u: // absolute value
            if(!negative) return a;
            r=0u-a; overflow=a==INT_MIN_BITS; negative=false; break;
    }
    return signed_result(r,overflow,negative,policy,failure);
}
uint byte_math(uint op,uint a,uint b,uint policy,inout uint failure) {
    switch(op) {
        case 0u: return byte_result(a+b,false,policy,failure);
        case 1u: return byte_result(a-b,a<b,policy,failure);
        case 2u: return byte_result(a*b,false,policy,failure);
        case 3u: case 4u:
            if (b==0u) { failure|=ZERO_DIVISOR; return 0u; }
            return op==3u?a/b:a%b;
        case 5u: return min(a,b);
        case 6u: return max(a,b);
        case 7u: return byte_result(0u-a,a!=0u,policy,failure);
        case 8u: return a;
    }
    return 0u;
}
