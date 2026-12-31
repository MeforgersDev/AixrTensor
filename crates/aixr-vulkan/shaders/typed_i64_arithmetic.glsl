const uint64_t SIGN64=uint64_t(1)<<63;
const uint64_t MAX64=SIGN64-uint64_t(1);
const uint64_t MIN64=SIGN64;
const uint64_t ONE64=uint64_t(1);
const uint64_t ZERO64=uint64_t(0);
const uint64_t NEG_ONE64=~ZERO64;
const uint OVERFLOW64=1u;
const uint ZERO_DIVISOR64=2u;

uint64_t signed_result64(uint64_t bits,bool over,bool negative,uint policy,inout uint failure) {
    if(!over) return bits;
    if(policy==0u) failure|=OVERFLOW64;
    if(policy==1u) return negative?MIN64:MAX64;
    return bits;
}
uint64_t magnitude64(uint64_t a) { return (a&SIGN64)!=ZERO64?ZERO64-a:a; }
uint64_t signed_math64(uint op,uint64_t a,uint64_t b,uint policy,inout uint failure) {
    bool negative=(a&SIGN64)!=ZERO64,over=false;
    uint64_t r=ZERO64;
    switch(op) {
        case 0u:
            r=a+b; over=((a^r)&(b^r)&SIGN64)!=ZERO64; break;
        case 1u:
            r=a-b; over=((a^b)&(a^r)&SIGN64)!=ZERO64; break;
        case 2u: {
            r=a*b;
            negative=((a^b)&SIGN64)!=ZERO64;
            // The modulus product is independently valid for wrapping.
            // Overflow test uses unsigned magnitudes and division, including
            // |MIN| = 2^63, and does not require a 128-bit shader type.
            uint64_t am=magnitude64(a),bm=magnitude64(b);
            uint64_t limit=negative?SIGN64:MAX64;
            if(bm!=ZERO64) over=am>limit/bm;
            break;
        }
        case 3u: case 4u:
            if(b==ZERO64) { failure|=ZERO_DIVISOR64;return ZERO64; }
            if(a==MIN64 && b==NEG_ONE64) {
                if(op==4u) return ZERO64;
                return signed_result64(MIN64,true,false,policy,failure);
            }
            r=uint64_t(int64_t(a)/int64_t(b));
            return op==3u?r:a-b*r;
        case 5u: return int64_t(a)<int64_t(b)?a:b;
        case 6u: return int64_t(a)>int64_t(b)?a:b;
        case 7u:
            r=ZERO64-a;over=a==MIN64;negative=false;break;
        case 8u:
            if(!negative) return a;
            r=ZERO64-a;over=a==MIN64;negative=false;break;
    }
    return signed_result64(r,over,negative,policy,failure);
}
uint64_t compare64(uint op,uint64_t a,uint64_t b) {
    bool lt=int64_t(a)<int64_t(b);
    switch(op) {
        case 9u:return uint64_t(a==b);
        case 10u:return uint64_t(a!=b);
        case 11u:return uint64_t(lt);
        case 12u:return uint64_t(lt||a==b);
        case 13u:return uint64_t(!lt&&a!=b);
        case 14u:return uint64_t(!lt);
    }
    return ZERO64;
}
uint64_t narrow64(uint64_t a,uint target,uint policy,inout uint failure) {
    bool negative=(a&SIGN64)!=ZERO64;
    if(target==0u) {
        const int64_t lo=int64_t(-2147483647)-int64_t(1);
        const int64_t hi=int64_t(2147483647);
        bool over=int64_t(a)<lo || int64_t(a)>hi;
        if(over && policy==0u) failure|=OVERFLOW64;
        if(over && policy==1u) return negative?uint64_t(0x80000000u):uint64_t(0x7fffffffu);
        return uint64_t(uint(a));
    }
    bool over=negative || a>uint64_t(255);
    if(over && policy==0u) failure|=OVERFLOW64;
    if(over && policy==1u) return negative?ZERO64:uint64_t(255);
    return a&uint64_t(255);
}

// Unsigned native 64-bit recurrence. Every operation checks the complete
// mathematical result before returning wrapped/saturated storage. Multiplication
// detects overflow via division without requiring an unsupported shader i128.
uint64_t unsigned_math64(uint op,uint64_t a,uint64_t b,uint policy,inout uint failure) {
    uint64_t r=ZERO64;
    bool over=false,under=false;
    switch(op) {
        case 0u:r=a+b;over=r<a;break;
        case 1u:r=a-b;under=a<b;over=under;break;
        case 2u:r=a*b;over=b!=ZERO64 && a>NEG_ONE64/b;break;
        case 3u:case 4u:
            if(b==ZERO64){failure|=ZERO_DIVISOR64;return ZERO64;}
            return op==3u?a/b:a%b;
        case 5u:return min(a,b);
        case 6u:return max(a,b);
        case 7u:under=a!=ZERO64;over=under;r=ZERO64-a;break;
        case 8u:return a;
    }
    if(over && policy==0u) failure|=OVERFLOW64;
    if(over && policy==1u) return under?ZERO64:NEG_ONE64;
    return r;
}
uint64_t integer_math64(uint op,uint64_t a,uint64_t b,uint policy,uint dtype,inout uint failure) {
    if(dtype==4u) return unsigned_math64(op,a,b,policy,failure);
    return signed_math64(op,a,b,policy,failure);
}
bool integer_compare64(uint op,uint64_t a,uint64_t b,bool unsigned_order) {
    bool lt=unsigned_order?a<b:int64_t(a)<int64_t(b);
    switch(op) {
        case 9u:return a==b;
        case 10u:return a!=b;
        case 11u:return lt;
        case 12u:return lt||a==b;
        case 13u:return !lt&&a!=b;
        case 14u:return !lt;
    }
    return false;
}
