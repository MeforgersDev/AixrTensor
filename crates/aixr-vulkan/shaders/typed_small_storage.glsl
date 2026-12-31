// Width-specific scalar ABI for native packed I8/U8/Bool/I16/U16 and
// native word I32/U32/F32 bits. Every packed lane is an exact unsigned bit
// representation; signed interpretation occurs only in dtype-aware math.
uint scalar_bits(uint dtype){
    if(dtype==1u||dtype==2u||dtype==7u)return 8u;
    if(dtype==8u||dtype==9u)return 16u;
    return 32u;
}
uint scalar_lanes(uint dtype){return 32u/scalar_bits(dtype);}
uint scalar_mask(uint dtype){
    uint bits=scalar_bits(dtype);
    return bits==32u?0xffffffffu:(1u<<bits)-1u;
}
bool scalar_signed(uint dtype){return dtype==0u||dtype==7u||dtype==8u;}
int signed_small(uint value,uint dtype){
    uint shift=32u-scalar_bits(dtype);
    return int(value<<shift)>>shift;
}
uint lane_read(uint word,uint index,uint dtype){
    return (word>>(scalar_bits(dtype)*(index%scalar_lanes(dtype))))&scalar_mask(dtype);
}
uint lane_shift(uint index,uint dtype){return scalar_bits(dtype)*(index%scalar_lanes(dtype));}
uint small_min_bits(uint dtype){return scalar_signed(dtype)?1u<<(scalar_bits(dtype)-1u):0u;}
uint small_max_bits(uint dtype){return scalar_signed(dtype)?(1u<<(scalar_bits(dtype)-1u))-1u:scalar_mask(dtype);}
uint narrow_small_signed(int value,uint dtype,uint policy,inout uint failure){
    int lo=-(1<<int(scalar_bits(dtype)-1u)),hi=(1<<int(scalar_bits(dtype)-1u))-1;
    if(value<lo||value>hi) {
        if(policy==0u)failure|=OVERFLOW;
        if(policy==1u)value=clamp(value,lo,hi);
    }
    return uint(value)&scalar_mask(dtype);
}
uint small_math(uint op,uint a,uint b,uint dtype,uint policy,inout uint failure){
    if(dtype==0u)return signed_math(op,a,b,policy,failure);
    if(dtype==1u)return byte_math(op,a,b,policy,failure);
    if(scalar_signed(dtype)){
        // I8 and I16 products fit a signed 32-bit intermediate exactly.
        int x=signed_small(a,dtype),y=signed_small(b,dtype),v=0;
        switch(op){
            case 0u:v=x+y;break;
            case 1u:v=x-y;break;
            case 2u:v=x*y;break;
            case 3u:case 4u:
                if(y==0){failure|=ZERO_DIVISOR;return 0u;}
                v=op==3u?x/y:x-(x/y)*y;break;
            case 5u:v=min(x,y);break;
            case 6u:v=max(x,y);break;
            case 7u:v=-x;break;
            case 8u:v=abs(x);break;
        }
        return narrow_small_signed(v,dtype,policy,failure);
    }
    uint hi=scalar_mask(dtype),r=0u;
    bool over=false,under=false;
    switch(op){
        case 0u:r=a+b;over=a>hi-b;break;
        case 1u:r=a-b;over=a<b;under=over;break;
        case 2u:r=a*b;over=b!=0u&&a>hi/b;break;
        case 3u:case 4u:
            if(b==0u){failure|=ZERO_DIVISOR;return 0u;}
            return op==3u?a/b:a%b;
        case 5u:return min(a,b);
        case 6u:return max(a,b);
        case 7u:r=0u-a;over=a!=0u;under=over;break;
        case 8u:return a;
    }
    if(over&&policy==0u)failure|=OVERFLOW;
    if(over&&policy==1u)return under?0u:hi;
    return r&hi;
}
