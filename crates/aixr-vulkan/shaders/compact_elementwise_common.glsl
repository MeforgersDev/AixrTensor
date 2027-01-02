// Canonical packed IEEE half codecs, lane arithmetic is F32.
// Integer RNE handles halfway, signed zero and binary16 subnormals.
uint compact_lane(uint word,uint idx){return (word>>(16u*(idx&1u)))&65535u;}
uint compact_decode_bits(uint bits,uint tag){
    if(tag==2u)return bits<<16u;
    uint sign=(bits&0x8000u)<<16u, exp=(bits>>10u)&31u, frac=bits&1023u;
    if(exp==0u){
        if(frac==0u)return sign;
        uint hi=uint(findMSB(frac));
        return sign|((hi+103u)<<23u)|((frac<<(23u-hi))&0x7fffffu);
    }
    if(exp==31u)return sign|0x7f800000u|(frac<<13u);
    return sign|((exp+112u)<<23u)|(frac<<13u);
}
uint rne_shift(uint x,uint shift){
    uint hi=x>>shift, tail=x&((1u<<shift)-1u), halfv=1u<<(shift-1u);
    return hi+uint(tail>halfv||(tail==halfv&&(hi&1u)!=0u));
}
uint compact_encode(float value,uint tag){
    uint bits=floatBitsToUint(value);
    uint exp=(bits>>23u)&255u, frac=bits&0x7fffffu;
    if(exp==255u)return tag==1u?0x7e00u:0x7fc0u;
    if(tag==2u){
        uint hi=bits>>16u, tail=bits&65535u;
        return (hi+uint(tail>32768u||(tail==32768u&&(hi&1u)!=0u)))&65535u;
    }
    uint sign=(bits>>16u)&0x8000u;
    int e=int(exp)-127;
    if(e>15)return sign|0x7c00u;
    if(e>=-14){
        uint significand=rne_shift(frac,13u);
        return sign|((uint(e+15)<<10u)+significand);
    }
    if(e< -25)return sign;
    return sign|rne_shift((1u<<23u)|frac,uint(-e-1));
}
bool compact_valid(uint bits,uint tag){
    if(tag==1u)return (bits&0x7c00u)!=0x7c00u;
    uint exp=bits&0x7f80u;
    return exp!=0x7f80u&&(exp!=0u||(bits&127u)==0u);
}
