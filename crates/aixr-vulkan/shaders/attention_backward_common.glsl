// Packed half / dense F32 finite-input reference arithmetic for native
// attention backward. All loops use checked u32 geometry from the host.
float decode_attn(uint word,uint idx,uint tag){
    if(tag==0u) return uintBitsToFloat(word);
    uint bits=(word>>(16u*(idx&1u)))&0xffffu;
    if(tag==2u) return uintBitsToFloat(bits<<16u);
    uint sign=(bits&0x8000u)<<16u, exp=(bits>>10u)&31u, frac=bits&1023u;
    if(exp==0u){
        if(frac==0u) return uintBitsToFloat(sign);
        uint hi=uint(findMSB(frac));
        return uintBitsToFloat(sign|((hi+103u)<<23u)|((frac<<(23u-hi))&0x7fffffu));
    }
    return uintBitsToFloat(sign|((exp+112u)<<23u)|(frac<<13u));
}
uint word_idx(uint idx,uint tag){return tag==0u?idx:idx/2u;}
float qval(uint i){uint t=(params.values[6]>>8u)&3u;return decode_attn(query.values[word_idx(i,t)],i,t);}
float kval(uint i){uint t=(params.values[6]>>10u)&3u;return decode_attn(key.values[word_idx(i,t)],i,t);}
float vval(uint i){uint t=(params.values[6]>>12u)&3u;return decode_attn(value.values[word_idx(i,t)],i,t);}
bool allowed_key(uint b,uint qi,uint ki){
    uint flags=params.values[6], qlen=params.values[1], klen=params.values[2];
    if((flags&1u)!=0u&&ki>qi) return false;
    if((flags&2u)==0u) return true;
    return mask.values[(((flags&4u)!=0u?b*qlen:0u)+qi)*klen+ki]!=0u;
}
float score(uint qb,uint kb,uint depth,float scale){
    precise float acc=0.0;
    for(uint d=0u;d<depth;++d){precise float p=qval(qb+d)*kval(kb+d);acc+=p;}
    return acc*scale;
}
float dp(uint go,uint vb,uint width){
    precise float acc=0.0;
    for(uint v=0u;v<width;++v){precise float p=grad_out.values[go+v]*vval(vb+v);acc+=p;}
    return acc;
}
bool finite_val(float x){return !(isnan(x)||isinf(x));}
float fault(){return uintBitsToFloat(0x7fc00000u);}
