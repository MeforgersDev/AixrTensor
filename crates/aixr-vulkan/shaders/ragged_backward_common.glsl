// Same structural metadata ABI as forward ragged attention. Float dot
// products are recomputed serially for deterministic scalar-owner gradients.
bool finite_val(float x){return !(isnan(x)||isinf(x));}
float fault(){return uintBitsToFloat(0x7fc00000u);}
uint locate(uint token,uint base){
    uint l=0u,r=params.values[0];
    while(l+1u<r){uint m=l+(r-l)/2u;if(meta.values[base+m]<=token)l=m;else r=m;}
    return l;
}
uint query_pos(uint seq,uint qi){return meta.values[params.values[12]+seq]+qi;}
uint key_pos(uint seq,uint ki){return meta.values[params.values[13]+seq]+ki;}
// Structural tests only, no Q/K/V access for an excluded pair.
bool allowed(uint seq,uint qi,uint ki){
    uint flags=params.values[7],qp=query_pos(seq,qi),kp=key_pos(seq,ki);
    if((flags&1u)!=0u&&kp>qp)return false;
    if((flags&2u)!=0u){
        if(kp<=qp&&qp-kp>params.values[8])return false;
        if(kp>qp&&kp-qp>params.values[9])return false;
    }
    if((flags&4u)!=0u){
        uint row=meta.values[params.values[14]+seq]+qi/params.values[18];
        uint l=meta.values[params.values[15]+row],r=meta.values[params.values[15]+row+1u],end=r;
        uint block=ki/params.values[19];
        // Validated sorted unique CSR IDs. Search local block membership.
        while(l<r){uint m=l+(r-l)/2u;if(meta.values[params.values[16]+m]<block)l=m+1u;else r=m;}
        if(l==end||meta.values[params.values[16]+l]!=block)return false;
    }
    return true;
}
// x = final score, y = derivative of score with respect to Q dot K.
vec2 score_gain(uint seq,uint qi,uint ki,uint h,uint qb,uint kb){
    uint depth=params.values[4],flags=params.values[7];
    precise float dot=0.0;
    for(uint d=0u;d<depth;++d){precise float term=query.values[qb+d]*key.values[kb+d];dot+=term;}
    float scale=uintBitsToFloat(params.values[6]);
    precise float score=scale*dot;
    if((flags&8u)!=0u){
        uint qp=query_pos(seq,qi),kp=key_pos(seq,ki);
        float diff=kp>=qp?float(kp-qp):-float(qp-kp);
        if((flags&32u)!=0u)diff=-abs(diff);
        score+=uintBitsToFloat(meta.values[params.values[17]+h])*diff;
    }
    if((flags&64u)!=0u)score+=uintBitsToFloat(meta.values[params.values[20]+meta.values[params.values[11]+seq]+ki]);
    if(!finite_val(score))return vec2(fault(),fault());
    float gain=scale;
    if((flags&16u)!=0u){
        float cap=uintBitsToFloat(params.values[10]);
        float arg=clamp(score/cap,-20.0,20.0);
        float t=tanh(arg);
        gain=abs(arg)>=20.0?0.0:scale*max(1.0-t*t,0.0);
        score=cap*t;
    }
    return vec2(score,gain);
}
float dp(uint go,uint vb,uint width){
    precise float acc=0.0;
    for(uint c=0u;c<width;++c){precise float term=grad_out.values[go+c]*value.values[vb+c];acc+=term;}
    return acc;
}
