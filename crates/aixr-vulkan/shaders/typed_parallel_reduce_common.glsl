// Shared workgroup reduction. Only policies for which regrouping is proven
// exact may enter this kernel. Each workgroup owns a complete output lane.
// No thread exits before a barrier (the dispatch is exactly one group/lane).
layout(local_size_x=64) in;
layout(set=0,binding=0,std430) readonly buffer X { uint words[]; } x;
layout(set=0,binding=1,std430) readonly buffer Unused { uint words[]; } unused_input;
layout(set=0,binding=2,std430) buffer Z { uint words[]; } z;
layout(set=0,binding=3,std430) buffer Status { uint flags; } status;
layout(set=0,binding=4,std430) readonly buffer Params { uint words[]; } params;

#ifdef AIXR_PARALLEL_WIDE
#define Scalar uint64_t
#else
#define Scalar uint
#endif

shared Scalar partial[64];

Scalar read_value(uint offset,uint dtype) {
#ifdef AIXR_PARALLEL_WIDE
    return uint64_t(x.words[offset*2u])|(uint64_t(x.words[offset*2u+1u])<<32);
#else
    return lane_read(x.words[offset/scalar_lanes(dtype)],offset,dtype);
#endif
}
void write_value(uint lane,Scalar value,uint dtype) {
#ifdef AIXR_PARALLEL_WIDE
    z.words[lane*2u]=uint(value);
    z.words[lane*2u+1u]=uint(value>>32);
#else
    uint lanes=scalar_lanes(dtype);
    if(lanes==1u) z.words[lane]=value;
    else atomicOr(z.words[lane/lanes],(value&scalar_mask(dtype))<<lane_shift(lane,dtype));
#endif
}
Scalar identity(uint op,uint dtype) {
    if(op==0u||op==5u) return Scalar(0);
    if(op==1u||op==4u) return Scalar(1);
#ifdef AIXR_PARALLEL_WIDE
    return op==2u?(dtype==4u?NEG_ONE64:MAX64):(dtype==4u?ZERO64:MIN64);
#else
    return op==2u?small_max_bits(dtype):small_min_bits(dtype);
#endif
}
Scalar combine(Scalar a,Scalar b,uint op,uint policy,uint dtype) {
    // Modular operations are in Z/(2^w) and exact under regrouping. Avoid
    // overflow checking divisions/extended multiplication in modular mode.
    if(policy==2u && op<2u) {
        Scalar v=op==0u?a+b:a*b;
#ifndef AIXR_PARALLEL_WIDE
        v &= scalar_mask(dtype);
#endif
        return v;
    }
    if(op==4u) return a&b;
    if(op==5u) return a|b;
    uint math_op=op==0u?0u:op==1u?2u:op==2u?5u:6u;
    uint ignored=0u;
#ifdef AIXR_PARALLEL_WIDE
    return integer_math64(math_op,a,b,policy,dtype,ignored);
#else
    return small_math(math_op,a,b,dtype,policy,ignored);
#endif
}

void main() {
    uint lane=gl_WorkGroupID.x, thread=gl_LocalInvocationID.x;
    uint width=params.words[1], op=params.words[2], policy=params.words[3];
    uint dtype=params.words[4], rank=params.words[5];
    uint base_offset=0u, position=lane;
    bool contiguous_terms=true, saw_unselected=false;
    for(uint k=0u;k<rank;k++) {
        uint p=6u+3u*k;
        if(params.words[p+2u]==0u) {
            saw_unselected=true;
            uint dim=params.words[p];
            base_offset+=(position%dim)*params.words[p+1u];
            position/=dim;
        } else if(saw_unselected && params.words[p]>1u) {
            // Selected axes form a contiguous suffix only if no intervening
            // nonselected dimension has width > 1. Conservatively decline
            // when an unselected singleton occurs before a selected axis.
            contiguous_terms=false;
        }
    }
    Scalar acc=identity(op,dtype);
    // Rotated-stride visits make adjacent invocations load contiguous terms
    // on a last-axis reduction while retaining general selected axes.
    for(uint term=thread;term<width;term+=64u) {
        uint offset=base_offset;
        if(contiguous_terms) {
            offset+=term;
        } else {
            uint selected=term;
            for(uint k=0u;k<rank;k++) {
                uint p=6u+3u*k;
                if(params.words[p+2u]!=0u) {
                    uint dim=params.words[p];
                    offset+=(selected%dim)*params.words[p+1u];
                    selected/=dim;
                }
            }
        }
        acc=combine(acc,read_value(offset,dtype),op,policy,dtype);
        if(width-term<=64u) break; // avoid uint wrap at custom limits
    }
    partial[thread]=acc;
    barrier();
    for(uint stride=32u;stride>0u;stride>>=1u) {
        if(thread<stride) partial[thread]=combine(partial[thread],partial[thread+stride],op,policy,dtype);
        barrier();
    }
    if(thread==0u) write_value(lane,partial[0],dtype);
}
