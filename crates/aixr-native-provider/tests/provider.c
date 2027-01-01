#include "aixr_provider.h"
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <math.h>
typedef struct { uint64_t calls; } Factory;
static void *create(void) { return calloc(1,sizeof(Factory)); }
static void destroy(void *p) { free(p); }
static int32_t query(void *p,const aixr_provider_query_v1 *q) {
    if (!p || q->size!=sizeof(*q) || q->output.device!=AIXR_HOST_CPU || q->output.layout!=AIXR_DENSE_C) return AIXR_FAILURE;
    if (q->output.dtype==AIXR_I32 && q->operation==AIXR_MATMUL) return AIXR_UNSUPPORTED;
    if(q->output.rank>4) return AIXR_UNSUPPORTED;
    return AIXR_SUCCESS;
}
static int32_t execute(void *p,const aixr_provider_call_v1 *c){
    if(!p || c->size!=sizeof(*c) || query(p,c->query)!=AIXR_SUCCESS) return AIXR_FAILURE;
    const aixr_provider_query_v1 *q=c->query;
    if(c->output_bytes!=q->output.elements*4 || c->input_bytes[0]!=q->inputs[0].elements*4) return AIXR_FAILURE;
    if(q->input_count==2 && c->input_bytes[1]!=q->inputs[1].elements*4) return AIXR_FAILURE;
    ((Factory*)p)->calls++;
    for(uint64_t i=0;i<q->output.elements;i++){
        if(c->cancelled(c->cancel_context))return AIXR_CANCELLED;
        if(q->output.dtype==AIXR_F32){
            const float *a=c->inputs[0],*b=c->inputs[1];float *o=c->output;
            if(q->operation==AIXR_MATMUL){
              uint64_t k=q->inputs[0].dims[1],n=q->inputs[1].dims[1];float s=0;
              for(uint64_t j=0;j<k;j++){if(c->cancelled(c->cancel_context))return AIXR_CANCELLED;s+=a[i/n*k+j]*b[j*n+i%n];}
              o[i]=s;
            }else if(q->operation==AIXR_ADD)o[i]=a[i]+b[i];
            else if(q->operation==AIXR_MUL)o[i]=a[i]*b[i];
            else if(q->operation==AIXR_RELU)o[i]=a[i]>0?a[i]:0;
            else return AIXR_UNSUPPORTED;
        } else if(q->output.dtype==AIXR_I32){
            const int32_t *a=c->inputs[0],*b=c->inputs[1];int32_t *o=c->output;int64_t v=0;
            if(q->operation==AIXR_ADD)v=(int64_t)a[i]+b[i];
            else if(q->operation==AIXR_MUL)v=(int64_t)a[i]*b[i];
            else if(q->operation==AIXR_RELU)v=a[i]>0?a[i]:0;
            else return AIXR_UNSUPPORTED;
            if(v<INT32_MIN||v>INT32_MAX)return AIXR_FAILURE;
            o[i]=(int32_t)v;
        }else return AIXR_UNSUPPORTED;
    }
    return AIXR_SUCCESS;
}
static const aixr_provider_api_v1 api = {sizeof(api),
#ifdef BAD_ABI
99,
#else
AIXR_PROVIDER_V1,
#endif
AIXR_HOST_CPU,AIXR_DENSE_C,6,30,16777216,8,0,"test.external.cpu",create,destroy,query,execute};
AIXR_EXPORT const aixr_provider_api_v1 *aixr_provider_get_api_v1(uint32_t abi,uint32_t size){
    return abi==1 && size==sizeof(api)?&api:NULL;
}
