#include "aixr_provider.h"
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <math.h>
typedef struct {
    uint64_t calls;
#ifdef PROPERTY_EXTENSION
    uint64_t max_elements;
    uint64_t enable_matmul;
#endif
} Factory;
static void *create(void) {
    Factory *f=calloc(1,sizeof(Factory));
#ifdef PROPERTY_EXTENSION
    if(f){f->max_elements=4096;f->enable_matmul=1;}
#endif
    return f;
}
static void destroy(void *p) { free(p); }
static int32_t query(void *p,const aixr_provider_query_v1 *q) {
    if (!p || q->size!=sizeof(*q) || q->output.device!=AIXR_HOST_CPU || q->output.layout!=AIXR_DENSE_C) return AIXR_FAILURE;
    if (q->output.dtype==AIXR_I32 && q->operation==AIXR_MATMUL) return AIXR_UNSUPPORTED;
    if(q->output.rank>4) return AIXR_UNSUPPORTED;
#ifdef PROPERTY_EXTENSION
    Factory *f=p;
    if(q->output.elements>f->max_elements||q->inputs[0].elements>f->max_elements||
       (q->input_count==2 && q->inputs[1].elements>f->max_elements)||
       (q->operation==AIXR_MATMUL && !f->enable_matmul)) return AIXR_UNSUPPORTED;
#endif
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

#ifdef PROPERTY_EXTENSION
static int32_t describe_property(void *p,uint32_t index,aixr_property_descriptor_v1 *d){
    if(!p||!d||d->size!=sizeof(*d)||index>=3)return AIXR_FAILURE;
    Factory *f=p;
    memset(d,0,sizeof(*d));
    d->size=sizeof(*d);d->scope=AIXR_PROPERTY_FACTORY;d->id=index+1;
    if(index==0){
        d->kind=AIXR_PROPERTY_COUNT;d->flags=AIXR_PROPERTY_MUTABLE;
        d->minimum=1;d->maximum=4096;d->value=f->max_elements;
        memcpy(d->name,"max_elements",sizeof("max_elements"));
    }else if(index==1){
        d->kind=AIXR_PROPERTY_FLAG;d->flags=AIXR_PROPERTY_MUTABLE;
        d->maximum=1;d->value=f->enable_matmul;
        memcpy(d->name,"enable_matmul",sizeof("enable_matmul"));
    }else{
        d->kind=AIXR_PROPERTY_COUNT;d->minimum=4;d->maximum=4;d->value=4;
        memcpy(d->name,"max_rank",sizeof("max_rank"));
    }
#ifdef BAD_PROPERTY_DESCRIPTOR
    d->id=1;
#endif
    return AIXR_SUCCESS;
}
static int32_t apply_property(void *p,const aixr_property_change_v1 *v,uint32_t count){
    if(!p||!v||!count||count>2)return AIXR_FAILURE;
    Factory *f=p;
    uint64_t max=f->max_elements,matmul=f->enable_matmul;
    unsigned seen=0;
    for(uint32_t i=0;i<count;i++){
        if(v[i].size!=sizeof(v[i])||v[i].reserved||v[i].id<1||v[i].id>2)return AIXR_FAILURE;
        unsigned bit=1u<<v[i].id;
        if(seen&bit)return AIXR_FAILURE;
        seen|=bit;
        if(v[i].id==1){
            if(v[i].kind!=AIXR_PROPERTY_COUNT||v[i].value<1||v[i].value>4096)return AIXR_FAILURE;
            max=v[i].value;
        }else{
            if(v[i].kind!=AIXR_PROPERTY_FLAG||v[i].value>1)return AIXR_FAILURE;
            matmul=v[i].value;
        }
    }
    if(matmul&&max<4){
#ifdef BAD_PROPERTY_ATOMICITY
        f->max_elements=max;
#endif
        return AIXR_FAILURE;
    }
    f->max_elements=max;f->enable_matmul=matmul;return AIXR_SUCCESS;
}
static const aixr_property_api_v1 property_api={
    sizeof(property_api),1,3,0,describe_property,apply_property
};
AIXR_EXPORT const aixr_property_api_v1 *aixr_provider_get_properties_v1(uint32_t abi,uint32_t size){
    return abi==1&&size==sizeof(property_api)?&property_api:NULL;
}
#endif
