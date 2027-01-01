/* Independent foreign official DLPack 1.4 allocator/consumer exercise.
 * No Aixr producer callback is used. C provider allocates real storage,
 * counts original deleters, and independently checks exact native output.
 * PyObject callbacks are present but must never execute (native consumer). */
#include "aixr_dlpack.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    DLManagedTensorVersioned managed;
    int64_t shape[6],strides[6];
    uint8_t *data;
} Foreign;
static size_t allocated,deleted,streams,errors,values;
static int mode;
enum {
    VALID, FAIL_NULL, FAIL_WITH_TOKEN, SUCCESS_NULL, CALLBACK_ON_SUCCESS,
    UNSUPPORTED_VERSION, WRONG_DTYPE, WRONG_SHAPE, READONLY,
    WRONG_STRIDE, WRONG_OFFSET, NULL_DATA, BAD_STREAM, STREAM_NOT_WRITTEN
};
static int never_from(void *obj,DLManagedTensorVersioned **out) {
    (void)obj;(void)out;abort();
}
static int never_to(DLManagedTensorVersioned *obj,void **out) {
    (void)obj;(void)out;abort();
}
static int never_borrow(void *obj,DLTensor *out) {
    (void)obj;(void)out;abort();
}
static void release_foreign(DLManagedTensorVersioned *p) {
    Foreign *f=p->manager_ctx;
    assert(f && &f->managed==p);
    free(f->data);free(f);deleted++;
}
static int foreign_stream(DLDeviceType type,int32_t id,void **out) {
    assert(type==kDLCPU && id==0 && out); streams++;
    if(mode==BAD_STREAM) return -1;
    if(mode!=STREAM_NOT_WRITTEN) *out=NULL;
    return 0;
}
static int foreign_allocate(DLTensor *prototype,DLManagedTensorVersioned **out,
                            void *ctx,void (*set_error)(void*,const char*,const char*)) {
    assert(prototype && out && set_error);
    assert(prototype->device.device_type==kDLCPU && prototype->device.device_id==0);
    assert(prototype->dtype.bits%8==0 && prototype->dtype.lanes==1);
    assert(prototype->ndim>=0 && prototype->ndim<=6);
    assert(prototype->ndim ? prototype->shape!=NULL : prototype->shape==NULL);
    if(mode==FAIL_NULL){*out=NULL;set_error(ctx,"MemoryError","forced failure");errors++;return -1;}
    if(mode==SUCCESS_NULL){*out=NULL;return 0;}
    Foreign *f=calloc(1,sizeof(*f)); assert(f);
    size_t n=1;
    int empty=0;
    for(int i=0;i<prototype->ndim;i++){
        assert(prototype->shape[i]>=0 && prototype->shape[i]<128);
        f->shape[i]=prototype->shape[i];
        n*=(size_t)f->shape[i];if(f->shape[i]==0)empty=1;
    }
    int64_t stride=1;
    for(int i=prototype->ndim-1;i>=0;i--){
        f->strides[i]=empty?0:stride;
        stride*=f->shape[i];
    }
    size_t bytes=n*(prototype->dtype.bits/8u);
    if(bytes){f->data=malloc(bytes);assert(f->data);memset(f->data,0x23,bytes);}
    f->managed.version=(DLPackVersion){1,4};
    f->managed.manager_ctx=f;
    f->managed.deleter=release_foreign;
    f->managed.flags=0;
    f->managed.dl_tensor=(DLTensor){.data=f->data,.device=prototype->device,
        .ndim=prototype->ndim,.dtype=prototype->dtype,
        .shape=prototype->ndim?f->shape:NULL,.strides=prototype->ndim?f->strides:NULL,.byte_offset=0};
    if(mode==UNSUPPORTED_VERSION) f->managed.version.major=2;
    if(mode==WRONG_DTYPE) f->managed.dl_tensor.dtype.code=kDLFloat;
    if(mode==WRONG_SHAPE) f->shape[0]+=1;
    if(mode==READONLY) f->managed.flags=DLPACK_FLAG_BITMASK_READ_ONLY;
    if(mode==WRONG_STRIDE) f->strides[0]=0;
    if(mode==WRONG_OFFSET) f->managed.dl_tensor.byte_offset=1;
    if(mode==NULL_DATA) f->managed.dl_tensor.data=NULL;
    *out=&f->managed; allocated++;
    if(mode==FAIL_WITH_TOKEN || mode==CALLBACK_ON_SUCCESS){set_error(ctx,"RuntimeError","bad result");errors++;}
    return mode==FAIL_WITH_TOKEN?-1:0;
}
static DLPackExchangeAPI table={
    .header={.version={1,4},.prev_api=NULL},
    .managed_tensor_allocator=foreign_allocate,
    .managed_tensor_from_py_object_no_sync=never_from,
    .managed_tensor_to_py_object_no_sync=never_to,
    .dltensor_from_py_object_no_sync=never_borrow,
    .current_work_stream=foreign_stream
};
static void discovery(void) {
    DLPackExchangeAPIHeader future={{2,9},&table.header};
    aixr_dlpack_official_info_t info={0};
    assert(aixr_dlpack_official_exchange_info(&future,4,&info)==AIXR_DL_OK);
    assert(info.version.major==1 && info.version.minor==4 && info.links_examined==2 && info.has_borrow_object==1);
    assert(info.header_size==sizeof(DLPackExchangeAPIHeader) && info.table_size==sizeof(DLPackExchangeAPI));
    assert(info.prev_api_offset==offsetof(DLPackExchangeAPIHeader,prev_api));
    assert(info.allocator_offset==offsetof(DLPackExchangeAPI,managed_tensor_allocator));
    assert(info.from_object_offset==offsetof(DLPackExchangeAPI,managed_tensor_from_py_object_no_sync));
    assert(info.to_object_offset==offsetof(DLPackExchangeAPI,managed_tensor_to_py_object_no_sync));
    assert(info.borrow_object_offset==offsetof(DLPackExchangeAPI,dltensor_from_py_object_no_sync));
    assert(info.stream_offset==offsetof(DLPackExchangeAPI,current_work_stream));
    DLPackExchangeAPIHeader old={{1,3},NULL},cycle={{99,99},NULL};
    cycle.prev_api=&cycle;
    assert(aixr_dlpack_official_exchange_info(&old,0,&info)==AIXR_DL_VERSION);
    assert(aixr_dlpack_official_exchange_info(&cycle,0,&info)==AIXR_DL_DATA);
    assert(aixr_dlpack_official_exchange_info(&future,5,&info)==AIXR_DL_VERSION);
    assert(aixr_dlpack_official_exchange_info(&future,4,NULL)==AIXR_DL_NULL);
    DLPackExchangeAPIHeader long_chain[17];
    for(size_t i=0;i<17;i++){
        long_chain[i].version=(DLPackVersion){99,99};
        long_chain[i].prev_api=i==16?&table.header:&long_chain[i+1];
    }
    assert(aixr_dlpack_official_exchange_info(long_chain,4,&info)==AIXR_DL_LIMIT);
    DLPackExchangeAPI malformed=table;
    malformed.managed_tensor_from_py_object_no_sync=NULL;
    assert(aixr_dlpack_official_exchange_info(&malformed.header,4,&info)==AIXR_DL_DATA);
    malformed=table;malformed.managed_tensor_to_py_object_no_sync=NULL;
    assert(aixr_dlpack_official_exchange_info(&malformed.header,4,&info)==AIXR_DL_DATA);
    malformed=table;malformed.current_work_stream=NULL;
    assert(aixr_dlpack_official_exchange_info(&malformed.header,4,&info)==AIXR_DL_DATA);
    malformed=table;malformed.managed_tensor_allocator=NULL;
    assert(aixr_dlpack_official_exchange_info(&malformed.header,4,&info)==AIXR_DL_DATA);
    malformed=table;malformed.dltensor_from_py_object_no_sync=NULL;
    assert(aixr_dlpack_official_exchange_info(&malformed.header,4,&info)==0 && info.has_borrow_object==0);
    assert(allocated==0 && streams==0);
}
/* Seeded finite pointer graph: all headers are real objects; the
 * independent oracle follows integer indices rather than raw pointers. */
static void chain_fuzz(void) {
    uint32_t rng=UINT32_C(8812781);
    size_t good=0,bad=0,cycles=0,capped=0;
    enum {N=20,TABLE=N,END=N+1};
    for(size_t trial=0;trial<8192;trial++) {
        DLPackExchangeAPIHeader nodes[N];
        size_t next[N];
        for(size_t i=0;i<N;i++) {
            rng=rng*UINT32_C(1664525)+UINT32_C(1013904223);
            next[i]=(size_t)((rng>>16)%(N+2));
            /* Include long paths which exceed the native link budget. */
            if(trial%8==0)next[i]=i+1;
            nodes[i].version=(DLPackVersion){99,99};
        }
        for(size_t i=0;i<N;i++)nodes[i].prev_api=next[i]==TABLE?&table.header:
            next[i]==END?NULL:&nodes[next[i]];
        size_t current=0;uint32_t mask=0;int expected=AIXR_DL_LIMIT;
        for(size_t i=0;i<16;i++) {
            if(current==TABLE){expected=AIXR_DL_OK;break;}
            if(current==END){expected=AIXR_DL_VERSION;break;}
            uint32_t bit=UINT32_C(1)<<current;
            if(mask&bit){expected=AIXR_DL_DATA;break;}
            mask|=bit;current=next[current];
        }
        aixr_dlpack_official_info_t info={.links_examined=987};
        int actual=aixr_dlpack_official_exchange_info(nodes,4,&info);
        assert(actual==expected);
        if(expected==0){assert(info.links_examined<=16 && info.version.minor==4);good++;}
        else{assert(info.links_examined==987);if(expected==AIXR_DL_VERSION)bad++;
            else if(expected==AIXR_DL_DATA)cycles++;else capped++;}
    }
    assert(good && bad && cycles && capped);
    printf("Official header-chain corpus: %zu selected, %zu missing, %zu cycles, %zu bounded-depth rejection\n",good,bad,cycles,capped);
}
static void roundtrip(uint8_t code,uint8_t bits,int32_t rank,int64_t *shape,const uint8_t *data,size_t bytes) {
    /* The other fields intentionally never initialized: only four official
     * prototype fields may be read by consumer/allocator. */
    DLTensor p;
    p.device=(DLDevice){kDLCPU,0};p.dtype=(DLDataType){code,bits,1};p.ndim=rank;p.shape=shape;
    DLPackExchangeAPIHeader future={{9,0},&table.header};
    aixr_dlpack_tensor_t handle={0};
    assert(aixr_dlpack_official_copy_cpu(&future,4,&p,data,bytes,&handle)==0 && handle.token!=0);
    assert(allocated==deleted);
    DLManagedTensorVersioned *copy=NULL;
    assert(aixr_dlpack_export_versioned_copy(handle,&copy)==0);
    assert(copy && copy->flags==DLPACK_FLAG_BITMASK_IS_COPIED);
    assert(copy->dl_tensor.dtype.code==code && copy->dl_tensor.dtype.bits==bits);
    assert(copy->dl_tensor.ndim==rank);
    for(int i=0;i<rank;i++) assert(copy->dl_tensor.shape[i]==shape[i]);
    if(bytes) assert(memcmp(copy->dl_tensor.data,data,bytes)==0);
    else assert(copy->dl_tensor.data==NULL);
    values+=bytes/(bits/8u);
    assert(aixr_dlpack_release_versioned(&copy)==0 && !copy);
    assert(aixr_dlpack_tensor_release(handle)==0);
    assert(aixr_dlpack_tensor_release(handle)==AIXR_DL_HANDLE);
}
static void valid_cases(void) {
    const uint8_t types[][2]={
        {kDLInt,8},{kDLInt,16},{kDLInt,32},{kDLInt,64},{kDLUInt,8},{kDLUInt,16},
        {kDLUInt,32},{kDLUInt,64},{kDLFloat,16},{kDLBfloat,16},{kDLFloat,32},
        {kDLFloat,64},{kDLComplex,32},{kDLBcomplex,32},{kDLComplex,64},
        {kDLComplex,128},{kDLBool,8}
    };
    uint8_t data[48*16];
    uint32_t seed=12345;
    for(size_t k=0;k<sizeof(types)/sizeof(types[0]);k++) {
        size_t width=types[k][1]/8u;
        for(size_t c=0;c<32;c++){
            int64_t shape[]={1+(int64_t)(c%6),1+(int64_t)(c%8)};
            size_t n=(size_t)(shape[0]*shape[1]),bytes=n*width;
            for(size_t i=0;i<bytes;i++){
                seed=seed*UINT32_C(1664525)+UINT32_C(1013904223);
                data[i]=(uint8_t)(seed>>24);
                if(types[k][0]==kDLBool)data[i]&=1;
            }
            roundtrip(types[k][0],types[k][1],2,shape,data,bytes);
        }
        roundtrip(types[k][0],types[k][1],0,NULL,data,width);
        int64_t empty[]={4,0,3};roundtrip(types[k][0],types[k][1],3,empty,NULL,0);
    }
}
static void rejection_cases(void) {
    int64_t shape[]={2,3};uint8_t data[6]={1,2,3,4,5,6};
    DLTensor p={.device={kDLCPU,0},.dtype={kDLUInt,8,1},.ndim=2,.shape=shape};
    aixr_dlpack_tensor_t out={987};
    for(mode=FAIL_NULL;mode<=STREAM_NOT_WRITTEN;mode++){
        int status=aixr_dlpack_official_copy_cpu(&table.header,4,&p,data,sizeof(data),&out);
        assert(status!=0 && out.token==987 && allocated==deleted);
    }
    mode=VALID;
    size_t baseline=allocated;
    assert(aixr_dlpack_official_copy_cpu(&table.header,4,&p,data,sizeof(data)-1,&out)==AIXR_DL_BOUNDS);
    p.device.device_type=kDLVulkan;
    assert(aixr_dlpack_official_copy_cpu(&table.header,4,&p,data,sizeof(data),&out)==AIXR_DL_DEVICE);
    p.device.device_type=kDLCPU;shape[0]=-1;
    assert(aixr_dlpack_official_copy_cpu(&table.header,4,&p,data,sizeof(data),&out)==AIXR_DL_SHAPE);
    shape[0]=2;p.dtype.bits=4;
    assert(aixr_dlpack_official_copy_cpu(&table.header,4,&p,data,sizeof(data),&out)==AIXR_DL_DTYPE);
    assert(allocated==baseline && out.token==987);
    p.dtype=(DLDataType){kDLBool,8,1};
    assert(aixr_dlpack_official_copy_cpu(&table.header,4,&p,data,sizeof(data),&out)==AIXR_DL_DATA);
    assert(out.token==987 && allocated==deleted && errors==3);
}

static void writeback_cases(void) {
    const uint8_t types[][2]={
        {kDLInt,8},{kDLInt,16},{kDLInt,32},{kDLInt,64},{kDLUInt,8},{kDLUInt,16},
        {kDLUInt,32},{kDLUInt,64},{kDLFloat,16},{kDLBfloat,16},{kDLFloat,32},
        {kDLFloat,64},{kDLComplex,32},{kDLBcomplex,32},{kDLComplex,64},
        {kDLComplex,128},{kDLBool,8}
    };
    size_t exact=0;
    for(size_t k=0;k<sizeof(types)/sizeof(types[0]);k++){
        int64_t shape[]={2,3};
        size_t w=types[k][1]/8u,bytes=13*w+3;
        uint8_t data[96],before[256],expected[256];
        for(size_t i=0;i<6*w;i++)data[i]=types[k][0]==kDLBool?(uint8_t)(i&1u):(uint8_t)(i*73+21);
        DLTensor proto={.device={kDLCPU,0},.dtype={types[k][0],types[k][1],1},.ndim=2,.shape=shape};
        aixr_dlpack_tensor_t handle={0};
        assert(aixr_dlpack_official_copy_cpu(&table.header,4,&proto,data,6*w,&handle)==0);
        Foreign *target=calloc(1,sizeof *target);assert(target);
        target->data=malloc(bytes);assert(target->data);memset(target->data,0xD5,bytes);
        memcpy(before,target->data,bytes);memcpy(expected,before,bytes);
        target->shape[0]=2;target->shape[1]=3;target->strides[0]=-7;target->strides[1]=2;
        target->managed.version=(DLPackVersion){1,4};
        target->managed.manager_ctx=target;target->managed.deleter=release_foreign;
        target->managed.dl_tensor=(DLTensor){.data=target->data,.device={kDLCPU,0},.dtype=proto.dtype,
            .ndim=2,.shape=target->shape,.strides=target->strides,.byte_offset=7*w+1};
        allocated++;
        size_t prior=deleted;
        target->managed.flags=DLPACK_FLAG_BITMASK_READ_ONLY;
        assert(aixr_dlpack_tensor_copy_into_versioned(handle,&target->managed,bytes)==AIXR_DL_FLAGS);
        target->managed.flags=0;
        target->strides[1]=0;
        assert(aixr_dlpack_tensor_copy_into_versioned(handle,&target->managed,bytes)==AIXR_DL_STRIDE);
        target->strides[1]=2;
        assert(aixr_dlpack_tensor_copy_into_versioned(handle,&target->managed,bytes/2)==AIXR_DL_BOUNDS);
        target->managed.version.major=2;
        assert(aixr_dlpack_tensor_copy_into_versioned(handle,&target->managed,bytes)==AIXR_DL_VERSION);
        target->managed.version.major=1;
        assert(!memcmp(before,target->data,bytes)&&deleted==prior);
        for(size_t y=0;y<2;y++)for(size_t x=0;x<3;x++)
            memcpy(expected+(7-7*y+2*x)*w+1,data+(y*3+x)*w,w);
        assert(aixr_dlpack_tensor_copy_into_versioned(handle,&target->managed,bytes)==AIXR_DL_OK);
        assert(!memcmp(expected,target->data,bytes) && deleted==prior);
        DLManagedTensorVersioned *raw=&target->managed;
        assert(aixr_dlpack_release_versioned(&raw)==0&&!raw&&deleted==prior+1);
        assert(aixr_dlpack_tensor_release(handle)==0);
        exact+=6;
    }
    printf("W19 foreign writable output: %zu exact scalars across 17 types, failed writes untouched, original deleter retained\n",exact);
}
int main(void) {
    discovery();chain_fuzz();valid_cases();rejection_cases();writeback_cases();
    assert(allocated==deleted);
    printf("W19 actual official exchange: %zu exact scalar payloads, %zu foreign allocations/deleters, %zu stream queries, %zu callback errors\n",values,allocated,streams,errors);
    return 0;
}
