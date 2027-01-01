/* Independent C producer, native consumer, mixed callable and loan scopes. */
#include "aixr_dlpack.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {
    DLManagedTensorVersioned m;
    int64_t shape[2],stride[2],data[32],expected[32];
} Foreign;
static size_t releases, loans, exact;
static void dispose(DLManagedTensorVersioned *m) {
    Foreign *f=m->manager_ctx;
    assert(memcmp(f->data,f->expected,sizeof(f->data))==0);
    releases++;free(f);
}
static Foreign *make(void) {
    Foreign *f=calloc(1,sizeof(*f));assert(f);
    f->shape[0]=2;f->shape[1]=3;f->stride[0]=7;f->stride[1]=-2;
    for(size_t i=0;i<32;i++)f->data[i]=f->expected[i]=INT64_C(9007199254740993)+(int64_t)i;
    f->m.version=(DLPackVersion){1,4};f->m.manager_ctx=f;f->m.deleter=dispose;
    f->m.dl_tensor=(DLTensor){f->data,{kDLCPU,0},2,{kDLInt,64,1},f->shape,f->stride,4*sizeof(int64_t)};
    return f;
}
typedef struct {aixr_dlpack_tensor_t handle;const int64_t *expected;size_t n;const void *identity;int release;} Loan;
static int32_t read_loan(void *ctx,const DLTensor *d) {
    Loan *l=ctx;
    assert(d->device.device_type==kDLCPU && d->device.device_id==0 && d->dtype.code==kDLInt && d->dtype.bits==64);
    assert(d->byte_offset==0 && d->ndim==2 && d->shape[0]*d->shape[1]==(int64_t)l->n);
    assert(d->strides[1]==1 && d->strides[0]==d->shape[1]);
    if(l->identity)assert(l->identity==d->data);else l->identity=d->data;
    /* Nested same handle cannot borrow again. Release of outer handle
     * while callback is running must not invalidate retained payload. */
    assert(aixr_dlpack_with_readonly_loan(l->handle,l,read_loan)==AIXR_DL_HANDLE);
    if(l->release)assert(aixr_dlpack_tensor_release(l->handle)==0);
    const int64_t *v=d->data;
    for(size_t i=0;i<l->n;i++){assert(v[i]==l->expected[i]);exact++;}
    loans++;return 0;
}
static int32_t reject_loan(void *ctx,const DLTensor *d){(void)ctx;(void)d;return -13;}
static void run(size_t iteration) {
    Foreign *f=make();DLManagedTensorVersioned *slot=&f->m;
    aixr_dlpack_tensor_t h={0},snap={0},output={0};
    assert(aixr_dlpack_retained_adopt(&slot,sizeof(f->data),&h)==0 && slot==NULL);
    uint64_t v=0,next=0;assert(aixr_dlpack_retained_version(h,&v)==0 && v==1);
    assert(aixr_dlpack_retained_snapshot(h,v,&snap)==0);
    int64_t old[6],want[6];size_t ix=0;
    for(size_t y=0;y<2;y++)for(size_t x=0;x<3;x++){old[ix++]=f->expected[4+y*7-x*2];}
    Loan loan={snap,old,6,NULL,0};
    assert(aixr_dlpack_with_readonly_loan(snap,&loan,read_loan)==0);
    assert(aixr_dlpack_with_readonly_loan(snap,&loan,read_loan)==0);
    assert(aixr_dlpack_with_readonly_loan(snap,NULL,reject_loan)==AIXR_DL_NATIVE);
    assert(aixr_dlpack_with_readonly_loan(snap,NULL,NULL)==AIXR_DL_NULL);
    uint8_t mask[6];for(size_t i=0;i<6;i++){mask[i]=(uint8_t)((i+iteration)%2);want[i]=mask[i]?old[i]*2-3:old[i];}
    aixr_dlpack_call_signature_t sig={0};
    assert(aixr_dlpack_callable_signature(AIXR_DL_CALL_I64_MASKED_AFFINE,&sig)==0);
    assert(sig.arity==4 && sig.tags[0]==AIXR_DL_ARG_TENSOR && sig.tags[3]==AIXR_DL_ARG_BYTES);
    aixr_dlpack_call_arg_t args[4]={{AIXR_DL_ARG_TENSOR,0,snap.token,NULL,0},{AIXR_DL_ARG_I64,0,2,NULL,0},{AIXR_DL_ARG_I64,0,(uint64_t)-3,NULL,0},{AIXR_DL_ARG_BYTES,0,0,mask,6}};
    assert(aixr_dlpack_callable_invoke(1,args,3,&output)==AIXR_DL_DATA && output.token==0);
    args[2].tag=AIXR_DL_ARG_F64;
    assert(aixr_dlpack_callable_invoke(1,args,4,&output)==AIXR_DL_DATA && output.token==0);
    args[2].tag=AIXR_DL_ARG_I64;
    assert(aixr_dlpack_callable_invoke(1,args,4,&output)==0);
    Loan result={output,want,6,NULL,0};
    assert(aixr_dlpack_with_readonly_loan(output,&result,read_loan)==0);
    assert(aixr_dlpack_retained_write(h,1,output,&next)==0 && next==2);
    ix=0;for(size_t y=0;y<2;y++)for(size_t x=0;x<3;x++){f->expected[4+y*7-x*2]=want[ix++];}
    assert(aixr_dlpack_retained_write(h,1,output,&next)==AIXR_DL_HANDLE && next==2);
    size_t dims[]={3,2};int64_t bad[]={1,1},good[]={2,1};
    assert(aixr_dlpack_retained_rebind(h,2,dims,bad,2,0,&next)==AIXR_DL_STRIDE && next==2);
    assert(aixr_dlpack_retained_rebind(h,2,dims,good,2,16*sizeof(int64_t),&next)==0 && next==3);
    aixr_dlpack_tensor_t newer={0};
    assert(aixr_dlpack_retained_snapshot(h,2,&newer)==AIXR_DL_HANDLE && newer.token==0);
    assert(aixr_dlpack_retained_snapshot(h,3,&newer)==0);
    Loan changed={newer,f->expected+16,6,NULL,1};assert(aixr_dlpack_with_readonly_loan(newer,&changed,read_loan)==0);
    assert(aixr_dlpack_tensor_release(newer)==AIXR_DL_HANDLE);
    assert(aixr_dlpack_retained_release(h)==0);
    assert(aixr_dlpack_retained_release(h)==AIXR_DL_HANDLE);
    assert(aixr_dlpack_tensor_release(snap)==0);assert(aixr_dlpack_tensor_release(output)==0);
}
static void f64_case(void) {
    int64_t shape[]={4},strides[]={1};
    double src[]={2.0,-3.0,0.5,8.0},expected[]={-0.5,-3.0,2.5,8.0};
    DLManagedTensorVersioned *p=NULL;
    DLTensor proto={NULL,{kDLCPU,0},1,{kDLFloat,64,1},shape,strides,0};
    assert(aixr_dlpack_allocate_managed(&proto,&p,NULL,NULL)==0 && p);
    memcpy(p->dl_tensor.data,src,sizeof(src));
    aixr_dlpack_tensor_t h={0},out={0};
    assert(aixr_dlpack_import_self_allocated(&p,AIXR_DL_COPY,&h)==0 && !p);
    uint64_t scale,bias;double s=-2.0,b=3.5;
    memcpy(&scale,&s,sizeof(scale));memcpy(&bias,&b,sizeof(bias));
    uint8_t mask[]={1,0,1,0};
    aixr_dlpack_call_arg_t args[4]={{AIXR_DL_ARG_TENSOR,0,h.token,NULL,0},{AIXR_DL_ARG_F64,0,scale,NULL,0},{AIXR_DL_ARG_F64,0,bias,NULL,0},{AIXR_DL_ARG_BYTES,0,0,mask,4}};
    assert(aixr_dlpack_callable_invoke(2,args,4,&out)==0);
    double got[4];size_t n=0;
    assert(aixr_dlpack_tensor_read_f64(out,got,4,&n)==0 && n==4);
    for(size_t i=0;i<4;i++)assert(got[i]==expected[i]);
    assert(aixr_dlpack_tensor_release(out)==0);assert(aixr_dlpack_tensor_release(h)==0);
}
typedef struct {const uint8_t *bytes;size_t count;const void *identity;DLDataType dtype;} ByteLoan;
static int32_t raw_loan(void *ctx,const DLTensor *d) {
    ByteLoan *l=ctx;
    assert(d->ndim==1 && d->shape[0]==64 && d->strides[0]==1);
    assert(d->dtype.code==l->dtype.code && d->dtype.bits==l->dtype.bits && d->dtype.lanes==1);
    assert(d->byte_offset==0 && memcmp(d->data,l->bytes,l->count)==0);
    if(l->identity)assert(l->identity==d->data);else l->identity=d->data;
    return 0;
}
static void all_dtype_loans(void) {
    const DLDataType dtypes[]={{kDLInt,8,1},{kDLInt,16,1},{kDLInt,32,1},{kDLInt,64,1},
        {kDLUInt,8,1},{kDLUInt,16,1},{kDLUInt,32,1},{kDLUInt,64,1},
        {kDLFloat,16,1},{kDLBfloat,16,1},{kDLFloat,32,1},{kDLFloat,64,1},
        {kDLComplex,32,1},{18,32,1},{kDLComplex,64,1},{kDLComplex,128,1},{kDLBool,8,1}};
    uint8_t bytes[1024];size_t comparisons=0;
    for(size_t d=0;d<sizeof(dtypes)/sizeof(dtypes[0]);d++){
        for(size_t iteration=0;iteration<16;iteration++){
            int64_t shape[]={64},stride[]={1};
            DLTensor proto={NULL,{kDLCPU,0},1,dtypes[d],shape,stride,0};
            DLManagedTensorVersioned *p=NULL;assert(aixr_dlpack_allocate_managed(&proto,&p,NULL,NULL)==0);
            size_t n=64u*(dtypes[d].bits/8u);
            for(size_t i=0;i<n;i++)bytes[i]=(uint8_t)(dtypes[d].code==kDLBool?(i+iteration)%2:(i*31+iteration*13+d)%256);
            memcpy(p->dl_tensor.data,bytes,n);aixr_dlpack_tensor_t h={0};
            assert(aixr_dlpack_import_self_allocated(&p,AIXR_DL_COPY,&h)==0 && !p);
            ByteLoan loan={bytes,n,NULL,dtypes[d]};
            assert(aixr_dlpack_with_readonly_loan(h,&loan,raw_loan)==0);
            assert(aixr_dlpack_with_readonly_loan(h,&loan,raw_loan)==0);
            comparisons+=128;
            assert(aixr_dlpack_tensor_release(h)==0);
        }
    }
    assert(comparisons==34816);
    printf("W20 exact zero-copy scoped loan payloads: %zu across 17 native dtypes\n",comparisons);
}
static size_t async_releases;
static void async_dispose(DLManagedTensorVersioned *m) {
    Foreign *f=m->manager_ctx;assert(memcmp(f->data,f->expected,sizeof(f->data))==0);
    async_releases++;free(f);
}
static void requests(void) {
    size_t success=0,cancelled=0,failed=0;
    for(size_t iteration=0;iteration<128;iteration++){
        size_t before=async_releases;
        Foreign *in=make();in->m.flags=DLPACK_FLAG_BITMASK_READ_ONLY;in->m.deleter=async_dispose;
        DLManagedTensorVersioned *slot=&in->m;
        aixr_dlpack_tensor_t input={0},dest={0},request={0};
        assert(aixr_dlpack_import_versioned(&slot,sizeof(in->data),AIXR_DL_REQUIRE_NO_COPY,&input)==0 && !slot);
        Foreign *out=make();out->shape[0]=1;out->shape[1]=6;out->stride[0]=6;out->stride[1]=1;out->m.dl_tensor.byte_offset=0;
        slot=&out->m;
        assert(aixr_dlpack_retained_adopt(&slot,sizeof(out->data),&dest)==0 && !slot);
        uint8_t mask[]={1,0,1,0,1,0};
        int64_t scale=iteration%4==2?INT64_MAX:2;
        aixr_dlpack_port_arg_t ports[4]={{3,0,{AIXR_DL_ARG_BYTES,0,0,mask,6}},{1,0,{AIXR_DL_ARG_I64,0,(uint64_t)scale,NULL,0}},
          {0,0,{AIXR_DL_ARG_TENSOR,0,input.token,NULL,0}},{2,0,{AIXR_DL_ARG_I64,0,(uint64_t)-1,NULL,0}}};
        size_t dimensions[]={2,3};int64_t strides[]={5,-1};
        aixr_dlpack_output_port_t target={dest,1,dimensions,strides,2,18*sizeof(int64_t)};
        ports[0].port=1;assert(aixr_dlpack_request_prepare(1,ports,4,&target,&request)==AIXR_DL_DATA && request.token==0);
        ports[0].port=3;
        assert(aixr_dlpack_request_prepare(1,ports,4,&target,&request)==0);
        assert(aixr_dlpack_tensor_release(input)==0 && async_releases==before);
        assert(aixr_dlpack_retained_release(dest)==AIXR_DL_HANDLE);
        uint64_t next=0;
        assert(aixr_dlpack_retained_rebind(dest,1,dimensions,strides,2,target.offset,&next)==AIXR_DL_HANDLE && next==0);
        assert(aixr_dlpack_request_release(request)==AIXR_DL_HANDLE);
        aixr_dlpack_request_info_t info={0};
        assert(aixr_dlpack_request_wait(request,0,&info)==0 && info.phase==AIXR_DL_REQ_PREPARED);
        if(iteration%4==1){assert(aixr_dlpack_request_cancel(request)==0);}
        else{
            assert(aixr_dlpack_request_start(request)==0);
            if(iteration%4==3){int32_t code=aixr_dlpack_request_cancel(request);assert(code==0 || code==AIXR_DL_HANDLE);}
        }
        assert(aixr_dlpack_request_wait(request,30000,&info)==0);
        if(info.phase==AIXR_DL_REQ_SUCCEEDED){
            assert(info.output_version==2 && iteration%4!=1 && iteration%4!=2);success++;
            for(size_t y=0;y<2;y++)for(size_t x=0;x<3;x++){
                size_t i=y*3+x;int64_t original=INT64_C(9007199254740993)+(int64_t)(4+y*7-x*2);
                out->expected[18+y*5-x]=mask[i]?original*2-1:original;
            }
        }else if(info.phase==AIXR_DL_REQ_CANCELLED){assert(iteration%4==1 || iteration%4==3);cancelled++;}
        else{assert(info.phase==AIXR_DL_REQ_FAILED && info.error==AIXR_DL_OVERFLOW && iteration%4==2);failed++;}
        assert(aixr_dlpack_request_release(request)==0 && async_releases==before+1);
        assert(aixr_dlpack_request_release(request)==AIXR_DL_HANDLE);
        uint64_t v=0;assert(aixr_dlpack_retained_version(dest,&v)==0 && v==(info.phase==AIXR_DL_REQ_SUCCEEDED?2u:1u));
        assert(aixr_dlpack_retained_release(dest)==0);
    }
    assert(success>=32 && cancelled>=32 && failed==32 && success+cancelled+failed==128);
    printf("W20 async managed requests: %zu success, %zu cancelled, %zu numeric failures; 128 retained input callbacks\n",success,cancelled,failed);
}
static void replacement(void){
    size_t before=releases;
    Foreign *first=make();Foreign *second=make();
    second->shape[0]=1;second->shape[1]=6;second->stride[0]=6;second->stride[1]=1;second->m.dl_tensor.byte_offset=16*sizeof(int64_t);
    DLManagedTensorVersioned *slot=&first->m;
    aixr_dlpack_tensor_t binding={0},snapshot={0};
    assert(aixr_dlpack_retained_adopt(&slot,sizeof(first->data),&binding)==0);
    slot=&second->m;uint64_t next=0;
    assert(aixr_dlpack_retained_replace(binding,1,&slot,sizeof(second->data),&next)==0 && !slot && next==2);
    assert(releases==before+1);
    Foreign *failed=make();slot=&failed->m;
    assert(aixr_dlpack_retained_replace(binding,1,&slot,sizeof(failed->data),&next)==AIXR_DL_HANDLE && !slot && next==2);
    assert(releases==before+2);
    assert(aixr_dlpack_retained_snapshot(binding,2,&snapshot)==0);
    int64_t actual[6];size_t n=0;
    assert(aixr_dlpack_tensor_read_i64(snapshot,actual,6,&n)==0 && n==6);
    assert(memcmp(actual,second->expected+16,sizeof(actual))==0);
    assert(aixr_dlpack_tensor_release(snapshot)==0 && aixr_dlpack_retained_release(binding)==0);
    assert(releases==before+3);
}
int main(void) {
    f64_case();
    all_dtype_loans();
    requests();
    replacement();
    for(size_t i=0;i<256;i++)run(i);
    assert(releases==387 && loans==1024 && exact==6144);
    printf("W20 native C retained+callable+loan: %zu producer callbacks (including request destinations), %zu loans, %zu exact I64 scalars\n",releases,loans,exact);
    return 0;
}
