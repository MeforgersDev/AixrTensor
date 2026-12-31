/* Compile against the exact official DLPack v1.4 header (not a local redefinition). */
#include "aixr_dlpack.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void ok(int code,const char *expr,int line){
    if(code!=AIXR_DL_OK){
        char err[512]={0};size_t n=0;
        aixr_dlpack_last_error_message(NULL,0,&n);
        if(n<=sizeof(err))aixr_dlpack_last_error_message(err,sizeof(err),&n);
        fprintf(stderr,"line %d: %s -> %d: %s\n",line,expr,code,err);abort();
    }
}
#define OK(x) ok((x),#x,__LINE__)
struct Manager{
    float values[6];
    int64_t shape[2],strides[2];
    int *calls;
};
static void legacy_delete(DLManagedTensor *self){
    struct Manager *m=self->manager_ctx;(*m->calls)++;free(m);free(self);
}
static void versioned_delete(DLManagedTensorVersioned *self){
    struct Manager *m=self->manager_ctx;(*m->calls)++;free(m);free(self);
}
static struct Manager *manager(int *calls){
    struct Manager *m=calloc(1,sizeof(*m));assert(m);
    const float a[6]={1,2,3,4,5,6};memcpy(m->values,a,sizeof(a));
    m->shape[0]=2;m->shape[1]=3;m->strides[0]=3;m->strides[1]=1;m->calls=calls;return m;
}
static DLTensor descriptor(struct Manager *m,int64_t *strides,uint64_t offset){
    DLTensor d={0};
    d.data=m->values;d.device.device_type=kDLCPU;d.device.device_id=0;
    d.ndim=2;d.dtype.code=kDLFloat;d.dtype.bits=32;d.dtype.lanes=1;
    d.shape=m->shape;d.strides=strides;d.byte_offset=offset;return d;
}
static DLManagedTensor *legacy(int *calls){
    struct Manager *m=manager(calls);DLManagedTensor *p=calloc(1,sizeof(*p));assert(p);
    p->dl_tensor=descriptor(m,NULL,0);p->manager_ctx=m;p->deleter=legacy_delete;return p;
}
static DLManagedTensorVersioned *versioned(int *calls,int reverse){
    struct Manager *m=manager(calls);DLManagedTensorVersioned *p=calloc(1,sizeof(*p));assert(p);
    if(reverse)m->strides[1]=-1;
    p->version.major=DLPACK_MAJOR_VERSION;p->version.minor=DLPACK_MINOR_VERSION;
    p->manager_ctx=m;p->deleter=versioned_delete;p->flags=DLPACK_FLAG_BITMASK_READ_ONLY;
    p->dl_tensor=descriptor(m,m->strides,reverse?8:0);return p;
}
static void check_layout(void){
    aixr_dlpack_layout_t l={0};OK(aixr_dlpack_abi_layout(&l));
    assert(l.tensor_size==sizeof(DLTensor));assert(l.tensor_align==_Alignof(DLTensor));
    assert(l.legacy_size==sizeof(DLManagedTensor));assert(l.versioned_size==sizeof(DLManagedTensorVersioned));
    assert(l.data_offset==offsetof(DLTensor,data));assert(l.device_offset==offsetof(DLTensor,device));
    assert(l.ndim_offset==offsetof(DLTensor,ndim));assert(l.dtype_offset==offsetof(DLTensor,dtype));
    assert(l.shape_offset==offsetof(DLTensor,shape));assert(l.strides_offset==offsetof(DLTensor,strides));
    assert(l.byte_offset_offset==offsetof(DLTensor,byte_offset));
    assert(l.legacy_deleter_offset==offsetof(DLManagedTensor,deleter));
    assert(l.versioned_deleter_offset==offsetof(DLManagedTensorVersioned,deleter));
    assert(l.versioned_flags_offset==offsetof(DLManagedTensorVersioned,flags));
    assert(l.versioned_tensor_offset==offsetof(DLManagedTensorVersioned,dl_tensor));
    printf("Official DLPack %d.%d ABI layouts match: DLTensor=%zu legacy=%zu versioned=%zu\n",
        DLPACK_MAJOR_VERSION,DLPACK_MINOR_VERSION,l.tensor_size,l.legacy_size,l.versioned_size);
}
static void expect(aixr_dlpack_tensor_t t,const float *golden,size_t n){
    size_t required=0;OK(aixr_dlpack_tensor_read_f32(t,NULL,0,&required));assert(required==n);
    float out[8]={0};assert(n<=8);OK(aixr_dlpack_tensor_read_f32(t,out,8,&required));
    for(size_t i=0;i<n;++i)assert(out[i]==golden[i]);
}
static void copy_and_lifetime(void){
    int calls=0;DLManagedTensor *source=legacy(&calls);aixr_dlpack_tensor_t t={0};
    OK(aixr_dlpack_import_legacy_copy(&source,24,&t));assert(source==NULL&&calls==1);
    OK(aixr_dlpack_release_legacy(&source));assert(calls==1);expect(t,(float[]){1,2,3,4,5,6},6);
    DLManagedTensorVersioned *copy=NULL;OK(aixr_dlpack_export_versioned_copy(t,&copy));
    assert(copy&&copy->version.major==1&&copy->version.minor==4);
    assert(copy->flags==DLPACK_FLAG_BITMASK_IS_COPIED);
    assert(copy->dl_tensor.device.device_type==kDLCPU&&copy->dl_tensor.device.device_id==0);
    assert(copy->dl_tensor.dtype.code==kDLFloat&&copy->dl_tensor.dtype.bits==32&&copy->dl_tensor.dtype.lanes==1);
    assert(copy->dl_tensor.byte_offset==0&&copy->dl_tensor.strides[0]==3&&copy->dl_tensor.strides[1]==1);
    assert((uintptr_t)copy->dl_tensor.data%256==0);
    ((float *)copy->dl_tensor.data)[0]=99;
    expect(t,(float[]){1,2,3,4,5,6},6);OK(aixr_dlpack_tensor_release(t));
    assert(aixr_dlpack_tensor_release(t)==AIXR_DL_HANDLE);
    assert(((float *)copy->dl_tensor.data)[0]==99);
    aixr_dlpack_tensor_t round={0};OK(aixr_dlpack_import_versioned_copy(&copy,24,&round));
    assert(copy==NULL);expect(round,(float[]){99,2,3,4,5,6},6);
    DLManagedTensor *legacy_copy=NULL;OK(aixr_dlpack_export_legacy_copy(round,&legacy_copy));
    OK(aixr_dlpack_tensor_release(round));assert(((float *)legacy_copy->dl_tensor.data)[0]==99);
    /* A standard foreign DLPack consumer invokes the provided deleter once. */
    legacy_copy->deleter(legacy_copy);legacy_copy=NULL;
    printf("Copied import/export lifetime and producer callback exactly once passed\n");
}
struct PrefixOnly{DLPackVersion version;void *manager_ctx;void (*deleter)(DLManagedTensorVersioned *);};
static void prefix_delete(DLManagedTensorVersioned *self){
    struct PrefixOnly *p=(struct PrefixOnly *)self;int *count=p->manager_ctx;(*count)++;free(p);
}
static void malformed_and_version(void){
    int calls=0;DLManagedTensorVersioned *v=versioned(&calls,1);aixr_dlpack_tensor_t t={0};
    OK(aixr_dlpack_import_versioned_copy(&v,24,&t));assert(v==NULL&&calls==1);
    expect(t,(float[]){3,2,1,6,5,4},6);OK(aixr_dlpack_tensor_release(t));
    v=versioned(&calls,1);v->dl_tensor.byte_offset=0;t.token=123;
    assert(aixr_dlpack_import_versioned_copy(&v,24,&t)==AIXR_DL_BOUNDS);
    assert(v==NULL&&calls==2&&t.token==123);
    v=versioned(&calls,0);v->dl_tensor.strides=NULL;
    assert(aixr_dlpack_import_versioned_copy(&v,24,&t)==AIXR_DL_STRIDE);
    assert(v==NULL&&calls==3);
    v=versioned(&calls,0);v->dl_tensor.device.device_type=kDLVulkan;
    v->dl_tensor.data=(void *)(uintptr_t)1;v->dl_tensor.shape=NULL;
    assert(aixr_dlpack_import_versioned_copy(&v,24,&t)==AIXR_DL_DEVICE);
    assert(v==NULL&&calls==4);
    v=versioned(&calls,0);v->flags=UINT64_C(1)<<63;
    assert(aixr_dlpack_import_versioned_copy(&v,24,&t)==AIXR_DL_FLAGS);
    assert(v==NULL&&calls==5);
    /* Deliberately only allocate the stable versioned prefix; no DLTensor fields. */
    struct PrefixOnly *p=calloc(1,sizeof(*p));assert(p);
    p->version.major=99;p->manager_ctx=&calls;p->deleter=prefix_delete;
    v=(DLManagedTensorVersioned *)p;
    assert(aixr_dlpack_import_versioned_copy(&v,0,&t)==AIXR_DL_VERSION);
    assert(v==NULL&&calls==6);
    DLManagedTensor *l=legacy(&calls);
    assert(aixr_dlpack_import_legacy_copy(&l,24,NULL)==AIXR_DL_NULL);
    assert(l&&calls==6);
    OK(aixr_dlpack_release_legacy(&l));assert(l==NULL&&calls==7);
    size_t needed=0;assert(aixr_dlpack_tensor_read_f32(t,NULL,0,&needed)==AIXR_DL_HANDLE);
    char message[128]={0};OK(aixr_dlpack_last_error_message(message,sizeof(message),&needed));
    assert(strstr(message,"handle")&&aixr_dlpack_last_error_code()==AIXR_DL_HANDLE);
    printf("Negative stride, invalid bounds/device/flags, stable-version prefix and consumed slots passed\n");
}
int main(void){
    assert(aixr_dlpack_abi_version()==UINT32_C(0x00010000));
    check_layout();copy_and_lifetime();malformed_and_version();
    puts("Native DLPack C harness all assertions passed");
    return 0;
}
