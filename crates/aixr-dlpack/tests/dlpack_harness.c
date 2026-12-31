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
struct TypedManager {
    uint8_t bytes[32];
    int64_t shape[2], strides[2];
    int *calls;
};
static void typed_delete(DLManagedTensorVersioned *self) {
    struct TypedManager *m=self->manager_ctx; (*m->calls)++; free(m); free(self);
}
static DLManagedTensorVersioned *typed(int *calls, unsigned code, unsigned bits,
                                     const void *values, size_t bytes, int reverse) {
    struct TypedManager *m=calloc(1,sizeof(*m)); assert(m&&bytes<=sizeof(m->bytes));
    DLManagedTensorVersioned *p=calloc(1,sizeof(*p)); assert(p);
    memcpy(m->bytes,values,bytes); m->shape[0]=2; m->shape[1]=2;
    m->strides[0]=2; m->strides[1]=reverse?-1:1; m->calls=calls;
    p->version.major=DLPACK_MAJOR_VERSION; p->version.minor=DLPACK_MINOR_VERSION;
    p->flags=DLPACK_FLAG_BITMASK_READ_ONLY; p->manager_ctx=m; p->deleter=typed_delete;
    p->dl_tensor.data=m->bytes; p->dl_tensor.device.device_type=kDLCPU;
    p->dl_tensor.device.device_id=0; p->dl_tensor.ndim=2;
    p->dl_tensor.dtype.code=(uint8_t)code; p->dl_tensor.dtype.bits=(uint8_t)bits;
    p->dl_tensor.dtype.lanes=1; p->dl_tensor.shape=m->shape;
    p->dl_tensor.strides=m->strides; p->dl_tensor.byte_offset=reverse?bits/8:0;
    return p;
}
static void typed_roundtrip(void) {
    int calls=0; size_t n=0;
    const int64_t big[4]={INT64_MIN,INT64_C(9007199254740993),INT64_MAX,-INT64_C(9007199254740993)};
    const int64_t rev[4]={big[1],big[0],big[3],big[2]};
    DLManagedTensorVersioned *p=typed(&calls,kDLInt,64,big,sizeof(big),1);
    aixr_dlpack_tensor_t handle={0};
    OK(aixr_dlpack_import_versioned_copy(&p,sizeof(big),&handle));
    assert(!p&&calls==1);
    int64_t got[4]={0};
    OK(aixr_dlpack_tensor_read_i64(handle,NULL,0,&n)); assert(n==4);
    assert(aixr_dlpack_tensor_read_i64(handle,got,3,&n)==AIXR_DL_BUFFER_TOO_SMALL);
    assert(n==4&&got[0]==0);
    OK(aixr_dlpack_tensor_read_i64(handle,got,4,&n)); assert(n==4&&memcmp(got,rev,sizeof(rev))==0);
    assert(aixr_dlpack_tensor_read_f64(handle,NULL,0,&n)==AIXR_DL_DTYPE);
    OK(aixr_dlpack_export_versioned_copy(handle,&p));
    assert(p->flags==DLPACK_FLAG_BITMASK_IS_COPIED&&p->dl_tensor.dtype.code==kDLInt&&p->dl_tensor.dtype.bits==64);
    assert(memcmp(p->dl_tensor.data,rev,sizeof(rev))==0&&(uintptr_t)p->dl_tensor.data%256==0);
    ((int64_t*)p->dl_tensor.data)[0]=17;
    OK(aixr_dlpack_tensor_read_i64(handle,got,4,&n)); assert(got[0]==rev[0]);
    OK(aixr_dlpack_tensor_release(handle));
    OK(aixr_dlpack_import_versioned_copy(&p,sizeof(big),&handle));
    OK(aixr_dlpack_tensor_read_i64(handle,got,4,&n)); assert(got[0]==17&&got[1]==INT64_MIN);
    OK(aixr_dlpack_tensor_release(handle));
    const int32_t a[4]={INT32_MIN,3,INT32_MAX,-7}; int32_t b[4];
    p=typed(&calls,kDLInt,32,a,sizeof(a),0);
    OK(aixr_dlpack_import_versioned_copy(&p,sizeof(a),&handle)); assert(calls==2&&!p);
    OK(aixr_dlpack_tensor_read_i32(handle,b,4,&n)); assert(memcmp(a,b,sizeof(a))==0);
    DLManagedTensor *legacy=NULL; OK(aixr_dlpack_export_legacy_copy(handle,&legacy));
    assert(legacy->dl_tensor.dtype.code==kDLInt&&legacy->dl_tensor.dtype.bits==32);
    OK(aixr_dlpack_tensor_release(handle)); OK(aixr_dlpack_release_legacy(&legacy)); assert(!legacy);
    const uint8_t u[4]={0,255,42,7}; uint8_t bytes[4]={0};
    p=typed(&calls,kDLUInt,8,u,sizeof(u),0);
    OK(aixr_dlpack_import_versioned_copy(&p,sizeof(u),&handle)); assert(calls==3&&!p);
    OK(aixr_dlpack_tensor_read_u8(handle,bytes,4,&n)); assert(memcmp(u,bytes,4)==0);
    assert(aixr_dlpack_tensor_read_bool(handle,bytes,4,&n)==AIXR_DL_DTYPE);
    OK(aixr_dlpack_tensor_release(handle));
    const uint8_t truth[4]={1,0,0,1};
    p=typed(&calls,kDLBool,8,truth,sizeof(truth),0);
    OK(aixr_dlpack_import_versioned_copy(&p,sizeof(truth),&handle)); assert(calls==4&&!p);
    OK(aixr_dlpack_tensor_read_bool(handle,bytes,4,&n)); assert(memcmp(truth,bytes,4)==0);
    assert(aixr_dlpack_tensor_read_u8(handle,bytes,4,&n)==AIXR_DL_DTYPE);
    OK(aixr_dlpack_export_versioned_copy(handle,&p));
    assert(p->dl_tensor.dtype.code==kDLBool&&p->dl_tensor.dtype.bits==8&&p->flags==DLPACK_FLAG_BITMASK_IS_COPIED);
    assert(memcmp(p->dl_tensor.data,truth,4)==0);
    OK(aixr_dlpack_release_versioned(&p)); OK(aixr_dlpack_tensor_release(handle));
    const uint8_t malformed[4]={1,0,2,1};
    p=typed(&calls,kDLBool,8,malformed,sizeof(malformed),0); handle.token=123;
    assert(aixr_dlpack_import_versioned_copy(&p,4,&handle)==AIXR_DL_DATA);
    assert(!p&&calls==5&&handle.token==123);
    p=typed(&calls,kDLInt,64,big,sizeof(big),1); p->dl_tensor.byte_offset=0;
    assert(aixr_dlpack_import_versioned_copy(&p,sizeof(big),&handle)==AIXR_DL_BOUNDS);
    assert(!p&&calls==6&&handle.token==123);
    p=typed(&calls,kDLBool,1,truth,sizeof(truth),0);
    assert(aixr_dlpack_import_versioned_copy(&p,4,&handle)==AIXR_DL_DTYPE);
    assert(!p&&calls==7);
    puts("Native exact I32/I64/U8/BOOL8 copies, extrema, canonical bool, copy flag and deleter passed");
}
static void borrowed_negotiation(void) {
    int calls=0;
    DLManagedTensorVersioned *p=versioned(&calls,1);
    void *original=p->dl_tensor.data;
    int64_t *old_shape=p->dl_tensor.shape,*old_strides=p->dl_tensor.strides;
    aixr_dlpack_tensor_t h={0};
    OK(aixr_dlpack_import_versioned(&p,24,AIXR_DL_REQUIRE_NO_COPY,&h));
    assert(!p&&calls==0&&h.token!=0);
    uint8_t b=0;OK(aixr_dlpack_tensor_is_borrowed(h,&b));assert(b==1);
    expect(h,(float[]){3,2,1,6,5,4},6);
    DLManagedTensorVersioned *owned=NULL,*a=NULL,*a2=NULL;
    OK(aixr_dlpack_export_versioned(h,AIXR_DL_COPY,&owned));
    assert(owned->flags==DLPACK_FLAG_BITMASK_IS_COPIED&&owned->dl_tensor.data!=original);
    ((float *)owned->dl_tensor.data)[0]=99;
    expect(h,(float[]){3,2,1,6,5,4},6);
    OK(aixr_dlpack_release_versioned(&owned));
    OK(aixr_dlpack_export_versioned(h,AIXR_DL_REQUIRE_NO_COPY,&a));
    OK(aixr_dlpack_export_versioned(h,AIXR_DL_PREFER_NO_COPY,&a2));
    assert(a->flags==DLPACK_FLAG_BITMASK_READ_ONLY&&a2->flags==DLPACK_FLAG_BITMASK_READ_ONLY);
    assert(a->dl_tensor.data==original&&a2->dl_tensor.data==original&&a->dl_tensor.byte_offset==8);
    assert(a->dl_tensor.shape!=old_shape&&a->dl_tensor.strides!=old_strides);
    assert(a->dl_tensor.shape[0]==2&&a->dl_tensor.shape[1]==3);
    assert(a->dl_tensor.strides[0]==3&&a->dl_tensor.strides[1]==-1);
    /* Actual independent foreign reader walks the retained signed-stride view. */
    const float expected[]={3,2,1,6,5,4};
    for(int i=0;i<2;i++)for(int j=0;j<3;j++) {
        const unsigned char *base=a->dl_tensor.data;
        int64_t offset=(int64_t)a->dl_tensor.byte_offset+4*(i*a->dl_tensor.strides[0]+j*a->dl_tensor.strides[1]);
        float v=0;memcpy(&v,base+offset,4);assert(v==expected[3*i+j]);
    }
    OK(aixr_dlpack_tensor_release(h));assert(calls==0);
    assert(aixr_dlpack_tensor_is_borrowed(h,&b)==AIXR_DL_HANDLE);
    OK(aixr_dlpack_release_versioned(&a));assert(calls==0);
    OK(aixr_dlpack_import_versioned(&a2,24,AIXR_DL_REQUIRE_NO_COPY,&h));
    assert(!a2&&calls==0);expect(h,expected,6);
    OK(aixr_dlpack_tensor_release(h));assert(calls==1);
    /* Writable tokens are copied in preferred mode and rejected in required mode. */
    p=versioned(&calls,0);p->flags=0;
    OK(aixr_dlpack_import_versioned(&p,24,AIXR_DL_PREFER_NO_COPY,&h));
    assert(!p&&calls==2);OK(aixr_dlpack_tensor_is_borrowed(h,&b));assert(!b);
    assert(aixr_dlpack_export_versioned(h,AIXR_DL_REQUIRE_NO_COPY,&a)==AIXR_DL_COPY_REQUIRED&&!a);
    OK(aixr_dlpack_export_versioned(h,AIXR_DL_PREFER_NO_COPY,&a));assert(a->flags==DLPACK_FLAG_BITMASK_IS_COPIED);
    OK(aixr_dlpack_release_versioned(&a));OK(aixr_dlpack_tensor_release(h));
    p=versioned(&calls,0);p->flags=0;h.token=123;
    assert(aixr_dlpack_import_versioned(&p,24,AIXR_DL_REQUIRE_NO_COPY,&h)==AIXR_DL_COPY_REQUIRED);
    assert(!p&&calls==3&&h.token==123);
    p=versioned(&calls,0);p->flags=DLPACK_FLAG_BITMASK_READ_ONLY|DLPACK_FLAG_BITMASK_IS_COPIED;
    assert(aixr_dlpack_import_versioned(&p,24,AIXR_DL_REQUIRE_NO_COPY,&h)==AIXR_DL_COPY_REQUIRED);
    assert(!p&&calls==4&&h.token==123);
    p=versioned(&calls,1);p->dl_tensor.byte_offset=0;
    assert(aixr_dlpack_import_versioned(&p,24,AIXR_DL_REQUIRE_NO_COPY,&h)==AIXR_DL_BOUNDS);
    assert(!p&&calls==5&&h.token==123);
    p=versioned(&calls,0);
    assert(aixr_dlpack_import_versioned(&p,24,99,&h)==AIXR_DL_DATA);
    assert(p&&calls==5&&h.token==123);OK(aixr_dlpack_release_versioned(&p));assert(calls==6);
    const int64_t big[]={INT64_MIN,INT64_MAX,INT64_C(9007199254740993),-INT64_C(9007199254740993)};
    p=typed(&calls,kDLInt,64,big,sizeof(big),1);
    OK(aixr_dlpack_import_versioned(&p,sizeof(big),AIXR_DL_REQUIRE_NO_COPY,&h));assert(calls==6&&!p);
    int64_t got[4]={0},rev[]={big[1],big[0],big[3],big[2]};size_t n=0;
    OK(aixr_dlpack_tensor_read_i64(h,got,4,&n));assert(n==4&&memcmp(got,rev,sizeof(rev))==0);
    OK(aixr_dlpack_tensor_release(h));assert(calls==7);
    const uint8_t invalid[]={0,1,2,0};
    p=typed(&calls,kDLBool,8,invalid,sizeof(invalid),0);h.token=123;
    assert(aixr_dlpack_import_versioned(&p,4,AIXR_DL_REQUIRE_NO_COPY,&h)==AIXR_DL_DATA);
    assert(!p&&calls==8&&h.token==123);
    puts("Read-only borrowed pointer identity, signed-stride foreign arithmetic, exact I64, ownership/alias and copy negotiation passed");
}
int main(void){
    assert(aixr_dlpack_abi_version()==UINT32_C(0x00010000));
    check_layout();copy_and_lifetime();malformed_and_version();typed_roundtrip();borrowed_negotiation();
    puts("Native DLPack C harness all assertions passed");
    return 0;
}
