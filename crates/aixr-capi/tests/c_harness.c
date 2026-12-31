/* Independent native C caller: compile with a C compiler and link the Rust ABI. */
#include "aixr.h"
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>

static void check(aixr_status_t status, const char *expr, int line) {
    if (status != AIXR_OK) {
        size_t n=0;
        char msg[512]={0};
        aixr_last_error_message(NULL,0,&n);
        if(n<=sizeof(msg)) aixr_last_error_message(msg,sizeof(msg),&n);
        fprintf(stderr,"line %d %s -> %s (%d): %s\n",line,expr,aixr_status_name(status),status,msg);
        abort();
    }
}
#define OK(expr) check((expr),#expr,__LINE__)
static void expect_f32(aixr_context_t c,aixr_tensor_t t,const float *expected,size_t n) {
    size_t needed=0;
    OK(aixr_tensor_read_f32(c,t,NULL,0,&needed)); assert(needed==n);
    float out[32]={0}; assert(n<=32);
    OK(aixr_tensor_read_f32(c,t,out,32,&needed));
    for(size_t i=0;i<n;++i) assert(fabsf(out[i]-expected[i])<=1e-5f);
}
static void arithmetic_and_views(void) {
    aixr_context_t c=0; OK(aixr_context_create(NULL,&c)); assert(c!=0);
    size_t shape[2]={2,2}; float av[4]={1,2,3,4},bv[4]={5,6,7,8};
    aixr_tensor_t a=0,b=0,add=0,mat=0,tr=0,view=0,alias=0,cast=0,sum=0,softmax=0;
    OK(aixr_tensor_create_f32(c,av,4,shape,2,&a));
    OK(aixr_tensor_create_f32(c,bv,4,shape,2,&b));
    av[0]=99; /* creation owns a copy */
    expect_f32(c,a,(float[]){1,2,3,4},4);
    OK(aixr_tensor_add(c,a,b,&add));expect_f32(c,add,(float[]){6,8,10,12},4);
    OK(aixr_tensor_matmul(c,a,b,&mat));expect_f32(c,mat,(float[]){19,22,43,50},4);
    printf("AixrTensor C add=[6,8,10,12] matmul=[19,22,43,50]\n");
    OK(aixr_tensor_transpose(c,a,0,1,&tr));expect_f32(c,tr,(float[]){1,3,2,4},4);
    uint8_t shared=0;OK(aixr_tensor_shares_storage(c,a,tr,&shared));assert(shared==1);
    aixr_tensor_info_t info={0};OK(aixr_tensor_info(c,tr,&info));
    assert(info.dtype==AIXR_DTYPE_F32&&info.rank==2&&info.storage_bytes==16&&info.logical_bytes==16&&!info.contiguous);
    size_t dims[2]={0},n=0;OK(aixr_tensor_shape(c,tr,dims,2,&n));assert(n==2&&dims[0]==2&&dims[1]==2);
    OK(aixr_tensor_strides(c,tr,dims,2,&n));assert(dims[0]==1&&dims[1]==2);
    OK(aixr_tensor_slice(c,tr,1,1,2,1,&view));expect_f32(c,view,(float[]){3,4},2);
    OK(aixr_tensor_retain(c,view,&alias));assert(alias!=view);
    OK(aixr_tensor_release(c,a));OK(aixr_tensor_release(c,tr));OK(aixr_tensor_release(c,view));
    assert(aixr_tensor_release(c,a)==AIXR_HANDLE_ERROR);
    expect_f32(c,alias,(float[]){3,4},2);
    double val=0;OK(aixr_tensor_get_f64(c,alias,(size_t[]){1,0},2,&val));assert(val==4.);
    OK(aixr_tensor_cast(c,mat,AIXR_DTYPE_F64,&cast));
    double out[4]={0};OK(aixr_tensor_read_f64(c,cast,out,4,&n));assert(out[0]==19.&&out[3]==50.);
    OK(aixr_tensor_sum(c,b,(size_t[]){1},1,0,&sum));expect_f32(c,sum,(float[]){11,15},2);
    OK(aixr_tensor_softmax(c,b,1,&softmax));
    float probs[4]={0};OK(aixr_tensor_read_f32(c,softmax,probs,4,&n));
    assert(fabsf(probs[0]+probs[1]-1.f)<1e-6f&&fabsf(probs[2]+probs[3]-1.f)<1e-6f);
    aixr_context_stats_t stats={0};OK(aixr_context_stats(c,&stats));assert(stats.live_handles==7);
    OK(aixr_context_destroy(c));
    assert(aixr_tensor_info(c,b,&info)==AIXR_HANDLE_ERROR);
    assert(aixr_context_destroy(c)==AIXR_HANDLE_ERROR);
}
static void scalar_empty_and_malformed(void) {
    aixr_context_t c=0,other=0;OK(aixr_context_create(NULL,&c));OK(aixr_context_create(NULL,&other));
    aixr_tensor_t scalar=0,empty=0,res=0,keep=1234567;
    double x=3.;OK(aixr_tensor_create_f64(c,&x,1,NULL,0,&scalar));
    OK(aixr_tensor_get_f64(c,scalar,NULL,0,&x));assert(x==3.);
    size_t zero[2]={0,9};OK(aixr_tensor_create_f32(c,NULL,0,zero,2,&empty));
    size_t n=1;OK(aixr_tensor_read_f32(c,empty,NULL,0,&n));assert(n==0);
    assert(aixr_tensor_read_f32(c,scalar,NULL,0,&n)==AIXR_DTYPE_ERROR);
    assert(aixr_tensor_info(other,scalar,NULL)==AIXR_NULL_POINTER);
    aixr_tensor_info_t info={0};assert(aixr_tensor_info(other,scalar,&info)==AIXR_HANDLE_ERROR);
    assert(aixr_tensor_info(c,0,&info)==AIXR_HANDLE_ERROR);
    assert(aixr_tensor_info(c,UINT64_MAX,&info)==AIXR_HANDLE_ERROR);
    assert(aixr_tensor_create_f32(c,NULL,1,NULL,0,&keep)==AIXR_NULL_POINTER&&keep==1234567);
    assert(aixr_tensor_create_f32(c,(float[]){1},1,NULL,1,&keep)==AIXR_NULL_POINTER);
    assert(aixr_tensor_create_f32(c,(float[]){1},1,(size_t[]){2},1,&keep)==AIXR_SHAPE_ERROR);
    assert(aixr_tensor_create_f32(c,NULL,0,NULL,65,&keep)==AIXR_SHAPE_ERROR);
    assert(aixr_tensor_create_f32(c,NULL,0,(size_t[]){SIZE_MAX,2},2,&keep)==AIXR_OVERFLOW);
    assert(aixr_tensor_full(c,NULL,0,999,1.,&keep)==AIXR_DTYPE_ERROR);
    assert(aixr_tensor_info(c,scalar,NULL)==AIXR_NULL_POINTER);
    assert(aixr_tensor_get_f64(c,scalar,(size_t[]){0},1,&x)==AIXR_SHAPE_ERROR);
    _Alignas(float) unsigned char raw[8]={0};
    const float *bad=(const float*)(raw+1);
    assert(aixr_tensor_create_f32(c,bad,1,NULL,0,&keep)==AIXR_INVALID_ARGUMENT);
    OK(aixr_tensor_full(c,(size_t[]){3},1,AIXR_DTYPE_F32,2.,&res));
    assert(aixr_tensor_get_f64(c,res,(size_t[]){3},1,&x)==AIXR_BOUNDS_ERROR);
    float untouched[2]={-9,-9};n=0;
    assert(aixr_tensor_read_f32(c,res,untouched,2,&n)==AIXR_BUFFER_TOO_SMALL);
    assert(n==3&&untouched[0]==-9&&untouched[1]==-9);
    size_t needed=0;OK(aixr_last_error_message(NULL,0,&needed));assert(needed>1);
    assert(aixr_last_error_code()==AIXR_BUFFER_TOO_SMALL);
    char err[128]={0};OK(aixr_last_error_message(err,sizeof(err),&needed));assert(strstr(err,"capacity"));
    assert(aixr_last_error_code()==AIXR_BUFFER_TOO_SMALL);
    OK(aixr_tensor_release(c,res));assert(aixr_last_error_code()==AIXR_OK);
    OK(aixr_context_destroy(c));OK(aixr_context_destroy(other));
}
static void quotas(void) {
    aixr_context_config_t cfg;OK(aixr_context_config_default(&cfg));
    assert(cfg.struct_size==sizeof(cfg));cfg.max_live_handles=4;cfg.max_tensor_elements=32;
    cfg.max_total_logical_bytes=128;cfg.max_matmul_scalar_work=8;
    aixr_context_t c=0;OK(aixr_context_create(&cfg,&c));
    aixr_tensor_t a=0,b=0,o=77;size_t shape[2]={2,2};
    OK(aixr_tensor_full(c,shape,2,AIXR_DTYPE_F32,1.,&a));
    OK(aixr_tensor_full(c,shape,2,AIXR_DTYPE_F32,2.,&b));
    assert(aixr_tensor_matmul(c,a,b,&o)==AIXR_LIMIT&&o==77);
    assert(aixr_tensor_broadcast_to(c,a,(size_t[]){100,2,2},3,&o)==AIXR_LIMIT);
    OK(aixr_tensor_add(c,a,b,&o));aixr_tensor_t alias=0;OK(aixr_tensor_retain(c,a,&alias));
    assert(aixr_tensor_retain(c,a,&o)==AIXR_LIMIT);
    aixr_context_stats_t stats={0};OK(aixr_context_stats(c,&stats));assert(stats.live_handles==4&&stats.charged_logical_bytes==64);
    OK(aixr_tensor_release(c,alias));OK(aixr_context_destroy(c));
    cfg.struct_size=sizeof(cfg)-1;assert(aixr_context_create(&cfg,&c)==AIXR_ABI_MISMATCH);
}
static void *thread_test(void *arg) {
    (void)arg; aixr_context_t c=0;OK(aixr_context_create(NULL,&c));
    aixr_tensor_t t=0;assert(aixr_tensor_create_f32(c,NULL,1,NULL,0,&t)==AIXR_NULL_POINTER);
    assert(aixr_last_error_code()==AIXR_NULL_POINTER);
    OK(aixr_context_destroy(c));return NULL;
}
int main(void) {
    assert(aixr_abi_version()==AIXR_ABI_VERSION);
    arithmetic_and_views();scalar_empty_and_malformed();quotas();
    pthread_t threads[8];for(size_t i=0;i<8;++i) assert(pthread_create(&threads[i],NULL,thread_test,NULL)==0);
    for(size_t i=0;i<8;++i) assert(pthread_join(threads[i],NULL)==0);
    assert(aixr_last_error_code()==AIXR_ABI_MISMATCH); /* last calling-thread error preserved */
    puts("Native C harness: all ownership, math, view, limits, null/stale handle and TLS assertions passed");
    return 0;
}
