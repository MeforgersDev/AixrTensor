/* Optional ONNX Runtime v1.22.0 comparison of the reuse fixture's values.
 * It does not measure ORT memory or claim matching allocator behavior. */
#include <onnxruntime_c_api.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {uint8_t data[4096];size_t len;} Msg;
static void byte(Msg *m,uint8_t x){assert(m->len<sizeof m->data);m->data[m->len++]=x;}
static void var(Msg *m,uint64_t x){while(x>=128){byte(m,(uint8_t)(x|128));x>>=7;}byte(m,(uint8_t)x);}
static void intfield(Msg *m,unsigned k,uint64_t x){var(m,(uint64_t)k<<3);var(m,x);}
static void bytes(Msg *m,unsigned k,const void *b,size_t n){var(m,((uint64_t)k<<3)|2);var(m,n);assert(n<=sizeof m->data-m->len);memcpy(m->data+m->len,b,n);m->len+=n;}
static void text(Msg *m,unsigned k,const char *s){bytes(m,k,s,strlen(s));}
static void sub(Msg *m,unsigned k,Msg v){bytes(m,k,v.data,v.len);}
static Msg node(const char *op,const char *a,const char *b,const char *out){
    Msg m={0};text(&m,1,a);if(b)text(&m,1,b);text(&m,2,out);text(&m,4,op);return m;
}
static Msg info(const char *id,const int64_t *dims,size_t rank){
    Msg v={0},t={0},st={0},shape={0};
    for(size_t i=0;i<rank;i++){Msg dim={0};intfield(&dim,1,dims[i]);sub(&shape,1,dim);}
    intfield(&st,1,1);sub(&st,2,shape);sub(&t,1,st);text(&v,1,id);sub(&v,2,t);return v;
}
static Msg shape_constant(const char *id,const int64_t *dims,size_t rank){
    Msg m={0};intfield(&m,1,rank);intfield(&m,2,7);text(&m,8,id);
    for(size_t i=0;i<rank;i++)intfield(&m,7,dims[i]);return m;
}
static Msg model(void){
    Msg m={0},g={0},opset={0};
    int64_t a[]={2,3},b[]={3,2},bias[]={2},v[]={4},f[]={2,2};
    sub(&g,1,node("MatMul","A","B","P"));sub(&g,1,node("Add","P","bias","S"));sub(&g,1,node("Relu","S",NULL,"Y"));
    sub(&g,1,node("Reshape","Y","shape_v","V"));sub(&g,1,node("Neg","V",NULL,"N"));sub(&g,1,node("Abs","N",NULL,"R"));sub(&g,1,node("Reshape","R","shape_f","F"));
    text(&g,2,"arena_reference");sub(&g,5,shape_constant("shape_v",v,1));sub(&g,5,shape_constant("shape_f",f,2));
    sub(&g,11,info("A",a,2));sub(&g,11,info("B",b,2));sub(&g,11,info("bias",bias,1));sub(&g,12,info("V",v,1));sub(&g,12,info("F",f,2));
    intfield(&m,1,7);intfield(&opset,2,13);sub(&m,8,opset);sub(&m,7,g);return m;
}
static void ok(const OrtApi *a,OrtStatus *s){if(s){fprintf(stderr,"%s\n",a->GetErrorMessage(s));a->ReleaseStatus(s);abort();}}
int main(void){
    const OrtApiBase *base=OrtGetApiBase();const OrtApi *api=base->GetApi(ORT_API_VERSION);assert(api);
    OrtEnv *env=NULL;OrtSessionOptions *opts=NULL;OrtSession *session=NULL;OrtAllocator *alloc=NULL;
    ok(api,api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"arena_reference",&env));
    ok(api,api->CreateSessionOptions(&opts));ok(api,api->SetIntraOpNumThreads(opts,1));ok(api,api->SetInterOpNumThreads(opts,1));
    ok(api,api->SetSessionGraphOptimizationLevel(opts,ORT_DISABLE_ALL));Msg m=model();ok(api,api->CreateSessionFromArray(env,m.data,m.len,opts,&session));ok(api,api->GetAllocatorWithDefaultOptions(&alloc));
    int64_t dims0[]={2,3},dims1[]={3,2},dims2[]={2};
    const int64_t *dims[]={dims0,dims1,dims2};size_t ranks[]={2,2,1};size_t counts[]={6,6,2};
    const float a[]={1,2,3,-1,0,2},b[]={2,-1,0,3,-2,1},bias[]={5,-4};const float *data[]={a,b,bias};
    OrtValue *in[3]={0},*out[2]={0};const char *ins[]={"A","B","bias"},*outs[]={"V","F"};
    for(size_t i=0;i<3;i++){void *ptr=NULL;ok(api,api->CreateTensorAsOrtValue(alloc,dims[i],ranks[i],ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&in[i]));ok(api,api->GetTensorMutableData(in[i],&ptr));memcpy(ptr,data[i],counts[i]*sizeof(float));}
    const OrtValue *vals[]={in[0],in[1],in[2]};const float expected[]={1,4,0,0};
    for(size_t run=0;run<2;run++){
        ok(api,api->Run(session,NULL,ins,vals,3,outs,2,out));
        for(size_t i=0;i<2;i++){void *ptr=NULL;OrtTensorTypeAndShapeInfo *info=NULL;size_t count=0;ok(api,api->GetTensorTypeAndShape(out[i],&info));ok(api,api->GetTensorShapeElementCount(info,&count));assert(count==4);ok(api,api->GetTensorMutableData(out[i],&ptr));for(size_t j=0;j<4;j++)assert(((float*)ptr)[j]==expected[j]);api->ReleaseTensorTypeAndShapeInfo(info);api->ReleaseValue(out[i]);out[i]=NULL;}
    }
    printf("ORT %s two runs V=[1,4,0,0] F=[1,4,0,0] PASS\n",base->GetVersionString());
    for(size_t i=0;i<3;i++)api->ReleaseValue(in[i]);api->ReleaseSession(session);api->ReleaseSessionOptions(opts);api->ReleaseEnv(env);
}
