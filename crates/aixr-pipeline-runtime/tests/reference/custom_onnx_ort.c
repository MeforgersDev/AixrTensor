/* Independent C custom operator with official ORT API; identical model bytes
   to Aixr caller-registered custom graph. Bounded test fixture only. */
#include <onnxruntime_c_api.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
static void checked(const OrtApi *a, OrtStatus *s){if(s){fprintf(stderr,"%s\n",a->GetErrorMessage(s));a->ReleaseStatus(s);exit(1);}}
static const char *name(const OrtCustomOp *o){(void)o;return "SquarePlusInput";}
static const char *ep(const OrtCustomOp *o){(void)o;return NULL;}
static size_t one(const OrtCustomOp *o){(void)o;return 1;}
static ONNXTensorElementDataType type(const OrtCustomOp *o,size_t i){(void)o;(void)i;return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;}
static OrtCustomOpInputOutputCharacteristic required(const OrtCustomOp *o,size_t i){(void)o;(void)i;return INPUT_OUTPUT_REQUIRED;}
static OrtMemType mem(const OrtCustomOp *o,size_t i){(void)o;(void)i;return OrtMemTypeDefault;}
static int version(const OrtCustomOp *o){(void)o;return 1;}
static void *create(const OrtCustomOp *o,const OrtApi *a,const OrtKernelInfo *i){(void)o;(void)i;return (void*)a;}
static void destroy(void *k){(void)k;}
static void compute(void *k,OrtKernelContext *ctx){
    const OrtApi *a=k;const OrtValue *x=NULL;OrtValue *y=NULL;
    OrtTensorTypeAndShapeInfo *info=NULL;size_t rank=0,n=0;int64_t dims[1];float *in=NULL,*out=NULL;
    checked(a,a->KernelContext_GetInput(ctx,0,&x));checked(a,a->GetTensorTypeAndShape(x,&info));
    checked(a,a->GetDimensionsCount(info,&rank));assert(rank==1);
    checked(a,a->GetDimensions(info,dims,1));checked(a,a->GetTensorShapeElementCount(info,&n));a->ReleaseTensorTypeAndShapeInfo(info);
    assert(n>0&&n<=1024);
    checked(a,a->KernelContext_GetOutput(ctx,0,dims,1,&y));
    checked(a,a->GetTensorMutableData((OrtValue*)x,(void**)&in));checked(a,a->GetTensorMutableData(y,(void**)&out));
    for(size_t j=0;j<n;j++){float square=in[j]*in[j];out[j]=square+in[j];}
}
int main(int argc,char **argv){
    if(argc!=4)return 2;
    const OrtApi *a=OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv *env=NULL;OrtSessionOptions *opts=NULL;OrtSession *s=NULL;OrtCustomOpDomain *domain=NULL;OrtAllocator *alloc=NULL;
    OrtCustomOp op={0};op.version=ORT_API_VERSION;op.CreateKernel=create;op.GetName=name;op.GetExecutionProviderType=ep;
    op.GetInputType=type;op.GetInputTypeCount=one;op.GetOutputType=type;op.GetOutputTypeCount=one;
    op.KernelCompute=compute;op.KernelDestroy=destroy;op.GetInputCharacteristic=required;op.GetOutputCharacteristic=required;
    op.GetInputMemoryType=mem;op.GetStartVersion=version;op.GetEndVersion=version;
    checked(a,a->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"custom",&env));checked(a,a->CreateSessionOptions(&opts));
    checked(a,a->SetIntraOpNumThreads(opts,1));checked(a,a->CreateCustomOpDomain("trusted.customer",&domain));
    checked(a,a->CustomOpDomain_Add(domain,&op));checked(a,a->AddCustomOpDomain(opts,domain));
    checked(a,a->CreateSession(env,argv[1],opts,&s));checked(a,a->GetAllocatorWithDefaultOptions(&alloc));
    long n=strtol(argv[2],NULL,10);assert(n>0&&n<=1024);int64_t dims[]={n};
    OrtValue *x=NULL,*y=NULL;float *data=NULL;
    checked(a,a->CreateTensorAsOrtValue(alloc,dims,1,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&x));
    checked(a,a->GetTensorMutableData(x,(void**)&data));for(long j=0;j<n;j++)data[j]=(float)((j%31)-15)*0.25f;
    const char *inputs[]={"X"},*outputs[]={"Y"};const OrtValue *values[]={x};
    checked(a,a->Run(s,NULL,inputs,values,1,outputs,1,&y));checked(a,a->GetTensorMutableData(y,(void**)&data));
    FILE *f=fopen(argv[3],"wb");assert(f);assert(fwrite(data,sizeof(float),(size_t)n,f)==(size_t)n);assert(fclose(f)==0);
    a->ReleaseValue(x);a->ReleaseValue(y);a->ReleaseSession(s);a->ReleaseSessionOptions(opts);a->ReleaseCustomOpDomain(domain);a->ReleaseEnv(env);
}
