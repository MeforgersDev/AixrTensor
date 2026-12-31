/* Optional actual ONNX Runtime 1.22.0 CPU reference for the exact Rust-authored
 * reductions_fixture model. Independent scalar expected values; no ONNX
 * Runtime dependency in the native importer. */
#include <onnxruntime_c_api.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static void check(const OrtApi *api, OrtStatus *status) {
    if (status) {
        fprintf(stderr, "ORT: %s\n", api->GetErrorMessage(status));
        api->ReleaseStatus(status); exit(1);
    }
}
static double lse(double a,double b,double c) {
    double m=fmax(a,fmax(b,c)); return m+log(exp(a-m)+exp(b-m)+exp(c-m));
}
int main(int argc,char **argv){
    if(argc!=3 || (strcmp(argv[2],"1")&&strcmp(argv[2],"11"))) return 2;
    int f64=!strcmp(argv[2],"11");
    ONNXTensorElementDataType dt=f64?ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    const OrtApiBase *base=OrtGetApiBase(); assert(base);
    const OrtApi *api=base->GetApi(ORT_API_VERSION); assert(api);
    if(strcmp(base->GetVersionString(),"1.22.0")){fprintf(stderr,"pinned ORT 1.22.0 required\n");return 2;}
    OrtEnv *env=NULL;OrtSessionOptions *options=NULL;OrtSession *session=NULL;OrtAllocator *alloc=NULL;
    check(api,api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"aixr_onnx_reduce",&env));
    check(api,api->CreateSessionOptions(&options));
    check(api,api->SetIntraOpNumThreads(options,1));
    check(api,api->SetInterOpNumThreads(options,1));
    check(api,api->SetSessionGraphOptimizationLevel(options,ORT_DISABLE_ALL));
    check(api,api->CreateSession(env,argv[1],options,&session));
    check(api,api->GetAllocatorWithDefaultOptions(&alloc));
    OrtValue *x=NULL;int64_t xshape[]={2,3};void *data=NULL;
    check(api,api->CreateTensorAsOrtValue(alloc,xshape,2,dt,&x));
    check(api,api->GetTensorMutableData(x,&data));
    const double input[]={1,-2,3,4,-5,6};
    for(size_t i=0;i<6;++i) { if(f64)((double*)data)[i]=input[i]; else ((float*)data)[i]=(float)input[i]; }
    enum{outputs=10};
    const char *in_names[]={"X"},*out_names[]={"S","M","Xmax","Xmin","L","N","C","Upper","Hi","Lo"};
    const OrtValue *in_values[]={x};OrtValue *out_values[outputs]={0};
    check(api,api->Run(session,NULL,in_names,in_values,1,out_names,outputs,out_values));
    const size_t ranks[outputs]={1,2,0,1,2,2,2,2,2,2};
    const int64_t shapes[outputs][2]={{2,0},{1,3},{0,0},{3,0},{2,1},{2,3},{2,3},{2,3},{2,3},{2,3}};
    const size_t counts[outputs]={2,3,1,3,2,6,6,6,6,6};
    const double expected[outputs][6]={
      {2,5},{2.5,-3.5,4.5},{6},{1,-5,3},{lse(1,-2,3),lse(4,-5,6)},
      {1,-2,3,4,-5,6},{1,-1,3,4,-1,4},{1,-2,3,4,-5,4},{2,2,3,4,2,6},{1,-2,2,2,-5,2}
    };
    size_t total=0;double max_error=0;
    for(size_t i=0;i<outputs;++i){
        OrtTensorTypeAndShapeInfo *info=NULL;size_t rank=0,count=0;ONNXTensorElementDataType actual;
        int64_t dims[2]={0};
        check(api,api->GetTensorTypeAndShape(out_values[i],&info));
        check(api,api->GetTensorElementType(info,&actual));
        check(api,api->GetDimensionsCount(info,&rank));assert(rank==ranks[i]&&actual==dt);
        if(rank)check(api,api->GetDimensions(info,dims,rank));
        for(size_t j=0;j<rank;++j)assert(dims[j]==shapes[i][j]);
        check(api,api->GetTensorShapeElementCount(info,&count));assert(count==counts[i]);
        api->ReleaseTensorTypeAndShapeInfo(info);
        check(api,api->GetTensorMutableData(out_values[i],&data));
        for(size_t j=0;j<count;++j){
            double got=f64?((double*)data)[j]:((float*)data)[j],ref=expected[i][j];
            double err=fabs(got-ref),tol=i==4?(f64?1e-12:1e-6):0;
            if(!isfinite(got)||err>tol){fprintf(stderr,"%s[%zu] %.15g != %.15g\n",out_names[i],j,got,ref);return 1;}
            max_error=fmax(max_error,err);++total;
        }
        api->ReleaseValue(out_values[i]);
    }
    printf("ORT 1.22.0 CPU PARITY PASS %s: %zu scalar outputs, max independent abs %.12g; exact Rust model, graph optimizations disabled\n",f64?"F64":"F32",total,max_error);
    api->ReleaseValue(x);api->ReleaseSession(session);api->ReleaseSessionOptions(options);api->ReleaseEnv(env);
    return 0;
}
