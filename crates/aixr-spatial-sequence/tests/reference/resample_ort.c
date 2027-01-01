/* Actual official pinned ORT CPU reference. Model and exact native fixture
 * are independently serialized by the Rust conformance test. */
#include <onnxruntime_c_api.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
static void check(const OrtApi *api,OrtStatus *status){
    if(status){fprintf(stderr,"ORT: %s\n",api->GetErrorMessage(status));api->ReleaseStatus(status);exit(1);}
}
int main(int argc,char **argv){
    if(argc!=3)return 2;
    const OrtApiBase *base=OrtGetApiBase();assert(base);
    if(strcmp(base->GetVersionString(),"1.22.0"))return 2;
    const OrtApi *api=base->GetApi(ORT_API_VERSION);assert(api);
    FILE *fixture=fopen(argv[2],"rb");assert(fixture);
    uint64_t header[4];assert(fread(header,sizeof(uint64_t),4,fixture)==4);
    assert(header[0]<=1&&header[1]>=1&&header[1]<=16&&header[2]>=1&&header[2]<=16&&header[3]<=1);
    int grid=(int)header[0];size_t count=4*(size_t)header[1]*(size_t)header[2];
    int wide=(int)header[3];size_t width=wide?8:4;
    ONNXTensorElementDataType dtype_expected=wide?ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    unsigned char input[48*8],coordinates[1024*8],expected[1024*8];
    assert(count<=1024&&fread(input,width,48,fixture)==48);
    if(grid)assert(fread(coordinates,width,count,fixture)==count);
    assert(fread(expected,width,count,fixture)==count&&fgetc(fixture)==EOF);fclose(fixture);
    OrtEnv *env=NULL;OrtSessionOptions *options=NULL;OrtSession *session=NULL;OrtAllocator *alloc=NULL;
    check(api,api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"aixr_resample",&env));
    check(api,api->CreateSessionOptions(&options));
    check(api,api->SetIntraOpNumThreads(options,1));check(api,api->SetInterOpNumThreads(options,1));
    check(api,api->SetSessionGraphOptimizationLevel(options,ORT_DISABLE_ALL));
    OrtStatus *create=api->CreateSession(env,argv[1],options,&session);
    if(create && wide && grid && strstr(api->GetErrorMessage(create),"Could not find an implementation")){
        fprintf(stderr,"NOT_RUN_UNSUPPORTED_F64: %s\n",api->GetErrorMessage(create));
        api->ReleaseStatus(create);api->ReleaseSessionOptions(options);api->ReleaseEnv(env);return 77;
    }
    check(api,create);check(api,api->GetAllocatorWithDefaultOptions(&alloc));
    OrtValue *x=NULL,*g=NULL,*y=NULL;void *data=NULL;
    int64_t xshape[4]={2,2,3,4},gshape[4]={2,(int64_t)header[1],(int64_t)header[2],2},yshape[4]={2,2,(int64_t)header[1],(int64_t)header[2]};
    check(api,api->CreateTensorAsOrtValue(alloc,xshape,4,dtype_expected,&x));
    check(api,api->GetTensorMutableData(x,&data));memcpy(data,input,48*width);
    if(grid){check(api,api->CreateTensorAsOrtValue(alloc,gshape,4,dtype_expected,&g));
        check(api,api->GetTensorMutableData(g,&data));memcpy(data,coordinates,count*width);}
    const char *ins[2]={"X","G"},*outs[1]={"Y"};const OrtValue *values[2]={x,g};OrtValue *output[1]={NULL};
    check(api,api->Run(session,NULL,ins,values,grid?2:1,outs,1,output));y=output[0];
    OrtTensorTypeAndShapeInfo *info=NULL;size_t rank=0,actual_count=0;ONNXTensorElementDataType dtype;int64_t dims[4];
    check(api,api->GetTensorTypeAndShape(y,&info));check(api,api->GetDimensionsCount(info,&rank));assert(rank==4);
    check(api,api->GetDimensions(info,dims,4));assert(memcmp(dims,yshape,sizeof(dims))==0);
    check(api,api->GetTensorShapeElementCount(info,&actual_count));assert(actual_count==count);
    check(api,api->GetTensorElementType(info,&dtype));assert(dtype==dtype_expected);
    check(api,api->GetTensorMutableData(y,&data));double max_error=0;
    for(size_t i=0;i<count;i++){
        double actual,reference;
        if(wide){memcpy(&actual,(unsigned char*)data+i*width,width);memcpy(&reference,expected+i*width,width);}
        else{float a,b;memcpy(&a,(unsigned char*)data+i*width,width);memcpy(&b,expected+i*width,width);actual=a;reference=b;}
        double error=fabs(actual-reference),tol=wide?1e-11:5e-6;
        if(!isfinite(actual)||error>tol){fprintf(stderr,"resample mismatch %zu: %.12g vs %.12g (%.12g)\n",i,actual,reference,error);return 1;}
        max_error=fmax(max_error,error);
    }
    printf("%zu %.12g\n",count,max_error);
    api->ReleaseTensorTypeAndShapeInfo(info);api->ReleaseValue(y);if(g)api->ReleaseValue(g);api->ReleaseValue(x);
    api->ReleaseSession(session);api->ReleaseSessionOptions(options);api->ReleaseEnv(env);return 0;
}
