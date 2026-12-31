/* Exact native-generated ONNX fixture, actual ORT CPU independent oracle. */
#include <onnxruntime_c_api.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void check(const OrtApi *api, OrtStatus *s) {
    if(s){fprintf(stderr,"ORT: %s\n",api->GetErrorMessage(s));api->ReleaseStatus(s);exit(1);}
}
static void set(const OrtApi *api,OrtValue *v,int f64,const double *values,size_t n){
    void *data=NULL;check(api,api->GetTensorMutableData(v,&data));
    for(size_t i=0;i<n;i++){if(f64)((double*)data)[i]=values[i];else ((float*)data)[i]=(float)values[i];}
}
int main(int argc,char **argv){
    if(argc!=3||(strcmp(argv[2],"1")&&strcmp(argv[2],"11")))return 2;
    int f64=!strcmp(argv[2],"11");
    ONNXTensorElementDataType dt=f64?ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    const OrtApiBase *base=OrtGetApiBase();assert(base);
    if(strcmp(base->GetVersionString(),"1.22.0"))return 2;
    const OrtApi *api=base->GetApi(ORT_API_VERSION);assert(api);
    OrtEnv *env=NULL;OrtSessionOptions *opt=NULL;OrtSession *session=NULL;OrtAllocator *alloc=NULL;
    check(api,api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"aixr-expanded",&env));
    check(api,api->CreateSessionOptions(&opt));
    check(api,api->SetIntraOpNumThreads(opt,1));check(api,api->SetInterOpNumThreads(opt,1));
    check(api,api->SetSessionGraphOptimizationLevel(opt,ORT_DISABLE_ALL));
    check(api,api->CreateSession(env,argv[1],opt,&session));
    check(api,api->GetAllocatorWithDefaultOptions(&alloc));
    OrtValue *x=NULL,*lo=NULL,*hi=NULL;int64_t shape[]={2,3};
    check(api,api->CreateTensorAsOrtValue(alloc,shape,2,dt,&x));
    check(api,api->CreateTensorAsOrtValue(alloc,NULL,0,dt,&lo));
    check(api,api->CreateTensorAsOrtValue(alloc,NULL,0,dt,&hi));
    const double values[]={1,-2,3,4,-5,6},rows[]={-1,5},cols[]={2,-3,4};
    set(api,x,f64,values,6);
    const char *in_names[]={"X","lo","hi"};
    const OrtValue *inputs[]={x,lo,hi};
    const char *out_names[]={"Maximum","Minimum","UnaryMaximum","UnaryMinimum","DynamicClip","DynamicLower","DynamicUpper"};
    const double cases[][2]={{-1,4},{5,-1},{-2,-2}};
    size_t total=0;
    for(size_t c=0;c<3;c++){
        double low=cases[c][0],high=cases[c][1];
        set(api,lo,f64,&low,1);set(api,hi,f64,&high,1);
        OrtValue *out[7]={0};
        check(api,api->Run(session,NULL,in_names,inputs,3,out_names,7,out));
        for(size_t j=0;j<7;j++){
            OrtTensorTypeAndShapeInfo *info=NULL;size_t rank=0,n=0;ONNXTensorElementDataType actual;
            int64_t dims[2]={0};
            check(api,api->GetTensorTypeAndShape(out[j],&info));
            check(api,api->GetTensorElementType(info,&actual));assert(actual==dt);
            check(api,api->GetDimensionsCount(info,&rank));assert(rank==2);
            check(api,api->GetDimensions(info,dims,2));assert(dims[0]==2&&dims[1]==3);
            check(api,api->GetTensorShapeElementCount(info,&n));assert(n==6);
            api->ReleaseTensorTypeAndShapeInfo(info);
            void *data=NULL;check(api,api->GetTensorMutableData(out[j],&data));
            for(size_t i=0;i<6;i++){
                double v=values[i],ref=0;
                switch(j){
                   case 0:ref=fmax(fmax(fmax(v,cols[i%3]),rows[i/3]),0);break;
                   case 1:ref=fmin(fmin(fmin(v,rows[i/3]),cols[i%3]),0);break;
                   case 2:case 3:ref=v;break;
                   case 4:ref=fmin(fmax(v,low),high);break;
                   case 5:ref=fmax(v,low);break;
                   case 6:ref=fmin(v,high);break;
                }
                double got=f64?((double*)data)[i]:((float*)data)[i];
                if(got!=ref){fprintf(stderr,"case %zu %s[%zu] %.9g != %.9g\n",c,out_names[j],i,got,ref);return 1;}
                ++total;
            }
            api->ReleaseValue(out[j]);
        }
    }
    printf("ORT 1.22.0 CPU expanded PARITY PASS %s: %zu exact scalar outputs, dynamic reversed/equal bounds, graph optimizations disabled\n",f64?"F64":"F32",total);
    api->ReleaseValue(x);api->ReleaseValue(lo);api->ReleaseValue(hi);api->ReleaseSession(session);api->ReleaseSessionOptions(opt);api->ReleaseEnv(env);
    return 0;
}
