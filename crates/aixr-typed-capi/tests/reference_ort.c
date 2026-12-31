/* Independent native ORT typed array round-trip against Aixr typed ABI.
 * No inference/operator semantics are asserted by this storage fixture. */
#include "aixr_typed.h"
#include <onnxruntime_c_api.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const OrtApi *api;
static void check(OrtStatus *s){
    if(s){fprintf(stderr,"%s\n",api->GetErrorMessage(s));api->ReleaseStatus(s);exit(1);}
}
static void compare(aixr_typed_context c, OrtMemoryInfo *m, uint32_t dtype,
    ONNXTensorElementDataType ort_type, void *data, size_t bytes){
    const size_t shape[]={2,2};
    const int64_t ort_shape[]={2,2};
    OrtValue *value=NULL; void *ptr=NULL;
    OrtTensorTypeAndShapeInfo *info=NULL;
    ONNXTensorElementDataType actual;
    check(api->CreateTensorWithDataAsOrtValue(m,data,bytes,ort_shape,2,ort_type,&value));
    check(api->GetTensorTypeAndShape(value,&info));
    check(api->GetTensorElementType(info,&actual)); assert(actual==ort_type);
    check(api->GetTensorMutableData(value,&ptr));
    assert(memcmp(ptr,data,bytes)==0);
    aixr_typed_tensor t={0};
    assert(aixr_typed_create(c,dtype,shape,2,data,bytes,&t)==AIXR_TYPED_OK);
    union {int64_t i[4];double f[4];unsigned char raw[32];} copy;
    size_t required=0;
    assert(aixr_typed_read(c,t,dtype,copy.raw,bytes,&required)==AIXR_TYPED_OK);
    assert(required==bytes&&memcmp(copy.raw,ptr,bytes)==0);
    assert(aixr_typed_release(c,t)==AIXR_TYPED_OK);
    api->ReleaseTensorTypeAndShapeInfo(info);
    api->ReleaseValue(value);
}
int main(void){
    api=OrtGetApiBase()->GetApi(ORT_API_VERSION);
    assert(api);
    OrtMemoryInfo *m=NULL;
    check(api->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&m));
    aixr_typed_context c;
    assert(aixr_typed_context_create(1024,&c)==AIXR_TYPED_OK);
    int64_t i64s[]={INT64_C(9007199254740993),INT64_MIN,INT64_MAX,-1};
    int32_t i32s[]={INT32_MIN,INT32_MAX,-17,0};
    uint8_t u8s[]={0,255,42,1}, bools[]={0,1,0,1};
    float f32s[]={-0.0f,1.25f,-13.5f,16777216.0f};
    double f64s[]={-0.0,0.125,9007199254740992.0,-1.5};
    compare(c,m,AIXR_TYPED_I64,ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,i64s,sizeof i64s);
    compare(c,m,AIXR_TYPED_I32,ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,i32s,sizeof i32s);
    compare(c,m,AIXR_TYPED_U8,ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,u8s,sizeof u8s);
    compare(c,m,AIXR_TYPED_BOOL,ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,bools,sizeof bools);
    compare(c,m,AIXR_TYPED_F32,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,f32s,sizeof f32s);
    compare(c,m,AIXR_TYPED_F64,ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE,f64s,sizeof f64s);
    assert(aixr_typed_context_release(c)==AIXR_TYPED_OK);
    api->ReleaseMemoryInfo(m);
    puts("ORT native tensor ABI: 6 dtypes, 24 elements matched byte-for-byte including int64 > 2^53");
}
