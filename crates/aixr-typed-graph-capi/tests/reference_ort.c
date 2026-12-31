/* Optional native ONNX Runtime C comparison. The small model is authored here
 * using the ONNX wire format, not fetched or created by an external framework. */
#include "reference_values.h"
#include <onnxruntime_c_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct msg {uint8_t bytes[2048];size_t n;};
static void push(struct msg *m,uint8_t byte){assert(m->n<sizeof(m->bytes));m->bytes[m->n++]=byte;}
static void varint(struct msg *m,uint64_t v){
    while(v>=128){push(m,(uint8_t)((v&127)|128));v>>=7;}push(m,(uint8_t)v);
}
static void field_var(struct msg *m,unsigned field,uint64_t value){varint(m,(uint64_t)field<<3);varint(m,value);}
static void field_bytes(struct msg *m,unsigned field,const void *p,size_t n){
    varint(m,((uint64_t)field<<3)|2);varint(m,n);assert(n<=sizeof(m->bytes)-m->n);
    memcpy(m->bytes+m->n,p,n);m->n+=n;
}
static void text(struct msg *m,unsigned field,const char *s){field_bytes(m,field,s,strlen(s));}
static void sub(struct msg *m,unsigned field,const struct msg *value){field_bytes(m,field,value->bytes,value->n);}
static struct msg node(const char *op,const char *out){
    struct msg n={0};text(&n,1,"A");text(&n,1,"B");text(&n,2,out);text(&n,4,op);return n;
}
static struct msg value_info(const char *name,unsigned dtype){
    struct msg v={0},type={0},tensor={0},shape={0},dim={0};
    field_var(&dim,1,2);sub(&shape,1,&dim);sub(&shape,1,&dim);
    field_var(&tensor,1,dtype);sub(&tensor,2,&shape);sub(&type,1,&tensor);
    text(&v,1,name);sub(&v,2,&type);return v;
}
static struct msg model(void){
    struct msg g={0},m={0},opset={0};
    struct msg add=node("Add","S"),gt=node("Greater","G");
    struct msg a=value_info("A",7),b=value_info("B",7),s=value_info("S",7),p=value_info("G",9);
    sub(&g,1,&add);sub(&g,1,&gt);text(&g,2,"aixr_typed_graph_reference");
    sub(&g,11,&a);sub(&g,11,&b);sub(&g,12,&s);sub(&g,12,&p);
    field_var(&opset,2,13);field_var(&m,1,9);sub(&m,7,&g);sub(&m,8,&opset);return m;
}
static void ort_check(const OrtApi *api,OrtStatus *status){
    if(status){fprintf(stderr,"ORT: %s\n",api->GetErrorMessage(status));api->ReleaseStatus(status);abort();}
}
int main(void){
    const OrtApi *api=OrtGetApiBase()->GetApi(ORT_API_VERSION);assert(api);
    OrtEnv *env=NULL;OrtSessionOptions *options=NULL;OrtSession *session=NULL;OrtMemoryInfo *memory=NULL;
    ort_check(api,api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"aixr_tgraph_reference",&env));
    ort_check(api,api->CreateSessionOptions(&options));
    ort_check(api,api->SetIntraOpNumThreads(options,1));
    ort_check(api,api->SetInterOpNumThreads(options,1));
    struct msg m=model();ort_check(api,api->CreateSessionFromArray(env,m.bytes,m.n,options,&session));
    ort_check(api,api->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&memory));
    int64_t av[]={INT64_C(9007199254740993),-4,0,INT64_MAX-1},bv[]={1,5,-7,1},shape[]={2,2};
    OrtValue *a=NULL,*b=NULL;
    ort_check(api,api->CreateTensorWithDataAsOrtValue(memory,av,sizeof av,shape,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,&a));
    ort_check(api,api->CreateTensorWithDataAsOrtValue(memory,bv,sizeof bv,shape,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,&b));
    const char *inputs[]={"A","B"},*outputs[]={"S","G"};const OrtValue *in[]={a,b};OrtValue *out[2]={NULL,NULL};
    ort_check(api,api->Run(session,NULL,inputs,in,2,outputs,2,out));
    void *sum=NULL,*mask=NULL;
    ort_check(api,api->GetTensorMutableData(out[0],&sum));ort_check(api,api->GetTensorMutableData(out[1],&mask));
    for(size_t i=0;i<2;i++){
        OrtTensorTypeAndShapeInfo *info=NULL;size_t n=0;ONNXTensorElementDataType dtype;
        ort_check(api,api->GetTensorTypeAndShape(out[i],&info));
        ort_check(api,api->GetTensorElementType(info,&dtype));assert(dtype==(i?ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64));
        ort_check(api,api->GetTensorShapeElementCount(info,&n));assert(n==4);
        api->ReleaseTensorTypeAndShapeInfo(info);
    }
    int64_t own_sum[4];uint8_t own_mask[4];own_values(own_sum,own_mask);
    assert(memcmp(sum,own_sum,sizeof own_sum)==0&&memcmp(mask,own_mask,sizeof own_mask)==0);
    api->ReleaseValue(out[0]);api->ReleaseValue(out[1]);api->ReleaseValue(a);api->ReleaseValue(b);
    api->ReleaseMemoryInfo(memory);api->ReleaseSession(session);api->ReleaseSessionOptions(options);api->ReleaseEnv(env);
    puts("ORT native I64 Add + BOOL Greater == Aixr typed graph C == golden (8 elements, exact bytes)");
    return 0;
}
