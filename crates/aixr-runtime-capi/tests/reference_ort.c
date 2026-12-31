/* Optional native ONNX Runtime C comparison. The small model is authored here
 * using the ONNX wire format, not fetched or created by an external framework. */
#include "reference_values.h"
#include <onnxruntime_c_api.h>
#include <stdint.h>
#include <pthread.h>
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
static struct msg value_info(const char *name){
    struct msg v={0},type={0},tensor={0},shape={0},dim={0};
    field_var(&dim,1,2);sub(&shape,1,&dim);sub(&shape,1,&dim);
    field_var(&tensor,1,1);sub(&tensor,2,&shape);sub(&type,1,&tensor);
    text(&v,1,name);sub(&v,2,&type);return v;
}
static struct msg model(void){
    struct msg graph={0},m={0},opset={0};
    struct msg add=node("Add","S"),mat=node("MatMul","M");
    struct msg a=value_info("A"),b=value_info("B"),s=value_info("S"),p=value_info("M");
    sub(&graph,1,&add);sub(&graph,1,&mat);text(&graph,2,"aixr_capi_reference");
    sub(&graph,11,&a);sub(&graph,11,&b);sub(&graph,12,&s);sub(&graph,12,&p);
    field_var(&opset,2,13);field_var(&m,1,9);sub(&m,7,&graph);sub(&m,8,&opset);
    return m;
}
static void ort_check(const OrtApi *api,OrtStatus *status){
    if(status){fprintf(stderr,"ORT: %s\n",api->GetErrorMessage(status));api->ReleaseStatus(status);abort();}
}
struct Completion {
    pthread_mutex_t lock;pthread_cond_t ready;int done;OrtStatus *status;size_t output_count;
};
static void completion(void *user_data,OrtValue **outputs,size_t count,OrtStatusPtr status){
    struct Completion *c=user_data;(void)outputs;
    assert(pthread_mutex_lock(&c->lock)==0);
    c->status=status;c->output_count=count;c->done=1;
    assert(pthread_cond_signal(&c->ready)==0);assert(pthread_mutex_unlock(&c->lock)==0);
}
int main(void){
    const OrtApiBase *base=OrtGetApiBase();assert(base);
    const OrtApi *api=base->GetApi(ORT_API_VERSION);assert(api);
    printf("ONNX Runtime version %s\n",base->GetVersionString());
    OrtEnv *env=NULL;OrtSessionOptions *options=NULL;OrtSession *session=NULL;OrtAllocator *allocator=NULL;
    ort_check(api,api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"aixr_reference",&env));
    ort_check(api,api->CreateSessionOptions(&options));
    ort_check(api,api->SetIntraOpNumThreads(options,2));
    ort_check(api,api->SetInterOpNumThreads(options,1));
    struct msg m=model();ort_check(api,api->CreateSessionFromArray(env,m.bytes,m.n,options,&session));
    ort_check(api,api->GetAllocatorWithDefaultOptions(&allocator));
    OrtValue *a=NULL,*b=NULL;int64_t shape[2]={2,2};void *pa=NULL,*pb=NULL;
    ort_check(api,api->CreateTensorAsOrtValue(allocator,shape,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&a));
    ort_check(api,api->CreateTensorAsOrtValue(allocator,shape,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&b));
    ort_check(api,api->GetTensorMutableData(a,&pa));ort_check(api,api->GetTensorMutableData(b,&pb));
    memcpy(pa,reference_a,sizeof(reference_a));memcpy(pb,reference_b,sizeof(reference_b));
    const char *inputs[]={"A","B"},*outputs[]={"S","M"};const OrtValue *values_in[]={a,b};OrtValue *values_out[2]={NULL,NULL};
    struct Completion c={.done=0,.status=NULL,.output_count=0};
    assert(pthread_mutex_init(&c.lock,NULL)==0);assert(pthread_cond_init(&c.ready,NULL)==0);
    ort_check(api,api->RunAsync(session,NULL,inputs,values_in,2,outputs,2,values_out,completion,&c));
    assert(pthread_mutex_lock(&c.lock)==0);
    while(!c.done)assert(pthread_cond_wait(&c.ready,&c.lock)==0);
    assert(pthread_mutex_unlock(&c.lock)==0);ort_check(api,c.status);assert(c.output_count==2);
    assert(pthread_cond_destroy(&c.ready)==0);assert(pthread_mutex_destroy(&c.lock)==0);
    void *sum=NULL,*prod=NULL;
    ort_check(api,api->GetTensorMutableData(values_out[0],&sum));
    ort_check(api,api->GetTensorMutableData(values_out[1],&prod));
    for(size_t i=0;i<2;++i){
        OrtTensorTypeAndShapeInfo *info=NULL;size_t rank=0,count=0;int64_t dims[2]={0};
        ort_check(api,api->GetTensorTypeAndShape(values_out[i],&info));
        ort_check(api,api->GetDimensionsCount(info,&rank));assert(rank==2);
        ort_check(api,api->GetDimensions(info,dims,2));assert(dims[0]==2&&dims[1]==2);
        ort_check(api,api->GetTensorShapeElementCount(info,&count));assert(count==4);
        api->ReleaseTensorTypeAndShapeInfo(info);
    }
    compare_results("ONNX Runtime native CPU RunAsync C",sum,prod);
    api->ReleaseValue(values_out[0]);api->ReleaseValue(values_out[1]);api->ReleaseValue(a);api->ReleaseValue(b);
    api->ReleaseSession(session);api->ReleaseSessionOptions(options);api->ReleaseEnv(env);
    return 0;
}
