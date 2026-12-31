/* Optional actual ORT 1.22.0 native C RunAsync comparison. The model below
 * is independently authored ONNX protobuf, not a downloaded model.
 * Source reference: microsoft/onnxruntime f217402897f40ebba457e2421bc0a4702771968e,
 * onnxruntime/core/session/inference_session.cc::InferenceSession::RunAsync
 * (MIT). ORT schedules real Run on its intra-op pool and invokes a callback.
 * Aixr uses its shared dispatcher and persistent native typed session pool.
 * This harness compares results and native asynchronous ownership, not speed.
 */
#define _POSIX_C_SOURCE 200809L
#include "typed_reference_values.h"
#include <onnxruntime_c_api.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdbool.h>
#include <time.h>
struct message {uint8_t data[2048];size_t len;};
static void append(struct message *m,uint8_t b) {
    assert(m->len<sizeof m->data);m->data[m->len++]=b;
}
static void varint(struct message *m,uint64_t x) {
    while(x>=128){append(m,(uint8_t)((x&127)|128));x>>=7;}
    append(m,(uint8_t)x);
}
static void field_var(struct message *m,unsigned field,uint64_t value) {
    varint(m,(uint64_t)field<<3);varint(m,value);
}
static void field_bytes(struct message *m,unsigned field,const void *data,size_t n) {
    varint(m,((uint64_t)field<<3)|2);varint(m,n);
    assert(n<=sizeof m->data-m->len);
    memcpy(m->data+m->len,data,n);m->len+=n;
}
static void strfield(struct message *m,unsigned field,const char *text) {
    field_bytes(m,field,text,strlen(text));
}
static void sub(struct message *m,unsigned field,const struct message *value) {
    field_bytes(m,field,value->data,value->len);
}
static struct message node(const char *op,const char *output) {
    struct message n={0};
    strfield(&n,1,"A");strfield(&n,1,"B");strfield(&n,2,output);
    strfield(&n,4,op);
    return n;
}
static struct message value_info(const char *name,unsigned dtype) {
    struct message info={0},type={0},tensor={0},shape={0},dim={0};
    field_var(&dim,1,2);sub(&shape,1,&dim);sub(&shape,1,&dim);
    field_var(&tensor,1,dtype);sub(&tensor,2,&shape);sub(&type,1,&tensor);
    strfield(&info,1,name);sub(&info,2,&type);
    return info;
}
static struct message make_model(void) {
    struct message graph={0},model={0},opset={0};
    struct message add=node("Add","S"),gt=node("Greater","G");
    struct message a=value_info("A",7),b=value_info("B",7),s=value_info("S",7),g=value_info("G",9);
    sub(&graph,1,&add);sub(&graph,1,&gt);strfield(&graph,2,"shared_typed_async_reference");
    sub(&graph,11,&a);sub(&graph,11,&b);sub(&graph,12,&g);sub(&graph,12,&s);
    field_var(&opset,2,13);field_var(&model,1,9);sub(&model,7,&graph);sub(&model,8,&opset);
    return model;
}
static void ort_ok(const OrtApi *api,OrtStatus *status) {
    if(status) {
        fprintf(stderr,"ORT: %s\n",api->GetErrorMessage(status));
        api->ReleaseStatus(status);abort();
    }
}
struct testcase {
    int64_t a[4],b[4],shape[2];
    OrtValue *inputs[2],*outputs[2];
    const OrtValue *inputs_const[2];
    pthread_mutex_t mutex;
    pthread_cond_t wake;
    bool done;
    pthread_t callback_thread;
    OrtStatus *status;
    size_t count;
    aixr_async_job_t job;
};
static void callback(void *opaque,OrtValue **outputs,size_t count,OrtStatusPtr status) {
    struct testcase *t=opaque;
    assert(!pthread_mutex_lock(&t->mutex));
    assert(!t->done);
    if(!status){assert(count==2&&outputs[0]&&outputs[1]);}
    t->count=count;t->status=status;
    t->callback_thread=pthread_self();t->done=true;
    assert(!pthread_cond_broadcast(&t->wake));
    assert(!pthread_mutex_unlock(&t->mutex));
}
static void start_ort(const OrtApi *api,OrtSession *session,OrtMemoryInfo *memory,struct testcase *t) {
    t->shape[0]=2;t->shape[1]=2;
    assert(!pthread_mutex_init(&t->mutex,NULL));assert(!pthread_cond_init(&t->wake,NULL));
    ort_ok(api,api->CreateTensorWithDataAsOrtValue(memory,t->a,sizeof t->a,t->shape,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,&t->inputs[0]));
    ort_ok(api,api->CreateTensorWithDataAsOrtValue(memory,t->b,sizeof t->b,t->shape,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,&t->inputs[1]));
    t->inputs_const[0]=t->inputs[0];t->inputs_const[1]=t->inputs[1];
    static const char *inputs[]={"A","B"},*outputs[]={"G","S"};
    ort_ok(api,api->RunAsync(session,NULL,inputs,t->inputs_const,2,outputs,2,t->outputs,callback,t));
}
static void wait_ort(const OrtApi *api,struct testcase *t) {
    struct timespec limit;
    assert(!clock_gettime(CLOCK_REALTIME,&limit));limit.tv_sec+=10;
    assert(!pthread_mutex_lock(&t->mutex));
    while(!t->done) {
        assert(!pthread_cond_timedwait(&t->wake,&t->mutex,&limit));
    }
    ort_ok(api,t->status);assert(t->count==2&&!pthread_equal(t->callback_thread,pthread_self()));
    assert(!pthread_mutex_unlock(&t->mutex));
    assert(!pthread_cond_destroy(&t->wake));assert(!pthread_mutex_destroy(&t->mutex));
}
static void check_output_type(const OrtApi *api,OrtValue *output,ONNXTensorElementDataType expected) {
    OrtTensorTypeAndShapeInfo *info=NULL;ONNXTensorElementDataType kind;
    size_t elements=0,rank=0;int64_t shape[2]={0};
    ort_ok(api,api->GetTensorTypeAndShape(output,&info));
    ort_ok(api,api->GetTensorElementType(info,&kind));assert(kind==expected);
    ort_ok(api,api->GetTensorShapeElementCount(info,&elements));assert(elements==4);
    ort_ok(api,api->GetDimensionsCount(info,&rank));assert(rank==2);
    ort_ok(api,api->GetDimensions(info,shape,rank));assert(shape[0]==2&&shape[1]==2);
    api->ReleaseTensorTypeAndShapeInfo(info);
}
static void input_json(const struct testcase *t,uint8_t *buffer,size_t cap,size_t *len) {
    const char *pattern="{\"A\":{\"shape\":[2,2],\"data\":{\"dtype\":\"i64\",\"values\":[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "]}},"
    "\"B\":{\"shape\":[2,2],\"data\":{\"dtype\":\"i64\",\"values\":[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "]}}}";
    int n=snprintf((char*)buffer,cap,pattern,t->a[0],t->a[1],t->a[2],t->a[3],t->b[0],t->b[1],t->b[2],t->b[3]);
    assert(n>0&&(size_t)n<cap);*len=(size_t)n;
}
static void check_case(const OrtApi *api,aixr_async_runtime_t r,aixr_async_session_t s,struct testcase *t) {
    wait_ort(api,t);
    check_output_type(api,t->outputs[0],ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
    check_output_type(api,t->outputs[1],ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    void *ort_mask=NULL,*ort_sum=NULL;
    ort_ok(api,api->GetTensorMutableData(t->outputs[0],&ort_mask));ort_ok(api,api->GetTensorMutableData(t->outputs[1],&ort_sum));
    uint8_t golden_mask[4];int64_t golden_sum[4];
    for(size_t j=0;j<4;++j) {
        golden_mask[j]=(uint8_t)(t->a[j]>t->b[j]);
        /* Fixture bounds ensure no signed integer overflow. */
        golden_sum[j]=t->a[j]+t->b[j];
    }
    assert(!memcmp(ort_mask,golden_mask,sizeof golden_mask)&&!memcmp(ort_sum,golden_sum,sizeof golden_sum));
    aixr_async_typed_job_info_t info={0};
    TYPED_OK(aixr_async_typed_job_wait(r,s,t->job,10000,&info));
    assert(info.phase==AIXR_ASYNC_SUCCEEDED&&info.has_dispatcher_worker&&info.output_count==2);
    aixr_async_result_t result={0};
    TYPED_OK(aixr_async_typed_job_take_result(r,s,t->job,&result));
    size_t needed=0;uint8_t own_mask[4];int64_t own_sum[4];
    TYPED_OK(aixr_async_typed_result_read_bool(result,0,own_mask,4,&needed));assert(needed==4);
    TYPED_OK(aixr_async_typed_result_read_i64(result,1,own_sum,4,&needed));assert(needed==4);
    assert(!memcmp(own_sum,ort_sum,sizeof own_sum)&&!memcmp(own_mask,ort_mask,sizeof own_mask));
    TYPED_OK(aixr_async_typed_result_release(result));
    TYPED_OK(aixr_async_typed_job_release(r,s,t->job));
    for(size_t j=0;j<2;++j) {api->ReleaseValue(t->inputs[j]);api->ReleaseValue(t->outputs[j]);}
}
int main(void) {
    const OrtApi *api=OrtGetApiBase()->GetApi(ORT_API_VERSION);assert(api);
    const char *version=OrtGetApiBase()->GetVersionString();
    OrtEnv *env=NULL;OrtSessionOptions *options=NULL;OrtSession *session=NULL;OrtMemoryInfo *memory=NULL;
    ort_ok(api,api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"aixr_shared_typed_async_ref",&env));
    ort_ok(api,api->CreateSessionOptions(&options));
    ort_ok(api,api->SetIntraOpNumThreads(options,2));
    ort_ok(api,api->SetInterOpNumThreads(options,1));
    struct message model=make_model();
    ort_ok(api,api->CreateSessionFromArray(env,model.data,model.len,options,&session));
    ort_ok(api,api->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&memory));
    struct testcase cases[4]={
        {.a={INT64_C(9007199254740993),-4,0,INT64_MAX-1},.b={1,5,-7,1}},
        {.a={INT64_C(-9007199254740993),INT64_MIN,42,0},.b={-1,0,-42,0}},
        {.a={INT64_C(9007199254741001),-99,INT64_MAX,INT64_MIN+9},.b={-8,100,0,-9}},
        {.a={55,-2,INT64_C(123456789123456789),INT64_C(-123456789123456789)},.b={-55,2,7,-7}}
    };
    for(size_t j=0;j<4;++j) start_ort(api,session,memory,&cases[j]);
    assert(pair_expected_sum[0]==cases[0].a[0]+cases[0].b[0]&&pair_expected_bool[0]==1);
    aixr_async_runtime_t runtime={0};aixr_async_session_t typed={0};
    TYPED_OK(aixr_async_runtime_create(NULL,&runtime));
    TYPED_OK(aixr_async_typed_session_open(runtime,pair_graph,sizeof pair_graph-1,NULL,&typed));
    TYPED_OK(aixr_async_runtime_pause(runtime));
    TYPED_OK(aixr_async_typed_submit(runtime,typed,pair_input,sizeof pair_input-1,&cases[0].job));
    for(size_t j=1;j<4;++j) {
        uint8_t json[512];size_t n=0;input_json(&cases[j],json,sizeof json,&n);
        TYPED_OK(aixr_async_typed_submit(runtime,typed,json,n,&cases[j].job));memset(json,0,sizeof json);
    }
    TYPED_OK(aixr_async_runtime_resume(runtime));
    for(size_t j=0;j<4;++j) check_case(api,runtime,typed,&cases[j]);
    TYPED_OK(aixr_async_runtime_validate_accounting(runtime));
    TYPED_OK(aixr_async_runtime_destroy(runtime));
    api->ReleaseMemoryInfo(memory);api->ReleaseSession(session);api->ReleaseSessionOptions(options);api->ReleaseEnv(env);
    printf("ORT %s native RunAsync callbacks == Aixr common dispatcher typed C == independent golden: 4 jobs, 32 exact I64/Bool values\n",version);
    return 0;
}
