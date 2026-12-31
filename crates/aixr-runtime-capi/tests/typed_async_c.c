#include "typed_reference_values.h"
#include <math.h>
#include <pthread.h>

static const uint8_t six_graph[] =
    "{\"version\":1,\"inputs\":["
    "{\"id\":\"A\",\"shape\":[2,2],\"dtype\":\"i64\"},{\"id\":\"B\",\"shape\":[2,2],\"dtype\":\"i64\"},"
    "{\"id\":\"I\",\"shape\":[2],\"dtype\":\"i32\",\"constant\":{\"dtype\":\"i32\",\"values\":[3,-4]}},"
    "{\"id\":\"I1\",\"shape\":[],\"dtype\":\"i32\",\"constant\":{\"dtype\":\"i32\",\"values\":[-2]}},"
    "{\"id\":\"U\",\"shape\":[2],\"dtype\":\"u8\",\"constant\":{\"dtype\":\"u8\",\"values\":[255,0]}},"
    "{\"id\":\"U1\",\"shape\":[],\"dtype\":\"u8\",\"constant\":{\"dtype\":\"u8\",\"values\":[1]}},"
    "{\"id\":\"P\",\"shape\":[2],\"dtype\":\"f32\",\"constant\":{\"dtype\":\"f32\",\"values\":[1.5,-0.0]}},"
    "{\"id\":\"P1\",\"shape\":[],\"dtype\":\"f32\",\"constant\":{\"dtype\":\"f32\",\"values\":[2]}},"
    "{\"id\":\"Q\",\"shape\":[2],\"dtype\":\"f64\",\"constant\":{\"dtype\":\"f64\",\"values\":[1e-300,-2.25]}},"
    "{\"id\":\"Q1\",\"shape\":[],\"dtype\":\"f64\",\"constant\":{\"dtype\":\"f64\",\"values\":[2]}}],"
    "\"nodes\":[{\"id\":\"S\",\"inputs\":[\"A\",\"B\"],\"op\":{\"kind\":\"integer_binary\",\"op\":\"add\",\"overflow\":\"checked\"}},"
    "{\"id\":\"G\",\"inputs\":[\"A\",\"B\"],\"op\":{\"kind\":\"compare\",\"op\":\"gt\"}},"
    "{\"id\":\"I2\",\"inputs\":[\"I\",\"I1\"],\"op\":{\"kind\":\"integer_binary\",\"op\":\"add\",\"overflow\":\"checked\"}},"
    "{\"id\":\"U2\",\"inputs\":[\"U\",\"U1\"],\"op\":{\"kind\":\"integer_binary\",\"op\":\"add\",\"overflow\":\"wrapping\"}},"
    "{\"id\":\"P2\",\"inputs\":[\"P\",\"P1\"],\"op\":{\"kind\":\"float_binary\",\"op\":\"mul\"}},"
    "{\"id\":\"Q2\",\"inputs\":[\"Q\",\"Q1\"],\"op\":{\"kind\":\"float_binary\",\"op\":\"mul\"}}],"
    "\"outputs\":[\"G\",\"S\",\"Q2\",\"P2\",\"U2\",\"I2\"]}";
static const uint8_t float_graph[] =
    "{\"version\":1,\"inputs\":[{\"id\":\"x\",\"shape\":[2],\"dtype\":\"f32\",\"data\":[3,4]}],"
    "\"nodes\":[{\"id\":\"y\",\"op\":\"mul\",\"inputs\":[\"x\",\"x\"]}],\"outputs\":[\"y\"]}";
static const uint8_t overflow_input[] =
    "{\"A\":{\"shape\":[2,2],\"data\":{\"dtype\":\"i64\",\"values\":[9223372036854775807,1,2,3]}},"
    "\"B\":{\"shape\":[2,2],\"data\":{\"dtype\":\"i64\",\"values\":[1,2,3,4]}}}";
struct waiter {
    aixr_async_runtime_t runtime;
    aixr_async_session_t session;
    aixr_async_job_t job;
    aixr_async_status_t status;
    aixr_async_typed_job_info_t info;
};
static void *wait_worker(void *ptr) {
    struct waiter *w=ptr;
    w->status=aixr_async_typed_job_wait(w->runtime,w->session,w->job,10000,&w->info);
    return NULL;
}
static void verify_six(aixr_async_result_t result) {
    aixr_async_typed_result_info_t info={0};
    TYPED_OK(aixr_async_typed_result_info(result,&info));
    assert(info.output_count==6&&info.executed_nodes==6&&info.fallback_used==0);
    assert(info.dispatch.phase==AIXR_ASYNC_SUCCEEDED&&info.dispatch.has_dispatcher_worker);
    assert(info.dispatch.retained_charge_bytes==0&&!info.dispatch.result_available);
    assert(info.dispatch.reserved_ns<=info.dispatch.queued_ns);
    assert(info.dispatch.queued_ns<=info.dispatch.started_ns);
    assert(info.dispatch.started_ns<=info.dispatch.finished_ns);
    char worker[128]={0};size_t n=0;
    TYPED_OK(aixr_async_typed_result_worker(result,NULL,0,&n));
    assert(n>1&&n<=sizeof worker);
    TYPED_OK(aixr_async_typed_result_worker(result,worker,sizeof worker,&n));
    assert(strlen(worker)>0);
    const uint32_t kinds[]={AIXR_ASYNC_BOOL,AIXR_ASYNC_I64,AIXR_ASYNC_F64,AIXR_ASYNC_F32,AIXR_ASYNC_U8,AIXR_ASYNC_I32};
    const char *names[]={"G","S","Q2","P2","U2","I2"};
    const size_t bytes[]={4,32,16,8,2,8};
    for(size_t i=0;i<6;++i) {
        aixr_async_typed_output_info_t o={0};
        TYPED_OK(aixr_async_typed_result_output_info(result,i,&o));
        assert(o.dtype==kinds[i]&&o.rank==(i<2?2u:1u)&&o.elements==(i<2?4u:2u)&&o.logical_bytes==bytes[i]);
        char name[8]={0};TYPED_OK(aixr_async_typed_result_output_name(result,i,name,sizeof name,&n));
        assert(!strcmp(name,names[i]));
        size_t shape[2]={0};TYPED_OK(aixr_async_typed_result_output_shape(result,i,shape,2,&n));
        assert(n==o.rank&&shape[0]==2&&(n==1||shape[1]==2));
    }
    int64_t i64[4]={0};uint8_t mask[4]={0};
    TYPED_OK(aixr_async_typed_result_read_i64(result,1,NULL,0,&n));assert(n==4);
    TYPED_OK(aixr_async_typed_result_read_i64(result,1,i64,4,&n));
    TYPED_OK(aixr_async_typed_result_read_bool(result,0,mask,4,&n));
    assert(!memcmp(i64,pair_expected_sum,sizeof i64)&&!memcmp(mask,pair_expected_bool,sizeof mask));
    int32_t iv[2]={0};uint8_t uv[2]={0};float pv[2]={0};double qv[2]={0};
    TYPED_OK(aixr_async_typed_result_read_i32(result,5,iv,2,&n));assert(iv[0]==1&&iv[1]==-6);
    TYPED_OK(aixr_async_typed_result_read_u8(result,4,uv,2,&n));assert(uv[0]==0&&uv[1]==1);
    TYPED_OK(aixr_async_typed_result_read_f32(result,3,pv,2,&n));assert(pv[0]==3&&pv[1]==0&&signbit(pv[1]));
    TYPED_OK(aixr_async_typed_result_read_f64(result,2,qv,2,&n));assert(qv[0]==2e-300&&qv[1]==-4.5);
    int64_t small[]={-5,-6};n=0;
    assert(aixr_async_typed_result_read_i64(result,1,small,2,&n)==AIXR_ASYNC_TOO_SMALL&&n==4);
    assert(small[0]==-5&&small[1]==-6);
    assert(aixr_async_typed_result_read_i64(result,0,small,2,&n)==AIXR_ASYNC_DTYPE);
    assert(aixr_async_typed_result_read_i64(result,99,small,2,&n)==AIXR_ASYNC_BOUNDS);
    assert(aixr_async_result_read_f64(result,2,qv,2,&n)==AIXR_ASYNC_HANDLE);
}
static void native_lifecycle(void) {
    aixr_async_runtime_t r={0};
    aixr_async_session_t a={0},b={0},ordinary={0};
    TYPED_OK(aixr_async_runtime_create(NULL,&r));
    aixr_async_typed_session_config_t tc={0};
    TYPED_OK(aixr_async_typed_session_config_default(r,&tc));assert(tc.struct_size==sizeof tc);
    TYPED_OK(aixr_async_typed_session_open(r,six_graph,sizeof six_graph-1,&tc,&a));
    TYPED_OK(aixr_async_typed_session_open(r,pair_graph,sizeof pair_graph-1,NULL,&b));
    TYPED_OK(aixr_async_session_open(r,&ordinary));
    TYPED_OK(aixr_async_runtime_pause(r));
    uint8_t input[sizeof pair_input];memcpy(input,pair_input,sizeof input);
    aixr_async_job_t one={0},two={0},float_job={0};
    TYPED_OK(aixr_async_typed_submit(r,a,input,sizeof input-1,&one));
    memset(input,0,sizeof input);
    TYPED_OK(aixr_async_typed_submit(r,b,pair_input,sizeof pair_input-1,&two));
    TYPED_OK(aixr_async_submit(r,ordinary,AIXR_ASYNC_CPU,float_graph,sizeof float_graph-1,AIXR_ASYNC_NONE,NULL,0,&float_job));
    aixr_async_runtime_info_t stats={0};
    TYPED_OK(aixr_async_runtime_info(r,&stats));
    assert(stats.queued==3&&stats.inflight==3&&stats.event_records==3&&stats.reserved_output_handles==9);
    aixr_async_typed_runtime_info_t typed={0};
    TYPED_OK(aixr_async_typed_runtime_info(r,&typed));
    assert(typed.sessions==2&&typed.queued==2&&typed.native_compute_workers==2&&typed.reserved_logical_bytes>0);
    aixr_async_typed_job_info_t status={0};
    TYPED_OK(aixr_async_typed_job_poll(r,a,one,&status));
    assert(status.phase==AIXR_ASYNC_QUEUED&&status.has_queued&&!status.has_started);
    assert(aixr_async_typed_job_poll(r,b,one,&status)==AIXR_ASYNC_FOREIGN);
    assert(aixr_async_typed_job_wait(r,a,one,1,&status)==AIXR_ASYNC_TIMEOUT);
    assert(aixr_async_typed_job_release(r,a,one)==AIXR_ASYNC_NOT_TERMINAL);
    aixr_async_result_t taken={0};
    assert(aixr_async_typed_job_take_result(r,a,one,&taken)==AIXR_ASYNC_NOT_TERMINAL);
    struct waiter waiting={.runtime=r,.session=b,.job=two};
    pthread_t thread;
    assert(!pthread_create(&thread,NULL,wait_worker,&waiting));
    uint32_t cancel=0;
    TYPED_OK(aixr_async_typed_job_cancel(r,b,two,&cancel));assert(cancel==AIXR_ASYNC_CANCELLED_QUEUED);
    assert(!pthread_join(thread,NULL));
    assert(waiting.status==AIXR_ASYNC_OK&&waiting.info.phase==AIXR_ASYNC_CANCELLED&&!waiting.info.has_started);
    assert(waiting.info.retained_charge_bytes==0);
    assert(aixr_async_typed_job_take_result(r,b,two,&taken)==AIXR_ASYNC_NO_RESULT);
    TYPED_OK(aixr_async_typed_job_release(r,b,two));
    TYPED_OK(aixr_async_runtime_resume(r));
    TYPED_OK(aixr_async_typed_job_wait(r,a,one,10000,&status));
    assert(status.phase==AIXR_ASYNC_SUCCEEDED&&status.output_count==6&&status.result_available&&status.retained_charge_bytes>0);
    TYPED_OK(aixr_async_typed_job_take_result(r,a,one,&taken));
    aixr_async_result_t untouched={UINT64_C(123)};
    assert(aixr_async_typed_job_take_result(r,a,one,&untouched)==AIXR_ASYNC_ALREADY_TAKEN&&untouched.token==123);
    TYPED_OK(aixr_async_typed_job_poll(r,a,one,&status));
    assert(!status.result_available&&status.retained_charge_bytes==0);
    TYPED_OK(aixr_async_typed_job_release(r,a,one));
    aixr_async_job_info_t fstat={0};
    TYPED_OK(aixr_async_job_wait(r,ordinary,float_job,10000,&fstat));assert(fstat.phase==AIXR_ASYNC_SUCCEEDED);
    aixr_async_result_t fr={0};TYPED_OK(aixr_async_job_take_result(r,ordinary,float_job,&fr));
    float fp[2]={0};size_t n=0;TYPED_OK(aixr_async_result_read_f32(fr,0,fp,2,&n));assert(fp[0]==9&&fp[1]==16);
    assert(aixr_async_typed_result_info(fr,NULL)==AIXR_ASYNC_NULL);
    TYPED_OK(aixr_async_result_release(fr));TYPED_OK(aixr_async_job_release(r,ordinary,float_job));
    TYPED_OK(aixr_async_session_close(r,a));TYPED_OK(aixr_async_session_close(r,b));TYPED_OK(aixr_async_session_close(r,ordinary));
    TYPED_OK(aixr_async_runtime_validate_accounting(r));
    TYPED_OK(aixr_async_runtime_destroy(r));
    verify_six(taken); /* independently owned exact typed result */
    TYPED_OK(aixr_async_typed_result_release(taken));
    assert(aixr_async_typed_result_release(taken)==AIXR_ASYNC_HANDLE);
}
static void rejected_and_failed(void) {
    aixr_async_runtime_t r={0};aixr_async_session_t s={0};
    TYPED_OK(aixr_async_runtime_create(NULL,&r));
    aixr_async_typed_session_config_t c={0};
    TYPED_OK(aixr_async_typed_session_config_default(r,&c));
    c.struct_size=1;
    assert(aixr_async_typed_session_open(r,pair_graph,sizeof pair_graph-1,&c,&s)==AIXR_ASYNC_ABI_MISMATCH);
    TYPED_OK(aixr_async_typed_session_open(r,pair_graph,sizeof pair_graph-1,NULL,&s));
    static const uint8_t duplicate[]="{\"A\":{\"shape\":[2,2],\"data\":{\"dtype\":\"i64\",\"values\":[1,2,3,4]}},\"A\":{}}";
    aixr_async_job_t j={77};
    assert(aixr_async_typed_submit(r,s,duplicate,sizeof duplicate-1,&j)==AIXR_ASYNC_PARSE&&j.token==77);
    assert(aixr_async_typed_submit(r,s,(const uint8_t *)"{}",2,&j)==AIXR_ASYNC_VALIDATION);
    assert(aixr_async_typed_submit(r,s,NULL,1,&j)==AIXR_ASYNC_NULL);
    aixr_async_runtime_info_t stats={0};TYPED_OK(aixr_async_runtime_info(r,&stats));
    assert(stats.queued==0&&stats.event_records==0&&stats.host_reserved_charge_bytes==0);
    TYPED_OK(aixr_async_typed_submit(r,s,overflow_input,sizeof overflow_input-1,&j));
    aixr_async_typed_job_info_t status={0};
    TYPED_OK(aixr_async_typed_job_wait(r,s,j,10000,&status));
    assert(status.phase==AIXR_ASYNC_FAILED&&status.failure_status==AIXR_ASYNC_EXECUTION);
    assert(status.retained_charge_bytes==0&&status.output_count==0&&!status.result_available);
    char msg[256]={0};size_t n=0;
    TYPED_OK(aixr_async_typed_job_error(r,s,j,msg,sizeof msg,&n));assert(n>1&&strlen(msg)>0);
    TYPED_OK(aixr_async_typed_job_release(r,s,j));
    TYPED_OK(aixr_async_typed_submit(r,s,pair_input,sizeof pair_input-1,&j));
    TYPED_OK(aixr_async_typed_job_wait(r,s,j,10000,&status));
    assert(status.phase==AIXR_ASYNC_SUCCEEDED);
    TYPED_OK(aixr_async_typed_job_release(r,s,j)); /* discard untaken result */
    TYPED_OK(aixr_async_runtime_validate_accounting(r));
    TYPED_OK(aixr_async_runtime_destroy(r));
}
static void shared_result_quota(void) {
    aixr_async_runtime_t r={0};
    aixr_async_session_t s={0},f={0};
    TYPED_OK(aixr_async_runtime_create(NULL,&r));
    TYPED_OK(aixr_async_typed_session_open(r,pair_graph,sizeof pair_graph-1,NULL,&s));
    TYPED_OK(aixr_async_session_open(r,&f));
    aixr_async_job_t float_job={0};
    TYPED_OK(aixr_async_submit(r,f,AIXR_ASYNC_CPU,float_graph,sizeof float_graph-1,AIXR_ASYNC_NONE,NULL,0,&float_job));
    aixr_async_job_info_t fs={0};TYPED_OK(aixr_async_job_wait(r,f,float_job,10000,&fs));
    aixr_async_result_t float_result={0};TYPED_OK(aixr_async_job_take_result(r,f,float_job,&float_result));
    TYPED_OK(aixr_async_job_release(r,f,float_job));
    aixr_async_result_t tokens[255];
    aixr_async_typed_job_info_t ts={0};
    for(size_t i=0;i<255;++i) {
        aixr_async_job_t j={0};
        TYPED_OK(aixr_async_typed_submit(r,s,pair_input,sizeof pair_input-1,&j));
        TYPED_OK(aixr_async_typed_job_wait(r,s,j,10000,&ts));
        TYPED_OK(aixr_async_typed_job_take_result(r,s,j,&tokens[i]));
        TYPED_OK(aixr_async_typed_job_release(r,s,j));
    }
    aixr_async_job_t j={0};
    TYPED_OK(aixr_async_typed_submit(r,s,pair_input,sizeof pair_input-1,&j));
    TYPED_OK(aixr_async_typed_job_wait(r,s,j,10000,&ts));assert(ts.result_available);
    aixr_async_result_t result={0};
    assert(aixr_async_typed_job_take_result(r,s,j,&result)==AIXR_ASYNC_LIMIT&&result.token==0);
    TYPED_OK(aixr_async_typed_job_poll(r,s,j,&ts));assert(ts.result_available&&ts.retained_charge_bytes>0);
    /* A float result consumes exactly the same owned-record quota. */
    TYPED_OK(aixr_async_result_release(float_result));
    TYPED_OK(aixr_async_typed_job_take_result(r,s,j,&result));
    TYPED_OK(aixr_async_typed_job_release(r,s,j));
    TYPED_OK(aixr_async_runtime_destroy(r));
    for(size_t i=0;i<255;++i) TYPED_OK(aixr_async_typed_result_release(tokens[i]));
    TYPED_OK(aixr_async_typed_result_release(result));
}
int main(void) {
    assert(aixr_async_typed_abi_version()==UINT32_C(0x00010000));
    native_lifecycle();rejected_and_failed();shared_result_quota();
    puts("Shared native typed async runtime C: six dtypes (16 exact scalars), owned inputs/results, pthread wait/cancel, failure/admission/foreign-token/shared 256-result cap checks passed");
    return 0;
}
