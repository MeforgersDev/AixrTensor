#define _POSIX_C_SOURCE 200809L
#include "aixr_async.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define OK(call) do { aixr_async_status_t code=(call);if(code!=AIXR_ASYNC_OK){char msg[512];size_t n=0;(void)aixr_async_last_error_message(msg,sizeof msg,&n);fprintf(stderr,"%s -> %d: %s\n",#call,(int)code,msg);abort();}}while(0)

typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    unsigned calls;
    aixr_async_runtime_t runtime;
    aixr_async_session_t session;
    int typed;
    uint32_t phase;
    aixr_async_status_t failure;
} notification_t;
static void notified(aixr_async_job_t job,uint32_t phase,aixr_async_status_t failure,void *user){
    notification_t *n=user;
    // Callback can re-enter the original bridge while not under registry locks.
    if(n->typed){
        aixr_async_typed_job_info_t i;OK(aixr_async_typed_job_poll(n->runtime,n->session,job,&i));assert(i.phase==phase);
    }else{
        aixr_async_job_info_t i;OK(aixr_async_job_poll(n->runtime,n->session,job,&i));assert(i.phase==phase);
    }
    assert(!pthread_mutex_lock(&n->mutex));n->calls++;n->phase=phase;n->failure=failure;
    assert(!pthread_cond_signal(&n->condition));assert(!pthread_mutex_unlock(&n->mutex));
}
static void wait_notify(notification_t *n,uint32_t expected){
    struct timespec deadline;assert(!clock_gettime(CLOCK_REALTIME,&deadline));deadline.tv_sec+=30;
    assert(!pthread_mutex_lock(&n->mutex));
    while(!n->calls){assert(!pthread_cond_timedwait(&n->condition,&n->mutex,&deadline));}
    assert(n->calls==1&&n->phase==expected);
    assert((expected==AIXR_ASYNC_FAILED)==(n->failure!=AIXR_ASYNC_OK));
    assert(!pthread_mutex_unlock(&n->mutex));
}
static void clear(notification_t *n){assert(!pthread_mutex_lock(&n->mutex));n->calls=0;assert(!pthread_mutex_unlock(&n->mutex));}

static const char float_graph[]=
"{\"version\":1,\"inputs\":[{\"id\":\"a\",\"shape\":[2,3],\"dtype\":\"f32\",\"data\":[1,2,3,4,5,6]},"
"{\"id\":\"b\",\"shape\":[3,2],\"dtype\":\"f32\",\"data\":[1,2,3,4,5,6]},"
"{\"id\":\"bias\",\"shape\":[2],\"dtype\":\"f32\",\"data\":[-30,1]}],"
"\"nodes\":[{\"id\":\"m\",\"op\":\"matmul\",\"inputs\":[\"a\",\"b\"]},"
"{\"id\":\"z\",\"op\":\"add\",\"inputs\":[\"m\",\"bias\"]},"
"{\"id\":\"out\",\"op\":\"relu\",\"inputs\":[\"z\"]}],\"outputs\":[\"out\"]}";
static const char signed_graph[]=
"{\"version\":1,\"inputs\":[{\"id\":\"x\",\"shape\":[2],\"dtype\":\"i64\"},"
"{\"id\":\"y\",\"shape\":[],\"dtype\":\"i64\",\"constant\":{\"dtype\":\"i64\",\"values\":[1]}}],"
"\"nodes\":[{\"id\":\"sum\",\"inputs\":[\"x\",\"y\"],\"op\":{\"kind\":\"integer_binary\",\"op\":\"add\",\"overflow\":\"checked\"}},"
"{\"id\":\"neg\",\"inputs\":[\"sum\"],\"op\":{\"kind\":\"integer_unary\",\"op\":\"neg\",\"overflow\":\"wrapping\"}},"
"{\"id\":\"out\",\"inputs\":[\"sum\",\"neg\"],\"op\":{\"kind\":\"integer_binary\",\"op\":\"sub\",\"overflow\":\"wrapping\"}}],"
"\"outputs\":[\"out\"]}";
static const char good_input[]="{\"x\":{\"shape\":[2],\"data\":{\"dtype\":\"i64\",\"values\":[9007199254740993,-9007199254740993]}}}";
static const char bad_input[]="{\"x\":{\"shape\":[2],\"data\":{\"dtype\":\"i64\",\"values\":[9223372036854775807,-9007199254740993]}}}";
int main(void){
    const char *uuid=getenv("AIXR_TYPED_VULKAN_TEST_UUID");assert(uuid&&strlen(uuid)==32);
    const char *index=getenv("AIXR_VULKAN_TEST_DEVICE");
    aixr_async_typed_vulkan_config_t v={0};v.struct_size=sizeof v;v.adapter_index=index?strtoul(index,NULL,10):0;
    for(size_t i=0;i<16;i++){unsigned byte;assert(sscanf(uuid+i*2,"%2x",&byte)==1);v.expected_uuid[i]=(uint8_t)byte;}
    v.allow_software=1;v.max_inflight=2;v.max_contexts=1;v.max_device_bytes_per_context=4u<<20;
    v.max_staging_bytes_per_context=4u<<20;v.max_total_bytes_per_context=8u<<20;v.max_allocations_per_context=256;
    aixr_async_runtime_t r={0};OK(aixr_async_typed_vulkan_runtime_create(NULL,&v,&r));
    aixr_async_session_t s={0};OK(aixr_async_session_open(r,&s));
    aixr_async_fence_config_t f={sizeof f,32,32,1024};
    aixr_async_job_t j={0};
    OK(aixr_async_submit_vulkan_fence(r,s,v.adapter_index,&f,(const uint8_t*)float_graph,sizeof float_graph-1,AIXR_ASYNC_NONE,NULL,0,&j));
    notification_t notify={.mutex=PTHREAD_MUTEX_INITIALIZER,.condition=PTHREAD_COND_INITIALIZER,.runtime=r,.session=s};
    OK(aixr_async_job_set_completion_callback(r,s,j,notified,&notify));
    assert(aixr_async_job_set_completion_callback(r,s,j,notified,&notify)!=AIXR_ASYNC_OK);
    wait_notify(&notify,AIXR_ASYNC_SUCCEEDED);
    aixr_async_job_info_t info;OK(aixr_async_job_wait(r,s,j,30000,&info));
    assert(info.backend==AIXR_ASYNC_VULKAN_SOFTWARE&&info.output_count==1&&info.node_count==0);
    aixr_async_fence_info_t evidence;OK(aixr_async_job_native_fence_info(r,s,j,&evidence));
    assert(evidence.submitted_commands==7&&evidence.submitted_dispatches==3&&evidence.issue_fence_waits==0&&evidence.issue_fence_polls==0);
    assert(evidence.completed_fences==7&&evidence.remaining_pending_commands==0&&evidence.retired_value_events==6);
    aixr_async_result_t fresult;OK(aixr_async_job_take_result(r,s,j,&fresult));
    OK(aixr_async_job_release(r,s,j));OK(aixr_async_session_close(r,s));
    aixr_async_typed_session_config_t tc;OK(aixr_async_typed_session_config_default(r,&tc));
    tc.max_inflight_jobs=2;tc.queue_capacity=2;tc.max_inflight_logical_bytes=4096;
    aixr_async_session_t ts={0};
    OK(aixr_async_typed_vulkan_fence_session_open(r,v.adapter_index,4096,(const uint8_t*)signed_graph,sizeof signed_graph-1,&tc,&f,&ts));
    notify.typed=1;notify.session=ts;clear(&notify);
    OK(aixr_async_typed_submit(r,ts,(const uint8_t*)bad_input,sizeof bad_input-1,&j));
    OK(aixr_async_typed_job_set_completion_callback(r,ts,j,notified,&notify));
    wait_notify(&notify,AIXR_ASYNC_FAILED);
    aixr_async_result_t invalid={0};assert(aixr_async_typed_job_take_result(r,ts,j,&invalid)==AIXR_ASYNC_NO_RESULT);
    OK(aixr_async_typed_job_release(r,ts,j));clear(&notify);
    OK(aixr_async_typed_submit(r,ts,(const uint8_t*)good_input,sizeof good_input-1,&j));
    OK(aixr_async_typed_job_set_completion_callback(r,ts,j,notified,&notify));
    wait_notify(&notify,AIXR_ASYNC_SUCCEEDED);
    aixr_async_result_t iresult;OK(aixr_async_typed_job_take_result(r,ts,j,&iresult));
    OK(aixr_async_typed_job_release(r,ts,j));
    OK(aixr_async_session_close(r,ts));
    /* Complete native admission keeps its strict pending cap; new opt-in
       windowed session honors that cap via actual fence observations. */
    aixr_async_fence_config_t wf={sizeof wf,32,2,1024};
    assert(aixr_async_typed_vulkan_fence_session_open(r,v.adapter_index,4096,(const uint8_t*)signed_graph,sizeof signed_graph-1,&tc,&wf,&ts)!=AIXR_ASYNC_OK);
    OK(aixr_async_typed_vulkan_fence_windowed_session_open(r,v.adapter_index,4096,(const uint8_t*)signed_graph,sizeof signed_graph-1,&tc,&wf,&ts));
    notify.session=ts;clear(&notify);
    OK(aixr_async_typed_submit(r,ts,(const uint8_t*)bad_input,sizeof bad_input-1,&j));
    OK(aixr_async_typed_job_set_completion_callback(r,ts,j,notified,&notify));
    wait_notify(&notify,AIXR_ASYNC_FAILED);
    assert(aixr_async_typed_job_take_result(r,ts,j,&invalid)==AIXR_ASYNC_NO_RESULT);
    OK(aixr_async_typed_job_release(r,ts,j));clear(&notify);
    OK(aixr_async_typed_submit(r,ts,(const uint8_t*)good_input,sizeof good_input-1,&j));
    OK(aixr_async_typed_job_set_completion_callback(r,ts,j,notified,&notify));
    wait_notify(&notify,AIXR_ASYNC_SUCCEEDED);
    aixr_async_result_t wresult;OK(aixr_async_typed_job_take_result(r,ts,j,&wresult));
    OK(aixr_async_typed_job_release(r,ts,j));
    OK(aixr_async_session_close(r,ts));OK(aixr_async_runtime_validate_accounting(r));OK(aixr_async_runtime_destroy(r));
    // Native result and exact fence trace remain owned after runtime teardown.
    OK(aixr_async_result_native_fence_info(fresult,&evidence));
    assert(evidence.submitted_commands==7&&evidence.retired_value_events==6);
    float floats[4];size_t needed=0;OK(aixr_async_result_read_f32(fresult,0,floats,4,&needed));
    const float want[]={0,29,19,65};assert(needed==4&&!memcmp(floats,want,sizeof want));
    OK(aixr_async_typed_result_native_fence_info(iresult,&evidence));
    assert(evidence.submitted_commands==6&&evidence.submitted_dispatches==3&&evidence.issue_fence_waits==0&&evidence.completed_fences==6);
    assert(evidence.retired_value_events==5&&evidence.live_events==1&&evidence.actual_download_bytes==20);
    int64_t ints[2];OK(aixr_async_typed_result_read_i64(iresult,0,ints,2,&needed));
    assert(needed==2&&ints[0]==INT64_C(18014398509481988)&&ints[1]==-INT64_C(18014398509481984));
    OK(aixr_async_typed_result_native_fence_info(wresult,&evidence));
    assert(evidence.submitted_commands==6&&evidence.completed_fences==6&&evidence.peak_pending_commands<=2);
    assert(evidence.issue_fence_waits+evidence.issue_fence_polls>0&&evidence.retired_value_events==5&&evidence.live_events==1);
    OK(aixr_async_typed_result_read_i64(wresult,0,ints,2,&needed));
    assert(needed==2&&ints[0]==INT64_C(18014398509481988)&&ints[1]==-INT64_C(18014398509481984));
    OK(aixr_async_result_release(fresult));OK(aixr_async_typed_result_release(iresult));OK(aixr_async_typed_result_release(wresult));
    assert(!pthread_cond_destroy(&notify.condition));assert(!pthread_mutex_destroy(&notify.mutex));
    printf("C actual native F32+I64 complete/windowed fence results eight exact values, callback success/failure, strict hidden error and owned traces PASS\n");
    return 0;
}
