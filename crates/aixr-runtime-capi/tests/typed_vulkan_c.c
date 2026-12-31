#include "aixr_async.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#define OK(call) do { aixr_async_status_t code=(call); if(code != AIXR_ASYNC_OK) {\
    char msg[1024];size_t n=0; (void)aixr_async_last_error_message(msg,sizeof msg,&n);\
    fprintf(stderr,"%s -> %d: %s\n",#call,(int)code,msg);abort(); } } while(0)

static const char graph[] =
"{\"version\":1,\"inputs\":["
"{\"id\":\"x\",\"shape\":[2,1],\"dtype\":\"i32\"},"
"{\"id\":\"y\",\"shape\":[1,2],\"dtype\":\"i32\",\"constant\":{\"dtype\":\"i32\",\"values\":[1,-1]}},"
"{\"id\":\"u\",\"shape\":[2],\"dtype\":\"u8\",\"constant\":{\"dtype\":\"u8\",\"values\":[255,0]}},"
"{\"id\":\"v\",\"shape\":[],\"dtype\":\"u8\",\"constant\":{\"dtype\":\"u8\",\"values\":[1]}}],"
"\"nodes\":["
"{\"id\":\"sum\",\"inputs\":[\"x\",\"y\"],\"op\":{\"kind\":\"integer_binary\",\"op\":\"add\",\"overflow\":\"checked\"}},"
"{\"id\":\"mask\",\"inputs\":[\"sum\",\"y\"],\"op\":{\"kind\":\"compare\",\"op\":\"gt\"}},"
"{\"id\":\"sat\",\"inputs\":[\"u\",\"v\"],\"op\":{\"kind\":\"integer_binary\",\"op\":\"add\",\"overflow\":\"saturating\"}}],"
"\"outputs\":[\"sum\",\"mask\",\"sat\"]}";
static const char input[] =
"{\"x\":{\"shape\":[2,1],\"data\":{\"dtype\":\"i32\",\"values\":[16777217,-16777217]}}}";
static const char overflow_input[] =
"{\"x\":{\"shape\":[2,1],\"data\":{\"dtype\":\"i32\",\"values\":[2147483647,-16777217]}}}";
static aixr_async_job_t submit(aixr_async_runtime_t r,aixr_async_session_t s,const char *p) {
    aixr_async_job_t j={0};
    OK(aixr_async_typed_submit(r,s,(const uint8_t*)p,strlen(p),&j));
    assert(j.token!=0);
    return j;
}
int main(void) {
    const char *uuid=getenv("AIXR_TYPED_VULKAN_TEST_UUID");
    assert(uuid && strlen(uuid)==32);
    const char *index=getenv("AIXR_VULKAN_TEST_DEVICE");
    aixr_async_typed_vulkan_config_t v={0};
    v.struct_size=sizeof v;
    v.adapter_index=index ? (size_t)strtoul(index,NULL,10) : 0;
    for(size_t i=0;i<16;i++){unsigned byte;assert(sscanf(uuid+i*2,"%2x",&byte)==1);v.expected_uuid[i]=(uint8_t)byte;}
    v.allow_software=1;v.max_inflight=2;v.max_contexts=1;
    v.max_device_bytes_per_context=4u<<20;
    v.max_staging_bytes_per_context=4u<<20;
    v.max_total_bytes_per_context=8u<<20;
    v.max_allocations_per_context=256;
    aixr_async_config_t c;OK(aixr_async_config_default(&c));
    aixr_async_runtime_t r={0};
    // Zero UUID and wrong ABI size cannot open anything.
    aixr_async_typed_vulkan_config_t invalid=v;
    memset(invalid.expected_uuid,0,sizeof invalid.expected_uuid);
    assert(aixr_async_typed_vulkan_runtime_create(&c,&invalid,&r)==AIXR_ASYNC_INVALID);
    assert(r.token==0);
    invalid=v;invalid.struct_size--;
    assert(aixr_async_typed_vulkan_runtime_create(&c,&invalid,&r)==AIXR_ASYNC_ABI_MISMATCH);
    assert(r.token==0);
    OK(aixr_async_typed_vulkan_runtime_create(&c,&v,&r));
    aixr_async_typed_session_config_t sc;
    OK(aixr_async_typed_session_config_default(r,&sc));
    sc.max_inflight_jobs=2;sc.queue_capacity=2;
    sc.max_inflight_logical_bytes=4096;
    aixr_async_session_t s={0};
    assert(aixr_async_typed_vulkan_session_open(r,v.adapter_index,4,(const uint8_t*)graph,sizeof graph-1,&sc,&s)==AIXR_ASYNC_UNSUPPORTED);
    assert(s.token==0);
    OK(aixr_async_typed_vulkan_session_open(r,v.adapter_index,4096,(const uint8_t*)graph,sizeof graph-1,&sc,&s));
    // Queued cancellation leaves no device work or logical reservation; CPU
    // and Vulkan handles use the same public job APIs.
    OK(aixr_async_runtime_pause(r));
    aixr_async_job_t j=submit(r,s,input);
    aixr_async_typed_job_info_t info;
    OK(aixr_async_typed_job_poll(r,s,j,&info));
    assert(info.phase==AIXR_ASYNC_QUEUED && info.backend==AIXR_ASYNC_TYPED_VULKAN_SOFTWARE);
    uint32_t action=0;
    OK(aixr_async_typed_job_cancel(r,s,j,&action));assert(action==AIXR_ASYNC_CANCELLED_QUEUED);
    OK(aixr_async_typed_job_poll(r,s,j,&info));
    assert(info.phase==AIXR_ASYNC_CANCELLED && !info.retained_charge_bytes);
    OK(aixr_async_typed_job_release(r,s,j));
    OK(aixr_async_runtime_resume(r));
    j=submit(r,s,overflow_input);
    OK(aixr_async_typed_job_wait(r,s,j,30000,&info));
    assert(info.phase==AIXR_ASYNC_FAILED && !info.result_available && !info.retained_charge_bytes);
    OK(aixr_async_typed_job_release(r,s,j));
    j=submit(r,s,input);
    OK(aixr_async_typed_job_wait(r,s,j,30000,&info));
    assert(info.phase==AIXR_ASYNC_SUCCEEDED && info.backend==AIXR_ASYNC_TYPED_VULKAN_SOFTWARE);
    aixr_async_result_t result={0};
    OK(aixr_async_typed_job_take_result(r,s,j,&result));
    OK(aixr_async_typed_job_release(r,s,j));
    OK(aixr_async_session_close(r,s));
    const char g64[]="{\"version\":1,\"inputs\":[{\"id\":\"x\",\"shape\":[3],\"dtype\":\"i64\","
        "\"constant\":{\"dtype\":\"i64\",\"values\":[9007199254740993,-9007199254740993,9223372036854775807]}},"
        "{\"id\":\"one\",\"shape\":[],\"dtype\":\"i64\",\"constant\":{\"dtype\":\"i64\",\"values\":[1]}}],"
        "\"nodes\":[{\"id\":\"y\",\"inputs\":[\"x\",\"one\"],"
        "\"op\":{\"kind\":\"integer_binary\",\"op\":\"add\",\"overflow\":\"wrapping\"}}],\"outputs\":[\"y\"]}";
    aixr_async_session_t s64={0};
    OK(aixr_async_typed_vulkan_session_open(r,v.adapter_index,4096,(const uint8_t*)g64,sizeof g64-1,&sc,&s64));
    aixr_async_job_t j64=submit(r,s64,"{}");
    OK(aixr_async_typed_job_wait(r,s64,j64,30000,&info));assert(info.phase==AIXR_ASYNC_SUCCEEDED);
    aixr_async_result_t result64={0};
    OK(aixr_async_typed_job_take_result(r,s64,j64,&result64));
    OK(aixr_async_typed_job_release(r,s64,j64));
    OK(aixr_async_session_close(r,s64));
    OK(aixr_async_runtime_validate_accounting(r));
    OK(aixr_async_runtime_destroy(r));
    // Actual taken result and native trace remain available after teardown.
    aixr_async_typed_result_info_t report;
    OK(aixr_async_typed_result_info(result,&report));
    assert(report.dispatch.backend==AIXR_ASYNC_TYPED_VULKAN_SOFTWARE && !report.fallback_used && report.executed_nodes==3);
    aixr_async_typed_vulkan_result_info_t trace;
    OK(aixr_async_typed_vulkan_result_info(result,&trace));
    assert(trace.backend==AIXR_ASYNC_TYPED_VULKAN_SOFTWARE);
    assert(trace.adapter_index==v.adapter_index && !memcmp(trace.adapter_uuid,v.expected_uuid,16));
    assert(trace.dispatches==3 && trace.context_job_id==2);
    assert(trace.tensor_upload_bytes==28 && trace.validation_download_bytes==4);
    assert(trace.download_bytes==44 && trace.submissions>=3);
    int32_t values[4];uint8_t mask[4],sat[2];size_t n=0;
    OK(aixr_async_typed_result_read_i32(result,0,values,4,&n));assert(n==4);
    int32_t expected[]={16777218,16777216,-16777216,-16777218};
    assert(!memcmp(values,expected,sizeof values));
    OK(aixr_async_typed_result_read_bool(result,1,mask,4,&n));
    assert(n==4 && mask[0]==1 && mask[1]==1 && mask[2]==0 && mask[3]==0);
    OK(aixr_async_typed_result_read_u8(result,2,sat,2,&n));
    assert(n==2 && sat[0]==255 && sat[1]==1);
    int64_t exact64[3];
    OK(aixr_async_typed_result_read_i64(result64,0,exact64,3,&n));
    assert(n==3 && exact64[0]==INT64_C(9007199254740994) && exact64[1]==-INT64_C(9007199254740992) && exact64[2]==INT64_MIN);
    aixr_async_typed_vulkan_result_info_t trace64;
    OK(aixr_async_typed_vulkan_result_info(result64,&trace64));
    assert(trace64.dispatches==1&&trace64.context_job_id==3&&trace64.tensor_upload_bytes==32&&trace64.download_bytes==24);
    OK(aixr_async_typed_result_release(result64));
    printf("C shaderInt64: 3 exact native values including 2^53+1 and INT64_MIN; 32-byte upload, 24-byte result\n");
    OK(aixr_async_typed_result_release(result));
    printf("C typed Vulkan: exact 10 elements, native dispatches=%llu upload=%lluB download=%lluB validated=%lluB; no fallback\n",
        (unsigned long long)trace.dispatches,(unsigned long long)trace.tensor_upload_bytes,
        (unsigned long long)trace.download_bytes,(unsigned long long)trace.validation_download_bytes);
    return 0;
}
