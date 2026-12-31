#include "reference_values.h"
static void check(int c,const char *expr,int line){
    if(c!=AIXR_ASYNC_OK){
        char msg[256]={0};size_t n=0;aixr_async_last_error_message(msg,sizeof(msg),&n);
        fprintf(stderr,"line %d %s -> %d %s\n",line,expr,c,msg);abort();
    }
}
#define OK(expr) check((expr),#expr,__LINE__)
static size_t make_input(uint8_t *out){
    const char *header="{\"A\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},\"B\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[16,32]}}";
    size_t len=strlen(header),padded=(len+7)&~(size_t)7;assert(8+padded+32<=256);uint64_t n=padded;
    for(unsigned i=0;i<8;++i)out[i]=(uint8_t)(n>>(8*i));
    memcpy(out+8,header,len);memset(out+8+len,' ',padded-len);
    for(size_t i=0;i<8;++i){uint32_t bits;float v=i<4?reference_a[i]:reference_b[i-4];memcpy(&bits,&v,4);
        for(unsigned j=0;j<4;++j)out[8+padded+4*i+j]=(uint8_t)(bits>>(8*j));}
    return 8+padded+32;
}
static void real_async_and_ownership(void){
    aixr_async_runtime_t r={0};aixr_async_session_t a={0},b={0};aixr_async_job_t j={0},k={0};
    aixr_async_config_t config;OK(aixr_async_config_default(&config));assert(config.struct_size==sizeof(config));
    OK(aixr_async_runtime_create(&config,&r));OK(aixr_async_session_open(r,&a));OK(aixr_async_session_open(r,&b));
    OK(aixr_async_runtime_pause(r));
    uint8_t input[256]={0};size_t len=make_input(input);
    OK(aixr_async_submit(r,a,AIXR_ASYNC_CPU,graph_data,sizeof(graph_data)-1,AIXR_ASYNC_SAFETENSORS,input,len,&j));
    OK(aixr_async_submit(r,b,AIXR_ASYNC_CPU,graph_data,sizeof(graph_data)-1,AIXR_ASYNC_JSON,input_data,sizeof(input_data)-1,&k));
    memset(input,0,sizeof(input));aixr_async_job_info_t status={0};
    OK(aixr_async_job_poll(r,a,j,&status));assert(status.phase==AIXR_ASYNC_QUEUED);
    assert(aixr_async_job_poll(r,b,j,&status)==AIXR_ASYNC_FOREIGN);
    assert(aixr_async_job_wait(r,a,j,1,&status)==AIXR_ASYNC_TIMEOUT);
    assert(aixr_async_job_release(r,a,j)==AIXR_ASYNC_NOT_TERMINAL);
    uint32_t cancel=0;OK(aixr_async_job_cancel(r,b,k,&cancel));assert(cancel==AIXR_ASYNC_CANCELLED_QUEUED);
    OK(aixr_async_job_wait(r,b,k,10000,&status));assert(status.phase==AIXR_ASYNC_CANCELLED&&!status.has_started);
    aixr_async_result_t result={0};assert(aixr_async_job_take_result(r,b,k,&result)==AIXR_ASYNC_NO_RESULT);
    OK(aixr_async_job_release(r,b,k));OK(aixr_async_runtime_resume(r));
    OK(aixr_async_job_wait(r,a,j,10000,&status));
    assert(status.phase==AIXR_ASYNC_SUCCEEDED&&status.output_count==2&&status.node_count==2&&status.has_graph_wall);
    OK(aixr_async_job_take_result(r,a,j,&result));aixr_async_result_t unchanged={77};
    assert(aixr_async_job_take_result(r,a,j,&unchanged)==AIXR_ASYNC_ALREADY_TAKEN&&unchanged.token==77);
    OK(aixr_async_job_release(r,a,j));
    OK(aixr_async_session_close(r,a));OK(aixr_async_session_close(r,b));
    OK(aixr_async_runtime_validate_accounting(r));OK(aixr_async_runtime_destroy(r));
    float add[4]={0},mat[4]={0};size_t n=0;char name[64]={0};
    OK(aixr_async_result_output_name(result,0,name,sizeof(name),&n));assert(!strcmp(name,"S"));
    OK(aixr_async_result_read_f32(result,0,add,4,&n));assert(n==4);
    OK(aixr_async_result_read_f32(result,1,mat,4,&n));assert(n==4);
    compare_results("Runtime C native asynchronous SafeTensors input",add,mat);
    aixr_async_output_info_t pi={0};OK(aixr_async_result_output_info(result,1,&pi));
    assert(pi.dtype==AIXR_ASYNC_F32&&pi.rank==2&&pi.logical_bytes==16&&pi.capacity_bytes>=16);
    size_t shape[2]={0};OK(aixr_async_result_output_shape(result,1,shape,2,&n));assert(shape[0]==2&&shape[1]==2);
    OK(aixr_async_result_node_string(result,0,AIXR_ASYNC_NODE_BACKEND,name,sizeof(name),&n));assert(!strcmp(name,"aixr-core native CPU"));
    float small[2]={-1,-1};assert(aixr_async_result_read_f32(result,0,small,2,&n)==AIXR_ASYNC_TOO_SMALL&&n==4);
    assert(small[0]==-1&&small[1]==-1);
    OK(aixr_async_result_release(result));assert(aixr_async_result_release(result)==AIXR_ASYNC_HANDLE);
    assert(aixr_async_job_poll(r,a,j,&status)==AIXR_ASYNC_HANDLE);
}
static void malformed(void){
    aixr_async_runtime_t r={0};aixr_async_session_t s={0};aixr_async_job_t j={123};
    OK(aixr_async_runtime_create(NULL,&r));OK(aixr_async_session_open(r,&s));
    assert(aixr_async_submit(r,s,AIXR_ASYNC_CPU,NULL,1,AIXR_ASYNC_NONE,NULL,0,&j)==AIXR_ASYNC_NULL&&j.token==123);
    assert(aixr_async_submit(r,s,99,graph_data,sizeof(graph_data)-1,AIXR_ASYNC_JSON,input_data,sizeof(input_data)-1,&j)==AIXR_ASYNC_UNSUPPORTED);
    assert(aixr_async_submit(r,s,AIXR_ASYNC_CPU,(const uint8_t *)"{",1,AIXR_ASYNC_NONE,NULL,0,&j)==AIXR_ASYNC_PARSE);
    assert(aixr_async_submit(r,s,AIXR_ASYNC_CPU,graph_data,sizeof(graph_data)-1,AIXR_ASYNC_NONE,NULL,0,&j)==AIXR_ASYNC_VALIDATION);
    aixr_async_runtime_info_t info={0};OK(aixr_async_runtime_info(r,&info));assert(info.inflight==0&&info.event_records==0);
    OK(aixr_async_runtime_destroy(r));
}
int main(void){
    assert(aixr_async_abi_version()==UINT32_C(0x00010000));
    real_async_and_ownership();malformed();
    puts("Native async runtime C harness: real workers, queued cancellation, wait timeout, result ownership, JSON/SafeTensors and stale handles passed");
    return 0;
}
