#include "reference_values.h"
#include <stdint.h>
static void check(int status,const char *expr,int line){
    if(status!=AIXR_GRAPH_OK){
        char message[256]={0};size_t needed=0;aixr_graph_last_error_message(message,sizeof(message),&needed);
        fprintf(stderr,"line %d %s -> %d: %s\n",line,expr,status,message);abort();
    }
}
#define OK(x) check((x),#x,__LINE__)
static size_t make_safetensor(uint8_t *out,const char *name,const float data[4]){
    char header[128];int n=snprintf(header,sizeof(header),"{\"%s\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}",name);
    assert(n>0&&(size_t)n<sizeof(header));
    size_t padded=((size_t)n+7)&~(size_t)7;assert(padded+24<=256);
    uint64_t size=padded;
    for(unsigned i=0;i<8;++i)out[i]=(uint8_t)(size>>(8*i));
    memcpy(out+8,header,(size_t)n);memset(out+8+n,' ',padded-(size_t)n);
    for(size_t i=0;i<4;++i){uint32_t bits;memcpy(&bits,&data[i],4);for(unsigned j=0;j<4;++j)out[8+padded+4*i+j]=(uint8_t)(bits>>(8*j));}
    return 8+padded+16;
}
static void run_and_check(void){
    uint8_t w[256]={0},x[256]={0};
    size_t wlen=make_safetensor(w,"B",reference_b),xlen=make_safetensor(x,"A",reference_a);
    aixr_graph_session_t s={0};aixr_graph_result_t r={0};
    OK(aixr_graph_session_create(graph_bytes,sizeof(graph_bytes)-1,AIXR_GRAPH_FORMAT_SAFETENSORS,w,wlen,NULL,&s));
    memset(w,0,sizeof(w)); /* parsed immutable weights are owned */
    aixr_graph_session_info_t si={0};OK(aixr_graph_session_info(s,&si));
    assert(si.input_count==2&&si.required_input_count==1&&si.output_count==2&&si.node_count==2);
    char name[16]={0};size_t n=0;OK(aixr_graph_session_input_name(s,0,name,sizeof(name),&n));assert(n==2&&!strcmp(name,"A"));
    aixr_graph_port_info_t pi={0};OK(aixr_graph_session_input_info(s,0,&pi));
    assert(pi.dtype==AIXR_GRAPH_F32&&pi.rank==2&&pi.elements==4&&pi.logical_bytes==16);
    size_t shape[2]={0};OK(aixr_graph_session_input_shape(s,0,shape,2,&n));assert(n==2&&shape[0]==2&&shape[1]==2);
    OK(aixr_graph_session_run(s,AIXR_GRAPH_NATIVE_CPU,AIXR_GRAPH_FORMAT_SAFETENSORS,x,xlen,&r));
    memset(x,0,sizeof(x));
    OK(aixr_graph_session_release(s));assert(aixr_graph_session_release(s)==AIXR_GRAPH_HANDLE);
    aixr_graph_result_info_t ri={0};OK(aixr_graph_result_info(r,&ri));
    assert(ri.backend==AIXR_GRAPH_NATIVE_CPU&&!ri.fallback_used&&ri.output_count==2&&ri.node_count==2&&ri.logical_output_bytes==32);
    float add[4]={0},product[4]={0};
    OK(aixr_graph_result_output_name(r,0,name,sizeof(name),&n));assert(!strcmp(name,"M"));
    OK(aixr_graph_result_read_f32(r,0,product,4,&n));assert(n==4);
    OK(aixr_graph_result_read_f32(r,1,add,4,&n));assert(n==4);
    compare_results("Graph C SafeTensors input",add,product);
    const float sentinel[2]={-1,-1};float untouched[2];memcpy(untouched,sentinel,sizeof(untouched));
    assert(aixr_graph_result_read_f32(r,0,untouched,2,&n)==AIXR_GRAPH_TOO_SMALL&&n==4);
    assert(untouched[0]==-1&&untouched[1]==-1);
    assert(aixr_graph_result_read_f64(r,0,NULL,0,&n)==AIXR_GRAPH_DTYPE);
    OK(aixr_graph_result_trace(r,NULL,0,&n));assert(n==ri.trace_bytes);
    char *trace=calloc(n+1,1);assert(trace);
    OK(aixr_graph_result_trace(r,(uint8_t*)trace,n,&n));
    assert(strstr(trace,"aixr-core native CPU")&&strstr(trace,"host_wall_cpu_operator"));free(trace);
    OK(aixr_graph_result_data(r,AIXR_GRAPH_FORMAT_JSON,NULL,0,&n));
    char *json=calloc(n+1,1);assert(json);OK(aixr_graph_result_data(r,AIXR_GRAPH_FORMAT_JSON,(uint8_t*)json,n,&n));
    assert(strstr(json,"\"M\"")&&strstr(json,"\"S\""));free(json);
    OK(aixr_graph_result_data(r,AIXR_GRAPH_FORMAT_SAFETENSORS,NULL,0,&n));assert(n>40);
    uint8_t *encoded=malloc(n);assert(encoded);OK(aixr_graph_result_data(r,AIXR_GRAPH_FORMAT_SAFETENSORS,encoded,n,&n));
    uint64_t header_len=0;for(unsigned i=0;i<8;++i)header_len|=(uint64_t)encoded[i]<<(8*i);
    assert(n==header_len+8+32);free(encoded);
    OK(aixr_graph_result_release(r));assert(aixr_graph_result_release(r)==AIXR_GRAPH_HANDLE);
}
static void errors(void){
    aixr_graph_session_t s={123};aixr_graph_result_t r={99};
    assert(aixr_graph_session_create(NULL,1,0,NULL,0,NULL,&s)==AIXR_GRAPH_NULL&&s.token==123);
    assert(aixr_graph_session_create((const uint8_t*)"{",1,0,NULL,0,NULL,&s)==AIXR_GRAPH_PARSE);
    uint8_t truncated[3]={0};
    assert(aixr_graph_session_create(graph_bytes,sizeof(graph_bytes)-1,AIXR_GRAPH_FORMAT_SAFETENSORS,truncated,3,NULL,&s)==AIXR_GRAPH_VALIDATION);
    aixr_graph_config_t config;OK(aixr_graph_config_default(&config));assert(config.struct_size==sizeof(config));
    config.max_graph_bytes=8;assert(aixr_graph_session_create(graph_bytes,sizeof(graph_bytes)-1,0,NULL,0,&config,&s)==AIXR_GRAPH_LIMIT);
    OK(aixr_graph_config_default(&config));config.struct_size--;
    assert(aixr_graph_session_create(graph_bytes,sizeof(graph_bytes)-1,0,NULL,0,&config,&s)==AIXR_GRAPH_ABI_MISMATCH);
    OK(aixr_graph_session_create(graph_bytes,sizeof(graph_bytes)-1,AIXR_GRAPH_FORMAT_JSON,weights_json,sizeof(weights_json)-1,NULL,&s));
    assert(aixr_graph_session_run(s,99,AIXR_GRAPH_FORMAT_JSON,input_json,sizeof(input_json)-1,&r)==AIXR_GRAPH_UNSUPPORTED&&r.token==99);
    assert(aixr_graph_session_run(s,AIXR_GRAPH_NATIVE_CPU,AIXR_GRAPH_FORMAT_JSON,weights_json,sizeof(weights_json)-1,&r)==AIXR_GRAPH_VALIDATION);
    assert(aixr_graph_session_run(s,AIXR_GRAPH_NATIVE_CPU,AIXR_GRAPH_FORMAT_NONE,NULL,0,&r)==AIXR_GRAPH_VALIDATION);
    OK(aixr_graph_session_release(s));assert(aixr_graph_session_run(s,1,0,NULL,0,&r)==AIXR_GRAPH_HANDLE);
    size_t n=0;OK(aixr_graph_last_error_message(NULL,0,&n));assert(n>1);
    char msg[128]={0};OK(aixr_graph_last_error_message(msg,sizeof(msg),&n));assert(strstr(msg,"session"));
    aixr_graph_registry_info_t stats={0};OK(aixr_graph_registry_info(&stats));assert(!stats.sessions&&!stats.results&&!stats.inflight&&!stats.logical_charge_bytes);
}
int main(void){
    assert(aixr_graph_abi_version()==UINT32_C(0x00010000));run_and_check();errors();
    puts("Native graph C harness: ownership, JSON/SafeTensors, exact outputs, trace, stale handles and bounds passed");
    return 0;
}
