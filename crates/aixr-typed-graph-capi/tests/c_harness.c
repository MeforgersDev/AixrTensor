#include "reference_values.h"
static void scalar_work_preflight(void) {
    static const uint8_t heavy[] =
        "{\"version\":1,\"inputs\":[{\"id\":\"a\",\"shape\":[1000,1000],\"dtype\":\"f32\"},"
        "{\"id\":\"b\",\"shape\":[1000,1000],\"dtype\":\"f32\"}],"
        "\"nodes\":[{\"id\":\"z\",\"inputs\":[\"a\",\"b\"],\"op\":{\"kind\":\"float_matmul\"}}],\"outputs\":[\"z\"]}";
    aixr_tgraph_context ctx = {0};
    assert(aixr_tgraph_context_create(32*1024*1024, &ctx) == AIXR_TGRAPH_OK);
    aixr_tgraph_session handle = {123};
    assert(aixr_tgraph_session_create(ctx, 1, heavy, sizeof heavy-1, &handle) == AIXR_TGRAPH_VALIDATION);
    assert(handle.token == 123);
    size_t need = 0;
    uint8_t error[256] = {0};
    assert(aixr_tgraph_last_error(error, sizeof error, &need) == AIXR_TGRAPH_OK);
    assert(strstr((const char*)error, "scalar work limit") != NULL);
    aixr_tgraph_stats stats;
    assert(aixr_tgraph_context_stats(ctx, &stats) == AIXR_TGRAPH_OK);
    assert(stats.sessions == 0 && stats.results == 0 && stats.charged_bytes == 0);
    assert(aixr_tgraph_context_release(ctx) == AIXR_TGRAPH_OK);
    puts("typed graph C ABI scalar work preflight and clean accounting PASS");
}
int main(void){
    scalar_work_preflight();
    assert(aixr_tgraph_abi_version()==1);
    int64_t sum[4];uint8_t mask[4];
    own_values(sum,mask);
    aixr_tgraph_context c={0},other={0};aixr_tgraph_session s={0};aixr_tgraph_result r={0},sentinel={123};
    assert(aixr_tgraph_context_create(4096,&c)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_context_create(4096,&other)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_session_create(c,2,graph,sizeof graph-1,&s)==AIXR_TGRAPH_UNSUPPORTED);
    assert(aixr_tgraph_session_create(c,1,graph,sizeof graph-1,&s)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_run(other,s,input,sizeof input-1,&sentinel)==AIXR_TGRAPH_HANDLE&&sentinel.token==123);
    assert(aixr_tgraph_run(c,s,input,sizeof input-1,&r)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_run(c,s,(const uint8_t*)"{\"A\":null,\"A\":null}",sizeof("{\"A\":null,\"A\":null}")-1,&sentinel)==AIXR_TGRAPH_PARSE&&sentinel.token==123);
    aixr_tgraph_result_info_t info;
    assert(aixr_tgraph_result_info(c,r,&info)==AIXR_TGRAPH_OK&&info.outputs==2&&info.executed_nodes==2&&info.fallback_used==0);
    aixr_tgraph_output_info_t out;
    assert(aixr_tgraph_output_info(c,r,1,&out)==AIXR_TGRAPH_OK&&out.dtype==AIXR_TGRAPH_I64&&out.rank==2&&out.bytes==32);
    size_t need=0,dims[2];
    uint8_t name[32]={0};
    assert(aixr_tgraph_output_name(c,r,0,name,sizeof name,&need)==AIXR_TGRAPH_OK&&strcmp((char*)name,"G")==0);
    assert(aixr_tgraph_result_device(c,r,name,sizeof name,&need)==AIXR_TGRAPH_OK&&strcmp((char*)name,"cpu:typed_native")==0);
    assert(aixr_tgraph_output_shape(c,r,0,dims,2,&need)==AIXR_TGRAPH_OK&&dims[0]==2&&dims[1]==2&&need==2);
    assert(aixr_tgraph_output_read(c,r,1,AIXR_TGRAPH_F64,sum,sizeof sum,&need)==AIXR_TGRAPH_DTYPE);
    assert(aixr_tgraph_output_read(c,r,1,AIXR_TGRAPH_I64,NULL,0,&need)==AIXR_TGRAPH_OK&&need==32);
    sum[0]=123;
    assert(aixr_tgraph_output_read(c,r,1,AIXR_TGRAPH_I64,sum,8,&need)==AIXR_TGRAPH_SMALL&&sum[0]==123&&need==32);
    assert(aixr_tgraph_session_release(c,s)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_output_read(c,r,1,AIXR_TGRAPH_I64,sum,sizeof sum,&need)==AIXR_TGRAPH_OK&&sum[0]==INT64_C(9007199254740994));
    assert(aixr_tgraph_result_release(other,r)==AIXR_TGRAPH_HANDLE);
    assert(aixr_tgraph_result_release(c,r)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_result_release(c,r)==AIXR_TGRAPH_HANDLE);
    aixr_tgraph_stats stat;
    assert(aixr_tgraph_context_stats(c,&stat)==AIXR_TGRAPH_OK&&stat.sessions==0&&stat.results==0&&stat.charged_bytes==0);
    assert(aixr_tgraph_context_release(c)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_context_release(other)==AIXR_TGRAPH_OK);
    puts("typed graph C ABI native I64 Add and BOOL Greater, lifetime, limits and exact reads PASS");
    return 0;
}
