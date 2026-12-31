#ifndef AIXR_TGRAPH_REFERENCE_VALUES_H
#define AIXR_TGRAPH_REFERENCE_VALUES_H
#include "aixr_tgraph.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static const uint8_t graph[]=
    "{\"version\":1,\"inputs\":[{\"id\":\"A\",\"shape\":[2,2],\"dtype\":\"i64\"},{\"id\":\"B\",\"shape\":[2,2],\"dtype\":\"i64\"}],"
    "\"nodes\":[{\"id\":\"S\",\"inputs\":[\"A\",\"B\"],\"op\":{\"kind\":\"integer_binary\",\"op\":\"add\",\"overflow\":\"checked\"}},"
    "{\"id\":\"G\",\"inputs\":[\"A\",\"B\"],\"op\":{\"kind\":\"compare\",\"op\":\"gt\"}}],\"outputs\":[\"G\",\"S\"]}";
static const uint8_t input[]="{\"A\":{\"shape\":[2,2],\"data\":{\"dtype\":\"i64\",\"values\":[9007199254740993,-4,0,9223372036854775806]}},"
    "\"B\":{\"shape\":[2,2],\"data\":{\"dtype\":\"i64\",\"values\":[1,5,-7,1]}}}";
static const int64_t expected_sum[]={INT64_C(9007199254740994),1,-7,INT64_MAX};
static const uint8_t expected_bool[]={1,0,1,1};
static void own_values(int64_t sum[4],uint8_t mask[4]){
    aixr_tgraph_context c={0};aixr_tgraph_session s={0};aixr_tgraph_result r={0};
    assert(aixr_tgraph_context_create(4096,&c)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_session_create(c,AIXR_TGRAPH_NATIVE_CPU,graph,sizeof graph-1,&s)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_run(c,s,input,sizeof input-1,&r)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_session_release(c,s)==AIXR_TGRAPH_OK);
    size_t required=0;
    assert(aixr_tgraph_output_read(c,r,0,AIXR_TGRAPH_BOOL,mask,4,&required)==AIXR_TGRAPH_OK&&required==4);
    assert(aixr_tgraph_output_read(c,r,1,AIXR_TGRAPH_I64,sum,4*sizeof(int64_t),&required)==AIXR_TGRAPH_OK&&required==32);
    assert(memcmp(sum,expected_sum,32)==0&&memcmp(mask,expected_bool,4)==0);
    assert(aixr_tgraph_result_release(c,r)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_context_release(c)==AIXR_TGRAPH_OK);
}
#endif
