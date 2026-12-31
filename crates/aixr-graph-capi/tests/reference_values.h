#ifndef AIXR_GRAPH_REFERENCE_VALUES_H
#define AIXR_GRAPH_REFERENCE_VALUES_H
#include "aixr_graph.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const uint8_t graph_bytes[]="{\"version\":1,\"inputs\":[{\"id\":\"A\",\"shape\":[2,2],\"dtype\":\"f32\"},{\"id\":\"B\",\"shape\":[2,2],\"dtype\":\"f32\"}],\"nodes\":[{\"id\":\"S\",\"op\":\"add\",\"inputs\":[\"A\",\"B\"]},{\"id\":\"M\",\"op\":\"matmul\",\"inputs\":[\"A\",\"B\"]}],\"outputs\":[\"M\",\"S\"]}";
static const uint8_t weights_json[]="{\"B\":{\"shape\":[2,2],\"dtype\":\"f32\",\"data\":[5,6,7,8]}}";
static const uint8_t input_json[]="{\"A\":{\"shape\":[2,2],\"dtype\":\"f32\",\"data\":[1,2,3,4]}}";
static const float reference_a[4]={1,2,3,4},reference_b[4]={5,6,7,8};
static const float expected_add[4]={6,8,10,12},expected_matmul[4]={19,22,43,50};
static void own_results(float add[4],float product[4]){
    aixr_graph_session_t s={0};aixr_graph_result_t r={0};size_t n=0;
    assert(aixr_graph_session_create(graph_bytes,sizeof(graph_bytes)-1,AIXR_GRAPH_FORMAT_JSON,
        weights_json,sizeof(weights_json)-1,NULL,&s)==AIXR_GRAPH_OK);
    assert(aixr_graph_session_run(s,AIXR_GRAPH_NATIVE_CPU,AIXR_GRAPH_FORMAT_JSON,input_json,sizeof(input_json)-1,&r)==AIXR_GRAPH_OK);
    assert(aixr_graph_session_release(s)==AIXR_GRAPH_OK);
    assert(aixr_graph_result_read_f32(r,0,product,4,&n)==AIXR_GRAPH_OK&&n==4);
    assert(aixr_graph_result_read_f32(r,1,add,4,&n)==AIXR_GRAPH_OK&&n==4);
    assert(aixr_graph_result_release(r)==AIXR_GRAPH_OK);
}
static void compare_results(const char *name,const float add[4],const float product[4]){
    float own_add[4],own_product[4];own_results(own_add,own_product);
    for(size_t i=0;i<4;++i){
        assert(fabsf(add[i]-expected_add[i])<1e-6f);assert(fabsf(product[i]-expected_matmul[i])<1e-6f);
        assert(fabsf(add[i]-own_add[i])<1e-6f);assert(fabsf(product[i]-own_product[i])<1e-6f);
    }
    printf("%s == AixrTensor graph C session == golden: add=[%.0f,%.0f,%.0f,%.0f] matmul=[%.0f,%.0f,%.0f,%.0f]\n",
        name,add[0],add[1],add[2],add[3],product[0],product[1],product[2],product[3]);
}
#endif
