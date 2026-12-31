#ifndef AIXR_ASYNC_REFERENCE_VALUES_H
#define AIXR_ASYNC_REFERENCE_VALUES_H
#include "aixr_async.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const float reference_a[4]={1,2,3,4},reference_b[4]={5,6,7,8};
static const float expected_add[4]={6,8,10,12},expected_matmul[4]={19,22,43,50};
static const uint8_t graph_data[]="{\"version\":1,\"inputs\":[{\"id\":\"A\",\"shape\":[2,2],\"dtype\":\"f32\"},{\"id\":\"B\",\"shape\":[2,2],\"dtype\":\"f32\"}],\"nodes\":[{\"id\":\"M\",\"op\":\"matmul\",\"inputs\":[\"A\",\"B\"]},{\"id\":\"S\",\"op\":\"add\",\"inputs\":[\"A\",\"B\"]}],\"outputs\":[\"S\",\"M\"]}";
static const uint8_t input_data[]="{\"A\":{\"shape\":[2,2],\"dtype\":\"f32\",\"data\":[1,2,3,4]},\"B\":{\"shape\":[2,2],\"dtype\":\"f32\",\"data\":[5,6,7,8]}}";
static void own_results(float add[4],float product[4]){
    aixr_async_runtime_t r={0};aixr_async_session_t s={0};aixr_async_job_t j={0};aixr_async_result_t o={0};
    assert(aixr_async_runtime_create(NULL,&r)==AIXR_ASYNC_OK);
    assert(aixr_async_session_open(r,&s)==AIXR_ASYNC_OK);
    assert(aixr_async_submit(r,s,AIXR_ASYNC_CPU,graph_data,sizeof(graph_data)-1,AIXR_ASYNC_JSON,input_data,sizeof(input_data)-1,&j)==AIXR_ASYNC_OK);
    aixr_async_job_info_t status={0};assert(aixr_async_job_wait(r,s,j,10000,&status)==AIXR_ASYNC_OK);
    assert(status.phase==AIXR_ASYNC_SUCCEEDED);
    assert(aixr_async_job_take_result(r,s,j,&o)==AIXR_ASYNC_OK);
    assert(aixr_async_job_release(r,s,j)==AIXR_ASYNC_OK);
    assert(aixr_async_session_close(r,s)==AIXR_ASYNC_OK);
    assert(aixr_async_runtime_destroy(r)==AIXR_ASYNC_OK);
    size_t n=0;assert(aixr_async_result_read_f32(o,0,add,4,&n)==AIXR_ASYNC_OK&&n==4);
    assert(aixr_async_result_read_f32(o,1,product,4,&n)==AIXR_ASYNC_OK&&n==4);
    assert(aixr_async_result_release(o)==AIXR_ASYNC_OK);
}
static void compare_results(const char *name,const float add[4],const float product[4]){
    float a[4],m[4];own_results(a,m);
    for(size_t i=0;i<4;++i){
        assert(fabsf(add[i]-expected_add[i])<1e-6f);assert(fabsf(product[i]-expected_matmul[i])<1e-6f);
        assert(fabsf(add[i]-a[i])<1e-6f);assert(fabsf(product[i]-m[i])<1e-6f);
    }
    printf("%s == AixrTensor async C session == golden: add=[%.0f,%.0f,%.0f,%.0f] matmul=[%.0f,%.0f,%.0f,%.0f]\n",
        name,add[0],add[1],add[2],add[3],product[0],product[1],product[2],product[3]);
}
#endif
