#ifndef AIXR_REFERENCE_VALUES_H
#define AIXR_REFERENCE_VALUES_H
#include "aixr.h"
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>

static const float reference_a[4]={1,2,3,4};
static const float reference_b[4]={5,6,7,8};
static const float expected_add[4]={6,8,10,12};
static const float expected_matmul[4]={19,22,43,50};
static void own_results(float add[4],float product[4]){
    aixr_context_t c=0;aixr_tensor_t a=0,b=0,s=0,m=0;
    size_t shape[2]={2,2},n=0;
    assert(aixr_context_create(NULL,&c)==AIXR_OK);
    assert(aixr_tensor_create_f32(c,reference_a,4,shape,2,&a)==AIXR_OK);
    assert(aixr_tensor_create_f32(c,reference_b,4,shape,2,&b)==AIXR_OK);
    assert(aixr_tensor_add(c,a,b,&s)==AIXR_OK);
    assert(aixr_tensor_matmul(c,a,b,&m)==AIXR_OK);
    assert(aixr_tensor_read_f32(c,s,add,4,&n)==AIXR_OK&&n==4);
    assert(aixr_tensor_read_f32(c,m,product,4,&n)==AIXR_OK&&n==4);
    assert(aixr_context_destroy(c)==AIXR_OK);
}
static void compare_results(const char *name,const float add[4],const float product[4]){
    float own_add[4],own_product[4];own_results(own_add,own_product);
    for(size_t i=0;i<4;++i){
        assert(fabsf(add[i]-expected_add[i])<1e-6f);
        assert(fabsf(product[i]-expected_matmul[i])<1e-6f);
        assert(fabsf(add[i]-own_add[i])<1e-6f);
        assert(fabsf(product[i]-own_product[i])<1e-6f);
    }
    printf("%s == AixrTensor C == golden: add=[%.0f,%.0f,%.0f,%.0f] matmul=[%.0f,%.0f,%.0f,%.0f]\n",
        name,add[0],add[1],add[2],add[3],product[0],product[1],product[2],product[3]);
}
#endif
