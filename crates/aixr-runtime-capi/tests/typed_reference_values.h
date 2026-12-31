#ifndef AIXR_ASYNC_TYPED_REFERENCE_VALUES_H
#define AIXR_ASYNC_TYPED_REFERENCE_VALUES_H
#include "aixr_async.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* Same logical model as independent native ORT comparison: exact I64 Add
 * and Greater, including >2^53 and the largest representable result. */
static const uint8_t pair_graph[]=
    "{\"version\":1,\"inputs\":[{\"id\":\"A\",\"shape\":[2,2],\"dtype\":\"i64\"},{\"id\":\"B\",\"shape\":[2,2],\"dtype\":\"i64\"}],"
    "\"nodes\":[{\"id\":\"S\",\"inputs\":[\"A\",\"B\"],\"op\":{\"kind\":\"integer_binary\",\"op\":\"add\",\"overflow\":\"checked\"}},"
    "{\"id\":\"G\",\"inputs\":[\"A\",\"B\"],\"op\":{\"kind\":\"compare\",\"op\":\"gt\"}}],\"outputs\":[\"G\",\"S\"]}";
static const uint8_t pair_input[]="{\"A\":{\"shape\":[2,2],\"data\":{\"dtype\":\"i64\",\"values\":[9007199254740993,-4,0,9223372036854775806]}},"
    "\"B\":{\"shape\":[2,2],\"data\":{\"dtype\":\"i64\",\"values\":[1,5,-7,1]}}}";
static const int64_t pair_expected_sum[]={INT64_C(9007199254740994),1,-7,INT64_MAX};
static const uint8_t pair_expected_bool[]={1,0,1,1};
static inline void typed_check(int status,const char *expr,int line) {
    if(status!=AIXR_ASYNC_OK) {
        char err[512]={0};size_t need=0;
        aixr_async_last_error_message(err,sizeof err,&need);
        fprintf(stderr,"line %d: %s -> %d (%s; needed=%zu)\n",line,expr,status,err,need);
        abort();
    }
}
#define TYPED_OK(expr) typed_check((expr),#expr,__LINE__)
#endif
