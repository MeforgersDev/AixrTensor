#define _POSIX_C_SOURCE 200809L
#include "reference_values.h"
#include <pthread.h>
#include <time.h>
#include <sched.h>
static const uint8_t heavy[]=
"{\"version\":1,\"inputs\":[{\"id\":\"a\",\"shape\":[],\"dtype\":\"i64\",\"constant\":{\"dtype\":\"i64\",\"values\":[1]}}],"
"\"nodes\":[{\"id\":\"b\",\"inputs\":[\"a\"],\"op\":{\"kind\":\"broadcast\",\"shape\":[8388608]}},"
"{\"id\":\"c\",\"inputs\":[\"b\"],\"op\":{\"kind\":\"integer_reduce\",\"op\":\"sum\",\"axis\":null,\"overflow\":\"checked\"}}],\"outputs\":[\"c\"]}";
typedef struct {aixr_tgraph_context c;aixr_tgraph_session s;aixr_tgraph_request request;aixr_tgraph_result result;int32_t status;} task;
static void *run_heavy(void *p){
    task *t=p;
    t->status=aixr_tgraph_run_request(t->c,t->s,t->request,(const uint8_t*)"{}",2,UINT64_MAX,&t->result);
    return NULL;
}
static void *run_exact(void *p){
    task *t=p;
    t->status=aixr_tgraph_run_request(t->c,t->s,t->request,input,sizeof input-1,10000,&t->result);
    return NULL;
}
int main(void){
    int64_t sum[4];uint8_t mask[4];own_values(sum,mask);
    aixr_tgraph_context c;assert(aixr_tgraph_context_create(128*1024*1024,&c)==AIXR_TGRAPH_OK);
    aixr_tgraph_session hs,ls;
    assert(aixr_tgraph_session_create(c,1,heavy,sizeof heavy-1,&hs)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_session_create(c,1,graph,sizeof graph-1,&ls)==AIXR_TGRAPH_OK);
    task h={.c=c,.s=hs,.result={999}},l={.c=c,.s=ls,.result={999}};
    assert(aixr_tgraph_request_create(c,hs,&h.request)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_request_create(c,ls,&l.request)==AIXR_TGRAPH_OK);
    pthread_t worker,light;
    assert(pthread_create(&worker,NULL,run_heavy,&h)==0);
    aixr_tgraph_admission_stats a;
    struct timespec start,now;clock_gettime(CLOCK_MONOTONIC,&start);
    do{
        assert(aixr_tgraph_session_admission(c,hs,&a)==AIXR_TGRAPH_OK);
        clock_gettime(CLOCK_MONOTONIC,&now);
        assert(now.tv_sec-start.tv_sec<10);
        sched_yield();
    }while(a.inflight_jobs==0);
    assert(a.active_c_calls==1&&a.reserved_result_bytes==8);
    assert(aixr_tgraph_request_release(c,h.request)==AIXR_TGRAPH_BUSY);
    assert(aixr_tgraph_session_release(c,hs)==AIXR_TGRAPH_BUSY);
    assert(aixr_tgraph_context_release(c)==AIXR_TGRAPH_BUSY);
    assert(pthread_create(&light,NULL,run_exact,&l)==0);
    assert(aixr_tgraph_request_cancel(c,h.request)==AIXR_TGRAPH_OK);
    assert(pthread_join(worker,NULL)==0&&h.status==AIXR_TGRAPH_CANCELLED&&h.result.token==999);
    assert(pthread_join(light,NULL)==0&&l.status==AIXR_TGRAPH_OK);
    size_t required=0;
    assert(aixr_tgraph_output_read(c,l.result,1,AIXR_TGRAPH_I64,sum,sizeof sum,&required)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_output_read(c,l.result,0,AIXR_TGRAPH_BOOL,mask,sizeof mask,&required)==AIXR_TGRAPH_OK);
    assert(memcmp(sum,expected_sum,sizeof sum)==0&&memcmp(mask,expected_bool,sizeof mask)==0);
    uint64_t id=0;uint8_t name[64];
    assert(aixr_tgraph_result_worker(c,l.result,&id,name,sizeof name,&required)==AIXR_TGRAPH_OK&&id>0&&required>1);
    assert(aixr_tgraph_session_admission(c,hs,&a)==AIXR_TGRAPH_OK&&a.active_c_calls==0&&a.inflight_jobs==0&&a.cancelled_jobs==1);
    assert(aixr_tgraph_request_release(c,h.request)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_request_release(c,l.request)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_request_create(c,hs,&h.request)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_run_request(c,hs,h.request,(const uint8_t*)"{}",2,1,&h.result)==AIXR_TGRAPH_TIMEOUT&&h.result.token==999);
    assert(aixr_tgraph_request_release(c,h.request)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_session_release(c,ls)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_output_read(c,l.result,1,AIXR_TGRAPH_I64,sum,sizeof sum,&required)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_result_release(c,l.result)==AIXR_TGRAPH_OK);
    assert(aixr_tgraph_session_release(c,hs)==AIXR_TGRAPH_OK);
    aixr_tgraph_stats stats;assert(aixr_tgraph_context_stats(c,&stats)==AIXR_TGRAPH_OK&&stats.charged_bytes==0);
    assert(aixr_tgraph_context_release(c)==AIXR_TGRAPH_OK);
    puts("native C pthread concurrent request/cancel/timeout/BUSY/result lifetime and exact I64/BOOL PASS");
}
