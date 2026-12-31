#include "aixr_prepared_cpu.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef AIXR_COMPARE_ORT
#include "prepared_cpu_ort.h"
#endif
static void check(int status,const char *expr,int line){
 if(status!=AIXR_ASYNC_OK){char error[512]={0};size_t n=0;aixr_async_last_error_message(error,sizeof(error),&n);fprintf(stderr,"%d %s: %d %s\n",line,expr,status,error);abort();}
}
#define OK(x) check((x),#x,__LINE__)
#define GRAPH_HELPER(NAME,A,B) static const char NAME[]= \
 "{\"version\":1,\"inputs\":[" \
 "{\"id\":\"a\",\"shape\":[2,3],\"dtype\":\"f32\",\"data\":" A "}," \
 "{\"id\":\"b\",\"shape\":[3,2],\"dtype\":\"f32\",\"data\":[2,-1,0,3,-2,1]}," \
 "{\"id\":\"bias\",\"shape\":[2],\"dtype\":\"f32\",\"data\":" B "}," \
 "{\"id\":\"scale\",\"shape\":[],\"dtype\":\"f32\",\"data\":[-1.5]}]," \
 "\"nodes\":[{\"id\":\"p\",\"op\":\"matmul\",\"inputs\":[\"a\",\"b\"]}," \
 "{\"id\":\"q\",\"op\":\"add\",\"inputs\":[\"p\",\"bias\"]}," \
 "{\"id\":\"s\",\"op\":\"mul\",\"inputs\":[\"q\",\"scale\"]}," \
 "{\"id\":\"z\",\"op\":\"relu\",\"inputs\":[\"s\"]}],\"outputs\":[\"z\"]}"
GRAPH_HELPER(graph1,"[1,2,3,-1,0,2]","[5,-4]");
GRAPH_HELPER(graph2,"[-3,2,3,-1,0,2]","[5,-4]");
GRAPH_HELPER(graph3,"[-3,2,3,-1,0,2]","[8,-4]");
static aixr_async_result_t run(aixr_async_runtime_t r,aixr_async_session_t s,const char *graph,
 const float *a,const float *bias,int hit,int misses,
 aixr_prepared_cpu_evidence_v1_t *e){
 aixr_async_job_t job={0};aixr_async_job_info_t status={0};
 OK(aixr_async_runtime_pause(r));
 OK(aixr_async_submit(r,s,AIXR_ASYNC_CPU,(const uint8_t*)graph,strlen(graph),AIXR_ASYNC_NONE,NULL,0,&job));
 e->struct_size=77;
 assert(aixr_async_prepared_cpu_job_evidence_v1(r,s,job,e)==AIXR_ASYNC_NOT_TERMINAL&&e->struct_size==77);
 OK(aixr_async_runtime_resume(r));OK(aixr_async_job_wait(r,s,job,10000,&status));
 assert(status.phase==AIXR_ASYNC_SUCCEEDED&&status.node_count==1);
 OK(aixr_async_prepared_cpu_job_evidence_v1(r,s,job,e));
 assert(e->struct_size==sizeof(*e)&&e->prepared_hit==(uint32_t)hit);
 assert(e->resident_rhs_allocations_this_job==(size_t)!hit&&e->resident_rhs_capacity_bytes==96);
 assert(e->fused_post_ops==3&&e->fused_post_op_values==12&&e->epilogue_constant_capacity_bytes==24);
 assert(e->tiles_executed==2&&e->tuner_misses==(size_t)misses&&e->tuner_hits==(size_t)(2-misses));
 assert(e->tuned_single_row_tiles+e->tuned_multirow_tiles+e->tuned_blocked_tiles==2);
 assert(e->tuner_peak_trial_capacity_bytes==(size_t)(misses?16:0));
 aixr_async_result_t result={0};OK(aixr_async_job_take_result(r,s,job,&result));
 float actual[4]={0},expected[4]={0};size_t count=0;
 OK(aixr_async_result_read_f32(result,0,actual,4,&count));
 assert(count==4);
 const float b[]={2,-1,0,3,-2,1};
 for(size_t i=0;i<2;i++)for(size_t j=0;j<2;j++){
  float x=0;for(size_t p=0;p<3;p++){x+=a[3*i+p]*b[2*p+j];}
  x=(x+bias[j])*(-1.5f);expected[2*i+j]=x<=0?0:x;
 }
 assert(!memcmp(actual,expected,sizeof(actual)));
#ifdef AIXR_COMPARE_ORT
 ref_compare(a,bias,actual);
#endif
 OK(aixr_async_job_release(r,s,job));assert(aixr_async_prepared_cpu_job_evidence_v1(r,s,job,e)==AIXR_ASYNC_HANDLE);
 return result;
}
int main(void){
#ifdef AIXR_COMPARE_ORT
 ref_open();
#endif
 aixr_async_config_t base;OK(aixr_async_config_default(&base));
 aixr_prepared_cpu_config_v1_t p;OK(aixr_async_prepared_cpu_config_default_v1(&p));
 assert(p.struct_size==sizeof(p));p.arena_bytes_per_context=1u<<20;p.scratch_bytes_per_context=1u<<17;
 p.packed_cache_bytes_per_context=1u<<16;p.tile_elements=2;p.flags=AIXR_PREPARED_CPU_FUSE|AIXR_PREPARED_CPU_TUNE;
 p.tuner_max_scratch_bytes=4096;p.tuner_samples=3;p.tuner_max_scalar_terms=100000;
 aixr_async_runtime_t r={33};size_t size=p.struct_size;p.struct_size=0;
 assert(aixr_async_runtime_create_prepared_cpu_v1(&base,&p,&r)==AIXR_ASYNC_ABI_MISMATCH&&r.token==33);p.struct_size=size;
 p.reserved=1;assert(aixr_async_runtime_create_prepared_cpu_v1(&base,&p,&r)==AIXR_ASYNC_INVALID&&r.token==33);p.reserved=0;
 p.arena_bytes_per_context=base.host_pool_budget_bytes;assert(aixr_async_runtime_create_prepared_cpu_v1(&base,&p,&r)==AIXR_ASYNC_LIMIT&&r.token==33);
 p.arena_bytes_per_context=1u<<20;
 OK(aixr_async_runtime_create_prepared_cpu_v1(&base,&p,&r));
 aixr_async_session_t s={0};OK(aixr_async_session_open(r,&s));
 const float a1[]={1,2,3,-1,0,2},a2[]={-3,2,3,-1,0,2},b1[]={5,-4},b2[]={8,-4};
 aixr_prepared_cpu_evidence_v1_t e1={0},e2={0},e3={0};
 aixr_async_result_t one=run(r,s,graph1,a1,b1,0,2,&e1),two=run(r,s,graph2,a2,b1,1,0,&e2),three=run(r,s,graph3,a2,b2,0,2,&e3);
 OK(aixr_async_session_close(r,s));OK(aixr_async_runtime_validate_accounting(r));OK(aixr_async_runtime_destroy(r));
 aixr_prepared_cpu_evidence_v1_t retained={0};OK(aixr_async_prepared_cpu_result_evidence_v1(two,&retained));
 assert(retained.struct_size==sizeof(retained)&&retained.prepared_hit==1&&retained.tuner_hits==2);
 OK(aixr_async_result_release(one));OK(aixr_async_result_release(two));OK(aixr_async_result_release(three));
 assert(aixr_async_prepared_cpu_result_evidence_v1(two,&retained)==AIXR_ASYNC_HANDLE);
 printf("Prepared C ABI native exact outputs=12, fused dispatch=1 per job, retained result evidence PASS, config=%zu evidence=%zu bytes\n",sizeof(p),sizeof(retained));
#ifdef AIXR_COMPARE_ORT
 ref_close();
#endif
 return 0;
}
