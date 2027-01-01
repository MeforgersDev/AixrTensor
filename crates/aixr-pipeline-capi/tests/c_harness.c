#define _POSIX_C_SOURCE 200809L
#include "aixr_pipeline.h"
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {uint8_t *bytes;size_t len;} Blob;
static Blob read_file(const char *path){
    FILE *f=fopen(path,"rb");assert(f);assert(fseek(f,0,SEEK_END)==0);
    long n=ftell(f);assert(n>=0);rewind(f);
    Blob b={malloc((size_t)n+1),(size_t)n};assert(b.bytes);
    assert(fread(b.bytes,1,b.len,f)==b.len);fclose(f);b.bytes[b.len]=0;return b;
}
static void ok(int32_t code){
    if(code!=AIXR_PIPELINE_OK){
        size_t n=0;assert(aixr_pipeline_last_error(NULL,0,&n)==0);
        uint8_t *msg=malloc(n+1);assert(msg);assert(aixr_pipeline_last_error(msg,n,&n)==0);
        msg[n]=0;fprintf(stderr,"C API status %d: %s\n",code,msg);free(msg);abort();
    }
}
static char *wait_status(uint64_t r,uint64_t s,uint64_t j){
    size_t n=0;ok(aixr_pipeline_wait(r,s,j,30000,NULL,0,&n));
    uint8_t *b=malloc(n+1);assert(b);
    ok(aixr_pipeline_wait(r,s,j,30000,b,n,&n));b[n]=0;return (char*)b;
}
static char *read_result(uint64_t r,uint64_t s,uint64_t result){
    size_t n=0;ok(aixr_pipeline_result_copy(r,s,result,NULL,0,&n));assert(n>1);
    uint8_t shortbuf[1]={0xA5};size_t required=0;
    assert(aixr_pipeline_result_copy(r,s,result,shortbuf,1,&required)==AIXR_PIPELINE_BUFFER_TOO_SMALL);
    assert(shortbuf[0]==0xA5&&required==n);
    uint8_t *b=malloc(n+1);assert(b);
    ok(aixr_pipeline_result_copy(r,s,result,b,n,&n));b[n]=0;return (char*)b;
}
static uint64_t submit(uint64_t r,uint64_t s,Blob p,Blob x){
    uint64_t j=0;ok(aixr_pipeline_submit(r,s,p.bytes,p.len,x.bytes,x.len,&j));assert(j);return j;
}
typedef struct {uint64_t r,s,j;atomic_int ready;int32_t status;size_t needed;} Waiter;
static void *wait_thread(void *p){
    Waiter *w=p;atomic_store(&w->ready,1);
    w->status=aixr_pipeline_wait(w->r,w->s,w->j,5000,NULL,0,&w->needed);return NULL;
}
static char *suballocation_stats(uint64_t r){
    size_t n=0;ok(aixr_pipeline_suballocation_stats(r,NULL,0,&n));
    uint8_t guard=0xA5;size_t need=0;
    assert(aixr_pipeline_suballocation_stats(r,&guard,1,&need)==AIXR_PIPELINE_BUFFER_TOO_SMALL);
    assert(guard==0xA5&&need==n);
    uint8_t *b=malloc(n+1);assert(b);
    ok(aixr_pipeline_suballocation_stats(r,b,n,&n));b[n]=0;return (char*)b;
}
/* The existing C JSON registration/take API transports shared-block
 * policy and actual native per-stage trace without changing ABI v1. */
static void shared_pipeline(Blob p,Blob x,const char *uuid){
    char config[1024];
    int n=snprintf(config,sizeof config,"{\"max_results\":1,\"devices\":[{\"id\":\"accel\",\"uuid\":\"%s\",\"allow_software\":true,\"cache_bytes\":1024,\"cache_entries\":8,\"suballocation\":{\"block_bytes\":4096,\"max_blocks\":4,\"max_idle_blocks\":2,\"max_live_slices\":16}}]}",uuid);
    assert(n>0&&(size_t)n<sizeof config);
    uint64_t r=0,s=0;ok(aixr_pipeline_runtime_create((const uint8_t*)config,strlen(config),&r));
    ok(aixr_pipeline_session_open(r,&s));
    for(int i=0;i<2;++i){
        uint64_t j=submit(r,s,p,x),h=0;char *status=wait_status(r,s,j);
        assert(strstr(status,"\"phase\":\"completed\""));free(status);
        ok(aixr_pipeline_take(r,s,j,&h));char *result=read_result(r,s,h);
        assert(strstr(result,"\"data\":[2.0,8.0,0.0,0.0]"));
        assert(strstr(result,"\"data\":[1.0,4.0,0.0,0.0]"));
        assert(strstr(result,"\"fallback_used\":false"));
        const char *shared=strstr(result,"\"suballocation\":{");assert(shared);
        assert(strstr(shared,"\"backing_bytes\":8192"));
        /* delta order is defined by serialized SuballocationCounters. */
        assert(strstr(shared,i?"\"delta\":{\"native_blocks_allocated\":0,":"\"delta\":{\"native_blocks_allocated\":2,"));
        free(result);ok(aixr_pipeline_result_release(r,s,h));
    }
    char *stats=suballocation_stats(r);
    assert(strstr(stats,"\"device_id\":\"accel\"")&&strstr(stats,uuid));
    assert(strstr(stats,"\"suballocation\":{")&&strstr(stats,"\"backing_bytes\":8192"));
    free(stats);
    assert(sizeof(aixr_pipeline_suballocation_purge_t)==40);
    aixr_pipeline_suballocation_purge_t removed={9,0,1,2,3,4};
    assert(aixr_pipeline_purge_suballocation(r,(const uint8_t*)"accel",5,NULL)==AIXR_PIPELINE_INVALID);
    assert(aixr_pipeline_purge_suballocation(r,(const uint8_t*)"missing",7,&removed)==AIXR_PIPELINE_INVALID);
    assert(removed.enabled==9&&removed.removed_bytes==2&&removed.retired_bytes==4);
    ok(aixr_pipeline_purge_suballocation(r,(const uint8_t*)"accel",5,&removed));
    const uint64_t released=removed.removed_bytes,retired=removed.retired_bytes;
    assert(removed.enabled==1&&removed.reserved==0);
    assert(removed.removed_blocks+removed.retired_blocks==2&&released+retired==8192);
    stats=suballocation_stats(r);
    char want[128];int bytes=snprintf(want,sizeof want,"\"backing_bytes\":%llu",(unsigned long long)retired);
    assert(bytes>0&&(size_t)bytes<sizeof want&&strstr(stats,want));free(stats);
    ok(aixr_pipeline_purge_suballocation(r,(const uint8_t*)"accel",5,&removed));
    assert(removed.enabled==1&&removed.removed_bytes==0&&removed.retired_bytes==0);
    uint64_t j=submit(r,s,p,x),h=0;char *status=wait_status(r,s,j);
    assert(strstr(status,"\"phase\":\"completed\""));free(status);
    ok(aixr_pipeline_take(r,s,j,&h));char *result=read_result(r,s,h);
    assert(strstr(result,"\"data\":[2.0,8.0,0.0,0.0]")&&strstr(result,"\"data\":[1.0,4.0,0.0,0.0]"));
    assert(strstr(result,"\"fallback_used\":false"));free(result);
    ok(aixr_pipeline_result_release(r,s,h));
    ok(aixr_pipeline_session_close(r,s));ok(aixr_pipeline_runtime_destroy(r));
    printf("pipeline C shared blocks: cold two/warm zero, direct stats/purge released=%llu retired=%llu, repeated purge zero; exact post-purge graph values PASS\n",(unsigned long long)released,(unsigned long long)retired);
}
int main(int argc,char **argv){
    assert(argc==3||argc==4);int gpu=argc==4;
    Blob p=read_file(argv[1]),x=read_file(argv[2]);
    char config[1024];
    if(gpu){
        assert(strlen(argv[3])==32);
        int n=snprintf(config,sizeof config,"{\"max_results\":1,\"max_inflight\":2,\"max_session_inflight\":2,\"devices\":[{\"id\":\"accel\",\"uuid\":\"%s\",\"allow_software\":true,\"cache_bytes\":1024,\"cache_entries\":8,\"staging_pool\":{\"max_cached_bytes\":65536,\"max_cached_allocations\":8},\"device_pool\":{\"max_cached_bytes\":65536,\"max_cached_allocations\":32}}]}",argv[3]);
        assert(n>0&&(size_t)n<sizeof config);
    }else strcpy(config," {\"max_results\":1,\"max_inflight\":2,\"max_session_inflight\":2}");
    uint64_t r=0,s=0,other=0;assert(aixr_pipeline_abi_version()==1);
    ok(aixr_pipeline_runtime_create((const uint8_t*)config,strlen(config),&r));
    ok(aixr_pipeline_session_open(r,&s));ok(aixr_pipeline_session_open(r,&other));
    ok(aixr_pipeline_pause(r));
    uint64_t a=submit(r,s,p,x),b=submit(r,s,p,x);
    uint64_t rejected=0;assert(aixr_pipeline_submit(r,s,p.bytes,p.len,x.bytes,x.len,&rejected)==AIXR_PIPELINE_BUSY&&rejected==0);
    size_t n=0;assert(aixr_pipeline_wait(r,s,a,0,NULL,0,&n)==AIXR_PIPELINE_TIMEOUT);
    assert(aixr_pipeline_poll(r,other,a,NULL,0,&n)==AIXR_PIPELINE_FOREIGN);
    assert(aixr_pipeline_job_release(r,s,a)==AIXR_PIPELINE_NOT_TERMINAL);
    ok(aixr_pipeline_resume(r));
    char *status=wait_status(r,s,a);assert(strstr(status,"\"phase\":\"completed\""));free(status);
    status=wait_status(r,s,b);assert(strstr(status,"\"phase\":\"completed\""));free(status);
    uint64_t first=0,second=0;ok(aixr_pipeline_take(r,s,a,&first));assert(first);
    assert(aixr_pipeline_poll(r,s,a,NULL,0,&n)==AIXR_PIPELINE_STALE);
    assert(aixr_pipeline_take(r,s,b,&second)==AIXR_PIPELINE_BUSY&&second==0);
    status=wait_status(r,s,b);assert(strstr(status,"\"phase\":\"completed\""));free(status);
    char *result=read_result(r,s,first);
    assert(strstr(result,"\"data\":[2.0,8.0,0.0,0.0]"));
    assert(strstr(result,"\"data\":[1.0,4.0,0.0,0.0]"));
    assert(strstr(result,"\"fallback_used\":false"));
    if(gpu){assert(strstr(result,"\"device_tensor_upload_bytes\":24"));assert(strstr(result,"\"device_download_bytes\":16"));}
    free(result);
    assert(aixr_pipeline_result_copy(r,other,first,NULL,0,&n)==AIXR_PIPELINE_FOREIGN);
    ok(aixr_pipeline_result_release(r,s,first));
    assert(aixr_pipeline_result_release(r,s,first)==AIXR_PIPELINE_STALE);
    ok(aixr_pipeline_take(r,s,b,&second));result=read_result(r,s,second);
    assert(strstr(result,"\"data\":[2.0,8.0,0.0,0.0]"));
    if(gpu){assert(strstr(result,"\"device_tensor_upload_bytes\":16"));assert(strstr(result,"\"device_download_bytes\":16"));}
    if(gpu){assert(strstr(result,"\"staging\":{"));assert(strstr(result,"\"new_allocations\":0"));}
    free(result);ok(aixr_pipeline_result_release(r,s,second));
    aixr_pipeline_staging_purge_t removed={0,0};
    assert(aixr_pipeline_purge_staging(r,(const uint8_t*)"accel",5,NULL)==AIXR_PIPELINE_INVALID);
    assert(aixr_pipeline_purge_staging(r,(const uint8_t*)"unknown",7,&removed)==AIXR_PIPELINE_INVALID);
    if(gpu){
        ok(aixr_pipeline_purge_staging(r,(const uint8_t*)"accel",5,&removed));
        assert(removed.removed_bytes>0&&removed.removed_allocations>0);
        ok(aixr_pipeline_purge_staging(r,(const uint8_t*)"accel",5,&removed));
        assert(removed.removed_bytes==0&&removed.removed_allocations==0);
    }else assert(aixr_pipeline_purge_staging(r,(const uint8_t*)"accel",5,&removed)==AIXR_PIPELINE_INVALID);
    ok(aixr_pipeline_staging_stats(r,NULL,0,&n));
    uint8_t *poolstats=malloc(n+1);assert(poolstats);
    ok(aixr_pipeline_staging_stats(r,poolstats,n,&n)); poolstats[n]=0;
    if(gpu){assert(strstr((char*)poolstats,"\"device_id\":\"accel\""));
        assert(strstr((char*)poolstats,"\"staging_live_bytes\":0"));}
    else assert(strcmp((char*)poolstats,"[]")==0);
    free(poolstats);
    char *shared_stats=suballocation_stats(r);
    aixr_pipeline_suballocation_purge_t shared_removed={9,9,9,9,9,9};
    if(gpu){
        assert(strstr(shared_stats,"\"device_id\":\"accel\"")&&!strstr(shared_stats,"\"suballocation\":"));
        ok(aixr_pipeline_purge_suballocation(r,(const uint8_t*)"accel",5,&shared_removed));
        assert(shared_removed.enabled==0&&shared_removed.reserved==0&&shared_removed.removed_blocks==0&&shared_removed.removed_bytes==0&&shared_removed.retired_blocks==0&&shared_removed.retired_bytes==0);
    }else{
        assert(strcmp(shared_stats,"[]")==0);
        assert(aixr_pipeline_purge_suballocation(r,(const uint8_t*)"accel",5,&shared_removed)==AIXR_PIPELINE_INVALID);
        assert(shared_removed.enabled==9);
    }
    free(shared_stats);
    aixr_pipeline_device_pool_purge_t device_removed={0,0};
    if(gpu){
        ok(aixr_pipeline_purge_device_pool(r,(const uint8_t*)"accel",5,&device_removed));
        assert(device_removed.removed_bytes>0&&device_removed.removed_allocations>0);
        ok(aixr_pipeline_purge_device_pool(r,(const uint8_t*)"accel",5,&device_removed));
        assert(device_removed.removed_bytes==0&&device_removed.removed_allocations==0);
    }else assert(aixr_pipeline_purge_device_pool(r,(const uint8_t*)"accel",5,&device_removed)==AIXR_PIPELINE_INVALID);
    ok(aixr_pipeline_device_pool_stats(r,NULL,0,&n));poolstats=malloc(n+1);assert(poolstats);
    ok(aixr_pipeline_device_pool_stats(r,poolstats,n,&n));poolstats[n]=0;
    if(gpu){assert(strstr((char*)poolstats,"\"device_pool\":{"));assert(strstr((char*)poolstats,"\"cached_bytes\":0"));}
    else assert(strcmp((char*)poolstats,"[]")==0);
    free(poolstats);
    /* A waiting thread must not hold the registry lock needed to cancel. */
    ok(aixr_pipeline_pause(r));uint64_t j=submit(r,s,p,x);
    Waiter w={.r=r,.s=s,.j=j,.ready=ATOMIC_VAR_INIT(0),.status=-1,.needed=0};
    pthread_t t;assert(pthread_create(&t,NULL,wait_thread,&w)==0);
    while(!atomic_load(&w.ready)){}
    struct timespec delay={0,20000000};nanosleep(&delay,NULL);
    uint32_t cancel=0;ok(aixr_pipeline_cancel(r,s,j,&cancel));assert(cancel==AIXR_PIPELINE_CANCELLED_QUEUED);
    assert(pthread_join(t,NULL)==0);assert(w.status==0);
    status=wait_status(r,s,j);assert(strstr(status,"\"phase\":\"cancelled\""));free(status);
    ok(aixr_pipeline_take(r,s,j,&first));result=read_result(r,s,first);
    assert(strstr(result,"\"report\":null"));free(result);ok(aixr_pipeline_result_release(r,s,first));
    assert(aixr_pipeline_submit(r,s,NULL,1,x.bytes,x.len,&j)==AIXR_PIPELINE_INVALID);
    assert(aixr_pipeline_submit(r,s,p.bytes,(size_t)-1,x.bytes,x.len,&j)==AIXR_PIPELINE_INVALID);
    assert(aixr_pipeline_session_open(r,NULL)==AIXR_PIPELINE_INVALID);
    ok(aixr_pipeline_stats(r,NULL,0,&n));uint8_t *stats=malloc(n+1);assert(stats);
    ok(aixr_pipeline_stats(r,stats,n,&n));stats[n]=0;
    assert(strstr((char*)stats,"\"charged_logical_bytes\":0")&&strstr((char*)stats,"\"owned_results\":0"));free(stats);
    ok(aixr_pipeline_resume(r));j=submit(r,s,p,x);status=wait_status(r,s,j);free(status);
    ok(aixr_pipeline_take(r,s,j,&first));
    ok(aixr_pipeline_session_close(r,s));
    assert(aixr_pipeline_result_copy(r,s,first,NULL,0,&n)==AIXR_PIPELINE_STALE);
    assert(aixr_pipeline_submit(r,s,p.bytes,p.len,x.bytes,x.len,&j)==AIXR_PIPELINE_STALE);
    ok(aixr_pipeline_session_close(r,other));ok(aixr_pipeline_runtime_destroy(r));
    assert(aixr_pipeline_runtime_destroy(r)==AIXR_PIPELINE_STALE);
    if(gpu)shared_pipeline(p,x,argv[3]);
    free(p.bytes);free(x.bytes);
    printf("pipeline C harness %s: exact original graph values, ownership, bounded results, timeout, concurrent wait/cancel PASS\n",gpu?"software Vulkan":"CPU");
    return 0;
}
