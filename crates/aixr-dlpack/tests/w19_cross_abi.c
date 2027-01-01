/* Actual independent C caller linking all eight public native ABI libraries.
 * Tokens are never cast to pointers. The namespaces are asserted here as
 * implementation evidence, not an application-visible token encoding API. */
#include "aixr.h"
#include "aixr_typed.h"
#include "aixr_graph.h"
#include "aixr_tgraph.h"
#include "aixr_async.h"
#include "aixr_pipeline.h"
#include "aixr_text.h"
#include "aixr_dlpack.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OK(x) do{int32_t code=(x);if(code){fprintf(stderr,"%d: %s -> %d\n",__LINE__,#x,code);abort();}}while(0)
typedef struct {uint8_t *p;size_t n;} Blob;
static Blob file(const char *name){
    FILE *f=NULL;
#ifdef _WIN32
    assert(fopen_s(&f,name,"rb")==0);
#else
    f=fopen(name,"rb");
#endif
    assert(f);
    assert(fseek(f,0,SEEK_END)==0);long n=ftell(f);assert(n>0);rewind(f);
    Blob b={malloc((size_t)n),(size_t)n};assert(b.p);assert(fread(b.p,1,b.n,f)==b.n);fclose(f);return b;
}
static const uint8_t graph[]="{\"version\":1,\"inputs\":[{\"id\":\"A\",\"shape\":[2],\"dtype\":\"f32\"}],\"nodes\":[{\"id\":\"S\",\"op\":\"add\",\"inputs\":[\"A\",\"A\"]}],\"outputs\":[\"S\"]}";
static const uint8_t input[]="{\"A\":{\"shape\":[2],\"dtype\":\"f32\",\"data\":[3,-2]}}";
static const uint8_t tgraph[]="{\"version\":1,\"inputs\":[{\"id\":\"A\",\"shape\":[2],\"dtype\":\"i64\"}],\"nodes\":[{\"id\":\"S\",\"op\":{\"kind\":\"integer_binary\",\"op\":\"add\",\"overflow\":\"checked\"},\"inputs\":[\"A\",\"A\"]}],\"outputs\":[\"S\"]}";
static const uint8_t tinput[]="{\"A\":{\"shape\":[2],\"data\":{\"dtype\":\"i64\",\"values\":[9007199254740993,-2]}}}";
static const uint64_t prefixes[]={0xA101,0xA102,0xA103,0xA104,0xA105,0xA106,0xA107,0xD1A0};
typedef struct {
    aixr_context_t c;
    aixr_tensor_t x;
    aixr_typed_context tc;
    aixr_typed_tensor tx;
    aixr_graph_session_t gs;
    aixr_graph_result_t gr;
    aixr_tgraph_context tgc;
    aixr_tgraph_session tgs;
    aixr_tgraph_request tgq;
    aixr_tgraph_result tgr;
    aixr_async_runtime_t ar;
    aixr_async_session_t as;
    aixr_async_job_t aj;
    aixr_async_result_t av;
    aixr_pipeline_runtime_t pr;
    aixr_pipeline_session_t ps;
    aixr_pipeline_job_t pj;
    aixr_pipeline_result_t pv;
    aixr_text_handle model,text;
    aixr_dlpack_tensor_t dl;
} Live;

static Live open_all(const Blob *model,const Blob *pipeline,const Blob *pin) {
    Live v={0};
    size_t shape[]={2};float f[]={3,-2};int64_t i[]={INT64_C(9007199254740993),-2};
    OK(aixr_context_create(NULL,&v.c));
    OK(aixr_tensor_create_f32(v.c,f,2,shape,1,&v.x));
    OK(aixr_typed_context_create(4096,&v.tc));
    OK(aixr_typed_create(v.tc,AIXR_TYPED_I64,shape,1,i,sizeof(i),&v.tx));
    OK(aixr_graph_session_create(graph,sizeof graph-1,AIXR_GRAPH_FORMAT_NONE,NULL,0,NULL,&v.gs));
    OK(aixr_graph_session_run(v.gs,AIXR_GRAPH_NATIVE_CPU,AIXR_GRAPH_FORMAT_JSON,input,sizeof input-1,&v.gr));
    OK(aixr_tgraph_context_create(4096,&v.tgc));
    OK(aixr_tgraph_session_create(v.tgc,AIXR_TGRAPH_NATIVE_CPU,tgraph,sizeof tgraph-1,&v.tgs));
    OK(aixr_tgraph_request_create(v.tgc,v.tgs,&v.tgq));
    OK(aixr_tgraph_run(v.tgc,v.tgs,tinput,sizeof tinput-1,&v.tgr));
    OK(aixr_async_runtime_create(NULL,&v.ar));
    OK(aixr_async_session_open(v.ar,&v.as));
    OK(aixr_async_submit(v.ar,v.as,AIXR_ASYNC_CPU,graph,sizeof graph-1,AIXR_ASYNC_JSON,input,sizeof input-1,&v.aj));
    aixr_async_job_info_t job={0};OK(aixr_async_job_wait(v.ar,v.as,v.aj,30000,&job));
    assert(job.phase==AIXR_ASYNC_SUCCEEDED);
    OK(aixr_async_job_take_result(v.ar,v.as,v.aj,&v.av));
    OK(aixr_pipeline_runtime_create(NULL,0,&v.pr));
    OK(aixr_pipeline_session_open(v.pr,&v.ps));
    OK(aixr_pipeline_submit(v.pr,v.ps,pipeline->p,pipeline->n,pin->p,pin->n,&v.pj));
    size_t need=0;OK(aixr_pipeline_wait(v.pr,v.ps,v.pj,30000,NULL,0,&need));
    OK(aixr_pipeline_take(v.pr,v.ps,v.pj,&v.pv));
    aixr_text_limits limits;OK(aixr_text_default_limits(&limits));
    OK(aixr_text_model_open(model->p,model->n,&limits,&v.model));
    aixr_text_sampling sampling={AIXR_TEXT_SAMPLE,100.0,8,0.9,42};uint32_t prompt=256;
    OK(aixr_text_session_start_tokens(v.model,&prompt,1,2,16,&sampling,&v.text));
    int64_t dims[]={2};DLTensor proto={.device={kDLCPU,0},.dtype={kDLInt,64,1},.ndim=1,.shape=dims};
    DLManagedTensorVersioned *managed=NULL;
    assert(aixr_dlpack_allocate_managed(&proto,&managed,NULL,NULL)==0);
    memcpy(managed->dl_tensor.data,i,sizeof i);
    OK(aixr_dlpack_import_self_allocated(&managed,AIXR_DL_COPY,&v.dl));
    assert(!managed);
    return v;
}

static size_t all_tokens(const Live *v,uint64_t *out) {
    const uint64_t ids[]={v->c,v->x,v->tc.token,v->tx.token,v->gs.token,v->gr.token,
        v->tgc.token,v->tgs.token,v->tgq.token,v->tgr.token,v->ar.token,v->as.token,
        v->aj.token,v->av.token,v->pr,v->ps,v->pj,v->pv,v->model,v->text,v->dl.token};
    memcpy(out,ids,sizeof ids);
    return sizeof(ids)/sizeof(ids[0]);
}
static size_t rejects;
static void foreign_tokens(const Live *v,uint64_t id) {
    uint64_t n=id>>48;
    if(n!=prefixes[0]){
        assert(aixr_context_destroy(id)==AIXR_HANDLE_ERROR);
        assert(aixr_tensor_release(v->c,id)==AIXR_HANDLE_ERROR);rejects+=2;
    }
    if(n!=prefixes[1]){
        assert(aixr_typed_context_release((aixr_typed_context){id})==AIXR_TYPED_HANDLE);
        assert(aixr_typed_release(v->tc,(aixr_typed_tensor){id})==AIXR_TYPED_HANDLE);rejects+=2;
    }
    if(n!=prefixes[2]){
        assert(aixr_graph_session_release((aixr_graph_session_t){id})==AIXR_GRAPH_HANDLE);
        assert(aixr_graph_result_release((aixr_graph_result_t){id})==AIXR_GRAPH_HANDLE);rejects+=2;
    }
    if(n!=prefixes[3]){
        assert(aixr_tgraph_context_release((aixr_tgraph_context){id})==AIXR_TGRAPH_HANDLE);
        assert(aixr_tgraph_session_release(v->tgc,(aixr_tgraph_session){id})==AIXR_TGRAPH_HANDLE);
        assert(aixr_tgraph_request_release(v->tgc,(aixr_tgraph_request){id})==AIXR_TGRAPH_HANDLE);
        assert(aixr_tgraph_result_release(v->tgc,(aixr_tgraph_result){id})==AIXR_TGRAPH_HANDLE);rejects+=4;
    }
    if(n!=prefixes[4]){
        assert(aixr_async_runtime_destroy((aixr_async_runtime_t){id})==AIXR_ASYNC_HANDLE);
        assert(aixr_async_session_close(v->ar,(aixr_async_session_t){id})==AIXR_ASYNC_HANDLE);
        assert(aixr_async_job_release(v->ar,v->as,(aixr_async_job_t){id})==AIXR_ASYNC_HANDLE);
        assert(aixr_async_result_release((aixr_async_result_t){id})==AIXR_ASYNC_HANDLE);rejects+=4;
    }
    if(n!=prefixes[5]){
        assert(aixr_pipeline_runtime_destroy(id)==AIXR_PIPELINE_STALE);
        assert(aixr_pipeline_session_close(v->pr,id)==AIXR_PIPELINE_STALE);
        assert(aixr_pipeline_job_release(v->pr,v->ps,id)==AIXR_PIPELINE_STALE);
        assert(aixr_pipeline_result_release(v->pr,v->ps,id)==AIXR_PIPELINE_STALE);rejects+=4;
    }
    if(n!=prefixes[6]){
        assert(aixr_text_model_release(id)==AIXR_TEXT_NOT_FOUND);
        assert(aixr_text_session_release(id)==AIXR_TEXT_NOT_FOUND);rejects+=2;
    }
    if(n!=prefixes[7]){
        assert(aixr_dlpack_tensor_release((aixr_dlpack_tensor_t){id})==AIXR_DL_HANDLE);rejects++;
    }
}
static void check_values(const Live *v) {
    size_t n=0;float f[2];int64_t i[2];
    OK(aixr_tensor_read_f32(v->c,v->x,f,2,&n));assert(n==2 && f[0]==3 && f[1]==-2);
    OK(aixr_typed_read(v->tc,v->tx,AIXR_TYPED_I64,i,sizeof i,&n));assert(n==sizeof i && i[0]==INT64_C(9007199254740993)&&i[1]==-2);
    OK(aixr_graph_result_read_f32(v->gr,0,f,2,&n));assert(n==2 && f[0]==6 && f[1]==-4);
    OK(aixr_tgraph_output_read(v->tgc,v->tgr,0,AIXR_TGRAPH_I64,i,sizeof i,&n));assert(n==sizeof i && i[0]==INT64_C(18014398509481986)&&i[1]==-4);
    OK(aixr_async_result_read_f32(v->av,0,f,2,&n));assert(n==2 && f[0]==6 && f[1]==-4);
    OK(aixr_pipeline_result_copy(v->pr,v->ps,v->pv,NULL,0,&n));assert(n>1);
    uint8_t *result=calloc(n+1,1);assert(result);OK(aixr_pipeline_result_copy(v->pr,v->ps,v->pv,result,n,&n));assert(result[0]=='{');free(result);
    uint32_t generated=0,has=0,prompt[2]={0};OK(aixr_text_session_step(v->text,&has,&generated));assert(has==1 && generated==4);OK(aixr_text_session_tokens(v->text,prompt,2,&n));assert(n==1 && prompt[0]==4);
    OK(aixr_dlpack_tensor_read_i64(v->dl,i,2,&n));assert(n==2 && i[0]==INT64_C(9007199254740993)&&i[1]==-2);
}
static void dispose(const Live *v) {
    OK(aixr_tensor_release(v->c,v->x));OK(aixr_context_destroy(v->c));
    OK(aixr_typed_release(v->tc,v->tx));OK(aixr_typed_context_release(v->tc));
    OK(aixr_graph_result_release(v->gr));OK(aixr_graph_session_release(v->gs));
    OK(aixr_tgraph_request_release(v->tgc,v->tgq));OK(aixr_tgraph_result_release(v->tgc,v->tgr));
    OK(aixr_tgraph_session_release(v->tgc,v->tgs));OK(aixr_tgraph_context_release(v->tgc));
    OK(aixr_async_result_release(v->av));OK(aixr_async_job_release(v->ar,v->as,v->aj));
    OK(aixr_async_session_close(v->ar,v->as));OK(aixr_async_runtime_destroy(v->ar));
    OK(aixr_pipeline_result_release(v->pr,v->ps,v->pv));
    /* Pipeline take consumes job. Its token must now be stale. */
    assert(aixr_pipeline_job_release(v->pr,v->ps,v->pj)==AIXR_PIPELINE_STALE);
    OK(aixr_pipeline_session_close(v->pr,v->ps));OK(aixr_pipeline_runtime_destroy(v->pr));
    OK(aixr_text_session_release(v->text));OK(aixr_text_model_release(v->model));
    OK(aixr_dlpack_tensor_release(v->dl));
}
static void stale(const Live *old,const Live *current) {
    assert(aixr_context_destroy(old->c)==AIXR_HANDLE_ERROR);
    assert(aixr_tensor_release(current->c,old->x)==AIXR_HANDLE_ERROR);
    assert(aixr_typed_context_release(old->tc)==AIXR_TYPED_HANDLE);
    assert(aixr_typed_release(current->tc,old->tx)==AIXR_TYPED_HANDLE);
    assert(aixr_graph_session_release(old->gs)==AIXR_GRAPH_HANDLE);
    assert(aixr_graph_result_release(old->gr)==AIXR_GRAPH_HANDLE);
    assert(aixr_tgraph_context_release(old->tgc)==AIXR_TGRAPH_HANDLE);
    assert(aixr_tgraph_session_release(current->tgc,old->tgs)==AIXR_TGRAPH_HANDLE);
    assert(aixr_tgraph_request_release(current->tgc,old->tgq)==AIXR_TGRAPH_HANDLE);
    assert(aixr_tgraph_result_release(current->tgc,old->tgr)==AIXR_TGRAPH_HANDLE);
    assert(aixr_async_runtime_destroy(old->ar)==AIXR_ASYNC_HANDLE);
    assert(aixr_async_session_close(current->ar,old->as)==AIXR_ASYNC_HANDLE);
    assert(aixr_async_job_release(current->ar,current->as,old->aj)==AIXR_ASYNC_HANDLE);
    assert(aixr_async_result_release(old->av)==AIXR_ASYNC_HANDLE);
    assert(aixr_pipeline_runtime_destroy(old->pr)==AIXR_PIPELINE_STALE);
    assert(aixr_pipeline_session_close(current->pr,old->ps)==AIXR_PIPELINE_STALE);
    assert(aixr_pipeline_job_release(current->pr,current->ps,old->pj)==AIXR_PIPELINE_STALE);
    assert(aixr_pipeline_result_release(current->pr,current->ps,old->pv)==AIXR_PIPELINE_STALE);
    assert(aixr_text_model_release(old->model)==AIXR_TEXT_NOT_FOUND);
    assert(aixr_text_session_release(old->text)==AIXR_TEXT_NOT_FOUND);
    assert(aixr_dlpack_tensor_release(old->dl)==AIXR_DL_HANDLE);
}
int main(int argc,char **argv){
    assert(argc==4);Blob m=file(argv[1]),p=file(argv[2]),x=file(argv[3]);
    _Static_assert(sizeof(aixr_context_t)==8 && sizeof(aixr_tensor_t)==8,"core token layout");
    _Static_assert(sizeof(aixr_typed_context)==8 && sizeof(aixr_typed_tensor)==8,"typed token layout");
    _Static_assert(sizeof(aixr_graph_session_t)==8 && sizeof(aixr_graph_result_t)==8,"graph token layout");
    _Static_assert(sizeof(aixr_tgraph_context)==8 && sizeof(aixr_tgraph_request)==8,"typed graph token layout");
    _Static_assert(sizeof(aixr_async_runtime_t)==8 && sizeof(aixr_async_result_t)==8,"runtime token layout");
    _Static_assert(sizeof(aixr_pipeline_runtime_t)==8 && sizeof(aixr_text_handle)==8 && sizeof(aixr_dlpack_tensor_t)==8,"token layouts");
    assert(aixr_abi_version()==0x10000 && aixr_typed_abi_version()==1 &&
           aixr_graph_abi_version()==0x10000 && aixr_tgraph_abi_version()==1 &&
           aixr_async_abi_version()==0x10000 && aixr_pipeline_abi_version()==1 &&
           aixr_dlpack_abi_version()==0x10000);
    Live a=open_all(&m,&p,&x);
    uint64_t old[32],now[32];size_t n=all_tokens(&a,old);
    for(size_t i=0;i<n;i++) {
        assert(old[i]!=0);
        for(size_t j=0;j<i;j++)assert(old[i]!=old[j]);
        int found=0;for(size_t j=0;j<8;j++)if(old[i]>>48==prefixes[j])found++;
        assert(found==1);
        foreign_tokens(&a,old[i]);
    }
    check_values(&a);dispose(&a);
    Live b=open_all(&m,&p,&x);assert(all_tokens(&b,now)==n);
    for(size_t i=0;i<n;i++){
        for(size_t j=0;j<n;j++)assert(old[i]!=now[j]);
        foreign_tokens(&b,old[i]);foreign_tokens(&b,now[i]);
    }
    stale(&a,&b);check_values(&b);dispose(&b);
    free(m.p);free(p.p);free(x.p);
    printf("W19 8 native ABI libraries: %zu distinct issued tokens, %zu cross-namespace rejection checks, %zu stale release checks, exact values retained\n",n*2,rejects,n);
    return 0;
}
