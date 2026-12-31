/* Independent actual ONNX Runtime CPU MatMul reference, generated ModelProto
 * from documented wire schema. This optional helper is NOT linked into the
 * AixrTensor runtime. Inputs and caller-owned output use native buffers. */
#include <onnxruntime_c_api.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {unsigned char bytes[2048];size_t n;} Proto;
static void byte(Proto *m,uint8_t v){assert(m->n<sizeof(m->bytes));m->bytes[m->n++]=v;}
static void var(Proto *m,uint64_t v){while(v>=128){byte(m,(uint8_t)((v&127)|128));v>>=7;}byte(m,(uint8_t)v);}
static void integer(Proto *m,unsigned k,uint64_t v){var(m,(uint64_t)k<<3);var(m,v);}
static void bytes(Proto *m,unsigned k,const void *data,size_t n){
 var(m,((uint64_t)k<<3)|2);var(m,n);assert(n<=sizeof(m->bytes)-m->n);memcpy(m->bytes+m->n,data,n);m->n+=n;
}
static void text(Proto *m,unsigned k,const char *s){bytes(m,k,s,strlen(s));}
static void sub(Proto *m,unsigned k,Proto part){bytes(m,k,part.bytes,part.n);}
static Proto info(const char *name,uint64_t rows,uint64_t cols){
 Proto v={0},type={0},tensor={0},shape={0},r={0},c={0};
 integer(&r,1,rows);integer(&c,1,cols);sub(&shape,1,r);sub(&shape,1,c);
 integer(&tensor,1,1);sub(&tensor,2,shape);sub(&type,1,tensor);text(&v,1,name);sub(&v,2,type);return v;
}
static Proto model(uint64_t m,uint64_t k,uint64_t n){
 Proto p={0},graph={0},opset={0},node={0};
 text(&node,1,"A");text(&node,1,"B");text(&node,2,"Y");text(&node,4,"MatMul");sub(&graph,1,node);
 text(&graph,2,"mixed_matmul_reference");sub(&graph,11,info("A",m,k));sub(&graph,11,info("B",k,n));sub(&graph,12,info("Y",m,n));
 integer(&p,1,9);integer(&opset,2,13);sub(&p,7,graph);sub(&p,8,opset);return p;
}
typedef struct{
 const OrtApi *api;OrtEnv *env;OrtSessionOptions *options;OrtSession *session;OrtMemoryInfo *memory;
 OrtValue *a,*b,*y;
} Ref;
static void check(const OrtApi *api,OrtStatus *s){if(s){fprintf(stderr,"ORT: %s\n",api->GetErrorMessage(s));api->ReleaseStatus(s);abort();}}
void * mixed_ref_open(size_t m,size_t k,size_t n,float *a,float *b,float *y){
 assert(m&&k&&n&&m<=4096&&k<=4096&&n<=4096);
 const OrtApiBase *base=OrtGetApiBase();assert(base);
 if(strcmp(base->GetVersionString(),"1.22.0"))return NULL;
 Ref *r=calloc(1,sizeof(Ref));assert(r);r->api=base->GetApi(ORT_API_VERSION);assert(r->api);
 const OrtApi *api=r->api;check(api,api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"aixr_mixed",&r->env));
 check(api,api->CreateSessionOptions(&r->options));check(api,api->SetIntraOpNumThreads(r->options,1));check(api,api->SetInterOpNumThreads(r->options,1));
 check(api,api->SetSessionGraphOptimizationLevel(r->options,ORT_DISABLE_ALL));
 Proto p=model(m,k,n);check(api,api->CreateSessionFromArray(r->env,p.bytes,p.n,r->options,&r->session));
 check(api,api->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&r->memory));
 int64_t da[]={(int64_t)m,(int64_t)k},db[]={(int64_t)k,(int64_t)n},dy[]={(int64_t)m,(int64_t)n};
 check(api,api->CreateTensorWithDataAsOrtValue(r->memory,a,m*k*sizeof(float),da,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&r->a));
 check(api,api->CreateTensorWithDataAsOrtValue(r->memory,b,k*n*sizeof(float),db,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&r->b));
 check(api,api->CreateTensorWithDataAsOrtValue(r->memory,y,m*n*sizeof(float),dy,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&r->y));
 printf("ORT %s CPU one-thread preallocated A/B/Y, optimizations disabled\n",base->GetVersionString());
 return r;
}
int mixed_ref_step(void *ctx){
 Ref *r=ctx;const char *in_names[]={"A","B"},*out_names[]={"Y"};
 const OrtValue *inputs[]={r->a,r->b};OrtValue *out[]={r->y};
 check(r->api,r->api->Run(r->session,NULL,in_names,inputs,2,out_names,1,out));
 assert(out[0]==r->y);return 0;
}
void mixed_ref_close(void *ctx){
 Ref *r=ctx;const OrtApi *api=r->api;
 api->ReleaseValue(r->a);api->ReleaseValue(r->b);api->ReleaseValue(r->y);api->ReleaseMemoryInfo(r->memory);
 api->ReleaseSession(r->session);api->ReleaseSessionOptions(r->options);api->ReleaseEnv(r->env);free(r);
}
