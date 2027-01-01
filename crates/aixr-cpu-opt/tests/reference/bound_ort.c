/* Actual pinned ORT 1.22.0 native reference: two independent sessions
 * share the public prepacked-weights container and one initializer named B;
 * each model computes two Gemm nodes on B and a final Add. Write exact native
 * outputs for a separate AixrTensor bound-constant Runtime comparison.
 * Internal ORT packed allocations are intentionally not inferred. */
#include <onnxruntime_c_api.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { M=7, K=19, N=13, SESSIONS=2, RUNS=3 };
typedef struct { unsigned char bytes[8192]; size_t n; } Proto;
static void byte(Proto *p, uint8_t v) {
    assert(p->n < sizeof(p->bytes));
    p->bytes[p->n++] = v;
}
static void var(Proto *p, uint64_t v) {
    while (v >= 128) { byte(p,(uint8_t)((v & 127U)|128U)); v >>= 7; }
    byte(p,(uint8_t)v);
}
static void field_int(Proto *p,unsigned k,uint64_t v) { var(p,(uint64_t)k<<3);var(p,v); }
static void field_bytes(Proto *p,unsigned k,const void *data,size_t size) {
    var(p,((uint64_t)k<<3)|2);var(p,size);assert(size<=sizeof(p->bytes)-p->n);
    memcpy(p->bytes+p->n,data,size);p->n+=size;
}
static void string(Proto *p,unsigned k,const char *s) {field_bytes(p,k,s,strlen(s));}
static void sub(Proto *p,unsigned k,const Proto *s) {field_bytes(p,k,s->bytes,s->n);}
static Proto info(const char *name,unsigned m,unsigned n) {
    Proto p={0},type={0},tensor={0},shape={0},r={0},c={0};
    field_int(&r,1,m);field_int(&c,1,n);sub(&shape,1,&r);sub(&shape,1,&c);
    field_int(&tensor,1,1);sub(&tensor,2,&shape);sub(&type,1,&tensor);string(&p,1,name);sub(&p,2,&type);
    return p;
}
static Proto node(const char *left,const char *right,const char *output,const char *op) {
    Proto p={0};string(&p,1,left);string(&p,1,right);string(&p,2,output);string(&p,4,op);return p;
}
static Proto model(const float *b) {
    Proto p={0},graph={0},opset={0},init={0};
    Proto a=node("X","B","U","Gemm"),d=node("X","B","V","Gemm"),sum=node("U","V","Y","Add");
    sub(&graph,1,&a);sub(&graph,1,&d);sub(&graph,1,&sum);
    string(&graph,2,"constant_pack_shared");
    field_int(&init,1,K);field_int(&init,1,N);field_int(&init,2,1);string(&init,8,"B");
    field_bytes(&init,9,b,K*N*sizeof(float));sub(&graph,5,&init);
    Proto x=info("X",M,K),y=info("Y",M,N);sub(&graph,11,&x);sub(&graph,12,&y);
    field_int(&p,1,9);field_int(&opset,2,13);sub(&p,7,&graph);sub(&p,8,&opset);return p;
}
static void check(const OrtApi *api,OrtStatus *s) {
    if(s) {fprintf(stderr,"ORT: %s\n",api->GetErrorMessage(s));api->ReleaseStatus(s);abort();}
}
static float weight(size_t i) {return ((float)(i*17U%31U)-15.0f)/16.0f;}
static float input(size_t i,size_t session,size_t run) {return ((float)((i*13U+session*11U+run*7U)%29U)-14.0f)/16.0f;}
int main(int argc,char **argv) {
    assert(argc==2);assert(sizeof(float)==4);const uint16_t endian=1;assert(*(const uint8_t *)&endian==1);
    const OrtApiBase *base=OrtGetApiBase();assert(base);assert(strcmp(base->GetVersionString(),"1.22.0")==0);
    const OrtApi *api=base->GetApi(ORT_API_VERSION);assert(api);
    float b[K*N];for(size_t i=0;i<K*N;i++)b[i]=weight(i);
    Proto p=model(b);
    OrtEnv *env=NULL;OrtSessionOptions *opts=NULL;OrtMemoryInfo *memory=NULL;OrtPrepackedWeightsContainer *packed=NULL;
    OrtSession *sessions[SESSIONS]={0};
    check(api,api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"aixr_bound",&env));
    check(api,api->CreateSessionOptions(&opts));
    check(api,api->SetIntraOpNumThreads(opts,1));
    check(api,api->SetInterOpNumThreads(opts,1));
    check(api,api->SetSessionGraphOptimizationLevel(opts,ORT_DISABLE_ALL));
    check(api,api->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&memory));
    check(api,api->CreatePrepackedWeightsContainer(&packed));assert(packed);
    for(size_t s=0;s<SESSIONS;s++)check(api,api->CreateSessionFromArrayWithPrepackedWeightsContainer(env,p.bytes,p.n,opts,packed,&sessions[s]));
    FILE *f=fopen(argv[1],"wb");assert(f);
    const char *inputs[]={"X"},*outputs[]={"Y"};
    int64_t xd[2]={M,K},yd[2]={M,N};
    for(size_t run=0;run<RUNS;run++)for(size_t s=0;s<SESSIONS;s++){
        float x[M*K],y[M*N];for(size_t i=0;i<M*K;i++)x[i]=input(i,s,run);
        OrtValue *a=NULL,*out=NULL;
        check(api,api->CreateTensorWithDataAsOrtValue(memory,x,sizeof(x),xd,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&a));
        check(api,api->CreateTensorWithDataAsOrtValue(memory,y,sizeof(y),yd,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&out));
        const OrtValue *in[]={a};OrtValue *output[]={out};
        check(api,api->Run(sessions[s],NULL,inputs,in,1,outputs,1,output));assert(output[0]==out);
        for(size_t r=0;r<M;r++)for(size_t c=0;c<N;c++){
            double sum=0;for(size_t q=0;q<K;q++)sum+=(double)x[r*K+q]*(double)b[q*N+c];
            assert(y[r*N+c]==(float)(2.0*sum));
        }
        assert(fwrite(y,sizeof(float),M*N,f)==M*N);
        api->ReleaseValue(a);api->ReleaseValue(out);
    }
    assert(fclose(f)==0);
    for(size_t s=0;s<SESSIONS;s++)api->ReleaseSession(sessions[s]);
    api->ReleasePrepackedWeightsContainer(packed);
    api->ReleaseMemoryInfo(memory);api->ReleaseSessionOptions(opts);api->ReleaseEnv(env);
    printf("ORT %s shared public prepacked container: %d independent sessions, %d runs, %d exact values\n",base->GetVersionString(),SESSIONS,RUNS,SESSIONS*RUNS*M*N);
    return 0;
}
