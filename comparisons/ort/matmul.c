/* Native CPU matmul comparison through public C APIs. This program creates
 * its own ONNX graph and deterministic data, without Python or a model
 * download. ORT is optional and never a dependency of AixrTensor. */
#define _POSIX_C_SOURCE 200809L
#include <aixr.h>
#include <onnxruntime_c_api.h>
#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { samples = 31, warmups = 5 };
struct msg { unsigned char data[1024]; size_t n; };
static void push(struct msg *m, unsigned char value) {
    assert(m->n < sizeof(m->data)); m->data[m->n++] = value;
}
static void varint(struct msg *m, uint64_t value) {
    while (value >= 128) {
        push(m, (unsigned char)((value & 127) | 128)); value >>= 7;
    }
    push(m, (unsigned char)value);
}
static void field_var(struct msg *m, unsigned field, uint64_t value) {
    varint(m, (uint64_t)field << 3); varint(m, value);
}
static void field_bytes(struct msg *m, unsigned field, const void *data, size_t n) {
    varint(m, ((uint64_t)field << 3) | 2); varint(m, n);
    assert(n <= sizeof(m->data) - m->n);
    memcpy(m->data + m->n, data, n); m->n += n;
}
static void str_field(struct msg *m, unsigned field, const char *s) {
    field_bytes(m, field, s, strlen(s));
}
static void child(struct msg *m, unsigned field, const struct msg *s) {
    field_bytes(m, field, s->data, s->n);
}
static struct msg info(const char *name, unsigned dtype, size_t rows, size_t cols) {
    struct msg out = {0}, type = {0}, tensor = {0}, shape = {0}, r = {0}, c = {0};
    field_var(&r, 1, rows); field_var(&c, 1, cols);
    child(&shape, 1, &r); child(&shape, 1, &c);
    field_var(&tensor, 1, dtype); child(&tensor, 2, &shape);
    child(&type, 1, &tensor); str_field(&out, 1, name); child(&out, 2, &type);
    return out;
}
static struct msg matmul_model(unsigned dtype, size_t m, size_t k, size_t n) {
    struct msg graph = {0}, result = {0}, node = {0}, opset = {0};
    str_field(&node, 1, "A"); str_field(&node, 1, "B");
    str_field(&node, 2, "Y"); str_field(&node, 4, "MatMul");
    child(&graph, 1, &node); str_field(&graph, 2, "native_matmul_compare");
    struct msg a = info("A", dtype, m, k), b = info("B", dtype, k, n);
    struct msg c = info("Y", dtype, m, n);
    child(&graph, 11, &a); child(&graph, 11, &b); child(&graph, 12, &c);
    field_var(&opset, 2, 13); field_var(&result, 1, 9);
    child(&result, 7, &graph); child(&result, 8, &opset); return result;
}
static void check(const OrtApi *api, OrtStatus *status) {
    if (status) {
        fprintf(stderr, "ORT: %s\n", api->GetErrorMessage(status));
        api->ReleaseStatus(status); exit(1);
    }
}
static void ax(aixr_status_t s) {
    if (s != AIXR_OK) {
        fprintf(stderr, "Aixr: %s\n", aixr_status_name(s)); exit(1);
    }
}
static void *allocate(size_t n, size_t elem) {
    void *p = calloc(n, elem); if (!p) { perror("calloc"); exit(1); } return p;
}
static void fill(void *p, size_t n, uint64_t seed, int f64) {
    for (size_t i = 0; i < n; ++i) {
        seed = seed * UINT64_C(6364136223846793005) + 1;
        double x = (double)((seed >> 33) % 2049) / 1024.0 - 1.0;
        if (f64) ((double *)p)[i] = x; else ((float *)p)[i] = (float)x;
    }
}
static double at(const void *p, size_t i, int f64) {
    return f64 ? ((const double *)p)[i] : ((const float *)p)[i];
}
static uint64_t now_ns(void) {
    struct timespec t; if (clock_gettime(CLOCK_MONOTONIC, &t)) { perror("clock"); exit(1); }
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}
static int compare_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}
static void stats(const char *name, const uint64_t *s) {
    uint64_t order[samples]; memcpy(order, s, sizeof(order));
    qsort(order, samples, sizeof(order[0]), compare_u64);
    printf(" %s_median_ms=%.6f %s_p95_ms=%.6f", name, order[samples/2]/1e6,
           name, order[(95*samples+99)/100-1]/1e6);
}
static void raw_samples(const char *name, const uint64_t *s) {
    printf("SAMPLE_NS engine=%s values=", name);
    for (size_t i = 0; i < samples; ++i) printf("%s%" PRIu64, i ? "," : "", s[i]);
    putchar('\n');
}
static void assert_value(double actual, double ref, int f64) {
    double tol = (f64 ? 1e-11 : 3e-5) + (f64 ? 1e-11 : 2e-5) * fabs(ref);
    if (!isfinite(actual) || !isfinite(ref) || fabs(actual-ref) > tol) {
        fprintf(stderr, "pre-timing parity failed %g vs %g (tol=%g)\n", actual, ref, tol);
        exit(1);
    }
}
static OrtValue *ort_run(const OrtApi *api, OrtSession *session, OrtValue *a, OrtValue *b) {
    const char *inputs[] = {"A","B"}, *outputs[] = {"Y"};
    const OrtValue *values[] = {a,b}; OrtValue *out = NULL;
    check(api, api->Run(session, NULL, inputs, values, 2, outputs, 1, &out));
    assert(out); return out;
}
static uint64_t time_native(aixr_context_t ctx, aixr_tensor_t a, aixr_tensor_t b) {
    aixr_tensor_t out = 0; uint64_t begin = now_ns();
    ax(aixr_tensor_matmul(ctx, a, b, &out)); uint64_t elapsed = now_ns()-begin;
    ax(aixr_tensor_release(ctx,out)); return elapsed;
}
static uint64_t time_ort(const OrtApi *api, OrtSession *session, OrtValue *a, OrtValue *b) {
    uint64_t begin = now_ns(); OrtValue *out = ort_run(api,session,a,b);
    uint64_t elapsed = now_ns()-begin; api->ReleaseValue(out); return elapsed;
}
static void run(const OrtApi *api, OrtEnv *env, size_t m, size_t k, size_t n, int f64, int bench) {
    const size_t count_a=m*k, count_b=k*n, count_y=m*n, elem=f64?8:4;
    const ONNXTensorElementDataType dt=f64?ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    void *a=allocate(count_a,elem), *b=allocate(count_b,elem), *native=allocate(count_y,elem);
    fill(a,count_a,1,f64); fill(b,count_b,2,f64);
    aixr_context_t ctx=0; aixr_tensor_t aa=0,bb=0,yy=0;
    size_t sa[]={m,k}, sb[]={k,n}; ax(aixr_context_create(NULL,&ctx));
    if (f64) { ax(aixr_tensor_create_f64(ctx,a,count_a,sa,2,&aa)); ax(aixr_tensor_create_f64(ctx,b,count_b,sb,2,&bb)); }
    else { ax(aixr_tensor_create_f32(ctx,a,count_a,sa,2,&aa)); ax(aixr_tensor_create_f32(ctx,b,count_b,sb,2,&bb)); }
    OrtSessionOptions *options=NULL; OrtSession *session=NULL; OrtAllocator *alloc=NULL;
    check(api,api->CreateSessionOptions(&options));
    check(api,api->SetIntraOpNumThreads(options,1)); check(api,api->SetInterOpNumThreads(options,1));
    struct msg model=matmul_model((unsigned)dt,m,k,n);
    check(api,api->CreateSessionFromArray(env,model.data,model.n,options,&session));
    check(api,api->GetAllocatorWithDefaultOptions(&alloc));
    OrtValue *oa=NULL,*ob=NULL; int64_t osa[]={(int64_t)m,(int64_t)k},osb[]={(int64_t)k,(int64_t)n};
    void *pa=NULL,*pb=NULL,*py=NULL;
    check(api,api->CreateTensorAsOrtValue(alloc,osa,2,dt,&oa)); check(api,api->CreateTensorAsOrtValue(alloc,osb,2,dt,&ob));
    check(api,api->GetTensorMutableData(oa,&pa)); check(api,api->GetTensorMutableData(ob,&pb));
    memcpy(pa,a,count_a*elem); memcpy(pb,b,count_b*elem);
    OrtValue *oy=ort_run(api,session,oa,ob); check(api,api->GetTensorMutableData(oy,&py));
    OrtTensorTypeAndShapeInfo *info=NULL; int64_t dims[2]; size_t rank=0, count=0;
    ONNXTensorElementDataType output_type;
    check(api,api->GetTensorTypeAndShape(oy,&info)); check(api,api->GetDimensionsCount(info,&rank));
    assert(rank==2); check(api,api->GetDimensions(info,dims,2)); check(api,api->GetTensorShapeElementCount(info,&count));
    check(api,api->GetTensorElementType(info,&output_type)); assert(output_type==dt && dims[0]==(int64_t)m && dims[1]==(int64_t)n && count==count_y);
    api->ReleaseTensorTypeAndShapeInfo(info);
    ax(aixr_tensor_matmul(ctx,aa,bb,&yy)); size_t shape[2]; aixr_tensor_info_t meta;
    ax(aixr_tensor_info(ctx,yy,&meta)); ax(aixr_tensor_shape(ctx,yy,shape,2,&rank));
    assert(rank==2 && shape[0]==m && shape[1]==n && meta.elements==count_y && meta.dtype==(f64?AIXR_DTYPE_F64:AIXR_DTYPE_F32));
    if (f64) ax(aixr_tensor_read_f64(ctx,yy,native,count_y,&count));
    else ax(aixr_tensor_read_f32(ctx,yy,native,count_y,&count));
    assert(count==count_y);
    double max_native=0,max_ort=0,max_parity=0;
    for (size_t i=0;i<m;++i) for (size_t j=0;j<n;++j) {
        double sum=0; for (size_t p=0;p<k;++p) sum+=at(a,i*k+p,f64)*at(b,p*n+j,f64);
        double x=at(native,i*n+j,f64), y=at(py,i*n+j,f64);
        assert_value(x,sum,f64); assert_value(y,sum,f64); assert_value(x,y,f64);
        max_native=fmax(max_native,fabs(x-sum)); max_ort=fmax(max_ort,fabs(y-sum)); max_parity=fmax(max_parity,fabs(x-y));
    }
    ax(aixr_tensor_release(ctx,yy)); api->ReleaseValue(oy);
    printf("PARITY PASS dtype=%s m=%zu k=%zu n=%zu max_native_oracle=%.12g max_ort_oracle=%.12g max_parity=%.12g logical_input_bytes=%zu logical_output_bytes=%zu transfer_bytes=0\n",
           f64?"F64":"F32",m,k,n,max_native,max_ort,max_parity,(count_a+count_b)*elem,count_y*elem);
    if (bench) {
        for (size_t i=0;i<warmups;++i) { (void)time_native(ctx,aa,bb); (void)time_ort(api,session,oa,ob); }
        uint64_t x[samples], y[samples];
        for (size_t i=0;i<samples;++i) {
            if (i%2) { y[i]=time_ort(api,session,oa,ob); x[i]=time_native(ctx,aa,bb); }
            else { x[i]=time_native(ctx,aa,bb); y[i]=time_ort(api,session,oa,ob); }
        }
        printf("TIMING dtype=%s m=%zu k=%zu n=%zu samples=%d warmups=%d",f64?"F64":"F32",m,k,n,samples,warmups);
        stats("native",x); stats("ort",y); putchar('\n'); raw_samples("native",x); raw_samples("ort",y);
    }
    api->ReleaseValue(oa); api->ReleaseValue(ob); api->ReleaseSession(session); api->ReleaseSessionOptions(options);
    ax(aixr_tensor_release(ctx,aa)); ax(aixr_tensor_release(ctx,bb)); ax(aixr_context_destroy(ctx));
    free(a); free(b); free(native);
}
int main(int argc,char **argv) {
    int bench=argc==2&&!strcmp(argv[1],"--benchmark");
    if (argc>1&&!bench) { fprintf(stderr,"usage: %s [--benchmark]\n",argv[0]); return 2; }
    const OrtApiBase *base=OrtGetApiBase(); assert(base);
    const OrtApi *api=base->GetApi(ORT_API_VERSION); assert(api);
    printf("ORT version=%s CPU 1 thread; native C API; finite dyadic values\n",base->GetVersionString());
    OrtEnv *env=NULL; check(api,api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"aixr_compare",&env));
    const size_t shapes[][3]={{1,1,1},{2,3,4},{7,11,9},{17,63,3},{33,49,65},{192,192,192},{257,251,259}};
    for (int f64=0;f64<2;++f64) for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i)
        run(api,env,shapes[i][0],shapes[i][1],shapes[i][2],f64,bench&&i>=5);
    api->ReleaseEnv(env); return 0;
}
