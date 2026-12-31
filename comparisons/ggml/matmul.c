/* Optional actual GGML CPU comparator, independent implementation of the
 * fixture and oracle. The native library never delegates work to GGML. */
#define _POSIX_C_SOURCE 200809L
#include <aixr.h>
#include <ggml.h>
#include <ggml-cpu.h>
#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { samples=31, warmups=5 };
static void ax(aixr_status_t s) {
    if (s != AIXR_OK) { fprintf(stderr,"Aixr error: %s\n",aixr_status_name(s)); exit(1); }
}
static float *allocate(size_t n) {
    float *p=calloc(n,sizeof(*p)); if(!p){perror("calloc");exit(1);} return p;
}
static void fill(float *p,size_t n,uint64_t seed) {
    for(size_t i=0;i<n;++i) {
        seed=seed*UINT64_C(6364136223846793005)+1;
        p[i]=(float)((seed>>33)%2049)/1024.0f-1.0f;
    }
}
static void close_value(double x,double y) {
    if(!isfinite(x)||!isfinite(y)||fabs(x-y)>3e-5+2e-5*fabs(y)){
        fprintf(stderr,"matrix parity failure %.12g %.12g\n",x,y);exit(1);
    }
}
static uint64_t now_ns(void) {
    struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t)){perror("clock");exit(1);}
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static int order_u64(const void *a,const void *b) {
    uint64_t x=*(const uint64_t *)a,y=*(const uint64_t *)b;return(x>y)-(x<y);
}
static void run(size_t m,size_t k,size_t n,int benchmark) {
    size_t ca=m*k,cb=k*n,cy=m*n;
    float *a=allocate(ca),*b=allocate(cb),*native=allocate(cy);
    fill(a,ca,1);fill(b,cb,2);
    /* GGML ne[0] is contiguous, and mul_mat takes the right operand
       as rows of its transpose. Convert before timing both. */
    struct ggml_init_params params={.mem_size=16*1024*1024,.mem_buffer=NULL,.no_alloc=false};
    struct ggml_context *ctx=ggml_init(params);assert(ctx);
    struct ggml_tensor *ga=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,(int64_t)k,(int64_t)m);
    struct ggml_tensor *gb=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,(int64_t)k,(int64_t)n);
    assert(ga&&gb);memcpy(ggml_get_data_f32(ga),a,ca*sizeof(float));
    float *bt=ggml_get_data_f32(gb);
    for(size_t j=0;j<n;++j)for(size_t p=0;p<k;++p)bt[j*k+p]=b[p*n+j];
    struct ggml_tensor *gy=ggml_mul_mat(ctx,gb,ga); assert(gy&&gy->type==GGML_TYPE_F32&&gy->ne[0]==(int64_t)n&&gy->ne[1]==(int64_t)m);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);assert(graph);ggml_build_forward_expand(graph,gy);
    assert(ggml_graph_compute_with_ctx(ctx,graph,1)==GGML_STATUS_SUCCESS);
    aixr_context_t own=0; aixr_tensor_t aa=0,bb=0,yy=0; size_t sa[]={m,k},sb[]={k,n},shape[2],rank=0,count=0;
    ax(aixr_context_create(NULL,&own));ax(aixr_tensor_create_f32(own,a,ca,sa,2,&aa));ax(aixr_tensor_create_f32(own,b,cb,sb,2,&bb));
    ax(aixr_tensor_matmul(own,aa,bb,&yy));ax(aixr_tensor_shape(own,yy,shape,2,&rank));
    assert(rank==2&&shape[0]==m&&shape[1]==n);ax(aixr_tensor_read_f32(own,yy,native,cy,&count));assert(count==cy);
    const float *ref=ggml_get_data_f32(gy);
    double en=0,eg=0,ep=0;
    for(size_t i=0;i<m;++i)for(size_t j=0;j<n;++j){
        double oracle=0;for(size_t p=0;p<k;++p)oracle+=(double)a[i*k+p]*(double)b[p*n+j];
        double x=native[i*n+j],y=ref[i*n+j];close_value(x,oracle);close_value(y,oracle);close_value(x,y);
        en=fmax(en,fabs(x-oracle));eg=fmax(eg,fabs(y-oracle));ep=fmax(ep,fabs(x-y));
    }
    printf("PARITY PASS dtype=F32 m=%zu k=%zu n=%zu max_native_oracle=%.12g max_ggml_oracle=%.12g max_parity=%.12g logical_input_bytes=%zu logical_output_bytes=%zu transfer_bytes=0\n",m,k,n,en,eg,ep,(ca+cb)*sizeof(float),cy*sizeof(float));
    if(benchmark){
        /* GGML's output lives in the persistent graph arena. Only the
           compute call is timed; this is not equivalent to a native API
           that allocates a new result handle. */
        struct ggml_cplan plan=ggml_graph_plan(graph,1,NULL);
        plan.work_data=plan.work_size?calloc(1,plan.work_size):NULL;
        if(plan.work_size&&!plan.work_data){perror("calloc");exit(1);}
        uint64_t times[samples],sorted[samples];
        for(size_t i=0;i<warmups+samples;++i){
            uint64_t t=now_ns();enum ggml_status status=ggml_graph_compute(graph,&plan);uint64_t elapsed=now_ns()-t;
            assert(status==GGML_STATUS_SUCCESS);
            if(i>=warmups)times[i-warmups]=elapsed;
        }
        for(size_t i=0;i<cy;++i)close_value(ref[i],native[i]);
        memcpy(sorted,times,sizeof(sorted));qsort(sorted,samples,sizeof(sorted[0]),order_u64);
        printf("TIMING dtype=F32 m=%zu k=%zu n=%zu scope=persistent_graph_compute samples=%d warmups=%d ggml_median_ms=%.6f ggml_p95_ms=%.6f work_buffer_bytes=%zu\n",m,k,n,samples,warmups,sorted[samples/2]/1e6,sorted[(95*samples+99)/100-1]/1e6,plan.work_size);
        printf("SAMPLE_NS engine=ggml values=");for(size_t i=0;i<samples;++i)printf("%s%" PRIu64,i?",":"",times[i]);putchar('\n');
        free(plan.work_data);
    }
    ax(aixr_context_destroy(own));ggml_free(ctx);free(a);free(b);free(native);
}
int main(int argc,char **argv){
    int bench=argc==2&&!strcmp(argv[1],"--benchmark");
    if(argc>1&&!bench){fprintf(stderr,"usage: %s [--benchmark]\n",argv[0]);return 2;}
    const size_t shapes[][3]={{1,1,1},{2,3,4},{7,11,9},{17,63,3},{33,49,65},{192,192,192},{257,251,259}};
    for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i)run(shapes[i][0],shapes[i][1],shapes[i][2],bench&&i>=5);
    return 0;
}
