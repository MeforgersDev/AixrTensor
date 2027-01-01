/* Actual external native oneDNN reference, no implementation copied. */
#include <oneapi/dnnl/dnnl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define REQUIRE(call) do { dnnl_status_t s=(call); if(s!=dnnl_success){fprintf(stderr,#call ": status=%d\n",(int)s);return 1;} }while(0)
static int bf16_matmul(const uint16_t *a,const uint16_t *b,float *c,dnnl_dim_t m,dnnl_dim_t k,dnnl_dim_t n){
    dnnl_engine_t engine;dnnl_stream_t stream;dnnl_memory_desc_t ma,mb,mc;dnnl_primitive_desc_t desc;dnnl_primitive_t primitive;dnnl_memory_t sa,sb,sc;
    dnnl_dims_t dims_a={m,k},dims_b={k,n},dims_c={m,n};
    REQUIRE(dnnl_engine_create(&engine,dnnl_cpu,0));
    REQUIRE(dnnl_stream_create(&stream,engine,dnnl_stream_default_flags));
    REQUIRE(dnnl_memory_desc_create_with_tag(&ma,2,dims_a,dnnl_bf16,dnnl_ab));
    REQUIRE(dnnl_memory_desc_create_with_tag(&mb,2,dims_b,dnnl_bf16,dnnl_ab));
    REQUIRE(dnnl_memory_desc_create_with_tag(&mc,2,dims_c,dnnl_f32,dnnl_ab));
    REQUIRE(dnnl_matmul_primitive_desc_create(&desc,engine,ma,mb,NULL,mc,NULL));
    REQUIRE(dnnl_primitive_create(&primitive,desc));
    REQUIRE(dnnl_memory_create(&sa,ma,engine,(void *)a));
    REQUIRE(dnnl_memory_create(&sb,mb,engine,(void *)b));
    REQUIRE(dnnl_memory_create(&sc,mc,engine,c));
    const dnnl_exec_arg_t args[]={{DNNL_ARG_SRC,sa},{DNNL_ARG_WEIGHTS,sb},{DNNL_ARG_DST,sc}};
    REQUIRE(dnnl_primitive_execute(primitive,stream,3,args));
    REQUIRE(dnnl_stream_wait(stream));
    REQUIRE(dnnl_memory_destroy(sc));REQUIRE(dnnl_memory_destroy(sb));REQUIRE(dnnl_memory_destroy(sa));
    REQUIRE(dnnl_primitive_destroy(primitive));REQUIRE(dnnl_primitive_desc_destroy(desc));
    REQUIRE(dnnl_memory_desc_destroy(mc));REQUIRE(dnnl_memory_desc_destroy(mb));REQUIRE(dnnl_memory_desc_destroy(ma));
    REQUIRE(dnnl_stream_destroy(stream));REQUIRE(dnnl_engine_destroy(engine));
    return 0;
}
int main(int argc,char **argv){
    if(argc!=7)return 2;
    const dnnl_version_t *version=dnnl_version();
    if(version->major!=3||version->minor!=7||version->patch!=2){fprintf(stderr,"unexpected oneDNN version %d.%d.%d\n",version->major,version->minor,version->patch);return 2;}
    const uint16_t little=1;if(*(const uint8_t *)&little!=1)return 2;
    char *end;unsigned long mm=strtoul(argv[2],&end,10);if(*end||mm==0||mm>512)return 2;
    unsigned long kk=strtoul(argv[3],&end,10);if(*end||kk==0||kk>512)return 2;
    unsigned long nn=strtoul(argv[4],&end,10);if(*end||nn==0||nn>512)return 2;
    dnnl_dim_t m=(dnnl_dim_t)mm,k=(dnnl_dim_t)kk,n=(dnnl_dim_t)nn;
    int bf=strcmp(argv[1],"bf16")==0,us=strcmp(argv[1],"u8i8")==0,ss=strcmp(argv[1],"i8i8")==0,aff=strcmp(argv[1],"affine")==0;
    if(!bf&&!us&&!ss&&!aff)return 2;
    size_t as=(size_t)m*(size_t)k,bs=(size_t)k*(size_t)n,cs=(size_t)m*(size_t)n;
    size_t width=bf?2:1;
    void *a=malloc(as*width),*b=malloc(bs*width),*c=calloc(cs,4);
    if(!a||!b||!c)return 1;
    FILE *f=fopen(argv[5],"rb");if(!f)return 1;
    uint8_t za[512],zb[512];
    if(fread(a,width,as,f)!=as||fread(b,width,bs,f)!=bs)return 1;
    if(aff&&(fread(za,1,(size_t)m,f)!=(size_t)m||fread(zb,1,(size_t)n,f)!=(size_t)n))return 1;
    if(fgetc(f)!=EOF||fclose(f)!=0)return 1;
    int32_t offset=0;
    if(us){REQUIRE(dnnl_gemm_u8s8s32('N','N','F',m,n,k,1.,a,k,0,b,n,0,0.,c,n,&offset));}
    if(ss){REQUIRE(dnnl_gemm_s8s8s32('N','N','F',m,n,k,1.,a,k,0,b,n,0,0.,c,n,&offset));}
    if(aff){
        for(dnnl_dim_t i=0;i<m;i++)for(dnnl_dim_t j=0;j<n;j++){
            const int8_t bo=(int8_t)(zb[j]^0x80);
            REQUIRE(dnnl_gemm_u8s8s32('N','N','F',1,1,k,1.,(const uint8_t*)a+i*k,k,za[i],(const int8_t*)b+j,n,bo,0.,(int32_t*)c+i*n+j,1,&offset));
        }
    }
    if(bf&&bf16_matmul(a,b,c,m,k,n)!=0)return 1;
    f=fopen(argv[6],"wb");if(!f||fwrite(c,4,cs,f)!=cs||fclose(f)!=0)return 1;
    free(c);free(b);free(a);return 0;
}
