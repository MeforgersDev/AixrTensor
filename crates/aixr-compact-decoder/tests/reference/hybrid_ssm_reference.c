/* Native GGML SSM scan oracle, using public graph and CPU execution APIs. */
#include <ggml.h>
#include <ggml-cpu.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
static int read_into(FILE *f,struct ggml_tensor *a){
    return fread(a->data,1,ggml_nbytes(a),f)!=ggml_nbytes(a);
}
int main(int argc,char **argv){
    if(argc!=6)return 2;
    const int w=atoi(argv[1]), n=atoi(argv[2]), t=atoi(argv[3]);
    if(w<=0||w>64||n<=0||n>64||t<=0||t>64)return 3;
    struct ggml_context *ctx=ggml_init((struct ggml_init_params){16*1024*1024,NULL,false});
    if(!ctx)return 4;
    struct ggml_tensor *s=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,n,1,w,1);
    struct ggml_tensor *x=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,1,w,t,1);
    struct ggml_tensor *dt=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,w,t,1);
    struct ggml_tensor *A=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,n,w);
    struct ggml_tensor *B=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,n,1,t,1);
    struct ggml_tensor *C=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,n,1,t,1);
    struct ggml_tensor *ids=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,1);
    ((int32_t*)ids->data)[0]=0;
    FILE *f=fopen(argv[4],"rb");
    if(!f){ggml_free(ctx);return 5;}
    int fail=read_into(f,s)||read_into(f,x)||read_into(f,dt)||read_into(f,A)||read_into(f,B)||read_into(f,C)||fgetc(f)!=EOF;
    fclose(f);
    if(fail){ggml_free(ctx);return 6;}
    struct ggml_tensor *y=ggml_ssm_scan(ctx,s,x,dt,A,B,C,ids,1);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,y);
    enum ggml_status status=ggml_graph_compute_with_ctx(ctx,graph,1);
    if(status!=GGML_STATUS_SUCCESS){ggml_free(ctx);return 7;}
    if(ggml_nelements(y)!=(int64_t)w*(t+n)){ggml_free(ctx);return 8;}
    FILE *out=fopen(argv[5],"wb");
    if(!out){ggml_free(ctx);return 9;}
    fail=fwrite(y->data,1,ggml_nbytes(y),out)!=ggml_nbytes(y);
    fail|=fclose(out)!=0;
    ggml_free(ctx);
    return fail;
}
