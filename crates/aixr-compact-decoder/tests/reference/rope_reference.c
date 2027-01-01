/* Independent ordinary RoPE reference graph on pinned GGML CPU. */
#include <ggml.h>
#include <ggml-cpu.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t state = 0x19ab27cdu;
static float value(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (float)((int32_t)(state % 65537) - 32768) / 8192.0f;
}
static void word(FILE *f, uint32_t x) {
    unsigned char b[4] = {(unsigned char)x,(unsigned char)(x>>8),(unsigned char)(x>>16),(unsigned char)(x>>24)};
    if (fwrite(b,1,4,f)!=4) exit(3);
}
static void values(FILE *f, struct ggml_tensor *t, int n) {
    for(int i=0;i<n;i++){float v=ggml_get_f32_1d(t,i);uint32_t b;memcpy(&b,&v,4);word(f,b);}
}
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    FILE *f=fopen(argv[1],"wb");if(!f)return 3;
    const int starts[]={0,2,66}, positions[]={2,64,3}, heads[]={9,3};
    word(f,12);
    for(unsigned c=0;c<3;c++)for(unsigned h=0;h<2;h++)for(int variant=0;variant<2;variant++){
        const int width=64, n=width*heads[h]*positions[c];
        struct ggml_context *ctx=ggml_init((struct ggml_init_params){16u*1024u*1024u,NULL,false});
        if(!ctx)return 4;
        struct ggml_tensor *x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,heads[h],positions[c]);
        struct ggml_tensor *p=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,positions[c]);
        for(int i=0;i<n;i++)ggml_set_f32_1d(x,i,value()*(variant?3.0f:1.0f));
        for(int i=0;i<positions[c];i++)ggml_set_i32_1d(p,i,starts[c]+i);
        struct ggml_tensor *out=ggml_rope_ext(ctx,x,p,NULL,width,GGML_ROPE_TYPE_NORMAL,4096,100000.0f,1.0f,0.0f,1.0f,0.0f,0.0f);
        struct ggml_cgraph *graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,out);
        if(ggml_graph_compute_with_ctx(ctx,graph,1)!=GGML_STATUS_SUCCESS)return 5;
        word(f,(uint32_t)starts[c]);word(f,(uint32_t)width);word(f,(uint32_t)heads[h]);word(f,(uint32_t)positions[c]);
        values(f,x,n);values(f,out,n);ggml_free(ctx);
    }
    return fclose(f)!=0;
}
