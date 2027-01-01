/* Independent native GGML graph products with real GGUF weights; explicitly
 * cropped learned grid, not upstream mtmd's canonical image resize path. */
#include <ggml.h>
#include <ggml-cpu.h>
#include <gguf.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { W=768, H=3072, HEADS=12, PATCH=16, SIDE=64, N=16, MERGE=4, O=576 };
static struct ggml_context * weights_ctx;
static void * alloc(size_t n){void *p=calloc(n,sizeof(float));if(!p)abort();return p;}
static struct ggml_tensor * weight(const char *name){
    struct ggml_tensor *t=ggml_get_tensor(weights_ctx,name);
    if(!t){fprintf(stderr,"missing %s\n",name);abort();}return t;
}
static const float * vec(const char *name,size_t n){
    struct ggml_tensor *t=weight(name);
    if(t->type!=GGML_TYPE_F32 || (size_t)ggml_nelements(t)!=n)abort();
    return (const float*)t->data;
}
static float * linear(const char *name,const char *bias,const float *x,size_t cols,size_t rows,size_t batch){
    struct ggml_tensor *packed=weight(name);
    if((size_t)ggml_nelements(packed)!=cols*rows)abort();
    size_t mem=(cols*rows+cols*batch+rows*batch)*sizeof(float)+32*1024*1024;
    struct ggml_context *ctx=ggml_init((struct ggml_init_params){mem,NULL,false});
    if(!ctx)abort();
    struct ggml_tensor *w=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,(int64_t)cols,(int64_t)rows);
    struct ggml_tensor *a=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,(int64_t)cols,(int64_t)batch);
    float *dest=w->data;
    if(packed->type==GGML_TYPE_F32)memcpy(dest,packed->data,cols*rows*sizeof(float));
    else{
        const struct ggml_type_traits *traits=ggml_get_type_traits(packed->type);
        if(!traits->to_float||(size_t)packed->ne[0]!=cols)abort();
        for(size_t r=0;r<rows;r++)traits->to_float((const char*)packed->data+r*packed->nb[1],dest+r*cols,(int64_t)cols);
    }
    memcpy(a->data,x,cols*batch*sizeof(float));
    struct ggml_tensor *y=ggml_mul_mat(ctx,w,a);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,y);
    if(ggml_graph_compute_with_ctx(ctx,graph,2)!=GGML_STATUS_SUCCESS)abort();
    float *result=alloc(rows*batch);
    memcpy(result,y->data,rows*batch*sizeof(float));
    if(bias){const float *b=vec(bias,rows);for(size_t i=0;i<rows*batch;i++)result[i]+=b[i%rows];}
    ggml_free(ctx);
    return result;
}
static float * layer_norm(const float*x,const char*w_name,const char*b_name){
    const float*w=vec(w_name,W),*b=vec(b_name,W);
    float*y=alloc(N*W);
    for(size_t n=0;n<N;n++){
        double mean=0.,var=0.;for(size_t j=0;j<W;j++)mean+=x[n*W+j];mean/=W;
        for(size_t j=0;j<W;j++){double d=(double)x[n*W+j]-mean;var+=d*d;}
        double inv=1./sqrt(var/W+1e-6);
        for(size_t j=0;j<W;j++)y[n*W+j]=(float)(((double)x[n*W+j]-mean)*inv)*w[j]+b[j];
    }return y;
}
static float * block_linear(int layer,const char*part,const float*x,size_t cols,size_t rows){
    char w[128],b[128];
    (void)snprintf(w,sizeof(w),"v.blk.%d.%s.weight",layer,part);
    (void)snprintf(b,sizeof(b),"v.blk.%d.%s.bias",layer,part);
    return linear(w,b,x,cols,rows,N);
}
static float * block_norm(int layer,int n,const float*x){
    char w[128],b[128];(void)snprintf(w,sizeof(w),"v.blk.%d.ln%d.weight",layer,n);
    (void)snprintf(b,sizeof(b),"v.blk.%d.ln%d.bias",layer,n);
    return layer_norm(x,w,b);
}
static float * attention(const float*q,const float*k,const float*v){
    float*out=alloc(N*W);
    size_t d=W/HEADS;
    for(size_t h=0;h<HEADS;h++)for(size_t i=0;i<N;i++){
        double s[N],den=0.;
        for(size_t t=0;t<N;t++){
            double dot=0.;
            for(size_t j=0;j<d;j++)dot+=(double)q[i*W+h*d+j]*k[t*W+h*d+j];
            s[t]=dot/sqrt((double)d);
        }
        double max=s[0];for(size_t t=1;t<N;t++)if(s[t]>max)max=s[t];
        for(size_t t=0;t<N;t++){s[t]=exp(s[t]-max);den+=s[t];}
        for(size_t j=0;j<d;j++){double sum=0.;for(size_t t=0;t<N;t++)sum+=s[t]/den*v[t*W+h*d+j];out[i*W+h*d+j]=(float)sum;}
    }return out;
}
int main(int argc,char**argv){
    if(argc!=4)return 2;
    ggml_cpu_init();
    struct gguf_context *gguf=gguf_init_from_file(argv[1],(struct gguf_init_params){false,&weights_ctx});
    if(!gguf||!weights_ctx)return 1;
    const size_t stride=SIDE*3+5;
    unsigned char pixels[SIDE*(SIDE*3+5)];
    FILE*f=fopen(argv[2],"rb");if(!f||fread(pixels,1,sizeof(pixels),f)!=sizeof(pixels)||fgetc(f)!=EOF)return 2;
    fclose(f);
    float *patches=alloc(N*PATCH*PATCH*3);
    for(size_t py=0;py<4;py++)for(size_t px=0;px<4;px++)for(size_t c=0;c<3;c++)for(size_t y=0;y<PATCH;y++)for(size_t x=0;x<PATCH;x++){
        size_t pixel=(py*PATCH+y)*stride+(px*PATCH+x)*3+c;
        size_t target=(py*4+px)*PATCH*PATCH*3+c*PATCH*PATCH+y*PATCH+x;
        patches[target]=((float)pixels[pixel]/255.f-.5f)/.5f;
    }
    float*features=linear("v.patch_embd.weight","v.patch_embd.bias",patches,PATCH*PATCH*3,W,N);free(patches);
    const float*pos=vec("v.position_embd.weight",1024*W);
    for(size_t y=0;y<4;y++)for(size_t x=0;x<4;x++)for(size_t d=0;d<W;d++)features[(y*4+x)*W+d]+=pos[((y+2)*32+x+3)*W+d];
    // This is an independent layer-major implementation. Only actual weight
    // matmul operations use upstream GGML F32 graph computation.
    for(int layer=0;layer<12;layer++){
        float *z=block_norm(layer,1,features);
        float *q=block_linear(layer,"attn_q",z,W,W),*k=block_linear(layer,"attn_k",z,W,W),*v=block_linear(layer,"attn_v",z,W,W);
        free(z);float*a=attention(q,k,v);free(q);free(k);free(v);
        float*o=block_linear(layer,"attn_out",a,W,W);free(a);
        for(size_t j=0;j<N*W;j++)features[j]+=o[j];
        free(o);z=block_norm(layer,2,features);
        // Actual older Idefics3 weight names are swapped; verify shape in linear().
        float*h=block_linear(layer,"ffn_down",z,W,H);free(z);
        for(size_t j=0;j<N*H;j++){double x=h[j];h[j]=(float)(0.5*x*(1.+tanh(sqrt(2./3.14159265358979323846)*(x+.044715*x*x*x))));}
        o=block_linear(layer,"ffn_up",h,H,W);free(h);
        for(size_t j=0;j<N*W;j++){features[j]+=o[j];}
        free(o);
    }
    float*normalized=layer_norm(features,"v.post_ln.weight","v.post_ln.bias");free(features);
    // One 4x4 patch group; pixel shuffle order = row-major feature vectors.
    float*embedded=linear("mm.model.fc.weight",NULL,normalized,W*MERGE*MERGE,O,1);
    FILE*out=fopen(argv[3],"wb");
    int status= !out||fwrite(normalized,sizeof(float),N*W,out)!=N*W||fwrite(embedded,sizeof(float),O,out)!=O;
    if(out)status|=fclose(out)!=0;
    free(normalized);free(embedded);ggml_free(weights_ctx);gguf_free(gguf);
    return status;
}
