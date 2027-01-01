/* Independent pinned GGML CPU numerical primitives. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

extern void ggml_vec_dot_f32(int, float *, size_t, const float *, size_t, const float *, size_t, int);
extern double ggml_vec_soft_max_f32(int, float *, const float *, float);
extern void ggml_vec_swiglu_f32(int, float *, const float *, const float *);

static uint32_t seed = 0x94a3bb21u;
static float sample(void) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return (float)((int32_t)(seed % 65537) - 32768) / 4096.0f;
}
static void word(FILE *f, uint32_t x) {
    unsigned char b[4] = {(unsigned char)x, (unsigned char)(x>>8), (unsigned char)(x>>16), (unsigned char)(x>>24)};
    if (fwrite(b, 1, 4, f) != 4) exit(3);
}
static void values(FILE *f, const float *a, int n) {
    for(int i=0;i<n;i++) { uint32_t x; memcpy(&x,&a[i],4);word(f,x); }
}
int main(int argc, char **argv) {
    if(argc!=2) return 2;
    FILE *f=fopen(argv[1],"wb"); if(!f) return 3;
    const int sizes[]={32,64,96,128,256,512,1536};
    word(f,7*3*4);
    for(uint32_t op=0;op<3;op++) for(unsigned j=0;j<7;j++) for(int variant=0;variant<4;variant++){
        int n=sizes[j];float *a=malloc((size_t)n*4), *b=malloc((size_t)n*4), *out=malloc((size_t)n*4);
        if(!a||!b||!out) return 4;
        for(int i=0;i<n;i++){a[i]=sample()*(variant==1?0.001f:variant==2?16.0f:1.0f);b[i]=sample();}
        if(op==1) { for(int i=n/2+1;i<n;i++) if(variant==3)a[i]=-INFINITY; }
        if(op==2&&variant==3){ const float anchors[]={-150,-104,-100,-90,-1,0,1,100};for(int i=0;i<n;i+=8) a[i]=anchors[(i/8)%8];}
        word(f,op);word(f,(uint32_t)n);values(f,a,n);if(op!=1)values(f,b,n);
        if(op==0){ggml_vec_dot_f32(n,out,0,a,0,b,0,1);values(f,out,1);}
        if(op==1){float max=-INFINITY;for(int i=0;i<n;i++)if(a[i]>max)max=a[i];double s=ggml_vec_soft_max_f32(n,out,a,max);float k=(float)(1.0/s);for(int i=0;i<n;i++)out[i]*=k;values(f,out,n);}
        if(op==2){ggml_vec_swiglu_f32(n,out,a,b);values(f,out,n);}
        free(a);free(b);free(out);
    }
    return fclose(f)!=0;
}
