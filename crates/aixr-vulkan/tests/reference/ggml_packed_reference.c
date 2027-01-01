/* Independent fixture writer using the actual pinned upstream GGML codecs. */
#include <ggml.h>
#include <ggml-quants.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc,char **argv){
    if(argc!=2)return 1;
    FILE *file=fopen(argv[1],"wb");if(!file)return 2;
    const size_t n=3u*768u;
    float *input=malloc(n*sizeof(float)),*decoded=malloc(n*sizeof(float));
    if(!input||!decoded)return 3;
    for(size_t i=0;i<n;++i)input[i]=((float)((i*19+i/11*37)%337)-168.0f)/31.0f;
    const int types[]={2,8,10,11,12,13,14,15};
    for(size_t k=0;k<sizeof(types)/sizeof(types[0]);++k){
        int id=types[k];const struct ggml_type_traits *t=ggml_get_type_traits((enum ggml_type)id);
        if(!t||t->blck_size<=0||n%(size_t)t->blck_size!=0)return 4;
        size_t bytes=n/(size_t)t->blck_size*t->type_size;
        void *packed=calloc(1,bytes);if(!packed)return 5;
        if(id==15){
            quantize_row_q8_K_ref(input,(block_q8_K*)packed,(int64_t)n);
            dequantize_row_q8_K((const block_q8_K*)packed,decoded,(int64_t)n);
        }else{
            if(!t->from_float_ref||!t->to_float)return 6;
            t->from_float_ref(input,packed,(int64_t)n);t->to_float(packed,decoded,(int64_t)n);
        }
        if(fwrite(packed,1,bytes,file)!=bytes||fwrite(decoded,sizeof(float),n,file)!=n)return 7;
        printf("GGML actual %s bytes=%zu values=%zu\n",t->type_name,bytes,n);free(packed);
    }
    free(input);free(decoded);return fclose(file)==0?0:8;
}
