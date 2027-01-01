/* Original independent caller of the pinned public GGML type traits. */
#include <ggml.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int read_exact(const char *path, void *data, size_t n){
    FILE *f=fopen(path,"rb");
    if(!f)return 1;
    int fail=fread(data,1,n,f)!=n || fgetc(f)!=EOF;
    if(fclose(f)!=0)fail=1;
    return fail;
}
static int write_exact(const char *path, const void *data,size_t n){
    FILE *f=fopen(path,"wb");
    if(!f)return 1;
    int fail=fwrite(data,1,n,f)!=n;
    if(fclose(f)!=0)fail=1;
    return fail;
}
int main(int argc,char **argv){
    if(argc!=7)return 1;
    char *end=NULL;errno=0;
    long id=strtol(argv[1],&end,10);
    if(errno||!end||*end||id<0||id>=GGML_TYPE_COUNT)return 2;
    long long n=strtoll(argv[2],&end,10);
    if(errno||!end||*end||n<=0||n>10000000)return 3;
    const struct ggml_type_traits *t=ggml_get_type_traits((enum ggml_type)id);
    if(!t||!t->to_float||t->blck_size<=0||n%t->blck_size)return 4;
    size_t bytes=(size_t)(n/t->blck_size)*t->type_size;
    float *values=malloc((size_t)n*sizeof(float));void *packed=malloc(bytes);
    if(!values||!packed){free(values);free(packed);return 5;}
    int status=0;
    if(!strcmp(argv[3],"encode")){
        if(read_exact(argv[4],values,(size_t)n*sizeof(float)))status=6;
        if(!status){
            float importance[256];
            for(size_t i=0;i<256;++i)importance[i]=(i%13==0)?0.125f:1.f;
            size_t used=ggml_quantize_chunk((enum ggml_type)id,values,packed,0,n/256,256,importance);
            if(used!=bytes || write_exact(argv[5],packed,bytes))status=7;
        }
    }else if(!strcmp(argv[3],"decode")){
        if(read_exact(argv[4],packed,bytes))status=8;
    }else status=9;
    if(!status){
        t->to_float(packed,values,n);
        if(write_exact(argv[6],values,(size_t)n*sizeof(float)))status=10;
    }
    if(!status)printf("real GGML %s %s, %lld values / %zu wire bytes\n",t->type_name,argv[3],n,bytes);
    free(values);free(packed);ggml_quantize_free();return status;
}
