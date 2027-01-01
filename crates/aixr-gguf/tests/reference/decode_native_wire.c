/* Original caller: pinned libggml-base reads native Aixr encoded blocks. */
#include <ggml.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>
int main(int argc,char **argv){
    if(argc!=5)return 1;
    char *end=0; errno=0;
    long id=strtol(argv[1],&end,10);
    if(errno||!end||*end||id<0||id>=GGML_TYPE_COUNT)return 2;
    long long n=strtoll(argv[2],&end,10);
    if(errno||!end||*end||n<=0||n>10000000)return 3;
    const struct ggml_type_traits *t=ggml_get_type_traits((enum ggml_type)id);
    if(!t||!t->to_float||t->blck_size<=0||n%t->blck_size)return 4;
    size_t packed_bytes=(size_t)(n/t->blck_size)*t->type_size;
    void *packed=malloc(packed_bytes);
    float *decoded=malloc((size_t)n*sizeof(float));
    if(!packed||!decoded)return 5;
    FILE *f=fopen(argv[3],"rb");
    if(!f||fread(packed,1,packed_bytes,f)!=packed_bytes||fgetc(f)!=EOF||fclose(f))return 6;
    t->to_float(packed,decoded,n);
    f=fopen(argv[4],"wb");
    if(!f||fwrite(decoded,sizeof(float),(size_t)n,f)!=(size_t)n||fclose(f))return 7;
    printf("actual GGML decoder %s: %lld values from %zu Aixr bytes\n",t->type_name,n,packed_bytes);
    free(decoded);free(packed);return 0;
}
