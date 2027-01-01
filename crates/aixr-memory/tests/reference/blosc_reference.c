/* Independent C-Blosc 1.x API oracle; no AixrTensor link. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
/* Public stable C API declarations used by this harness. */
extern int blosc_compress_ctx(int,int,size_t,size_t,const void*,void*,size_t,const char*,size_t,int);
extern int blosc_decompress_ctx(const void*,void*,size_t,int);
extern int blosc_cbuffer_validate(const void*,size_t,size_t*);
extern const char *blosc_get_version_string(void);
int main(int argc,char**argv){
    if(argc==2 && !strcmp(argv[1],"version")){puts(blosc_get_version_string());return 0;}
    if(argc!=9)return 2;
    FILE *f=fopen(argv[2],"rb");if(!f)return 2;
    if(fseek(f,0,SEEK_END))return 2;
    long n=ftell(f);if(n<1||n>256*1024*1024)return 2;rewind(f);
    unsigned char*src=malloc((size_t)n);if(!src||fread(src,1,(size_t)n,f)!=(size_t)n)return 2;fclose(f);
    int result=0;unsigned char*dest=NULL;
    if(!strcmp(argv[1],"encode")){
        dest=malloc((size_t)n+16);if(!dest)return 2;
        result=blosc_compress_ctx(atoi(argv[5]),atoi(argv[6]),(size_t)strtoul(argv[7],NULL,10),(size_t)n,src,dest,(size_t)n+16,argv[4],(size_t)strtoul(argv[8],NULL,10),2);
    }else if(!strcmp(argv[1],"decode")){
        size_t size=0;if(blosc_cbuffer_validate(src,(size_t)n,&size)!=0||size>256*1024*1024)return 3;
        dest=malloc(size);if(!dest)return 2;
        result=blosc_decompress_ctx(src,dest,size,2);
        if(result!=(int)size)return 3;
    }else return 2;
    if(result<=0){fprintf(stderr,"blosc result=%d\n",result);return 3;}
    f=fopen(argv[3],"wb");if(!f||fwrite(dest,1,(size_t)result,f)!=(size_t)result||fclose(f))return 2;
    free(dest);free(src);return 0;
}
