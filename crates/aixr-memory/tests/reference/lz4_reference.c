// Optional independent system LZ4 oracle for Numcodecs' size-prefixed block.
// See https://numcodecs.readthedocs.io/en/v0.13.0/lz4.html.
// Actual implementation under test is Rust; this executable is test-only.
#include <lz4.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static uint32_t read_u32(const unsigned char *p){
    return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);
}
int main(int argc,char **argv){
    if(argc!=5)return 2;
    FILE *in=fopen(argv[2],"rb");if(!in)return 3;
    if(fseek(in,0,SEEK_END))return 4;
    long n=ftell(in);if(n<0||n>(64L<<20)||fseek(in,0,SEEK_SET))return 5;
    unsigned char *src=malloc((size_t)n+1);if(!src||fread(src,1,(size_t)n,in)!=(size_t)n)return 6;
    fclose(in);unsigned char *dst;int size;
    if(strcmp(argv[1],"encode")==0){
        int cap=LZ4_compressBound((int)n);if(cap<=0)return 7;
        dst=malloc((size_t)cap+4);if(!dst)return 8;
        size=LZ4_compress_fast((char*)src,(char*)dst+4,(int)n,cap,atoi(argv[4]));
        if(size<=0)return 9;
        for(int i=0;i<4;i++)dst[i]=(unsigned char)((uint32_t)n>>(8*i));
        size+=4;
    }else if(strcmp(argv[1],"decode")==0){
        if(n<5)return 10;
        uint32_t expected=read_u32(src);if(expected>(64U<<20))return 11;
        dst=malloc((size_t)expected+1);if(!dst)return 12;
        size=LZ4_decompress_safe((char*)src+4,(char*)dst,(int)n-4,(int)expected);
        if(size<0||(uint32_t)size!=expected)return 13;
    }else return 14;
    FILE *out=fopen(argv[3],"wb");if(!out||fwrite(dst,1,(size_t)size,out)!=(size_t)size||fclose(out))return 15;
    free(src);free(dst);return 0;
}
