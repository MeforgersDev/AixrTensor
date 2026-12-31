#include "aixr_tgraph.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void le32(uint8_t *p,uint32_t v) {for(unsigned i=0;i<4;i++)p[i]=(uint8_t)(v>>(8*i));}
static void le64(uint8_t *p,uint64_t v) {for(unsigned i=0;i<8;i++)p[i]=(uint8_t)(v>>(8*i));}

int main(void) {
    static const uint8_t graph[]="{\"version\":1,\"inputs\":[{\"id\":\"x\",\"shape\":[2,2],\"dtype\":\"f32\"}],\"nodes\":[{\"id\":\"y\",\"inputs\":[\"x\"],\"op\":{\"kind\":\"permute\",\"axes\":[1,0]}}],\"outputs\":[\"y\"]}";
    uint8_t input[61]={0},expected[61]={0},out[61];
    memcpy(input,"AXTBIN01",8);le32(input+8,1);le32(input+12,1);input[16]=1;input[17]=2;
    le64(input+20,16);input[28]='x';le64(input+29,2);le64(input+37,2);
    const uint32_t bits[]={0x7f800123u,0x80000000u,0xffc00432u,0xff800000u};
    for(unsigned i=0;i<4;i++)le32(input+45+4*i,bits[i]);
    memcpy(expected,input,sizeof input);expected[28]='y';
    le32(expected+49,bits[2]);le32(expected+53,bits[1]);
    size_t needed=0;
    assert(aixr_tgraph_execute_binary(graph,sizeof graph-1,input,sizeof input,NULL,0,&needed)==AIXR_TGRAPH_OK&&needed==sizeof expected);
    memset(out,0x51,sizeof out);
    assert(aixr_tgraph_execute_binary(graph,sizeof graph-1,input,sizeof input,out,sizeof out-1,&needed)==AIXR_TGRAPH_SMALL&&needed==sizeof expected);
    for(unsigned i=0;i<sizeof out;i++)assert(out[i]==0x51);
    assert(aixr_tgraph_execute_binary(graph,sizeof graph-1,input,sizeof input,out,sizeof out,&needed)==AIXR_TGRAPH_OK&&memcmp(out,expected,sizeof out)==0);
    input[18]=1;needed=444;
    assert(aixr_tgraph_execute_binary(graph,sizeof graph-1,input,sizeof input,out,sizeof out,&needed)==AIXR_TGRAPH_PARSE&&needed==444);
    puts("Native binary C ABI signaling/quiet NaN payloads, signed zero, infinity, transpose and transactional output passed");
    return 0;
}
