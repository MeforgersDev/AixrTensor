#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "quants.h"
#include <stdio.h>
/* Exactly representable positive scale values; only these indices are
   used by the upstream kernel when hardware half conversion is absent. */
float ggml_table_f32_f16[65536] = {[0x3800]=0.5f,[0x3400]=0.25f};
int main(void){
    block_q4_0 w={0};block_q8_0 x={0};w.d=0x3800;x.d=0x3400;
    for(int i=0;i<32;i++)x.qs[i]=(i%11)-5;
    for(int i=0;i<16;i++){int lo=(i%15)-7,hi=((i+16)%15)-7;w.qs[i]=(lo+8)|((hi+8)<<4);}
    float result=0;ggml_vec_dot_q4_0_q8_0_generic(32,&result,0,&w,0,&x,0,1);
    printf("%.9g\n",result);
}
