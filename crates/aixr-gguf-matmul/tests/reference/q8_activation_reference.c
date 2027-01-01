/* Same-input independent packed Q8_0 graph product in pinned GGML. */
#include <ggml.h>
#include <ggml-cpu.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
int main(int argc,char **argv) {
    const int direct=argc==2&&!strcmp(argv[1],"direct");
    if(direct&&!ggml_cpu_has_avx2())return 4;
    ggml_cpu_init();
    for (int cols=32;cols<=128;cols*=2) {
        for (int rows=1;rows<=9;rows+=4) {
            for (int batch=1;batch<=7;batch+=3) {
                struct ggml_context *c=ggml_init((struct ggml_init_params){8*1024*1024,NULL,false});
                if(!c)return 1;
                struct ggml_tensor *w=ggml_new_tensor_2d(c,GGML_TYPE_Q8_0,cols,rows);
                struct ggml_tensor *x=ggml_new_tensor_2d(c,GGML_TYPE_F32,cols,batch);
                for(int r=0;r<rows;r++) {
                    for(int k=0;k<cols/32;k++) {
                        uint8_t *p=(uint8_t*)w->data+(size_t)r*w->nb[1]+(size_t)k*34;
                        /* explicit representable F16 scales: .125,.25,.5,1 */
                        const uint16_t scales[]={0x3000,0x3400,0x3800,0x3c00};
                        uint16_t s=scales[(r+k)%4];
                        memcpy(p,&s,2);
                        for(int j=0;j<32;j++)p[2+j]=(uint8_t)(int8_t)(((r*17+k*11+j*7)%201)-100);
                    }
                }
                for(int b=0;b<batch;b++)for(int j=0;j<cols;j++) {
                    ((float*)x->data)[b*cols+j]=(float)(((b*23+j*19+5)%257)-128)/128.f;
                }
                struct ggml_tensor *y=ggml_mul_mat(c,w,x);
                struct ggml_cgraph *graph=ggml_new_graph(c);
                ggml_build_forward_expand(graph,y);
                if(ggml_graph_compute_with_ctx(c,graph,1)!=GGML_STATUS_SUCCESS)return 2;
                printf("%d %d %d",cols,rows,batch);
                if(!direct){
                    for(int i=0;i<rows*batch;i++)printf(" %.9g",((float*)y->data)[i]);
                }else{
                    const struct ggml_type_traits_cpu *traits=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
                    void *packed=malloc(w->nb[1]);if(!packed)return 3;
                    for(int b=0;b<batch;b++){
                        traits->from_float((float*)x->data+b*cols,packed,cols);
                        for(int r=0;r<rows;r++){
                            float val=0.f;traits->vec_dot(cols,&val,0,(uint8_t*)w->data+(size_t)r*w->nb[1],0,packed,0,1);
                            printf(" %.9g",val);
                        }
                    }
                    free(packed);
                }
                printf("\n");
                ggml_free(c);
            }
        }
    }
    return 0;
}
