/* Optional external CPU oracle, linked to the pinned official ggml library.
 * This source is our own fixture, not copied from the reference implementation. */
#include "reference_values.h"
#include <ggml.h>
#include <ggml-cpu.h>
#include <string.h>

int main(void){
    struct ggml_init_params params={.mem_size=16*1024*1024,.mem_buffer=NULL,.no_alloc=false};
    struct ggml_context *ctx=ggml_init(params);assert(ctx);
    struct ggml_tensor *a=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2,2);
    struct ggml_tensor *b=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2,2);
    struct ggml_tensor *bt=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2,2);
    assert(a&&b&&bt);
    memcpy(ggml_get_data_f32(a),reference_a,sizeof(reference_a));
    memcpy(ggml_get_data_f32(b),reference_b,sizeof(reference_b));
    /* ggml_mul_mat forms row dot-products; its first operand is the
       conventional right matrix stored as rows of its transpose. */
    const float transposed_b[4]={5,7,6,8};
    memcpy(ggml_get_data_f32(bt),transposed_b,sizeof(transposed_b));
    struct ggml_tensor *sum=ggml_add(ctx,a,b);
    struct ggml_tensor *product=ggml_mul_mat(ctx,bt,a);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);assert(graph);
    ggml_build_forward_expand(graph,sum);
    ggml_build_forward_expand(graph,product);
    assert(ggml_graph_compute_with_ctx(ctx,graph,1)==GGML_STATUS_SUCCESS);
    assert(ggml_nelements(sum)==4&&ggml_nelements(product)==4);
    compare_results("ggml native CPU",ggml_get_data_f32(sum),ggml_get_data_f32(product));
    ggml_free(ctx);return 0;
}
