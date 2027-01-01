// Independent native llama.cpp API comparison with mixed token/embedding input.
#include <llama.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>

int main(int argc,char **argv){
    if(argc!=4)return 2;
    FILE *f=fopen(argv[2],"rb");
    FILE *out=fopen(argv[3],"wb");
    if(!f||!out)return 2;
    llama_backend_init();
    struct llama_model_params mp=llama_model_default_params();mp.n_gpu_layers=0;mp.check_tensors=true;
    struct llama_model *model=llama_model_load_from_file(argv[1],mp);
    if(!model)return 1;
    int32_t width=llama_model_n_embd_inp(model);
    int32_t vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    if(width<=0||width>4096||vocab<=0)return 1;
    struct llama_context_params p=llama_context_default_params();
    p.n_ctx=0;p.n_batch=1;p.n_ubatch=1;p.n_seq_max=1;p.n_threads=1;p.n_threads_batch=1;
    p.embeddings=false;p.offload_kqv=false;p.op_offload=false;p.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    p.type_k=GGML_TYPE_F32;p.type_v=GGML_TYPE_F32;p.type_act=GGML_TYPE_F32;
    struct llama_context *ctx=llama_init_from_model(model,p);
    if(!ctx)return 1;
    struct llama_batch_ext *batch=llama_batch_ext_init(ctx);
    float *emb=calloc((size_t)width,sizeof(float));
    if(!batch||!emb)return 1;
    int32_t pos=0;int status=0;
    while(pos<128){
        uint32_t kind;
        if(fread(&kind,sizeof(kind),1,f)!=1){if(!feof(f))status=1;break;}
        llama_batch_ext_clear(batch);
        int32_t index;
        if(kind==0){int32_t id;if(fread(&id,sizeof(id),1,f)!=1||id<0||id>=vocab){status=1;break;}index=llama_batch_ext_add_token(batch,0,id);}
        else if(kind==1){
            if(fread(emb,sizeof(float),(size_t)width,f)!=(size_t)width){status=1;break;}
            struct llama_embd input={emb,1,(size_t)width};
            index=llama_batch_ext_add_embd(batch,0,input);
        }else{status=1;break;}
        llama_pos position=pos;
        if(index<0||!llama_batch_ext_set_pos(batch,index,&position)||!llama_batch_ext_set_output_logits(batch,index,true)||llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)!=0){status=1;break;}
        const float *logits=llama_get_logits_ith(ctx,0);
        if(!logits||fwrite(logits,sizeof(float),(size_t)vocab,out)!=(size_t)vocab){status=1;break;}
        for(int32_t i=0;i<vocab;i++)if(!isfinite(logits[i]))status=1;
        if(status)break;
        pos++;
    }
    if(pos==128||pos==0||fclose(f)||fclose(out))status=1;
    free(emb);llama_batch_ext_free(batch);llama_free(ctx);llama_model_free(model);llama_backend_free();
    return status;
}
