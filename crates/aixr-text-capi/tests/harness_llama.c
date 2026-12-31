#include "aixr_text.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef AIXR_REFERENCE_LLAMA
#include <llama.h>
#endif
static uint8_t *load(const char *path,size_t *n) {
    FILE *f=fopen(path,"rb");assert(f);assert(!fseek(f,0,SEEK_END));long len=ftell(f);assert(len>0);rewind(f);
    uint8_t *p=malloc((size_t)len);assert(p);assert(fread(p,1,(size_t)len,f)==(size_t)len);fclose(f);*n=(size_t)len;return p;
}
static float *logits(aixr_text_handle s,size_t *n) {
    assert(aixr_text_session_logits(s,NULL,0,n)==AIXR_TEXT_BUFFER_TOO_SMALL);
    float *p=malloc(*n*sizeof(float));assert(p);
    assert(aixr_text_session_logits(s,p,*n,n)==AIXR_TEXT_OK);return p;
}
#ifdef AIXR_REFERENCE_LLAMA
static void reference(const char *path,const uint32_t *ids,size_t count,const float *actual,size_t vocab) {
    llama_backend_init();
    struct llama_model_params mp=llama_model_default_params();mp.n_gpu_layers=0;mp.check_tensors=true;
    struct llama_model *m=llama_model_load_from_file(path,mp);assert(m);
    struct llama_context_params p=llama_context_default_params();
    p.n_ctx=0;p.n_batch=(uint32_t)count;p.n_ubatch=(uint32_t)count;p.n_seq_max=1;p.n_threads=1;p.n_threads_batch=1;
    p.offload_kqv=false;p.op_offload=false;p.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    p.type_k=GGML_TYPE_F32;p.type_v=GGML_TYPE_F32;p.type_act=GGML_TYPE_F32;
    struct llama_context *ctx=llama_init_from_model(m,p);assert(ctx);
    struct llama_batch_ext *batch=llama_batch_ext_init(ctx);assert(batch);
    for(size_t j=0;j<count;j++){
        int32_t k=llama_batch_ext_add_token(batch,0,(llama_token)ids[j]);assert(k>=0);
        llama_pos pos=(llama_pos)j;assert(llama_batch_ext_set_pos(batch,k,&pos));
        assert(llama_batch_ext_set_output_logits(batch,k,j==count-1));
    }
    assert(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0);
    const float *ref=llama_get_logits_ith(ctx,(int32_t)count-1);assert(ref);
    assert((size_t)llama_vocab_n_tokens(llama_model_get_vocab(m))==vocab);
    double error=0.;
    for(size_t i=0;i<vocab;i++){double d=fabs((double)ref[i]-(double)actual[i]);assert(isfinite(d)&&d<2e-5);if(d>error)error=d;}
    printf("C standard family same-GGUF actual llama.cpp logits=%zu max_abs=%.12g\n",vocab,error);
    llama_batch_ext_free(batch);llama_free(ctx);llama_model_free(m);llama_backend_free();
}
#endif
int main(int argc,char **argv) {
    assert(argc==2||argc==3);
    unsigned family=argc==3?(unsigned)strtoul(argv[2],NULL,10):AIXR_TEXT_FAMILY_LLAMA_SPM;
    int spm=family==AIXR_TEXT_FAMILY_LLAMA_SPM||family==AIXR_TEXT_FAMILY_GEMMA_SPM||family==AIXR_TEXT_FAMILY_GEMMA_SPM_FP16_GELU;
    int qwen=family==AIXR_TEXT_FAMILY_QWEN2_BPE||family==AIXR_TEXT_FAMILY_QWEN3_BPE;
    size_t expected_count=qwen?1:2;
    uint32_t first=spm?1:(family==AIXR_TEXT_FAMILY_LLAMA_BPE?257:263);
    uint32_t second=spm?19:263;
    size_t size;uint8_t *bytes=load(argv[1],&size);
    aixr_text_limits limits;
    aixr_text_queue_limits queue;
    assert(aixr_text_default_limits(&limits)==AIXR_TEXT_OK);
    assert(aixr_text_default_queue_limits(&queue)==AIXR_TEXT_OK);
    aixr_text_handle model=0,wrong=123;
    assert(aixr_text_model_open_family(bytes,size,99,&limits,&queue,&wrong)==AIXR_TEXT_INVALID&&wrong==123);
    assert(aixr_text_model_open(bytes,size,&limits,&wrong)!=AIXR_TEXT_OK&&wrong==123);
    assert(aixr_text_model_open_family(bytes,size,family,&limits,&queue,&model)==AIXR_TEXT_OK);
    free(bytes);
    const uint8_t prompt[]="abc";
    uint32_t ids[8]={0};size_t count=0;
    assert(aixr_text_model_tokenize(model,prompt,3,AIXR_TEXT_LITERAL,1,NULL,0,&count)==AIXR_TEXT_BUFFER_TOO_SMALL&&count==expected_count);
    assert(aixr_text_model_tokenize(model,prompt,3,AIXR_TEXT_LITERAL,1,ids,8,&count)==AIXR_TEXT_OK&&count==expected_count&&ids[0]==first&&(count==1||ids[1]==second));
    uint8_t rendered[8]={0};size_t n=0;
    assert(aixr_text_model_detokenize(model,ids,count,1,1,rendered,8,&n)==AIXR_TEXT_OK&&n==3&&!memcmp(rendered,prompt,3));
    assert(aixr_text_model_tokenize(model,prompt,3,AIXR_TEXT_LITERAL,2,ids,8,&count)==AIXR_TEXT_INVALID);
    uint32_t invalid=1000;wrong=0x999;
    aixr_text_advanced_sampling sample={0.8,7,0.9,0.1,2,8,1.2,0.1,0.2,123};
    assert(aixr_text_session_start_tokens_advanced(model,&invalid,1,4,64,&sample,&wrong)!=AIXR_TEXT_OK&&wrong==0x999);
    aixr_text_handle a=0,b=0,c=0;
    assert(aixr_text_session_start_tokens_advanced(model,ids,count,4,64,&sample,&a)==AIXR_TEXT_OK);
    assert(aixr_text_session_start_text_advanced(model,prompt,3,AIXR_TEXT_LITERAL,4,64,&sample,&b)==AIXR_TEXT_OK);
    size_t na,nb;
    float *la=logits(a,&na);float *lb=logits(b,&nb);
    assert(na==(spm?292u:330u)&&na==nb&&!memcmp(la,lb,na*sizeof(float)));
#ifdef AIXR_REFERENCE_LLAMA
    reference(argv[1],ids,count,la,na);
#endif
    free(la);free(lb);
    assert(aixr_text_model_release(model)==AIXR_TEXT_BUSY);
    uint32_t ha,hb,ta,tb;
    assert(aixr_text_session_step(a,&ha,&ta)==AIXR_TEXT_OK);
    assert(aixr_text_session_step(b,&hb,&tb)==AIXR_TEXT_OK);
    assert(ha==hb&&ta==tb);
    assert(aixr_text_session_checkpoint_native(a,NULL,0,&n)==AIXR_TEXT_BUFFER_TOO_SMALL);
    uint8_t *cp=malloc(n);assert(cp);size_t nc=n;
    assert(aixr_text_session_checkpoint_native(a,cp,n,&nc)==AIXR_TEXT_OK&&nc==n);
    assert(aixr_text_session_restore(model,cp,n,&wrong)!=AIXR_TEXT_OK&&wrong==0x999);
    assert(aixr_text_session_restore_native(model,cp,n,&c)==AIXR_TEXT_OK);
    cp[n-1]^=1;assert(aixr_text_session_restore_native(model,cp,n,&wrong)!=AIXR_TEXT_OK&&wrong==0x999);free(cp);
    for(unsigned i=0;i<4;i++){
        assert(aixr_text_session_step(a,&ha,&ta)==AIXR_TEXT_OK);
        assert(aixr_text_session_step(c,&hb,&tb)==AIXR_TEXT_OK);
        assert(ha==hb&&ta==tb);
    }
    la=logits(a,&na);lb=logits(c,&nb);assert(na==nb&&!memcmp(la,lb,na*sizeof(float)));free(la);free(lb);
    aixr_text_usage usage;assert(aixr_text_model_usage(model,&usage)==AIXR_TEXT_OK&&usage.live_sequences==3);
    assert(aixr_text_session_release(a)==AIXR_TEXT_OK);
    assert(aixr_text_session_release(b)==AIXR_TEXT_OK);
    assert(aixr_text_session_release(c)==AIXR_TEXT_OK);
    assert(aixr_text_session_logits(a,NULL,0,&n)==AIXR_TEXT_NOT_FOUND);
    assert(aixr_text_model_release(model)==AIXR_TEXT_OK);
    printf("C native standard family/tokenizer/KV snapshot exact continuation PASS, snapshot_bytes=%zu logits=%zu\n",nc,na);
    return 0;
}
