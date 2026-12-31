#include "aixr_text.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *load_file(const char *name,size_t *n){
    FILE *f=fopen(name,"rb");assert(f);assert(!fseek(f,0,SEEK_END));long size=ftell(f);assert(size>0);
    rewind(f);uint8_t *p=malloc((size_t)size);assert(p);assert(fread(p,1,(size_t)size,f)==(size_t)size);fclose(f);*n=(size_t)size;return p;
}
static uint32_t step(aixr_text_handle s){
    uint32_t has=0,id=0;assert(aixr_text_session_step(s,&has,&id)==AIXR_TEXT_OK);assert(has==1);return id;
}
/* Actual C caller drives the native fair queue with exact sampled history. */
static void scheduler_test(const char *model_path) {
    size_t n=0; uint8_t *data=load_file(model_path,&n);
    aixr_text_limits limits;
    assert(aixr_text_default_limits(&limits)==AIXR_TEXT_OK);
    limits.max_sessions=3;
    aixr_text_queue_limits queue;
    assert(aixr_text_default_queue_limits(&queue)==AIXR_TEXT_OK);
    queue.max_reserved_cache_bytes=3072;
    queue.max_reserved_dot_terms=188160;
    aixr_text_handle model=0,a=0,b=0,c=0,rejected=91;
    assert(aixr_text_model_open_scheduled(data,n,&limits,&queue,&model)==AIXR_TEXT_OK);
    free(data);
    aixr_text_sampling sampling={AIXR_TEXT_SAMPLE,100.0,8,0.9,42};
    uint32_t prompt=256;
    assert(aixr_text_session_start_tokens(model,&prompt,1,5,64,&sampling,&a)==AIXR_TEXT_OK);
    assert(aixr_text_session_start_tokens(model,&prompt,1,5,64,&sampling,&b)==AIXR_TEXT_OK);
    assert(aixr_text_session_start_tokens(model,&prompt,1,1,64,&sampling,&rejected)==AIXR_TEXT_LIMIT);
    assert(rejected==91);
    aixr_text_usage usage;
    assert(aixr_text_model_usage(model,&usage)==AIXR_TEXT_OK);
    assert(usage.live_sequences==2&&usage.running_sequences==2);
    assert(usage.reserved_cache_bytes==3072&&usage.reserved_dot_terms==188160&&usage.live_cache_bytes==512);
    aixr_text_tick tick;
    assert(aixr_text_model_tick(model,&tick)==AIXR_TEXT_OK);
    assert(tick.has_sequence&&tick.session==a&&tick.has_token&&tick.token==4&&tick.result==AIXR_TEXT_OK);
    assert(aixr_text_session_cancel(b)==AIXR_TEXT_OK);
    assert(aixr_text_session_release(b)==AIXR_TEXT_OK);
    assert(aixr_text_session_checkpoint(a,NULL,0,&n)==AIXR_TEXT_BUFFER_TOO_SMALL);
    uint8_t *cp=malloc(n);assert(cp);
    assert(aixr_text_session_checkpoint(a,cp,n,&n)==AIXR_TEXT_OK);
    assert(aixr_text_session_restore(model,cp,n,&c)==AIXR_TEXT_OK);free(cp);
    assert(c>b);
    uint32_t expected[]={0,1,1,120};
    for(size_t i=0;i<4;i++){
        assert(aixr_text_model_tick(model,&tick)==AIXR_TEXT_OK);
        assert(tick.session==a&&tick.has_token&&tick.token==expected[i]&&tick.result==AIXR_TEXT_OK);
        assert(aixr_text_model_tick(model,&tick)==AIXR_TEXT_OK);
        assert(tick.session==c&&tick.has_token&&tick.token==expected[i]&&tick.result==AIXR_TEXT_OK);
    }
    assert(aixr_text_model_tick(model,&tick)==AIXR_TEXT_OK&&!tick.has_sequence);
    float la[259],lc[259];size_t ca=0,cc=0;
    assert(aixr_text_session_logits(a,la,259,&ca)==AIXR_TEXT_OK);
    assert(aixr_text_session_logits(c,lc,259,&cc)==AIXR_TEXT_OK);
    assert(ca==259&&cc==259&&!memcmp(la,lc,sizeof la));
    assert(aixr_text_session_release(a)==AIXR_TEXT_OK);
    assert(aixr_text_session_release(c)==AIXR_TEXT_OK);
    assert(aixr_text_model_usage(model,&usage)==AIXR_TEXT_OK);
    assert(!usage.live_sequences&&!usage.running_sequences&&!usage.reserved_cache_bytes&&!usage.reserved_dot_terms&&!usage.live_cache_bytes);
    assert(aixr_text_model_release(model)==AIXR_TEXT_OK);
    puts("C ABI native scheduler: 9 successful token steps, FIFO/cancel/restore exact, two reservations 3072 bytes/188160 terms reclaimed");
}

int main(int argc,char **argv){
    assert(argc==2);size_t n;uint8_t *data=load_file(argv[1],&n);
    aixr_text_limits l;assert(aixr_text_default_limits(&l)==AIXR_TEXT_OK);l.max_sessions=2;
    aixr_text_handle model=0,a=0,b=0;
    assert(aixr_text_model_open(data,n,&l,&model)==AIXR_TEXT_OK);
    memset(data,0,n);free(data); /* model owns independent byte copy */
    aixr_text_sampling p={AIXR_TEXT_SAMPLE,100.0,8,0.9,42};
    assert(aixr_text_session_start_text(model,(const uint8_t*)"ab",2,AIXR_TEXT_REJECT,5,64,&p,&a)==AIXR_TEXT_OK);
    assert(aixr_text_model_release(model)==AIXR_TEXT_BUSY);
    uint32_t wrong_status=0;assert(aixr_text_session_status(model,&wrong_status)==AIXR_TEXT_WRONG_KIND);
    assert(step(a)==4);assert(step(a)==0);
    size_t needed=0;assert(aixr_text_session_checkpoint(a,NULL,0,&needed)==AIXR_TEXT_BUFFER_TOO_SMALL);
    uint8_t *state=malloc(needed);assert(state);
    assert(aixr_text_session_checkpoint(a,state,needed,&needed)==AIXR_TEXT_OK);
    size_t checkpoint_size=needed;
    assert(aixr_text_session_restore(model,state,needed,&b)==AIXR_TEXT_OK);
    free(state);
    aixr_text_handle rejected=99;
    assert(aixr_text_session_start_text(model,(const uint8_t*)"ab",2,AIXR_TEXT_REJECT,1,8,&p,&rejected)==AIXR_TEXT_LIMIT);
    assert(rejected==99);
    uint32_t expected[]={1,1,120};
    for(size_t i=0;i<3;i++){assert(step(a)==expected[i]);assert(step(b)==expected[i]);}
    uint32_t aa[5],bb[5],status=99;size_t ca=0,cb=0;
    assert(aixr_text_session_tokens(a,aa,5,&ca)==AIXR_TEXT_OK);
    assert(aixr_text_session_tokens(b,bb,5,&cb)==AIXR_TEXT_OK);
    assert(ca==5&&cb==5&&!memcmp(aa,bb,sizeof aa));
    assert(aixr_text_session_status(b,&status)==AIXR_TEXT_OK&&status==AIXR_TEXT_TOKEN_LIMIT);
    float la[259],lb[259];assert(aixr_text_session_logits(a,la,259,&ca)==AIXR_TEXT_OK);
    assert(aixr_text_session_logits(b,lb,259,&cb)==AIXR_TEXT_OK);
    assert(ca==259&&cb==259&&!memcmp(la,lb,sizeof la));
    uint8_t generated[5];assert(aixr_text_session_bytes(b,generated,5,&cb)==AIXR_TEXT_OK);
    for(size_t i=0;i<5;i++)assert(generated[i]==aa[i]);
    assert(aixr_text_session_release(a)==AIXR_TEXT_OK);
    assert(aixr_text_session_status(a,&status)==AIXR_TEXT_NOT_FOUND);
    assert(aixr_text_session_release(b)==AIXR_TEXT_OK);
    assert(aixr_text_model_release(model)==AIXR_TEXT_OK);
    assert(aixr_text_model_release(model)==AIXR_TEXT_NOT_FOUND);
    printf("C ABI sampled resume: checkpoint=%zu bytes, tokens=[%u,%u,%u,%u,%u], 259 logits bit-identical\n",checkpoint_size,aa[0],aa[1],aa[2],aa[3],aa[4]);
    scheduler_test(argv[1]);
    return 0;
}
