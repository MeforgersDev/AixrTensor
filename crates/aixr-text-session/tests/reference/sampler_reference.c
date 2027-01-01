/* Original pinned llama.cpp C sampler-chain caller, no upstream code copied. */
#include <llama.h>
#include <ggml.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

int main(void){
    for(int t=0;t<96;t++){
        enum { N=97 };
        llama_token_data cand[N];
        size_t used=0;
        for(int i=0;i<N;i++){
            if((i+t)%11==0)continue;
            float score=((float)((i*17+t*37)%197)-98.0f)/23.0f + (float)i/4096.0f;
            cand[used++]=(llama_token_data){i,score,0.0f};
        }
        const float temperature=0.5f+(float)(t%5)*0.125f;
        const int k=5+t%19;
        const float minp=0.125f+(float)(t%3)*0.125f;
        const float topp=0.625f+(float)(t%3)*0.125f;
        const size_t keep=1+(size_t)(t%3);
        struct llama_sampler *s=llama_sampler_chain_init(llama_sampler_chain_default_params());
        if(!s)return 1;
        llama_sampler_chain_add(s,llama_sampler_init_penalties(N,11,1.5f,0.125f,0.25f));
        llama_sampler_chain_add(s,llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(s,llama_sampler_init_top_k(k));
        llama_sampler_chain_add(s,llama_sampler_init_min_p(minp,keep));
        llama_sampler_chain_add(s,llama_sampler_init_top_p(topp,keep));
        for(int j=0;j<14;j++)llama_sampler_accept(s,(j*j+t*3)%N);
        llama_token_data_array a={cand,used,-1,false};
        llama_sampler_apply(s,&a);
        double max=-INFINITY,sum=0.;
        for(size_t i=0;i<a.size;i++)max=fmax(max,a.data[i].logit);
        for(size_t i=0;i<a.size;i++)sum+=exp((double)a.data[i].logit-max);
        if(a.size==0||!isfinite(sum)||sum<=0.)return 2;
        for(size_t i=0;i<a.size;i++)printf("%d,%d,%.17g\n",t,a.data[i].id,exp((double)a.data[i].logit-max)/sum);
        llama_sampler_free(s);
    }
    return 0;
}
