/* Optional actual pinned llama.cpp vocabulary comparator. No upstream source
 * implementation is copied here; calls public native APIs. */
#include <llama.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    llama_backend_init();
    struct llama_model_params p=llama_model_default_params();
    p.vocab_only=true;
    p.n_gpu_layers=0;
    struct llama_model *m=llama_model_load_from_file(argv[1],p);
    if(!m){llama_backend_free();return 1;}
    const struct llama_vocab *v=llama_model_get_vocab(m);
    int status=0;
    for(int i=2;i<argc&&!status;i++){
        if(strlen(argv[i])>2048){status=2;break;}
        for(int flags=0;flags<4;flags++){
            llama_token ids[4096];
            int32_t n=llama_tokenize(v,argv[i],(int32_t)strlen(argv[i]),ids,4096,flags&1,flags&2);
            if(n<0){status=1;break;}
            printf("%d,%d",i-2,flags);
            for(int32_t k=0;k<n;k++)printf(",%d",ids[k]);
            putchar('\n');
            char reconstructed[32768];
            int32_t used=llama_detokenize(v,ids,n,reconstructed,sizeof(reconstructed),false,true);
            if(used<0){status=1;break;}
            printf("decoded,%d,%d,",i-2,flags);
            for(int32_t j=0;j<used;++j)printf("%02x",(unsigned int)(unsigned char)reconstructed[j]);
            putchar('\n');
        }
    }
    for(int32_t id=0;id<llama_vocab_n_tokens(v)&&!status;id++){
        char piece[4096];
        int32_t n=llama_token_to_piece(v,id,piece,sizeof(piece),0,true);
        if(n<0){status=1;break;}
        printf("piece,%d,",id);
        for(int32_t j=0;j<n;j++)printf("%02x",(unsigned int)(unsigned char)piece[j]);
        putchar('\n');
    }
    llama_model_free(m);
    llama_backend_free();
    return status;
}
