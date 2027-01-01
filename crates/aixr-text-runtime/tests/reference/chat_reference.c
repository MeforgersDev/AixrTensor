/* Call the pinned external native chat and vocabulary APIs. */
#include <llama.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc,char **argv) {
    if(argc<3)return 2;
    llama_backend_init();
    struct llama_model_params p=llama_model_default_params();
    p.vocab_only=true;p.n_gpu_layers=0;
    struct llama_model *model=llama_model_load_from_file(argv[1],p);
    if(!model)return 1;
    const struct llama_vocab *v=llama_model_get_vocab(model);
    int at=2,rc=0;
    while(at<argc&&!rc){
        if(argc-at<3){rc=2;break;}
        const char *name=argv[at++];
        int add=atoi(argv[at++]);
        int count=atoi(argv[at++]);
        if(count<1||count>16||argc-at<2*count){rc=2;break;}
        struct llama_chat_message messages[16];
        for(int i=0;i<count;i++){
            messages[i].role=argv[at++];messages[i].content=argv[at++];
        }
        char output[32768];
        int32_t n=llama_chat_apply_template(name,messages,(size_t)count,add!=0,output,(int32_t)sizeof(output));
        if(n<0||n>=(int32_t)sizeof(output)){rc=1;break;}
        for(int32_t i=0;i<n;i++)printf("%02x",(unsigned char)output[i]);
        for(int flags=0;flags<2;flags++){
            llama_token ids[32768];
            int32_t nt=llama_tokenize(v,output,n,ids,32768,flags!=0,true);
            if(nt<0){rc=1;break;}
            printf("|");
            for(int32_t i=0;i<nt;i++)printf(i?",%d":"%d",ids[i]);
        }
        putchar('\n');
    }
    llama_model_free(model);llama_backend_free();return rc;
}
