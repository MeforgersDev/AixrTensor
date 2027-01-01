// Independent optional reference adapter for pinned llama.cpp mtmd.
// It accepts an original image, runs the upstream preprocessor/encoder,
// emits exact prepared embeddings and token chunks, then decodes them using
// the external llama context. No dependency on AixrTensor.
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
static void require(bool ok,const char * s) { if (!ok) throw std::runtime_error(s); }
static void word(std::ostream & out,uint32_t x) {
    char a[4] = {char(x),char(x>>8),char(x>>16),char(x>>24)};
    out.write(a,4);
}
static void floats(std::ostream & out,const float * v,size_t n) {
    require(v!=nullptr,"missing floats");
    static_assert(sizeof(float)==4);
    for(size_t i=0;i<n;i++){
        require(std::isfinite(v[i]),"nonfinite external value");
        uint32_t x;std::memcpy(&x,&v[i],4);word(out,x);
    }
}
int main(int argc,char ** argv){
    try{
        if(argc==3&&std::string(argv[1])=="--fixture"){
            std::ofstream f(argv[2],std::ios::binary|std::ios::trunc);require(bool(f),"fixture file");
            f<<"P6\n512 512\n255\n";
            for(unsigned y=0;y<512;y++)for(unsigned x=0;x<512;x++)for(unsigned c=0;c<3;c++)f.put(char((x*13+y*7+c*53+(x*y)%17)%256));
            require(bool(f),"fixture write");return 0;
        }
        require(argc==5,"usage: mtmd-reference text.gguf vision.gguf original-image out.bin");
        llama_backend_init();
        auto mpar=llama_model_default_params();mpar.n_gpu_layers=0;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mpar),llama_model_free);
        require(bool(model),"load external text");
        int32_t width=llama_model_n_embd_inp(model.get());
        int32_t vocab=llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        require(width==576&&vocab==49280,"unexpected SmolVLM geometry");
        auto par=llama_context_default_params();par.n_ctx=4096;par.n_batch=256;par.n_ubatch=256;
        par.n_threads=2;par.n_threads_batch=2;
        // Controlled diagnostic: match native sequential F32 KV/activation
        // rather than the upstream default half-precision/flash cache.
        par.type_k=GGML_TYPE_F32;par.type_v=GGML_TYPE_F32;par.type_act=GGML_TYPE_F32;
        par.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        par.offload_kqv=false;par.op_offload=false;
        std::unique_ptr<llama_context,decltype(&llama_free)> text(llama_init_from_model(model.get(),par),llama_free);
        require(bool(text),"external text context");
        auto vp=mtmd_context_params_default();vp.use_gpu=false;vp.n_threads=2;vp.warmup=false;
        std::unique_ptr<mtmd_context,decltype(&mtmd_free)> vision(mtmd_init_from_file(argv[2],model.get(),vp),mtmd_free);
        require(bool(vision)&&mtmd_support_vision(vision.get())&&!mtmd_decode_use_mrope(vision.get()),"unsupported external vision/positions");
        auto wrap=mtmd_helper_bitmap_init_from_file(vision.get(),argv[3],false,mtmd_helper_init_opt_default());
        std::unique_ptr<mtmd_bitmap,decltype(&mtmd_bitmap_free)> image(wrap.bitmap,mtmd_bitmap_free);
        require(bool(image)&&!wrap.video_ctx&&!mtmd_bitmap_is_audio(image.get()),"external image decode");
        require(mtmd_bitmap_get_nx(image.get())==512&&mtmd_bitmap_get_ny(image.get())==512,"expected original 512 square");
        std::string prompt=std::string(mtmd_get_marker(vision.get()))+" Describe the image.";
        mtmd_input_text input{prompt.data(),prompt.size(),true,true};
        const mtmd_bitmap * bitmap=image.get();
        std::unique_ptr<mtmd_input_chunks,decltype(&mtmd_input_chunks_free)> chunks(mtmd_input_chunks_init(),mtmd_input_chunks_free);
        require(bool(chunks)&&mtmd_tokenize(vision.get(),chunks.get(),&input,&bitmap,1)==0,"external image tokenization");
        size_t count=mtmd_input_chunks_size(chunks.get());
        require(count>0&&count<=256&&mtmd_helper_get_n_tokens(chunks.get())<=4096,"external chunk cap");
        require(mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks.get(),count-1))==MTMD_INPUT_CHUNK_TYPE_TEXT,"last chunk not text");
        std::ofstream out(argv[4],std::ios::binary|std::ios::trunc);
        require(bool(out),"open output");out.write("AXMTMD01",8);word(out,uint32_t(width));word(out,uint32_t(vocab));word(out,uint32_t(count));
        llama_pos pos=0;size_t media=0;
        for(size_t i=0;i<count;i++){
            auto chunk=mtmd_input_chunks_get(chunks.get(),i);
            size_t n=mtmd_input_chunk_get_n_tokens(chunk);
            require(n>0&&n<=4096&&mtmd_input_chunk_get_n_pos(chunk)==int32_t(n),"unsupported chunk position");
            size_t type=mtmd_input_chunk_get_type(chunk);llama_pos next=pos;
            if(type==MTMD_INPUT_CHUNK_TYPE_TEXT){
                size_t len=0;auto tokens=mtmd_input_chunk_get_tokens_text(chunk,&len);require(tokens&&len==n,"unexpected token chunk");
                word(out,0);word(out,uint32_t(n));
                for(size_t k=0;k<n;k++){
                    require(tokens[k]>=0&&tokens[k]<vocab,"token range");word(out,uint32_t(tokens[k]));
                }
                require(mtmd_helper_eval_chunk_single(vision.get(),text.get(),chunk,pos,0,256,i+1==count,&next)==0,"external text decode");
            }else if(type==MTMD_INPUT_CHUNK_TYPE_IMAGE){
                require(!mtmd_decode_use_non_causal(vision.get(),chunk),"noncausal chunk unsupported");
                require(mtmd_encode_chunk(vision.get(),chunk)==0,"external vision encode");
                float * emb=mtmd_get_output_embd(vision.get());
                word(out,1);word(out,uint32_t(n));floats(out,emb,n*size_t(width));
                media+=n;
                require(mtmd_helper_decode_image_chunk(vision.get(),text.get(),chunk,emb,pos,0,256,&next,nullptr,nullptr)==0,"external media decode");
            }else{throw std::runtime_error("unexpected chunk type");}
            require(next==pos+int32_t(n),"external sequence advance");pos=next;
        }
        require(media>0,"no actual external media");
        floats(out,llama_get_logits_ith(text.get(),-1),size_t(vocab));require(bool(out),"output write");
        std::cerr<<"external actual prepared media="<<media<<" total positions="<<pos<<" vocab="<<vocab<<"\n";
        return 0;
    }catch(const std::exception & e){std::cerr<<"mtmd reference: "<<e.what()<<"\n";return 1;}
}
