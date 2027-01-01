// Adapter runs the pinned upstream llama-grammar.cpp directly, with the null
// vocabulary path used by upstream test-grammar-integration.cpp. The only
// link shims are diagnostics and a fail-fast unreachable vocabulary call.
#include "llama-grammar.h"
#include "llama-vocab.h"
#include "llama-impl.h"
#include <stdexcept>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cstdarg>
#include <cstdlib>
#include <memory>

void llama_log_internal(ggml_log_level, const char *fmt, ...) {
    va_list args; va_start(args,fmt); vfprintf(stderr,fmt,args); va_end(args);
}
void ggml_abort(const char *file,int line,const char *fmt,...) {
    fprintf(stderr,"%s:%d: ",file,line);
    va_list args; va_start(args,fmt); vfprintf(stderr,fmt,args); va_end(args);
    std::abort();
}
int32_t llama_vocab::tokenize(const char *,int32_t,llama_token *,int32_t,bool,bool) const {
    std::abort(); // no vocab, piece-based grammar fixtures only
}
static std::string unhex(const std::string &h) {
    if (h=="-") return {};
    if(h.size()%2) throw std::runtime_error("hex length");
    std::string s;
    for(size_t i=0;i<h.size();i+=2) s.push_back(static_cast<char>(std::stoul(h.substr(i,2),nullptr,16)));
    return s;
}
static bool allows(const llama_grammar &g,const std::string &piece) {
    auto decoded=llama_grammar_decode_utf8(piece,g.partial_utf8);
    llama_grammar_candidates rejects={{0,decoded.first.data(),decoded.second,1,false}};
    for(const auto &s:g.stacks)
        rejects=llama_grammar_reject_candidates_for_stack(*g.rules,s,rejects);
    return rejects.empty();
}
static bool complete(const llama_grammar &g) {
    return g.partial_utf8.n_remain==0 && std::any_of(g.stacks.begin(),g.stacks.end(),[](const auto &s){return s.empty();});
}
int main() {
    std::string line;
    if(!std::getline(std::cin,line)) return 2;
    auto source=unhex(line);
    using Ptr=std::unique_ptr<llama_grammar,decltype(&llama_grammar_free_impl)>;
    Ptr init(llama_grammar_init_impl(nullptr,source.c_str(),"root",false,nullptr,0,nullptr,0),llama_grammar_free_impl);
    if(!init)return 3;
    while(std::getline(std::cin,line)) {
        std::istringstream in(line);
        std::string prefix,candidate;
        if(!(in>>prefix>>candidate))return 4;
        Ptr g(llama_grammar_clone_impl(*init),llama_grammar_free_impl);
        std::istringstream pieces(prefix);
        std::string encoded;
        bool live=true;
        while(std::getline(pieces,encoded,',')) {
            auto piece=unhex(encoded);
            if(piece.empty())continue;
            if(!allows(*g,piece)){live=false;break;}
            llama_grammar_accept_token(*g,1,piece);
        }
        if(!live){std::cout<<"-1 -1\n";continue;}
        auto piece=unhex(candidate);
        bool mask=piece.empty()?complete(*g):allows(*g,piece);
        bool accept=false;
        if(mask) {
            if(!piece.empty())llama_grammar_accept_token(*g,1,piece);
            accept=complete(*g);
        }
        std::cout<<mask<<" "<<accept<<"\n";
    }
}
