// Bounded read-only probe. Uses the native chat template, cached prefill, and sampler.
#include "training.hpp"
#include <iomanip>
#include <iostream>
using namespace eth;

namespace {
void hex(const std::string& s) {
    for(unsigned char c:s) std::cout<<"0123456789abcdef"[c>>4]<<"0123456789abcdef"[c&15];
}
std::size_t rank(const F& logits,U target) {
    std::size_t r=1;
    for(U j=0;j<logits.size();++j)
        if((j>=bytes || j==eot) && (logits[j]>logits[target] || (logits[j]==logits[target] && j<target))) ++r;
    return r;
}
}
int main(int argc,char** argv) try {
    check(argc==3,"Usage: diagnose-sft TOKENIZER CHECKPOINT < prompts.tsv");
    const auto tok=Tokenizer::load(argv[1]);
    auto loaded=load_checkpoint(argv[2],tok);
    auto& model=*loaded.model;
    check(!loaded.optimizer,"Expected a weights-only model");
    F stopProbe(tok.vocab(),-100.f);
    stopProbe[eot]=1; stopProbe[eos]=100; stopProbe[usr]=200;
    Sampling greedy; greedy.temperature=0;
    std::mt19937 rng(42);
    check(sample_token(stopProbe,greedy,rng,true)==eot && sample_token(stopProbe,greedy,rng,false)==eos,
          "Stop-token filtering differs from native chat/generate contract");
    std::cout<<"model\t"<<name(loaded.state.phase)<<'\t'<<model.parameter_count()<<'\t'<<eot<<'\t'<<eos<<'\n';
    std::cout<<std::setprecision(9);
    for(std::string line;std::getline(std::cin,line);) {
        const auto split=line.find('\t'); check(split!=line.npos,"Missing probe ID");
        const auto id=line.substr(0,split);
        const auto turns=parse_turns(line.substr(split+1));
        check(turns.size()==2 && turns[0].role==usr && turns[1].role==asst && !turns[1].text.empty(),"Invalid probe turns");
        const auto train=conversation(tok,turns,false);
        const auto prompt=conversation(tok,{turns[0]},true).tokens;
        check(prompt.size()<train.tokens.size() && std::equal(prompt.begin(),prompt.end(),train.tokens.begin()) &&
              std::none_of(train.mask.begin(),train.mask.begin()+prompt.size(),[](auto v){return v!=0;}) &&
              std::all_of(train.mask.begin()+prompt.size(),train.mask.end(),[](auto v){return v==1;}) &&
              train.tokens.back()==eot && train.mask.back(),"Chat prefix or SFT EOT mismatch");
        auto full=train.tokens; full.pop_back();
        const auto dense=model.logits(full);
        Cache cache(model.c.layers);
        const auto first=prefill(model,prompt,cache,128);
        float delta=0;
        auto parity=[&](const F& logits,std::size_t at){
            for(U j=0;j<model.c.vocab;++j) delta=std::max(delta,std::abs(logits[j]-dense[at*model.c.vocab+j]));
        };
        parity(first,prompt.size()-1);
        F after;
        for(auto pos=prompt.size();pos<full.size();++pos) {
            after=model.infer({full[pos]},cache);
            parity(after,pos);
        }
        check(!after.empty() && std::isfinite(delta),"Invalid reference continuation");
        std::cout<<"probe\t"<<id<<'\t'<<prompt.size()<<'\t'<<delta<<'\t'<<rank(first,train.tokens[prompt.size()])
                 <<'\t'<<rank(after,eot)<<'\n';
        for(unsigned mode=0;mode<3;++mode) {
            Cache c(model.c.layers); // No reference tokens are passed to generation.
            auto logits=prefill(model,prompt,c,128);
            Sampling opt; opt.temperature=mode?.7f:0; opt.top_k=30; opt.top_p=.9f;
            std::mt19937 seed(mode==2?137:42);
            Tokens made; bool stopped=false;
            constexpr unsigned budget=32;
            for(unsigned k=0;k<budget;++k) {
                const auto token=sample_token(logits,opt,seed,true);
                if(token==eot) {stopped=true;break;}
                made.push_back(token);
                if(k+1<budget) logits=model.infer({token},c);
            }
            std::cout<<"answer\t"<<id<<'\t'<<mode<<'\t'<<made.size()<<'\t'<<(stopped?"eot":"cap")<<'\t';
            hex(tok.decode(made)); std::cout<<'\n';
        }
    }
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
