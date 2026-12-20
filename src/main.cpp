#include "safetensors.hpp"
#include <iostream>
#include <iomanip>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace eth;
namespace {
void usage() {
    std::cout << R"(Ethiel — CPU-only decoder Transformer
Usage: ethiel COMMAND [--key value ...]
  tokenizer --input text.txt --out tokenizer.ethtok [--vocab 512 --max-bytes 1048576 --min-count 2]
  prepare --phase pretrain|sft --tokenizer FILE --input FILE --out FILE [--context 100000]
  pretrain --tokenizer FILE --data FILE --config FILE --out FILE [training controls]
  finetune --tokenizer FILE --data FILE --from FILE --config FILE --out FILE [training controls]
  resume --tokenizer FILE --data FILE --from FILE --out FILE [training controls]
  eval --tokenizer FILE --data FILE --checkpoint FILE [--limit N]
  export --tokenizer FILE --checkpoint FILE --out FILE[.safetensors]
  inspect --tokenizer FILE --checkpoint FILE
  generate --tokenizer FILE --checkpoint FILE --prompt TEXT [sampling controls]
  chat --tokenizer FILE --checkpoint FILE [--prompt TEXT --system TEXT] [sampling controls]
Training controls: --val FILE --until STEP --save-every N --eval-every N --eval-limit N --log-every N
Sampling controls: --max-new N --temperature F --top-k N --top-p F --seed N --prefill N
Any command: --threads N (OpenMP; see README for configurations and formats)
)";
}
Fields cli(int argc,char** argv) {
    Fields f;
    for(int i=2;i<argc;i+=2) {
        std::string k=argv[i]; check(k.starts_with("--") && k.size()>2 && i+1<argc,"expected --option value");
        k=k.substr(2); std::replace(k.begin(),k.end(),'-','_');
        check(f.emplace(k,argv[i+1]).second,"duplicate option: "+k);
    }
    return f;
}
std::string required(Fields& f,const std::string& k) {
    auto v=take(f,k); check(!v.empty(),"missing --"+k); return v;
}
std::string trim(std::string s) {
    auto a=s.find_first_not_of(" \t\r\n");
    if(a==s.npos) return {};
    return s.substr(a,s.find_last_not_of(" \t\r\n")-a+1);
}
Fields config_file(const std::string& path) {
    Fields f; auto i=input(path); std::string line; size_t n=0;
    while(std::getline(i,line)) {
        ++n; line=trim(line.substr(0,line.find('#'))); if(line.empty()) continue;
        auto eq=line.find('='); auto label=path+":"+std::to_string(n);
        check(eq!=line.npos,label+": expected key=value");
        auto k=trim(line.substr(0,eq)),v=trim(line.substr(eq+1));
        check(!k.empty() && !v.empty() && f.emplace(k,v).second,label+": invalid or duplicate setting");
    }
    check(!i.bad(),"cannot read config: "+path); return f;
}
void distinct(const std::string& out,const std::string& in) {
    if(in.empty()) return;
    namespace fs=std::filesystem;
    auto a=fs::weakly_canonical(out),b=fs::canonical(in);
    check(a!=b && !(fs::exists(out) && fs::equivalent(out,in)),"output would overwrite input: "+in);
}
void report(const Metrics& m,U step=0) {
    std::cout << std::setprecision(9) << "eval step="<<step<<" records="<<m.records<<" targets="<<m.targets
              << " nll="<<m.mean()<<" perplexity="<<std::exp(m.mean())<<'\n' << std::flush;
}
void train(const std::string& cmd,Fields& f,const Tokenizer& tok,const std::string& tok_path) {
    const auto data_path=required(f,"data"), out=required(f,"out"), val=take(f,"val");
    const auto from=cmd=="pretrain"?std::string{}:required(f,"from");
    const auto cfg=cmd=="resume"?std::string{}:required(f,"config");
    const auto until=number(take(f,"until","0")), saves=number(take(f,"save_every","100"));
    const auto evals=number(take(f,"eval_every","100")), limit=number(take(f,"eval_limit","0"));
    const auto logs=number(take(f,"log_every","1")); unused(f);
    for(const auto& file:{data_path,tok_path,val,cfg}) distinct(out,file);
    if(cmd=="finetune") distinct(out,from);
    Dataset data(data_path,tok);
    State s{cmd=="pretrain"?Phase::pretrain:Phase::sft,{},0,data.identity}; std::unique_ptr<Model> model;
    if(cmd=="resume") {
        auto loaded=load_checkpoint(from,tok,true); model=std::move(loaded.model); s=loaded.state;
        check(s.dataset==data.identity,"resume dataset differs from the original training dataset");
    } else {
        auto settings=config_file(cfg);
        if(cmd=="pretrain") {
            auto c=Config::parse(settings); c.vocab=tok.vocab(); s.plan=Plan::parse(settings); unused(settings);
            model=std::make_unique<Model>(c,s.plan.seed);
        } else {
            s.plan=Plan::parse(settings); unused(settings);
            auto loaded=load_weights(from,tok); check(loaded.state.phase==Phase::pretrain,"finetune expects pretrained weights; use resume for interrupted SFT");
            model=std::move(loaded.model);
        }
    }
    check(data.phase==s.phase && data.context<=model->c.context,"training dataset phase or context does not match the model run");
    std::unique_ptr<Dataset> valid;
    if(!val.empty()) {
        valid=std::make_unique<Dataset>(val,tok);
        check(valid->phase==s.phase && valid->context<=model->c.context,"validation dataset phase or context mismatch");
        check(valid->identity!=data.identity,"validation dataset is identical to training dataset");
    }
    U stop=until?until:s.plan.steps; check(stop>s.step && stop<=s.plan.steps,"nothing to run or --until exceeds configured steps");
    Order order(data.size(),s.plan.seed); std::cout << name(s.phase)<<" parameters="<<model->parameter_count()
        <<" context="<<model->c.context<<" records="<<data.size()<<" starting_step="<<s.step<<'\n'<<std::flush;
    while(s.step<stop) {
        const U step=s.step+1;
        const uint64_t cursor=uint64_t(s.step)*s.plan.batch;
        std::vector<size_t> indices; indices.reserve(s.plan.batch);
        uint64_t count=0;
        for(U j=0;j<s.plan.batch;++j) { auto idx=order.at(cursor+j); indices.push_back(idx); count+=data.target_count(idx); }
        double loss=0; model->zero_grad();
        for(auto idx:indices) loss+=model->loss(data.at(idx),true,1.f/float(count));
        auto g=update(*model,s.plan,step); s.step=step;
        if(logs && (step%logs==0 || step==stop))
            std::cout<<std::setprecision(9)<<"train step="<<step<<" targets="<<count<<" nll="<<loss/count
                     <<" lr="<<s.plan.rate(step)<<" grad_norm="<<g<<'\n'<<std::flush;
        if(step==stop || (saves && step%saves==0)) save_checkpoint(out,*model,tok,s,true);
        if(valid && (step==stop || (evals && step%evals==0))) report(evaluate(*model,*valid,limit),step);
    }
    std::cout<<"checkpoint: "<<out<<'\n';
}
std::string reply(Model& model,const Tokenizer& tok,Cache& cache,const Tokens& prompt,const Sampling& opt,
                  std::mt19937& rng,bool chat,bool interactive) {
    F logits=prefill(model,prompt,cache,opt.prefill); Tokens made;
    for(U j=0;j<opt.max_new && cache.length<model.c.context;++j) {
        U id=sample_token(logits,opt,rng,chat);
        if(id==(chat?eot:eos)) {
            if(interactive) model.infer({id},cache);
            return tok.decode(made);
        }
        made.push_back(id);
        if(interactive || (j+1<opt.max_new && cache.length+1<model.c.context)) logits=model.infer({id},cache);
        else break;
    }
    if(interactive && cache.length<model.c.context) model.infer({eot},cache);
    std::cerr << "generation stopped at " << (made.size()==opt.max_new?"max_new":"context limit") << '\n';
    return tok.decode(made);
}
std::string display(std::string s) {
    // Do not emit ASCII terminal escape/control bytes from interactive model output.
    for(char& c:s) if((static_cast<unsigned char>(c)<32 && c!='\n' && c!='\t') || c==127) c='?';
    return s;
}
void inference(const std::string& cmd,Fields& f,const Tokenizer& tok) {
    auto path=required(f,"checkpoint");
    const bool chat=cmd=="chat";
    bool one=f.contains("prompt"); auto text=take(f,"prompt"),system=chat?take(f,"system"):std::string{};
    auto opt=Sampling::parse(f); unused(f); check(one||chat,"generate requires --prompt");
    auto loaded=load_weights(path,tok); auto& model=*loaded.model;
    if(chat && loaded.state.phase!=Phase::sft) std::cerr<<"warning: chat works best with an instruction-fine-tuned checkpoint\n";
    std::mt19937 rng(opt.seed); Cache cache(model.c.layers);
    if(one) {
        Tokens p;
        if(chat) {
            std::vector<Turn> turns; if(!system.empty()) turns.push_back({sys,system});
            turns.push_back({usr,text}); p=conversation(tok,turns,true).tokens;
        } else { p=tok.encode(text); p.insert(p.begin(),bos); }
        check(p.size()<model.c.context,"prompt leaves no generation room");
        std::cout<<reply(model,tok,cache,p,opt,rng,chat,false)<<'\n'; return;
    }
    std::cerr<<"Interactive chat. /reset clears history; /quit exits.\n";
    while(std::cout<<"you> "<<std::flush,std::getline(std::cin,text)) {
        if(text=="/quit") break;
        if(text=="/reset") { cache=Cache(model.c.layers); rng.seed(opt.seed); continue; }
        std::vector<Turn> turns;
        if(!cache.length && !system.empty()) turns.push_back({sys,system});
        turns.push_back({usr,text}); Tokens p=conversation(tok,turns,true).tokens;
        if(cache.length) p.erase(p.begin());
        if(p.size()>=model.c.context-cache.length) { std::cerr<<"Turn leaves no generation room. Shorten it or use /reset.\n"; continue; }
        auto answer=reply(model,tok,cache,p,opt,rng,true,true);
        std::cout<<"assistant> "<<display(std::move(answer))<<'\n';
    }
}
}
int main(int argc,char** argv) {
    try {
        if(argc<2 || std::string(argv[1])=="--help") { usage(); return 0; }
        std::string cmd=argv[1];
        check(cmd=="tokenizer" || cmd=="prepare" || cmd=="pretrain" || cmd=="finetune" || cmd=="resume" ||
              cmd=="eval" || cmd=="export" || cmd=="inspect" || cmd=="generate" || cmd=="chat","unknown command: "+cmd);
        auto f=cli(argc,argv); U threads=number(take(f,"threads","0"));
#ifdef _OPENMP
        if(threads) { check(threads<=1024,"too many CPU threads"); omp_set_dynamic(0); omp_set_num_threads(threads); }
#else
        check(threads<=1,"this binary was built without OpenMP");
#endif
        if(cmd=="tokenizer") {
            auto source=required(f,"input"),out=required(f,"out");
            U vocab=number(take(f,"vocab","512")), cap=number(take(f,"max_bytes","1048576")), count=number(take(f,"min_count","2"));
            unused(f); distinct(out,source); auto tok=Tokenizer::train(source,vocab,cap,count); tok.save(out);
            std::cout<<"tokenizer: "<<out<<" vocab="<<tok.vocab()<<'\n'; return 0;
        }
        const auto tok_path=required(f,"tokenizer"); auto tok=Tokenizer::load(tok_path);
        if(cmd=="prepare") {
            auto source=required(f,"input"),out=required(f,"out"); auto phase=phase_of(required(f,"phase"));
            auto context=number(take(f,"context","100000")); unused(f); distinct(out,tok_path); distinct(out,source);
            prepare(source,out,tok,phase,context); Dataset data(out,tok);
            std::cout<<"dataset: "<<out<<" records="<<data.size()<<" targets="<<data.supervised<<'\n';
        } else if(cmd=="pretrain" || cmd=="finetune" || cmd=="resume") train(cmd,f,tok,tok_path);
        else if(cmd=="generate" || cmd=="chat") inference(cmd,f,tok);
        else {
            auto path=required(f,"checkpoint");
            if(cmd=="eval") {
                auto data_path=required(f,"data"); auto limit=number(take(f,"limit","0")); unused(f);
                Dataset data(data_path,tok); auto l=load_weights(path,tok); report(evaluate(*l.model,data,limit),l.state.step);
            } else if(cmd=="export") {
                auto out=required(f,"out"); unused(f); distinct(out,path); distinct(out,tok_path);
                auto l=load_weights(path,tok);
                if(std::filesystem::path(out).extension()==".safetensors") save_safetensors(out,*l.model,tok,l.state);
                else save_checkpoint(out,*l.model,tok,l.state,false);
                std::cout<<"weights: "<<out<<'\n';
            } else {
                unused(f); auto l=load_weights(path,tok); const auto& c=l.model->c;
                std::cout<<"phase="<<name(l.state.phase)<<" step="<<l.state.step<<" optimizer="<<l.optimizer
                    <<" parameters="<<l.model->parameter_count()<<" context="<<c.context<<" vocab="<<c.vocab
                    <<" dim="<<c.dim<<" hidden="<<c.hidden<<" layers="<<c.layers<<" heads="<<c.heads
                    <<" kv_heads="<<c.kv_heads<<" theta="<<c.theta<<" eps="<<c.eps<<" init_std="<<c.init_std<<'\n';
            }
        }
    } catch(const std::exception& e) { std::cerr<<"error: "<<e.what()<<'\n'; return 1; }
}
