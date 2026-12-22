#include "safetensors.hpp"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace eth;
namespace {
void usage() {
    std::cout << R"(Ethiel — CPU-only decoder Transformer
Usage: ethiel COMMAND [--key value ...]
  tokenizer --input text.txt --out tokenizer.ethtok [--vocab 512 --max-bytes 1048576 --min-count 2]
  prepare --phase pretrain|sft --tokenizer FILE --input FILE|- --out FILE [--context 100000]
  pretrain-lengths --tokenizer FILE  (one next-token target count per stdin line)
  filter-sft --tokenizer FILE [--context N]  (stdin to stdout; skips overlength conversations)
  pretrain --tokenizer FILE --data FILE --config FILE --out FILE [--from WEIGHTS] [training controls]
  finetune --tokenizer FILE --data FILE --from FILE --config FILE --out FILE [training controls]
  resume --tokenizer FILE --data FILE --from FILE --out FILE [training controls]
  eval --tokenizer FILE --data FILE --checkpoint FILE [--limit N]
  export --tokenizer FILE --checkpoint FILE --out FILE [.safetensors or .safetensors.index.json] [--shard-mib N | --shard-count N]
  inspect --tokenizer FILE --checkpoint FILE
  dataset-info --tokenizer FILE --data FILE
  shard-data --tokenizer FILE --data FILE --out DIRECTORY [--count 20]
  verify-shards --tokenizer FILE --data FILE --dir DIRECTORY [--count 20] [--max-target-gap N]
  init --tokenizer FILE --config FILE --out FILE
  partition-info --tokenizer FILE --checkpoint FILE
  assemble --tokenizer FILE --base FILE --manifest FILE --phase PHASE --parts N --round N --step N --out FILE [--owner-steps CSV]
Partition training: --from BASE --parts N --part N --round N [--recover FILE]
  generate --tokenizer FILE --checkpoint FILE --prompt TEXT [sampling controls]
  chat --tokenizer FILE --checkpoint FILE [--prompt TEXT --system TEXT] [sampling controls]
Training controls: --val FILE --until STEP --save-every N --eval-every N --eval-limit N --log-every N --seconds N --seed-offset N --record-offset N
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
    const auto from=cmd=="pretrain"?take(f,"from"):required(f,"from");
    const auto cfg=cmd=="resume"?std::string{}:required(f,"config");
    const auto until=number(take(f,"until","0")), saves=number(take(f,"save_every","100"));
    const auto evals=number(take(f,"eval_every","100")), limit=number(take(f,"eval_limit","0"));
    const auto logs=number(take(f,"log_every","1"));
    const auto seconds=number(take(f,"seconds","0")), offset=number(take(f,"seed_offset","0"));
    const auto record_offset=number(take(f,"record_offset","0"));
    const bool partitioned=f.contains("parts");
    check(!record_offset || partitioned,"record offset requires a planned partition run");
    Partition partition; std::string recovery;
    if(partitioned) {
        partition={number(required(f,"part")),number(required(f,"parts")),number(required(f,"round")),0};
        recovery=take(f,"recover");
        check(partition.count>=2 && cmd!="resume" && !from.empty() && val.empty(),"partition training needs a common base and separate validation");
    }
    unused(f);
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(seconds);
    for(const auto& file:{data_path,tok_path,val,cfg}) distinct(out,file);
    if(cmd!="resume") distinct(out,from);
    Dataset data(data_path,tok);
    State s{cmd=="pretrain"?Phase::pretrain:Phase::sft,{},0,data.identity}; std::unique_ptr<Model> model;
    auto source=[&] {
        auto loaded=partitioned?load_checkpoint(from,tok):load_weights(from,tok);
        if(partitioned) {
            check(!loaded.optimizer,"parameter partitions must start from canonical weights");
            partition.base=loaded.fingerprint;
        }
        return loaded;
    };
    if(cmd=="resume") {
        check(!offset,"cannot change seed when resuming a worker");
        auto loaded=load_checkpoint(from,tok,true); model=std::move(loaded.model); s=loaded.state;
        check(s.dataset==data.identity,"resume dataset differs from the original training dataset");
    } else {
        auto settings=config_file(cfg);
        if(cmd=="pretrain") {
            auto c=Config::parse(settings); c.vocab=tok.vocab(); s.plan=Plan::parse(settings); unused(settings);
            s.plan.seed+=offset;
            if(from.empty()) model=std::make_unique<Model>(c,s.plan.seed);
            else {
                auto loaded=source();
                check(loaded.state.phase==Phase::pretrain && architecture_equal(c,loaded.model->c),"warm-start architecture or phase mismatch");
                model=std::move(loaded.model);
            }
        } else {
            s.plan=Plan::parse(settings); unused(settings);
            s.plan.seed+=offset;
            auto loaded=source();
            model=std::move(loaded.model);
        }
    }
    if(partitioned) {
        freeze_except(*model,partition);
        if(!recovery.empty()) s=restore_partition(recovery,*model,tok,s,partition);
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
        <<" context="<<model->c.context<<" records="<<data.size()<<" starting_step="<<s.step<<" record_offset="<<record_offset<<'\n'<<std::flush;
    while(s.step<stop) {
        const U step=s.step+1;
        const uint64_t cursor=record_offset+uint64_t(s.step)*s.plan.batch;
        std::vector<size_t> indices; indices.reserve(s.plan.batch);
        uint64_t count=0;
        for(U j=0;j<s.plan.batch;++j) { auto idx=order.at(cursor+j); indices.push_back(idx); count+=data.target_count(idx); }
        double loss=0; model->zero_grad();
        for(auto idx:indices) loss+=model->loss(data.at(idx),true,1.f/float(count));
        auto g=update(*model,s.plan,step); s.step=step;
        if(logs && (step%logs==0 || step==stop)) {
            std::cout<<std::setprecision(9)<<"train step="<<step<<" targets="<<count<<" nll="<<loss/count
                     <<" lr="<<s.plan.rate(step)<<" grad_norm="<<g;
            if(model->c.moe()) {
                const auto& routes=model->route_counts;
                const auto extremes=std::minmax_element(routes.begin(),routes.end());
                std::cout<<" routed_expert_slots="<<std::count_if(routes.begin(),routes.end(),[](auto n){return n>0;})
                         <<" route_min="<<*extremes.first<<" route_max="<<*extremes.second;
            }
            std::cout<<'\n'<<std::flush;
        }
        const bool timed=seconds && std::chrono::steady_clock::now()>=deadline;
        if(timed || step==stop || (saves && step%saves==0)) {
            if(partitioned) save_partition(out,*model,tok,s,partition,step<s.plan.steps);
            else save_checkpoint(out,*model,tok,s,true);
        }
        if(valid && (step==stop || (evals && step%evals==0))) report(evaluate(*model,*valid,limit),step);
        if(timed && step<stop) { std::cout<<"handoff step="<<step<<'\n'; break; }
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
        check(cmd=="tokenizer" || cmd=="prepare" || cmd=="filter-sft" || cmd=="pretrain-lengths" || cmd=="pretrain" || cmd=="finetune" || cmd=="resume" ||
              cmd=="init" || cmd=="assemble" || cmd=="partition-info" || cmd=="shard-data" || cmd=="verify-shards" || cmd=="dataset-info" || cmd=="eval" || cmd=="export" || cmd=="inspect" || cmd=="generate" || cmd=="chat","unknown command: "+cmd);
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
        if(cmd=="pretrain-lengths") {
            unused(f);
            for(std::string line;std::getline(std::cin,line);) {
                if(!line.empty() && line.back()=='\r') line.pop_back();
                std::cout<<(line.empty()?0:tok.encode(line).size()+1)<<'\n';
            }
            check(!std::cin.bad() && bool(std::cout),"failed to count pretraining targets");
        } else if(cmd=="filter-sft") {
            const auto context=number(take(f,"context","256")); unused(f);
            check(context>=2 && context<=100000,"invalid SFT context");
            for(std::string line;std::getline(std::cin,line);) {
                if(!line.empty() && line.back()=='\r') line.pop_back();
                if(!line.empty() && conversation(tok,parse_turns(line),false).tokens.size()<=size_t(context)+1)
                    std::cout<<line<<'\n';
            }
            check(!std::cin.bad() && bool(std::cout),"failed to filter SFT lines");
        } else if(cmd=="prepare") {
            auto source=required(f,"input"),out=required(f,"out"); auto phase=phase_of(required(f,"phase"));
            auto context=number(take(f,"context","100000")); unused(f); distinct(out,tok_path); if(source!="-") distinct(out,source);
            prepare(source,out,tok,phase,context); Dataset data(out,tok);
            std::cout<<"dataset: "<<out<<" records="<<data.size()<<" targets="<<data.supervised<<'\n';
        } else if(cmd=="init") {
            auto path=required(f,"config"),out=required(f,"out"); unused(f); distinct(out,path); distinct(out,tok_path);
            auto cfg=config_file(path); auto c=Config::parse(cfg); c.vocab=tok.vocab(); auto plan=Plan::parse(cfg); unused(cfg);
            Model model(c,plan.seed); save_checkpoint(out,model,tok,{Phase::pretrain,plan,0,0},false);
        } else if(cmd=="partition-info") {
            auto path=required(f,"checkpoint"); unused(f); auto p=inspect_partition(path,tok);
            std::cout<<"phase="<<name(p.state.phase)<<" step="<<p.state.step<<" optimizer="<<p.optimizer
                <<" round="<<p.partition.round<<" part="<<p.partition.index<<" parts="<<p.partition.count
                <<" dataset="<<p.state.dataset<<" base="<<p.partition.base<<'\n';
        } else if(cmd=="assemble") {
            auto manifest=required(f,"manifest"),out=required(f,"out"),path=required(f,"base");
            auto phase=phase_of(required(f,"phase")); U parts=number(required(f,"parts")),round=number(required(f,"round")),step=number(required(f,"step"));
            std::vector<U> owner_steps;
            const auto schedule=take(f,"owner_steps");
            if(!schedule.empty()) {
                check(schedule.back()!=',',"invalid per-owner step schedule");
                std::istringstream in(schedule);
                for(std::string value;std::getline(in,value,',');) owner_steps.push_back(number(value));
            }
            unused(f); distinct(out,manifest); distinct(out,tok_path); distinct(out,path);
            auto base=load_checkpoint(path,tok); assemble_partitions(manifest,out,base,tok,phase,parts,round,step,owner_steps);
        } else if(cmd=="shard-data" || cmd=="verify-shards") {
            auto source=required(f,"data"); U count=number(take(f,"count","20"));
            if(cmd=="shard-data") {
                auto dir=required(f,"out"); unused(f); shard_dataset(source,dir,tok,count);
            } else {
                auto dir=required(f,"dir"), limit=take(f,"max_target_gap"); unused(f);
                verify_shards(source,dir,tok,count,limit.empty()?UINT64_MAX:number(limit),std::cout);
            }
        } else if(cmd=="dataset-info") {
            auto path=required(f,"data"); unused(f); Dataset data(path,tok);
            std::cout<<"phase="<<name(data.phase)<<" records="<<data.size()<<" targets="<<data.supervised<<" context="<<data.context<<" identity="<<data.identity<<'\n';
        } else if(cmd=="pretrain" || cmd=="finetune" || cmd=="resume") train(cmd,f,tok,tok_path);
        else if(cmd=="generate" || cmd=="chat") inference(cmd,f,tok);
        else {
            auto path=required(f,"checkpoint");
            if(cmd=="eval") {
                auto data_path=required(f,"data"); auto limit=number(take(f,"limit","0")); unused(f);
                Dataset data(data_path,tok); auto l=load_weights(path,tok); report(evaluate(*l.model,data,limit),l.state.step);
            } else if(cmd=="export") {
                auto out=required(f,"out"); U shard=number(take(f,"shard_mib","0")), count=number(take(f,"shard_count","0")); unused(f);
                check(!(shard && count) && (!(shard || count) || out.ends_with(".safetensors.index.json")),"choose one shard option with indexed export"); distinct(out,path); distinct(out,tok_path);
                auto l=load_weights(path,tok);
                if(out.ends_with(".safetensors.index.json")) save_indexed(out,*l.model,tok,l.state,uint64_t(shard?shard:512)*1048576,count);
                else if(std::filesystem::path(out).extension()==".safetensors") save_safetensors(out,*l.model,tok,l.state);
                else save_checkpoint(out,*l.model,tok,l.state,false);
                std::cout<<"weights: "<<out<<'\n';
            } else {
                unused(f); auto l=load_weights(path,tok); const auto& c=l.model->c;
                std::cout<<"phase="<<name(l.state.phase)<<" step="<<l.state.step<<" optimizer="<<l.optimizer
                    <<" dataset="<<l.state.dataset<<" parameters="<<l.model->parameter_count()<<" context="<<c.context<<" vocab="<<c.vocab
                    <<" dim="<<c.dim<<" hidden="<<c.hidden<<" layers="<<c.layers<<" heads="<<c.heads
                    <<" kv_heads="<<c.kv_heads<<" experts="<<c.experts<<" experts_per_token="<<c.experts_per_token
                    <<" active_parameters="<<c.active_parameter_count()<<" router_aux="<<c.router_aux<<" theta="<<c.theta<<" eps="<<c.eps<<" init_std="<<c.init_std<<'\n';
            }
        }
    } catch(const std::exception& e) { std::cerr<<"error: "<<e.what()<<'\n'; return 1; }
}
