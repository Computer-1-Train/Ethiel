#include "training.hpp"
#include <bit>
#include <numbers>
#include <numeric>
#include <array>
#include <set>
#include <sstream>

namespace eth {
void Plan::validate() const {
    check(steps>0 && batch>0 && warmup<=steps && batch<=65536,"invalid steps, batch or warmup");
    for(float f:{lr,min_lr,beta1,beta2,eps,decay,clip}) check(std::isfinite(f),"non-finite training setting");
    check(lr>0 && min_lr>=0 && min_lr<=lr && beta1>=0 && beta1<1 && beta2>=0 && beta2<1 && eps>0 && decay>=0 && clip>=0 && lr*decay<=1,
          "invalid learning rate, AdamW settings or gradient clip");
}
float Plan::rate(U step) const {
    if(step<=warmup) return lr*step/warmup;
    const double progress=steps-warmup<=1?0:double(step-warmup-1)/(steps-warmup-1);
    return float(min_lr+.5*(lr-min_lr)*(1+std::cos(std::numbers::pi*progress)));
}
Plan Plan::parse(Fields& f) {
    Plan p;
    for(auto [k,v]:{std::pair{"steps",&p.steps},{"batch",&p.batch},{"warmup",&p.warmup},{"seed",&p.seed}}) {
        auto s=take(f,k); if(!s.empty()) *v=number(s);
    }
    for(auto [k,v]:{std::pair{"lr",&p.lr},{"min_lr",&p.min_lr},{"beta1",&p.beta1},{"beta2",&p.beta2},
                    {"adam_eps",&p.eps},{"decay",&p.decay},{"clip",&p.clip}}) {
        auto s=take(f,k); if(!s.empty()) *v=real(s);
    }
    p.validate(); return p;
}
void Plan::save(std::ostream& o) const {
    for(U x:{steps,batch,warmup,seed}) put(o,x);
    for(float x:{lr,min_lr,beta1,beta2,eps,decay,clip}) put(o,std::bit_cast<U>(x));
}
Plan Plan::load(std::istream& i) {
    Plan p;
    for(U* x:{&p.steps,&p.batch,&p.warmup,&p.seed}) *x=get(i);
    for(float* x:{&p.lr,&p.min_lr,&p.beta1,&p.beta2,&p.eps,&p.decay,&p.clip}) *x=std::bit_cast<float>(U(get(i)));
    p.validate(); return p;
}
// Little-endian float chunks; fingerprint covers payload bytes, not authenticity.
static void write_floats(std::ostream& o,const F& f,uint64_t& h) {
    std::array<unsigned char,16384> buf;
    for(size_t start=0;start<f.size();start+=buf.size()/4) {
        size_t n=std::min(buf.size()/4,f.size()-start);
        for(size_t j=0;j<n;++j) {
            float v=f[start+j]; check(std::isfinite(v),"refusing to save non-finite parameters or optimizer state");
            U x=std::bit_cast<U>(v); h=mix(h,x);
            for(int k=0;k<4;++k) buf[j*4+k]=x>>(k*8);
        }
        write_bytes(o,buf.data(),n*4);
    }
}
static void read_floats(std::istream& i,F* f,size_t size,uint64_t& h,bool variance=false) {
    std::array<unsigned char,16384> buf;
    if(f) f->resize(size);
    for(size_t start=0;start<size;start+=buf.size()/4) {
        size_t n=std::min(buf.size()/4,size-start); read_bytes(i,buf.data(),n*4);
        for(size_t j=0;j<n;++j) {
            U x=0; for(int k=0;k<4;++k) x|=U(buf[j*4+k])<<(k*8);
            h=mix(h,x); float v=std::bit_cast<float>(x);
            check(std::isfinite(v) && (!variance || v>=0),"invalid weight or optimizer state");
            if(f) (*f)[start+j]=v;
        }
    }
}
void save_checkpoint(const std::string& path,Model& model,const Tokenizer& tok,const State& state,bool opt) {
    atomic_output(path,[&](auto& o){
        o.write(model.c.moe()?"ETHCKPT2":"ETHCKPT1",8); put(o,opt); put(o,tok.identity(),8); model.c.save(o);
        put(o,U(state.phase)); state.plan.save(o); put(o,state.step); put(o,state.dataset,8);
        uint64_t h=hash_start;
        for(auto* p:model.params()) {
            write_floats(o,p->w,h);
            if(opt) {
                check(p->m.size()==p->w.size() && p->v.size()==p->w.size(),"missing optimizer state");
                write_floats(o,p->m,h); write_floats(o,p->v,h);
            }
        }
        put(o,h,8);
    });
}
Loaded load_checkpoint(const std::string& path,const Tokenizer& tok,bool want_opt) {
    auto i=input(path); std::string format(8,'\0'); read_bytes(i,format.data(),8);
    check(format=="ETHCKPT1" || format=="ETHCKPT2","wrong file type or version"); U opt=get(i);
    check(opt<=1 && (!want_opt || opt),"checkpoint has no resumable optimizer state or invalid flags");
    check(get(i,8)==tok.identity(),"checkpoint tokenizer mismatch");
    Config c=Config::load(i,format=="ETHCKPT2"); check(c.vocab==tok.vocab(),"checkpoint vocabulary mismatch");
    U phase=get(i); check(phase==1 || phase==2,"invalid checkpoint phase");
    State s{Phase(phase),Plan::load(i),U(get(i)),get(i,8)};
    check((!opt || s.step>0) && s.step<=s.plan.steps,"invalid checkpoint step");
    size_t expected=mul(c.parameter_count(),opt?12:4);
    auto pos=i.tellg(); i.seekg(0,std::ios::end); auto stop=i.tellg();
    check(stop>=pos && uint64_t(stop-pos)==expected+8,"checkpoint size mismatch"); i.seekg(pos);
    auto model=std::make_unique<Model>(c,0,false);
    uint64_t h=hash_start;
    for(auto* p:model->params()) {
        auto n=p->w.size(); read_floats(i,&p->w,n,h);
        if(opt) { read_floats(i,want_opt?&p->m:nullptr,n,h); read_floats(i,want_opt?&p->v:nullptr,n,h,true); }
    }
    check(get(i,8)==h,"checkpoint payload fingerprint mismatch"); end(i);
    std::ostringstream geometry; c.save(geometry);
    for(unsigned char byte:geometry.str()) h=mix(h,byte);
    return {std::move(model),s,bool(opt),h};
}
// Assign complete tensors by largest-first balancing; use parameter order to break ties.
// These ordinal assignments also drive the final Safetensors storage layout.
std::vector<U> tensor_owners(Model& model,U count) {
    const auto params=model.params();
    check(count>=2 && count<=params.size(),"partition count must fit the number of parameter tensors");
    std::vector<U> ids(params.size()), owners(params.size()); std::vector<size_t> loads(count);
    std::iota(ids.begin(),ids.end(),U(0));
    std::stable_sort(ids.begin(),ids.end(),[&](U a,U b){return params[a]->w.size()>params[b]->w.size();});
    for(U i:ids) {
        auto spot=std::min_element(loads.begin(),loads.end()); owners[i]=U(spot-loads.begin());
        *spot+=params[i]->w.size();
    }
    return owners;
}
void freeze_except(Model& model,const Partition& p) {
    check(p.index<p.count && p.round>0,"invalid parameter partition");
    auto owned=tensor_owners(model,p.count); auto params=model.params();
    for(size_t i=0;i<params.size();++i) params[i]->trainable=owned[i]==p.index;
}
static PartitionState partition_header(std::istream& in,const Tokenizer& tok) {
    magic(in,"ETHPART1"); U opt=get(in);
    check(opt<=1 && get(in,8)==tok.identity(),"bad partition flags or tokenizer mismatch");
    Partition p{U(get(in)),U(get(in)),U(get(in)),get(in,8)};
    U phase=get(in); check(phase==1 || phase==2,"invalid partition phase");
    State s{Phase(phase),Plan::load(in),U(get(in)),get(in,8)};
    check(p.count>=2 && p.index<p.count && p.round && s.step>0 && s.step<=s.plan.steps && s.dataset &&
          bool(opt)==(s.step<s.plan.steps),"invalid shard training state");
    return {p,s,bool(opt)};
}
PartitionState inspect_partition(const std::string& path,const Tokenizer& tok) {
    auto in=input(path); return partition_header(in,tok);
}
void save_partition(const std::string& path,Model& model,const Tokenizer& tok,const State& s,const Partition& p,bool opt) {
    auto owners=tensor_owners(model,p.count); auto params=model.params();
    check(opt==(s.step<s.plan.steps),"finished partitions cannot contain resumable optimizer state");
    atomic_output(path,[&](auto& out){
        out.write("ETHPART1",8); put(out,opt); put(out,tok.identity(),8);
        put(out,p.index); put(out,p.count); put(out,p.round); put(out,p.base,8);
        put(out,U(s.phase)); s.plan.save(out); put(out,s.step); put(out,s.dataset,8);
        uint64_t h=hash_start;
        for(size_t i=0;i<params.size();++i) if(owners[i]==p.index) {
            auto* t=params[i]; write_floats(out,t->w,h);
            if(opt) {
                check(t->m.size()==t->w.size() && t->v.size()==t->w.size(),"missing partition optimizer state");
                write_floats(out,t->m,h); write_floats(out,t->v,h);
            }
        }
        put(out,h,8);
    });
}
static void partition_payload(std::istream& in,Model& model,const PartitionState& shard) {
    auto owners=tensor_owners(model,shard.partition.count); auto params=model.params();
    uint64_t h=hash_start;
    for(size_t i=0;i<params.size();++i) if(owners[i]==shard.partition.index) {
        auto* p=params[i]; const auto size=p->w.size(); read_floats(in,&p->w,size,h);
        if(shard.optimizer) { read_floats(in,&p->m,size,h); read_floats(in,&p->v,size,h,true); }
    }
    check(get(in,8)==h,"partition payload fingerprint mismatch"); end(in);
}
static bool same_plan(const Plan& a,const Plan& b) {
    std::ostringstream x,y; a.save(x); b.save(y); return x.str()==y.str();
}
State restore_partition(const std::string& path,Model& model,const Tokenizer& tok,const State& initial,const Partition& p) {
    auto in=input(path); auto shard=partition_header(in,tok); const auto& found=shard.partition;
    check(shard.optimizer && p.index==found.index && p.count==found.count && p.round==found.round && p.base==found.base &&
          initial.dataset==shard.state.dataset && initial.phase==shard.state.phase && same_plan(initial.plan,shard.state.plan),
          "partition checkpoint does not match the worker, base, data or schedule");
    partition_payload(in,model,shard); return shard.state;
}
void assemble_partitions(const std::string& manifest,const std::string& out,Loaded& base,const Tokenizer& tok,Phase phase,U count,U round,U step,const std::vector<U>& owner_steps) {
    check(!base.optimizer && step && round,"invalid assembly base or round");
    check(owner_steps.empty() || (owner_steps.size()==count &&
        std::ranges::all_of(owner_steps,[&](U x){return x>0 && x<=step;})),"invalid per-owner step schedule");
    auto in=input(manifest); std::string file; State result{}; std::set<U> ids; std::set<uint64_t> datasets;
    tensor_owners(*base.model,count); // Validate count before reading any partition.
    while(std::getline(in,file)) {
        check(!file.empty() && (!std::filesystem::exists(out) || !std::filesystem::equivalent(file,out)),"invalid or aliased partition path");
        auto part=input(file); auto shard=partition_header(part,tok); const auto& p=shard.partition;
        check(p.count==count && p.base==base.fingerprint && p.round==round && shard.state.phase==phase &&
              shard.state.step==(owner_steps.empty()?step:owner_steps.at(p.index)) && !shard.optimizer,"partition is unfinished or belongs to a different model, phase or round");
        check(ids.insert(p.index).second && datasets.insert(shard.state.dataset).second,"duplicate parameter partition or data shard");
        if(!owner_steps.empty()) { shard.state.step=step; shard.state.plan.steps=step; }
        if(ids.size()==1) { result=shard.state; result.dataset=0; }
        else check(same_plan(result.plan,shard.state.plan),"partition training schedules differ");
        partition_payload(part,*base.model,shard);
    }
    check(!in.bad() && ids.size()==count,"missing trained parameter partitions");
    save_checkpoint(out,*base.model,tok,result,false);
}
double update(Model& model,const Plan& p,U step) {
    check(step>0 && step<=p.steps,"optimizer step out of range");
    double ss=0;
    auto params=model.params();
    for(auto* v:params) if(v->trainable) for(float g:v->g) ss+=double(g)*g;
    double norm=std::sqrt(ss); check(std::isfinite(norm),"non-finite gradient norm");
    const double clip=p.clip>0 && norm>p.clip ? p.clip/norm : 1;
    const double lr=p.rate(step), corr1=1-std::pow(double(p.beta1),step), corr2=1-std::pow(double(p.beta2),step);
    int invalid=0;
    for(auto* v:params) {
        if(!v->trainable) continue;
        size_t n=v->w.size(); check(v->g.size()==n,"missing gradients");
        if(v->m.empty()) { v->m.resize(n); v->v.resize(n); }
        const double weight_factor=v->decay?1-lr*p.decay:1;
        #pragma omp parallel for if(n>=65536) reduction(|:invalid) schedule(static)
        for(size_t j=0;j<n;++j) {
            double g=v->g[j]*clip;
            v->m[j]=float(p.beta1*v->m[j]+(1.0-p.beta1)*g);
            v->v[j]=float(p.beta2*v->v[j]+(1.0-p.beta2)*g*g);
            v->w[j]=float(weight_factor*v->w[j]-lr*(v->m[j]/corr1)/(std::sqrt(v->v[j]/corr2)+p.eps));
            invalid|=!(std::isfinite(v->w[j]) && std::isfinite(v->v[j]) && std::isfinite(v->m[j]));
        }
    }
    check(!invalid,"non-finite optimizer update; previous checkpoint remains usable"); return norm;
}
size_t Order::at(uint64_t cursor) {
    uint64_t e=cursor/order.size();
    if(e!=epoch) {
        epoch=e;
        std::seed_seq seq{seed,U(e),U(e>>32)}; std::mt19937_64 rng(seq);
        std::iota(order.begin(),order.end(),size_t(0)); std::shuffle(order.begin(),order.end(),rng);
    }
    return order[cursor%order.size()];
}
Metrics evaluate(Model& model,Dataset& data,size_t limit) {
    check(data.context<=model.c.context,"dataset context exceeds model context");
    Metrics m;
    size_t n=limit?std::min(limit,data.size()):data.size();
    for(size_t j=0;j<n;++j) { auto s=data.at(j); m.nll+=model.loss(s,false); m.targets+=s.targets(); ++m.records; }
    return m;
}
Sampling Sampling::parse(Fields& f) {
    Sampling p;
    for(auto [k,v]:{std::pair{"max_new",&p.max_new},{"top_k",&p.top_k},{"seed",&p.seed},{"prefill",&p.prefill}}) {
        auto s=take(f,k); if(!s.empty()) *v=number(s);
    }
    for(auto [k,v]:{std::pair{"temperature",&p.temperature},{"top_p",&p.top_p}}) {
        auto s=take(f,k); if(!s.empty()) *v=real(s);
    }
    check(p.max_new && p.prefill && p.temperature>=0 && p.top_p>0 && p.top_p<=1,"invalid sampling options"); return p;
}
U sample_token(F& logits,const Sampling& p,std::mt19937& rng,bool chat) {
    Tokens ids; ids.reserve(logits.size());
    for(U j=0;j<logits.size();++j) {
        check(std::isfinite(logits[j]),"non-finite generation logits");
        if(j>=bytes || (chat?j==eot:j==eos)) ids.push_back(j);
    }
    auto cmp=[&](U a,U b){return logits[a]==logits[b]?a<b:logits[a]>logits[b];};
    if(p.temperature==0) return *std::min_element(ids.begin(),ids.end(),cmp);
    U k=p.top_k?std::min<U>(p.top_k,ids.size()):ids.size();
    std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),cmp);
    std::vector<double> w(k); double sum=0, max=logits[ids.front()];
    for(U j=0;j<k;++j) { w[j]=std::exp((logits[ids[j]]-max)/p.temperature); sum+=w[j]; }
    double kept=0; size_t end=0;
    do { kept+=w[end++]; } while(end<k && kept<p.top_p*sum);
    std::discrete_distribution<size_t> pick(w.begin(),w.begin()+end); return ids[pick(rng)];
}
F prefill(Model& m,const Tokens& t,Cache& cache,U chunk) {
    check(chunk>0 && !t.empty() && cache.length<=m.c.context && t.size()<=m.c.context-cache.length,"prompt exceeds available context");
    F logits;
    for(size_t at=0;at<t.size();at+=chunk) {
        size_t end=at+std::min<size_t>(chunk,t.size()-at);
        logits=m.infer(Tokens(t.begin()+at,t.begin()+end),cache);
    }
    return logits;
}
}
