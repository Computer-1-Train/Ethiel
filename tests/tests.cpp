#include "safetensors.hpp"
#include <iostream>
#include <chrono>
using namespace eth;
namespace {
void close(double a,double b,double tol,const std::string& test) {
    check(std::isfinite(a) && std::isfinite(b) && std::abs(a-b)<tol,test+": "+std::to_string(a)+" vs "+std::to_string(b));
}
Config tiny() {
    Config c; c.dim=8; c.heads=2; c.kv_heads=1; c.layers=2; c.hidden=12; c.vocab=base_vocab; c.init_std=.16f; return c;
}
void tokenizer_and_mask() {
    Tokenizer tok;
    U a=bytes+'a',b=bytes+'b'; tok.add(a,b); tok.add(base_vocab,base_vocab);
    check(tok.encode("abababa")==Tokens{base_vocab+1,base_vocab,a},"BPE rank and overlap");
    std::string utf="ሰላም 🐈 "; utf+=char(0); utf+=char(255);
    check(tok.decode(tok.encode(utf))==utf,"byte fallback round-trip");
    auto s=conversation(tok,parse_turns("system:aba\tuser:ab\\t\tassistant:b\tuser:c\tassistant:ab"),false);
    check(s.targets()==4,"assistant-only loss targets");
    Tokens labels; for(size_t i=0;i<s.mask.size();++i) if(s.mask[i]) labels.push_back(s.tokens[i]);
    check(labels==Tokens{b,eot,base_vocab,eot},"assistant delimiters and targets");
    auto p=conversation(tok,{{usr,"assistant:ab"}},true);
    check(p.tokens.back()==asst && std::count(p.tokens.begin(),p.tokens.end(),asst)==1,"role token isolation");
}
Config tiny_moe() {
    auto c=tiny(); c.experts=4; c.experts_per_token=2; return c;
}
void gradient(bool moe=false) {
    auto c=moe?tiny_moe():tiny(); if(moe) c.experts_per_token=c.experts; Model model(c,9);
    Sample s{{bos,usr,48,asst,51,52,eot},{0,0,0,0,1,1,1}};
    model.zero_grad(); const double nll=model.loss(s,true);
    const auto y=model.logits(Tokens(s.tokens.begin(),s.tokens.end()-1));
    double want=0;
    for(size_t r=0;r+1<s.tokens.size();++r) if(s.mask[r+1]) {
        double z=0; for(U j=0;j<c.vocab;++j) z+=std::exp(double(y[r*c.vocab+j]));
        want+=std::log(z)-y[r*c.vocab+s.tokens[r+1]];
    }
    close(nll,want,1e-6,"shifted masked cross-entropy");
    size_t index=0;
    for(auto* p:model.params()) {
        std::vector<size_t> probes{size_t(std::max_element(p->g.begin(),p->g.end(),[](float a,float b){return std::abs(a)<std::abs(b);})-p->g.begin()), p->w.size()/2};
        for(size_t j:probes) {
            float old=p->w[j], delta=.001f;
            p->w[j]=old+delta; double a=model.loss(s,false);
            p->w[j]=old-delta; double b=model.loss(s,false); p->w[j]=old;
            const double numeric=(a-b)/(2*delta);
            close(numeric,p->g[j],.0012+.009*std::abs(numeric),"finite difference tensor "+std::to_string(index));
        }
        ++index;
    }
    Plan p; p.steps=3; p.warmup=1; p.lr=.001f; p.min_lr=.0001f; p.clip=1;
    close(p.rate(1),p.lr,1e-8,"warmup peak"); close(p.rate(3),p.min_lr,1e-8,"cosine floor");
    update(model,p,1); check(model.loss(s,false)<nll,"single AdamW step improves test loss");
}
void causal_cache(bool moe=false) {
    auto c=moe?tiny_moe():tiny(); Model model(c,17);
    Tokens t={bos,7,15,35,121,8}; auto dense=model.logits(t);
    for(U prefix=1;prefix<=t.size();++prefix) {
        Tokens p(t.begin(),t.begin()+prefix); auto short_logits=model.logits(p);
        for(size_t j=0;j<short_logits.size();++j) close(short_logits[j],dense[j],1e-6,"causality");
    }
    Cache cache(c.layers);
    auto a=prefill(model,{bos,7,15,35},cache,3);
    auto b=model.infer({121,8},cache);
    for(U j=0;j<c.vocab;++j) {
        close(a[j],dense[3*c.vocab+j],1e-6,"chunked prefill logits");
        close(b[j],dense[5*c.vocab+j],1e-6,"cached logits");
    }
    // Synthetic prefix checks the last supported position without running quadratic full prefill.
    Cache long_cache(c.layers); long_cache.length=99999;
    for(auto& l:long_cache.blocks) {
        l.k.assign(size_t(long_cache.length)*(c.dim/c.heads*c.kv_heads),0); l.v=l.k;
    }
    auto last=model.infer({31},long_cache);
    check(long_cache.length==100000 && std::all_of(last.begin(),last.end(),[](float f){return std::isfinite(f);}),"100k boundary decode");
    bool rejected=false; try { model.infer({31},long_cache); } catch(const std::runtime_error&) { rejected=true; }
    check(rejected,"context overflow must fail");
}
void partitions(bool moe=false) {
    Tokenizer tok; const auto c=moe?tiny_moe():tiny(); Model initial(c,9);
    auto dir=std::filesystem::temp_directory_path()/("ethiel-partitions-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(std::filesystem::create_directory(dir),"cannot create partition test directory");
    struct Cleanup { std::filesystem::path path; ~Cleanup() { std::error_code ec; std::filesystem::remove_all(path,ec); } } clean{dir};
    const auto base=(dir/"base.ethckpt").string(), wrong=(dir/"wrong.ethckpt").string();
    const auto manifest=(dir/"input.txt").string(), out=(dir/"out.ethckpt").string();
    State seed{Phase::pretrain,{},0,0}; seed.plan.steps=2; seed.plan.warmup=0;
    save_checkpoint(base,initial,tok,seed,false);
    Model other(c,12); save_checkpoint(wrong,other,tok,seed,false);
    const auto owners=tensor_owners(initial,2); const auto original=initial.params();
    std::vector<F> expected(original.size()); std::vector<std::string> files;
    for(U worker=0;worker<2;++worker) {
        auto a=load_checkpoint(base,tok); const Partition p{worker,2,1,a.fingerprint};
        freeze_except(*a.model,p);
        Sample sample{{bos,25+worker,50+worker,eos},{0,1,1,1}};
        State state=seed; state.dataset=worker+1;
        auto train_step=[&](Model& m,U step) {m.zero_grad(); m.loss(sample,true,1.f/3); update(m,state.plan,step);};
        train_step(*a.model,1); state.step=1;
        const auto paused=(dir/"paused.ethpart").string();
        save_partition(paused,*a.model,tok,state,p,true);
        auto b=load_checkpoint(base,tok); freeze_except(*b.model,p);
        check(restore_partition(paused,*b.model,tok,state,p).step==1,"partition restore step");
        train_step(*a.model,2); train_step(*b.model,2); state.step=2;
        auto aparams=a.model->params(), bparams=b.model->params(); bool updated=false;
        for(size_t i=0;i<original.size();++i) {
            check(aparams[i]->w==bparams[i]->w,"partition resume must be exact");
            if(owners[i]==worker) { expected[i]=bparams[i]->w; updated|=expected[i]!=original[i]->w; }
            else check(bparams[i]->w==original[i]->w && bparams[i]->m.empty() && bparams[i]->g.empty(),"worker touched a frozen tensor");
        }
        check(updated,"partition did not optimize any owned tensors");
        files.push_back((dir/(std::to_string(worker)+".ethpart")).string());
        save_partition(files.back(),*b.model,tok,state,p,false);
        check(!inspect_partition(files.back(),tok).optimizer && std::filesystem::file_size(files.back())<c.parameter_count()*4,
              "completed worker must store only owned weights");
    }
    auto assemble=[&](const std::string& input,U round) {
        auto a=load_checkpoint(input,tok); assemble_partitions(manifest,out,a,tok,Phase::pretrain,2,round,2);
    };
    auto require_rejected=[&](const std::string& input,U round) {
        bool rejected=false;
        try { assemble(input,round); } catch(const std::runtime_error&) { rejected=true; }
        check(rejected && !std::filesystem::exists(out),"invalid assembly should not publish any file");
    };
    { std::ofstream f(manifest); f<<files[0]<<'\n'; } require_rejected(base,1);
    { std::ofstream f(manifest); f<<files[1]<<'\n'<<files[1]<<'\n'; } require_rejected(base,1);
    { std::ofstream f(manifest); f<<files[1]<<'\n'<<files[0]<<'\n'; } require_rejected(base,2); require_rejected(wrong,1);
    assemble(base,1);
    auto result=load_checkpoint(out,tok); auto combined=result.model->params();
    check(result.state.step==2 && !result.optimizer && !result.state.dataset,"assembled checkpoint metadata");
    for(size_t i=0;i<combined.size();++i) check(combined[i]->w==expected[i],"assembly did not preserve owner tensor exactly");
}
void moe_routing() {
    auto c=tiny_moe(); c.router_aux=.1f;
    Model model(c,17), dense(tiny(),17);
    model.embed.w=dense.embed.w; model.norm.w=dense.norm.w;
    for(U l=0;l<c.layers;++l) {
        auto& a=model.blocks[l]; const auto& b=dense.blocks[l];
        a.n1.w=b.n1.w; a.q.w=b.q.w; a.k.w=b.k.w; a.v.w=b.v.w; a.o.w=b.o.w; a.n2.w=b.n2.w;
        std::fill(a.router.w.begin(),a.router.w.end(),0);
        for(auto& e:a.experts) {e.gate.w=b.experts[0].gate.w; e.up.w=b.experts[0].up.w; e.down.w=b.experts[0].down.w;}
    }
    const Tokens inputs{bos,31,49,9};
    const auto mixed=model.logits(inputs), reference=dense.logits(inputs);
    for(size_t i=0;i<mixed.size();++i) close(mixed[i],reference[i],1e-6,"identical experts reproduce dense FFN");
    Sample s{inputs,{0,1,1,1}}; model.zero_grad(); model.loss(s,true);
    for(U l=0;l<c.layers;++l) {
        const auto& b=model.blocks[l];
        for(U e=0;e<c.experts;++e) {
            check(model.route_counts[size_t(l)*c.experts+e]==(e<2?3:0),"deterministic top-two routing without drops");
            if(e>=2) for(const auto* p:{&b.experts[e].gate,&b.experts[e].up,&b.experts[e].down})
                check(std::all_of(p->g.begin(),p->g.end(),[](float g){return g==0;}),"unselected expert ran the token gradient");
        }
        check(std::any_of(b.router.g.begin()+2*c.dim,b.router.g.end(),[](float g){return std::abs(g)>1e-6f;}),
            "router balancing gradient must reach unselected logits");
    }
    size_t stored=0; for(auto* p:model.params()) stored+=p->w.size();
    check(stored==c.parameter_count() && stored>c.active_parameter_count(),"MoE parameter accounting");
}
void dense_reference() {
    // A single attention-only block, with 2 Q heads sharing 1 KV head. Independently
    // calculate dense causal softmax and the full output for these known weights.
    Config c; c.dim=4; c.heads=2; c.kv_heads=1; c.layers=1; c.hidden=2; c.vocab=base_vocab;
    Model m(c,0,false);
    auto& b=m.blocks[0];
    b.n1.w.assign(4,1); b.n2.w.assign(4,1); m.norm.w.assign(4,1);
    for(U j=0;j<4;++j) b.q.w[j*4+j]=b.o.w[j*4+j]=1;
    b.k.w[0]=b.k.w[5]=b.v.w[2]=b.v.w[7]=1;
    const F a{1,2,3,4}, z{-2,3,1,2};
    std::copy(a.begin(),a.end(),m.embed.w.begin()+7*4);
    std::copy(z.begin(),z.end(),m.embed.w.begin()+8*4);
    auto rms_factor=[&](const F& x){ double sum=0; for(float v:x) sum+=v*v; return 1/std::sqrt(sum/4+c.eps); };
    const double x=rms_factor(a), y=rms_factor(z), co=std::cos(1.),si=std::sin(1.);
    F residual=z;
    for(U h=0;h<2;++h) {
        U j=2*h;
        double q0=(co*z[j]-si*z[j+1])*y, q1=(si*z[j]+co*z[j+1])*y;
        double s0=(q0*a[0]+q1*a[1])*x/std::sqrt(2.);
        double s1=(z[j]*z[0]+z[j+1]*z[1])*y*y/std::sqrt(2.);
        double w0=std::exp(s0),w1=std::exp(s1);
        for(U i=0;i<2;++i) residual[j+i]+=float((w0*a[2+i]*x+w1*z[2+i]*y)/(w0+w1));
    }
    double expected=0; for(U i=0;i<4;++i) expected+=residual[i]*z[i]*rms_factor(residual);
    const auto l=m.logits({7,8}); close(l[c.vocab+8],expected,3e-6,"dense attention oracle");
}
}
int main() {
    try { tokenizer_and_mask(); gradient(); gradient(true); causal_cache(); causal_cache(true); dense_reference(); partitions(); partitions(true); moe_routing(); std::cout<<"unit tests passed\n"; }
    catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
