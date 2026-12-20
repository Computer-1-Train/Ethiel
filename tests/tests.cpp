#include "training.hpp"
#include <iostream>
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
void gradient() {
    auto c=tiny(); Model model(c,9);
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
void causal_cache() {
    auto c=tiny(); Model model(c,17);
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
    try { tokenizer_and_mask(); gradient(); causal_cache(); dense_reference(); std::cout<<"unit tests passed\n"; }
    catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
