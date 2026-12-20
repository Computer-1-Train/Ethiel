#include "model.hpp"
#include <bit>
#include <numeric>
#include <array>
#ifdef ETHIEL_BLAS
#include <cblas.h>
#endif

namespace eth {
void Config::validate() const {
    check(context>=2 && context<=100000 && dim && layers && heads && kv_heads && hidden &&
          vocab>=base_vocab && vocab<=65536 && dim<=16384 && hidden<=65536 && layers<=256,
          "model dimensions out of range (context must be 2..100000)");
    check(experts>=1 && experts<=64 && (experts==1?experts_per_token==1:experts_per_token>=2 && experts_per_token<=experts) &&
          std::isfinite(router_aux) && router_aux>=0 && router_aux<=1 && (moe() || router_aux==0),"invalid expert routing configuration");
    check(dim%heads==0 && heads%kv_heads==0 && (dim/heads)%2==0,"invalid attention head geometry");
    check(std::isfinite(theta) && std::isfinite(eps) && std::isfinite(init_std) && theta>1 && eps>0 && init_std>0,
          "invalid RoPE, normalization, or initialization setting");
}
Config Config::parse(Fields& f) {
    Config c;
#define UFIELD(k) c.k=number(take(f,#k,std::to_string(c.k)))
    UFIELD(context); UFIELD(dim); UFIELD(layers); UFIELD(heads); UFIELD(kv_heads); UFIELD(hidden); UFIELD(experts); UFIELD(experts_per_token);
#undef UFIELD
    for(auto [key,p]: {std::pair{"theta",&c.theta},{"eps",&c.eps},{"init_std",&c.init_std},{"router_aux",&c.router_aux}}) {
        auto s=take(f,key); if(!s.empty()) *p=real(s);
    }
    return c;
}
void Config::save(std::ostream& o) const {
    for(U n:{context,dim,layers,heads,kv_heads,hidden,vocab}) put(o,n);
    for(float f:{theta,eps,init_std}) put(o,std::bit_cast<U>(f));
    if(moe()) { put(o,experts); put(o,experts_per_token); put(o,std::bit_cast<U>(router_aux)); }
}
Config Config::load(std::istream& i,bool moe) {
    Config c;
    for(U* n:{&c.context,&c.dim,&c.layers,&c.heads,&c.kv_heads,&c.hidden,&c.vocab}) *n=get(i);
    for(float* f:{&c.theta,&c.eps,&c.init_std}) *f=std::bit_cast<float>(U(get(i)));
    if(moe) { c.experts=get(i); c.experts_per_token=get(i); c.router_aux=std::bit_cast<float>(U(get(i))); }
    c.validate(); check(c.moe()==moe,"checkpoint architecture/version mismatch"); return c;
}
static U kw(const Config& c) { return (c.dim/c.heads)*c.kv_heads; }
static Config validated(Config c) { c.validate(); return c; }
Block::Block(const Config& c):n1(c.dim,false),q(mul(c.dim,c.dim)),k(mul(kw(c),c.dim)),v(k.w.size()),
    o(q.w.size()),n2(c.dim,false),router(c.moe()?mul(c.experts,c.dim):0) {
    experts.reserve(c.experts);
    for(U i=0;i<c.experts;++i) experts.emplace_back(mul(c.hidden,c.dim));
}
Model::Model(Config config,U seed,bool initialize):c(validated(config)),embed(mul(c.vocab,c.dim)),norm(c.dim,false) {
    if(c.moe()) route_counts.resize(mul(c.layers,c.experts));
    blocks.reserve(c.layers); for(U n=0;n<c.layers;++n) blocks.emplace_back(c);
    if(!initialize) return;
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0,c.init_std);
    for(auto* p:params()) for(float& w:p->w) w=p->decay?normal(rng):1.f;
    const float residual=1.f/std::sqrt(2.f*c.layers);
    for(auto& b:blocks) {
        for(float& w:b.o.w) w*=residual;
        for(auto& e:b.experts) for(float& w:e.down.w) w*=residual;
    }
}
std::vector<Param*> Model::params() {
    std::vector<Param*> p{&embed};
    for(auto& b:blocks) {
        p.insert(p.end(),{&b.n1,&b.q,&b.k,&b.v,&b.o,&b.n2});
        if(c.moe()) p.push_back(&b.router);
        for(auto& e:b.experts) p.insert(p.end(),{&e.gate,&e.up,&e.down});
    }
    p.push_back(&norm); return p;
}
size_t Config::parameter_count() const {
    return active_parameter_count()+mul(layers,3ULL*dim*hidden*(experts-experts_per_token));
}
size_t Config::active_parameter_count() const {
    return mul(vocab,dim)+dim+mul(layers,2ULL*dim + 2ULL*dim*(dim+kw(*this)) +
        (moe()?uint64_t(experts)*dim:0) + 3ULL*dim*hidden*experts_per_token);
}
size_t Model::parameter_count() const {
    return c.parameter_count();
}
void Model::zero_grad() {
    std::fill(route_counts.begin(),route_counts.end(),0);
    for(auto* p:params()) if(p->trainable) p->g.assign(p->w.size(),0);
}
size_t Sample::targets() const {
    return mask.size()<2?0:std::count(mask.begin()+1,mask.end(),uint8_t(1));
}

// W is [output,input]. Portable kernels are also the reference for the BLAS path.
static F linear(const F& x,const Param& w,U t,U in,U out) {
    F y(mul(t,out));
#ifdef ETHIEL_BLAS
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,t,out,in,1,x.data(),in,w.w.data(),in,0,y.data(),out);
#else
    #pragma omp parallel for if(uint64_t(t)*in*out>=262144) schedule(static)
    for(U r=0;r<t;++r) for(U j=0;j<out;++j) {
        float s=0;
        #pragma omp simd reduction(+:s)
        for(U i=0;i<in;++i) s+=x[size_t(r)*in+i]*w.w[size_t(j)*in+i];
        y[size_t(r)*out+j]=s;
    }
#endif
    return y;
}
static void linear_back(const float* x,Param& w,const F& dy,float* dx,U t,U in,U out) {
#ifdef ETHIEL_BLAS
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,t,in,out,1,dy.data(),out,w.w.data(),in,1,dx,in);
    if(w.trainable) cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,out,in,t,1,dy.data(),out,x,in,1,w.g.data(),in);
#else
    #pragma omp parallel for if(uint64_t(t)*in*out>=262144) schedule(static)
    for(U r=0;r<t;++r) for(U j=0;j<out;++j) {
        const float d=dy[size_t(r)*out+j];
        #pragma omp simd
        for(U i=0;i<in;++i) dx[size_t(r)*in+i]+=d*w.w[size_t(j)*in+i];
    }
    if(!w.trainable) return;
    #pragma omp parallel for if(uint64_t(t)*in*out>=262144) schedule(static)
    for(U j=0;j<out;++j) for(U r=0;r<t;++r) {
        const float d=dy[size_t(r)*out+j];
        #pragma omp simd
        for(U i=0;i<in;++i) w.g[size_t(j)*in+i]+=d*x[size_t(r)*in+i];
    }
#endif
}
static F rms(const F& x,const Param& w,U t,U d,float eps,F& inv) {
    F y(x.size()); inv.resize(t);
    #pragma omp parallel for if(uint64_t(t)*d>=65536) schedule(static)
    for(U r=0;r<t;++r) {
        auto at=size_t(r)*d; float s=0;
        #pragma omp simd reduction(+:s)
        for(U i=0;i<d;++i) s+=x[at+i]*x[at+i];
        const float z=inv[r]=1.f/std::sqrt(s/d+eps);
        for(U i=0;i<d;++i) y[at+i]=x[at+i]*z*w.w[i];
    }
    return y;
}
static void rms_back(const F& x,Param& w,const F& inv,const F& dy,F& dx,U t,U d) {
    #pragma omp parallel for if(uint64_t(t)*d>=65536) schedule(static)
    for(U r=0;r<t;++r) {
        auto at=size_t(r)*d; float s=0;
        for(U i=0;i<d;++i) s+=dy[at+i]*w.w[i]*x[at+i];
        float z=inv[r], correction=s*z*z/d;
        for(U i=0;i<d;++i) dx[at+i]+=z*(dy[at+i]*w.w[i]-x[at+i]*correction);
    }
    if(!w.trainable) return;
    // Compute per-channel parameter gradients without parallel writes to the same scalar.
    constexpr U tile=64;
    #pragma omp parallel for if(uint64_t(t)*d>=65536) schedule(static)
    for(U start=0;start<d;start+=tile) {
        float sums[tile]={}; U width=std::min(tile,d-start);
        for(U r=0;r<t;++r) for(U j=0;j<width;++j) {
            auto at=size_t(r)*d+start+j; sums[j]+=dy[at]*x[at]*inv[r];
        }
        for(U j=0;j<width;++j) w.g[start+j]+=sums[j];
    }
}
struct Rope {
    F cs,sn;
    U half;
    Rope(const Config& c,U t,U start):cs(mul(t,c.dim/c.heads/2)),sn(cs.size()),half(c.dim/c.heads/2) {
        std::vector<double> freq(half);
        for(U i=0;i<half;++i) freq[i]=std::pow(double(c.theta),-double(i)/half);
        for(U r=0;r<t;++r) for(U i=0;i<half;++i) {
            double angle=(start+r)*freq[i]; auto at=size_t(r)*half+i;
            cs[at]=float(std::cos(angle)); sn[at]=float(std::sin(angle));
        }
    }
    void apply(F& x,U t,U heads,bool inverse=false) const {
        #pragma omp parallel for if(uint64_t(t)*heads*half>=65536) schedule(static)
        for(U r=0;r<t;++r) for(U h=0;h<heads;++h) for(U i=0;i<half;++i) {
            auto at=(size_t(r)*heads+h)*2*half+2*i, z=size_t(r)*half+i;
            float a=x[at], b=x[at+1], s=inverse?-sn[z]:sn[z];
            x[at]=a*cs[z]-b*s; x[at+1]=a*s+b*cs[z];
        }
    }
};
static float dot(const float* a,const float* b,U n) {
    float s=0;
    #pragma omp simd reduction(+:s)
    for(U i=0;i<n;++i) s+=a[i]*b[i];
    return s;
}
// Online, stable exact softmax. No array indexed by query * key is allocated.
static F attention(const Config& c,const F& q,const F& k,const F& v,U t,U start,F& lse) {
    U d=c.dim, hdim=d/c.heads, kd=kw(c), group=c.heads/c.kv_heads;
    float scale=1.f/std::sqrt(float(hdim)); F a(mul(t,d)); lse.resize(mul(t,c.heads));
    #pragma omp parallel for if(uint64_t(t)*(start+t)*d>=262144) schedule(dynamic,4)
    for(U r=0;r<t;++r) for(U h=0;h<c.heads;++h) {
        auto at=size_t(r)*d+h*hdim; U kv=(h/group)*hdim;
        float max=-std::numeric_limits<float>::infinity(), sum=0;
        float* out=a.data()+at;
        for(U j=0;j<=start+r;++j) {
            auto kt=size_t(j)*kd+kv;
            float s=dot(q.data()+at,k.data()+kt,hdim)*scale;
            if(s>max) {
                float rescale=std::exp(max-s); sum=sum*rescale+1; max=s;
                #pragma omp simd
                for(U i=0;i<hdim;++i) out[i]=out[i]*rescale+v[kt+i];
            } else {
                float p=std::exp(s-max); sum+=p;
                #pragma omp simd
                for(U i=0;i<hdim;++i) out[i]+=p*v[kt+i];
            }
        }
        lse[size_t(r)*c.heads+h]=max+std::log(sum);
        for(U i=0;i<hdim;++i) out[i]/=sum;
    }
    return a;
}
static void attention_back(const Config& c,const F& q,const F& k,const F& v,const F& a,const F& lse,
                           const F& da,F& dq,F& dk,F& dv,U t) {
    U d=c.dim, hdim=d/c.heads, kd=kw(c), group=c.heads/c.kv_heads;
    float scale=1.f/std::sqrt(float(hdim));
    // Each worker exclusively owns the gradients for its KV head and associated query heads.
    #pragma omp parallel for if(uint64_t(t)*t*d>=262144) schedule(static)
    for(U g=0;g<c.kv_heads;++g) for(U r=0;r<t;++r) for(U h=g*group;h<(g+1)*group;++h) {
        auto at=size_t(r)*d+h*hdim; const auto z=lse[size_t(r)*c.heads+h];
        const float delta=dot(da.data()+at,a.data()+at,hdim);
        for(U j=0;j<=r;++j) {
            auto kt=size_t(j)*kd+g*hdim;
            float p=std::exp(dot(q.data()+at,k.data()+kt,hdim)*scale-z);
            float ds=scale*p*(dot(da.data()+at,v.data()+kt,hdim)-delta);
            #pragma omp simd
            for(U i=0;i<hdim;++i) {
                dq[at+i]+=ds*k[kt+i]; dk[kt+i]+=ds*q[at+i]; dv[kt+i]+=p*da[at+i];
            }
        }
    }
}
static void add(F& a,const F& b) { for(size_t i=0;i<a.size();++i) a[i]+=b[i]; }
static float sigmoid(float f) { return 1.f/(1.f+std::exp(-f)); }
struct ExpertWork { F g,u,h,input,out,weights; std::vector<U> rows; };
struct Work { F inv1,n1,q,k,v,a,lse,mid,inv2,n2,route; ExpertWork dense; std::vector<ExpertWork> experts; };
static F expert_forward(const Expert& e,const F& x,U n,U d,U f,ExpertWork& w) {
    w.g=linear(x,e.gate,n,d,f); w.u=linear(x,e.up,n,d,f); w.h.resize(w.g.size());
    for(size_t i=0;i<w.h.size();++i) w.h[i]=w.g[i]*sigmoid(w.g[i])*w.u[i];
    return linear(w.h,e.down,n,f,d);
}
static void expert_backward(Expert& e,const F& x,const F& dy,U n,U d,U f,const ExpertWork& w,F& dx) {
    F dh(w.h.size()),dg(w.g.size()),du(w.u.size());
    linear_back(w.h.data(),e.down,dy,dh.data(),n,f,d);
    for(size_t i=0;i<dh.size();++i) {
        float g=w.g[i], s=sigmoid(g);
        dg[i]=dh[i]*w.u[i]*s*(1+g*(1-s)); du[i]=dh[i]*g*s;
    }
    linear_back(x.data(),e.gate,dg,dx.data(),n,d,f);
    linear_back(x.data(),e.up,du,dx.data(),n,d,f);
}
static F routed_forward(const Config& c,const Block& b,U t,Work& w) {
    const U d=c.dim,n=c.experts,k=c.experts_per_token;
    w.route=linear(w.n2,b.router,t,d,n);
    w.experts.resize(n);
    std::array<U,64> selected{};
    for(U row=0;row<t;++row) {
        const float* logits=w.route.data()+size_t(row)*n;
        std::iota(selected.begin(),selected.begin()+n,U(0));
        check(std::all_of(logits,logits+n,[](float v){return std::isfinite(v);}),"non-finite expert router logits");
        std::partial_sort(selected.begin(),selected.begin()+k,selected.begin()+n,[&](U a,U b){return logits[a]>logits[b] || (logits[a]==logits[b] && a<b);});
        float z=0, top=logits[selected[0]];
        for(U i=0;i<k;++i) z+=std::exp(logits[selected[i]]-top);
        for(U i=0;i<k;++i) {
            auto& e=w.experts[selected[i]];
            e.rows.push_back(row); e.weights.push_back(std::exp(logits[selected[i]]-top)/z);
        }
    }
    F y(w.n2.size());
    for(U id=0;id<n;++id) {
        auto& e=w.experts[id]; U m=e.rows.size(); if(!m) continue;
        e.input.resize(mul(m,d));
        for(U i=0;i<m;++i) std::copy_n(w.n2.data()+size_t(e.rows[i])*d,d,e.input.data()+size_t(i)*d);
        e.out=expert_forward(b.experts[id],e.input,m,d,c.hidden,e);
        for(U i=0;i<m;++i) for(U j=0;j<d;++j) y[size_t(e.rows[i])*d+j]+=e.weights[i]*e.out[size_t(i)*d+j];
    }
    return y;
}
static void routed_backward(const Config& c,Block& b,const F& dy,U t,const Work& w,F& dx,float aux_scale) {
    const U d=c.dim,n=c.experts;
    F route_grad(w.route.size()),mean(t);
    for(U id=0;id<n;++id) {
        const auto& e=w.experts[id]; U m=e.rows.size(); if(!m) continue;
        F de(e.out.size()),di(e.input.size());
        for(U i=0;i<m;++i) {
            U row=e.rows[i]; const float* g=dy.data()+size_t(row)*d;
            float s=e.weights[i]*dot(g,e.out.data()+size_t(i)*d,d);
            route_grad[size_t(row)*n+id]=s; mean[row]+=s;
            for(U j=0;j<d;++j) de[size_t(i)*d+j]=g[j]*e.weights[i];
        }
        expert_backward(b.experts[id],e.input,de,m,d,c.hidden,e,di);
        for(U i=0;i<m;++i) for(U j=0;j<d;++j) dx[size_t(e.rows[i])*d+j]+=di[size_t(i)*d+j];
    }
    for(U id=0;id<n;++id) {
        const auto& e=w.experts[id];
        for(size_t i=0;i<e.rows.size();++i) route_grad[size_t(e.rows[i])*n+id]-=e.weights[i]*mean[e.rows[i]];
    }
    // Load-balancing auxiliary gradient: E * sum(stopgrad(dispatch_fraction) * mean(router_prob)).
    // Dispatch is capacity-free (no dropped tokens); only selected experts run the FFN.
    if(c.router_aux>0) {
        const float scale=aux_scale*c.router_aux*float(n)/float(t);
        std::array<float,64> p{},frac{};
        for(U j=0;j<n;++j) frac[j]=float(w.experts[j].rows.size())/(float(t)*float(c.experts_per_token));
        for(U i=0;i<t;++i) {
            const float* l=w.route.data()+size_t(i)*n;
            float top=*std::max_element(l,l+n),sum=0,weighted=0;
            for(U j=0;j<n;++j) {p[j]=std::exp(l[j]-top); sum+=p[j]; weighted+=p[j]*frac[j];}
            for(U j=0;j<n;++j) route_grad[size_t(i)*n+j]+=scale*(p[j]/sum)*(frac[j]-weighted/sum);
        }
    }
    linear_back(w.n2.data(),b.router,route_grad,dx.data(),t,d,n);
}
static F block_forward(const Config& c,const Block& b,const F& x,U t,U start,const Rope& rope,Work& w,Cache::Layer* cache) {
    U d=c.dim, kd=kw(c), f=c.hidden;
    w.n1=rms(x,b.n1,t,d,c.eps,w.inv1);
    w.q=linear(w.n1,b.q,t,d,d); w.k=linear(w.n1,b.k,t,d,kd); w.v=linear(w.n1,b.v,t,d,kd);
    rope.apply(w.q,t,c.heads); rope.apply(w.k,t,c.kv_heads);
    if(cache) {
        cache->k.insert(cache->k.end(),w.k.begin(),w.k.end()); cache->v.insert(cache->v.end(),w.v.begin(),w.v.end());
    }
    w.a=attention(c,w.q,cache?cache->k:w.k,cache?cache->v:w.v,t,start,w.lse);
    w.mid=linear(w.a,b.o,t,d,d); add(w.mid,x);
    w.n2=rms(w.mid,b.n2,t,d,c.eps,w.inv2);
    F y=c.moe()?routed_forward(c,b,t,w):expert_forward(b.experts[0],w.n2,t,d,f,w.dense);
    add(y,w.mid); return y;
}
static F block_backward(const Config& c,Block& b,const F& x,const F& dy,U t,const Rope& rope,const Work& w,float aux_scale) {
    U d=c.dim,kd=kw(c),f=c.hidden;
    F dn2(x.size()),dmid=dy;
    if(c.moe()) routed_backward(c,b,dy,t,w,dn2,aux_scale);
    else expert_backward(b.experts[0],w.n2,dy,t,d,f,w.dense,dn2);
    rms_back(w.mid,b.n2,w.inv2,dn2,dmid,t,d);
    F da(x.size()),dq(x.size()),dk(w.k.size()),dv(w.v.size()),dn1(x.size()),dx=dmid;
    linear_back(w.a.data(),b.o,dmid,da.data(),t,d,d);
    attention_back(c,w.q,w.k,w.v,w.a,w.lse,da,dq,dk,dv,t);
    rope.apply(dq,t,c.heads,true); rope.apply(dk,t,c.kv_heads,true);
    linear_back(w.n1.data(),b.q,dq,dn1.data(),t,d,d);
    linear_back(w.n1.data(),b.k,dk,dn1.data(),t,d,kd);
    linear_back(w.n1.data(),b.v,dv,dn1.data(),t,d,kd);
    rms_back(x,b.n1,w.inv1,dn1,dx,t,d); return dx;
}
static F embed_rows(const Config& c,const Param& p,const Tokens& tokens,U t) {
    F x(mul(t,c.dim));
    for(U r=0;r<t;++r) {
        check(tokens[r]<c.vocab,"token outside vocabulary");
        std::copy_n(p.w.data()+size_t(tokens[r])*c.dim,c.dim,x.data()+size_t(r)*c.dim);
    }
    return x;
}
F Model::logits(const Tokens& tokens) {
    check(!tokens.empty() && tokens.size()<=c.context,"invalid context length");
    U t=tokens.size(); F x=embed_rows(c,embed,tokens,t),inv; Rope rope(c,t,0);
    for(auto& b:blocks) { Work w; x=block_forward(c,b,x,t,0,rope,w,nullptr); }
    return linear(rms(x,norm,t,c.dim,c.eps,inv),embed,t,c.dim,c.vocab);
}
F Model::infer(const Tokens& tokens,Cache& cache) {
    check(!tokens.empty() && cache.length<=c.context && tokens.size()<=c.context-cache.length,"context limit exceeded");
    check(cache.blocks.size()==c.layers,"cache layer count mismatch");
    for(const auto& l:cache.blocks) check(l.k.size()==mul(cache.length,kw(c)) && l.k.size()==l.v.size(),"cache shape mismatch");
    U t=tokens.size(); F x=embed_rows(c,embed,tokens,t),inv; Rope rope(c,t,cache.length);
    for(U j=0;j<c.layers;++j) { Work w; x=block_forward(c,blocks[j],x,t,cache.length,rope,w,&cache.blocks[j]); }
    cache.length+=t;
    F last(x.end()-c.dim,x.end()); return linear(rms(last,norm,1,c.dim,c.eps,inv),embed,1,c.dim,c.vocab);
}
double Model::loss(const Sample& s,bool backward,float grad_scale) {
    check(s.tokens.size()==s.mask.size() && s.tokens.size()>=2 && s.tokens.size()-1<=c.context,"invalid training sequence length");
    check(!s.mask[0] && std::all_of(s.mask.begin(),s.mask.end(),[](uint8_t m){return m<=1;}) && s.targets(),"invalid training mask");
    if(backward) check(std::isfinite(grad_scale) && grad_scale>0 && (!embed.trainable || embed.g.size()==embed.w.size()),"initialize gradients before backward");
    U t=s.tokens.size()-1, d=c.dim;
    check(s.tokens.back()<c.vocab,"target outside vocabulary");
    F x=embed_rows(c,embed,s.tokens,t),inv; Rope rope(c,t,0);
    std::vector<F> boundaries;
    for(U layer=0;layer<c.layers;++layer) {
        Work w; F next=block_forward(c,blocks[layer],x,t,0,rope,w,nullptr);
        if(backward) {
            boundaries.push_back(std::move(x));
            if(c.moe()) for(U e=0;e<c.experts;++e) route_counts[size_t(layer)*c.experts+e]+=w.experts[e].rows.size();
        }
        x=std::move(next);
    }
    F z=rms(x,norm,t,d,c.eps,inv), dz(backward?x.size():0);
    double total=0;
    // Gather only supervised positions; bound the size of the vocabulary workspace.
    constexpr U chunk=32;
    std::vector<U> rows;
    for(U r=0;r<t;++r) if(s.mask[r+1]) rows.push_back(r);
    for(U start=0;start<rows.size();start+=chunk) {
        U n=std::min<U>(chunk,rows.size()-start);
        F slice(mul(n,d));
        for(U i=0;i<n;++i) std::copy_n(z.data()+size_t(rows[start+i])*d,d,slice.data()+size_t(i)*d);
        F y=linear(slice,embed,n,d,c.vocab);
        for(U i=0;i<n;++i) {
            auto p=y.data()+size_t(i)*c.vocab;
            U target=s.tokens[rows[start+i]+1];
            float max=*std::max_element(p,p+c.vocab), label=p[target];
            double sum=0;
            for(U j=0;j<c.vocab;++j) { float e=std::exp(p[j]-max); sum+=e; if(backward) p[j]=e; }
            total+=std::log(sum)+double(max)-label;
            if(backward) {
                float scale=grad_scale/float(sum); for(U j=0;j<c.vocab;++j) p[j]*=scale;
                p[target]-=grad_scale;
            }
        }
        if(backward) {
            F ds(slice.size()); linear_back(slice.data(),embed,y,ds.data(),n,d,c.vocab);
            for(U i=0;i<n;++i) std::copy_n(ds.data()+size_t(i)*d,d,dz.data()+size_t(rows[start+i])*d);
        }
    }
    check(std::isfinite(total),"non-finite loss");
    if(backward) {
        F dx(x.size()); rms_back(x,norm,inv,dz,dx,t,d);
        for(U i=c.layers;i-->0;) {
            Work w; block_forward(c,blocks[i],boundaries[i],t,0,rope,w,nullptr);
            dx=block_backward(c,blocks[i],boundaries[i],dx,t,rope,w,grad_scale*float(rows.size()));
        }
        if(embed.trainable) for(U r=0;r<t;++r) for(U j=0;j<d;++j) embed.g[size_t(s.tokens[r])*d+j]+=dx[size_t(r)*d+j];
    }
    return total;
}
}
