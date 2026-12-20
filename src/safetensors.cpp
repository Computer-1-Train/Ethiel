#include "safetensors.hpp"
#include <array>
#include <bit>
#include <charconv>

namespace eth {
namespace {
struct Tensor {
    std::string name;
    Param* param;
    std::vector<uint64_t> shape;
};
std::vector<Tensor> tensors(Model& m) {
    const auto& c=m.c;
    U d=c.dim, k=d/c.heads*c.kv_heads;
    std::vector<Tensor> list{{"token_embedding.weight",&m.embed,{c.vocab,d}}};
    for(U i=0;i<c.layers;++i) {
        auto& b=m.blocks[i]; auto root="blocks."+std::to_string(i)+".";
        list.insert(list.end(),{
            {root+"attention_norm.weight",&b.n1,{d}},
            {root+"attention.q.weight",&b.q,{d,d}},
            {root+"attention.k.weight",&b.k,{k,d}},
            {root+"attention.v.weight",&b.v,{k,d}},
            {root+"attention.out.weight",&b.o,{d,d}},
            {root+"ffn_norm.weight",&b.n2,{d}},
            {root+"ffn.gate.weight",&b.gate,{c.hidden,d}},
            {root+"ffn.up.weight",&b.up,{c.hidden,d}},
            {root+"ffn.down.weight",&b.down,{d,c.hidden}},
        });
    }
    list.push_back({"output_norm.weight",&m.norm,{d}});
    return list;
}
std::string decimal(float f) {
    char buf[64]; auto [end,ec]=std::to_chars(buf,buf+sizeof(buf),f);
    check(ec==std::errc{},"cannot serialize floating-point setting"); return std::string(buf,end);
}
Fields metadata(const Config& c,const Tokenizer& tok,const State& s) {
    return {{"ethiel_format","1"},{"rope_layout","interleaved"},{"tied_embeddings","true"},
            {"phase",name(s.phase)},{"step",std::to_string(s.step)},
            {"tokenizer_fingerprint",std::to_string(tok.identity())},
            {"context",std::to_string(c.context)},{"dim",std::to_string(c.dim)},
            {"layers",std::to_string(c.layers)},{"heads",std::to_string(c.heads)},
            {"kv_heads",std::to_string(c.kv_heads)},{"hidden",std::to_string(c.hidden)},
            {"vocab",std::to_string(c.vocab)},{"theta",decimal(c.theta)},
            {"eps",decimal(c.eps)},{"init_std",decimal(c.init_std)}};
}
void float_tensor(std::ostream& o,const F& w) {
    std::array<unsigned char,16384> buf;
    for(size_t at=0;at<w.size();) {
        auto n=std::min(w.size()-at,buf.size()/4);
        for(size_t j=0;j<n;++j) {
            const float v=w[at+j]; check(std::isfinite(v),"non-finite Safetensors weight");
            U x=std::bit_cast<U>(v);
            for(int b=0;b<4;++b) buf[4*j+b]=x>>(8*b);
        }
        write_bytes(o,buf.data(),n*4); at+=n;
    }
}
void float_tensor(std::istream& i,F& w) {
    std::array<unsigned char,16384> buf;
    for(size_t at=0;at<w.size();) {
        auto n=std::min(w.size()-at,buf.size()/4); read_bytes(i,buf.data(),n*4);
        for(size_t j=0;j<n;++j) {
            U x=0; for(int b=0;b<4;++b) x|=U(buf[4*j+b])<<(8*b);
            float v=std::bit_cast<float>(x); check(std::isfinite(v),"non-finite Safetensors weight"); w[at+j]=v;
        }
        at+=n;
    }
}
// Reader for Ethiel's native Safetensors profile: ASCII keys/metadata and F32 tensors.
class Json {
    const std::string& s;
    size_t pos=0;
    void whitespace() { while(pos<s.size() && (s[pos]==' '||s[pos]=='\t'||s[pos]=='\r'||s[pos]=='\n')) ++pos; }
public:
    explicit Json(const std::string& text):s(text) {}
    bool accept(char ch) { whitespace(); if(pos==s.size()||s[pos]!=ch) return false; ++pos; return true; }
    void expect(char ch) { check(accept(ch),"invalid Safetensors JSON header"); }
    std::string str() {
        expect('"'); std::string v;
        while(pos<s.size() && s[pos]!='"') {
            unsigned char ch=s[pos++];
            check(ch>=32 && ch<127 && ch!='\\',"unsupported Safetensors header string"); v+=char(ch);
        }
        check(pos<s.size(),"unterminated Safetensors header string"); ++pos; return v;
    }
    uint64_t integer() {
        whitespace(); const char* start=s.data()+pos;
        uint64_t v; auto [end,ec]=std::from_chars(start,s.data()+s.size(),v);
        check(ec==std::errc{} && (end-start<2 || *start!='0'),"invalid Safetensors header integer");
        pos=end-s.data(); return v;
    }
    std::vector<uint64_t> array(size_t max) {
        std::vector<uint64_t> v; expect('[');
        if(!accept(']')) {
            do { check(v.size()<max,"unsupported Safetensors array size"); v.push_back(integer()); } while(accept(','));
            expect(']');
        }
        return v;
    }
    template<class Fn> void object(Fn fn) {
        expect('{'); if(accept('}')) return;
        do { auto key=str(); expect(':'); fn(key); } while(accept(','));
        expect('}');
    }
    void finish() { whitespace(); check(pos==s.size(),"unexpected Safetensors header data"); }
};
struct Descriptor { std::string dtype; std::vector<uint64_t> shape,offsets; };
constexpr uint64_t header_limit=1024*1024;
}
void save_safetensors(const std::string& path,Model& m,const Tokenizer& tok,const State& state) {
    auto list=tensors(m); uint64_t offset=0;
    std::string h="{\"__metadata__\":{";
    for(const auto& [k,v]:metadata(m.c,tok,state)) h+='"'+k+"\":\""+v+"\",";
    h.back()='}';
    for(const auto& t:list) {
        uint64_t end=offset+mul(t.param->w.size(),4);
        h+=",\""+t.name+"\":{\"dtype\":\"F32\",\"shape\":[";
        for(uint64_t d:t.shape) h+=std::to_string(d)+",";
        h.back()=']';
        h+=",\"data_offsets\":["+std::to_string(offset)+","+std::to_string(end)+"]}";
        offset=end;
    }
    h+='}'; h.append((8-h.size()%8)%8,' ');
    check(h.size()<=header_limit,"Safetensors header too large");
    atomic_output(path,[&](auto& o) {
        put(o,h.size(),8); write_bytes(o,h.data(),h.size());
        for(const auto& t:list) float_tensor(o,t.param->w);
    });
}
Loaded load_safetensors(const std::string& path,const Tokenizer& tok) {
    auto in=input(path); auto n=get(in,8);
    check(n>0 && n<=header_limit,"invalid Ethiel Safetensors header size");
    std::string h(n,'\0'); read_bytes(in,h.data(),h.size());
    check(h.front()=='{',"invalid Safetensors header");
    Fields meta; bool have_meta=false; std::map<std::string,Descriptor> descriptors;
    Json parser(h);
    parser.object([&](const std::string& key) {
        if(key=="__metadata__") {
            check(!have_meta,"duplicate Safetensors metadata"); have_meta=true;
            parser.object([&](const std::string& k){check(meta.emplace(k,parser.str()).second,"duplicate metadata key");});
        } else {
            Descriptor t;
            parser.object([&](const std::string& k) {
                if(k=="dtype" && t.dtype.empty()) { t.dtype=parser.str(); check(t.dtype=="F32","expected F32 Safetensors weight"); }
                else if(k=="shape" && t.shape.empty()) { t.shape=parser.array(2); check(!t.shape.empty(),"invalid weight shape"); }
                else if(k=="data_offsets" && t.offsets.empty()) { t.offsets=parser.array(2); check(t.offsets.size()==2,"invalid tensor offsets"); }
                else throw std::runtime_error("invalid Safetensors tensor descriptor");
            });
            check(t.dtype=="F32" && !t.shape.empty() && t.offsets.size()==2,"incomplete Safetensors tensor descriptor");
            check(descriptors.emplace(key,std::move(t)).second,"duplicate Safetensors tensor name");
        }
    });
    parser.finish();
    check(take(meta,"ethiel_format")=="1" && take(meta,"rope_layout")=="interleaved" && take(meta,"tied_embeddings")=="true",
          "expected native Ethiel Safetensors weights");
    check(take(meta,"tokenizer_fingerprint")==std::to_string(tok.identity()),"Safetensors tokenizer mismatch");
    Config c=Config::parse(meta); c.vocab=number(take(meta,"vocab")); c.validate();
    check(c.vocab==tok.vocab(),"Safetensors vocabulary mismatch");
    State s{phase_of(take(meta,"phase")),{},number(take(meta,"step")),0};
    check(s.step>0,"invalid Safetensors training step"); s.plan.steps=std::max(s.plan.steps,s.step);
    unused(meta);
    uint64_t bytes=mul(c.parameter_count(),4);
    const auto payload=in.tellg(); in.seekg(0,std::ios::end); auto end=in.tellg();
    check(end>=payload && uint64_t(end-payload)==bytes,"Safetensors payload size mismatch");
    auto m=std::make_unique<Model>(c,0,false); auto expected=tensors(*m);
    check(descriptors.size()==expected.size(),"Safetensors tensor count mismatch");
    // Verify all shapes and that the byte ranges partition the entire payload exactly.
    std::map<uint64_t,Param*> ordered;
    for(const auto& t:expected) {
        auto it=descriptors.find(t.name);
        check(it!=descriptors.end() && it->second.shape==t.shape,"invalid Safetensors shape or missing tensor: "+t.name);
        const auto& off=it->second.offsets;
        check(off[0]<=off[1] && off[1]<=bytes && off[1]-off[0]==mul(t.param->w.size(),4),"invalid Safetensors offsets");
        check(ordered.emplace(off[0],t.param).second,"overlapping Safetensors tensors");
    }
    uint64_t cursor=0;
    for(const auto& [off,p]:ordered) { check(off==cursor,"gap or overlap in Safetensors payload"); cursor+=mul(p->w.size(),4); }
    check(cursor==bytes,"unindexed Safetensors payload bytes");
    in.seekg(payload);
    for(auto [off,p]:ordered) float_tensor(in,p->w);
    return {std::move(m),s,false};
}
Loaded load_weights(const std::string& path,const Tokenizer& tok) {
    if(std::filesystem::path(path).extension()==".safetensors") return load_safetensors(path,tok);
    return load_checkpoint(path,tok);
}
}
