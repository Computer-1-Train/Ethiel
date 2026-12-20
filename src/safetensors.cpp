#include "safetensors.hpp"
#include <array>
#include <bit>
#include <charconv>
#include <sstream>
#include <iomanip>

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
        });
        if(c.moe()) list.push_back({root+"router.weight",&b.router,{c.experts,d}});
        for(U j=0;j<c.experts;++j) {
            auto& e=b.experts[j]; const auto prefix=root+(c.moe()?"experts."+std::to_string(j)+".":"ffn.");
            list.insert(list.end(),{{prefix+"gate.weight",&e.gate,{c.hidden,d}},
                {prefix+"up.weight",&e.up,{c.hidden,d}}, {prefix+"down.weight",&e.down,{d,c.hidden}}});
        }
    }
    list.push_back({"output_norm.weight",&m.norm,{d}});
    return list;
}
std::string decimal(float f) {
    char buf[64]; auto [end,ec]=std::to_chars(buf,buf+sizeof(buf),f);
    check(ec==std::errc{},"cannot serialize floating-point setting"); return std::string(buf,end);
}
Fields metadata(const Config& c,const Tokenizer& tok,const State& s) {
    Fields fields={{"ethiel_format",c.moe()?"2":"1"},{"rope_layout","interleaved"},{"tied_embeddings","true"},
            {"phase",name(s.phase)},{"step",std::to_string(s.step)},
            {"tokenizer_fingerprint",std::to_string(tok.identity())},
            {"context",std::to_string(c.context)},{"dim",std::to_string(c.dim)},
            {"layers",std::to_string(c.layers)},{"heads",std::to_string(c.heads)},
            {"kv_heads",std::to_string(c.kv_heads)},{"hidden",std::to_string(c.hidden)},
            {"vocab",std::to_string(c.vocab)},{"theta",decimal(c.theta)},
            {"eps",decimal(c.eps)},{"init_std",decimal(c.init_std)}};
    if(c.moe()) {
        fields["experts"]=std::to_string(c.experts);
        fields["experts_per_token"]=std::to_string(c.experts_per_token);
        fields["router_aux"]=decimal(c.router_aux);
    }
    return fields;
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
        uint64_t v=0; auto [end,ec]=std::from_chars(start,s.data()+s.size(),v);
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
static void write_shard(const std::string& path,const std::vector<Tensor>& list,const Fields& meta) {
    uint64_t offset=0;
    std::string h="{\"__metadata__\":{";
    for(const auto& [k,v]:meta) h+='"'+k+"\":\""+v+"\",";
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
static void read_header(std::istream& in,Fields& meta,std::map<std::string,Descriptor>& descriptors) { auto n=get(in,8);
    check(n>0 && n<=header_limit,"invalid Ethiel Safetensors header size");
    std::string h(n,'\0'); read_bytes(in,h.data(),h.size());
    check(h.front()=='{',"invalid Safetensors header");
    bool have_meta=false;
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
}
static std::pair<Config,State> parse_meta(Fields meta,const Tokenizer& tok) {
    const auto format=take(meta,"ethiel_format");
    check((format=="1" || format=="2") && take(meta,"rope_layout")=="interleaved" && take(meta,"tied_embeddings")=="true",
          "expected native Ethiel Safetensors weights");
    check(take(meta,"tokenizer_fingerprint")==std::to_string(tok.identity()),"Safetensors tokenizer mismatch");
    Config c=Config::parse(meta); c.vocab=number(take(meta,"vocab")); c.validate();
    check(c.moe()==(format=="2"),"Safetensors architecture/version mismatch");
    check(c.vocab==tok.vocab(),"Safetensors vocabulary mismatch");
    State s{phase_of(take(meta,"phase")),{},number(take(meta,"step")),0};
    s.plan.steps=std::max(s.plan.steps,s.step);
    unused(meta);
    return {c,s};
}
static void read_payload(std::istream& in,const std::map<std::string,Descriptor>& descriptors,const std::vector<Tensor>& expected) {
    const auto payload=in.tellg(); in.seekg(0,std::ios::end); auto end=in.tellg();
    check(end>=payload,"Safetensors payload size mismatch");
    uint64_t bytes=uint64_t(end-payload);
    check(descriptors.size()==expected.size(),"Safetensors tensor count mismatch");
    // Verify all shapes and that the byte ranges partition the entire payload exactly.
    std::map<uint64_t,Param*> ordered;
    for(const auto& t:expected) {
        auto it=descriptors.find(t.name);
        check(it!=descriptors.end() && it->second.shape==t.shape,"invalid Safetensors shape or missing tensor: "+t.name);
        const auto& off=it->second.offsets;
        check(off[0]<=off[1] && off[1]<=bytes && off[1]-off[0]==mul(t.param->w.size(),4),"Safetensors payload size mismatch or invalid offsets");
        check(ordered.emplace(off[0],t.param).second,"overlapping Safetensors tensors");
    }
    uint64_t cursor=0;
    for(const auto& [off,p]:ordered) { check(off==cursor,"gap or overlap in Safetensors payload"); cursor+=mul(p->w.size(),4); }
    check(cursor==bytes,"unindexed Safetensors payload bytes");
    in.seekg(payload);
    for(auto [off,p]:ordered) float_tensor(in,p->w);
}
void save_safetensors(const std::string& path,Model& m,const Tokenizer& tok,const State& s) {
    write_shard(path,tensors(m),metadata(m.c,tok,s));
}
void save_indexed(const std::string& path,Model& m,const Tokenizer& tok,const State& s,uint64_t limit,U count) {
    check(limit>0,"shard size must be positive");
    namespace fs=std::filesystem;
    const auto directory=fs::path(path).parent_path();
    auto shard_name=[](size_t shard,size_t count) {
        std::ostringstream name;
        name<<"model-"<<std::setfill('0')<<std::setw(5)<<shard<<"-of-"<<std::setw(5)<<count<<".safetensors";
        return name.str();
    };
    std::vector<std::vector<Tensor>> shards(1);
    uint64_t cursor=0;
    auto list=tensors(m);
    if(count) {
        auto owners=tensor_owners(m,count); shards.resize(count);
        auto params=m.params();
        check(params.size()==list.size(),"tensor registry differs from solver partition layout");
        for(size_t i=0;i<list.size();++i) check(list[i].param==params[i],"tensor registry order differs from solver partition layout");
        for(size_t i=0;i<list.size();++i) shards[owners[i]].push_back(std::move(list[i]));
    } else for(auto& t:list) {
        uint64_t bytes=mul(t.param->w.size(),4);
        // Tensors are indivisible; a tensor larger than the target gets a file to itself.
        if(cursor && (cursor>=limit || bytes>limit-cursor)) { shards.emplace_back(); cursor=0; }
        shards.back().push_back(std::move(t)); cursor+=bytes;
    }
    check(!fs::exists(path),"indexed export requires a fresh output directory or unused index/shard filenames");
    for(size_t i=1;i<=shards.size();++i)
        check(!fs::exists(directory/shard_name(i,shards.size())),"indexed export would overwrite a shard");
    Fields meta=metadata(m.c,tok,s);
    std::string index="{\"metadata\":{\"total_size\":"+std::to_string(mul(m.parameter_count(),4))+"},\"weight_map\":{";
    for(size_t i=0;i<shards.size();++i) {
        std::string file=shard_name(i+1,shards.size());
        write_shard((directory/file).string(),shards[i],meta);
        for(const auto& t:shards[i]) index+='"'+t.name+"\":\""+file+"\",";
    }
    index.back()='}'; index+="}\n";
    atomic_output(path,[&](auto& out){write_bytes(out,index.data(),index.size());});
}
Loaded load_safetensors(const std::string& path,const Tokenizer& tok) {
    auto in=input(path); Fields meta; std::map<std::string,Descriptor> desc;
    read_header(in,meta,desc); auto [c,s]=parse_meta(meta,tok);
    auto m=std::make_unique<Model>(c,0,false);
    read_payload(in,desc,tensors(*m)); return {std::move(m),s,false};
}
static Loaded load_indexed(const std::string& path,const Tokenizer& tok) {
    auto in=input(path); in.seekg(0,std::ios::end); const auto length=in.tellg();
    check(length>0 && uint64_t(length)<=header_limit,"invalid Safetensors index size"); in.seekg(0);
    std::string text(size_t(length),'\0'); read_bytes(in,text.data(),text.size());
    Fields weights; uint64_t total=0; Json json(text);
    json.object([&](const std::string& key) {
        if(key=="metadata" && !total) {
            json.object([&](const std::string& k){check(k=="total_size" && !total,"bad index metadata"); total=json.integer();});
            check(total>0,"missing index total_size");
        } else if(key=="weight_map" && weights.empty()) {
            json.object([&](const std::string& k){
                auto f=json.str();
                check(f.starts_with("model-") && f.ends_with(".safetensors") && f.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-.")==f.npos,
                      "unsafe or unsupported Safetensors shard name");
                check(weights.emplace(k,f).second,"duplicate indexed tensor");
            });
            check(!weights.empty(),"empty Safetensors weight map");
        } else throw std::runtime_error("invalid Safetensors index");
    });
    json.finish(); check(!weights.empty() && total,"incomplete Safetensors index");
    auto dir=std::filesystem::path(path).parent_path();
    auto first=input((dir/weights.begin()->second).string());
    Fields meta; std::map<std::string,Descriptor> desc;
    read_header(first,meta,desc); auto [c,s]=parse_meta(meta,tok);
    check(total==mul(c.parameter_count(),4),"indexed tensor payload size mismatch");
    first.close();
    auto m=std::make_unique<Model>(c,0,false); auto all=tensors(*m);
    check(all.size()==weights.size(),"indexed tensor count mismatch");
    std::map<std::string,std::vector<Tensor>> shards;
    for(auto& t:all) {
        auto it=weights.find(t.name); check(it!=weights.end(),"missing indexed tensor: "+t.name);
        shards[it->second].push_back(std::move(t));
    }
    for(const auto& [file,list]:shards) {
        auto shard=input((dir/file).string()); Fields shard_meta; desc.clear(); read_header(shard,shard_meta,desc);
        check(shard_meta==meta,"Safetensors shard metadata mismatch"); read_payload(shard,desc,list);
    }
    return {std::move(m),s,false};
}
Loaded load_weights(const std::string& path,const Tokenizer& tok) {
    if(path.ends_with(".safetensors.index.json")) return load_indexed(path,tok);
    if(std::filesystem::path(path).extension()==".safetensors") return load_safetensors(path,tok);
    return load_checkpoint(path,tok);
}
bool architecture_equal(const Config& a,const Config& b) {
    std::ostringstream x,y; a.save(x); b.save(y); return x.str()==y.str();
}
}
