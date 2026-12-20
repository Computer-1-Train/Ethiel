#include "data.hpp"
#include <queue>
#include <numeric>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <tuple>

namespace eth {
static constexpr U max_token_bytes=4096;
static U token_length(const Tokenizer& tok,U id) { return id<base_vocab?1:tok.lengths[id-base_vocab]; }
static uint64_t pair_key(U a,U b) { return (uint64_t(a)<<32)|b; }
uint64_t Tokenizer::identity() const {
    uint64_t h=mix(hash_start,vocab()); for(auto [a,b]:merges) h=mix(mix(h,a),b); return h;
}
void Tokenizer::add(U a,U b) {
    U id=vocab(); check(id<65536 && a>=bytes && b>=bytes && a<id && b<id,"invalid BPE merge");
    U n=token_length(*this,a)+token_length(*this,b);
    check(n<=max_token_bytes,"BPE token exceeds maximum byte length");
    check(ranks.emplace(pair_key(a,b),id).second,"duplicate BPE pair"); merges.emplace_back(a,b); lengths.push_back(n);
}
Tokens Tokenizer::encode(const std::string& text) const {
    check(text.size()<std::numeric_limits<U>::max(),"text too long to tokenize");
    Tokens tokens; tokens.reserve(text.size());
    for(unsigned char c:text) tokens.push_back(bytes+c);
    if(merges.empty() || tokens.size()<2) return tokens;
    constexpr U none=std::numeric_limits<U>::max(); U n=tokens.size();
    Tokens prev(n),next(n); for(U i=0;i<n;++i) { prev[i]=i?i-1:none; next[i]=i+1<n?i+1:none; }
    using Event=std::tuple<U,U,U>; // rank, left index, right index; leftmost wins ties
    std::priority_queue<Event,std::vector<Event>,std::greater<Event>> queue;
    auto push=[&](U i) {
        if(i==none || next[i]==none) return;
        U j=next[i]; auto it=ranks.find(pair_key(tokens[i],tokens[j]));
        if(it!=ranks.end()) queue.emplace(it->second,i,j);
    };
    for(U i=0;i+1<n;++i) push(i);
    while(!queue.empty()) {
        auto [rank,i,j]=queue.top(); queue.pop();
        if(next[i]!=j || prev[j]!=i) continue;
        auto it=ranks.find(pair_key(tokens[i],tokens[j]));
        if(it==ranks.end() || it->second!=rank) continue;
        tokens[i]=rank; next[i]=next[j];
        if(next[i]!=none) prev[next[i]]=i;
        prev[j]=next[j]=none; push(prev[i]); push(i);
    }
    Tokens out; for(U i=0;i!=none;i=next[i]) out.push_back(tokens[i]); return out;
}
std::string Tokenizer::decode(const Tokens& ids) const {
    std::string out; Tokens stack;
    for(U id:ids) {
        check(id<vocab(),"cannot decode unknown token"); stack.push_back(id);
        while(!stack.empty()) {
            U token=stack.back(); stack.pop_back();
            if(token>=base_vocab) { auto [a,b]=merges[token-base_vocab]; stack.push_back(b); stack.push_back(a); }
            else if(token>=bytes) out.push_back(char(token-bytes));
        }
    }
    return out;
}
void Tokenizer::save(const std::string& path) const {
    atomic_output(path,[&](auto& o){ o.write("ETHBPE01",8); put(o,merges.size());
        for(auto [a,b]:merges) { put(o,a); put(o,b); } put(o,identity(),8); });
}
Tokenizer Tokenizer::load(const std::string& path) {
    auto i=input(path); magic(i,"ETHBPE01"); U n=get(i); check(n<=65536-base_vocab,"too many BPE merges");
    Tokenizer tok; for(U j=0;j<n;++j) { U a=get(i),b=get(i); tok.add(a,b); }
    check(get(i,8)==tok.identity(),"tokenizer fingerprint mismatch"); end(i); return tok;
}
static void strip_cr(std::string& s) { if(!s.empty() && s.back()=='\r') s.pop_back(); }
Tokenizer Tokenizer::train(const std::string& path,U goal,U max_bytes,U min_count) {
    check(goal>=base_vocab && goal<=65536 && max_bytes>0 && min_count>=2,"invalid BPE training settings");
    auto i=input(path); std::vector<Tokens> corpus; Tokenizer tok; std::string line;
    U consumed=0;
    while(consumed<max_bytes && std::getline(i,line)) {
        strip_cr(line); if(line.empty()) continue;
        if(line.size()>max_bytes-consumed) line.resize(max_bytes-consumed);
        consumed+=line.size(); corpus.push_back(tok.encode(line));
    }
    check(!i.bad() && consumed>0,"missing or unreadable tokenizer training text");
    while(tok.vocab()<goal) {
        std::unordered_map<uint64_t,U> counts;
        for(const auto& d:corpus) for(size_t j=1;j<d.size();++j) ++counts[pair_key(d[j-1],d[j])];
        U count=0; uint64_t best=0;
        for(auto [key,n]:counts) if((n>count || (n==count && key<best)) &&
            token_length(tok,key>>32)+token_length(tok,U(key))<=max_token_bytes) { best=key; count=n; }
        if(count<min_count) break;
        U a=best>>32,b=U(best),id=tok.vocab(); tok.add(a,b);
        for(auto& d:corpus) {
            size_t r=0,w=0;
            while(r<d.size()) {
                if(r+1<d.size() && d[r]==a && d[r+1]==b) { d[w++]=id; r+=2; }
                else d[w++]=d[r++];
            }
            d.resize(w);
        }
    }
    return tok;
}
Phase phase_of(const std::string& s) {
    if(s=="pretrain") return Phase::pretrain;
    if(s=="sft") return Phase::sft;
    throw std::runtime_error("expected phase pretrain or sft");
}
const char* name(Phase p) { return p==Phase::pretrain?"pretrain":"sft"; }
std::vector<Turn> parse_turns(const std::string& line) {
    std::vector<Turn> turns;
    size_t at=0;
    while(at<=line.size()) {
        auto stop=line.find('\t',at); if(stop==line.npos) stop=line.size();
        auto field=line.substr(at,stop-at); auto colon=field.find(':');
        check(colon!=field.npos,"expected role:text field");
        auto role=field.substr(0,colon);
        U id=role=="system"?sys:role=="user"?usr:role=="assistant"?asst:pad;
        check(id!=pad,"unknown conversation role: "+role);
        std::string text;
        for(size_t j=colon+1;j<field.size();++j) {
            char ch=field[j];
            if(ch=='\\') {
                check(++j<field.size(),"unfinished escape in conversation");
                ch=field[j]; check(ch=='n'||ch=='r'||ch=='t'||ch=='\\',"unknown escape in conversation");
                ch=ch=='n'?'\n':ch=='r'?'\r':ch=='t'?'\t':'\\';
            }
            text+=ch;
        }
        turns.push_back({id,std::move(text)});
        at=stop+1;
    }
    return turns;
}
Sample conversation(const Tokenizer& tok,const std::vector<Turn>& turns,bool prompt) {
    Sample s{{bos},{0}}; U expected=usr;
    auto append=[&](U id,bool mask){s.tokens.push_back(id); s.mask.push_back(mask);};
    for(size_t j=0;j<turns.size();++j) {
        const auto& turn=turns[j]; U role=turn.role;
        check((j==0 && role==sys) || role==expected,"expected optional system then alternating user and assistant turns");
        if(role!=sys) expected=role==usr?asst:usr;
        append(role,false);
        const bool target=!prompt && role==asst;
        for(U id:tok.encode(turn.text)) append(id,target);
        append(eot,target);
    }
    check(!turns.empty() && (prompt?expected==asst:turns.back().role==asst),
          prompt?"prompt must end in a user turn":"training conversation must end in an assistant turn");
    if(prompt) append(asst,false);
    return s;
}
static uint64_t hash_sample(uint64_t h,const Sample& s) {
    h=mix(h,s.tokens.size());
    for(size_t j=0;j<s.tokens.size();++j) h=mix(mix(h,s.tokens[j]),s.mask[j]);
    return h;
}
static void write_sample(std::ostream& o,const Sample& s) {
    put(o,s.tokens.size()); for(U id:s.tokens) put(o,id); write_bytes(o,s.mask.data(),s.mask.size());
}
static Sample read_sample(std::istream& i,U n) {
    Sample s{Tokens(n),std::vector<uint8_t>(n)};
    for(U& id:s.tokens) id=get(i);
    read_bytes(i,s.mask.data(),n); return s;
}
namespace {
struct DatasetWriter {
    std::ostream& out; uint64_t count=0,hash;
    DatasetWriter(std::ostream& o,const Tokenizer& tok,Phase phase,U context):out(o),hash(mix(mix(hash_start,U(phase)),context)) {
        out.write("ETHDATA1",8); put(out,U(phase)); put(out,context); put(out,tok.identity(),8);
    }
    void add(const Sample& s) { write_sample(out,s); ++count; hash=hash_sample(hash,s); }
    void finish() const { check(count>0,"no dataset records"); put(out,0); put(out,count,8); put(out,hash,8); }
};
}
void prepare(const std::string& source,const std::string& out,const Tokenizer& tok,Phase p,U context) {
    check(context>=2 && context<=100000,"invalid dataset context (2..100000)");
    std::ifstream file;
    if(source!="-") file=input(source);
    std::istream& i=source=="-"?std::cin:static_cast<std::istream&>(file);
    atomic_output(out,[&](auto& o){
        DatasetWriter writer(o,tok,p,context);
        uint64_t line_no=0;
        std::string line;
        while(std::getline(i,line)) {
            ++line_no; strip_cr(line); if(line.empty()) continue;
            try {
                if(p==Phase::pretrain) {
                    Tokens ids=tok.encode(line); ids.insert(ids.begin(),bos); ids.push_back(eos);
                    // Adjacent windows overlap by exactly one token; every target appears once.
                    for(size_t start=0;start+1<ids.size();) {
                        size_t stop=start+std::min<size_t>(ids.size()-start,context+1);
                        Sample s{Tokens(ids.begin()+start,ids.begin()+stop),std::vector<uint8_t>(stop-start,1)};
                        s.mask[0]=0; writer.add(s); start=stop-1;
                    }
                } else {
                    Sample s=conversation(tok,parse_turns(line),false);
                    check(s.tokens.size()<=size_t(context)+1,"conversation exceeds context; curate or split it before preparation"); writer.add(s);
                }
            } catch(const std::runtime_error& e) { throw std::runtime_error(source+":"+std::to_string(line_no)+": "+e.what()); }
        }
        check(!i.bad() && writer.count,"missing or unreadable dataset text"); writer.finish();
    });
}
static Phase read_phase(std::istream& i) {
    magic(i,"ETHDATA1"); U p=get(i); check(p==1||p==2,"invalid dataset phase"); return Phase(p);
}
Dataset::Dataset(const std::string& path,const Tokenizer& tok):stream(input(path)),phase(read_phase(stream)) {
    context=get(stream); check(context>=2 && context<=100000,"invalid dataset context");
    check(get(stream,8)==tok.identity(),"dataset tokenizer mismatch");
    identity=mix(mix(hash_start,U(phase)),context);
    while(true) {
        auto off=stream.tellg(); U n=get(stream); if(!n) break;
        check(n>=2 && n<=context+1,"invalid dataset record size");
        auto s=read_sample(stream,n);
        check(!s.mask[0] && s.targets() && std::all_of(s.mask.begin(),s.mask.end(),[](auto m){return m<=1;}) &&
              std::all_of(s.tokens.begin(),s.tokens.end(),[&](U id){return id>pad && id<tok.vocab();}),"invalid dataset record");
        U targets=s.targets(); supervised+=targets; records.push_back({off,n,targets}); identity=hash_sample(identity,s);
    }
    const auto count=get(stream,8), h=get(stream,8);
    check(count==size() && count>0 && h==identity,"dataset integrity check failed"); end(stream); stream.clear();
}
Sample Dataset::at(size_t n) {
    const auto& r=records.at(n); stream.seekg(r.offset);
    check(get(stream)==r.length,"dataset changed after indexing"); return read_sample(stream,r.length);
}

namespace {
void check_shard_count(U count) { check(count>=2 && count<=20,"expected 2..20 training shards"); }
std::string shard_file(U index) {
    std::ostringstream s; s<<"train-"<<std::setfill('0')<<std::setw(2)<<index<<".ethdata"; return s.str();
}
struct Shard {
    std::vector<size_t> records;
    size_t quota=0;
    uint64_t targets=0;
};
std::vector<Shard> balance(const Dataset& data,U count) {
    std::vector<Shard> shards(count);
    for(U i=0;i<count;++i) shards[i].quota=data.size()/count+(i<data.size()%count);
    std::vector<size_t> order(data.size()); std::iota(order.begin(),order.end(),size_t(0));
    std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b){return data.target_count(a)>data.target_count(b);});
    // Assign the largest records first, without exceeding floor/ceil row quotas.
    for(size_t record:order) {
        auto best=shards.end();
        for(auto it=shards.begin();it!=shards.end();++it) if(it->records.size()<it->quota &&
            (best==shards.end() || it->targets<best->targets)) best=it;
        best->records.push_back(record); best->targets+=data.target_count(record);
    }
    // A bounded, deterministic swap pass improves token balance without cutting records
    // or changing the number of rows in any file. Exact balance isn't always feasible.
    for(int pass=0;pass<128;++pass) {
        auto [lo,hi]=std::minmax_element(shards.begin(),shards.end(),[](const Shard& a,const Shard& b){return a.targets<b.targets;});
        uint64_t gap=hi->targets-lo->targets;
        if(gap<=1) break;
        std::map<U,size_t> lengths;
        for(size_t i=0;i<hi->records.size();++i) lengths.try_emplace(data.target_count(hi->records[i]),i);
        size_t a=0,b=0; uint64_t best_gap=gap; U improvement=0;
        for(size_t i=0;i<lo->records.size();++i) {
            U l=data.target_count(lo->records[i]);
            uint64_t desired=l+gap/2;
            auto it=desired>UINT32_MAX?lengths.end():lengths.lower_bound(U(desired));
            auto consider=[&](auto candidate){
                if(candidate==lengths.end() || candidate->first<=l) return;
                U d=candidate->first-l;
                uint64_t after=2ULL*d>gap?2ULL*d-gap:gap-2ULL*d;
                if(after<best_gap) { best_gap=after; a=i; b=candidate->second; improvement=d; }
            };
            consider(it); if(it!=lengths.begin()) consider(std::prev(it));
            if(best_gap<=1) break;
        }
        if(!improvement) break;
        std::swap(lo->records[a],hi->records[b]); lo->targets+=improvement; hi->targets-=improvement;
    }
    for(auto& s:shards) std::sort(s.records.begin(),s.records.end());
    return shards;
}
}
void shard_dataset(const std::string& source,const std::string& out,const Tokenizer& tok,U count) {
    namespace fs=std::filesystem;
    check_shard_count(count); Dataset data(source,tok);
    check(data.size()>=count,"not enough prepared training records for nonempty shards");
    check(!fs::exists(out) && !fs::is_symlink(out),"output directory must not already exist: "+out);
    const fs::path temporary=out+".tmp";
    check(fs::create_directory(temporary),"cannot create temporary shard directory");
    try {
        const auto shards=balance(data,count);
        atomic_output((temporary/"train-shards.tsv").string(),[&](auto& map) {
            map<<"ETHIEL_SHARDS_1\t"<<name(data.phase)<<'\t'<<data.context<<'\t'<<data.identity<<'\t'<<count
                <<'\t'<<data.size()<<'\t'<<data.supervised<<'\n';
            for(U i=0;i<count;++i) atomic_output((temporary/shard_file(i)).string(),[&](auto& file) {
                DatasetWriter writer(file,tok,data.phase,data.context);
                for(size_t id:shards[i].records) { writer.add(data.at(id)); map<<i<<'\t'<<id<<'\n'; }
                writer.finish();
            });
        });
        fs::rename(temporary,out);
    } catch(...) { std::error_code ec; fs::remove_all(temporary,ec); throw; }
}
void verify_shards(const std::string& source,const std::string& dir,const Tokenizer& tok,U count,uint64_t max_target_gap,std::ostream& report) {
    check_shard_count(count); Dataset data(source,tok);
    const std::filesystem::path folder=dir;
    U training_files=0;
    for(const auto& entry:std::filesystem::directory_iterator(folder)) {
        auto file=entry.path().filename().string();
        if(file.starts_with("train-") && file.ends_with(".ethdata")) ++training_files;
    }
    check(training_files==count,"unexpected number of shard files");
    auto map=input((folder/"train-shards.tsv").string());
    uint64_t identity=0, rows=0, targets=0; U context=0,parts=0; std::string version,phase;
    check(bool(map>>version>>phase>>context>>identity>>parts>>rows>>targets) && version=="ETHIEL_SHARDS_1" && phase==name(data.phase) &&
          context==data.context && identity==data.identity && parts==count && rows==data.size() && targets==data.supervised,
          "shard manifest does not match the reference dataset");
    std::vector<uint8_t> seen(data.size()); std::vector<uint64_t> weights;
    size_t total_rows=0,min_rows=data.size(),max_rows=0;
    uint64_t total_targets=0;
    for(U i=0;i<count;++i) {
        const auto path=folder/shard_file(i);
        Dataset part(path.string(),tok);
        check(part.phase==data.phase && part.context==data.context,"shard phase or context mismatch");
        size_t previous=0;
        for(size_t j=0;j<part.size();++j) {
            size_t record=0; U shard=0;
            check(bool(map>>shard>>record) && shard==i && record<seen.size() && !seen[record] && (!j || record>previous),
                  "duplicate, missing, or out-of-order record assignment");
            auto original=data.at(record), actual=part.at(j);
            check(actual.tokens==original.tokens && actual.mask==original.mask,"record differs from reference at ordinal "+std::to_string(record));
            seen[record]=1; previous=record;
        }
        min_rows=std::min(min_rows,part.size()); max_rows=std::max(max_rows,part.size()); total_rows+=part.size();
        total_targets+=part.supervised; weights.push_back(part.supervised);
        report<<"shard="<<path.filename().string()<<" records="<<part.size()<<" targets="<<part.supervised
              <<" bytes="<<std::filesystem::file_size(path)<<'\n';
    }
    map>>std::ws; end(map);
    check(total_rows==data.size() && total_targets==data.supervised && std::all_of(seen.begin(),seen.end(),[](uint8_t x){return x==1;}),
          "shards do not cover the reference exactly once");
    check(max_rows-min_rows<=1,"row spread exceeds one record");
    auto [min,max]=std::minmax_element(weights.begin(),weights.end());
    check(*max-*min<=max_target_gap,"target spread exceeds requested limit: "+std::to_string(*max-*min));
    report<<"verified shards="<<count<<" records="<<total_rows<<" targets="<<total_targets<<" min_rows="<<min_rows
          <<" max_rows="<<max_rows<<" min_targets="<<*min<<" max_targets="<<*max<<" target_gap="<<*max-*min
          <<" missing=0 duplicates=0 changed=0\n";
}
}
