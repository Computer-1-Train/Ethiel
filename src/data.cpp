#include "data.hpp"
#include <queue>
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
void prepare(const std::string& source,const std::string& out,const Tokenizer& tok,Phase p,U context) {
    check(context>=2 && context<=100000,"invalid dataset context (2..100000)");
    auto i=input(source);
    atomic_output(out,[&](auto& o){
        o.write("ETHDATA1",8); put(o,U(p)); put(o,context); put(o,tok.identity(),8);
        uint64_t count=0,h=mix(mix(hash_start,U(p)),context),line_no=0;
        auto emit=[&](const Sample& s){ write_sample(o,s); ++count; h=hash_sample(h,s); };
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
                        s.mask[0]=0; emit(s); start=stop-1;
                    }
                } else {
                    Sample s=conversation(tok,parse_turns(line),false);
                    check(s.tokens.size()<=size_t(context)+1,"conversation exceeds context; curate or split it before preparation"); emit(s);
                }
            } catch(const std::runtime_error& e) { throw std::runtime_error(source+":"+std::to_string(line_no)+": "+e.what()); }
        }
        check(!i.bad() && count,"missing or unreadable dataset text"); put(o,0); put(o,count,8); put(o,h,8);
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
}
