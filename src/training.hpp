#pragma once
#include "data.hpp"
#include <memory>
namespace eth {
struct Plan {
    U steps=1000,batch=4,warmup=100,seed=42;
    float lr=3e-4f,min_lr=3e-5f,beta1=.9f,beta2=.95f,eps=1e-8f,decay=.1f,clip=1.f;
    void validate() const;
    float rate(U step) const; // one-based
    static Plan parse(Fields&);
    void save(std::ostream&) const;
    static Plan load(std::istream&);
};
struct State { Phase phase; Plan plan; U step=0; uint64_t dataset=0; };
struct Loaded { std::unique_ptr<Model> model; State state; bool optimizer; uint64_t fingerprint=0; };
Loaded load_checkpoint(const std::string&,const Tokenizer&,bool load_optimizer=false);
void save_checkpoint(const std::string&,Model&,const Tokenizer&,const State&,bool optimizer);
struct Partition { U index=0,count=0,round=0; uint64_t base=0; };
struct PartitionState { Partition partition; State state; bool optimizer; };
std::vector<U> tensor_owners(Model&,U count);
void freeze_except(Model&,const Partition&);
void save_partition(const std::string&,Model&,const Tokenizer&,const State&,const Partition&,bool);
PartitionState inspect_partition(const std::string&,const Tokenizer&);
State restore_partition(const std::string&,Model&,const Tokenizer&,const State&,const Partition&);
void assemble_partitions(const std::string& manifest,const std::string& out,Loaded& base,const Tokenizer&,Phase,U count,U round,U step,const std::vector<U>& owner_steps={});
double update(Model&,const Plan&,U step);
class Order {
    std::vector<size_t> order;
    uint64_t epoch=UINT64_MAX;
    U seed;
public:
    Order(size_t n,U s):order(n),seed(s) { check(n>0,"empty sampler"); }
    size_t at(uint64_t);
};
struct Metrics {
    double nll=0; uint64_t targets=0, records=0;
    double mean() const { return nll/targets; }
};
Metrics evaluate(Model&,Dataset&,size_t limit=0);
struct Sampling {
    U max_new=128, top_k=40, seed=42, prefill=128;
    float temperature=.8f, top_p=.95f;
    static Sampling parse(Fields&);
};
U sample_token(F&,const Sampling&,std::mt19937&,bool chat);
F prefill(Model&,const Tokens&,Cache&,U chunk);
}
