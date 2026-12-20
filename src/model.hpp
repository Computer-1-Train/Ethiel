#pragma once
#include "common.hpp"
namespace eth {
struct Config {
    U context=100000, dim=256, layers=6, heads=8, kv_heads=2, hidden=704, vocab=0;
    U experts=1, experts_per_token=1;
    float router_aux=0;
    bool moe() const { return experts>1; }
    size_t active_parameter_count() const;
    float theta=500000.f, eps=1e-5f, init_std=.02f;
    void validate() const;
    size_t parameter_count() const;
    void save(std::ostream&) const;
    static Config load(std::istream&,bool moe=false);
    static Config parse(Fields&);
};
struct Param { F w, g, m, v; bool decay, trainable=true; Param(size_t n,bool d=true):w(n),decay(d) {} };
struct Expert {
    Param gate,up,down;
    Expert(size_t n):gate(n),up(n),down(n) {}
};
struct Block {
    Param n1,q,k,v,o,n2,router;
    std::vector<Expert> experts;
    explicit Block(const Config&);
};
struct Cache {
    struct Layer { F k,v; };
    std::vector<Layer> blocks;
    U length=0;
    explicit Cache(U n):blocks(n) {}
};
struct Sample {
    Tokens tokens;
    std::vector<uint8_t> mask; // mask[i] controls loss on tokens[i], not the input at i
    size_t targets() const;
};
struct Model {
    const Config c;
    Param embed, norm;
    std::vector<Block> blocks;
    std::vector<uint64_t> route_counts;
    explicit Model(Config, U seed=1, bool initialize=true);
    std::vector<Param*> params();
    size_t parameter_count() const;
    void zero_grad();
    double loss(const Sample&, bool backward, float grad_scale=1.f);
    F infer(const Tokens&, Cache&);
    F logits(const Tokens&); // all next-token logits; useful for verification
};
}
