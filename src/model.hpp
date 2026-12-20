#pragma once
#include "common.hpp"
namespace eth {
struct Config {
    U context=100000, dim=256, layers=6, heads=8, kv_heads=2, hidden=704, vocab=0;
    float theta=500000.f, eps=1e-5f, init_std=.02f;
    void validate() const;
    size_t parameter_count() const;
    void save(std::ostream&) const;
    static Config load(std::istream&);
    static Config parse(Fields&);
};
struct Param { F w, g, m, v; bool decay, trainable=true; Param(size_t n,bool d=true):w(n),decay(d) {} };
struct Block {
    Param n1,q,k,v,o,n2,gate,up,down;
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
    explicit Model(Config, U seed=1, bool initialize=true);
    std::vector<Param*> params();
    size_t parameter_count() const;
    void zero_grad();
    double loss(const Sample&, bool backward, float grad_scale=1.f);
    F infer(const Tokens&, Cache&);
    F logits(const Tokens&); // all next-token logits; useful for verification
};
}
