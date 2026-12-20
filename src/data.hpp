#pragma once
#include "model.hpp"
#include <unordered_map>
namespace eth {
struct Tokenizer {
    std::vector<std::pair<U,U>> merges;
    std::vector<U> lengths;
    std::unordered_map<uint64_t,U> ranks;
    U vocab() const { return base_vocab+merges.size(); }
    uint64_t identity() const;
    void add(U,U);
    Tokens encode(const std::string&) const;
    std::string decode(const Tokens&) const;
    void save(const std::string&) const;
    static Tokenizer load(const std::string&);
    static Tokenizer train(const std::string&,U vocab,U max_bytes,U min_count);
};
enum class Phase : U { pretrain=1, sft=2 };
Phase phase_of(const std::string&);
const char* name(Phase);
struct Turn { U role; std::string text; };
std::vector<Turn> parse_turns(const std::string&);
Sample conversation(const Tokenizer&,const std::vector<Turn>&,bool prompt);
class Dataset {
    struct Record { std::streamoff offset; U length, targets; };
    std::ifstream stream;
    std::vector<Record> records;
public:
    const Phase phase;
    U context=0;
    uint64_t identity=0;
    uint64_t supervised=0;
    Dataset(const std::string&,const Tokenizer&);
    size_t size() const { return records.size(); }
    U target_count(size_t n) const { return records.at(n).targets; }
    Sample at(size_t);
};
void prepare(const std::string& source,const std::string& out,const Tokenizer&,Phase,U context);
}
