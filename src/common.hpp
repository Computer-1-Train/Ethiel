#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace eth {
using U = uint32_t;
using F = std::vector<float>;
using Tokens = std::vector<U>;
inline void check(bool b, std::string_view message) { if (!b) throw std::runtime_error(std::string(message)); }
inline size_t mul(size_t a, size_t b) {
    check(b == 0 || a <= std::numeric_limits<size_t>::max()/b, "size overflow"); return a*b;
}
inline void write_bytes(std::ostream& o, const void* p, size_t n) {
    if (n) o.write(static_cast<const char*>(p), n);
    check(bool(o), "write failed");
}
inline void read_bytes(std::istream& i, void* p, size_t n) {
    if (n) i.read(static_cast<char*>(p), n);
    check(bool(i), "truncated or unreadable file");
}
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
inline void put(std::ostream& o, uint64_t x, int n = 4) {
    for (int k=0;k<n;++k) o.put(static_cast<char>(x >> (8*k)));
    check(bool(o), "write failed");
}
inline uint64_t get(std::istream& i, int n = 4) {
    uint64_t x=0;
    for (int k=0;k<n;++k) { int c=i.get(); check(c!=EOF,"truncated file"); x |= uint64_t(c) << (8*k); }
    return x;
}
inline void magic(std::istream& i, const std::string& expected) {
    std::string s(expected.size(), '\0'); read_bytes(i,s.data(),s.size()); check(s==expected,"wrong file type or version");
}
inline void end(std::istream& i) { check(i.peek()==EOF && !i.bad(),"unexpected trailing data or read failure"); }
inline std::ifstream input(const std::string& path) {
    std::ifstream i(path,std::ios::binary); check(bool(i),"cannot open: "+path); return i;
}
// Rename only after the file is complete. One writer per destination.
template<class Fn> void atomic_output(const std::string& path, Fn fn) {
    const auto temp=path+".tmp";
    check(!std::filesystem::exists(temp) && !std::filesystem::is_symlink(temp),"temporary output already exists: "+temp);
    try {
        std::ofstream o(temp,std::ios::binary|std::ios::trunc); check(bool(o),"cannot write: "+temp);
        fn(o); o.close(); check(bool(o),"cannot finish: "+temp); std::filesystem::rename(temp,path);
    } catch (...) { std::error_code ec; std::filesystem::remove(temp,ec); throw; }
}
inline U number(const std::string& s) {
    check(!s.empty() && s.find_first_not_of("0123456789")==s.npos,"expected unsigned integer: "+s);
    const auto n=std::stoull(s); check(n<=std::numeric_limits<U>::max(),"integer out of range: "+s); return U(n);
}
inline float real(const std::string& s) {
    size_t n=0; float f=std::stof(s,&n); check(n==s.size() && std::isfinite(f),"expected finite number: "+s); return f;
}
using Fields = std::map<std::string,std::string>;
inline std::string take(Fields& m,const std::string& k,std::string fallback={}) {
    auto it=m.find(k); if(it==m.end()) return fallback;
    std::string v=it->second; m.erase(it); return v;
}
inline void unused(const Fields& m) { if(!m.empty()) throw std::runtime_error("unknown option: "+m.begin()->first); }
inline uint64_t mix(uint64_t h, U v) { // Non-cryptographic identity check, not authentication.
    for(int k=0;k<4;++k) h=(h^((v>>(8*k))&255))*1099511628211ULL;
    return h;
}
inline constexpr uint64_t hash_start=14695981039346656037ULL;
inline constexpr U pad=0, bos=1, eos=2, sys=3, usr=4, asst=5, eot=6, bytes=7, base_vocab=263;
}
