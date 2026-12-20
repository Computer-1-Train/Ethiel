#pragma once
#include "training.hpp"

namespace eth {
// Native Ethiel tensor names and layout in the standard Safetensors container.
void save_safetensors(const std::string&,Model&,const Tokenizer&,const State&);
void save_indexed(const std::string&,Model&,const Tokenizer&,const State&,uint64_t,U count=0);
Loaded load_safetensors(const std::string&,const Tokenizer&);
Loaded load_weights(const std::string&,const Tokenizer&);
bool architecture_equal(const Config&,const Config&);
}
