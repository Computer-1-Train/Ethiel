#pragma once
#include "training.hpp"

namespace eth {
// Native Ethiel tensor names and layout in the standard Safetensors container.
void save_safetensors(const std::string&,Model&,const Tokenizer&,const State&);
Loaded load_safetensors(const std::string&,const Tokenizer&);
Loaded load_weights(const std::string&,const Tokenizer&);
}
