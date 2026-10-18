#include <iostream>
#include "gpt2.h"

int main() {
    GPT2Weights w = load_weights("gpt2_124M.bin");
    const auto& c = w.config;
    std::cout << "layers=" << c.n_layer << " heads=" << c.n_head
              << " embd=" << c.n_embd << "\n";
    std::cout << "params=" << w.data.size() << "\n";
    std::cout << "wte[0:3] = " << w.wte[0] << " " << w.wte[1] << " " << w.wte[2] << "\n";
    std::cout << "lnf_b[0:3] = " << w.lnf_b[0] << " " << w.lnf_b[1] << " " << w.lnf_b[2] << "\n";
}