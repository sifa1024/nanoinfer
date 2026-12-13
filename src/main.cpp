#include <iostream>
#include <chrono>
#include "gpt2.h"
#include "ops.h"
#include "check.h"

int main() {
    GPT2Weights w = load_weights("gpt2_124M.bin");
    std::vector<int> tokens =  read_ints("ref/tokens.bin");

    // ---- generate 測試 ----
    // ---- sample 測試 ----
    std::mt19937 rng(42);

    std::vector<int32_t> greedy = generate(w, tokens, 20, 0.0f, rng);
    std::cout << "greedy: ";
    for (int id : greedy) std::cout << id << " ";
    std::cout << "\n";

    std::vector<int32_t> sampled = generate(w, tokens, 20, 1.0f, rng);
    std::cout << "T=0.8:  ";
    for (int id : sampled) std::cout << id << " ";
    std::cout << "\n";
}