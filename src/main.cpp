#include <iostream>
#include "gpt2.h"
#include "ops.h"
#include "check.h"

int main() {
    GPT2Weights w = load_weights("gpt2_124M.bin");
    std::vector<int> tokens =  read_ints("ref/tokens.bin");
    int T = tokens.size();
    int C = w.config.n_embd; 

    std::vector<float> emb(T * C);
    embed(emb.data(), tokens.data(), w.wte, w.wpe, T, C);   

    std::vector<float> ln1(T * C);
    layernorm(ln1.data(), emb.data(), w.layers[0].ln1_w, w.layers[0].ln1_b, T, C);

    std::vector<float> qkv(T * 3 * C);
    matmul(qkv.data(), ln1.data(), w.layers[0].attn_w, w.layers[0].attn_b, T, C, 3 * C);

    std::vector<float> qkv_ref = read_floats("ref/h0_qkv.bin");
    std::cout << "chain max diff: "
          << max_abs_diff(qkv.data(), qkv_ref.data(), qkv.size()) << "\n";
}