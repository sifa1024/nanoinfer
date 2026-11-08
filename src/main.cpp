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
        // ---- attention 驗證 ----
    std::vector<float> qkv_in = read_floats("ref/h0_qkv.bin");   // 輸入：T × 3C
    std::vector<float> att(T * C);                                // attention 的輸出（投影之前）
    attention(att.data(), qkv_in.data(), T, C, w.config.n_head);

    std::vector<float> att_out(T * C);                            // 乘上投影矩陣
    matmul(att_out.data(), att.data(),
        w.layers[0].attn_proj_w, w.layers[0].attn_proj_b, T, C, C);

    std::vector<float> att_ref = read_floats("ref/h0_attn.bin");
    std::cout << "attention max diff: "
            << max_abs_diff(att_out.data(), att_ref.data(), att_out.size()) << "\n";
}