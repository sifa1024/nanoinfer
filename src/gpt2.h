#pragma once
#include <string>
#include <vector>
#include <random>

struct GPT2Config {
    int max_seq_len;
    int vocab_size;
    int n_layer;
    int n_head;
    int n_embd;
};

struct LayerWeights {
    float *ln1_w, *ln1_b;
    float *attn_w, *attn_b;
    float *attn_proj_w, *attn_proj_b;
    float *ln2_w, *ln2_b;
    float *fc_w, *fc_b;
    float *fc_proj_w, *fc_proj_b;
};

struct GPT2Weights {
    GPT2Config config;
    std::vector<float> data;
    float *wte, *wpe;
    std::vector<LayerWeights> layers;
    float *lnf_w, *lnf_b;
};

GPT2Weights load_weights(const std::string& path);

void transformer_block(float* x, const LayerWeights& w, int T, int C, int n_head);

std::vector<float> forward(const GPT2Weights& w, const std::vector<int32_t>& tokens);

std::vector<int32_t> generate(const GPT2Weights& w, std::vector<int32_t> tokens, int max_new_tokens, float temperature, std::mt19937& rng);

int sample(std::vector<float>& logits, float temperature, std::mt19937& rng);