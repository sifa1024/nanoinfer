#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include "gpt2.h"
#include "ops.h"

static GPT2Config read_header(std::ifstream& file);
static size_t count_params(const GPT2Config& config);
static void assign_pointers(GPT2Weights& w);

GPT2Config read_header(std::ifstream& file) {
    int32_t header[64];
    file.read(reinterpret_cast<char*>(header), sizeof(header));
    if(!file) throw std::runtime_error("file too short to contain header");
    if (header[0] != 20261018) throw std::runtime_error("bad magic number");
    if (header[1] != 1) throw std::runtime_error("unsupported version");

    GPT2Config config;
    config.max_seq_len = header[2];
    config.vocab_size = header[3];
    config.n_layer = header[4];
    config.n_head = header[5];
    config.n_embd = header[6];
    return config;
}

GPT2Weights load_weights(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);

    GPT2Weights w;
    w.config = read_header(file);

    size_t n = count_params(w.config);
    w.data.resize(n);
    file.read(reinterpret_cast<char*>(w.data.data()), n * sizeof(float));
    if (!file) throw std::runtime_error("file too short");
    if (file.peek() != EOF) throw std::runtime_error("file has extra data");

    assign_pointers(w);
    return w;
}

size_t count_params(const GPT2Config& config) {
    size_t V    = config.vocab_size;
    size_t maxT = config.max_seq_len;
    size_t L    = config.n_layer;
    size_t C    = config.n_embd;
    return V * C + maxT * C + L * (12 * C * C + 13 * C) + 2 * C;
}

void assign_pointers(GPT2Weights& w) {
    size_t offset = 0;
    auto take = [&](size_t n) {
        float* p = w.data.data() + offset;
        offset += n;
        return p;
    };
    size_t V    = w.config.vocab_size;
    size_t maxT = w.config.max_seq_len;
    size_t L    = w.config.n_layer;
    size_t C    = w.config.n_embd;
    
    w.wte = take(V * C);
    w.wpe = take(maxT * C);
    w.layers.resize(L);
    for (auto& layer : w.layers) {
        layer.ln1_w = take(C);
        layer.ln1_b = take(C);
        layer.attn_w = take(C * 3 * C);
        layer.attn_b = take(3 * C);
        layer.attn_proj_w = take(C * C);
        layer.attn_proj_b = take(C);
        layer.ln2_w = take(C);
        layer.ln2_b = take(C);
        layer.fc_w = take(C * 4 * C);
        layer.fc_b = take(4 * C);
        layer.fc_proj_w = take(C * 4 * C);
        layer.fc_proj_b = take(C);
    }
    w.lnf_w = take(C);
    w.lnf_b = take(C);
    if (offset != w.data.size()) throw std::runtime_error("pointer layout mismatch");
}


void transformer_block(float* x, const LayerWeights& w, int T, int C, int n_head){
    std::vector<float> ln(T * C);
    std::vector<float> qkv(T * 3 * C);
    std::vector<float> att(T * C);
    std::vector<float> proj(T * C);
    std::vector<float> fc(T * 4 * C);
    std::vector<float> fc_act(T * 4 * C);
    std::vector<float> mlp(T * C);

    // -------------Attention
    layernorm(ln.data(), x, w.ln1_w, w.ln1_b, T, C);
    matmul(qkv.data(), ln.data(), w.attn_w, w.attn_b, T, C, 3*C);
    attention(att.data(), qkv.data(), T, C, n_head);
    matmul(proj.data(), att.data(), w.attn_proj_w, w.attn_proj_b, T, C, C);
    residual_add(x, proj.data(), T*C);

    // ------------MLP
    layernorm(ln.data(), x, w.ln2_w, w.ln2_b, T, C);
    matmul(fc.data(), ln.data(), w.fc_w, w.fc_b, T, C, 4*C);
    gelu(fc_act.data(), fc.data(), T*4*C);
    matmul(mlp.data(), fc_act.data(), w.fc_proj_w, w.fc_proj_b, T, 4*C, C);
    residual_add(x, mlp.data(), T*C);
}

std::vector<float> forward(const GPT2Weights& w, const std::vector<int32_t>& tokens){
    int T = tokens.size();
    int C = w.config.n_embd; 
    int V = w.config.vocab_size;

    std::vector<float> emb(T * C);
    embed(emb.data(), tokens.data(), w.wte, w.wpe, T, C);   

    // ---- 12 層驗證 ----
    std::vector<float> h = emb;
    for (int l = 0; l < w.config.n_layer; ++l) {
        transformer_block(h.data(), w.layers[l], T, C, w.config.n_head);
    }
    // ---- ln_f 驗證 ----
    std::vector<float> lnf(T * C);
    layernorm(lnf.data(), h.data(), w.lnf_w, w.lnf_b, T, C);

    // ---- lm_head 驗證 + 下一個 token ----
    const float* lnf_last = lnf.data() + (T - 1) * C;
    std::vector<float> logits(1 * V);
    lm_head(logits.data(), lnf_last, w.wte, 1, C, V);

    return logits;
}



std::vector<int32_t> generate(const GPT2Weights& w, std::vector<int32_t> tokens, int max_new_tokens, float temperature, std::mt19937& rng) {
    for (int t = 0; t < max_new_tokens; ++t) {
        std::vector<float> logits = forward(w, tokens);
        int next_id = sample(logits, temperature, rng);
        tokens.push_back(next_id);
    }

    return tokens;
}

int sample(std::vector<float>& logits, float temperature, std::mt19937& rng) {
    if(temperature == 0){
        return std::max_element(logits.begin(), logits.end()) - logits.begin();
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);

    
    for (int i = 0; i < logits.size(); ++i){
        logits[i] = logits[i] / temperature;
    }
    softmax(logits.data(), logits.size());
    int i = 0;
    float sum = 0.0f;
    while((sum <= r) && (i < logits.size())){
        sum += logits[i++];
    }
    return i - 1;
}