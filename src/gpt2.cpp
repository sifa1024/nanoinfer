#include <fstream>
#include <stdexcept>
#include "gpt2.h"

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