#include "ops.h"
#include <cmath>
#include <iostream>
#include <vector>
#include <algorithm>


void matmul(float* out, const float* in, const float* weight, const float* bias, int T, int in_dim, int out_dim) {
    for (int t = 0; t < T; ++t){
        for(int o = 0; o < out_dim; ++o){ 
            out[t * out_dim + o] = bias[o];
        }
        for (int i = 0; i < in_dim; ++i){
            for(int o = 0; o < out_dim; ++o){
                out[t * out_dim + o] += in[t * in_dim + i] * weight[i * out_dim + o];
            }
        }
    }
}


void embed(float* out, const int32_t* tokens, const float* wte, const float* wpe, int T, int C) {
    for (int t = 0; t < T; ++t){
        for (int c = 0; c < C; ++c){
            out[t * C + c] = wte[tokens[t] * C + c] + wpe[t * C + c];
        }
    }
}

void layernorm(float* out, const float* in, const float* weight, const float* bias, int T, int C){
    for (int t = 0; t < T; ++t){
        float mean = 0;
        
        for (int c = 0; c < C; c++){
            mean += in[t * C + c];
        }
        mean = mean / C;

        float var = 0;
        for (int c = 0; c < C; c++){
            float diff = in[t * C + c] - mean;
            var += diff * diff;
        }
        var = var / C;
        
        float rstd = 1.0f / std::sqrt(var + 1e-5f);
        for (int c = 0; c < C; c++){
            out[t * C + c] = (in[t * C + c] - mean) * rstd * weight[c] + bias[c];
        }   
    }
}


void attention(float* out, const float* qkv, int T, int C, int n_head) {
    const int hd = C / n_head;
    const float scale = 1.0f / std::sqrt((float)hd);
    std::vector<float> scores(T);

    for (int t= 0; t < T; t++) {
        for (int h = 0; h < n_head; ++h) {
            const float* q = qkv + t * 3 * C + h * hd;
            for (int t2 = 0; t2 <= t; ++t2) {
                const float* k = qkv + t2 * 3 * C + C + h * hd;

                float dot = 0.0f;
                for (int d = 0; d < hd; ++d){
                    dot += q[d] * k[d];
                }
                scores[t2] = dot * scale;
            }
            softmax(scores.data(), t + 1);

            for(int d = 0; d < hd; ++d) {
                float sum = 0.0f;
                for (int t2 = 0; t2 <= t; ++t2) {
                    const float* v = qkv + t2 * 3 * C + 2 * C + h * hd;
                    sum += v[d] * scores[t2];
                }
                out[t * C + h * hd + d] = sum;
            }
            
        }
    }
}


void softmax(float* x, int n) {
    float max_x = *std::max_element(x, x + n);
    
    float sum = 0.0f;
    for(int i = 0; i < n; ++i) {
        x[i] = exp(x[i] - max_x);
        sum += x[i];
    }

    float inv_sum = 1.0f / sum;
    for(int i = 0; i < n; ++i) {
        x[i] *= inv_sum;
    }
}

void gelu(float* out, const float* in, int n) {
    float c = 0.7978845608f;
    for(int i = 0; i < n; ++i) {
        out[i] = 0.5 * in[i] * (1 + std::tanh(c * (in[i] + 0.044715 * in[i] * in[i] * in[i])));
    }
}

void residual_add(float* x, const float* y, int n) {
    for(int i  = 0; i < n; ++i){
        x[i] += y[i];
    }
}

void lm_head(float* logits, const float* x, const float* wte, int T, int C, int V) {
    for (int t = 0; t < T; ++t){
        for(int v = 0; v < V; ++v) {
            float sum = 0.0f;
            for(int c = 0; c < C; ++c) {
                sum += x[C * t + c] * wte[C * v + c];
            }
            logits[V * t + v] = sum;
        }
    }
}