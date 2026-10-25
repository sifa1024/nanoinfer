#include "ops.h"
#include <cmath>
#include <iostream>


void matmul(float* out, const float* in, const float* weight, const float* bias, int T, int in_dim, int out_dim) {
    for (int t = 0; t < T; ++t){
        for (int o = 0; o < out_dim; ++o){
            float sum = bias[o];
            for(int i = 0; i < in_dim; ++i){
                sum += in[t * in_dim + i] * weight[i * out_dim + o];
            }
            out[t * out_dim + o] = sum;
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