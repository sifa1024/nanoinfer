#pragma once

#include <cstdint>

void matmul(float* out, const float* in, const float* weight, const float* bias, int T, int in_dim, int out_dim);

void embed(float* out, const int32_t* tokens, const float* wte, const float* wpe, int T, int C);

void layernorm(float* out, const float* in, const float* weight, const float* bias, int T, int C);

void attention(float* out, const float* qkv, int T, int C, int n_head);

void softmax(float* x, int n);

void gelu(float* out, const float* in, int n);

void residual_add(float* x, const float* y, int n);

void lm_head(float* logits, const float* x, const float* wte, int T, int C, int V);

