#pragma once

#include <cstdint>

void matmul(float* out, const float* in, const float* weight, const float* bias, int T, int in_dim, int out_dim);

void embed(float* out, const int32_t* tokens, const float* wte, const float* wpe, int T, int C);

void layernorm(float* out, const float* in, const float* weight, const float* bias, int T, int C);