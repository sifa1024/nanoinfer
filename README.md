# nanoinfer

A GPT-2 inference engine written from scratch in C++. No frameworks, no dependencies.

I built this project to learn how LLM inference works under the hood: how the weights are stored, what each layer computes, and how the model picks the next token.

## Status

The full GPT-2 small (124M) forward pass works and matches PyTorch.

Given the prompt `"Hello, my name is"`, the engine predicts the next token `1757` (`" John"`), the same as PyTorch.

```
$ ./build/gpt2
next token: 1757 (expected 1757)
```

## What is implemented

- Loading the weights from a flat binary file (256-byte header + float32 weights)
- Token and position embedding
- LayerNorm
- Matrix multiplication (linear layers)
- Causal multi-head self-attention
- GELU MLP
- Residual connections
- Final LayerNorm and LM head (shares weights with the token embedding)

## How it works

```
tokens
  -> embedding (token + position)
  -> 12 x transformer block
       x = x + attention(layernorm(x))
       x = x + mlp(layernorm(x))
  -> final layernorm
  -> lm_head (last token only)
  -> logits -> argmax -> next token
```

## Verification

Every operation was checked against reference outputs saved from PyTorch (`scripts/make_reference.py`), using the max absolute difference.

| Step | Max abs diff |
|---|---|
| Embedding | 0 |
| LayerNorm | 1.2e-7 |
| QKV matmul | 3.8e-6 |
| Attention + projection | 1.4e-5 |
| MLP | 4.2e-5 |
| Block 0 | 3.8e-5 |
| Block 11 | 3.7e-3 |
| Final LayerNorm | 4.3e-4 |
| Logits | 2.9e-4 |

The error grows a little through the 12 layers. This is expected: from block 2 on, some hidden values in GPT-2 reach about 3000, so the relative error is still around 1e-6 to 1e-5.

## Project structure

```
src/
  gpt2.h / gpt2.cpp   weight loading, transformer block, forward pass
  ops.h / ops.cpp     embedding, layernorm, matmul, attention, gelu, residual, lm_head
  check.h             helpers for reading reference files and comparing results
  main.cpp            runs the model on the test prompt
scripts/
  export_weights.py   exports GPT-2 weights from Hugging Face to a binary file
  make_reference.py   saves PyTorch outputs of each step for checking
```

## Getting started

Requirements: a C++ compiler, CMake, and Python with [uv](https://github.com/astral-sh/uv) (only for the scripts).

The weights (about 500 MB) are not included in this repo. Create them with the export script.

```bash
# 1. Export the weights and the reference outputs (from the scripts/ folder)
cd scripts
uv run export_weights.py ../gpt2_124M.bin
uv run make_reference.py ../ref
cd ..

# 2. Build
cmake -B build
cmake --build build

# 3. Run (from the repo root)
./build/gpt2
```

## Roadmap

- [x] Full forward pass, matching PyTorch
- [ ] Text generation loop and token decoding
- [ ] KV cache
- [ ] Performance: compiler optimization, multithreading, SIMD
- [ ] Paged KV cache memory (like virtual memory in an OS)
