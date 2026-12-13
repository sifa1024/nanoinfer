"""Generate tokens with PyTorch GPT-2 (greedy) to compare with the C++ engine.

Usage:
  uv run ref_generate.py
"""
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import time

tok = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager")
ids = tok("Hello, my name is", return_tensors="pt").input_ids

# do_sample=False: always pick the highest-scoring token, same as argmax in C++
start = time.perf_counter()
out = model.generate(ids, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)
sec = time.perf_counter() - start
print(f"time: {sec:.4f} s ({sec / 20:.4f} s/token)")

print(out[0].tolist())
print(tok.decode(out[0]))