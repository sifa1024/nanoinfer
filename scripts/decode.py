"""Decode GPT-2 token ids to text. Usage: uv run decode.py 15496 11 616 ..."""
import sys
from transformers import GPT2Tokenizer

tok = GPT2Tokenizer.from_pretrained("gpt2")
print(tok.decode([int(x) for x in sys.argv[1:]]))