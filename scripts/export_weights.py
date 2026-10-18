"""Export GPT-2 small weights to a flat binary file for the C++ engine.

File layout (all little-endian):
  header: 64 x int32 = 256 bytes
    [0] magic  [1] version  [2] max_seq  [3] vocab
    [4] n_layer  [5] n_head  [6] n_embd  [7..63] reserved (0)
  weights: float32, in state_dict order, lm_head.weight skipped (tied to wte)

Usage:
  uv run export_weights.py ../gpt2_124M.bin
"""
import os
import sys

import numpy as np
from transformers import GPT2LMHeadModel

MAGIC = 20261018
VERSION = 1
HEADER_INTS = 64


def main(out_path: str = "gpt2_124M.bin") -> None:
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    cfg = model.config
    state = model.state_dict()

    # header: 64 int32, only the first 7 are used for now
    header = np.zeros(HEADER_INTS, dtype="<i4")
    header[:7] = [
        MAGIC,
        VERSION,
        cfg.n_positions,  # 1024
        cfg.vocab_size,   # 50257
        cfg.n_layer,      # 12
        cfg.n_head,       # 12
        cfg.n_embd,       # 768
    ]

    total = 0
    with open(out_path, "wb") as f:  # "wb" = write binary
        header.tofile(f)
        for name, tensor in state.items():
            if name == "lm_head.weight":
                continue  # same memory as transformer.wte.weight
            arr = tensor.detach().cpu().numpy().astype("<f4")
            arr.tofile(f)
            total += arr.size

    size = os.path.getsize(out_path)
    expected = HEADER_INTS * 4 + total * 4
    print(f"params: {total:,}")
    print(f"file size: {size:,} bytes (expected {expected:,})")
    print(f"file size: {size:,} bytes (expected {expected:,})")
    assert size == expected, "file size mismatch"
    assert total == 124_439_808, "unexpected parameter count"


if __name__ == "__main__":
    main(*sys.argv[1:])