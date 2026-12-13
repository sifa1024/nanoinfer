"""Generate reference activations from PyTorch GPT-2 for checking the C++ engine.

Runs GPT-2 small on a fixed prompt and saves intermediate outputs as raw
little-endian binary files (no header), batch dimension removed:

  tokens.bin     int32   [T]
  embed.bin      float32 [T, 768]    wte[token] + wpe[pos]
  h0_ln1.bin     float32 [T, 768]    layer 0 ln_1
  h0_qkv.bin     float32 [T, 2304]   layer 0 c_attn (ln_1 @ W + b)
  h0_attn.bin    float32 [T, 768]    layer 0 attention after c_proj, before residual
  h0_ln2.bin     float32 [T, 768]    layer 0 ln_2
  h0_fc.bin      float32 [T, 3072]   layer 0 c_fc, before GELU
  h0_mlp.bin     float32 [T, 768]    layer 0 MLP after c_proj, before residual
  block_{i}.bin  float32 [T, 768]    output of block i (after both residuals), i = 0..11
  lnf.bin        float32 [T, 768]    final LayerNorm
  logits.bin     float32 [T, 50257]

Usage:
  uv run make_reference.py ../ref
"""
import os
import sys

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

PROMPT = "Hello, my name is"


def first_tensor(out):
    """Some modules return a tuple; the tensor we want is the first element."""
    return out[0] if isinstance(out, (tuple, list)) else out


def main(out_dir: str = "../ref") -> None:
    os.makedirs(out_dir, exist_ok=True)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    # eager attention = the plain softmax(QK^T / sqrt(d)) V math, easiest to match
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager")
    model.eval()  # disables dropout

    tokens = tokenizer.encode(PROMPT)
    ids = torch.tensor([tokens])

    # forward hooks record each module's output during a normal forward pass
    captured = {}

    def save_output(name):
        def hook(module, inputs, output):
            captured[name] = first_tensor(output).detach()
        return hook

    h = model.transformer.h
    hooks = [
        h[0].ln_1.register_forward_hook(save_output("h0_ln1")),
        h[0].attn.c_attn.register_forward_hook(save_output("h0_qkv")),
        h[0].attn.register_forward_hook(save_output("h0_attn")),
        h[0].ln_2.register_forward_hook(save_output("h0_ln2")),
        h[0].mlp.c_fc.register_forward_hook(save_output("h0_fc")),
        h[0].mlp.register_forward_hook(save_output("h0_mlp")),
        model.transformer.ln_f.register_forward_hook(save_output("lnf")),
    ]
    for i, block in enumerate(h):
        hooks.append(block.register_forward_hook(save_output(f"block_{i}")))

    with torch.no_grad():
        out = model(ids, output_hidden_states=True)

    for hk in hooks:
        hk.remove()

    captured["embed"] = out.hidden_states[0]
    captured["logits"] = out.logits

    np.array(tokens, dtype="<i4").tofile(os.path.join(out_dir, "tokens.bin"))
    for name, t in captured.items():
        arr = t.squeeze(0).cpu().numpy().astype("<f4")  # drop batch dim
        arr.tofile(os.path.join(out_dir, f"{name}.bin"))
        print(f"{name:10s} {tuple(arr.shape)}")

    next_id = int(out.logits[0, -1].argmax())
    print(f"tokens: {tokens}")
    print(f"next token: {next_id} {tokenizer.decode([next_id])!r}")


if __name__ == "__main__":
    main(*sys.argv[1:])
