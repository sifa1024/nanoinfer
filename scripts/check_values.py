from transformers import GPT2LMHeadModel

model = GPT2LMHeadModel.from_pretrained("gpt2")
print(model.transformer.wte.weight[0, :3].tolist())
print(model.transformer.ln_f.bias[:3].tolist())