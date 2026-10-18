from transformers import GPT2LMHeadModel
model = GPT2LMHeadModel.from_pretrained("gpt2")
for name, t in model.state_dict().items():
    print(name, tuple(t.shape))